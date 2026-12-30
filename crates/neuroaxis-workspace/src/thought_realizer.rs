//! Swappable `ThoughtIR → Text` realization trait (`M125-2`) & Option 2 decoupled local
//! dumb-mouth bridge (`LocalBrocaRealizer`).
//!
//! Architectural guardrails:
//! - **Invariant 2 (Strict Decoupling):** `ThoughtIrRealizer::realize(&self, ir: &ThoughtIR)`
//!   receives only an immutable `&ThoughtIR` — zero access to `AssociativeMemory`, `JEPA-2`,
//!   or `ConceptProgramLibrary`, and zero memory writes from realized text.
//! - **Option 3 Rejected:** `ThoughtIrDebugRealizer` emits the compact S-expression directly
//!   with zero symbolic prose template bloat.
//! - **Loopback-Only Safety:** `LocalBrocaEndpoint::parse_local_spec` accepts only local
//!   loopback HTTP (`127.0.0.1`, `localhost`, `[::1]`) or Unix domain sockets (no `https://`,
//!   no remote hosts).
//! - **No Silent Hallucinations:** Every realized utterance passes
//!   [`verify_realization_faithfulness`], checking polarity, required verbatim spans, and
//!   injected extra entities/numbers.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use neuroaxis_core::{
    ConceptId, DecoderChannelKind, DecoderId, LanguageTag, RoutedOutputPacket, SpeakAct,
    SpeakIntent, TalkerOutput, TalkerSource, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
    TurnSpeechPlan,
};

use crate::decoders::decode_http_response_body;
use crate::engine::CognitiveEngine;
use crate::inner_voice::LeveltSelfMonitor;
use crate::model::WorkspaceError;
use crate::output_pipeline::RoutedDecoder;

/// Metadata for a verified live dialogue reply eligible for `M100` quarantine (`D-096`).
#[derive(Debug, Clone)]
pub struct VerifiedReplyMeta {
    pub epoch: u64,
    pub raw_user_text: String,
    pub rendered_reply: String,
    pub copy_spans: Vec<String>,
    pub act: crate::discourse::DialogueAct,
    pub affect: crate::construction_bank::AffectBucket,
    pub confidence: crate::construction_bank::ConfidenceBucket,
    pub lang: String,
    pub round_trip_cosine: f32,
    pub plane3_fidelity: f32,
}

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

    /// Realizes a single focused [`SpeakIntent`] v2 (`M138`), optionally conditioned on
    /// read-only `<ctx>` (`user_cue` + `prev_spoken`). Defaults to delegating via `to_thought_ir()`.
    fn realize_speak_intent(&self, intent: &SpeakIntent) -> Result<RealizedUtterance, WorkspaceError> {
        self.realize(&intent.to_thought_ir())
    }

    /// Realizes a sequential [`TurnSpeechPlan`] sentence-by-sentence (`M138`), threading each
    /// realized sentence read-only into the next intent's `context.prev_spoken` (`zero_mem_writes`).
    fn realize_speak_plan_streaming(
        &self,
        plan: &TurnSpeechPlan,
        on_sentence: &mut dyn FnMut(usize, &SpeakIntent, &RealizedUtterance),
    ) -> Result<Vec<RealizedUtterance>, WorkspaceError> {
        let mut results = Vec::new();
        let mut prev_spoken: Vec<String> = Vec::new();
        let mut prev_act: Option<SpeakAct> = None;
        for (idx, intent) in plan.speak_intents().enumerate() {
            let mut cur = intent.clone();
            let suppress_carryover =
                cur.act == SpeakAct::AcknowledgeTeach && prev_act == Some(SpeakAct::AcknowledgeTeach);
            if !suppress_carryover && !prev_spoken.is_empty() {
                for s in &prev_spoken {
                    if cur.context.prev_spoken.last() != Some(s) {
                        cur.context.prev_spoken.push(s.clone());
                    }
                }
                if cur.context.prev_spoken.len() > 2 {
                    let drop_n = cur.context.prev_spoken.len() - 2;
                    cur.context.prev_spoken.drain(..drop_n);
                }
            }
            let ut = self.realize_speak_intent(&cur)?;
            if !ut.text.trim().is_empty() {
                prev_spoken.push(ut.text.trim().to_string());
                if prev_spoken.len() > 2 {
                    prev_spoken.remove(0);
                }
            }
            prev_act = Some(cur.act);
            on_sentence(idx, &cur, &ut);
            results.push(ut);
        }
        Ok(results)
    }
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
        let Some(norm_addr) = normalize_loopback_host_port(&addr) else {
            return Err(WorkspaceError::InvalidConfig(format!(
                "LocalBrocaRealizer only allows loopback hosts (127.0.0.1, localhost, [::1]) with valid port; rejected '{addr}'"
            )));
        };
        let model_name = if model.trim().is_empty() {
            "local-broca".to_string()
        } else {
            model.trim().to_string()
        };
        Ok(Self::HttpOpenAiCompat {
            addr: norm_addr,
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

const MAX_BROCA_RESPONSE_BYTES: u64 = 2 * 1024 * 1024;

fn normalize_loopback_host_port(addr: &str) -> Option<String> {
    let trimmed = addr.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (host, port_opt) = if let Some(rest) = trimmed.strip_prefix('[') {
        let (h, after) = rest.split_once(']')?;
        if after.is_empty() {
            (h, None)
        } else {
            (h, Some(after.strip_prefix(':')?))
        }
    } else if let Some((h, p_str)) = trimmed.rsplit_once(':') {
        (h, Some(p_str))
    } else {
        (trimmed, None)
    };
    if !matches!(host, "127.0.0.1" | "localhost" | "::1") {
        return None;
    }
    let port: u16 = match port_opt {
        None => 80,
        Some(p_str) => {
            let p: u16 = p_str.parse().ok()?;
            if p == 0 {
                return None;
            }
            p
        }
    };
    if host == "::1" {
        Some(format!("[{host}]:{port}"))
    } else {
        Some(format!("{host}:{port}"))
    }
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
        ThoughtSpeechAct::EmitCodeEdit => "Output ONLY the localized code hunk satisfying the (code-edit ...) contract. \
Preserve every identifier in :ids and :verbatim character-for-character. Output NO markdown fences, NO prose preamble, and NO explanation.".to_string(),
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
        ThoughtNode::NamedConcept { .. }
        | ThoughtNode::Proposition { polarity: true, .. }
        | ThoughtNode::EpistemicState { known: true, .. }
        | ThoughtNode::CodeEdit { .. } => false,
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

fn fold_diacritics_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars().flat_map(char::to_lowercase) {
        match ch {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => out.push('a'),
            'é' | 'è' | 'ê' | 'ë' => out.push('e'),
            'í' | 'ì' | 'î' | 'ï' => out.push('i'),
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' => out.push('o'),
            'ú' | 'ù' | 'û' | 'ü' => out.push('u'),
            'ñ' => out.push('n'),
            'ç' => out.push('c'),
            'ý' | 'ÿ' => out.push('y'),
            'ß' => out.push_str("ss"),
            other => out.push(other),
        }
    }
    out
}

fn collect_epistemic_allowed_numbers(nodes: &[ThoughtNode], out: &mut HashSet<String>) {
    for n in nodes {
        match n {
            ThoughtNode::EpistemicState { uncertainty, .. } => {
                out.insert(format!("{uncertainty:.2}"));
                out.insert(format!("{uncertainty:.2}").replace('.', ","));
                let pct = (uncertainty * 100.0).round().clamp(0.0, 100.0) as u32;
                out.insert(pct.to_string());
            }
            ThoughtNode::Sequence(items) => collect_epistemic_allowed_numbers(items, out),
            ThoughtNode::Unfold { args, children, .. } => {
                collect_epistemic_allowed_numbers(args, out);
                collect_epistemic_allowed_numbers(children, out);
            }
            ThoughtNode::Proposition { subject, object, .. } => {
                collect_epistemic_allowed_numbers(std::slice::from_ref(subject.as_ref()), out);
                collect_epistemic_allowed_numbers(std::slice::from_ref(object.as_ref()), out);
            }
            ThoughtNode::Causal { cause, effect } => {
                collect_epistemic_allowed_numbers(std::slice::from_ref(cause.as_ref()), out);
                collect_epistemic_allowed_numbers(std::slice::from_ref(effect.as_ref()), out);
            }
            ThoughtNode::Contrast { left, right } => {
                collect_epistemic_allowed_numbers(std::slice::from_ref(left.as_ref()), out);
                collect_epistemic_allowed_numbers(std::slice::from_ref(right.as_ref()), out);
            }
            ThoughtNode::Conditional { cond, then_branch } => {
                collect_epistemic_allowed_numbers(std::slice::from_ref(cond.as_ref()), out);
                collect_epistemic_allowed_numbers(std::slice::from_ref(then_branch.as_ref()), out);
            }
            ThoughtNode::NamedConcept { .. } | ThoughtNode::CodeEdit { .. } => {}
        }
    }
}

fn ir_has_conditional(nodes: &[ThoughtNode]) -> bool {
    nodes.iter().any(|n| match n {
        ThoughtNode::Conditional { .. } => true,
        ThoughtNode::Sequence(items) => ir_has_conditional(items),
        ThoughtNode::Unfold { children, .. } => ir_has_conditional(children),
        ThoughtNode::Causal { cause, effect } => {
            ir_has_conditional(std::slice::from_ref(cause.as_ref()))
                || ir_has_conditional(std::slice::from_ref(effect.as_ref()))
        }
        ThoughtNode::Contrast { left, right } => {
            ir_has_conditional(std::slice::from_ref(left.as_ref()))
                || ir_has_conditional(std::slice::from_ref(right.as_ref()))
        }
        _ => false,
    })
}

fn ir_has_causal(nodes: &[ThoughtNode]) -> bool {
    nodes.iter().any(|n| match n {
        ThoughtNode::Causal { .. } => true,
        ThoughtNode::Sequence(items) => ir_has_causal(items),
        ThoughtNode::Unfold { children, .. } => ir_has_causal(children),
        ThoughtNode::Conditional { cond, then_branch } => {
            ir_has_causal(std::slice::from_ref(cond.as_ref()))
                || ir_has_causal(std::slice::from_ref(then_branch.as_ref()))
        }
        ThoughtNode::Contrast { left, right } => {
            ir_has_causal(std::slice::from_ref(left.as_ref()))
                || ir_has_causal(std::slice::from_ref(right.as_ref()))
        }
        _ => false,
    })
}

fn find_leaked_ir_tag(trimmed: &str, ir: &ThoughtIR) -> Option<&'static str> {
    const MARKERS: &[&str] = &[
        "(thought ",
        "(speak ",
        "(prop ",
        "(unfold ",
        "(causal ",
        "(contrast ",
        "(epistemic ",
        ":act ",
        ":link ",
        ":reg ",
        ":verbatim ",
        ":strict-verbatim",
        ":pol ",
        ":conf ",
        ":subj ",
        ":obj ",
        ":pred ",
        "<ir>",
        "</ir>",
        "<ctx>",
        "</ctx>",
        "recall-episode",
        "describe-plan",
        "verify-polarity",
        "explain-cause",
        "reconcile-belief",
        "ask-clarification",
        "acknowledge-teach",
        "acknowledge-correction",
        "express-affect",
        "share-affect",
        "social-greeting",
        "follow-up-elaborate",
    ];
    let lower = trimmed.to_lowercase();
    let verbatim_lower: Vec<String> = ir.verbatim_spans.iter().map(|s| s.to_lowercase()).collect();
    MARKERS
        .iter()
        .copied()
        .find(|&marker| lower.contains(marker) && !verbatim_lower.iter().any(|v| v.contains(marker)))
}

fn word_matches_grounded_stem(tok_folded: &str, grounded_folded_words: &HashSet<String>) -> bool {
    if grounded_folded_words.contains(tok_folded) {
        return true;
    }
    grounded_folded_words.iter().any(|g| {
        (g.len() >= 4 && tok_folded.starts_with(g.as_str()) && tok_folded.len() <= g.len() + 4)
            || (tok_folded.len() >= 4
                && g.starts_with(tok_folded)
                && g.len() <= tok_folded.len() + 4)
            || (g.len() >= 5
                && tok_folded.len() >= 5
                && g.chars()
                    .zip(tok_folded.chars())
                    .take_while(|(a, b)| a == b)
                    .count()
                    >= 4)
    })
}

fn is_german_common_noun_context(
    prev_tok_lower: Option<&str>,
    tok: &str,
    tok_folded: &str,
    grounded_folded_words: &HashSet<String>,
) -> bool {
    if tok.eq_ignore_ascii_case("Deutsch")
        || word_matches_grounded_stem(tok_folded, grounded_folded_words)
    {
        return true;
    }
    if [
        "ung", "heit", "keit", "nis", "schaft", "tät", "tat", "ismus", "lücke", "lucke",
    ]
    .iter()
    .any(|suf| tok_folded.ends_with(suf) && tok_folded.len() > suf.len() + 2)
    {
        return true;
    }
    if let Some(prev) = prev_tok_lower {
        if matches!(
            prev,
            "der"
                | "die"
                | "das"
                | "den"
                | "dem"
                | "des"
                | "ein"
                | "eine"
                | "einen"
                | "einem"
                | "einer"
                | "eines"
                | "kein"
                | "keine"
                | "keinen"
                | "keinem"
                | "keiner"
                | "dieser"
                | "diese"
                | "dieses"
                | "jeder"
                | "jede"
                | "jedes"
                | "alle"
                | "meine"
                | "meiner"
                | "seine"
                | "ihre"
        ) {
            return true;
        }
        // Lowercase German inflected adjective before a noun (e.g. "ruhiger Tonlage", "genauen Ziels").
        let is_preposition = matches!(
            prev,
            "laut" | "nach" | "uber" | "über" | "unter" | "gegen" | "durch" | "ohne"
        );
        if !is_preposition
            && prev.chars().next().is_some_and(|c| c.is_lowercase())
            && prev.chars().count() >= 4
            && ["e", "en", "er", "es", "em"].iter().any(|s| prev.ends_with(s))
        {
            return true;
        }
    }
    false
}

/// Checks whether `realized_text` faithfully reflects `ir`:
/// 1. Polarity verification (`VerifyPolarity` enforces leading yes/no agreement via
///    `LeveltSelfMonitor::check_polarity_faithfulness`; declarative `Answer`/`Assert` nodes
///    with `expected_polarity: Some(true)` reject negation inversions without requiring a
///    leading `"Yes"`),
/// 2. Required `ir.verbatim_spans` presence (diacritic-tolerant),
/// 3. Detection of injected mid-sentence capitalized proper nouns or numeric literals absent
///    from semantic grounding spans (German noun-context aware, without S-expr tag pollution),
/// 4. Structural checks: leaked IR tags, dropped conditional/causal connectives,
///    `AcknowledgeTeach` role inversions, and excessive ungrounded lowercase content.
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

    if ir.speech_act == ThoughtSpeechAct::EmitCodeEdit {
        let mut missing_spans = Vec::new();
        for sp in ir.collect_grounding_spans() {
            let s = sp.trim();
            if !s.is_empty() && !trimmed.contains(s) {
                missing_spans.push(s.to_string());
            }
        }
        if !missing_spans.is_empty() {
            warnings.push(format!(
                "missing code identifiers: [{}]",
                missing_spans.join(", ")
            ));
        }
        let leaked_tag = find_leaked_ir_tag(trimmed, ir);
        if let Some(tag) = leaked_tag {
            warnings.push(format!("leaked raw IR tag: {tag}"));
        }
        let faithful = missing_spans.is_empty() && leaked_tag.is_none();
        return FaithfulnessReport {
            faithful,
            polarity_ok: true,
            missing_spans,
            extra_entities: Vec::new(),
            warnings,
        };
    }

    let eff_pol = ir.effective_polarity();
    let has_mixed_pol = ir.nodes.iter().any(node_allows_declarative_negation)
        && ir.nodes.iter().any(|n| matches!(n, ThoughtNode::Proposition { polarity: true, .. }));
    let polarity_ok = if has_mixed_pol {
        true
    } else if ir.speech_act == ThoughtSpeechAct::VerifyPolarity {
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
    let folded_text = fold_diacritics_lower(trimmed);
    let mut missing_spans = Vec::new();
    for sp in &ir.verbatim_spans {
        let s = sp.trim();
        if s.is_empty() {
            continue;
        }
        let s_lower = s.to_lowercase();
        let s_folded = fold_diacritics_lower(s);
        if !lower_text.contains(&s_lower) && !folded_text.contains(&s_folded) {
            missing_spans.push(s.to_string());
        }
    }
    if !missing_spans.is_empty() {
        warnings.push(format!("missing verbatim spans: [{}]", missing_spans.join(", ")));
    }

    // Build grounded word & number sets strictly from semantic grounding spans (NOT S-expr tags).
    let mut grounded_spans = ir.collect_grounding_spans();
    grounded_spans.extend(ir.verbatim_spans.iter().cloned());
    let mut grounded_folded_words: HashSet<String> = HashSet::new();
    let mut allowed_numbers: HashSet<String> = HashSet::new();
    for sp in &grounded_spans {
        for raw in sp.split(|c: char| !c.is_alphanumeric() && c != '.' && c != ',') {
            let t = raw.trim_matches(|c: char| !c.is_alphanumeric());
            if t.is_empty() {
                continue;
            }
            if t.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',')
                && t.chars().any(|c| c.is_ascii_digit())
            {
                allowed_numbers.insert(t.to_string());
                allowed_numbers.insert(t.replace(',', "."));
            } else {
                grounded_folded_words.insert(fold_diacritics_lower(t));
            }
        }
    }
    collect_epistemic_allowed_numbers(&ir.nodes, &mut allowed_numbers);

    let is_de = ir.target_lang.as_str().eq_ignore_ascii_case("de");
    let mut extra_entities = Vec::new();
    let mut at_sentence_start = true;
    let mut prev_tok_lower: Option<String> = None;
    for raw_tok in trimmed.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'' && c != '.' && c != ',');
        let tok_clean = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'');
        let ends_sentence = raw_tok.ends_with('.') || raw_tok.ends_with('!') || raw_tok.ends_with('?');
        if tok_clean.is_empty() {
            if ends_sentence {
                at_sentence_start = true;
                prev_tok_lower = None;
            }
            continue;
        }
        let is_number = tok
            .chars()
            .all(|c| c.is_ascii_digit() || c == '.' || c == ',')
            && tok.chars().any(|c| c.is_ascii_digit());
        if is_number {
            let norm_num = tok_clean.replace(',', ".");
            if !allowed_numbers.contains(tok_clean)
                && !allowed_numbers.contains(&norm_num)
                && !extra_entities.iter().any(|e: &String| e == tok_clean)
            {
                extra_entities.push(tok_clean.to_string());
            }
            at_sentence_start = ends_sentence;
            prev_tok_lower = Some(tok_clean.to_lowercase());
            continue;
        }
        let tok_folded = fold_diacritics_lower(tok_clean);
        let first_is_upper = tok_clean.chars().next().is_some_and(|c| c.is_uppercase());
        if first_is_upper
            && !at_sentence_start
            && tok_clean.chars().count() >= 2
            && !is_allowed_capitalized_common_word(tok_clean)
            && !word_matches_grounded_stem(&tok_folded, &grounded_folded_words)
            && !(is_de
                && is_german_common_noun_context(
                    prev_tok_lower.as_deref(),
                    tok_clean,
                    &tok_folded,
                    &grounded_folded_words,
                ))
            && !extra_entities
                .iter()
                .any(|e: &String| e.eq_ignore_ascii_case(tok_clean))
        {
            extra_entities.push(tok_clean.to_string());
        }
        at_sentence_start = ends_sentence;
        prev_tok_lower = if ends_sentence {
            None
        } else {
            Some(tok_clean.to_lowercase())
        };
    }
    if !extra_entities.is_empty() {
        warnings.push(format!(
            "possible injected entities/numbers: [{}]",
            extra_entities.join(", ")
        ));
    }

    // Structural faithfulness checks.
    let mut structural_ok = true;
    if let Some(tag) = find_leaked_ir_tag(trimmed, ir) {
        structural_ok = false;
        warnings.push(format!("leaked ThoughtIR tag: '{tag}'"));
    }

    let text_folded_words: Vec<String> = folded_text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect();
    let lang = ir.target_lang.as_str();

    if ir_has_conditional(&ir.nodes) {
        let has_cond = text_folded_words.iter().any(|w| match lang {
            "pt" => matches!(w.as_str(), "se" | "quando" | "caso" | "entao"),
            "es" => matches!(w.as_str(), "si" | "cuando" | "caso" | "entonces"),
            "de" => matches!(w.as_str(), "wenn" | "falls" | "sobald" | "dann" | "sofern"),
            _ => matches!(w.as_str(), "if" | "when" | "whenever" | "should" | "then" | "once"),
        });
        if !has_cond {
            structural_ok = false;
            warnings.push("missing conditional connective".to_string());
        }
    }

    if ir_has_causal(&ir.nodes) {
        let has_causal = text_folded_words.iter().any(|w| match lang {
            "pt" => matches!(
                w.as_str(),
                "causa" | "causou" | "causam" | "provoca" | "leva" | "resulta" | "porque" | "devido" | "gera" | "faz" | "portanto"
            ),
            "es" => matches!(
                w.as_str(),
                "causa" | "causo" | "causan" | "provoca" | "lleva" | "resulta" | "porque" | "debido" | "genera" | "hace"
            ),
            "de" => matches!(
                w.as_str(),
                "verursacht" | "fuhrt" | "bewirkt" | "ergibt" | "weil" | "durch" | "lost" | "erzeugt" | "daher" | "deshalb"
            ),
            _ => matches!(
                w.as_str(),
                "cause" | "causes" | "caused" | "leads" | "lead" | "led" | "results" | "result" | "makes" | "make" | "made" | "because" | "due" | "triggers" | "produces" | "creates" | "therefore"
            ),
        });
        if !has_causal {
            structural_ok = false;
            warnings.push("missing causal connective".to_string());
        }
    }

    if ir.speech_act == ThoughtSpeechAct::AcknowledgeTeach {
        let has_teach_inversion = text_folded_words.iter().any(|w| {
            matches!(
                w.as_str(),
                "teach"
                    | "teaches"
                    | "teaching"
                    | "ensino"
                    | "ensina"
                    | "ensinar"
                    | "enseno"
                    | "ensena"
                    | "ensenar"
                    | "lehre"
                    | "lehrt"
                    | "lehren"
                    | "unterrichten"
            ) && !word_matches_grounded_stem(w, &grounded_folded_words)
        });
        if has_teach_inversion {
            structural_ok = false;
            warnings.push("speech-act role inversion (AcknowledgeTeach realized as teaching)".to_string());
        }
    }

    if ir.speech_act != ThoughtSpeechAct::EmitCodeEdit {
        let grounded_content_count = grounded_folded_words
            .iter()
            .filter(|w| w.chars().count() >= 4)
            .count()
            .max(1);
        let ungrounded_long = text_folded_words
            .iter()
            .filter(|w| w.chars().count() >= 6)
            .filter(|w| !word_matches_grounded_stem(w, &grounded_folded_words))
            .filter(|w| {
                !matches!(
                    w.as_str(),
                    "actually" | "however" | "because" | "therefore" | "compared"
                        | "difference" | "similar" | "together" | "confirm" | "clarify"
                        | "clarification" | "question" | "remember" | "recalled" | "discussed"
                        | "talking" | "earlier" | "feeling" | "currently" | "uncertain"
                        | "certain" | "missing" | "unknown" | "statement" | "understand"
                        | "understood" | "embora" | "enquanto" | "entanto" | "diferenca"
                        | "comparado" | "lembro" | "pergunta" | "entendi" | "certeza"
                        | "incerteza" | "sentindo" | "realidad" | "embargo" | "mientras"
                        | "diferencia" | "recuerdo" | "entiendo" | "incertidumbre"
                        | "eigentlich" | "jedoch" | "wahrend" | "unterschied" | "erinnere"
                        | "klarstellung" | "unsicherheit" | "verstanden" | "aussage"
                        | "empfindung" | "erkenntnis" | "tonlage" | "wissenslucke"
                        | "bezuglich" | "betragt"
                )
            })
            .count();
        if ungrounded_long > grounded_content_count * 2 + 4 {
            structural_ok = false;
            warnings.push(format!(
                "excess ungrounded content tokens ({ungrounded_long} > {})",
                grounded_content_count * 2 + 4
            ));
        }

        // Reject obvious mid-sentence truncations ending on a dangling function word.
        let ends_terminal = trimmed.ends_with('.')
            || trimmed.ends_with('!')
            || trimmed.ends_with('?')
            || trimmed.ends_with('"');
        if !ends_terminal {
            if let Some(last_word) = trimmed
                .split_whitespace()
                .last()
                .map(|w| fold_diacritics_lower(w.trim_matches(|c: char| !c.is_alphanumeric())))
                .filter(|w| !w.is_empty())
            {
                if matches!(
                    last_word.as_str(),
                    "like" | "of" | "to" | "for" | "with" | "in" | "on" | "at"
                        | "the" | "a" | "an" | "and" | "or" | "but" | "that" | "which"
                        | "as" | "by" | "from" | "into" | "de" | "do" | "da" | "em"
                        | "para" | "com" | "por" | "que" | "e" | "ou" | "en" | "con"
                        | "y" | "o" | "und" | "oder" | "mit" | "fur" | "der" | "die"
                        | "das" | "ein" | "eine"
                ) {
                    structural_ok = false;
                    warnings.push(format!("truncated mid-sentence (ends with '{last_word}')"));
                }
            }
        }
    }

    let faithful = polarity_ok && missing_spans.is_empty() && extra_entities.is_empty() && structural_ok;
    FaithfulnessReport {
        faithful,
        polarity_ok,
        missing_spans,
        extra_entities,
        warnings,
    }
}

/// Verifies a realized sentence against a [`SpeakIntent`] v2 (`M138`):
/// - Exact span match ONLY on `intent.strict_verbatim` (proper names, numbers, code, nonces).
/// - Stem/lemma/diacritic-insensitive grounding on ordinary concepts (allows articles & inflection).
/// - Zero lowercase scaffolding token cap (allows warm, idiomatic conversational phrasing).
/// - Keeps strict guards on polarity, extra proper entities/numbers, tag leaks, connectives,
///   and `AcknowledgeTeach` role inversions.
pub fn verify_speak_intent_faithfulness(
    intent: &SpeakIntent,
    realized_text: &str,
) -> FaithfulnessReport {
    let mut ir = intent.to_thought_ir();
    ir.verbatim_spans = intent.strict_verbatim.clone();
    // Allow numbers/proper names present in the read-only `<ctx>` prefix without flagging extra-entity.
    if let Some(cue) = intent.context.user_cue.as_deref() {
        for raw in cue.split_whitespace() {
            let tok = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '.');
            if tok.chars().any(|c| c.is_ascii_digit()) {
                ir.nodes.push(ThoughtNode::NamedConcept {
                    id: ConceptId(0),
                    surface: tok.to_string(),
                });
            }
        }
    }
    let _ = SpeakAct::Greet;
    let mut rep = verify_realization_faithfulness(&ir, realized_text);
    // Ordinary-concept lemma recall check for propositional / contrastive SpeakActs so dropped
    // non-verbatim concepts (e.g. "cat", "mammal", "water") are caught and trigger Levelt repair.
    if matches!(
        intent.act,
        SpeakAct::Answer
            | SpeakAct::Elaborate
            | SpeakAct::VerifyPolarity
            | SpeakAct::CompareShared
            | SpeakAct::CompareDifference
            | SpeakAct::ExplainCause
            | SpeakAct::StateConditional
            | SpeakAct::AcknowledgeCorrection
            | SpeakAct::AcknowledgeTeach
    ) {
        let mut ordinary_concepts: Vec<String> = Vec::new();
        fn collect_ordinary_concepts(node: &ThoughtNode, out: &mut Vec<String>) {
            match node {
                ThoughtNode::Proposition {
                    subject, object, ..
                } => {
                    for side in [subject.as_ref(), object.as_ref()] {
                        if let ThoughtNode::NamedConcept { surface, .. } = side {
                            out.push(surface.clone());
                        } else {
                            collect_ordinary_concepts(side, out);
                        }
                    }
                }
                ThoughtNode::Contrast { left, right } => {
                    collect_ordinary_concepts(left, out);
                    collect_ordinary_concepts(right, out);
                }
                ThoughtNode::NamedConcept { surface, .. } => {
                    out.push(surface.clone());
                }
                _ => {}
            }
        }
        for n in &intent.nodes {
            collect_ordinary_concepts(n, &mut ordinary_concepts);
        }
        let text_words: HashSet<String> = realized_text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(fold_diacritics_lower)
            .collect();
        for surf in ordinary_concepts {
            let trimmed_s = surf.trim();
            let lc = trimmed_s.to_lowercase();
            if matches!(
                lc.as_str(),
                "you"
                    | "i"
                    | "me"
                    | "it"
                    | "this"
                    | "that"
                    | "greeting"
                    | "user"
                    | "speaker"
                    | "você"
                    | "voce"
                    | "eu"
                    | "tú"
                    | "tu"
                    | "yo"
                    | "du"
                    | "ich"
            ) {
                continue;
            }
            if trimmed_s.chars().filter(|c| c.is_alphabetic()).count() < 3 {
                continue;
            }
            let toks: Vec<String> = trimmed_s
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| t.chars().count() >= 3)
                .map(fold_diacritics_lower)
                .collect();
            if toks.is_empty() {
                continue;
            }
            let matched = toks.iter().any(|t| {
                word_matches_grounded_stem(t, &text_words)
                    || (t.len() == 3
                        && text_words
                            .iter()
                            .any(|tw| tw.starts_with(t.as_str()) && tw.len() <= 5))
            });
            if !matched {
                if !rep
                    .missing_spans
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(trimmed_s))
                {
                    rep.missing_spans.push(trimmed_s.to_string());
                }
                rep.faithful = false;
                rep.warnings
                    .push(format!("dropped ordinary concept: '{trimmed_s}'"));
            }
        }
    }
    // Language-specific ungrounded concrete-noun check (ONLY on Compare*, VerifyPolarity,
    // AcknowledgeTeach — never on Empathize, Answer, or EmitCodeEdit).
    if matches!(
        intent.act,
        SpeakAct::CompareShared
            | SpeakAct::CompareDifference
            | SpeakAct::VerifyPolarity
            | SpeakAct::AcknowledgeTeach
    ) {
        let lang = intent.target_lang.as_str();
        let mut grounded_words: HashSet<String> = HashSet::new();
        for sp in intent
            .collect_grounding_spans()
            .into_iter()
            .chain(intent.strict_verbatim.iter().cloned())
        {
            for raw in sp.split(|c: char| !c.is_alphanumeric()) {
                if !raw.is_empty() {
                    grounded_words.insert(fold_diacritics_lower(raw));
                }
            }
        }
        let is_generic_framing = |w: &str| -> bool {
            matches!(
                w,
                "type" | "kind" | "sort" | "form" | "part" | "bit" | "lot" | "way"
                    | "example" | "thing" | "fact" | "member" | "group" | "class"
                    | "category" | "feature" | "trait" | "property" | "difference"
                    | "similarity" | "topic" | "concept" | "term" | "word" | "detail"
                    | "point" | "time" | "creature" | "animal" | "mammal" | "species"
                    | "good" | "great" | "nice" | "little" | "small" | "large"
                    | "very" | "much" | "more" | "less" | "certain" | "specific"
                    | "particular" | "similar" | "different" | "common" | "shared"
                    | "known" | "single" | "pair" | "couple" | "tipo" | "forma" | "parte"
                    | "exemplo" | "coisa" | "fato" | "pouco" | "membro" | "grupo"
                    | "classe" | "categoria" | "diferenca" | "semelhanca" | "ejemplo"
                    | "cosa" | "hecho" | "poco" | "miembro" | "clase" | "art" | "teil"
                    | "beispiel" | "ding" | "gruppe" | "klasse" | "unterschied"
                    | "bisschen" | "wenig"
            )
        };
        let is_lang_indef = |art: &str| -> bool {
            match lang {
                "pt" => matches!(art, "um" | "uma"),
                "es" => matches!(art, "un" | "una"),
                "de" => matches!(art, "ein" | "eine" | "einen"),
                _ => matches!(art, "a" | "an"),
            }
        };
        let mut check_cand = |cand_raw: &str| {
            let cand = cand_raw.trim_matches(|c: char| !c.is_alphanumeric());
            if cand.chars().count() < 4 || !cand.chars().all(|c| c.is_alphabetic()) {
                return;
            }
            let folded = fold_diacritics_lower(cand);
            if word_matches_grounded_stem(&folded, &grounded_words) || is_generic_framing(&folded) {
                return;
            }
            if !rep
                .extra_entities
                .iter()
                .any(|e: &String| e.eq_ignore_ascii_case(cand))
            {
                rep.extra_entities.push(cand.to_string());
                rep.faithful = false;
                rep.warnings
                    .push(format!("ungrounded concrete noun: '{cand}'"));
            }
        };
        let raw_words: Vec<&str> = realized_text.split_whitespace().collect();
        for pair in raw_words.windows(2) {
            let art = pair[0]
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            if is_lang_indef(&art) {
                check_cand(pair[1]);
            }
        }
        if lang == "en" {
            for tri in raw_words.windows(3) {
                let w0 = tri[0]
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase();
                let w1 = tri[1]
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase();
                if matches!(w0.as_str(), "type" | "kind" | "sort" | "form" | "bit" | "example")
                    && w1 == "of"
                {
                    check_cand(tri[2]);
                }
            }
        }
    }
    // Reject greeting-introduction carryover on location-only AcknowledgeTeach sentences.
    if intent.act == SpeakAct::AcknowledgeTeach {
        let has_located_in = intent.nodes.iter().any(|n| {
            matches!(n, ThoughtNode::Proposition { predicate_label, .. } if predicate_label == "located-in")
        });
        let has_name_is = intent.nodes.iter().any(|n| {
            matches!(n, ThoughtNode::Proposition { predicate_label, .. } if predicate_label == "name-is")
        });
        if has_located_in && !has_name_is {
            let lc = realized_text.to_lowercase();
            if lc.contains("nice to meet")
                || lc.contains("prazer em conhecer")
                || lc.contains("mucho gusto")
                || lc.contains("freut mich")
            {
                rep.faithful = false;
                rep.warnings
                    .push("greeting-introduction carryover on location fact".to_string());
            }
        }
    }
    rep
}

/// Structured failure reason emitted by [`MouthCycleMonitor`] (`M143-3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouthMonitorReason {
    PolarityMismatch,
    MissingVerbatimSpan,
    ExtraEntity,
    DoomLoop3Gram,
    ControlTagLeak,
    OpenerRepeat,
    StructuralIssue,
    LexicalGibberish,
}

/// Lightweight `< 5 ms` CPU round-trip report produced by [`MouthCycleMonitor::inspect`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MouthCycleMonitorReport {
    pub passed: bool,
    pub hard_passed: bool,
    #[serde(default)]
    pub reasons: Vec<MouthMonitorReason>,
    pub latency_us: u64,
    pub doom_loop_detected: bool,
    pub tag_leak_detected: bool,
    pub opener_repeat_detected: bool,
    pub polarity_mismatch: bool,
    pub faithfulness: FaithfulnessReport,
}

/// Quarantined pinpoint failure record consumed by `M143-4` likelihood-locked FTPO (`R-378`).
/// Never written to `AssociativeMemory` and never mints concepts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtpoFailureExample {
    pub prefix_ids: Vec<u16>,
    pub output_ids: Vec<u16>,
    pub fail_pos: usize,
    pub rejected_token_id: u16,
    #[serde(default)]
    pub preferred_token_ids: Vec<u16>,
    #[serde(default)]
    pub reasons: Vec<MouthMonitorReason>,
    pub lang: String,
    pub act: String,
    pub rejected_text: String,
    #[serde(default)]
    pub repaired_text: Option<String>,
}

/// Cumulative runtime telemetry for the default-on [`MouthCycleMonitor`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MouthMonitorStats {
    pub inspected: usize,
    pub hard_failures: usize,
    pub retries_triggered: usize,
    pub retries_recovered: usize,
    pub doom_loops: usize,
    pub tag_leaks: usize,
    pub opener_repeats: usize,
    pub total_monitor_us: u64,
}

/// Default-on pure-CPU (`< 5 ms`, zero GPU, zero memory writes) post-realization monitor (`M143-3`).
pub struct MouthCycleMonitor;

impl MouthCycleMonitor {
    const LEAK_MARKERS: &'static [&'static str] = &[
        "<ir>",
        "</ir>",
        "<out>",
        "<ctx>",
        "</ctx>",
        "<bos>",
        "<eos>",
        "(thought ",
        "(speak ",
        ":act ",
        ":lang ",
        ":verbatim ",
    ];

    /// Inspects a realized utterance against its [`SpeakIntent`] in `< 1 ms` CPU time.
    pub fn inspect(intent: &SpeakIntent, realized_text: &str) -> MouthCycleMonitorReport {
        let t0 = Instant::now();
        let faithfulness = verify_speak_intent_faithfulness(intent, realized_text);
        let tag_leak_detected = Self::detect_control_tag_leak(realized_text);
        let doom_loop_detected = if intent.act == SpeakAct::EmitCodeEdit {
            false
        } else {
            Self::detect_doom_loop_3gram(realized_text)
        };
        let opener_repeat_detected = if matches!(
            intent.act,
            SpeakAct::VerifyPolarity | SpeakAct::EmitCodeEdit
        ) {
            false
        } else {
            Self::detect_opener_repeat(realized_text, &intent.context.prev_spoken)
        };
        let polarity_mismatch = !faithfulness.polarity_ok;

        let mut reasons = Vec::new();
        if polarity_mismatch {
            reasons.push(MouthMonitorReason::PolarityMismatch);
        }
        if !faithfulness.missing_spans.is_empty() {
            reasons.push(MouthMonitorReason::MissingVerbatimSpan);
        }
        if !faithfulness.extra_entities.is_empty() {
            reasons.push(MouthMonitorReason::ExtraEntity);
        }
        if doom_loop_detected {
            reasons.push(MouthMonitorReason::DoomLoop3Gram);
        }
        if tag_leak_detected {
            reasons.push(MouthMonitorReason::ControlTagLeak);
        }
        if opener_repeat_detected {
            reasons.push(MouthMonitorReason::OpenerRepeat);
        }
        if !faithfulness.faithful
            && !polarity_mismatch
            && faithfulness.missing_spans.is_empty()
            && faithfulness.extra_entities.is_empty()
        {
            reasons.push(MouthMonitorReason::StructuralIssue);
        }

        let hard_passed = faithfulness.faithful && !doom_loop_detected && !tag_leak_detected;
        let passed = hard_passed && !opener_repeat_detected;
        let latency_us = t0.elapsed().as_micros() as u64;

        MouthCycleMonitorReport {
            passed,
            hard_passed,
            reasons,
            latency_us,
            doom_loop_detected,
            tag_leak_detected,
            opener_repeat_detected,
            polarity_mismatch,
            faithfulness,
        }
    }

    pub fn detect_control_tag_leak(text: &str) -> bool {
        let lc = text.to_lowercase();
        Self::LEAK_MARKERS.iter().any(|m| lc.contains(m))
    }

    pub fn detect_doom_loop_3gram(text: &str) -> bool {
        let words: Vec<String> = text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(fold_diacritics_lower)
            .filter(|w| !w.chars().all(|c| c.is_ascii_digit()))
            .collect();
        if words.len() >= 3 {
            // Flag any single word repeated >= 3 consecutive times.
            for win in words.windows(3) {
                if win[0] == win[1] && win[1] == win[2] {
                    return true;
                }
            }
        }
        if words.len() >= 4 {
            let mut counts: std::collections::HashMap<(&str, &str, &str), usize> =
                std::collections::HashMap::new();
            for win in words.windows(3) {
                let entry = counts
                    .entry((win[0].as_str(), win[1].as_str(), win[2].as_str()))
                    .or_insert(0);
                *entry += 1;
                if *entry >= 2 {
                    return true;
                }
            }
        }
        false
    }

    pub fn detect_opener_repeat(text: &str, prev_spoken: &[String]) -> bool {
        let Some(cur) = normalized_two_word_opener(text) else {
            return false;
        };
        prev_spoken.iter().any(|prev| {
            normalized_two_word_opener(prev).is_some_and(|p| p == cur)
        })
    }
}

fn normalized_two_word_opener(text: &str) -> Option<(String, String)> {
    let mut it = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(fold_diacritics_lower);
    let w0 = it.next()?;
    let w1 = it.next()?;
    Some((w0, w1))
}

/// Finds the first token divergence index `(fail_pos, rejected_token_id, preferred_token_ids)`
/// between a rejected output sequence and its repaired preferred sequence (`M143-3` / `M143-4`).
pub fn locate_ftpo_fail_pos(rejected_ids: &[u16], preferred_ids: &[u16]) -> (usize, u16, Vec<u16>) {
    let min_len = rejected_ids.len().min(preferred_ids.len());
    for i in 0..min_len {
        if rejected_ids[i] != preferred_ids[i] {
            let pref = vec![preferred_ids[i]];
            return (i, rejected_ids[i], pref);
        }
    }
    if rejected_ids.len() > min_len {
        return (min_len, rejected_ids[min_len], Vec::new());
    }
    if preferred_ids.len() > min_len {
        return (
            min_len,
            rejected_ids.last().copied().unwrap_or(0),
            vec![preferred_ids[min_len]],
        );
    }
    (0, rejected_ids.first().copied().unwrap_or(0), Vec::new())
}

/// Builds natural, template-free system/user prompts for Option 2 (`LocalBrocaRealizer`) on a
/// [`SpeakIntent`] v2 (`M138`).
pub fn build_speak_intent_prompts(intent: &SpeakIntent) -> (String, String) {
    let lang_name = match intent.target_lang.as_str() {
        "pt" => "Portuguese",
        "es" => "Spanish",
        "de" => "German",
        _ => "English",
    };
    let system = format!(
        "You are the speech-realization module (Broca) of a cognitive architecture. \
        Turn the structured (speak ...) intent into EXACTLY ONE natural, fluent, idiomatic everyday sentence in {lang_name}. \
        Use proper articles, contractions, capitalization, and natural gender/case/plural inflection on ordinary nouns and verbs. \
        Connect smoothly to prev: in <ctx> when present (using pronouns or natural transitions). \
        Copy ONLY strings listed in :strict-verbatim EXACTLY character-for-character. \
        Never add facts, entities, numbers, or opinions not grounded in the intent. \
        Match :tone and :gap faithfully (never say calm if :gap is strained or fatigued). \
        Output ONLY the single sentence, with zero tags, quotes, or explanations."
    );
    let mut user = String::new();
    if let Some(ctx) = intent.context.to_ctx_prefix() {
        user.push_str(&format!("<ctx> {ctx} </ctx>\n"));
    }
    user.push_str(&format!("<ir> {} </ir>", intent.to_sexpr()));
    (system, user)
}

fn is_allowed_capitalized_common_word(tok: &str) -> bool {
    matches!(
        tok,
        "I" | "I'm"
            | "I've"
            | "I'll"
            | "I'd"
            | "Yes"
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

    fn realize_speak_intent(
        &self,
        intent: &SpeakIntent,
    ) -> Result<RealizedUtterance, WorkspaceError> {
        let t0 = Instant::now();
        let (system, user) = build_speak_intent_prompts(intent);
        let timeout = Duration::from_millis(self.config.timeout_ms.max(100));
        let res = match &self.config.endpoint {
            LocalBrocaEndpoint::HttpOpenAiCompat { addr, path, model } => {
                call_local_openai_broca(addr, path, model, &system, &user, self.config.max_tokens, timeout)
            }
            LocalBrocaEndpoint::UnixSocket(sock_path) => {
                call_local_unix_broca(sock_path, &system, &user, self.config.max_tokens, timeout)
            }
        };
        match res {
            Ok(raw_text) => {
                let text = strip_think_tags(&raw_text);
                let faithfulness = verify_speak_intent_faithfulness(intent, &text);
                Ok(RealizedUtterance {
                    text,
                    language: intent.target_lang.clone(),
                    backend: ThoughtRealizerBackend::LocalBrocaLlm,
                    latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    faithfulness,
                    fallback_reason: None,
                })
            }
            Err(err) if self.config.fallback_to_debug_sexpr => {
                let mut fb = ThoughtIrDebugRealizer.realize(&intent.to_thought_ir())?;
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

pub(crate) fn call_local_openai_broca(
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
        .take(MAX_BROCA_RESPONSE_BYTES + 1)
        .read_to_end(&mut raw_resp)
        .map_err(|e| format!("http read failed: {e}"))?;
    if raw_resp.len() as u64 > MAX_BROCA_RESPONSE_BYTES {
        return Err(format!(
            "HTTP response exceeded {MAX_BROCA_RESPONSE_BYTES} byte limit"
        ));
    }
    let resp_str = String::from_utf8_lossy(&raw_resp);
    let (headers, raw_body) = resp_str
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (missing header separator)".to_string())?;
    let status_line = headers.lines().next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status_code) {
        return Err(format!("HTTP broca returned non-2xx status '{status_line}'"));
    }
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
    let mut reader = BufReader::new(stream.take(MAX_BROCA_RESPONSE_BYTES + 1));
    let mut resp_line = String::new();
    let n = reader
        .read_line(&mut resp_line)
        .map_err(|e| format!("unix read failed: {e}"))?;
    if n as u64 > MAX_BROCA_RESPONSE_BYTES {
        return Err(format!(
            "unix response exceeded {MAX_BROCA_RESPONSE_BYTES} byte limit"
        ));
    }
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
    pub multi_step_trajectories: u64,
    pub think_more_sketches_accepted: u64,
    pub inner_voice_reentries: u64,
}

/// Realizes a sequential [`TurnSpeechPlan`] sentence-by-sentence (`M111` + `M138`),
/// threading `prev_spoken` into `<ctx>` AND re-encoding each emitted clause as quarantined
/// [`InnerVoiceInputPipeline::encode_clause_imagination`] (`is_imagination = true`, `M67`)
/// to advance a read-only `16`-slot `JEPA-2` working-memory trace (`zero_mem_writes = true`).
/// Quarantined read-only `InnerVoice` re-entry encoding for a single realized clause (`M140-3`).
///
/// Always passes through [`InnerVoiceInputPipeline::encode_clause_imagination`] and checks
/// `is_imagination == true && modality == ModalityId::inner_voice()`. Prefers the frozen
/// `ContextualTextEncoder` on the realized prose, falling back to a read-only centroid of
/// resolved utterance tokens (so wording differences steer `live_slots` even in compact CPU
/// tests without an external encoder) and finally `intent.collect_grounding_spans()`.
pub fn encode_inner_voice_quarantined_anchor(
    engine: &CognitiveEngine,
    intent: &SpeakIntent,
    ut: &RealizedUtterance,
) -> Option<Vec<f32>> {
    let trimmed = ut.text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let dim = engine.workspace_config().dim.max(1);
    let iv_in = crate::inner_voice::InnerVoiceInputPipeline::new();
    let iv_input = iv_in.encode_clause_imagination(ut.language.clone(), trimmed.to_string(), dim);
    let is_quarantined = matches!(
        &iv_input,
        neuroaxis_core::SensoryInput::PerceptualFrame(f)
            if f.is_imagination && f.modality == neuroaxis_core::ModalityId::inner_voice()
    );
    if !is_quarantined {
        return None;
    }
    let z_enc = engine
        .contextual_text_encoder()
        .and_then(|enc| {
            enc.encode_sentences(&[trimmed.to_string()], engine.device())
                .ok()
        })
        .and_then(|mut vs| vs.pop())
        .filter(|v| v.len() == dim && neuroaxis_core::l2_norm(v) > 1e-6)
        .map(|v| neuroaxis_core::l2_normalize(&v));
    if z_enc.is_some() {
        return z_enc;
    }
    let mem = engine.memory();
    let mut acc = vec![0.0f32; dim];
    let mut hits = 0usize;
    for raw_tok in trimmed.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some(&(cid, _)) = mem.resolve_lexeme(&ut.language, tok).first() {
            if let Some(emb) = mem.concept_embedding(mem.canonical_id(cid)) {
                if emb.len() == dim && neuroaxis_core::l2_norm(emb) > 1e-6 {
                    for (a, &e) in acc.iter_mut().zip(emb.iter()) {
                        *a += e;
                    }
                    hits += 1;
                }
            }
        }
    }
    if hits > 0 && neuroaxis_core::l2_norm(&acc) > 1e-6 {
        return Some(neuroaxis_core::l2_normalize(&acc));
    }
    let mut span_acc = vec![0.0f32; dim];
    let mut span_hits = 0usize;
    for sp in intent.collect_grounding_spans() {
        if let Some(&(cid, _)) = mem.resolve_lexeme(&intent.target_lang, &sp).first() {
            if let Some(emb) = mem.concept_embedding(mem.canonical_id(cid)) {
                if emb.len() == dim && neuroaxis_core::l2_norm(emb) > 1e-6 {
                    for (a, &e) in span_acc.iter_mut().zip(emb.iter()) {
                        *a += e;
                    }
                    span_hits += 1;
                }
            }
        }
    }
    (span_hits > 0 && neuroaxis_core::l2_norm(&span_acc) > 1e-6)
        .then(|| neuroaxis_core::l2_normalize(&span_acc))
}

pub fn realize_speak_plan_reentrant_readonly(
    realizer: &dyn ThoughtIrRealizer,
    engine: &CognitiveEngine,
    plan: &TurnSpeechPlan,
    on_sentence: &mut dyn FnMut(usize, &SpeakIntent, &RealizedUtterance),
) -> Result<(Vec<RealizedUtterance>, Vec<Vec<f32>>), WorkspaceError> {
    let dim = engine.workspace_config().dim.max(1);
    let num_slots = engine.workspace_config().num_slots.max(1);
    let slots_flat = engine.cached_slots_flat();
    let mut live_slots: Vec<Vec<f32>> = (0..num_slots)
        .map(|s| {
            let start = s * dim;
            let end = start + dim;
            if end <= slots_flat.len() {
                slots_flat[start..end].to_vec()
            } else {
                vec![0.0f32; dim]
            }
        })
        .collect();
    let mut anchors: Vec<Vec<f32>> = Vec::new();
    let uts = realizer.realize_speak_plan_streaming(plan, &mut |idx, intent, ut| {
        if let Some(zen) = encode_inner_voice_quarantined_anchor(engine, intent, ut) {
            crate::discourse_director::advance_clause_slots_quarantined(
                &mut live_slots,
                &zen,
                Some(engine.model()),
                engine.device(),
            );
            anchors.push(zen);
        }
        on_sentence(idx, intent, ut);
    })?;
    Ok((uts, anchors))
}

/// Adapter registering any [`ThoughtIrRealizer`] behind `DecoderRegistry`
/// on `DecoderChannelKind::TextVocoder` (Invariant 5 — zero changes to `output_router_512d.bpk`).
pub struct ThoughtIrRoutedDecoder {
    id: DecoderId,
    realizer: Box<dyn ThoughtIrRealizer>,
    listener_id: Option<ConceptId>,
    latest_slot: Option<Arc<Mutex<Option<RealizedUtterance>>>>,
    vocoder_slot: Option<Arc<Mutex<Option<TalkerOutput>>>>,
    mental_sketchpad: crate::multimodal_monitor::MentalSketchpad,
    sketch_renderer: Option<crate::discourse_director::ThinkMoreSketchRenderer>,
    last_trajectory: Option<crate::discourse_planner::ThoughtTrajectorySummary>,
    last_inner_voice_anchors: Vec<Vec<f32>>,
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
            mental_sketchpad: crate::multimodal_monitor::MentalSketchpad::default(),
            sketch_renderer: None,
            last_trajectory: None,
            last_inner_voice_anchors: Vec::new(),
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

    pub fn with_sketch_renderer(
        mut self,
        renderer: crate::discourse_director::ThinkMoreSketchRenderer,
    ) -> Self {
        self.sketch_renderer = Some(renderer);
        self
    }

    pub fn last_trajectory(
        &self,
    ) -> Option<crate::discourse_planner::ThoughtTrajectorySummary> {
        self.last_trajectory
    }

    pub fn last_inner_voice_anchors(&self) -> &[Vec<f32>] {
        &self.last_inner_voice_anchors
    }

    pub fn stats(&self) -> &ThoughtIrDecoderStats {
        &self.stats
    }
}

fn combine_realized_utterances(
    uts: Vec<RealizedUtterance>,
    default_lang: &LanguageTag,
) -> RealizedUtterance {
    let mut parts = Vec::new();
    let mut latency_ms = 0.0f32;
    let mut faithful = true;
    let mut polarity_ok = true;
    let mut missing_spans = Vec::new();
    let mut extra_entities = Vec::new();
    let mut warnings = Vec::new();
    let mut fallback_reason = None;
    let language = uts
        .first()
        .map(|u| u.language.clone())
        .unwrap_or_else(|| default_lang.clone());
    let backend = uts
        .first()
        .map(|u| u.backend)
        .unwrap_or(ThoughtRealizerBackend::DedicatedNeuralRealizer);
    for u in uts {
        let t = u.text.trim();
        if !t.is_empty() {
            parts.push(t.to_string());
        }
        latency_ms += u.latency_ms;
        if !u.faithfulness.faithful {
            faithful = false;
        }
        if !u.faithfulness.polarity_ok {
            polarity_ok = false;
        }
        missing_spans.extend(u.faithfulness.missing_spans);
        extra_entities.extend(u.faithfulness.extra_entities);
        warnings.extend(u.faithfulness.warnings);
        if fallback_reason.is_none() {
            fallback_reason = u.fallback_reason;
        }
    }
    RealizedUtterance {
        text: parts.join(" "),
        language,
        backend,
        latency_ms,
        faithfulness: FaithfulnessReport {
            faithful,
            polarity_ok,
            missing_spans,
            extra_entities,
            warnings,
        },
        fallback_reason,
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
        let plan_is_direct_ack = packet
            .thought
            .telemetry
            .turn_speech_plan
            .as_ref()
            .is_some_and(|p| {
                p.speak_intents().any(|it| {
                    matches!(
                        it.act,
                        neuroaxis_core::SpeakAct::AcknowledgeTeach
                            | neuroaxis_core::SpeakAct::AcknowledgeCorrection
                    )
                })
            });
        let use_interleaved = engine.discourse_director().is_some()
            && !plan_is_direct_ack
            && (packet.thought.telemetry.turn_speech_plan.is_none()
                || engine.last_qa_result().is_some());
        let realized_res = if use_interleaved {
            crate::discourse_planner::plan_and_realize_turn_reentrant_readonly(
                engine,
                &packet.thought,
                "",
                self.listener_id,
                Some(&mut self.mental_sketchpad),
                self.sketch_renderer.as_mut(),
                self.realizer.as_ref(),
                &mut |_, _, _| {},
            )
            .map(|inter| {
                if inter.trajectory.summary.steps_taken > 1
                    || inter.trajectory.summary.think_more_count > 0
                {
                    self.stats.multi_step_trajectories =
                        self.stats.multi_step_trajectories.saturating_add(1);
                }
                self.stats.think_more_sketches_accepted = self
                    .stats
                    .think_more_sketches_accepted
                    .saturating_add(inter.trajectory.summary.sketches_accepted as u64);
                self.stats.inner_voice_reentries = self
                    .stats
                    .inner_voice_reentries
                    .saturating_add(inter.inner_voice_anchors.len() as u64);
                self.last_inner_voice_anchors = inter.inner_voice_anchors;
                self.last_trajectory = Some(inter.trajectory.summary);
                if !inter.utterances.is_empty() {
                    combine_realized_utterances(inter.utterances, &packet.thought.preferred_lang)
                } else {
                    match self.realizer.realize(&inter.trajectory.ir) {
                        Ok(u) => u,
                        Err(_) => combine_realized_utterances(
                            Vec::new(),
                            &packet.thought.preferred_lang,
                        ),
                    }
                }
            })
        } else if let Some(ref plan) = packet.thought.telemetry.turn_speech_plan {
            if plan.speak_intents().next().is_some() {
                if let Some(summary) = engine.last_thought_trajectory() {
                    if summary.steps_taken > 1 || summary.think_more_count > 0 {
                        self.stats.multi_step_trajectories =
                            self.stats.multi_step_trajectories.saturating_add(1);
                    }
                    self.stats.think_more_sketches_accepted = self
                        .stats
                        .think_more_sketches_accepted
                        .saturating_add(summary.sketches_accepted as u64);
                    self.last_trajectory = Some(summary);
                }
                realize_speak_plan_reentrant_readonly(
                    self.realizer.as_ref(),
                    engine,
                    plan,
                    &mut |_, _, _| {},
                )
                .map(|(uts, anchors)| {
                    self.stats.inner_voice_reentries = self
                        .stats
                        .inner_voice_reentries
                        .saturating_add(anchors.len() as u64);
                    self.last_inner_voice_anchors = anchors;
                    combine_realized_utterances(uts, &packet.thought.preferred_lang)
                })
            } else if let Some(ref prebuilt) = packet.thought.telemetry.thought_ir {
                self.realizer.realize(prebuilt)
            } else {
                let planned = crate::discourse_planner::plan_thought_ir_trajectory_for_thought(
                    engine,
                    &packet.thought,
                    "",
                    self.listener_id,
                    Some(&mut self.mental_sketchpad),
                    self.sketch_renderer.as_mut(),
                );
                if planned.summary.steps_taken > 1 || planned.summary.think_more_count > 0 {
                    self.stats.multi_step_trajectories =
                        self.stats.multi_step_trajectories.saturating_add(1);
                }
                self.stats.think_more_sketches_accepted = self
                    .stats
                    .think_more_sketches_accepted
                    .saturating_add(planned.summary.sketches_accepted as u64);
                self.last_trajectory = Some(planned.summary);
                if planned.plan.speak_intents().next().is_some() {
                    realize_speak_plan_reentrant_readonly(
                        self.realizer.as_ref(),
                        engine,
                        &planned.plan,
                        &mut |_, _, _| {},
                    )
                    .map(|(uts, anchors)| {
                        self.stats.inner_voice_reentries = self
                            .stats
                            .inner_voice_reentries
                            .saturating_add(anchors.len() as u64);
                        self.last_inner_voice_anchors = anchors;
                        combine_realized_utterances(uts, &packet.thought.preferred_lang)
                    })
                } else {
                    self.realizer.realize(&planned.ir)
                }
            }
        } else if let Some(ref prebuilt) = packet.thought.telemetry.thought_ir {
            if let Some(summary) = engine.last_thought_trajectory() {
                if summary.steps_taken > 1 || summary.think_more_count > 0 {
                    self.stats.multi_step_trajectories =
                        self.stats.multi_step_trajectories.saturating_add(1);
                }
                self.stats.think_more_sketches_accepted = self
                    .stats
                    .think_more_sketches_accepted
                    .saturating_add(summary.sketches_accepted as u64);
                self.last_trajectory = Some(summary);
            }
            self.realizer.realize(prebuilt)
        } else {
            let planned = crate::discourse_planner::plan_thought_ir_trajectory_for_thought(
                engine,
                &packet.thought,
                "",
                self.listener_id,
                Some(&mut self.mental_sketchpad),
                self.sketch_renderer.as_mut(),
            );
            if planned.summary.steps_taken > 1 || planned.summary.think_more_count > 0 {
                self.stats.multi_step_trajectories =
                    self.stats.multi_step_trajectories.saturating_add(1);
            }
            self.stats.think_more_sketches_accepted = self
                .stats
                .think_more_sketches_accepted
                .saturating_add(planned.summary.sketches_accepted as u64);
            self.last_trajectory = Some(planned.summary);
            if planned.plan.speak_intents().next().is_some() {
                realize_speak_plan_reentrant_readonly(
                    self.realizer.as_ref(),
                    engine,
                    &planned.plan,
                    &mut |_, _, _| {},
                )
                .map(|(uts, anchors)| {
                    self.stats.inner_voice_reentries = self
                        .stats
                        .inner_voice_reentries
                        .saturating_add(anchors.len() as u64);
                    self.last_inner_voice_anchors = anchors;
                    combine_realized_utterances(uts, &packet.thought.preferred_lang)
                })
            } else {
                self.realizer.realize(&planned.ir)
            }
        };
        match realized_res {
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
        let skills_before = engine.memory().concept_programs().procedural_skill_count();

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
                aleatoric_spread: 0.0,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 1.0,
                timestamp_unix_secs: 0,
                router_gates: vec![(DecoderChannelKind::TextVocoder, 0.9)],
                is_inner_voice: false,
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
                thought_ir: Some(ir.clone()),
                turn_speech_plan: None,
                contrast_correction: None,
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
        assert_eq!(engine.memory().concept_programs().procedural_skill_count(), skills_before);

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

    #[test]
    fn m126_portless_loopback_normalization_http_status_and_size_bounds() {
        for (input, expected_addr) in [
            ("http://127.0.0.1/v1", "127.0.0.1:80"),
            ("http://localhost/v1", "localhost:80"),
            ("http://[::1]/v1", "[::1]:80"),
            ("http://127.0.0.1:13305/v1", "127.0.0.1:13305"),
        ] {
            let ep = LocalBrocaEndpoint::parse_local_spec(input, "m").unwrap();
            match ep {
                LocalBrocaEndpoint::HttpOpenAiCompat { addr, .. } => {
                    assert_eq!(addr, expected_addr, "input={input}");
                }
                _ => panic!("expected HttpOpenAiCompat"),
            }
        }
        for bad in [
            "http://127.0.0.1:0/v1",
            "http://127.0.0.1:abc/v1",
            "http://127.0.0.1:/v1",
            "http://[::1]junk/v1",
        ] {
            assert!(
                LocalBrocaEndpoint::parse_local_spec(bad, "m").is_err(),
                "expected error for {bad}"
            );
        }

        // HTTP 500 error status must fail cleanly.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let t = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 5\r\nConnection: close\r\n\r\nerror";
            let _ = s.write_all(resp.as_bytes());
        });
        let ep = LocalBrocaEndpoint::parse_local_spec(&format!("http://{addr}"), "m").unwrap();
        let mut cfg = LocalBrocaConfig::for_endpoint(ep);
        cfg.fallback_to_debug_sexpr = false;
        let realizer = LocalBrocaRealizer::new(cfg);
        let ir = ThoughtIR::default();
        assert!(realizer.realize(&ir).is_err());
        t.join().unwrap();

        // Oversized HTTP response (> MAX_BROCA_RESPONSE_BYTES) must be rejected.
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let t2 = thread::spawn(move || {
            let (mut s, _) = listener2.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            let body_len = (MAX_BROCA_RESPONSE_BYTES + 128) as usize;
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {body_len}\r\nConnection: close\r\n\r\n"
            );
            let _ = s.write_all(head.as_bytes());
            let chunk = vec![b'a'; 65536];
            let mut sent = 0usize;
            while sent < body_len {
                let n = (body_len - sent).min(chunk.len());
                if s.write_all(&chunk[..n]).is_err() {
                    break;
                }
                sent += n;
            }
        });
        let ep2 = LocalBrocaEndpoint::parse_local_spec(&format!("http://{addr2}"), "m").unwrap();
        let mut cfg2 = LocalBrocaConfig::for_endpoint(ep2);
        cfg2.fallback_to_debug_sexpr = false;
        let realizer2 = LocalBrocaRealizer::new(cfg2);
        let err = realizer2.realize(&ir).unwrap_err().to_string();
        assert!(err.contains("byte limit"), "unexpected err: {err}");
        t2.join().unwrap();
    }

    #[test]
    fn m126_verifier_german_nouns_diacritics_ir_leaks_conditionals_and_role_inversions() {
        // 1. German common nouns must not false-positive, while injected proper nouns still do.
        let rec_de = ThoughtIR {
            speech_act: ThoughtSpeechAct::ReconcileBelief,
            target_lang: LanguageTag::new("de"),
            nodes: vec![ThoughtNode::Contrast {
                left: Box::new(ThoughtNode::Proposition {
                    predicate: ConceptId(1),
                    predicate_label: "ist".to_string(),
                    subject: Box::new(ThoughtNode::NamedConcept { id: ConceptId(2), surface: "wal".to_string() }),
                    object: Box::new(ThoughtNode::NamedConcept { id: ConceptId(3), surface: "fisch".to_string() }),
                    polarity: false,
                    confidence: 0.97,
                }),
                right: Box::new(ThoughtNode::Proposition {
                    predicate: ConceptId(1),
                    predicate_label: "ist".to_string(),
                    subject: Box::new(ThoughtNode::NamedConcept { id: ConceptId(2), surface: "wal".to_string() }),
                    object: Box::new(ThoughtNode::NamedConcept { id: ConceptId(4), surface: "tier".to_string() }),
                    polarity: true,
                    confidence: 0.98,
                }),
            }],
            verbatim_spans: vec!["wal".to_string(), "fisch".to_string(), "tier".to_string()],
            ..Default::default()
        };
        let r_de = verify_realization_faithfulness(
            &rec_de,
            "Die Aussage, dass ein Wal ein Fisch ist, ist nicht wahr. Die Aussage, dass ein Wal ein Tier ist, ist wahr.",
        );
        assert!(r_de.extra_entities.is_empty(), "false positive DE entities: {:?}", r_de.extra_entities);

        let clr_de = ThoughtIR {
            speech_act: ThoughtSpeechAct::AskClarification,
            target_lang: LanguageTag::new("de"),
            nodes: vec![ThoughtNode::EpistemicState {
                known: false,
                uncertainty: 0.72,
                gap: Some("genaues ziel".to_string()),
            }],
            ..Default::default()
        };
        let r_clr = verify_realization_faithfulness(
            &clr_de,
            "Ich frage nach Klarstellung. Das genaue Ziel ist nicht bekannt. Die Unsicherheit beträgt 0,72. Es gibt eine Wissenslücke bezüglich des genauen Ziels.",
        );
        assert!(r_clr.extra_entities.is_empty(), "false positive DE clr entities: {:?}", r_clr.extra_entities);

        let aff_de = ThoughtIR {
            speech_act: ThoughtSpeechAct::ExpressAffect,
            target_lang: LanguageTag::new("de"),
            nodes: vec![ThoughtNode::EpistemicState {
                known: true,
                uncertainty: 0.08,
                gap: Some("calm".to_string()),
            }],
            ..Default::default()
        };
        let r_aff = verify_realization_faithfulness(
            &aff_de,
            "Ich äußere eine Empfindung auf Deutsch in ruhiger Tonlage. Die Erkenntnis ist wahr, mit einer Unsicherheit von 0,08, und der Ton ist ruhig.",
        );
        assert!(r_aff.extra_entities.is_empty(), "false positive DE aff entities: {:?}", r_aff.extra_entities);

        // Injected proper noun in DE still flagged!
        let bad_de = verify_realization_faithfulness(
            &rec_de,
            "Ein Wal ist kein Fisch laut Plato in Berlin.",
        );
        assert!(bad_de.extra_entities.iter().any(|e| e == "Plato"));
        assert!(bad_de.extra_entities.iter().any(|e| e == "Berlin"));

        // 2. Diacritic-tolerant verbatim span matching (cmp_es).
        let cmp_es = ThoughtIR {
            speech_act: ThoughtSpeechAct::Compare,
            target_lang: LanguageTag::new("es"),
            nodes: vec![ThoughtNode::Contrast {
                left: Box::new(ThoughtNode::NamedConcept { id: ConceptId(1), surface: "cedro".to_string() }),
                right: Box::new(ThoughtNode::NamedConcept { id: ConceptId(2), surface: "pino".to_string() }),
            }],
            verbatim_spans: vec!["cedro".to_string(), "pino".to_string(), "arbol".to_string()],
            ..Default::default()
        };
        let r_es = verify_realization_faithfulness(&cmp_es, "cedro es un árbol, pino es un árbol.");
        assert!(r_es.missing_spans.is_empty(), "missing={:?}", r_es.missing_spans);
        assert!(r_es.faithful, "warnings={:?}", r_es.warnings);

        // 3. Leaked IR tag detection (epi_en).
        let epi_en = ThoughtIR {
            speech_act: ThoughtSpeechAct::RecallEpisode,
            target_lang: LanguageTag::en(),
            nodes: vec![ThoughtNode::Sequence(vec![
                ThoughtNode::NamedConcept { id: ConceptId(1), surface: "lantern".to_string() },
                ThoughtNode::NamedConcept { id: ConceptId(2), surface: "harbor".to_string() },
            ])],
            verbatim_spans: vec!["lantern".to_string(), "harbor".to_string()],
            ..Default::default()
        };
        assert!(!verify_realization_faithfulness(&epi_en, "recall-episode: lantern harbor").faithful);
        assert!(verify_realization_faithfulness(&epi_en, "I remember lantern harbor.").faithful);

        // 4. Dropped conditional connective (cond_en).
        let cond_en = ThoughtIR {
            speech_act: ThoughtSpeechAct::Assert,
            target_lang: LanguageTag::en(),
            nodes: vec![ThoughtNode::Conditional {
                cond: Box::new(ThoughtNode::NamedConcept { id: ConceptId(1), surface: "pressure rises".to_string() }),
                then_branch: Box::new(ThoughtNode::NamedConcept { id: ConceptId(2), surface: "open valve".to_string() }),
            }],
            verbatim_spans: vec!["pressure rises".to_string(), "open valve".to_string()],
            ..Default::default()
        };
        assert!(!verify_realization_faithfulness(&cond_en, "pressure rises open valve").faithful);
        assert!(verify_realization_faithfulness(&cond_en, "If pressure rises, open valve.").faithful);

        // 5. AcknowledgeTeach role inversion (teach_pt).
        let teach_pt = ThoughtIR {
            speech_act: ThoughtSpeechAct::AcknowledgeTeach,
            target_lang: LanguageTag::new("pt"),
            nodes: vec![ThoughtNode::Proposition {
                predicate: ConceptId(1),
                predicate_label: "learned".to_string(),
                subject: Box::new(ThoughtNode::NamedConcept { id: ConceptId(2), surface: "cobalto".to_string() }),
                object: Box::new(ThoughtNode::NamedConcept { id: ConceptId(3), surface: "metal".to_string() }),
                polarity: true,
                confidence: 1.0,
            }],
            verbatim_spans: vec!["cobalto".to_string(), "metal".to_string()],
            expected_polarity: Some(true),
            ..Default::default()
        };
        assert!(!verify_realization_faithfulness(&teach_pt, "Eu reconheço e ensino o cobalto metal.").faithful);
        assert!(verify_realization_faithfulness(&teach_pt, "Entendi que cobalto é metal.").faithful);

        // 6. Excess lowercase hallucination on VerifyPolarity.
        let vp_en = ThoughtIR {
            speech_act: ThoughtSpeechAct::VerifyPolarity,
            target_lang: LanguageTag::en(),
            nodes: vec![ThoughtNode::Proposition {
                predicate: ConceptId(1),
                predicate_label: "is".to_string(),
                subject: Box::new(ThoughtNode::NamedConcept { id: ConceptId(2), surface: "pyrite".to_string() }),
                object: Box::new(ThoughtNode::NamedConcept { id: ConceptId(3), surface: "gold".to_string() }),
                polarity: false,
                confidence: 0.95,
            }],
            verbatim_spans: vec!["pyrite".to_string(), "gold".to_string()],
            expected_polarity: Some(false),
            ..Default::default()
        };
        assert!(!verify_realization_faithfulness(
            &vp_en,
            "No, pyrite is not gold because ancient medieval merchants forged shimmering counterfeit trinkets inside volcanic caverns.",
        ).faithful);
    }

    #[test]
    fn m109_thought_ir_routed_decoder_runs_trajectory_and_sketchpad_without_vocoder() {
        use crate::discourse_director::{DiscourseDirector, DiscourseDirectorConfig};
        use crate::multimodal_monitor::{
            MultimodalCandidateScore, MultimodalMonitorDecision, SketchModality,
        };
        use crate::output_router::{HostOutputRouterCache, OutputRouterConfig, OutputRouterModule};
        use neuroaxis_core::{
            AffectSnapshot, EpochTelemetry, LanguageTag, PartOfSpeech, PolicyActionKind,
            RuntimeMemoryStats, SemanticCategory, SemanticRelationKind, ThoughtState,
            deterministic_unit_vec,
        };
        use neuroaxis_memory::{AssociativeMemory, RelationSource};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dev = burn::prelude::Device::flex();
        let dim = 64;
        let lang = LanguageTag::en();
        let mut mem = AssociativeMemory::new(dim);
        let water = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(701, dim),
                None,
                0,
            )
            .expect("water");
        mem.bind_lexeme_hebbian("water", lang.clone(), water, 0.95);
        mem.set_canonical_label(water, lang.clone(), "water");
        let liquid = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(702, dim),
                None,
                0,
            )
            .expect("liquid");
        mem.bind_lexeme_hebbian("liquid", lang.clone(), liquid, 0.95);
        mem.set_canonical_label(liquid, lang.clone(), "liquid");
        mem.learn_relation_with_source(
            water,
            SemanticRelationKind::Hypernym,
            liquid,
            0.0,
            0,
            RelationSource::HumanDirect,
        );
        let target_z = mem.concept_embedding(water).expect("water emb").to_vec();

        let wcfg = crate::model::WorkspaceConfig {
            dim,
            num_slots: 4,
            ..crate::model::WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&wcfg, &dev);
        let mut engine = CognitiveEngine::new(model, mem, wcfg, dev.clone());

        let r_cfg = OutputRouterConfig::for_dim(dim);
        let r_mod = OutputRouterModule::new(&r_cfg, &dev);
        let mut vis_router =
            HostOutputRouterCache::from_module(&r_mod, r_cfg).expect("vis router");
        let mut vis_bias = [0.0f32; neuroaxis_core::NUM_DECODER_CHANNELS];
        vis_bias[DecoderChannelKind::VisualImagination.index()] = 12.0;
        vis_router.head_b_mut_for_test().copy_from_slice(&vis_bias);
        engine.set_output_router(Some(vis_router));

        let mut dir = DiscourseDirector::new(
            &DiscourseDirectorConfig {
                dim,
                num_slots: 4,
                hidden_dim: 32,
                max_horizon: 6,
                num_actions: 3,
            },
            &dev,
        );
        dir.force_action_for_test(0, &dev);
        engine = engine.with_discourse_director(dir);

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let tz_cb = target_z.clone();
        let mut dec = ThoughtIrRoutedDecoder::new(
            "test_debug_realizer",
            Box::new(ThoughtIrDebugRealizer),
        )
        .with_sketch_renderer(Box::new(move |modality, _slots, _tz, seed| {
            calls_cb.fetch_add(1, Ordering::SeqCst);
            assert_eq!(modality, SketchModality::Visual);
            MultimodalMonitorDecision {
                winner: Some((
                    (vec![0.1, 0.2, 0.3], tz_cb.clone()),
                    MultimodalCandidateScore {
                        index: 0,
                        seed,
                        cycle_cosine: 0.92,
                        signal_quality_ok: true,
                        rejected_reason: None,
                    },
                )),
                scores: Vec::new(),
                candidates_evaluated: 1,
                rejected: false,
                elapsed_ms: 0.1,
            }
        }));

        let packet = RoutedOutputPacket {
            epoch: 5,
            decoder_id: DecoderId::new("test_debug_realizer"),
            channel: DecoderChannelKind::TextVocoder,
            gate_prob: 0.9,
            workspace_summary: target_z.clone(),
            context_state: target_z.clone(),
            active_concepts: vec![(water, "water".to_string(), 1.0)],
            recalled_associations: Vec::new(),
            thought: ThoughtState {
                epoch: 5,
                elapsed_ms: 0,
                step_latency_ms: 0.0,
                preferred_lang: lang,
                is_idle: false,
                idle_streak: 0,
                sleep_cycles: 0,
                telemetry: EpochTelemetry {
                    epoch: 5,
                    input_summary: "water".to_string(),
                    active_concepts: vec![(water, "water".to_string(), 1.0)],
                    recalled_associations: Vec::new(),
                    workspace_energy: 0.5,
                    slot_energies: Vec::new(),
                    prediction_surprise: 0.1,
                    active_specialists: Vec::new(),
                    active_dynamic_specialists: Vec::new(),
                    policy_probs: [
                        (PolicyActionKind::InternalRuminate, 0.1),
                        (PolicyActionKind::FocusAssociation, 0.1),
                        (PolicyActionKind::StoreEpisode, 0.1),
                        (PolicyActionKind::EmitConceptualResponse, 0.7),
                    ],
                    free_energy: 0.0,
                    epistemic_dispersion: 0.75,
                    aleatoric_spread: 0.0,
                    elapsed_dt_secs: 0.1,
                    subjective_time_density: 1.0,
                    timestamp_unix_secs: 0,
                    router_gates: Vec::new(),
                    is_inner_voice: false,
                    is_imagination: false,
                    affect: AffectSnapshot::default(),
                    thought_ir: None,
                    turn_speech_plan: None,
                    contrast_correction: None,
                    actions: Vec::new(),
                },
                context_state: target_z,
                memory_stats: RuntimeMemoryStats::default(),
            },
        };

        dec.on_routed(&packet, &engine);
        assert_eq!(dec.stats().realized_count, 1);
        assert_eq!(dec.stats().multi_step_trajectories, 1);
        assert_eq!(dec.stats().think_more_sketches_accepted, 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let traj = dec.last_trajectory().expect("recorded trajectory");
        assert!(traj.used_director);
        assert!(traj.think_more_count >= 1);
    }

    #[test]
    fn m138_verify_speak_intent_faithfulness_checks() {
        let intent = SpeakIntent {
            schema_version: neuroaxis_core::SPEAK_INTENT_SCHEMA_VERSION,
            act: SpeakAct::Answer,
            target_lang: LanguageTag::new("en"),
            link: neuroaxis_core::DiscourseLink::Start,
            register: neuroaxis_core::SpeechRegister::Conversational,
            affect_tone_hint: neuroaxis_core::AffectToneHint::default(),
            expected_polarity: Some(true),
            nodes: vec![ThoughtNode::Proposition {
                predicate: ConceptId(0),
                predicate_label: "chase".into(),
                subject: Box::new(ThoughtNode::NamedConcept {
                    id: ConceptId(1),
                    surface: "dog".into(),
                }),
                object: Box::new(ThoughtNode::NamedConcept {
                    id: ConceptId(2),
                    surface: "cat".into(),
                }),
                confidence: 0.9,
                polarity: true,
            }],
            strict_verbatim: vec!["Zynthor".into()],
            context: neuroaxis_core::SpeakContext {
                user_cue: Some("What about Zynthor?".into()),
                ..Default::default()
            },
            epoch: 3,
            ..Default::default()
        };

        // Inflected prose with strict verbatim preserved passes.
        let ok = verify_speak_intent_faithfulness(&intent, "Actually, the dogs are chasing Zynthor's cats.");
        assert!(ok.faithful, "expected faithful, got: {:?}", ok.warnings);

        // Polarity flip fails.
        let neg = verify_speak_intent_faithfulness(&intent, "The dogs do not chase Zynthor's cats.");
        assert!(!neg.polarity_ok || !neg.faithful, "expected polarity flip failure: {neg:?}");

        // Dropped strict-verbatim nonce fails.
        let miss = verify_speak_intent_faithfulness(&intent, "The dogs chase the cats.");
        assert!(!miss.faithful, "expected missing strict-verbatim failure: {miss:?}");
        assert!(miss.missing_spans.iter().any(|s| s == "Zynthor"));

        // Extra proper entity fails.
        let extra = verify_speak_intent_faithfulness(&intent, "In Berlin, the dogs chase Zynthor's cats.");
        assert!(!extra.faithful && !extra.extra_entities.is_empty(), "expected extra entity failure: {extra:?}");

        // Tag leak fails.
        let leak = verify_speak_intent_faithfulness(&intent, "<ctx> The dogs chase Zynthor's cats. </ir>");
        assert!(!leak.faithful, "expected tag leak failure: {leak:?}");

        // Audit #2: Dropped ordinary concept fails even when strict_verbatim is satisfied.
        let dropped = verify_speak_intent_faithfulness(&intent, "The dogs are chasing Zynthor.");
        assert!(!dropped.faithful, "expected dropped ordinary concept failure: {dropped:?}");
        assert!(dropped.missing_spans.iter().any(|s| s == "cat"));
    }

    #[test]
    fn m138b_audit_routed_decoder_uses_turn_speech_plan_and_streaming_preserves_prev_spoken() {
        struct RecordingRealizer {
            seen_prev: Mutex<Vec<Vec<String>>>,
        }
        impl ThoughtIrRealizer for RecordingRealizer {
            fn name(&self) -> &str {
                "recording_realizer"
            }
            fn backend_kind(&self) -> ThoughtRealizerBackend {
                ThoughtRealizerBackend::DebugSexpr
            }
            fn realize(&self, _ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError> {
                panic!("on_routed must use realize_speak_intent when turn_speech_plan is present")
            }
            fn realize_speak_intent(
                &self,
                intent: &SpeakIntent,
            ) -> Result<RealizedUtterance, WorkspaceError> {
                self.seen_prev
                    .lock()
                    .unwrap()
                    .push(intent.context.prev_spoken.clone());
                let text = if intent.act == SpeakAct::Greet {
                    "Hello there.".to_string()
                } else {
                    "I feel calm.".to_string()
                };
                Ok(RealizedUtterance {
                    text,
                    language: intent.target_lang.clone(),
                    backend: ThoughtRealizerBackend::DebugSexpr,
                    latency_ms: 1.5,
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

        let rec = RecordingRealizer {
            seen_prev: Mutex::new(Vec::new()),
        };
        let it1 = SpeakIntent {
            act: SpeakAct::Greet,
            target_lang: LanguageTag::en(),
            context: neuroaxis_core::SpeakContext {
                user_cue: None,
                prev_spoken: vec!["Prior turn.".to_string()],
            },
            ..Default::default()
        };
        let it2 = SpeakIntent {
            act: SpeakAct::ShareAffect,
            target_lang: LanguageTag::en(),
            context: neuroaxis_core::SpeakContext {
                user_cue: None,
                prev_spoken: vec!["Prior turn.".to_string()],
            },
            ..Default::default()
        };
        let plan = TurnSpeechPlan {
            steps: vec![
                neuroaxis_core::ThoughtStepAction::Speak(it1),
                neuroaxis_core::ThoughtStepAction::Speak(it2),
                neuroaxis_core::ThoughtStepAction::Yield,
            ],
        };
        let mut captured = Vec::new();
        let _ = rec
            .realize_speak_plan_streaming(&plan, &mut |_, _, ut| captured.push(ut.text.clone()))
            .expect("streaming ok");
        let seen = rec.seen_prev.lock().unwrap();
        assert_eq!(seen[0], vec!["Prior turn.".to_string()]);
        assert_eq!(
            seen[1],
            vec!["Prior turn.".to_string(), "Hello there.".to_string()]
        );

        let voc_slot = Arc::new(Mutex::new(None));
        let lat_slot = Arc::new(Mutex::new(None));
        let mut dec = ThoughtIrRoutedDecoder::new(
            "rec",
            Box::new(RecordingRealizer {
                seen_prev: Mutex::new(Vec::new()),
            }),
        )
        .with_vocoder_slot(Arc::clone(&voc_slot))
        .with_latest_slot(Arc::clone(&lat_slot));
        let cfg = WorkspaceConfig {
            dim: 16,
            ..WorkspaceConfig::default()
        };
        let dev = burn::tensor::Device::flex();
        let engine = CognitiveEngine::new(
            WorkspaceModel::new(&cfg, &dev),
            AssociativeMemory::new(16),
            cfg,
            dev,
        );
        let packet = RoutedOutputPacket {
            epoch: 7,
            decoder_id: DecoderId::new("rec"),
            channel: DecoderChannelKind::TextVocoder,
            gate_prob: 0.9,
            workspace_summary: vec![0.0; 16],
            context_state: vec![0.0; 16],
            active_concepts: Vec::new(),
            recalled_associations: Vec::new(),
            thought: ThoughtState {
                epoch: 7,
                elapsed_ms: 0,
                step_latency_ms: 0.0,
                preferred_lang: LanguageTag::en(),
                is_idle: false,
                idle_streak: 0,
                sleep_cycles: 0,
                telemetry: EpochTelemetry {
                    epoch: 7,
                    input_summary: "test".to_string(),
                    active_concepts: Vec::new(),
                    recalled_associations: Vec::new(),
                    workspace_energy: 0.0,
                    slot_energies: Vec::new(),
                    prediction_surprise: 0.0,
                    active_specialists: Vec::new(),
                    active_dynamic_specialists: Vec::new(),
                    policy_probs: [
                        (PolicyActionKind::InternalRuminate, 0.0),
                        (PolicyActionKind::FocusAssociation, 0.0),
                        (PolicyActionKind::StoreEpisode, 0.0),
                        (PolicyActionKind::EmitConceptualResponse, 1.0),
                    ],
                    free_energy: 0.0,
                    epistemic_dispersion: 0.0,
                    aleatoric_spread: 0.0,
                    elapsed_dt_secs: 0.1,
                    subjective_time_density: 1.0,
                    timestamp_unix_secs: 0,
                    router_gates: Vec::new(),
                    is_inner_voice: false,
                    is_imagination: false,
                    affect: neuroaxis_core::AffectSnapshot::default(),
                    thought_ir: None,
                    turn_speech_plan: Some(plan),
                    contrast_correction: None,
                    actions: Vec::new(),
                },
                context_state: vec![0.0; 16],
                memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
            },
        };
        dec.on_routed(&packet, &engine);
        let voc = voc_slot.lock().unwrap().clone().expect("vocoder slot");
        assert_eq!(voc.text, "Hello there. I feel calm.");
        assert!((voc.latency_ms - 3.0).abs() < 1e-4);
    }

    #[test]
    fn reentrant_inner_voice_advances_quarantined_slots_with_zero_memory_writes() {
        use neuroaxis_core::{
            DiscourseLink, PartOfSpeech, SemanticCategory, SpeakAct, SpeakIntent, SpeechRegister,
            ThoughtStepAction,
        };

        struct FixedTwoSentenceRealizer;
        impl ThoughtIrRealizer for FixedTwoSentenceRealizer {
            fn name(&self) -> &str {
                "fixed2"
            }
            fn backend_kind(&self) -> ThoughtRealizerBackend {
                ThoughtRealizerBackend::DebugSexpr
            }
            fn realize(&self, ir: &ThoughtIR) -> Result<RealizedUtterance, WorkspaceError> {
                Ok(RealizedUtterance {
                    text: ir.to_sexpr(),
                    language: ir.target_lang.clone(),
                    backend: ThoughtRealizerBackend::DebugSexpr,
                    latency_ms: 1.0,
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
            fn realize_speak_intent(
                &self,
                intent: &SpeakIntent,
            ) -> Result<RealizedUtterance, WorkspaceError> {
                let text = if intent.link == DiscourseLink::Start {
                    "Copper is a metal.".to_string()
                } else {
                    "Copper conducts heat.".to_string()
                };
                Ok(RealizedUtterance {
                    text,
                    language: intent.target_lang.clone(),
                    backend: ThoughtRealizerBackend::DebugSexpr,
                    latency_ms: 1.0,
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

        let dim = 16;
        let cfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let dev = burn::tensor::Device::flex();
        let mut mem = AssociativeMemory::new(dim);
        let mut emb_copper = vec![0.0f32; dim];
        emb_copper[0] = 1.0;
        let mut emb_metal = vec![0.0f32; dim];
        emb_metal[1] = 1.0;
        let c_copper = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                emb_copper,
                None,
                0,
            )
            .expect("copper");
        let c_metal = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                emb_metal,
                None,
                0,
            )
            .expect("metal");
        mem.bind_lexeme_hebbian("copper", LanguageTag::en(), c_copper, 1.0);
        mem.bind_lexeme_hebbian("metal", LanguageTag::en(), c_metal, 1.0);

        let engine = CognitiveEngine::new(WorkspaceModel::new(&cfg, &dev), mem, cfg, dev);
        let concepts_before = engine.memory().concept_count();
        let rels_before = engine.memory().relations().len();
        let eps_before = engine.memory().episodes().len();
        let skills_before = engine.memory().concept_programs().procedural_skill_count();

        let mk_prop = |link: DiscourseLink| SpeakIntent {
            act: SpeakAct::Answer,
            link,
            target_lang: LanguageTag::en(),
            register: SpeechRegister::Conversational,
            nodes: vec![ThoughtNode::Proposition {
                predicate: c_copper,
                predicate_label: "is-a".to_string(),
                subject: Box::new(ThoughtNode::NamedConcept {
                    id: c_copper,
                    surface: "copper".to_string(),
                }),
                object: Box::new(ThoughtNode::NamedConcept {
                    id: c_metal,
                    surface: "metal".to_string(),
                }),
                polarity: true,
                confidence: 0.95,
            }],
            ..Default::default()
        };
        let plan = TurnSpeechPlan {
            steps: vec![
                ThoughtStepAction::Speak(mk_prop(DiscourseLink::Start)),
                ThoughtStepAction::Speak(mk_prop(DiscourseLink::Elaborate)),
                ThoughtStepAction::Yield,
            ],
        };

        let mut dec =
            ThoughtIrRoutedDecoder::new("reentrant_test", Box::new(FixedTwoSentenceRealizer));
        let packet = RoutedOutputPacket {
            epoch: 3,
            decoder_id: DecoderId::new("reentrant_test"),
            channel: DecoderChannelKind::TextVocoder,
            gate_prob: 0.95,
            workspace_summary: vec![0.0; dim],
            context_state: vec![0.0; dim],
            active_concepts: Vec::new(),
            recalled_associations: Vec::new(),
            thought: ThoughtState {
                epoch: 3,
                elapsed_ms: 0,
                step_latency_ms: 0.0,
                preferred_lang: LanguageTag::en(),
                is_idle: false,
                idle_streak: 0,
                sleep_cycles: 0,
                telemetry: EpochTelemetry {
                    epoch: 3,
                    input_summary: "What is copper?".to_string(),
                    active_concepts: Vec::new(),
                    recalled_associations: Vec::new(),
                    workspace_energy: 0.0,
                    slot_energies: Vec::new(),
                    prediction_surprise: 0.0,
                    active_specialists: Vec::new(),
                    active_dynamic_specialists: Vec::new(),
                    policy_probs: [
                        (PolicyActionKind::InternalRuminate, 0.0),
                        (PolicyActionKind::FocusAssociation, 0.0),
                        (PolicyActionKind::StoreEpisode, 0.0),
                        (PolicyActionKind::EmitConceptualResponse, 1.0),
                    ],
                    free_energy: 0.0,
                    epistemic_dispersion: 0.0,
                    aleatoric_spread: 0.0,
                    elapsed_dt_secs: 0.1,
                    subjective_time_density: 1.0,
                    timestamp_unix_secs: 0,
                    router_gates: Vec::new(),
                    is_inner_voice: false,
                    is_imagination: false,
                    affect: neuroaxis_core::AffectSnapshot::default(),
                    thought_ir: None,
                    turn_speech_plan: Some(plan),
                    contrast_correction: None,
                    actions: Vec::new(),
                },
                context_state: vec![0.0; dim],
                memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
            },
        };
        dec.on_routed(&packet, &engine);
        assert_eq!(dec.stats().realized_count, 1);
        assert_eq!(dec.stats().inner_voice_reentries, 2);
        assert_eq!(dec.last_inner_voice_anchors().len(), 2);
        assert_eq!(engine.memory().concept_count(), concepts_before);
        assert_eq!(engine.memory().relations().len(), rels_before);
        assert_eq!(engine.memory().episodes().len(), eps_before);
        assert_eq!(engine.memory().concept_programs().procedural_skill_count(), skills_before);
    }

    #[test]
    fn m143_3_mouth_cycle_monitor_detects_doom_loop_tag_leak_polarity_and_opener_repeat() {
        let intent = SpeakIntent {
            act: SpeakAct::Answer,
            target_lang: LanguageTag::new("en"),
            strict_verbatim: vec!["Ada".to_string()],
            expected_polarity: Some(true),
            nodes: vec![ThoughtNode::NamedConcept {
                id: ConceptId(1),
                surface: "Ada".to_string(),
            }],
            context: neuroaxis_core::SpeakContext {
                user_cue: None,
                prev_spoken: vec!["I think Ada is ready now.".to_string()],
            },
            ..Default::default()
        };

        let clean = MouthCycleMonitor::inspect(&intent, "Yes, Ada is ready to continue.");
        assert!(clean.passed, "clean={clean:?}");
        assert!(clean.hard_passed);
        assert!(clean.latency_us < 5_000, "latency_us={}", clean.latency_us);

        let doom = MouthCycleMonitor::inspect(
            &intent,
            "Ada goes to the park goes to the park today.",
        );
        assert!(!doom.hard_passed);
        assert!(doom.doom_loop_detected);
        assert!(doom.reasons.contains(&MouthMonitorReason::DoomLoop3Gram));

        let triple = MouthCycleMonitor::inspect(&intent, "Ada really really really likes tea.");
        assert!(triple.doom_loop_detected);

        let leak = MouthCycleMonitor::inspect(&intent, "Ada <ir> :act answer </ir> replied.");
        assert!(!leak.hard_passed);
        assert!(leak.tag_leak_detected);
        assert!(leak.reasons.contains(&MouthMonitorReason::ControlTagLeak));

        let pol = MouthCycleMonitor::inspect(&intent, "No, Ada is not ready.");
        assert!(!pol.hard_passed);
        assert!(pol.polarity_mismatch);
        assert!(pol.reasons.contains(&MouthMonitorReason::PolarityMismatch));

        let opener = MouthCycleMonitor::inspect(&intent, "I think Ada will start soon.");
        assert!(opener.hard_passed);
        assert!(!opener.passed);
        assert!(opener.opener_repeat_detected);
        assert!(opener.reasons.contains(&MouthMonitorReason::OpenerRepeat));
    }

    #[test]
    fn m143_3_locate_ftpo_fail_pos_pinpoints_first_divergence() {
        assert_eq!(locate_ftpo_fail_pos(&[10, 20, 30], &[10, 99, 30]), (1, 20, vec![99]));
        assert_eq!(locate_ftpo_fail_pos(&[10, 20, 30], &[10, 20]), (2, 30, vec![]));
        assert_eq!(locate_ftpo_fail_pos(&[10, 20], &[10, 20, 42]), (2, 20, vec![42]));
        assert_eq!(locate_ftpo_fail_pos(&[], &[]), (0, 0, vec![]));
    }
}
