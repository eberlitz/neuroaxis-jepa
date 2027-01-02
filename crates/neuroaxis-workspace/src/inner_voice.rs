//! Milestone 24 / `M134`: Source-tagged, hallucination-guarded linguistic "Inner Voice" feedback
//! loop (`ModalityId("inner_voice")`).
//!
//! Emits structured [`ThoughtIR`] + concept-latent signatures (optionally realized via a
//! pluggable [`ThoughtIrRealizer`] — decoupled from legacy `BD3-LM` `TextVocoderPipeline` so
//! `M134-4` deletion leaves `InnerVoice` intact) and re-injects them at reduced salience (`~0.45`)
//! to prime associative recall and Hopfield retrieval, while strictly blocking permanent relation
//! writes, concept inductions, sense fission, quarantine promotions, Hebbian strengthening, and
//! self-chatter during `Idle` or `ConsolidateSleep`.

use std::collections::VecDeque;
use std::path::Path;

use burn::prelude::Device;
use neuroaxis_core::{
    CognitiveAction, DecoderChannelKind, DecoderId, EpochTelemetry, LanguageTag, ModalityId,
    RoutedOutputPacket, SensoryFrame, SensoryInput, TalkerSource, ThoughtIR, ThoughtNode,
    ThoughtState, cosine_similarity, is_raw_unnamed_id_surface, l2_norm,
};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::output_pipeline::{OutputPipeline, RoutedDecoder};
use crate::thought_realizer::{ThoughtIrRealizer, ThoughtRealizerBackend};

fn default_max_deliberative_chain() -> u32 {
    3
}

/// Guardrails & trigger thresholds for [`InnerVoiceOutputPipeline`] and [`InnerVoiceLoop`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InnerVoiceConfig {
    pub decoder_id: DecoderId,
    /// Minimum `DecoderChannelKind::InnerVoice` router gate probability to trigger reflection.
    pub min_router_gate: f32,
    /// Minimum calibrated `epistemic_dispersion` to trigger reflective inner voice (`arXiv:2608.01336`).
    pub min_epistemic_dispersion: f32,
    /// Minimum epochs between two inner-voice emissions.
    pub cooldown_epochs: u64,
    /// Maximum consecutive inner-voice reflections before requiring a fresh external stimulus.
    pub max_consecutive: u32,
    /// Hard character cap on re-injected inner-voice text.
    pub max_chars: usize,
    /// Hard whitespace-token cap on re-injected inner-voice text.
    pub max_tokens: usize,
    /// Cosine similarity threshold above which a recent latent signature is suppressed as self-echo.
    pub echo_cosine_threshold: f32,
    /// Number of recent emitted latent signatures kept in the echo suppressor ring buffer.
    pub echo_history_len: usize,
    /// Salience scale applied to re-injected inner-voice concepts inside `CognitiveEngine`.
    pub salience_scale: f32,
    /// M111 (`R-272`): Maximum bounded deliberative inner-voice chain length (`K <= 3`).
    #[serde(default = "default_max_deliberative_chain")]
    pub max_deliberative_chain: u32,
}

impl Default for InnerVoiceConfig {
    fn default() -> Self {
        Self {
            decoder_id: DecoderChannelKind::InnerVoice.default_decoder_id(),
            min_router_gate: 0.18,
            min_epistemic_dispersion: 0.08,
            cooldown_epochs: 3,
            max_consecutive: 3,
            max_chars: 160,
            max_tokens: 24,
            echo_cosine_threshold: 0.92,
            echo_history_len: 6,
            salience_scale: 0.45,
            max_deliberative_chain: default_max_deliberative_chain(),
        }
    }
}

/// Source-tagged inner-voice utterance emitted for guarded re-entry into `CognitiveEngine`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InnerVoiceUtterance {
    pub epoch: u64,
    pub language: LanguageTag,
    pub text: String,
    pub source: TalkerSource,
    pub gate_prob: f32,
    pub epistemic_dispersion: f32,
    pub latent_signature: Vec<f32>,
    #[serde(default)]
    pub thought_ir: Option<ThoughtIR>,
}

/// Telemetry counters tracking inner-voice emissions and every safety inhibition reason.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InnerVoiceStats {
    pub emitted: u64,
    pub inhibited_idle_or_sleep: u64,
    pub inhibited_recursive_inner_voice: u64,
    pub inhibited_cooldown: u64,
    pub inhibited_max_consecutive: u64,
    pub inhibited_low_gate_or_dispersion: u64,
    pub inhibited_echo: u64,
    pub inhibited_empty: u64,
}

fn clamp_inner_voice_text(raw: &str, max_tokens: usize, max_chars: usize) -> String {
    let tok_cap = max_tokens.max(1);
    let char_cap = max_chars.max(8);
    let mut joined = raw
        .split_whitespace()
        .take(tok_cap)
        .collect::<Vec<_>>()
        .join(" ");
    if joined.chars().count() > char_cap {
        joined = joined.chars().take(char_cap).collect();
        if let Some(pos) = joined.rfind(' ') {
            if pos >= char_cap / 2 {
                joined.truncate(pos);
            }
        }
    }
    joined.trim().to_string()
}

fn is_idle_or_sleep(thought: &ThoughtState) -> bool {
    thought.is_idle
        || thought
            .telemetry
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
}

fn router_gate_for_inner_voice(thought: &ThoughtState) -> f32 {
    thought
        .telemetry
        .router_gates
        .iter()
        .find(|(k, _)| *k == DecoderChannelKind::InnerVoice)
        .map(|(_, p)| *p)
        .unwrap_or(0.0)
}

fn collect_thought_node_surfaces(node: &ThoughtNode, out: &mut Vec<String>) {
    let push_clean = |s: &str, out: &mut Vec<String>| {
        let t = s.trim();
        if t.is_empty() || is_raw_unnamed_id_surface(t) {
            return;
        }
        if !out.iter().any(|existing| existing.eq_ignore_ascii_case(t)) {
            out.push(t.to_string());
        }
    };
    match node {
        ThoughtNode::NamedConcept { surface, .. } => push_clean(surface, out),
        ThoughtNode::Unfold { args, children, .. } => {
            for a in args {
                collect_thought_node_surfaces(a, out);
            }
            for c in children {
                collect_thought_node_surfaces(c, out);
            }
        }
        ThoughtNode::Proposition {
            subject, object, ..
        } => {
            collect_thought_node_surfaces(subject, out);
            collect_thought_node_surfaces(object, out);
        }
        ThoughtNode::Sequence(items) => {
            for it in items {
                collect_thought_node_surfaces(it, out);
            }
        }
        ThoughtNode::Causal { cause, effect } => {
            collect_thought_node_surfaces(cause, out);
            collect_thought_node_surfaces(effect, out);
        }
        ThoughtNode::Contrast { left, right } => {
            collect_thought_node_surfaces(left, out);
            collect_thought_node_surfaces(right, out);
        }
        ThoughtNode::Conditional { cond, then_branch } => {
            collect_thought_node_surfaces(cond, out);
            collect_thought_node_surfaces(then_branch, out);
        }
        ThoughtNode::EpistemicState { gap, .. } => {
            if let Some(g) = gap.as_deref() {
                push_clean(g, out);
            }
        }
        ThoughtNode::CodeEdit {
            lang,
            symbol,
            verbatim_identifiers,
            ..
        } => {
            push_clean(lang, out);
            push_clean(symbol, out);
            for ident in verbatim_identifiers {
                push_clean(ident, out);
            }
        }
    }
}

/// Extracts a concise, deduplicated, leak-free concept surface sequence directly from a
/// structured [`ThoughtIR`] for `InnerVoice` re-entry without requiring `TextVocoderPipeline`.
pub fn inner_voice_surface_from_thought_ir(ir: &ThoughtIR) -> String {
    let mut surfaces: Vec<String> = Vec::new();
    for sp in &ir.verbatim_spans {
        let t = sp.trim();
        if !t.is_empty()
            && !is_raw_unnamed_id_surface(t)
            && !surfaces.iter().any(|s| s.eq_ignore_ascii_case(t))
        {
            surfaces.push(t.to_string());
        }
    }
    for node in &ir.nodes {
        collect_thought_node_surfaces(node, &mut surfaces);
    }
    surfaces.join(" ")
}

fn l2_normalize_vec(v: &[f32]) -> Vec<f32> {
    let n = l2_norm(v);
    if n <= 1e-6 {
        vec![0.0; v.len()]
    } else {
        v.iter().map(|&x| x / n).collect()
    }
}

/// Guarded output pipeline that emits structured [`ThoughtIR`] + concept latents for
/// `InnerVoice` re-entry, optionally realized via any pluggable [`ThoughtIrRealizer`]
/// (zero dependency on legacy `BD3-LM` `TextVocoderPipeline`, ready for `M126` / `M134-4`).
pub struct InnerVoiceOutputPipeline {
    config: InnerVoiceConfig,
    realizer: Option<Box<dyn ThoughtIrRealizer + Send>>,
    last_emit_epoch: Option<u64>,
    consecutive_emits: u32,
    recent_signatures: VecDeque<Vec<f32>>,
    stats: InnerVoiceStats,
    last_utterance: Option<InnerVoiceUtterance>,
}

impl InnerVoiceOutputPipeline {
    pub fn new(config: InnerVoiceConfig) -> Self {
        let cap = config.echo_history_len.max(1);
        Self {
            config,
            realizer: None,
            last_emit_epoch: None,
            consecutive_emits: 0,
            recent_signatures: VecDeque::with_capacity(cap),
            stats: InnerVoiceStats::default(),
            last_utterance: None,
        }
    }

    pub fn with_realizer(mut self, realizer: Box<dyn ThoughtIrRealizer + Send>) -> Self {
        self.realizer = Some(realizer);
        self
    }

    /// Initializes the `InnerVoice` output pipeline from `ckpt_dir` without loading the legacy
    /// `BD3-LM` `text_vocoder_512d.bpk` (`M134-4`-ready; plug in `M126` realizer via
    /// [`Self::with_realizer`] when available).
    pub fn from_ckpt_dir(
        config: InnerVoiceConfig,
        _ckpt_dir: &Path,
        _dim: usize,
        _device: Device,
    ) -> Self {
        Self::new(config)
    }

    /// Creates a pipeline operating purely on structured `ThoughtIR` / concept latents (zero `.bpk`).
    pub fn with_native_fallback(config: InnerVoiceConfig) -> Self {
        Self::new(config)
    }

    pub fn config(&self) -> &InnerVoiceConfig {
        &self.config
    }

    pub fn stats(&self) -> InnerVoiceStats {
        self.stats
    }

    pub fn has_realizer(&self) -> bool {
        self.realizer.is_some()
    }

    pub fn last_utterance(&self) -> Option<&InnerVoiceUtterance> {
        self.last_utterance.as_ref()
    }

    /// Resets the consecutive-reflection streak when a fresh external sensory stimulus arrives.
    pub fn observe_external_stimulus(&mut self) {
        self.consecutive_emits = 0;
    }

    /// Evaluates all safety gates and, if permitted, emits a bounded [`InnerVoiceUtterance`].
    pub fn evaluate_thought(
        &mut self,
        thought: &ThoughtState,
        latent_signature: &[f32],
    ) -> Option<InnerVoiceUtterance> {
        self.evaluate_thought_inner(thought, latent_signature, None)
    }

    /// Engine-aware variant building a ToM-unfolded `ThoughtIR` trajectory read-only when absent.
    pub fn evaluate_thought_with_engine(
        &mut self,
        thought: &ThoughtState,
        latent_signature: &[f32],
        engine: &CognitiveEngine,
    ) -> Option<InnerVoiceUtterance> {
        self.evaluate_thought_inner(thought, latent_signature, Some(engine))
    }

    fn evaluate_thought_inner(
        &mut self,
        thought: &ThoughtState,
        latent_signature: &[f32],
        engine_opt: Option<&CognitiveEngine>,
    ) -> Option<InnerVoiceUtterance> {
        if is_idle_or_sleep(thought) {
            self.stats.inhibited_idle_or_sleep =
                self.stats.inhibited_idle_or_sleep.saturating_add(1);
            return None;
        }
        // Background DMN imagination remains hard-inhibited from autonomous inner-voice emission.
        if thought.telemetry.is_imagination {
            self.stats.inhibited_recursive_inner_voice =
                self.stats.inhibited_recursive_inner_voice.saturating_add(1);
            return None;
        }
        // M111 (`R-272`): Relax hard 1-step inner-voice wall to bounded `K <= 3` deliberative chain.
        if thought.telemetry.is_inner_voice {
            let chain_limit = self
                .config
                .max_deliberative_chain
                .min(self.config.max_consecutive);
            if chain_limit == 0 || self.consecutive_emits >= chain_limit {
                self.stats.inhibited_recursive_inner_voice =
                    self.stats.inhibited_recursive_inner_voice.saturating_add(1);
                return None;
            }
        }
        if self.consecutive_emits >= self.config.max_consecutive {
            self.stats.inhibited_max_consecutive =
                self.stats.inhibited_max_consecutive.saturating_add(1);
            return None;
        }
        if !thought.telemetry.is_inner_voice {
            if let Some(prev_ep) = self.last_emit_epoch {
                if thought.epoch.saturating_sub(prev_ep) < self.config.cooldown_epochs {
                    self.stats.inhibited_cooldown = self.stats.inhibited_cooldown.saturating_add(1);
                    return None;
                }
            }
        }

        let gate_prob = router_gate_for_inner_voice(thought);
        let dispersion = thought.telemetry.epistemic_dispersion;
        if gate_prob < self.config.min_router_gate
            && dispersion < self.config.min_epistemic_dispersion
        {
            self.stats.inhibited_low_gate_or_dispersion =
                self.stats.inhibited_low_gate_or_dispersion.saturating_add(1);
            return None;
        }

        if !latent_signature.is_empty() && l2_norm(latent_signature) > 1e-5 {
            let is_echo = self.recent_signatures.iter().any(|prev| {
                prev.len() == latent_signature.len()
                    && cosine_similarity(prev, latent_signature)
                        >= self.config.echo_cosine_threshold
            });
            if is_echo {
                self.stats.inhibited_echo = self.stats.inhibited_echo.saturating_add(1);
                return None;
            }
        }

        let thought_ir = thought.telemetry.thought_ir.clone().or_else(|| {
            engine_opt.map(|eng| eng.build_thought_ir(&thought.telemetry, "", None))
        });

        let mut realized: Option<(String, TalkerSource, LanguageTag)> = None;
        if let Some(realizer) = self.realizer.as_ref() {
            if let Some(ref plan) = thought.telemetry.turn_speech_plan {
                if plan.speak_intents().next().is_some() {
                    if let Ok(uts) = realizer.realize_speak_plan_streaming(plan, &mut |_, _, _| {})
                    {
                        let joined = uts
                            .iter()
                            .map(|u| u.text.trim())
                            .filter(|s| !s.is_empty())
                            .collect::<Vec<_>>()
                            .join(" ");
                        if !joined.is_empty() {
                            let first_ut = &uts[0];
                            let src = match first_ut.backend {
                                ThoughtRealizerBackend::LocalBrocaLlm => TalkerSource::ExternalLlm,
                                ThoughtRealizerBackend::DedicatedNeuralRealizer => {
                                    TalkerSource::NativeVocoder
                                }
                                ThoughtRealizerBackend::DebugSexpr => TalkerSource::BrocaFallback,
                            };
                            realized = Some((joined, src, first_ut.language.clone()));
                        }
                    }
                }
            }
            if realized.is_none() {
                if let Some(ir) = thought_ir.as_ref() {
                    if let Ok(ut) = realizer.realize(ir) {
                        if !ut.text.trim().is_empty() {
                            let src = match ut.backend {
                                ThoughtRealizerBackend::LocalBrocaLlm => TalkerSource::ExternalLlm,
                                ThoughtRealizerBackend::DedicatedNeuralRealizer => {
                                    TalkerSource::NativeVocoder
                                }
                                ThoughtRealizerBackend::DebugSexpr => TalkerSource::BrocaFallback,
                            };
                            realized = Some((ut.text, src, ut.language));
                        }
                    }
                }
            }
        }
        let (raw_text, source, language) = if let Some(pair) = realized {
            pair
        } else if let Some(ir_text) = thought_ir
            .as_ref()
            .map(inner_voice_surface_from_thought_ir)
            .filter(|s| !s.is_empty())
        {
            (
                ir_text,
                TalkerSource::BrocaFallback,
                thought.preferred_lang.clone(),
            )
        } else if let Some(summary) = thought.telemetry.actions.iter().find_map(|a| match a {
            CognitiveAction::EmitConceptualResponse { summary, .. }
                if !summary.trim().is_empty() =>
            {
                Some(summary.trim().to_string())
            }
            _ => None,
        }) {
            (
                summary,
                TalkerSource::BrocaFallback,
                thought.preferred_lang.clone(),
            )
        } else {
            let mut labels: Vec<String> = Vec::new();
            for (_, lbl, _) in thought
                .telemetry
                .active_concepts
                .iter()
                .chain(thought.telemetry.recalled_associations.iter())
                .take(8)
            {
                let clean = lbl.replace('_', " ").trim().to_string();
                if !clean.is_empty()
                    && !is_raw_unnamed_id_surface(&clean)
                    && !labels.iter().any(|s| s.eq_ignore_ascii_case(&clean))
                {
                    labels.push(clean);
                }
            }
            if labels.is_empty() {
                self.stats.inhibited_empty = self.stats.inhibited_empty.saturating_add(1);
                return None;
            }
            (
                labels.join(" "),
                TalkerSource::BrocaFallback,
                thought.preferred_lang.clone(),
            )
        };
        let bounded_text =
            clamp_inner_voice_text(&raw_text, self.config.max_tokens, self.config.max_chars);
        if bounded_text.is_empty() {
            self.stats.inhibited_empty = self.stats.inhibited_empty.saturating_add(1);
            return None;
        }

        self.last_emit_epoch = Some(thought.epoch);
        self.consecutive_emits = self.consecutive_emits.saturating_add(1);
        if !latent_signature.is_empty() && l2_norm(latent_signature) > 1e-5 {
            let cap = self.config.echo_history_len.max(1);
            if self.recent_signatures.len() >= cap {
                self.recent_signatures.pop_front();
            }
            self.recent_signatures.push_back(latent_signature.to_vec());
        }
        self.stats.emitted = self.stats.emitted.saturating_add(1);

        let utt = InnerVoiceUtterance {
            epoch: thought.epoch,
            language,
            text: bounded_text,
            source,
            gate_prob,
            epistemic_dispersion: dispersion,
            latent_signature: latent_signature.to_vec(),
            thought_ir,
        };
        self.last_utterance = Some(utt.clone());
        Some(utt)
    }
}

impl OutputPipeline for InnerVoiceOutputPipeline {
    type Output = InnerVoiceUtterance;

    fn name(&self) -> &'static str {
        "inner_voice_output_pipeline"
    }

    fn process_thought(&mut self, thought: &ThoughtState) -> Option<Self::Output> {
        self.evaluate_thought(thought, &thought.context_state)
    }
}

impl RoutedDecoder for InnerVoiceOutputPipeline {
    fn decoder_id(&self) -> &DecoderId {
        &self.config.decoder_id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::InnerVoice
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, _engine: &CognitiveEngine) {
        let _ = self.evaluate_thought(&packet.thought, &packet.workspace_summary);
    }
}

/// Converts a guarded [`InnerVoiceUtterance`] into a source-tagged `ModalityId::inner_voice()`
/// [`SensoryInput::PerceptualFrame`] for safe associative re-entry.
#[derive(Debug, Clone, Default)]
pub struct InnerVoiceInputPipeline;

impl InnerVoiceInputPipeline {
    pub fn new() -> Self {
        Self
    }

    pub fn encode_utterance(&self, utt: &InnerVoiceUtterance, dim: usize) -> SensoryInput {
        let embedding = if utt.latent_signature.len() == dim && l2_norm(&utt.latent_signature) > 1e-5
        {
            l2_normalize_vec(&utt.latent_signature)
        } else {
            vec![0.0; dim]
        };
        let preview: String = utt.text.chars().take(48).collect();
        SensoryInput::PerceptualFrame(SensoryFrame {
            modality: ModalityId::inner_voice(),
            embedding,
            raw_features: None,
            text: Some((utt.language.clone(), utt.text.clone())),
            salience: 0.45,
            source_summary: Some(preview),
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        })
    }

    pub fn encode_text(&self, lang: LanguageTag, text: String, dim: usize) -> SensoryInput {
        let preview: String = text.chars().take(48).collect();
        SensoryInput::PerceptualFrame(SensoryFrame {
            modality: ModalityId::inner_voice(),
            embedding: vec![0.0; dim],
            raw_features: None,
            text: Some((lang, text)),
            salience: 0.45,
            source_summary: Some(preview),
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        })
    }

    /// M111 (`R-272`): Encodes an emitted spoken clause as quarantined inner speech
    /// (`is_imagination = true`) for safe re-ingestion into `Core v3` working memory.
    pub fn encode_clause_imagination(
        &self,
        lang: LanguageTag,
        text: String,
        dim: usize,
    ) -> SensoryInput {
        let preview: String = text.chars().take(48).collect();
        SensoryInput::PerceptualFrame(SensoryFrame {
            modality: ModalityId::inner_voice(),
            embedding: vec![0.0; dim],
            raw_features: None,
            text: Some((lang, text)),
            salience: 0.40,
            source_summary: Some(preview),
            is_imagination: true,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        })
    }
}

/// Closed-loop orchestrator pairing [`InnerVoiceOutputPipeline`] with [`InnerVoiceInputPipeline`].
pub struct InnerVoiceLoop {
    output: InnerVoiceOutputPipeline,
    input: InnerVoiceInputPipeline,
}

impl InnerVoiceLoop {
    pub fn new(config: InnerVoiceConfig) -> Self {
        Self {
            output: InnerVoiceOutputPipeline::new(config),
            input: InnerVoiceInputPipeline::new(),
        }
    }

    pub fn with_realizer(
        config: InnerVoiceConfig,
        realizer: Box<dyn ThoughtIrRealizer + Send>,
    ) -> Self {
        Self {
            output: InnerVoiceOutputPipeline::new(config).with_realizer(realizer),
            input: InnerVoiceInputPipeline::new(),
        }
    }

    pub fn from_ckpt_dir(
        config: InnerVoiceConfig,
        ckpt_dir: &Path,
        dim: usize,
        device: Device,
    ) -> Self {
        Self {
            output: InnerVoiceOutputPipeline::from_ckpt_dir(config, ckpt_dir, dim, device),
            input: InnerVoiceInputPipeline::new(),
        }
    }

    pub fn with_native_fallback(config: InnerVoiceConfig) -> Self {
        Self {
            output: InnerVoiceOutputPipeline::with_native_fallback(config),
            input: InnerVoiceInputPipeline::new(),
        }
    }

    pub fn output(&self) -> &InnerVoiceOutputPipeline {
        &self.output
    }

    pub fn output_mut(&mut self) -> &mut InnerVoiceOutputPipeline {
        &mut self.output
    }

    pub fn input(&self) -> &InnerVoiceInputPipeline {
        &self.input
    }

    /// Evaluates `thought` and, if inner-voice gates open, steps `engine` once with the
    /// source-tagged `ModalityId::inner_voice()` frame and returns `(utterance, inner_telemetry)`.
    pub fn maybe_reflect(
        &mut self,
        engine: &mut CognitiveEngine,
        thought: &ThoughtState,
    ) -> Result<Option<(InnerVoiceUtterance, EpochTelemetry)>, WorkspaceError> {
        let ws = engine.workspace_summary().to_vec();
        let sig = if l2_norm(&ws) > 1e-5 {
            ws
        } else {
            thought.context_state.clone()
        };
        let Some(utt) = self.output.evaluate_thought_with_engine(thought, &sig, engine) else {
            return Ok(None);
        };
        let dim = engine.memory().dim();
        let sensory = self.input.encode_utterance(&utt, dim);
        let inner_tel = engine.step(sensory)?;
        Ok(Some((utt, inner_tel)))
    }

    /// M111 (`R-272`): Runs a bounded `K <= 3` deliberative inner-voice chain guarded by
    /// echo suppression, cooldown, and `max_consecutive`.
    pub fn maybe_reflect_chain(
        &mut self,
        engine: &mut CognitiveEngine,
        thought: &ThoughtState,
        max_steps: usize,
    ) -> Result<Vec<(InnerVoiceUtterance, EpochTelemetry)>, WorkspaceError> {
        let limit = max_steps
            .min(self.output.config.max_deliberative_chain as usize)
            .min(3);
        let mut chain = Vec::with_capacity(limit);
        let mut curr = thought.clone();
        for _ in 0..limit {
            let Some((utt, tel)) = self.maybe_reflect(engine, &curr)? else {
                break;
            };
            curr.epoch = tel.epoch;
            curr.context_state = engine.context_state().to_vec();
            curr.telemetry = tel.clone();
            chain.push((utt, tel));
        }
        Ok(chain)
    }
}

// ---------------------------------------------------------------------------
// M99: Levelt Covert Self-Monitor (`R-241`, `R-132`, `R-251`)
// ---------------------------------------------------------------------------

/// Configuration for the Levelt covert self-monitor that gates `K = 3` Broca drafts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeveltMonitorConfig {
    /// Minimum fraction of `Plane-3` `copy_spans` that must appear verbatim in a draft.
    pub min_plane3_fidelity: f32,
    /// Minimum `InnerVoice` round-trip cosine (`cos(Enc(draft), preverbal_plan)`) when encoder is active.
    pub min_round_trip_cosine: f32,
    pub weight_fidelity: f32,
    pub weight_cosine: f32,
    pub weight_fluency: f32,
}

impl Default for LeveltMonitorConfig {
    fn default() -> Self {
        Self {
            min_plane3_fidelity: 0.99,
            min_round_trip_cosine: 0.15,
            weight_fidelity: 0.55,
            weight_cosine: 0.35,
            weight_fluency: 0.10,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LeveltDraftScore {
    pub index: usize,
    pub text: String,
    pub plane3_fidelity: f32,
    pub round_trip_cosine: f32,
    pub fluency: f32,
    pub total_score: f32,
    pub rejected_reason: Option<&'static str>,
}

#[derive(Debug, Clone)]
pub struct LeveltMonitorDecision {
    pub winner: Option<LeveltDraftScore>,
    pub scores: Vec<LeveltDraftScore>,
}

/// Data-driven per-language surface word lexicon built from non-val permissive corpora
/// (`data/checkpoints/surface_lexicon.tsv`, `M124-1`). Used by `LeveltSelfMonitor` and
/// `bench dialogue --open-dialogue` to detect glued/garbled BPE non-words without hardcoding
/// vocabularies (Invariant 1).
#[derive(Debug, Clone, Default)]
pub struct SurfaceLexicon {
    by_lang: std::collections::HashMap<String, std::collections::HashSet<String>>,
}

impl SurfaceLexicon {
    pub fn from_pairs(pairs: impl IntoIterator<Item = (String, String)>) -> Self {
        let mut by_lang: std::collections::HashMap<String, std::collections::HashSet<String>> =
            std::collections::HashMap::new();
        for (lang, word) in pairs {
            by_lang
                .entry(lang.to_ascii_lowercase())
                .or_default()
                .insert(word.to_lowercase());
        }
        Self { by_lang }
    }

    pub fn load_tsv(path: &std::path::Path) -> Result<Self, WorkspaceError> {
        let content = std::fs::read_to_string(path).map_err(|e| {
            WorkspaceError::Store(format!("read surface lexicon {}: {e}", path.display()))
        })?;
        let mut by_lang: std::collections::HashMap<String, std::collections::HashSet<String>> =
            std::collections::HashMap::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some((lang, word)) = trimmed.split_once('\t') {
                let l = lang.trim().to_ascii_lowercase();
                let w = word.trim().to_lowercase();
                if !l.is_empty() && !w.is_empty() {
                    by_lang.entry(l).or_default().insert(w);
                }
            }
        }
        Ok(Self { by_lang })
    }

    pub fn save_tsv(&self, path: &std::path::Path) -> Result<(), WorkspaceError> {
        let mut langs: Vec<&String> = self.by_lang.keys().collect();
        langs.sort();
        let mut out = String::new();
        for lang in langs {
            let mut words: Vec<&String> = self.by_lang[lang].iter().collect();
            words.sort();
            for word in words {
                out.push_str(lang);
                out.push('\t');
                out.push_str(word);
                out.push('\n');
            }
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                WorkspaceError::Store(format!("mkdir {}: {e}", parent.display()))
            })?;
        }
        std::fs::write(path, out).map_err(|e| {
            WorkspaceError::Store(format!("write surface lexicon {}: {e}", path.display()))
        })
    }

    pub fn has_lang(&self, lang: &str) -> bool {
        self.by_lang.contains_key(&lang.to_ascii_lowercase())
    }

    pub fn contains(&self, lang: &str, word: &str) -> bool {
        self.by_lang
            .get(&lang.to_ascii_lowercase())
            .is_some_and(|set| set.contains(&word.to_lowercase()))
    }

    pub fn len_total(&self) -> usize {
        self.by_lang.values().map(std::collections::HashSet::len).sum()
    }
}

/// Covert pre-emission monitor rejecting degenerate, ungrounded, or off-plan Broca drafts.
#[derive(Debug, Clone, Default)]
pub struct LeveltSelfMonitor {
    pub config: LeveltMonitorConfig,
}

impl LeveltSelfMonitor {
    pub fn new(config: LeveltMonitorConfig) -> Self {
        Self { config }
    }

    /// Detects broken glue bigrams (`"a of"`, `"um de"`, etc.) and bare interior punctuation
    /// infills (`"penguin. bird."`, `"lince. gato-bravo."`, `".."`, `",."`) emitted when tight
    /// `[MASK]` holes collapse (`M101`).
    pub fn has_broken_infill(text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let lower = trimmed.to_lowercase();
        const BAD_PUNCT: &[&str] = &["..", ",.", ":.", ";.", ".?", "?."];
        if BAD_PUNCT.iter().any(|p| lower.contains(p)) {
            return true;
        }
        let padded = format!(" {lower} ");
        const BAD_GLUE: &[&str] = &[
            " a of ",
            " an of ",
            " the of ",
            " is of ",
            " is ed ",
            " is, ",
            " is in ",
            " is for ",
            " is with ",
            " is about ",
            " for in ",
            " for and ",
            " for of ",
            " for are ",
            " for can ",
            " para em ",
            " to in ",
            " to is ",
            " to not ",
            " in for ",
            " um de ",
            " uma de ",
            " um do ",
            " uma da ",
            " é de ",
            " é em ",
            " é do ",
            " é da ",
            " es, ",
            " un de ",
            " una de ",
            " ein von ",
            " eine von ",
        ];
        if BAD_GLUE.iter().any(|p| padded.contains(p)) {
            return true;
        }
        // Reject broken `"ist,"` infill in main clauses while allowing German subordinate clauses
        // (e.g. "Die Aussage, dass ein Wal ein Fisch ist, ist nicht wahr.").
        if padded.contains(" ist, ")
            && !padded.contains(" dass ")
            && !padded.contains(" weil ")
            && !padded.contains(" obwohl ")
            && !padded.contains(" wenn ")
            && !padded.contains(" da ")
        {
            return true;
        }
        // Reject broken `"é,"` infill while allowing legitimate Portuguese discourse openers (`"isto é,"`).
        if padded.contains(" é, ") && !padded.contains(" isto é, ") {
            return true;
        }
        // Reject stray unmatched double quotes inside rendered replies.
        if trimmed.chars().filter(|&c| c == '"').count() % 2 == 1 {
            return true;
        }
        // Reject standalone 1-char alphabetic BPE fragments (e.g. "is s conductive", "is f magnetic").
        for raw_tok in lower.split_whitespace() {
            let tok = raw_tok.trim_matches(|c: char| !c.is_alphanumeric());
            let mut chs = tok.chars();
            if let (Some(c), None) = (chs.next(), chs.next()) {
                if c.is_alphabetic()
                    && !matches!(c, 'a' | 'i' | 'o' | 'e' | 'é' | 'á' | 'à' | 'y' | 'u' | 'ó')
                {
                    return true;
                }
            }
        }
        // Detect bare period infill inside a clause: ". " followed immediately by a lowercase letter,
        // excluding legitimate quoted sentence endings such as "'oque'. o que é?".
        let mut prev_char = '\0';
        let mut chars = trimmed.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '.' && prev_char != '\'' && prev_char != '"' && chars.peek() == Some(&' ') {
                let _ = chars.next();
                while let Some(&sp) = chars.peek() {
                    if sp.is_whitespace() {
                        let _ = chars.next();
                    } else {
                        break;
                    }
                }
                if let Some(&next) = chars.peek() {
                    if next.is_alphabetic() && next.is_lowercase() {
                        return true;
                    }
                }
            }
            prev_char = c;
        }
        false
    }

    /// Detects empty output, consecutive duplicate tokens, repeated bigrams, broken glue/punctuation
    /// infills (`M101`), or known `BD3-LM` degeneracy loops (`"é um tipo de um"`, `"is a type of a"`).
    pub fn is_degenerate(text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.len() < 3 {
            return true;
        }
        // M111: Reject UTF-8 replacement chars, control bytes, and stray ordinal/garbled markers.
        if trimmed
            .chars()
            .any(|c| c == '\u{FFFD}' || (c.is_control() && !c.is_whitespace()) || c == 'º')
        {
            return true;
        }
        // Reject internal glued sentence punctuation inside a word token (e.g. "obsidiana.es").
        for tok in trimmed.split_whitespace() {
            let inner = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '.');
            if let Some(dot) = inner.find('.') {
                let left = &inner[..dot];
                let right = &inner[dot + 1..];
                if left.chars().any(|c| c.is_alphabetic())
                    && right.chars().any(|c| c.is_alphabetic())
                    && !right.contains('.')
                {
                    return true;
                }
            }
        }
        if Self::has_broken_infill(trimmed) {
            return true;
        }
        let lower = trimmed.to_lowercase();
        const BAD_PATTERNS: &[&str] = &[
            "é um tipo de um",
            "is a type of a",
            "es un tipo de un",
            "ist eine art von eine",
            "[mask]",
            "{slot_",
        ];
        if BAD_PATTERNS.iter().any(|p| lower.contains(p)) {
            return true;
        }
        let toks: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();
        if toks.is_empty() {
            return true;
        }
        // Check consecutive duplicate words and A <short alpha> A per punctuation-delimited clause
        // so cross-sentence chains ("...in Rohr. Rohr ist...") and German relative clauses ("..., ist, ist...")
        // are not falsely flagged.
        for clause in lower.split(['.', '!', '?', ';', ',', '\n']) {
            let ctoks: Vec<&str> = clause
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| !t.is_empty())
                .collect();
            for w in ctoks.windows(2) {
                if w[0] == w[1] && w[0].len() >= 2 {
                    return true;
                }
            }
            // M124-4: Language-agnostic duplicate-conjunction check ("aurora and aurora", "fjord und fjord").
            // Require len >= 4 so short articles around 3-letter nouns (e.g. German "ein Wal ein") don't false-positive.
            for w in ctoks.windows(3) {
                if w[0].chars().count() >= 4
                    && w[0] == w[2]
                    && (1..=3).contains(&w[1].chars().count())
                    && w[1].chars().all(|c| c.is_alphabetic())
                {
                    return true;
                }
            }
        }
        // Reject identical repeated sentences (with >= 3 tokens).
        let sentences: Vec<Vec<&str>> = lower
            .split(['.', '!', '?', '\n'])
            .map(|s| {
                s.split(|c: char| !c.is_alphanumeric())
                    .filter(|t| !t.is_empty())
                    .collect::<Vec<_>>()
            })
            .filter(|v| v.len() >= 3)
            .collect();
        let mut seen_sents: std::collections::HashSet<&[&str]> = std::collections::HashSet::new();
        for s in &sentences {
            if !seen_sents.insert(s.as_slice()) {
                return true;
            }
        }
        // Reject immediately repeated n-grams (k=2..=6, e.g. "fetch clean unlock fetch clean unlock").
        for k in 2..=6 {
            if toks.len() >= k * 2 {
                for i in 0..=(toks.len() - k * 2) {
                    if toks[i..i + k] == toks[i + k..i + k * 2] {
                        return true;
                    }
                }
            }
        }
        // Reject any bigram repeated 3+ times across the reply (allows legitimate 2x parallel comparisons).
        if toks.len() >= 6 {
            let mut counts: std::collections::HashMap<(&str, &str), usize> =
                std::collections::HashMap::new();
            for bg in toks.windows(2) {
                let c = counts.entry((bg[0], bg[1])).or_insert(0);
                *c += 1;
                if *c >= 3 {
                    return true;
                }
            }
        }
        false
    }

    /// Fraction of required `Plane-3` `copy_spans` preserved verbatim (case-insensitive).
    pub fn plane3_fidelity(text: &str, copy_spans: &[String]) -> f32 {
        let req: Vec<&str> = copy_spans
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if req.is_empty() {
            return 1.0;
        }
        let lower = text.to_lowercase();
        let hits = req
            .iter()
            .filter(|sp| lower.contains(&sp.to_lowercase()))
            .count();
        (hits as f32) / (req.len() as f32)
    }

    /// Detects unrequested negation/polarity inversion (`"is not"`, `"não é"`, etc.) on positive
    /// assertions where none of the grounded `copy_spans` contain negation words (`M105`).
    pub fn has_unrequested_negation(text: &str, copy_spans: &[String]) -> bool {
        let lower = format!(" {} ", text.trim().to_lowercase());
        const NEG_MARKERS: &[&str] = &[
            " is not ",
            " isn't ",
            " não é ",
            " nao e ",
            " no es ",
            " ist nicht ",
        ];
        if !NEG_MARKERS.iter().any(|m| lower.contains(m)) {
            return false;
        }
        const SPAN_NEG_WORDS: &[&str] = &["not", "não", "nao", "no", "nicht", "isn't"];
        !copy_spans.iter().any(|sp| {
            let sp_low = sp.to_lowercase();
            sp_low
                .split(|c: char| !c.is_alphanumeric() && c != '\'')
                .any(|w| SPAN_NEG_WORDS.contains(&w))
        })
    }

    /// M111 (`R-249`/`R-266`): Checks polarity faithfulness against an expected `yes`/`no` answer.
    pub fn check_polarity_faithfulness(
        text: &str,
        expected_polarity: Option<bool>,
        lang: &str,
    ) -> bool {
        let Some(expected) = expected_polarity else {
            return true;
        };
        let toks: Vec<String> = text
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .collect();
        if toks.is_empty() {
            return false;
        }
        let has_yes = match lang {
            "pt" => toks.iter().any(|t| t == "sim"),
            "es" => toks.iter().any(|t| t == "sí" || t == "si"),
            "de" => toks.iter().any(|t| t == "ja"),
            _ => toks.iter().any(|t| t == "yes"),
        };
        let has_no = match lang {
            "pt" => toks.iter().any(|t| t == "não" || t == "nao"),
            "es" => toks.iter().any(|t| t == "no"),
            "de" => toks.iter().any(|t| t == "nein" || t == "nicht"),
            _ => toks.iter().any(|t| t == "no" || t == "not"),
        };
        let first_tok = toks[0].as_str();
        let starts_no = matches!(first_tok, "no" | "não" | "nao" | "nein");
        let starts_yes = matches!(first_tok, "yes" | "sim" | "sí" | "si" | "ja");
        if expected {
            !starts_no && !has_no && has_yes
        } else if starts_yes || !has_no {
            false
        } else if starts_no && toks.len() >= 3 {
            // M124-1: Reject self-contradictory negative-lead affirmative copula assertions
            // like "Nein und geyser ist stern." where no predicate negation or contrast follows.
            let has_copula = toks[1..].iter().any(|t| {
                matches!(
                    t.as_str(),
                    "is" | "are" | "was" | "were" | "é" | "são" | "sao" | "es" | "son" | "ist" | "sind"
                )
            });
            let has_later_neg_or_contrast = toks[1..].iter().any(|t| {
                matches!(
                    t.as_str(),
                    "not"
                        | "no"
                        | "não"
                        | "nao"
                        | "nicht"
                        | "kein"
                        | "keine"
                        | "keinen"
                        | "keiner"
                        | "keinem"
                        | "but"
                        | "mas"
                        | "pero"
                        | "aber"
                        | "instead"
                        | "rather"
                        | "however"
                        | "porém"
                        | "porem"
                        | "sino"
                        | "sondern"
                        | "actually"
                        | "verdade"
                        | "realidad"
                        | "tatsächlich"
                        | "never"
                        | "nunca"
                        | "nie"
                        | "neither"
                )
            });
            !(has_copula && !has_later_neg_or_contrast)
        } else {
            true
        }
    }

    /// M124-1: Detects residual glued subwords attached to a `COPY_i` span
    /// (e.g. `"igneaham"`, `"mineralham"`), allowing normal plurals/possessives (`-s`, `-es`, `'s`).
    pub fn has_glued_copy_span(text: &str, copy_spans: &[String]) -> bool {
        let lower_spans: Vec<String> = copy_spans
            .iter()
            .flat_map(|s| s.split(|c: char| !c.is_alphanumeric()))
            .filter(|t| t.chars().count() >= 3)
            .map(str::to_lowercase)
            .collect();
        if lower_spans.is_empty() {
            return false;
        }
        let span_set: std::collections::HashSet<&str> =
            lower_spans.iter().map(String::as_str).collect();
        for raw in text.split_whitespace() {
            let clean = raw
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_lowercase();
            if clean.is_empty() || span_set.contains(clean.as_str()) {
                continue;
            }
            for sp in &lower_spans {
                if let Some(rest) = clean.strip_prefix(sp.as_str()) {
                    if rest.chars().count() >= 2
                        && rest.chars().all(|c| c.is_alphabetic())
                        && rest != "es"
                        && rest != "en"
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// M124-1: Data-driven detection of glued/garbled BPE non-words using `copy_spans`,
    /// `extra_allowed` (e.g., user turn / prior clauses), `SurfaceLexicon`, and `AssociativeMemory`.
    /// Returns an empty list for unseeded languages not present in `lexicon` (except glued copy spans).
    pub fn unknown_gibberish_words(
        text: &str,
        lang: &str,
        copy_spans: &[String],
        extra_allowed: &[String],
        lexicon: Option<&SurfaceLexicon>,
        memory: Option<&neuroaxis_memory::AssociativeMemory>,
    ) -> Vec<String> {
        let mut allowed: std::collections::HashSet<String> = std::collections::HashSet::new();
        for s in copy_spans.iter().chain(extra_allowed.iter()) {
            for tok in s.split(|c: char| !c.is_alphabetic()) {
                if !tok.is_empty() {
                    allowed.insert(tok.to_lowercase());
                }
            }
        }
        let has_lex = lexicon.is_some_and(|l| l.has_lang(lang));
        let lang_tag = neuroaxis_core::LanguageTag::new(lang);
        let lower_spans: Vec<String> = copy_spans
            .iter()
            .flat_map(|s| s.split(|c: char| !c.is_alphanumeric()))
            .filter(|t| t.chars().count() >= 3)
            .map(str::to_lowercase)
            .collect();

        let mut bad: Vec<String> = Vec::new();
        for raw in text.split(|c: char| !c.is_alphabetic()) {
            let char_len = raw.chars().count();
            if char_len < 2 {
                continue;
            }
            let w = raw.to_lowercase();
            if allowed.contains(&w) {
                continue;
            }
            // Always flag glued copy spans even when no lexicon is attached.
            let is_glued = lower_spans.iter().any(|sp| {
                if let Some(rest) = w.strip_prefix(sp.as_str()) {
                    rest.chars().count() >= 2
                        && !matches!(
                            rest,
                            "es" | "en" | "ing" | "ed" | "er" | "ers" | "ly"
                                | "ando" | "endo" | "indo" | "ado" | "ada" | "ados" | "adas"
                                | "ung" | "ten" | "st"
                        )
                } else {
                    false
                }
            });
            if is_glued {
                if !bad.contains(&w) {
                    bad.push(w);
                }
                continue;
            }
            if !has_lex {
                continue;
            }
            if lexicon.is_some_and(|l| l.contains(lang, &w)) {
                continue;
            }
            if memory.is_some_and(|m| !m.resolve_lexeme(&lang_tag, &w).is_empty()) {
                continue;
            }
            if !bad.contains(&w) {
                bad.push(w);
            }
        }
        bad
    }

    /// M111 (`R-249`/`R-266`): Detects cross-clause repetition via shared 3-grams (for clauses
    /// with `>= 4` words) or content-word Jaccard similarity `>= 0.60`.
    pub fn has_cross_clause_repetition(draft: &str, prior_clauses: &[String]) -> bool {
        if prior_clauses.is_empty() {
            return false;
        }
        let norm_tokens = |s: &str| -> Vec<String> {
            s.to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect()
        };
        let content_set = |toks: &[String]| -> std::collections::HashSet<String> {
            toks.iter()
                .filter(|t| t.len() >= 3)
                .cloned()
                .collect()
        };
        let d_toks = norm_tokens(draft);
        if d_toks.is_empty() {
            return false;
        }
        let d_trigrams: std::collections::HashSet<(&str, &str, &str)> = if d_toks.len() >= 4 {
            d_toks
                .windows(3)
                .map(|w| (w[0].as_str(), w[1].as_str(), w[2].as_str()))
                .collect()
        } else {
            std::collections::HashSet::new()
        };
        let d_content = content_set(&d_toks);

        for prev in prior_clauses {
            let p_toks = norm_tokens(prev);
            if p_toks.is_empty() {
                continue;
            }
            if !d_trigrams.is_empty()
                && p_toks.len() >= 4
                && p_toks
                    .windows(3)
                    .any(|w| d_trigrams.contains(&(w[0].as_str(), w[1].as_str(), w[2].as_str())))
            {
                return true;
            }
            let p_content = content_set(&p_toks);
            if !d_content.is_empty() && !p_content.is_empty() {
                let inter = d_content.intersection(&p_content).count() as f32;
                let union = d_content.union(&p_content).count() as f32;
                if union > 0.0 && inter / union >= 0.60 {
                    return true;
                }
            }
        }
        false
    }

    /// M124-4: Language-agnostic rejection of verbless bare copy-span comma lists
    /// (e.g. `"Quasar, galaxy."`, `"Gletscher, eismasse."`) when `required_spans.len() >= 2`.
    pub fn is_bare_copy_list(text: &str, required_spans: &[String]) -> bool {
        if required_spans.len() < 2 {
            return false;
        }
        let span_words: std::collections::HashSet<String> = required_spans
            .iter()
            .flat_map(|s| s.split(|c: char| !c.is_alphabetic()))
            .filter(|t| t.chars().count() >= 2)
            .map(str::to_lowercase)
            .collect();
        if span_words.is_empty() {
            return false;
        }
        let non_copy_words = text
            .split(|c: char| !c.is_alphabetic())
            .filter(|t| t.chars().count() >= 2)
            .map(str::to_lowercase)
            .filter(|w| !span_words.contains(w))
            .count();
        non_copy_words == 0
    }

    /// Returns `true` if any `forbidden_terms` appear as a word/substring in `text`.
    pub fn has_ungrounded_hallucination(text: &str, forbidden_terms: &[String]) -> bool {
        if forbidden_terms.is_empty() {
            return false;
        }
        let lower = text.to_lowercase();
        forbidden_terms
            .iter()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .any(|term| lower.contains(&term))
    }

    fn fluency_score(text: &str) -> f32 {
        let toks: Vec<&str> = text.split_whitespace().collect();
        if toks.is_empty() {
            return 0.0;
        }
        let uniq: std::collections::HashSet<String> =
            toks.iter().map(|t| t.to_lowercase()).collect();
        let ttr = (uniq.len() as f32) / (toks.len() as f32);
        let punct_bonus = if text.trim_end().ends_with(['.', '!', '?']) {
            0.2
        } else {
            0.0
        };
        (0.8 * ttr + punct_bonus).clamp(0.0, 1.0)
    }

    /// Scores and selects the winning draft among `candidates`, rejecting degenerate or ungrounded drafts.
    pub fn select_best_draft(
        &self,
        candidates: &[String],
        copy_spans: &[String],
        forbidden_terms: &[String],
        preverbal_plan: Option<&[f32]>,
        ctx_enc: Option<&neuroaxis_grounding::ContextualTextV2Handle>,
        device: &burn::prelude::Device,
    ) -> LeveltMonitorDecision {
        self.select_best_draft_with_lookup(
            candidates,
            copy_spans,
            forbidden_terms,
            preverbal_plan,
            ctx_enc,
            |_| None,
            device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select_best_draft_with_lookup<'a, F>(
        &self,
        candidates: &[String],
        copy_spans: &[String],
        forbidden_terms: &[String],
        preverbal_plan: Option<&[f32]>,
        ctx_enc: Option<&neuroaxis_grounding::ContextualTextV2Handle>,
        _lookup: F,
        device: &burn::prelude::Device,
    ) -> LeveltMonitorDecision
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        self.select_best_clause_draft_with_lookup(
            candidates,
            copy_spans,
            forbidden_terms,
            None,
            "en",
            &[],
            preverbal_plan,
            ctx_enc,
            _lookup,
            device,
        )
    }

    /// M111 clause-level covert monitor adding polarity faithfulness and cross-clause repetition guards.
    #[allow(clippy::too_many_arguments)]
    pub fn select_best_clause_draft_with_lookup<'a, F>(
        &self,
        candidates: &[String],
        copy_spans: &[String],
        forbidden_terms: &[String],
        expected_polarity: Option<bool>,
        lang: &str,
        prior_clauses: &[String],
        preverbal_plan: Option<&[f32]>,
        ctx_enc: Option<&neuroaxis_grounding::ContextualTextV2Handle>,
        _lookup: F,
        device: &burn::prelude::Device,
    ) -> LeveltMonitorDecision
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        // P1-C: Run cheap CPU filters FIRST so GPU `ctx_enc` only encodes surviving drafts.
        let mut pre_checks: Vec<(f32, f32, Option<&'static str>)> =
            Vec::with_capacity(candidates.len());
        let mut survivor_indices: Vec<usize> = Vec::with_capacity(candidates.len());
        let mut survivor_texts: Vec<String> = Vec::with_capacity(candidates.len());
        for (idx, text) in candidates.iter().enumerate() {
            let fidelity = Self::plane3_fidelity(text, copy_spans);
            let fluency = Self::fluency_score(text);
            let cpu_reject = if Self::is_degenerate(text)
                || Self::is_bare_copy_list(text, copy_spans)
            {
                Some("degenerate")
            } else if Self::has_glued_copy_span(text, copy_spans) {
                Some("gibberish_token")
            } else if expected_polarity.is_some()
                && !Self::check_polarity_faithfulness(text, expected_polarity, lang)
            {
                Some("polarity_mismatch")
            } else if expected_polarity.is_none()
                && Self::has_unrequested_negation(text, copy_spans)
            {
                Some("polarity_inversion")
            } else if Self::has_cross_clause_repetition(text, prior_clauses) {
                Some("cross_clause_repetition")
            } else if Self::has_ungrounded_hallucination(text, forbidden_terms) {
                Some("ungrounded_hallucination")
            } else if fidelity < self.config.min_plane3_fidelity {
                Some("missing_plane3_span")
            } else {
                None
            };
            if cpu_reject.is_none() {
                survivor_indices.push(idx);
                survivor_texts.push(text.clone());
            }
            pre_checks.push((fidelity, fluency, cpu_reject));
        }

        // Batch-encode ONLY CPU-surviving candidates when ContextualTextEncoder is available.
        let encoded_survivors: Option<Vec<Vec<f32>>> = match (ctx_enc, preverbal_plan) {
            (Some(enc), Some(plan)) if !survivor_texts.is_empty() && l2_norm(plan) > 1e-6 => enc
                .encode_sentences_owned(&survivor_texts, false, device)
                .ok(),
            _ => None,
        };
        let mut cos_by_idx: Vec<f32> = vec![0.5; candidates.len()];
        if let (Some(vecs), Some(plan)) = (&encoded_survivors, preverbal_plan) {
            for (s_pos, &cand_idx) in survivor_indices.iter().enumerate() {
                cos_by_idx[cand_idx] = vecs
                    .get(s_pos)
                    .map(|v| cosine_similarity(v, plan).clamp(-1.0, 1.0))
                    .unwrap_or(0.0);
            }
        }

        let mut scores = Vec::with_capacity(candidates.len());
        let mut best: Option<LeveltDraftScore> = None;
        for (idx, text) in candidates.iter().enumerate() {
            let (fidelity, fluency, cpu_reject) = pre_checks[idx];
            let cos = cos_by_idx[idx];
            let rejected_reason = cpu_reject.or_else(|| {
                if ctx_enc.is_some()
                    && preverbal_plan.is_some()
                    && cos < self.config.min_round_trip_cosine
                {
                    Some("low_round_trip_cosine")
                } else {
                    None
                }
            });
            let total_score = self.config.weight_fidelity * fidelity
                + self.config.weight_cosine * cos.clamp(0.0, 1.0)
                + self.config.weight_fluency * fluency;
            let ds = LeveltDraftScore {
                index: idx,
                text: text.clone(),
                plane3_fidelity: fidelity,
                round_trip_cosine: cos,
                fluency,
                total_score,
                rejected_reason,
            };
            if ds.rejected_reason.is_none()
                && best
                    .as_ref()
                    .map(|b| ds.total_score > b.total_score)
                    .unwrap_or(true)
            {
                best = Some(ds.clone());
            }
            scores.push(ds);
        }
        LeveltMonitorDecision {
            winner: best,
            scores,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{
        ConceptId, PolicyActionKind, RuntimeMemoryStats, SemanticCategory, SemanticRelationKind,
        PartOfSpeech, deterministic_unit_vec, stable_hash,
    };
    use neuroaxis_memory::{AssociativeMemory, RelationSource};

    use crate::model::{WorkspaceConfig, WorkspaceModel};

    fn build_test_engine() -> CognitiveEngine {
        let dim = 64;
        let device = Device::flex();
        let cfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let mut mem = AssociativeMemory::new(dim);
        let words = [
            ("forest", SemanticCategory::Location, PartOfSpeech::Noun),
            ("river", SemanticCategory::Location, PartOfSpeech::Noun),
            ("water", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
            ("tree", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
            ("bird", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
            ("planet", SemanticCategory::Location, PartOfSpeech::Noun),
            ("dragon", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
            ("unicorn", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ];
        let mut ids = Vec::new();
        for (w, cat, pos) in words {
            let emb = deterministic_unit_vec(stable_hash(w.as_bytes()), dim);
            let cid = mem
                .insert_concept(cat, pos, Some(w.to_string()), emb, None, 0)
                .expect("insert concept");
            mem.bind_lexeme_hebbian(w, LanguageTag::en(), cid, 0.95);
            ids.push((w, cid));
        }
        // Connect river <-> water strongly so inner-voice mention of river primes water recall.
        let river_id = ids.iter().find(|(w, _)| *w == "river").expect("river").1;
        let water_id = ids.iter().find(|(w, _)| *w == "water").expect("water").1;
        mem.strengthen_hebbian(&[(river_id, 0.9), (water_id, 0.9)], 0.75, 0.0);

        CognitiveEngine::new(model, mem, cfg, device)
    }

    fn make_thought(
        epoch: u64,
        is_idle: bool,
        is_inner_voice: bool,
        dispersion: f32,
        gate: f32,
        ws: Vec<f32>,
        draft: &str,
    ) -> ThoughtState {
        let mut actions = Vec::new();
        if !draft.is_empty() {
            actions.push(CognitiveAction::EmitConceptualResponse {
                active_concepts: vec![ConceptId(1)],
                summary: draft.to_string(),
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
                active_concepts: vec![(ConceptId(1), "forest".to_string(), 0.8)],
                recalled_associations: vec![(ConceptId(2), "river".to_string(), 0.7)],
                workspace_energy: 1.0,
                slot_energies: vec![0.4; 8],
                prediction_surprise: 0.3,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (PolicyActionKind::EmitConceptualResponse, 0.6),
                    (PolicyActionKind::FocusAssociation, 0.2),
                    (PolicyActionKind::InternalRuminate, 0.1),
                    (PolicyActionKind::StoreEpisode, 0.1),
                ],
                free_energy: 0.4,
                epistemic_dispersion: dispersion,
                aleatoric_spread: 0.0,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 0.5,
                timestamp_unix_secs: 1_700_000_000,
                router_gates: vec![(DecoderChannelKind::InnerVoice, gate)],
                is_inner_voice,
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
    fn inner_voice_blocks_permanent_relations_inductions_and_quarantine_promotions() {
        let mut engine = build_test_engine();
        let dim = engine.memory().dim();

        // Add a quarantined corpus concept and verify inner voice cannot promote it.
        let q_emb = deterministic_unit_vec(stable_hash(b"quarz_noise"), dim);
        let q_cid = engine
            .memory_mut()
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Noun,
                Some("quarz_noise".to_string()),
                q_emb,
                None,
                1,
            )
            .expect("insert quarantined");
        engine
            .memory_mut()
            .bind_lexeme_hebbian("quarz_noise", LanguageTag::en(), q_cid, 0.80);
        engine.memory_mut().quarantine_corpus_induced(q_cid, 1);
        assert!(engine.memory().is_quarantined(q_cid));

        let concepts_before = engine.memory().concept_count();
        let rels_before = engine.memory().relations().len();
        let syn_before = engine.memory().total_synapse_count();
        let ep_before = engine.memory().episode_count();

        let iv_pipe = InnerVoiceInputPipeline::new();
        let adversarial = iv_pipe.encode_text(
            LanguageTag::en(),
            "zorblax is a planet and dragon causes unicorn near quarz_noise".to_string(),
            dim,
        );
        let tel = engine.step(adversarial).expect("step inner voice");

        assert!(tel.is_inner_voice);
        assert!(tel.input_summary.starts_with("InnerVoice("));
        assert_eq!(engine.memory().concept_count(), concepts_before);
        assert_eq!(engine.memory().relations().len(), rels_before);
        assert_eq!(engine.memory().total_synapse_count(), syn_before);
        assert_eq!(engine.memory().episode_count(), ep_before);
        assert!(engine.memory().is_quarantined(q_cid));
        assert!(
            !tel.actions.iter().any(|a| matches!(
                a,
                CognitiveAction::InduceConcept { .. }
                    | CognitiveAction::LearnRelation { .. }
                    | CognitiveAction::AskQuestion { .. }
            )),
            "inner voice must never emit induction, relation, or curiosity actions"
        );

        // Direct memory API must also hard-reject RelationSource::InnerVoice.
        let dragon = engine
            .memory()
            .lookup_lexeme(&LanguageTag::en(), "dragon")
            .and_then(|v| v.first().map(|(c, _)| *c))
            .expect("dragon");
        let unicorn = engine
            .memory()
            .lookup_lexeme(&LanguageTag::en(), "unicorn")
            .and_then(|v| v.first().map(|(c, _)| *c))
            .expect("unicorn");
        let st = engine.memory_mut().learn_relation_with_source_status(
            dragon,
            SemanticRelationKind::Causes,
            unicorn,
            0.2,
            2,
            RelationSource::InnerVoice,
        );
        assert_eq!(st, neuroaxis_memory::RelationLearnStatus::Rejected);
        assert_eq!(engine.memory().relations().len(), rels_before);
    }

    #[test]
    fn inner_voice_loop_enforces_cooldown_echo_suppression_idle_inhibition_and_length_cap() {
        let cfg = InnerVoiceConfig {
            cooldown_epochs: 3,
            max_consecutive: 2,
            max_tokens: 6,
            max_chars: 40,
            echo_cosine_threshold: 0.90,
            ..InnerVoiceConfig::default()
        };
        let mut pipe = InnerVoiceOutputPipeline::with_native_fallback(cfg);

        let v1 = deterministic_unit_vec(101, 64);
        let v2 = deterministic_unit_vec(202, 64);
        let v3 = deterministic_unit_vec(303, 64);

        // 1. Idle must be hard-inhibited.
        let t_idle = make_thought(1, true, false, 0.5, 0.8, v1.clone(), "should not speak");
        assert!(pipe.evaluate_thought(&t_idle, &v1).is_none());
        assert_eq!(pipe.stats().inhibited_idle_or_sleep, 1);

        // 2. Background imagination must remain hard-inhibited.
        let mut t_img = make_thought(2, false, false, 0.5, 0.8, v1.clone(), "imagination");
        t_img.telemetry.is_imagination = true;
        assert!(pipe.evaluate_thought(&t_img, &v1).is_none());
        assert_eq!(pipe.stats().inhibited_recursive_inner_voice, 1);

        // 3. Valid trigger emits & enforces token/char cap.
        let long_draft = "one two three four five six seven eight nine ten eleven twelve";
        let t_ok = make_thought(3, false, false, 0.25, 0.30, v1.clone(), long_draft);
        let u1 = pipe.evaluate_thought(&t_ok, &v1).expect("first emission");
        assert!(u1.text.split_whitespace().count() <= 6);
        assert!(u1.text.chars().count() <= 40);

        // 4. Cooldown blocks immediate next epoch even with distinct latent.
        let t_cd = make_thought(4, false, false, 0.40, 0.50, v2.clone(), "too soon");
        assert!(pipe.evaluate_thought(&t_cd, &v2).is_none());
        assert_eq!(pipe.stats().inhibited_cooldown, 1);

        // 5. After cooldown, identical latent signature is blocked by self-echo suppressor.
        let t_echo = make_thought(7, false, false, 0.40, 0.50, v1.clone(), "same thought");
        assert!(pipe.evaluate_thought(&t_echo, &v1).is_none());
        assert_eq!(pipe.stats().inhibited_echo, 1);

        // 6. Distinct latent after cooldown succeeds (consecutive = 2), then 3rd is capped.
        let t_ok2 = make_thought(8, false, false, 0.40, 0.50, v2.clone(), "distinct thought");
        assert!(pipe.evaluate_thought(&t_ok2, &v2).is_some());
        let t_cap = make_thought(12, false, false, 0.40, 0.50, v3.clone(), "third consecutive");
        assert!(pipe.evaluate_thought(&t_cap, &v3).is_none());
        assert_eq!(pipe.stats().inhibited_max_consecutive, 1);
    }

    #[test]
    fn inner_voice_primes_associative_recall_without_memory_pollution() {
        let mut engine = build_test_engine();
        let dim = engine.memory().dim();
        let concepts_before = engine.memory().concept_count();
        let rels_before = engine.memory().relations().len();
        let syn_before = engine.memory().total_synapse_count();

        // Step an unrelated external utterance ("forest") then inject guarded inner voice ("river").
        let _ = engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "forest".to_string(),
            })
            .expect("external step");

        let iv = InnerVoiceInputPipeline::new().encode_text(
            LanguageTag::en(),
            "river".to_string(),
            dim,
        );
        let tel_iv = engine.step(iv).expect("inner voice step");
        assert!(tel_iv.is_inner_voice);
        // Active concepts must include river at reduced salience <= 0.55 and recall water via Hebbian link.
        let has_water_recall = tel_iv
            .recalled_associations
            .iter()
            .any(|(_, lbl, _)| lbl == "water");
        assert!(
            has_water_recall,
            "expected inner voice mentioning 'river' to prime associative recall of 'water': {:?}",
            tel_iv.recalled_associations
        );
        assert_eq!(engine.memory().concept_count(), concepts_before);
        assert_eq!(engine.memory().relations().len(), rels_before);
        assert_eq!(engine.memory().total_synapse_count(), syn_before);
    }

    #[test]
    fn levelt_self_monitor_rejects_degenerate_and_ungrounded_drafts() {
        let mon = LeveltSelfMonitor::default();
        assert!(LeveltSelfMonitor::is_degenerate("cachorra é um tipo de um canídeo"));
        assert!(LeveltSelfMonitor::is_degenerate("word word repeated here"));
        assert!(LeveltSelfMonitor::is_degenerate("this has [MASK] left"));
        assert!(!LeveltSelfMonitor::is_degenerate("Obsidian is dark volcanic glass."));

        let candidates = vec![
            "obsidian is a type of a rock".to_string(),
            "obsidian is volcanic glass near mars".to_string(),
            "Obsidian is dark volcanic glass.".to_string(),
        ];
        let copy_spans = vec!["obsidian".to_string(), "volcanic glass".to_string()];
        let forbidden = vec!["mars".to_string()];
        let dec = mon.select_best_draft(&candidates, &copy_spans, &forbidden, None, None, &Device::flex());
        assert_eq!(dec.scores[0].rejected_reason, Some("degenerate"));
        assert_eq!(dec.scores[1].rejected_reason, Some("ungrounded_hallucination"));
        assert_eq!(dec.winner.as_ref().map(|w| w.index), Some(2));
    }

    #[test]
    fn m101_levelt_self_monitor_rejects_broken_glue_and_interior_periods() {
        for bad in [
            "wolf a of canine.",
            "canino um de pinguim.",
            "Specifically, penguin. bird.",
            "Aqui, lince. gato-bravo.",
            "Using can. container.",
            "broken.. punctuation.",
        ] {
            assert!(
                LeveltSelfMonitor::has_broken_infill(bad),
                "expected has_broken_infill({bad:?}) == true"
            );
            assert!(
                LeveltSelfMonitor::is_degenerate(bad),
                "expected is_degenerate({bad:?}) == true"
            );
        }
        for ok in [
            "wolf is a canine.",
            "Na memória, lince é um felino.",
            "Need context on zqvplk. What is it?",
            "Using hound for a dog.",
            "ainda não conheço 'oque'. o que é?",
        ] {
            assert!(
                !LeveltSelfMonitor::has_broken_infill(ok),
                "expected has_broken_infill({ok:?}) == false"
            );
            assert!(
                !LeveltSelfMonitor::is_degenerate(ok),
                "expected is_degenerate({ok:?}) == false"
            );
        }
    }

    #[test]
    fn m105_monitor_rejects_polarity_inversion_stray_subwords_and_copula_preps() {
        for bad in [
            "In memory, falcon is in raptor.",
            "Specifically, copper is in alloy.",
            "Also, copper is s conductive.",
            "Also, salmon is f migratory.",
            "Orchid is, blossom.",
            "Lince é de felino.",
            "In memory, falcon is \" swift.",
            "Granite is used for of sculpture.",
        ] {
            assert!(
                LeveltSelfMonitor::has_broken_infill(bad),
                "expected has_broken_infill({bad:?}) == true"
            );
            assert!(
                LeveltSelfMonitor::is_degenerate(bad),
                "expected is_degenerate({bad:?}) == true"
            );
        }
        assert!(LeveltSelfMonitor::has_unrequested_negation(
            "Granite is not stone.",
            &["granite".to_string(), "stone".to_string()]
        ));
        assert!(LeveltSelfMonitor::has_unrequested_negation(
            "Lince não é felino.",
            &["lince".to_string(), "felino".to_string()]
        ));
        assert!(!LeveltSelfMonitor::has_unrequested_negation(
            "Granite is not stone.",
            &["granite".to_string(), "not stone".to_string()]
        ));
        assert!(!LeveltSelfMonitor::has_unrequested_negation(
            "Granite is a stone.",
            &["granite".to_string(), "stone".to_string()]
        ));
        for good in [
            "In memory, falcon is a raptor.",
            "Also, copper is conductive.",
            "It is found in cliff.",
            "Lince é um felino.",
            "Also, wolf is a canine.",
        ] {
            assert!(
                !LeveltSelfMonitor::is_degenerate(good),
                "expected is_degenerate({good:?}) == false"
            );
        }
    }

    #[test]
    fn m111_inner_voice_deliberative_chain_bounded_to_k3_and_echo_guarded() {
        let cfg = InnerVoiceConfig {
            cooldown_epochs: 1,
            max_consecutive: 4,
            max_deliberative_chain: 3,
            echo_cosine_threshold: 0.90,
            ..InnerVoiceConfig::default()
        };
        let mut pipe = InnerVoiceOutputPipeline::with_native_fallback(cfg);
        let v1 = deterministic_unit_vec(11, 64);
        let v2 = deterministic_unit_vec(22, 64);
        let v3 = deterministic_unit_vec(33, 64);
        let v4 = deterministic_unit_vec(44, 64);

        // Step 0 (external thought) emits.
        let t0 = make_thought(1, false, false, 0.4, 0.5, v1.clone(), "first thought about river");
        assert!(pipe.evaluate_thought(&t0, &v1).is_some());
        // Steps 1 & 2 (inner voice) emit within bounded K<=3 deliberative chain.
        let t1 = make_thought(2, false, true, 0.4, 0.5, v2.clone(), "second thought about flow");
        assert!(pipe.evaluate_thought(&t1, &v2).is_some());
        let t2 = make_thought(3, false, true, 0.4, 0.5, v3.clone(), "third thought about ocean");
        assert!(pipe.evaluate_thought(&t2, &v3).is_some());
        // Step 3 (inner voice) is capped at max_deliberative_chain = 3.
        let t3 = make_thought(4, false, true, 0.4, 0.5, v4.clone(), "fourth thought blocked");
        assert!(pipe.evaluate_thought(&t3, &v4).is_none());
        assert_eq!(pipe.stats().inhibited_recursive_inner_voice, 1);

        // Echo suppression still blocks repeated latent signature after external reset.
        pipe.observe_external_stimulus();
        let t_echo = make_thought(10, false, true, 0.4, 0.5, v1.clone(), "echo thought");
        assert!(pipe.evaluate_thought(&t_echo, &v1).is_none());
        assert_eq!(pipe.stats().inhibited_echo, 1);
    }

    #[test]
    fn m111_default_cooldown_allows_consecutive_inner_voice_chain_but_blocks_external_spam() {
        let cfg = InnerVoiceConfig::default();
        assert_eq!(cfg.cooldown_epochs, 3);
        let mut pipe = InnerVoiceOutputPipeline::with_native_fallback(cfg);
        let v1 = deterministic_unit_vec(71, 64);
        let v2 = deterministic_unit_vec(72, 64);
        let v3 = deterministic_unit_vec(73, 64);
        let v4 = deterministic_unit_vec(74, 64);

        // External trigger emits at epoch 1.
        let t0 = make_thought(1, false, false, 0.4, 0.5, v1.clone(), "external trigger");
        assert!(pipe.evaluate_thought(&t0, &v1).is_some());
        // Consecutive inner-voice steps 1 & 2 succeed despite default cooldown_epochs=3.
        let t1 = make_thought(2, false, true, 0.4, 0.5, v2.clone(), "inner step one");
        assert!(pipe.evaluate_thought(&t1, &v2).is_some());
        let t2 = make_thought(3, false, true, 0.4, 0.5, v3.clone(), "inner step two");
        assert!(pipe.evaluate_thought(&t2, &v3).is_some());
        // External trigger immediately after (epoch 4, delta=1 < cooldown=3) is still throttled.
        pipe.observe_external_stimulus();
        let t_ext_spam = make_thought(4, false, false, 0.4, 0.5, v4.clone(), "external too soon");
        assert!(pipe.evaluate_thought(&t_ext_spam, &v4).is_none());
        assert_eq!(pipe.stats().inhibited_cooldown, 1);
    }

    #[test]
    fn m111_levelt_monitor_polarity_faithfulness_and_cross_clause_repetition() {
        assert!(LeveltSelfMonitor::check_polarity_faithfulness(
            "Yes, lichen is an organism.",
            Some(true),
            "en"
        ));
        assert!(!LeveltSelfMonitor::check_polarity_faithfulness(
            "No, lichen is not a mineral.",
            Some(true),
            "en"
        ));
        assert!(LeveltSelfMonitor::check_polarity_faithfulness(
            "Não, liquen não é mineral.",
            Some(false),
            "pt"
        ));
        assert!(!LeveltSelfMonitor::check_polarity_faithfulness(
            "Sim, liquen é mineral.",
            Some(false),
            "pt"
        ));
        assert!(LeveltSelfMonitor::has_cross_clause_repetition(
            "Obsidian is dark volcanic glass formed fast.",
            &["Obsidian is dark volcanic glass.".to_string()]
        ));
        assert!(!LeveltSelfMonitor::has_cross_clause_repetition(
            "Pumice is light and floats on water.",
            &["Obsidian is dark volcanic glass.".to_string()]
        ));
    }

    #[test]
    fn p1c_cpu_short_circuit_skips_lookup_on_rejected_drafts() {
        let monitor = LeveltSelfMonitor::new(LeveltMonitorConfig::default());
        let candidates = vec![
            "aaa bbb ccc ddd eee fff ggg".to_string(),
            "No, lichen is not a mineral.".to_string(),
            "Yes, lichen is an organism.".to_string(),
        ];
        let copy_spans = vec!["lichen".to_string()];
        let dev = burn::prelude::Device::default().without_autodiff();
        let cfg = neuroaxis_grounding::ContextualTextV2Config {
            vocab_size: 256,
            d_model: 16,
            n_layers: 1,
            n_heads: 2,
            head_dim: 8,
            d_ff: 32,
            dim: 32,
            max_seq_len: 16,
            ..Default::default()
        };
        let enc = neuroaxis_grounding::ContextualTextV2Handle::new(
            neuroaxis_grounding::ContextualTextEncoderV2::new(&cfg, &dev),
            std::sync::Arc::new(neuroaxis_grounding::RealizerBpeTokenizer::from_merges(
                256,
                Vec::new(),
            )),
            neuroaxis_grounding::ContextualTextV2Meta::default(),
        );
        let plan = vec![0.1f32; 32];
        let calls = std::cell::Cell::new(0usize);
        let decision = monitor.select_best_clause_draft_with_lookup(
            &candidates,
            &copy_spans,
            &[],
            Some(true),
            "en",
            &[],
            Some(&plan),
            Some(&enc),
            |_| {
                calls.set(calls.get() + 1);
                None
            },
            &dev,
        );
        // Draft 0 and Draft 1 fail polarity on CPU; only surviving drafts enter ctx_enc.
        assert_eq!(decision.scores[0].rejected_reason, Some("polarity_mismatch"));
        assert_eq!(decision.scores[1].rejected_reason, Some("polarity_mismatch"));
        // ContextualTextV2Handle uses BPE directly (ignoring the legacy lookup closure), so
        // short-circuited drafts retain the default unencoded cosine (0.5) while the survivor
        // is encoded through ctx_enc.
        assert_eq!(calls.get(), 0, "legacy lookup closure is unused by ContextualTextV2Handle");
        assert!((decision.scores[0].round_trip_cosine - 0.5).abs() < 1e-6);
        assert!((decision.scores[1].round_trip_cosine - 0.5).abs() < 1e-6);
        assert!(
            decision.scores[2].rejected_reason.is_none()
                || decision.scores[2].rejected_reason == Some("low_round_trip_cosine")
        );
    }

    #[test]
    fn m124_negative_polarity_and_glued_copy_span_checks() {
        assert!(!LeveltSelfMonitor::check_polarity_faithfulness(
            "Nein und geyser ist stern.",
            Some(false),
            "de"
        ));
        assert!(LeveltSelfMonitor::check_polarity_faithfulness(
            "Nein, geyser ist ein quelle (nicht stern).",
            Some(false),
            "de"
        ));
        assert!(LeveltSelfMonitor::check_polarity_faithfulness(
            "Não, liquen é um(a) organismo (não mineral).",
            Some(false),
            "pt"
        ));
        assert!(LeveltSelfMonitor::has_glued_copy_span(
            "Obsidiana, pomes é igneaham, ignea.",
            &["ignea".to_string(), "pomes".to_string()]
        ));
        assert!(!LeveltSelfMonitor::has_glued_copy_span(
            "Both obsidian and pumice share igneous rock.",
            &["obsidian".to_string(), "pumice".to_string()]
        ));
        // Unseeded language with no lexicon entry should only flag glued copy spans.
        let lex = SurfaceLexicon::from_pairs(vec![
            ("en".to_string(), "hello".to_string()),
            ("es".to_string(), "hola".to_string()),
            ("es".to_string(), "por".to_string()),
        ]);
        assert!(
            LeveltSelfMonitor::unknown_gibberish_words(
                "Bonjour monde.",
                "fr",
                &[],
                &[],
                Some(&lex),
                None
            )
            .is_empty()
        );
        let gib = LeveltSelfMonitor::unknown_gibberish_words(
            "¡Hola! enado por y.",
            "es",
            &[],
            &[],
            Some(&lex),
            None,
        );
        assert_eq!(gib, vec!["enado".to_string()]);
    }

    #[test]
    fn m124_4_rejects_verbless_bare_copy_list() {
        let spans = vec!["Quasar".to_string(), "galaxy".to_string()];
        assert!(LeveltSelfMonitor::is_bare_copy_list("Quasar, galaxy.", &spans));
        assert!(LeveltSelfMonitor::is_bare_copy_list(
            "Gletscher, eismasse.",
            &["Gletscher".to_string(), "eismasse".to_string()]
        ));
        assert!(!LeveltSelfMonitor::is_bare_copy_list("Quasar is a galaxy.", &spans));
        assert!(!LeveltSelfMonitor::is_bare_copy_list("Quasar.", &["Quasar".to_string()]));
        assert!(LeveltSelfMonitor::is_degenerate("Earlier I saw aurora and aurora."));
        assert!(LeveltSelfMonitor::is_degenerate("Vorhin habe ich fjord und fjord gesehen."));
        assert!(!LeveltSelfMonitor::is_degenerate("Earlier I saw aurora."));

        // Legitimate parallel comparisons & cross-sentence chains must NOT be flagged degenerate.
        for ok in [
            "cedar is conifer compared to spruce is conifer.",
            "cedro é arvore enquanto pinheiro é arvore",
            "cedro es un árbol, pino es un árbol.",
            "The proposition that \"whale is fish\" is not true. The proposition that \"whale is mammal\" is true.",
            "Die Aussage, dass ein Wal ein Fisch ist, ist nicht wahr. Die Aussage, dass ein Wal ein Tier ist, ist wahr.",
            "Ventil befand sich in Rohr. Rohr ist Teil von Gehäuse.",
        ] {
            assert!(
                !LeveltSelfMonitor::is_degenerate(ok),
                "legitimate parallel text falsely flagged degenerate: {ok}"
            );
        }
        // Actual looping / repetition must still be rejected.
        for bad in [
            "fetch clean unlock fetch clean unlock",
            "a b a b a b",
            "the valve is open. the valve is open.",
            "word word repeated here",
        ] {
            assert!(
                LeveltSelfMonitor::is_degenerate(bad),
                "degenerate text was not rejected: {bad}"
            );
        }
    }

    #[test]
    fn m134_inner_voice_reenters_thought_ir_and_concept_latents_without_text_vocoder() {
        let mut engine = build_test_engine();
        let dim = engine.memory().dim();
        let river = engine
            .memory()
            .resolve_lexeme(&LanguageTag::en(), "river")
            .first()
            .map(|&(c, _)| c)
            .expect("river concept");
        let river_emb = engine
            .memory()
            .concept_embedding(river)
            .expect("river emb")
            .to_vec();

        // Nonexistent checkpoint dir proves zero `text_vocoder_512d.bpk` dependency.
        let mut iv = InnerVoiceLoop::from_ckpt_dir(
            InnerVoiceConfig {
                cooldown_epochs: 1,
                max_consecutive: 2,
                ..InnerVoiceConfig::default()
            },
            Path::new("/nonexistent/m134_no_vocoder_ckpt_dir"),
            dim,
            Device::flex(),
        );
        assert!(!iv.output().has_realizer());

        let concepts_before = engine.memory().concept_count();
        let rels_before = engine.memory().relations().len();
        let syn_before = engine.memory().total_synapse_count();

        let thought = ThoughtState {
            epoch: 4,
            elapsed_ms: 0,
            step_latency_ms: 0.0,
            preferred_lang: LanguageTag::en(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            telemetry: EpochTelemetry {
                epoch: 4,
                input_summary: "river".to_string(),
                active_concepts: vec![(river, "river".to_string(), 0.9)],
                recalled_associations: Vec::new(),
                workspace_energy: 0.5,
                slot_energies: Vec::new(),
                prediction_surprise: 0.1,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (neuroaxis_core::PolicyActionKind::InternalRuminate, 0.1),
                    (neuroaxis_core::PolicyActionKind::FocusAssociation, 0.1),
                    (neuroaxis_core::PolicyActionKind::StoreEpisode, 0.1),
                    (neuroaxis_core::PolicyActionKind::EmitConceptualResponse, 0.7),
                ],
                free_energy: 0.0,
                epistemic_dispersion: 0.5,
                aleatoric_spread: 0.0,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 1.0,
                timestamp_unix_secs: 0,
                router_gates: Vec::new(),
                is_inner_voice: false,
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
                thought_ir: Some(ThoughtIR {
                    speech_act: neuroaxis_core::ThoughtSpeechAct::Answer,
                    target_lang: LanguageTag::en(),
                    nodes: vec![ThoughtNode::NamedConcept {
                        id: river,
                        surface: "river".to_string(),
                    }],
                    verbatim_spans: vec!["river".to_string()],
                    ..Default::default()
                }),
                turn_speech_plan: None,
                contrast_correction: None,
                actions: Vec::new(),
            },
            context_state: river_emb.clone(),
            memory_stats: RuntimeMemoryStats::default(),
        };

        let utt = iv
            .output_mut()
            .evaluate_thought_with_engine(&thought, &river_emb, &engine)
            .expect("inner voice utterance");
        assert!(utt.thought_ir.is_some());
        assert!(utt.text.to_ascii_lowercase().contains("river"));
        assert_eq!(utt.latent_signature.len(), dim);

        let frame = iv.input().encode_utterance(&utt, dim);
        match &frame {
            SensoryInput::PerceptualFrame(sf) => {
                assert_eq!(sf.modality, ModalityId::inner_voice());
                assert!(l2_norm(&sf.embedding) > 0.99);
            }
            _ => panic!("expected PerceptualFrame"),
        }
        let tel_iv = engine.step(frame).expect("re-enter inner voice");
        assert!(tel_iv.is_inner_voice);
        assert!(
            tel_iv
                .recalled_associations
                .iter()
                .any(|(_, lbl, _)| lbl == "water"),
            "expected inner voice latent+ThoughtIR to prime 'water': {:?}",
            tel_iv.recalled_associations
        );
        assert_eq!(engine.memory().concept_count(), concepts_before);
        assert_eq!(engine.memory().relations().len(), rels_before);
        assert_eq!(engine.memory().total_synapse_count(), syn_before);
    }
}
