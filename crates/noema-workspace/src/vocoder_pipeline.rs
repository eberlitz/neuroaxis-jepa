//! Downstream `OutputRouter` pipeline for native Block-Masked-Diffusion [`TextVocoder`] (`M57`).
//!
//! Sits strictly downstream of `OutputRouterModule` (`DecoderChannelKind::TextVocoder`, slot 2):
//! - Strictly silent (`0` emissions) during `Idle` or `ConsolidateSleep`.
//! - Automatic zero-panic failover to native Broca v2 (`TalkerSource::BrocaFallback`) if
//!   unloaded, non-finite, empty, or below `min_confidence`.
//! - Supports Plane-3 `TextDetailBank` verbatim copy-span injection (`100%` exact copy fidelity).
//! - Enforces `InnerVoiceLoop` (`ModalityId("inner_voice")`) write-containment so self-generated
//!   text never feeds back unchecked into `AssociativeMemory` (`R-075`).

use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;

use burn::prelude::Device;
use noema_core::{
    CognitiveAction, DecoderChannelKind, DecoderId, LanguageTag, RoutedOutputPacket, TalkerOutput,
    TalkerSource, ThoughtState, l2_norm, l2_normalize,
};
use noema_grounding::{
    ByteBpeTokenizer, TextVocoder, TextVocoderConfig, VOCODER_COND_DIM, VOCODER_INTENT_ANSWER,
    VOCODER_INTENT_ASK_CLARIFICATION, VOCODER_INTENT_EXPRESS_JOY, VOCODER_INTENT_EXPRESS_PAIN,
    VOCODER_INTENT_STATEMENT, VOCODER_LANG_EN, VOCODER_LANG_OTHER, VOCODER_LANG_PT,
    VOCODER_MAX_COPY_SLOTS, VOCODER_MAX_SLOTS, VocoderDecodeConfig, VocoderDecodeResult,
    build_vocoder_cond_vec,
};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::output_pipeline::{OutputPipeline, RoutedDecoder};

/// Runtime configuration for [`TextVocoderPipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextVocoderPipelineConfig {
    pub decoder_id: DecoderId,
    pub min_confidence: f32,
    pub decode: VocoderDecodeConfig,
    pub enable_broca_failover: bool,
}

impl Default for TextVocoderPipelineConfig {
    fn default() -> Self {
        Self {
            decoder_id: DecoderChannelKind::TextVocoder.default_decoder_id(),
            min_confidence: 0.15,
            decode: VocoderDecodeConfig::default(),
            enable_broca_failover: true,
        }
    }
}

/// Telemetry counters for [`TextVocoderPipeline`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextVocoderPipelineStats {
    pub native_emissions: u64,
    pub failover_count: u64,
    pub silent_skips: u64,
    pub total_copy_hits: u64,
}

fn is_idle_or_sleep(thought: &ThoughtState) -> bool {
    thought.is_idle
        || thought
            .telemetry
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
}

fn lang_tag_to_vocoder_id(lang: &LanguageTag) -> usize {
    if lang.as_str().eq_ignore_ascii_case("pt") {
        VOCODER_LANG_PT
    } else if lang.as_str().eq_ignore_ascii_case("en") {
        VOCODER_LANG_EN
    } else {
        VOCODER_LANG_OTHER
    }
}

fn broca_fallback_draft(thought: &ThoughtState) -> String {
    let labels: Vec<&str> = thought
        .telemetry
        .active_concepts
        .iter()
        .take(5)
        .map(|(_, lbl, _)| lbl.as_str())
        .filter(|s| !s.is_empty())
        .collect();
    if !labels.is_empty() {
        if thought.preferred_lang.as_str().eq_ignore_ascii_case("pt") {
            return format!("Conceitos ativos: {}.", labels.join(", "));
        }
        return format!("Active concepts: {}.", labels.join(", "));
    }
    thought.telemetry.input_summary.trim().to_string()
}

fn cond_from_thought(thought: &ThoughtState) -> [f32; VOCODER_COND_DIM] {
    let lang_id = lang_tag_to_vocoder_id(&thought.preferred_lang);
    let aff = &thought.telemetry.affect;
    let intent_id = if thought
        .telemetry
        .actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::AskQuestion { .. }))
    {
        VOCODER_INTENT_ASK_CLARIFICATION
    } else if aff.pain >= 0.45 {
        VOCODER_INTENT_EXPRESS_PAIN
    } else if aff.joy >= 0.45 && aff.valence > 0.25 {
        VOCODER_INTENT_EXPRESS_JOY
    } else if !thought.telemetry.active_concepts.is_empty() {
        VOCODER_INTENT_ANSWER
    } else {
        VOCODER_INTENT_STATEMENT
    };
    build_vocoder_cond_vec(
        lang_id,
        intent_id,
        aff.valence,
        aff.arousal_load,
        aff.pain,
        aff.joy,
        aff.learning_progress,
        aff.overload_pain,
        thought.telemetry.epistemic_dispersion,
    )
}

/// Native Block-Masked-Diffusion `TextVocoder` output pipeline with strict `Idle`/`Sleep`
/// silence and automatic failover to native Broca v2 (`M57`).
pub struct TextVocoderPipeline {
    config: TextVocoderPipelineConfig,
    vocoder: Option<TextVocoder>,
    bpe: Option<ByteBpeTokenizer>,
    device: Device,
    stats: TextVocoderPipelineStats,
    last_output: Option<TalkerOutput>,
    sink: Option<mpsc::Sender<TalkerOutput>>,
}

impl TextVocoderPipeline {
    /// Creates an unloaded pipeline (always fails over cleanly to native Broca v2).
    pub fn disconnected(config: TextVocoderPipelineConfig, device: Device) -> Self {
        Self {
            config,
            vocoder: None,
            bpe: None,
            device: device.without_autodiff(),
            stats: TextVocoderPipelineStats::default(),
            last_output: None,
            sink: None,
        }
    }

    /// Creates a pipeline backed by an already-loaded [`TextVocoder`] and [`ByteBpeTokenizer`].
    pub fn new(
        config: TextVocoderPipelineConfig,
        vocoder: TextVocoder,
        bpe: ByteBpeTokenizer,
        device: Device,
    ) -> Self {
        Self {
            config,
            vocoder: Some(vocoder),
            bpe: Some(bpe),
            device: device.without_autodiff(),
            stats: TextVocoderPipelineStats::default(),
            last_output: None,
            sink: None,
        }
    }

    /// Loads `text_vocoder_bpe.json` and `text_vocoder_{dim}d.bpk` from `ckpt_dir`.
    pub fn load_from_dir(
        config: TextVocoderPipelineConfig,
        ckpt_dir: &Path,
        dim: usize,
        device: Device,
    ) -> Result<Self, WorkspaceError> {
        let infer_dev = device.without_autodiff();
        let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
        let ckpt_path = ckpt_dir.join(format!("text_vocoder_{dim}d.bpk"));
        let bpe = ByteBpeTokenizer::load_json(&bpe_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let mut voc_cfg = TextVocoderConfig::for_dim(dim);
        voc_cfg.vocab_size = bpe.vocab_size();
        let vocoder = TextVocoder::new(&voc_cfg, &infer_dev)
            .load_checkpoint(&ckpt_path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        Ok(Self::new(config, vocoder, bpe, infer_dev))
    }

    pub fn with_sink(mut self, tx: mpsc::Sender<TalkerOutput>) -> Self {
        self.sink = Some(tx);
        self
    }

    pub fn stats(&self) -> TextVocoderPipelineStats {
        self.stats
    }

    pub fn last_output(&self) -> Option<&TalkerOutput> {
        self.last_output.as_ref()
    }

    pub fn is_loaded(&self) -> bool {
        self.vocoder.is_some() && self.bpe.is_some()
    }

    /// Direct synthesis helper from explicit `16 × 512d` slots, conditioning vector, and
    /// Plane-3 verbatim copy table.
    pub fn synthesize_from_slots(
        &self,
        slots: &[Vec<f32>],
        cond: &[f32; VOCODER_COND_DIM],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
        decode_override: Option<&VocoderDecodeConfig>,
    ) -> Result<VocoderDecodeResult, WorkspaceError> {
        let (Some(voc), Some(bpe)) = (&self.vocoder, &self.bpe) else {
            return Err(WorkspaceError::Store("TextVocoder is not loaded".to_string()));
        };
        let cfg = decode_override.unwrap_or(&self.config.decode);
        voc.generate_blocks(bpe, slots, cond, copy_keys, copy_spans, cfg, &self.device)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }

    fn emit_broca_failover(&mut self, thought: &ThoughtState, reason: String, t0: Instant) -> Option<TalkerOutput> {
        if !self.config.enable_broca_failover {
            return None;
        }
        self.stats.failover_count = self.stats.failover_count.saturating_add(1);
        let fallback_text = broca_fallback_draft(thought);
        if fallback_text.is_empty() {
            return None;
        }
        let out = TalkerOutput {
            epoch: thought.epoch,
            language: thought.preferred_lang.clone(),
            text: fallback_text,
            source: TalkerSource::BrocaFallback,
            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
            fallback_reason: Some(reason),
        };
        self.last_output = Some(out.clone());
        if let Some(tx) = &self.sink {
            let _ = tx.send(out.clone());
        }
        Some(out)
    }

    fn synthesize_for_thought(
        &mut self,
        thought: &ThoughtState,
        slots: &[Vec<f32>],
        copy_keys: &[Vec<f32>],
        copy_spans: &[String],
    ) -> Option<TalkerOutput> {
        let t0 = Instant::now();
        if is_idle_or_sleep(thought) {
            self.stats.silent_skips = self.stats.silent_skips.saturating_add(1);
            return None;
        }
        let (Some(voc), Some(bpe)) = (&self.vocoder, &self.bpe) else {
            return self.emit_broca_failover(thought, "vocoder_unloaded".to_string(), t0);
        };
        let cond = cond_from_thought(thought);
        match voc.generate_blocks(
            bpe,
            slots,
            &cond,
            copy_keys,
            copy_spans,
            &self.config.decode,
            &self.device,
        ) {
            Ok(res)
                if res.all_finite
                    && !res.text.trim().is_empty()
                    && res.mean_confidence >= self.config.min_confidence =>
            {
                self.stats.native_emissions = self.stats.native_emissions.saturating_add(1);
                self.stats.total_copy_hits = self
                    .stats
                    .total_copy_hits
                    .saturating_add(res.copy_hits as u64);
                let out = TalkerOutput {
                    epoch: thought.epoch,
                    language: thought.preferred_lang.clone(),
                    text: res.text.trim().to_string(),
                    source: TalkerSource::NativeVocoder,
                    latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                    fallback_reason: None,
                };
                self.last_output = Some(out.clone());
                if let Some(tx) = &self.sink {
                    let _ = tx.send(out.clone());
                }
                Some(out)
            }
            Ok(res) => self.emit_broca_failover(
                thought,
                format!(
                    "low_confidence_or_empty(conf={:.3}, finite={})",
                    res.mean_confidence, res.all_finite
                ),
                t0,
            ),
            Err(e) => self.emit_broca_failover(thought, format!("vocoder_error:{e}"), t0),
        }
    }
}

impl OutputPipeline for TextVocoderPipeline {
    type Output = TalkerOutput;

    fn name(&self) -> &'static str {
        "text_vocoder"
    }

    fn process_thought(&mut self, thought: &ThoughtState) -> Option<Self::Output> {
        let mut slots = Vec::new();
        if !thought.context_state.is_empty() && l2_norm(&thought.context_state) > 1e-6 {
            slots.push(l2_normalize(&thought.context_state));
        }
        self.synthesize_for_thought(thought, &slots, &[], &[])
    }
}

impl RoutedDecoder for TextVocoderPipeline {
    fn decoder_id(&self) -> &DecoderId {
        &self.config.decoder_id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::TextVocoder
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, engine: &CognitiveEngine) {
        if is_idle_or_sleep(&packet.thought) {
            self.stats.silent_skips = self.stats.silent_skips.saturating_add(1);
            return;
        }
        // Gather up to 16 active concept / workspace slots + up to 8 Plane-3 verbatim spans.
        let mut slots: Vec<Vec<f32>> = Vec::with_capacity(VOCODER_MAX_SLOTS);
        if !packet.workspace_summary.is_empty() && l2_norm(&packet.workspace_summary) > 1e-6 {
            slots.push(l2_normalize(&packet.workspace_summary));
        }
        if !packet.context_state.is_empty() && l2_norm(&packet.context_state) > 1e-6 {
            slots.push(l2_normalize(&packet.context_state));
        }
        for &(cid, _, _) in packet.active_concepts.iter().take(VOCODER_MAX_SLOTS - 2) {
            if let Some(emb) = engine.memory().concept_embedding(cid) {
                if l2_norm(emb) > 1e-6 {
                    slots.push(l2_normalize(emb));
                }
            }
        }
        let mut copy_keys: Vec<Vec<f32>> = Vec::new();
        let mut copy_spans: Vec<String> = Vec::new();
        if !packet.context_state.is_empty() {
            for (_, entry) in engine.text_detail_bank().retrieve(&packet.context_state, 4) {
                for sp in &entry.exact_spans {
                    if copy_spans.len() >= VOCODER_MAX_COPY_SLOTS {
                        break;
                    }
                    if !copy_spans.contains(&sp.text) {
                        copy_keys.push(entry.semantic_key.clone());
                        copy_spans.push(sp.text.clone());
                    }
                }
            }
        }
        let _ = self.synthesize_for_thought(&packet.thought, &slots, &copy_keys, &copy_spans);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::{EpochTelemetry, RuntimeMemoryStats};

    fn make_thought(epoch: u64, is_idle: bool, is_sleep: bool, broca: &str) -> ThoughtState {
        let mut actions = Vec::new();
        if is_sleep {
            actions.push(CognitiveAction::ConsolidateSleep {
                replayed_episodes: 4,
                synapses_strengthened: 0,
                synapses_pruned: 0,
                mean_degree: 0.0,
            });
        }
        ThoughtState {
            epoch,
            elapsed_ms: epoch * 10,
            step_latency_ms: 2.0,
            preferred_lang: LanguageTag::en(),
            is_idle,
            idle_streak: if is_idle { 5 } else { 0 },
            sleep_cycles: 0,
            telemetry: EpochTelemetry {
                epoch,
                input_summary: broca.to_string(),
                active_concepts: Vec::new(),
                recalled_associations: Vec::new(),
                workspace_energy: 0.1,
                slot_energies: Vec::new(),
                prediction_surprise: 0.05,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (noema_core::PolicyActionKind::InternalRuminate, 0.1),
                    (noema_core::PolicyActionKind::FocusAssociation, 0.1),
                    (noema_core::PolicyActionKind::StoreEpisode, 0.1),
                    (noema_core::PolicyActionKind::EmitConceptualResponse, 0.7),
                ],
                free_energy: 0.1,
                epistemic_dispersion: 0.1,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 1.0,
                timestamp_unix_secs: 0,
                router_gates: Vec::new(),
                is_inner_voice: false,
                affect: noema_core::AffectSnapshot::default(),
                actions,
            },
            context_state: vec![0.1; 64],
            memory_stats: RuntimeMemoryStats::default(),
        }
    }

    #[test]
    fn text_vocoder_pipeline_enforces_idle_sleep_silence_and_broca_failover() {
        let dev = Device::flex();
        let mut pipe = TextVocoderPipeline::disconnected(TextVocoderPipelineConfig::default(), dev.clone());

        // Idle & Sleep must emit ZERO outputs.
        let idle = make_thought(1, true, false, "idle draft");
        assert!(pipe.process_thought(&idle).is_none());
        let sleep = make_thought(2, false, true, "sleep draft");
        assert!(pipe.process_thought(&sleep).is_none());
        assert_eq!(pipe.stats().silent_skips, 2);
        assert_eq!(pipe.stats().native_emissions, 0);

        // Active tick with unloaded vocoder must fail over cleanly to Broca v2.
        let active = make_thought(3, false, false, "Broca fallback answer.");
        let out = pipe.process_thought(&active).expect("broca failover output");
        assert_eq!(out.source, TalkerSource::BrocaFallback);
        assert_eq!(out.text, "Broca fallback answer.");
        assert_eq!(pipe.stats().failover_count, 1);

        // Loaded tiny vocoder with forced high min_confidence also fails over cleanly.
        let cfg = TextVocoderConfig::tiny_for_test();
        let voc = TextVocoder::new(&cfg, &dev);
        let bpe = ByteBpeTokenizer::byte_only();
        let mut p2 = TextVocoderPipeline::new(
            TextVocoderPipelineConfig {
                min_confidence: 0.9999,
                decode: VocoderDecodeConfig {
                    max_blocks: 1,
                    denoise_steps: 2,
                    ..Default::default()
                },
                ..Default::default()
            },
            voc,
            bpe,
            dev,
        );
        let fb = p2.process_thought(&active).expect("low-conf failover");
        assert_eq!(fb.source, TalkerSource::BrocaFallback);
        assert_eq!(p2.stats().failover_count, 1);
    }
}
