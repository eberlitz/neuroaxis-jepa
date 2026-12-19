//! Milestone 24: Source-tagged, hallucination-guarded linguistic "Inner Voice" feedback loop
//! (`ModalityId("inner_voice")`).
//!
//! Lets an external LLM Talker (or native Broca v2 fallback) briefly verbalize a latent
//! [`ThoughtState`] and re-inject those words at reduced salience (`~0.45`) to prime
//! associative recall and Hopfield retrieval, while strictly blocking permanent relation writes,
//! concept inductions, sense fission, quarantine promotions, Hebbian strengthening, and
//! self-chatter during `Idle` or `ConsolidateSleep`.

use std::collections::VecDeque;

use neuroaxis_core::{
    CognitiveAction, DecoderChannelKind, DecoderId, EpochTelemetry, LanguageTag, ModalityId,
    RoutedOutputPacket, SensoryFrame, SensoryInput, TalkerSource, ThoughtState, cosine_similarity,
    l2_norm,
};
use serde::{Deserialize, Serialize};

use crate::decoders::{LlmTalkerBridge, LlmTalkerConfig};
use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::output_pipeline::{OutputPipeline, RoutedDecoder};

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
}

impl Default for InnerVoiceConfig {
    fn default() -> Self {
        Self {
            decoder_id: DecoderChannelKind::InnerVoice.default_decoder_id(),
            min_router_gate: 0.18,
            min_epistemic_dispersion: 0.08,
            cooldown_epochs: 3,
            max_consecutive: 2,
            max_chars: 160,
            max_tokens: 24,
            echo_cosine_threshold: 0.92,
            echo_history_len: 6,
            salience_scale: 0.45,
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

/// Guarded output pipeline that decides whether a [`ThoughtState`] should trigger a brief
/// inner-voice verbalization via [`LlmTalkerBridge`] (with automatic Broca v2 failover).
pub struct InnerVoiceOutputPipeline {
    config: InnerVoiceConfig,
    talker: LlmTalkerBridge,
    last_emit_epoch: Option<u64>,
    consecutive_emits: u32,
    recent_signatures: VecDeque<Vec<f32>>,
    stats: InnerVoiceStats,
    last_utterance: Option<InnerVoiceUtterance>,
}

impl InnerVoiceOutputPipeline {
    pub fn new(config: InnerVoiceConfig, talker: LlmTalkerBridge) -> Self {
        let cap = config.echo_history_len.max(1);
        Self {
            config,
            talker,
            last_emit_epoch: None,
            consecutive_emits: 0,
            recent_signatures: VecDeque::with_capacity(cap),
            stats: InnerVoiceStats::default(),
            last_utterance: None,
        }
    }

    pub fn with_disconnected_talker(config: InnerVoiceConfig) -> Self {
        Self::new(config, LlmTalkerBridge::new(LlmTalkerConfig::default()))
    }

    pub fn config(&self) -> &InnerVoiceConfig {
        &self.config
    }

    pub fn stats(&self) -> InnerVoiceStats {
        self.stats
    }

    pub fn talker(&self) -> &LlmTalkerBridge {
        &self.talker
    }

    pub fn talker_mut(&mut self) -> &mut LlmTalkerBridge {
        &mut self.talker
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
        if is_idle_or_sleep(thought) {
            self.stats.inhibited_idle_or_sleep =
                self.stats.inhibited_idle_or_sleep.saturating_add(1);
            return None;
        }
        if thought.telemetry.is_inner_voice || thought.telemetry.is_imagination {
            self.stats.inhibited_recursive_inner_voice =
                self.stats.inhibited_recursive_inner_voice.saturating_add(1);
            return None;
        }
        if self.consecutive_emits >= self.config.max_consecutive {
            self.stats.inhibited_max_consecutive =
                self.stats.inhibited_max_consecutive.saturating_add(1);
            return None;
        }
        if let Some(prev_ep) = self.last_emit_epoch {
            if thought.epoch.saturating_sub(prev_ep) < self.config.cooldown_epochs {
                self.stats.inhibited_cooldown = self.stats.inhibited_cooldown.saturating_add(1);
                return None;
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

        let Some(talker_out) = self
            .talker
            .verbalize_thought_with_latent(thought, latent_signature)
        else {
            self.stats.inhibited_empty = self.stats.inhibited_empty.saturating_add(1);
            return None;
        };
        let bounded_text =
            clamp_inner_voice_text(&talker_out.text, self.config.max_tokens, self.config.max_chars);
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
            language: talker_out.language,
            text: bounded_text,
            source: talker_out.source,
            gate_prob,
            epistemic_dispersion: dispersion,
            latent_signature: latent_signature.to_vec(),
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
        self.encode_text(utt.language.clone(), utt.text.clone(), dim)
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
        })
    }
}

/// Closed-loop orchestrator pairing [`InnerVoiceOutputPipeline`] with [`InnerVoiceInputPipeline`].
pub struct InnerVoiceLoop {
    output: InnerVoiceOutputPipeline,
    input: InnerVoiceInputPipeline,
}

impl InnerVoiceLoop {
    pub fn new(config: InnerVoiceConfig, talker: LlmTalkerBridge) -> Self {
        Self {
            output: InnerVoiceOutputPipeline::new(config, talker),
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
        let Some(utt) = self.output.evaluate_thought(thought, &sig) else {
            return Ok(None);
        };
        let dim = engine.memory().dim();
        let sensory = self.input.encode_utterance(&utt, dim);
        let inner_tel = engine.step(sensory)?;
        Ok(Some((utt, inner_tel)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::*;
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
                elapsed_dt_secs: 0.1,
                subjective_time_density: 0.5,
                timestamp_unix_secs: 1_700_000_000,
                router_gates: vec![(DecoderChannelKind::InnerVoice, gate)],
                is_inner_voice,
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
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
        let mut pipe = InnerVoiceOutputPipeline::with_disconnected_talker(cfg);

        let v1 = deterministic_unit_vec(101, 64);
        let v2 = deterministic_unit_vec(202, 64);
        let v3 = deterministic_unit_vec(303, 64);

        // 1. Idle must be hard-inhibited.
        let t_idle = make_thought(1, true, false, 0.5, 0.8, v1.clone(), "should not speak");
        assert!(pipe.evaluate_thought(&t_idle, &v1).is_none());
        assert_eq!(pipe.stats().inhibited_idle_or_sleep, 1);

        // 2. Recursive inner-voice tick must be hard-inhibited.
        let t_rec = make_thought(2, false, true, 0.5, 0.8, v1.clone(), "recursive");
        assert!(pipe.evaluate_thought(&t_rec, &v1).is_none());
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
}
