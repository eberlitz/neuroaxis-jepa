//! Decoupled downstream output pipelines fed by [`ThoughtState`] broadcasts from the
//! continuous cognitive stream (`Language`, `MotorActuator`, `EEG`).
//!
//! Output pipelines never own neural weights or block the core loop; they subscribe via
//! `std::sync::mpsc` channels and gate external emissions using [`PolicyActionKind`]
//! probabilities so silent internal rumination never babbles or twitches actuators.

use std::collections::HashSet;
use std::sync::mpsc;

use neuroaxis_core::{
    CognitiveAction, ConceptId, DecoderChannelKind, DecoderId, EegEdgeSnapshot, EegGraphSnapshot,
    EegNodeSnapshot, EegPacket, LanguageTag, MotorActionKind, MotorCommand, PartOfSpeech,
    PolicyActionKind, RoutedOutputPacket, SemanticCategory, SemanticRelationKind, SpecialistKind,
    SpeechOutput, ThoughtState, deterministic_unit_vec, l2_norm, stable_hash,
};

use crate::engine::CognitiveEngine;
use crate::output_router::HostOutputRouterCache;
use crate::policy::PolicyCueFeatures;

/// Shared downstream contract translating an internal [`ThoughtState`] into an optional
/// modality-specific external output (`SpeechOutput`, `MotorCommand`, `EegPacket`, ...).
pub trait OutputPipeline: Send {
    type Output: Send + 'static;

    fn name(&self) -> &'static str;

    fn process_thought(&mut self, thought: &ThoughtState) -> Option<Self::Output>;
}

/// Non-blocking subscriber hook invoked at the end of every runtime epoch on the neural thread.
pub trait OutputSubscriber: Send {
    fn name(&self) -> &'static str;

    fn on_epoch(&mut self, thought: &ThoughtState, engine: &CognitiveEngine);

    /// Optional read-only hook for `M113` mental sketching via registered imagination decoders.
    fn render_mental_sketch(
        &mut self,
        _modality: crate::multimodal_monitor::SketchModality,
        _slots_flat: &[f32],
        _target_z: &[f32],
        _seed: u64,
    ) -> Option<crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>> {
        None
    }
}

/// Generic subscriber forwarding outputs from any [`OutputPipeline`] into an `mpsc::Sender`.
pub struct ChannelOutputSubscriber<P: OutputPipeline> {
    pipeline: P,
    tx: mpsc::Sender<P::Output>,
}

impl<P: OutputPipeline> ChannelOutputSubscriber<P> {
    pub fn new(pipeline: P, tx: mpsc::Sender<P::Output>) -> Self {
        Self { pipeline, tx }
    }
}

impl<P: OutputPipeline> OutputSubscriber for ChannelOutputSubscriber<P> {
    fn name(&self) -> &'static str {
        self.pipeline.name()
    }

    fn on_epoch(&mut self, thought: &ThoughtState, _engine: &CognitiveEngine) {
        if let Some(out) = self.pipeline.process_thought(thought) {
            let _ = self.tx.send(out);
        }
    }
}

fn policy_prob(thought: &ThoughtState, kind: PolicyActionKind) -> f32 {
    thought
        .telemetry
        .policy_probs
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, p)| *p)
        .unwrap_or(0.0)
}

fn has_milestone_action(actions: &[CognitiveAction]) -> bool {
    actions.iter().any(|a| {
        matches!(
            a,
            CognitiveAction::MaterializeCategory { .. }
                | CognitiveAction::SpawnSpecialist { .. }
                | CognitiveAction::PruneSpecialist { .. }
                | CognitiveAction::UnifyConcepts { .. }
                | CognitiveAction::ConsolidateNeuralWeights { .. }
                | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                | CognitiveAction::InducePerceptualConcept { .. }
                | CognitiveAction::InduceConcept { .. }
                | CognitiveAction::LearnRelation { .. }
                | CognitiveAction::AskQuestion { .. }
        )
    })
}

/// Thresholds controlling silence inhibition and duplicate suppression for [`LanguageOutputPipeline`].
#[derive(Debug, Clone, PartialEq)]
pub struct LanguageOutputConfig {
    pub speech_prob_threshold: f32,
    pub ruminate_inhibit_threshold: f32,
    pub repeat_cooldown_epochs: u64,
}

impl Default for LanguageOutputConfig {
    fn default() -> Self {
        Self {
            speech_prob_threshold: 0.36,
            ruminate_inhibit_threshold: 0.40,
            repeat_cooldown_epochs: 3,
        }
    }
}

/// Gated speech/text output pipeline remaining silent during internal rumination unless a
/// cognitive milestone fires or `EmitConceptualResponse` overcomes inhibition.
#[derive(Debug, Clone)]
pub struct LanguageOutputPipeline {
    config: LanguageOutputConfig,
    emitted_count: u64,
    inhibited_count: u64,
    last_emitted_text: Option<(u64, String)>,
}

impl LanguageOutputPipeline {
    pub fn new() -> Self {
        Self::with_config(LanguageOutputConfig::default())
    }

    pub fn with_config(config: LanguageOutputConfig) -> Self {
        Self {
            config,
            emitted_count: 0,
            inhibited_count: 0,
            last_emitted_text: None,
        }
    }

    pub fn config(&self) -> &LanguageOutputConfig {
        &self.config
    }

    pub fn emitted_count(&self) -> u64 {
        self.emitted_count
    }

    pub fn inhibited_count(&self) -> u64 {
        self.inhibited_count
    }
}

impl Default for LanguageOutputPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputPipeline for LanguageOutputPipeline {
    type Output = SpeechOutput;

    fn name(&self) -> &'static str {
        "language_output"
    }

    fn process_thought(&mut self, thought: &ThoughtState) -> Option<Self::Output> {
        let p_emit = policy_prob(thought, PolicyActionKind::EmitConceptualResponse);
        let p_ruminate = policy_prob(thought, PolicyActionKind::InternalRuminate);
        let milestone = has_milestone_action(&thought.telemetry.actions);
        let summary = thought
            .telemetry
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
                _ => None,
            })
            .or_else(|| {
                thought.telemetry.actions.iter().find_map(|a| match a {
                    CognitiveAction::AskQuestion { question, .. } => Some(question.clone()),
                    _ => None,
                })
            });

        let allow = if thought.is_idle {
            milestone
                || (p_emit >= self.config.speech_prob_threshold
                    && p_ruminate < self.config.ruminate_inhibit_threshold
                    && summary.is_some())
        } else {
            milestone || summary.is_some()
        };

        let Some(text) = summary.filter(|s| allow && !s.trim().is_empty()) else {
            self.inhibited_count = self.inhibited_count.saturating_add(1);
            return None;
        };

        if !milestone {
            if let Some((prev_epoch, ref prev_text)) = self.last_emitted_text {
                if *prev_text == text
                    && thought.epoch.saturating_sub(prev_epoch) <= self.config.repeat_cooldown_epochs
                {
                    self.inhibited_count = self.inhibited_count.saturating_add(1);
                    return None;
                }
            }
        }

        self.emitted_count = self.emitted_count.saturating_add(1);
        self.last_emitted_text = Some((thought.epoch, text.clone()));
        Some(SpeechOutput {
            epoch: thought.epoch,
            lang: thought.preferred_lang.clone(),
            text,
            emit_prob: p_emit,
            triggered_by_milestone: milestone,
        })
    }
}

/// Thresholds governing motor exploration, focus orientation, and rumination inhibition.
#[derive(Debug, Clone, PartialEq)]
pub struct MotorOutputConfig {
    pub focus_prob_threshold: f32,
    pub explore_surprise_threshold: f32,
    pub ruminate_inhibit_threshold: f32,
}

impl Default for MotorOutputConfig {
    fn default() -> Self {
        Self {
            focus_prob_threshold: 0.35,
            explore_surprise_threshold: 1.05,
            ruminate_inhibit_threshold: 0.40,
        }
    }
}

/// Downstream motor/actuator output pipeline mapping workspace slow context and Active
/// Inference action selection into bounded 3-axis [`MotorCommand`] packets.
#[derive(Debug, Clone)]
pub struct MotorActuatorOutputPipeline {
    config: MotorOutputConfig,
    emitted_count: u64,
    inhibited_count: u64,
}

impl MotorActuatorOutputPipeline {
    pub fn new() -> Self {
        Self::with_config(MotorOutputConfig::default())
    }

    pub fn with_config(config: MotorOutputConfig) -> Self {
        Self {
            config,
            emitted_count: 0,
            inhibited_count: 0,
        }
    }

    pub fn config(&self) -> &MotorOutputConfig {
        &self.config
    }

    pub fn emitted_count(&self) -> u64 {
        self.emitted_count
    }

    pub fn inhibited_count(&self) -> u64 {
        self.inhibited_count
    }

    /// Deterministically projects `context_state` onto 3 fixed actuator basis axes
    /// (`[linear_vel, angular_yaw, gaze_pitch]`), bounded in `[-1.0, 1.0]`.
    pub fn project_context_to_axes(context_state: &[f32], gain: f32) -> [f32; 3] {
        let dim = context_state.len();
        if dim == 0 || l2_norm(context_state) <= 1e-6 || !gain.is_finite() {
            return [0.0; 3];
        }
        let seeds = [
            stable_hash(b"noema:motor_axis:0"),
            stable_hash(b"noema:motor_axis:1"),
            stable_hash(b"noema:motor_axis:2"),
        ];
        let mut axes = [0.0f32; 3];
        let scale = gain * 4.0;
        for (dst, &seed) in axes.iter_mut().zip(seeds.iter()) {
            let basis = deterministic_unit_vec(seed, dim);
            let dot: f32 = context_state
                .iter()
                .zip(basis.iter())
                .map(|(&c, &b)| c * b)
                .sum();
            let raw = (dot * scale).tanh();
            *dst = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        axes
    }
}

impl Default for MotorActuatorOutputPipeline {
    fn default() -> Self {
        Self::new()
    }
}

fn lookup_concept_label(thought: &ThoughtState, cid: ConceptId) -> Option<String> {
    thought
        .telemetry
        .active_concepts
        .iter()
        .chain(thought.telemetry.recalled_associations.iter())
        .find(|(id, _, _)| *id == cid)
        .map(|(_, lbl, _)| lbl.clone())
}

impl OutputPipeline for MotorActuatorOutputPipeline {
    type Output = MotorCommand;

    fn name(&self) -> &'static str {
        "motor_actuator_output"
    }

    fn process_thought(&mut self, thought: &ThoughtState) -> Option<Self::Output> {
        let actions = &thought.telemetry.actions;
        if actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
        {
            self.emitted_count = self.emitted_count.saturating_add(1);
            return Some(MotorCommand {
                epoch: thought.epoch,
                kind: MotorActionKind::Rest,
                target_concept: None,
                target_label: None,
                axes: [0.0, 0.0, 0.0],
                intensity: 0.20,
                reason: "sleep_consolidation".to_string(),
            });
        }

        let p_ruminate = policy_prob(thought, PolicyActionKind::InternalRuminate);
        let p_focus = policy_prob(thought, PolicyActionKind::FocusAssociation);
        let p_store = policy_prob(thought, PolicyActionKind::StoreEpisode);
        let surprise = thought.telemetry.prediction_surprise;

        if thought.is_idle
            && p_ruminate >= self.config.ruminate_inhibit_threshold
            && p_focus < self.config.focus_prob_threshold
        {
            self.inhibited_count = self.inhibited_count.saturating_add(1);
            return None;
        }

        let induced_percept = actions.iter().find_map(|a| match a {
            CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
            _ => None,
        });
        if induced_percept.is_some()
            || (!thought.is_idle
                && surprise >= self.config.explore_surprise_threshold
                && (p_store >= 0.35 || p_focus >= self.config.focus_prob_threshold))
        {
            let target_concept = induced_percept.or_else(|| {
                thought
                    .telemetry
                    .active_concepts
                    .first()
                    .map(|(cid, _, _)| *cid)
            });
            let target_label = target_concept.and_then(|cid| lookup_concept_label(thought, cid));
            self.emitted_count = self.emitted_count.saturating_add(1);
            return Some(MotorCommand {
                epoch: thought.epoch,
                kind: MotorActionKind::Explore,
                target_concept,
                target_label,
                axes: Self::project_context_to_axes(&thought.context_state, 1.0),
                intensity: (0.55 + surprise * 0.25).clamp(0.4, 1.0),
                reason: if induced_percept.is_some() {
                    "unfamiliar_perceptual_stimulus".to_string()
                } else {
                    "high_surprise_exploration".to_string()
                },
            });
        }

        if let Some((target, strength)) = actions.iter().find_map(|a| match a {
            CognitiveAction::FocusAssociation { target, strength } => Some((*target, *strength)),
            _ => None,
        }) {
            if !thought.is_idle
                || (p_focus >= self.config.focus_prob_threshold + 0.15 && strength >= 0.55)
            {
                let spatial_active = thought
                    .telemetry
                    .active_specialists
                    .iter()
                    .any(|(k, w)| *k == SpecialistKind::SpatialVisual && *w >= 0.35);
                let kind = if spatial_active || strength >= 0.75 {
                    MotorActionKind::Approach
                } else {
                    MotorActionKind::OrientFocus
                };
                self.emitted_count = self.emitted_count.saturating_add(1);
                return Some(MotorCommand {
                    epoch: thought.epoch,
                    kind,
                    target_concept: Some(target),
                    target_label: lookup_concept_label(thought, target),
                    axes: Self::project_context_to_axes(
                        &thought.context_state,
                        strength.clamp(0.4, 1.0),
                    ),
                    intensity: strength.clamp(0.2, 1.0),
                    reason: "focus_association".to_string(),
                });
            }
        }

        self.inhibited_count = self.inhibited_count.saturating_add(1);
        None
    }
}

/// Builds a compact, UI-agnostic [`EegPacket`] snapshot directly on the neural worker thread
/// so `neuroaxis-inspector` can render interactive graphs and hover tooltips without locking memory.
pub fn build_eeg_packet(thought: &ThoughtState, engine: &CognitiveEngine) -> EegPacket {
    let mem = engine.memory();
    let lang = &thought.preferred_lang;
    let tel = &thought.telemetry;

    let mut chosen: Vec<(ConceptId, String, f32, bool)> = Vec::new();
    let mut seen: HashSet<ConceptId> = HashSet::new();

    for &(cid, ref label, w) in tel.active_concepts.iter().take(6) {
        if seen.insert(cid) {
            chosen.push((cid, label.clone(), w, true));
        }
    }

    let mut outer_candidates: Vec<(ConceptId, String, f32)> = Vec::new();
    for &(cid, ref label, w) in &tel.recalled_associations {
        if !seen.contains(&cid) {
            outer_candidates.push((cid, label.clone(), w));
        }
    }
    for &(active_cid, _, _) in tel.active_concepts.iter().take(4) {
        for (rel, tgt_cid, rw) in mem.relations_for(active_cid) {
            if rel == SemanticRelationKind::Hypernym
                && !seen.contains(&tgt_cid)
                && !outer_candidates.iter().any(|(c, _, _)| *c == tgt_cid)
            {
                let lbl = mem.label_for(tgt_cid, lang);
                outer_candidates.push((tgt_cid, lbl, rw));
            }
        }
    }
    if let Some(&(primary_cid, _, _)) = tel.active_concepts.first() {
        for (nid, nlabel, nw) in mem.top_neighbors(primary_cid, lang, 5) {
            if !seen.contains(&nid) && !outer_candidates.iter().any(|(c, _, _)| *c == nid) {
                outer_candidates.push((nid, nlabel, nw));
            }
        }
    }
    outer_candidates.truncate(12);
    for (cid, lbl, w) in outer_candidates {
        if seen.insert(cid) {
            chosen.push((cid, lbl, w, false));
        }
    }

    let mut nodes: Vec<EegNodeSnapshot> = Vec::with_capacity(chosen.len());
    for &(cid, ref label, weight, is_active) in &chosen {
        let node = mem.concept(cid);
        let category = node.map(|c| c.category).unwrap_or(SemanticCategory::Unknown);
        let pos = node
            .map(|c| c.canonical_pos)
            .unwrap_or(PartOfSpeech::Unknown);
        let definition = node.and_then(|c| c.definition.clone());
        let provisional = node.map(|c| c.provisional).unwrap_or(false);
        let nameless = node.map(|c| c.nameless).unwrap_or(false);
        let origin_modality = node.and_then(|c| c.origin_modality.clone());
        let emergent_category = node.and_then(|c| c.emergent_category);
        let modalities = mem.concept_modalities(cid);
        let relations = mem
            .relations_for(cid)
            .into_iter()
            .take(3)
            .map(|(rel, tgt, _)| format!("{} {}", rel.label_en(), mem.label_for(tgt, lang)))
            .collect();
        let neighbors = mem
            .top_neighbors(cid, lang, 3)
            .into_iter()
            .map(|(_, nl, nw)| (nl, nw))
            .collect();

        nodes.push(EegNodeSnapshot {
            id: cid,
            label: label.clone(),
            weight,
            is_active,
            category,
            category_display: mem.category_display_name(cid),
            pos,
            definition,
            provisional,
            nameless,
            origin_modality,
            emergent_category,
            modalities,
            relations,
            neighbors,
        });
    }

    let mut edges: Vec<EegEdgeSnapshot> = Vec::new();
    for i in 0..nodes.len() {
        for j in (i + 1)..nodes.len() {
            let ci = nodes[i].id;
            let cj = nodes[j].id;
            let is_hypernym = mem
                .all_relations_for(ci)
                .iter()
                .any(|r| r.relation == SemanticRelationKind::Hypernym && r.target == cj)
                || mem
                    .all_relations_for(cj)
                    .iter()
                    .any(|r| r.relation == SemanticRelationKind::Hypernym && r.target == ci);
            let syn_w = mem.synapse_weight(ci, cj);
            let fallback_assoc = if nodes[i].is_active && !nodes[j].is_active && i == 0 {
                0.28
            } else {
                0.0
            };
            let w = syn_w.max(fallback_assoc);
            let min_vis = if nodes[i].is_active || nodes[j].is_active {
                0.015
            } else {
                0.05
            };
            if is_hypernym || w > min_vis {
                edges.push(EegEdgeSnapshot {
                    from: ci,
                    to: cj,
                    weight: if is_hypernym { w.max(0.85) } else { w },
                    is_hypernym,
                });
            }
        }
    }

    let emergent_categories = mem
        .emergent_categories()
        .iter()
        .map(|ec| (ec.id, ec.name.clone(), ec.members.len()))
        .collect();
    let dynamic_specialists = engine
        .dynamic_specialist_summaries()
        .into_iter()
        .map(|s| (s.id, s.name, s.origin_sleep_cycle, s.total_activations))
        .collect();

    EegPacket {
        thought: thought.clone(),
        graph: EegGraphSnapshot { nodes, edges },
        emergent_categories,
        dynamic_specialists,
    }
}

/// Standalone EEG [`OutputPipeline`] operating purely from [`ThoughtState`] without inspecting
/// [`AssociativeMemory`] directly. Inside [`CognitiveRuntime`], prefer [`EegOutputSubscriber`].
#[derive(Debug, Clone, Default)]
pub struct EegInspectorOutputPipeline;

impl EegInspectorOutputPipeline {
    pub fn new() -> Self {
        Self
    }
}

impl OutputPipeline for EegInspectorOutputPipeline {
    type Output = EegPacket;

    fn name(&self) -> &'static str {
        "eeg_inspector_output"
    }

    fn process_thought(&mut self, thought: &ThoughtState) -> Option<Self::Output> {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut seen = HashSet::new();

        for &(cid, ref label, w) in thought.telemetry.active_concepts.iter().take(6) {
            if seen.insert(cid) {
                nodes.push(EegNodeSnapshot {
                    id: cid,
                    label: label.clone(),
                    weight: w,
                    is_active: true,
                    category: SemanticCategory::Unknown,
                    category_display: "Unknown".to_string(),
                    pos: PartOfSpeech::Unknown,
                    definition: None,
                    provisional: false,
                    nameless: false,
                    origin_modality: None,
                    emergent_category: None,
                    modalities: Vec::new(),
                    relations: Vec::new(),
                    neighbors: Vec::new(),
                });
            }
        }
        for &(cid, ref label, w) in thought.telemetry.recalled_associations.iter().take(10) {
            if seen.insert(cid) {
                nodes.push(EegNodeSnapshot {
                    id: cid,
                    label: label.clone(),
                    weight: w,
                    is_active: false,
                    category: SemanticCategory::Unknown,
                    category_display: "Unknown".to_string(),
                    pos: PartOfSpeech::Unknown,
                    definition: None,
                    provisional: false,
                    nameless: false,
                    origin_modality: None,
                    emergent_category: None,
                    modalities: Vec::new(),
                    relations: Vec::new(),
                    neighbors: Vec::new(),
                });
                if let Some(&(primary_cid, _, _)) = thought.telemetry.active_concepts.first() {
                    edges.push(EegEdgeSnapshot {
                        from: primary_cid,
                        to: cid,
                        weight: w.clamp(0.2, 1.0),
                        is_hypernym: false,
                    });
                }
            }
        }

        Some(EegPacket {
            thought: thought.clone(),
            graph: EegGraphSnapshot { nodes, edges },
            emergent_categories: Vec::new(),
            dynamic_specialists: thought
                .telemetry
                .active_dynamic_specialists
                .iter()
                .map(|(id, name, _)| (*id, name.clone(), 0, 1))
                .collect(),
        })
    }
}

/// [`OutputSubscriber`] streaming rich graph-populated [`EegPacket`]s on an `mpsc` channel.
pub struct EegOutputSubscriber {
    tx: mpsc::Sender<EegPacket>,
}

impl EegOutputSubscriber {
    pub fn new(tx: mpsc::Sender<EegPacket>) -> Self {
        Self { tx }
    }

    pub fn channel() -> (Self, mpsc::Receiver<EegPacket>) {
        let (tx, rx) = mpsc::channel();
        (Self::new(tx), rx)
    }
}

impl OutputSubscriber for EegOutputSubscriber {
    fn name(&self) -> &'static str {
        "eeg_inspector_subscriber"
    }

    fn on_epoch(&mut self, thought: &ThoughtState, engine: &CognitiveEngine) {
        let pkt = build_eeg_packet(thought, engine);
        let _ = self.tx.send(pkt);
    }
}

/// Downstream decoder contract invoked by [`DecoderRegistry`] strictly when its target
/// [`DecoderChannelKind`] is selected by `OutputRouterModule` (`M22`, `ADR-029`).
pub trait RoutedDecoder: Send {
    fn decoder_id(&self) -> &DecoderId;

    fn channel_kind(&self) -> DecoderChannelKind;

    fn on_routed(&mut self, packet: &RoutedOutputPacket, engine: &CognitiveEngine);

    /// Optional lightweight hook called when this channel is dormant/silent (zero-cost default).
    fn on_dormant(&mut self, _epoch: u64) {}

    /// Optional read-only hook for `M113` mental sketching (used by visual/audio imagination decoders).
    fn render_mental_sketch(
        &mut self,
        _modality: crate::multimodal_monitor::SketchModality,
        _slots_flat: &[f32],
        _target_z: &[f32],
        _seed: u64,
    ) -> Option<crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>> {
        None
    }
}

/// Public metadata snapshot for one decoder registered inside [`DecoderRegistry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderRegistrationInfo {
    pub decoder_id: DecoderId,
    pub channel: DecoderChannelKind,
    pub enabled: bool,
    pub invocations: u64,
    pub dormant_ticks: u64,
}

/// Aggregate dispatch counters emitted by [`DecoderRegistry`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecoderRegistryStats {
    pub total_epochs: u64,
    pub silent_epochs: u64,
    pub total_dispatches: u64,
    pub total_dormant_skips: u64,
}

struct RegisteredDecoder {
    decoder: Box<dyn RoutedDecoder>,
    enabled: bool,
    invocations: u64,
    dormant_ticks: u64,
}

/// Pluggable sparse multi-decoder registry implementing [`OutputSubscriber`].
///
/// Reads per-epoch sparse router gates (from `ThoughtState.telemetry.router_gates` or its own
/// zero-stall [`HostOutputRouterCache`]) and invokes only selected decoders, leaving unselected
/// channels dormant at zero downstream execution cost.
pub struct DecoderRegistry {
    router: Option<HostOutputRouterCache>,
    decoders: Vec<RegisteredDecoder>,
    top_k: usize,
    gate_threshold: f32,
    silent_inhibit_threshold: f32,
    stats: DecoderRegistryStats,
}

impl DecoderRegistry {
    pub fn new(router: Option<HostOutputRouterCache>) -> Self {
        let (top_k, gate_threshold, silent_inhibit_threshold) = router
            .as_ref()
            .map(|r| {
                let c = r.config();
                (c.top_k, c.gate_threshold, c.silent_inhibit_threshold)
            })
            .unwrap_or((2, 0.20, 0.55));
        Self {
            router,
            decoders: Vec::new(),
            top_k,
            gate_threshold,
            silent_inhibit_threshold,
            stats: DecoderRegistryStats::default(),
        }
    }

    pub fn with_thresholds(
        mut self,
        top_k: usize,
        gate_threshold: f32,
        silent_inhibit_threshold: f32,
    ) -> Self {
        self.top_k = top_k.max(1);
        self.gate_threshold = gate_threshold;
        self.silent_inhibit_threshold = silent_inhibit_threshold;
        self
    }

    /// Registers a swappable [`RoutedDecoder`], replacing any existing decoder with the same id.
    pub fn register(&mut self, decoder: Box<dyn RoutedDecoder>) {
        let id = decoder.decoder_id().clone();
        self.decoders.retain(|d| d.decoder.decoder_id() != &id);
        self.decoders.push(RegisteredDecoder {
            decoder,
            enabled: true,
            invocations: 0,
            dormant_ticks: 0,
        });
    }

    /// Unregisters a decoder by [`DecoderId`], returning `true` if found and removed.
    pub fn unregister(&mut self, id: &DecoderId) -> bool {
        let before = self.decoders.len();
        self.decoders.retain(|d| d.decoder.decoder_id() != id);
        self.decoders.len() != before
    }

    /// Enables or disables a registered decoder without removing it.
    pub fn set_enabled(&mut self, id: &DecoderId, enabled: bool) -> bool {
        if let Some(entry) = self.decoders.iter_mut().find(|d| d.decoder.decoder_id() == id) {
            entry.enabled = enabled;
            true
        } else {
            false
        }
    }

    pub fn list_decoders(&self) -> Vec<DecoderRegistrationInfo> {
        self.decoders
            .iter()
            .map(|d| DecoderRegistrationInfo {
                decoder_id: d.decoder.decoder_id().clone(),
                channel: d.decoder.channel_kind(),
                enabled: d.enabled,
                invocations: d.invocations,
                dormant_ticks: d.dormant_ticks,
            })
            .collect()
    }

    pub fn stats(&self) -> &DecoderRegistryStats {
        &self.stats
    }

    pub fn invocations_for(&self, id: &DecoderId) -> u64 {
        self.decoders
            .iter()
            .find(|d| d.decoder.decoder_id() == id)
            .map(|d| d.invocations)
            .unwrap_or(0)
    }

    fn resolve_selected_channels(
        &self,
        thought: &ThoughtState,
        engine: &CognitiveEngine,
    ) -> (Vec<(DecoderChannelKind, f32)>, bool) {
        if !thought.telemetry.router_gates.is_empty() {
            let gates = &thought.telemetry.router_gates;
            let top_is_silent = gates
                .first()
                .is_some_and(|(k, p)| {
                    *k == DecoderChannelKind::Silent && *p >= self.silent_inhibit_threshold
                });
            let p_rum = policy_prob(thought, PolicyActionKind::InternalRuminate);
            if top_is_silent || (thought.is_idle && p_rum >= self.silent_inhibit_threshold) {
                return (Vec::new(), true);
            }
            let selected: Vec<(DecoderChannelKind, f32)> = gates
                .iter()
                .filter(|(k, p)| *k != DecoderChannelKind::Silent && *p >= self.gate_threshold)
                .take(self.top_k.max(1))
                .cloned()
                .collect();
            let silent = selected.is_empty();
            return (selected, silent);
        }

        if let Some(ref router) = self.router {
            let cues = PolicyCueFeatures {
                is_idle: if thought.is_idle { 1.0 } else { 0.0 },
                has_text: if thought.telemetry.input_summary.starts_with("Utterance") {
                    1.0
                } else {
                    0.0
                },
                has_visual: if thought.telemetry.input_summary.contains("Vision")
                    || thought.telemetry.input_summary.contains("MultiFrame")
                {
                    1.0
                } else {
                    0.0
                },
                unknown_ratio: 0.0,
                surprise_norm: (thought.telemetry.prediction_surprise / 2.0).clamp(0.0, 1.0),
                top_active_strength: thought
                    .telemetry
                    .active_concepts
                    .first()
                    .map(|(_, _, w)| w.clamp(0.0, 1.0))
                    .unwrap_or(0.0),
                top_recall_strength: thought
                    .telemetry
                    .recalled_associations
                    .first()
                    .map(|(_, _, w)| w.clamp(0.0, 1.0))
                    .unwrap_or(0.0),
                idle_streak_norm: ((thought.idle_streak as f32) / 12.0).clamp(0.0, 1.0),
            };
            if let Ok(dec) = router.infer(
                engine.workspace_summary(),
                &thought.context_state,
                cues,
                &thought.telemetry.policy_probs,
                thought.is_idle,
            ) {
                return (dec.selected, dec.is_silent);
            }
        }
        (Vec::new(), true)
    }
}

impl OutputSubscriber for DecoderRegistry {
    fn name(&self) -> &'static str {
        "decoder_registry"
    }

    fn on_epoch(&mut self, thought: &ThoughtState, engine: &CognitiveEngine) {
        self.stats.total_epochs = self.stats.total_epochs.saturating_add(1);
        let (selected, is_silent) = self.resolve_selected_channels(thought, engine);
        if is_silent || selected.is_empty() {
            self.stats.silent_epochs = self.stats.silent_epochs.saturating_add(1);
            for entry in &mut self.decoders {
                entry.dormant_ticks = entry.dormant_ticks.saturating_add(1);
                self.stats.total_dormant_skips = self.stats.total_dormant_skips.saturating_add(1);
                entry.decoder.on_dormant(thought.epoch);
            }
            return;
        }

        let ws_summary = engine.workspace_summary();
        for entry in &mut self.decoders {
            let ch = entry.decoder.channel_kind();
            let gate_opt = if entry.enabled {
                selected
                    .iter()
                    .find(|(k, _)| {
                        *k == ch
                            || (matches!(
                                ch,
                                DecoderChannelKind::TextVocoder
                                    | DecoderChannelKind::AudioSpeech
                                    | DecoderChannelKind::CodeSynth
                            ) && (ch.index() == k.index()
                                || (matches!(
                                    ch,
                                    DecoderChannelKind::TextVocoder
                                        | DecoderChannelKind::AudioSpeech
                                ) && *k == DecoderChannelKind::BrocaSpeech)))
                    })
                    .map(|(_, p)| *p)
            } else {
                None
            };
            if let Some(gate_prob) = gate_opt {
                let pkt = RoutedOutputPacket {
                    epoch: thought.epoch,
                    decoder_id: entry.decoder.decoder_id().clone(),
                    channel: ch,
                    gate_prob,
                    workspace_summary: ws_summary.to_vec(),
                    context_state: thought.context_state.clone(),
                    active_concepts: thought.telemetry.active_concepts.clone(),
                    recalled_associations: thought.telemetry.recalled_associations.clone(),
                    thought: thought.clone(),
                };
                entry.decoder.on_routed(&pkt, engine);
                entry.invocations = entry.invocations.saturating_add(1);
                self.stats.total_dispatches = self.stats.total_dispatches.saturating_add(1);
            } else {
                entry.dormant_ticks = entry.dormant_ticks.saturating_add(1);
                self.stats.total_dormant_skips = self.stats.total_dormant_skips.saturating_add(1);
                entry.decoder.on_dormant(thought.epoch);
            }
        }
    }

    fn render_mental_sketch(
        &mut self,
        modality: crate::multimodal_monitor::SketchModality,
        slots_flat: &[f32],
        target_z: &[f32],
        seed: u64,
    ) -> Option<crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>> {
        for entry in &mut self.decoders {
            if !entry.enabled {
                continue;
            }
            if let Some(dec) = entry
                .decoder
                .render_mental_sketch(modality, slots_flat, target_z, seed)
            {
                return Some(dec);
            }
        }
        None
    }
}

/// Allowlist-gated downstream decoder for [`DecoderChannelKind::AgentBridge`] (`M34`/`M40`),
/// wrapping [`crate::reasoning::SandboxedCommandExecutor`] so routed cognitive outputs can
/// safely emit bounded shell-free commands only when explicitly enabled.
pub struct AgentBridgeCommandDecoder {
    decoder_id: DecoderId,
    executor: crate::reasoning::SandboxedCommandExecutor,
    enabled: bool,
    history: std::collections::VecDeque<crate::reasoning::AgentCommandResult>,
    max_history: usize,
}

impl AgentBridgeCommandDecoder {
    pub fn new(enabled: bool) -> Self {
        Self {
            decoder_id: DecoderChannelKind::AgentBridge.default_decoder_id(),
            executor: crate::reasoning::SandboxedCommandExecutor::default(),
            enabled,
            history: std::collections::VecDeque::with_capacity(32),
            max_history: 32,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn history(&self) -> &std::collections::VecDeque<crate::reasoning::AgentCommandResult> {
        &self.history
    }

    /// Executes an explicit [`crate::reasoning::AgentCommandRequest`] through the allowlisted
    /// sandbox (returning a denied result when disabled) and records it in bounded history.
    pub fn run_request(
        &mut self,
        req: &crate::reasoning::AgentCommandRequest,
    ) -> crate::reasoning::AgentCommandResult {
        let res = if self.enabled {
            self.executor.execute(req)
        } else {
            crate::reasoning::AgentCommandResult {
                allowed: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                rejection_reason: Some("agent_bridge_commands_disabled".to_string()),
            }
        };
        if self.history.len() >= self.max_history {
            self.history.pop_front();
        }
        self.history.push_back(res.clone());
        res
    }
}

impl RoutedDecoder for AgentBridgeCommandDecoder {
    fn decoder_id(&self) -> &DecoderId {
        &self.decoder_id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        DecoderChannelKind::AgentBridge
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, _engine: &CognitiveEngine) {
        if !self.enabled || packet.thought.is_idle {
            return;
        }
        let summary = packet
            .active_concepts
            .first()
            .map(|(_, lbl, _)| lbl.clone())
            .unwrap_or_else(|| format!("epoch_{}", packet.epoch));
        let clean: String = summary
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .take(32)
            .collect();
        let req = crate::reasoning::AgentCommandRequest {
            program: "echo".to_string(),
            args: vec![format!("neuroaxis_e{}_{}", packet.epoch, clean)],
        };
        let _ = self.run_request(&req);
    }
}

/// Helper converting any `lang` string cleanly when building standalone test states.
pub fn fallback_lang(tag: &str) -> LanguageTag {
    LanguageTag::new(tag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{
        CategoryId, EpochTelemetry, ModalityId, RuntimeMemoryStats, deterministic_unit_vec,
    };

    fn make_thought(
        epoch: u64,
        is_idle: bool,
        surprise: f32,
        policy_probs: [(PolicyActionKind, f32); 4],
        actions: Vec<CognitiveAction>,
    ) -> ThoughtState {
        ThoughtState {
            epoch,
            elapsed_ms: epoch * 10,
            step_latency_ms: 1.5,
            preferred_lang: LanguageTag::en(),
            is_idle,
            idle_streak: if is_idle { epoch } else { 0 },
            sleep_cycles: 0,
            telemetry: EpochTelemetry {
                epoch,
                input_summary: if is_idle {
                    "Idle".to_string()
                } else {
                    "Utterance".to_string()
                },
                active_concepts: vec![(ConceptId(10), "forest".to_string(), 0.92)],
                recalled_associations: vec![(ConceptId(11), "tree".to_string(), 0.85)],
                workspace_energy: 15.0,
                slot_energies: vec![1.0; 8],
                prediction_surprise: surprise,
                active_specialists: vec![
                    (SpecialistKind::SpatialVisual, 0.65),
                    (SpecialistKind::CausalTemporal, 0.35),
                ],
                active_dynamic_specialists: Vec::new(),
                policy_probs,
                free_energy: -1.5,
                epistemic_dispersion: 0.0,
                aleatoric_spread: 0.0,
                elapsed_dt_secs: 0.0,
                subjective_time_density: 0.0,
                timestamp_unix_secs: 0,
                router_gates: Vec::new(),
                is_inner_voice: false,
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
                thought_ir: None,
                turn_speech_plan: None,
                contrast_correction: None,
                actions,
            },
            context_state: deterministic_unit_vec(77, 32),
            memory_stats: RuntimeMemoryStats::default(),
        }
    }

    #[test]
    fn language_and_motor_pipelines_inhibit_during_idle_rumination_and_fire_on_stimulus() {
        let mut lang_pipe = LanguageOutputPipeline::new();
        let mut motor_pipe = MotorActuatorOutputPipeline::new();

        // 1. Pure idle rumination suppresses speech & involuntary motor twitching.
        let ruminate_probs = [
            (PolicyActionKind::InternalRuminate, 0.78),
            (PolicyActionKind::FocusAssociation, 0.12),
            (PolicyActionKind::EmitConceptualResponse, 0.06),
            (PolicyActionKind::StoreEpisode, 0.04),
        ];
        let idle_ruminate = make_thought(
            1,
            true,
            0.0,
            ruminate_probs,
            vec![
                CognitiveAction::InternalRuminate,
                CognitiveAction::FocusAssociation {
                    target: ConceptId(11),
                    strength: 0.40,
                },
            ],
        );
        assert!(lang_pipe.process_thought(&idle_ruminate).is_none());
        assert!(motor_pipe.process_thought(&idle_ruminate).is_none());
        assert_eq!(lang_pipe.inhibited_count(), 1);
        assert_eq!(motor_pipe.inhibited_count(), 1);

        // 2. Utterance triggers SpeechOutput and Approach/OrientFocus MotorCommand with bounded axes.
        let respond_probs = [
            (PolicyActionKind::EmitConceptualResponse, 0.58),
            (PolicyActionKind::FocusAssociation, 0.25),
            (PolicyActionKind::StoreEpisode, 0.12),
            (PolicyActionKind::InternalRuminate, 0.05),
        ];
        let utter = make_thought(
            2,
            false,
            0.35,
            respond_probs,
            vec![
                CognitiveAction::FocusAssociation {
                    target: ConceptId(11),
                    strength: 0.85,
                },
                CognitiveAction::EmitConceptualResponse {
                    active_concepts: vec![ConceptId(10)],
                    summary: "forest recalls tree".to_string(),
                },
            ],
        );
        let speech = lang_pipe
            .process_thought(&utter)
            .expect("utterance should emit SpeechOutput");
        assert_eq!(speech.text, "forest recalls tree");
        assert!(!speech.triggered_by_milestone);

        let motor = motor_pipe
            .process_thought(&utter)
            .expect("focused utterance should emit MotorCommand");
        assert_eq!(motor.kind, MotorActionKind::Approach);
        for ax in motor.axes {
            assert!(ax.is_finite() && (-1.0..=1.0).contains(&ax));
        }
        let json = serde_json::to_string(&motor).expect("serialize motor command");
        let roundtrip: MotorCommand =
            serde_json::from_str(&json).expect("deserialize motor command");
        assert_eq!(roundtrip, motor);

        // 3. Repeat cooldown suppresses identical non-milestone text within cooldown, then allows after.
        let repeat_early = make_thought(3, false, 0.3, respond_probs, utter.telemetry.actions.clone());
        assert!(lang_pipe.process_thought(&repeat_early).is_none());
        let repeat_after = make_thought(7, false, 0.3, respond_probs, utter.telemetry.actions.clone());
        assert!(lang_pipe.process_thought(&repeat_after).is_some());

        // 4. Unfamiliar perceptual stimulus fires MotorActionKind::Explore.
        let explore_state = make_thought(
            8,
            false,
            1.45,
            [
                (PolicyActionKind::StoreEpisode, 0.62),
                (PolicyActionKind::EmitConceptualResponse, 0.24),
                (PolicyActionKind::FocusAssociation, 0.10),
                (PolicyActionKind::InternalRuminate, 0.04),
            ],
            vec![
                CognitiveAction::InducePerceptualConcept {
                    modality: ModalityId::audio(),
                    assigned_id: ConceptId(99),
                },
                CognitiveAction::EmitConceptualResponse {
                    active_concepts: vec![ConceptId(99)],
                    summary: "noticing unfamiliar audio stimulus".to_string(),
                },
            ],
        );
        let exp_cmd = motor_pipe
            .process_thought(&explore_state)
            .expect("novel perception should emit Explore command");
        assert_eq!(exp_cmd.kind, MotorActionKind::Explore);

        // 5. Milestone during Idle overrides speech silence; ConsolidateSleep emits MotorActionKind::Rest.
        let milestone_sleep = make_thought(
            9,
            true,
            0.0,
            ruminate_probs,
            vec![
                CognitiveAction::ConsolidateSleep {
                    replayed_episodes: 4,
                    synapses_strengthened: 12,
                    synapses_pruned: 3,
                    mean_degree: 1.7,
                },
                CognitiveAction::MaterializeCategory {
                    category_id: CategoryId(1),
                    name: "direction".to_string(),
                    anchor_concept: ConceptId(40),
                    member_count: 3,
                },
                CognitiveAction::EmitConceptualResponse {
                    active_concepts: vec![],
                    summary: "sleep materialized category direction".to_string(),
                },
            ],
        );
        let sp = lang_pipe
            .process_thought(&milestone_sleep)
            .expect("milestone summary should emit even during idle");
        assert!(sp.triggered_by_milestone);
        let rest_cmd = motor_pipe
            .process_thought(&milestone_sleep)
            .expect("ConsolidateSleep should emit Rest");
        assert_eq!(rest_cmd.kind, MotorActionKind::Rest);
        assert_eq!(rest_cmd.axes, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn decoder_registry_keeps_unselected_channels_dormant_at_zero_cost() {
        use std::sync::{Arc, atomic::{AtomicU64, Ordering}};

        struct CountingDecoder {
            id: DecoderId,
            ch: DecoderChannelKind,
            routed_hits: Arc<AtomicU64>,
            last_dim: Arc<AtomicU64>,
        }
        impl RoutedDecoder for CountingDecoder {
            fn decoder_id(&self) -> &DecoderId {
                &self.id
            }
            fn channel_kind(&self) -> DecoderChannelKind {
                self.ch.clone()
            }
            fn on_routed(&mut self, packet: &RoutedOutputPacket, _engine: &CognitiveEngine) {
                self.routed_hits.fetch_add(1, Ordering::Relaxed);
                self.last_dim
                    .store(packet.workspace_summary.len() as u64, Ordering::Relaxed);
            }
        }

        let device = burn::prelude::Device::flex();
        let cfg = crate::model::WorkspaceConfig {
            dim: 32,
            ..crate::model::WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&cfg, &device);
        let mem = neuroaxis_memory::seed_english_lexicon(32);
        let engine = CognitiveEngine::new(model, mem, cfg, device);

        let speech_hits = Arc::new(AtomicU64::new(0));
        let motor_hits = Arc::new(AtomicU64::new(0));
        let elec_hits = Arc::new(AtomicU64::new(0));
        let speech_dim = Arc::new(AtomicU64::new(0));

        let mut reg = DecoderRegistry::new(None);
        reg.register(Box::new(CountingDecoder {
            id: DecoderId::new("broca_test"),
            ch: DecoderChannelKind::BrocaSpeech,
            routed_hits: Arc::clone(&speech_hits),
            last_dim: Arc::clone(&speech_dim),
        }));
        reg.register(Box::new(CountingDecoder {
            id: DecoderId::new("motor_test"),
            ch: DecoderChannelKind::MotorActuator,
            routed_hits: Arc::clone(&motor_hits),
            last_dim: Arc::new(AtomicU64::new(0)),
        }));
        reg.register(Box::new(CountingDecoder {
            id: DecoderId::new("elec_test"),
            ch: DecoderChannelKind::ElectricalSignal,
            routed_hits: Arc::clone(&elec_hits),
            last_dim: Arc::new(AtomicU64::new(0)),
        }));

        let emit_probs = [
            (PolicyActionKind::EmitConceptualResponse, 0.80),
            (PolicyActionKind::FocusAssociation, 0.10),
            (PolicyActionKind::StoreEpisode, 0.08),
            (PolicyActionKind::InternalRuminate, 0.02),
        ];
        let mut t1 = make_thought(1, false, 0.3, emit_probs, Vec::new());
        t1.telemetry.router_gates = vec![
            (DecoderChannelKind::BrocaSpeech, 0.78),
            (DecoderChannelKind::Silent, 0.12),
            (DecoderChannelKind::MotorActuator, 0.06),
            (DecoderChannelKind::ElectricalSignal, 0.04),
        ];
        reg.on_epoch(&t1, &engine);
        assert_eq!(speech_hits.load(Ordering::Relaxed), 1);
        assert_eq!(speech_dim.load(Ordering::Relaxed), 32);
        assert_eq!(motor_hits.load(Ordering::Relaxed), 0);
        assert_eq!(elec_hits.load(Ordering::Relaxed), 0);

        // Silent/Idle epoch keeps all decoders dormant.
        let rum_probs = [
            (PolicyActionKind::InternalRuminate, 0.85),
            (PolicyActionKind::FocusAssociation, 0.08),
            (PolicyActionKind::StoreEpisode, 0.05),
            (PolicyActionKind::EmitConceptualResponse, 0.02),
        ];
        let mut t2 = make_thought(2, true, 0.0, rum_probs, Vec::new());
        t2.telemetry.router_gates = vec![
            (DecoderChannelKind::Silent, 0.92),
            (DecoderChannelKind::BrocaSpeech, 0.04),
        ];
        reg.on_epoch(&t2, &engine);
        assert_eq!(speech_hits.load(Ordering::Relaxed), 1);
        assert_eq!(motor_hits.load(Ordering::Relaxed), 0);
        assert_eq!(elec_hits.load(Ordering::Relaxed), 0);
        assert_eq!(reg.stats().silent_epochs, 1);
        assert_eq!(reg.stats().total_dispatches, 1);
    }

    #[test]
    fn agent_bridge_command_decoder_enforces_enable_flag_and_allowlist() {
        let ok_req = crate::reasoning::AgentCommandRequest {
            program: "echo".to_string(),
            args: vec!["neuroaxis_m40".to_string()],
        };
        let bad_req = crate::reasoning::AgentCommandRequest {
            program: "echo".to_string(),
            args: vec!["ok; rm -rf /".to_string()],
        };

        let mut disabled = AgentBridgeCommandDecoder::new(false);
        let d_res = disabled.run_request(&ok_req);
        assert!(!d_res.allowed);

        let mut enabled = AgentBridgeCommandDecoder::new(true);
        let ok_res = enabled.run_request(&ok_req);
        assert!(ok_res.allowed);
        assert_eq!(ok_res.exit_code, Some(0));
        assert!(ok_res.stdout.contains("neuroaxis_m40"));

        let bad_res = enabled.run_request(&bad_req);
        assert!(!bad_res.allowed);
        assert_eq!(enabled.history().len(), 2);
    }
}
