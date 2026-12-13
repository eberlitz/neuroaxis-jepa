//! Abstract Conceptual Reasoning, Chronological World-State Tracking, System 2 Goal Stack
//! & Sandboxed Command Output (`M34`, `D-014`, `R-046`).
//!
//! Operates strictly over language-agnostic [`ConceptId`]s, typed [`SemanticRelationKind`] edges,
//! and chronological [`EpisodicTrace`] sequences:
//! - [`trace_episodic_world_state`] / [`resolve_episodic_entity_location`]: chronological
//!   entity-location & carrier-transfer (`Acquire` / `Move` / `Release`) state tracker over
//!   episodic memory (lifting multi-step state tracking such as `FAIR bAbI qa2`).
//! - [`AbstractReasoner`]: multi-hop transitive inference (`infer_transitive_path`), structural +
//!   latent analogical transfer (`infer_analogy`), wake-sleep relational schema compression
//!   (`extract_common_abstractions`, `DreamCoder`-inspired), and [`HypothesisVerdict`] testing.
//! - [`S2GoalStack`]: persistent hierarchical System 2 goal/subgoal stack.
//! - [`SandboxedCommandExecutor`]: allowlist-gated safe command output (`AgentBridge`) with
//!   strict shell-metacharacter rejection and output-size bounds.

use std::collections::{HashMap, HashSet, VecDeque};
use std::process::Command;

use noema_core::{
    ConceptId, EpisodeActionRole, LanguageTag, PartOfSpeech, SemanticCategory,
    SemanticRelationKind, cosine_similarity, l2_norm, l2_normalize,
};
use noema_memory::{AssociativeMemory, EpisodicTrace};
use serde::{Deserialize, Serialize};

/// Conceptual action role inferred from an episode's active action concepts (language-agnostic
/// across any surface language bound to those action concepts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionRole {
    Acquire,
    Release,
    Neutral,
}

fn label_matches_release(label: &str, def: Option<&str>) -> bool {
    let l = label.trim().to_ascii_lowercase();
    if matches!(
        l.as_str(),
        "drop"
            | "dropped"
            | "discard"
            | "discarded"
            | "put"
            | "leave"
            | "left"
            | "release"
            | "released"
            | "down"
            | "soltar"
            | "soltou"
            | "deixar"
            | "deixou"
            | "largar"
            | "largou"
    ) {
        return true;
    }
    if let Some(d) = def {
        let dl = d.to_ascii_lowercase();
        if dl.contains("let fall") || dl.contains("put in a position") || dl.contains("discard") {
            return true;
        }
    }
    false
}

fn label_matches_acquire(label: &str, def: Option<&str>) -> bool {
    let l = label.trim().to_ascii_lowercase();
    if matches!(
        l.as_str(),
        "get"
            | "got"
            | "grab"
            | "grabbed"
            | "pick"
            | "picked"
            | "take"
            | "took"
            | "carry"
            | "carried"
            | "hold"
            | "held"
            | "pegar"
            | "pegou"
            | "levar"
            | "levou"
    ) {
        return true;
    }
    if let Some(d) = def {
        let dl = d.to_ascii_lowercase();
        if dl.contains("seize") || dl.contains("grasp") || dl.contains("support and move") {
            return true;
        }
    }
    false
}

fn is_world_entity_category(c: SemanticCategory) -> bool {
    matches!(
        c,
        SemanticCategory::LivingBeing
            | SemanticCategory::Location
            | SemanticCategory::PhysicalObject
    )
}

/// Resolves a concept inside an episodic trace to its canonical grounded world-entity identity
/// `(entity_cid, category)`, unifying provisional mid-story sense fissions (`induce_polysemous_sense`)
/// back onto their canonical grounded entity concept across any surface language.
pub(crate) fn resolve_world_entity_sense(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    raw_cid: ConceptId,
) -> Option<(ConceptId, SemanticCategory)> {
    let cid = memory.canonical_id(raw_cid);
    let node = memory.concept(cid)?;

    if node.canonical_pos == PartOfSpeech::Pronoun {
        return None;
    }

    if is_world_entity_category(node.category) && !node.provisional && !memory.is_quarantined(cid) {
        return Some((cid, node.category));
    }

    if node.provisional
        && !matches!(
            node.canonical_pos,
            PartOfSpeech::Verb | PartOfSpeech::MotionVerb
        )
        && (node.category == SemanticCategory::Unknown || is_world_entity_category(node.category))
    {
        let lbl = memory.label_for(cid, lang);
        if !lbl.is_empty() && !lbl.starts_with('[') && !lbl.starts_with('#') {
            let mut best_anchor: Option<(ConceptId, SemanticCategory, f32)> = None;
            let mut scan = |scan_lang: &LanguageTag| {
                for (cand_raw, conf) in memory.resolve_lexeme(scan_lang, &lbl) {
                    let cand = memory.canonical_id(cand_raw);
                    if cand == cid || memory.is_quarantined(cand) {
                        continue;
                    }
                    if let Some(cnode) = memory.concept(cand) {
                        if cnode.provisional || cnode.canonical_pos == PartOfSpeech::Pronoun {
                            continue;
                        }
                        if is_world_entity_category(cnode.category)
                            && (node.category == SemanticCategory::Unknown
                                || node.category == cnode.category)
                            && best_anchor.is_none_or(|(_, _, bc)| conf > bc)
                        {
                            best_anchor = Some((cand, cnode.category, conf));
                        }
                    }
                }
            };
            scan(lang);
            if lang.as_str() != "en" {
                let en = LanguageTag::en();
                scan(&en);
            }
            if let Some((anchor_cid, anchor_cat, _)) = best_anchor {
                return Some((anchor_cid, anchor_cat));
            }
        }
    }

    None
}

/// Classifies whether an episodic trace represents an object `Release` or `Acquire` transition
/// by inspecting non-entity active concepts (including provisional action verbs) in `lang` and `"en"`.
pub fn classify_episode_action_role_in_lang(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    ep: &EpisodicTrace,
) -> ActionRole {
    let en = LanguageTag::en();
    let check_en_sep = lang.as_str() != "en";
    let mut saw_acquire = false;
    for &(raw_cid, _) in &ep.active_concepts {
        if resolve_world_entity_sense(memory, lang, raw_cid).is_some() {
            continue;
        }
        let cid = memory.canonical_id(raw_cid);
        let lbl_lang = memory.label_for(cid, lang);
        let def = memory.concept(cid).and_then(|c| c.definition.as_deref());
        if label_matches_release(&lbl_lang, def) {
            return ActionRole::Release;
        }
        if label_matches_acquire(&lbl_lang, def) {
            saw_acquire = true;
        }
        if check_en_sep {
            let lbl_en = memory.label_for(cid, &en);
            if label_matches_release(&lbl_en, def) {
                return ActionRole::Release;
            }
            if label_matches_acquire(&lbl_en, def) {
                saw_acquire = true;
            }
        }
    }
    if saw_acquire {
        ActionRole::Acquire
    } else {
        ActionRole::Neutral
    }
}

/// Classifies whether an episodic trace represents an object `Release` or `Acquire` transition
/// by inspecting all active concepts (including provisional action verbs).
pub fn classify_episode_action_role(memory: &AssociativeMemory, ep: &EpisodicTrace) -> ActionRole {
    let en = LanguageTag::en();
    classify_episode_action_role_in_lang(memory, &en, ep)
}

/// Reconstructed chronological world state over `AssociativeMemory::episodes()`.
#[derive(Debug, Clone, Default)]
pub struct EpisodicWorldState {
    /// Latest known `(location_cid, epoch, weight)` per tracked entity (`LivingBeing` or `PhysicalObject`).
    pub entity_locations: HashMap<ConceptId, (ConceptId, u64, f32)>,
    /// Current `LivingBeing` carrier holding each `PhysicalObject` (`object_cid -> agent_cid`).
    pub held_by: HashMap<ConceptId, ConceptId>,
    /// Last `LivingBeing` carrier associated with an object (for human-readable explanation).
    pub last_carrier: HashMap<ConceptId, ConceptId>,
    /// Episodic surface form heard for each entity's latest location (`Tulving 1972`, e.g. `"cinema"` vs `"film"`).
    pub entity_location_surfaces: HashMap<ConceptId, String>,
    /// Episodic surface form heard for each agent (`e.g. "john"` vs `"toilet"`).
    pub agent_surfaces: HashMap<ConceptId, String>,
    /// Maps lowercase episodic surface (`"john"`, `"sandra"`, `"apple"`) -> latest canonical `ConceptId`.
    pub surface_to_entity: HashMap<String, ConceptId>,
}

/// Detailed episodic location resolution returned by [`resolve_episodic_entity_location_detailed`].
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodicLocationMatch {
    pub location_cid: ConceptId,
    pub epoch: u64,
    pub weight: f32,
    pub carrier: Option<ConceptId>,
    pub location_surface: Option<String>,
    pub carrier_surface: Option<String>,
}

fn episode_top_world_entity(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    ep: &EpisodicTrace,
    category: SemanticCategory,
) -> Option<(ConceptId, f32)> {
    let mut best: Option<(ConceptId, f32)> = None;
    for &(raw_cid, w) in &ep.active_concepts {
        if let Some((entity_cid, entity_cat)) = resolve_world_entity_sense(memory, lang, raw_cid) {
            if entity_cat == category && best.is_none_or(|(_, bw)| w > bw) {
                best = Some((entity_cid, w));
            }
        }
    }
    best
}

/// Replays `memory.episodes()` chronologically in `lang` (optionally filtered to a single
/// `document_seq`) to reconstruct entity locations and carrier-object transfers (`Locate`,
/// `Acquire`, `Release`), preferring construction-grammar `EpisodeRoles` when present (`M39`).
pub fn trace_episodic_world_state_with_doc_filter(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    doc_seq_filter: Option<u64>,
) -> EpisodicWorldState {
    let mut state = EpisodicWorldState::default();

    let canonical_role_cid = |raw: ConceptId| -> ConceptId {
        resolve_world_entity_sense(memory, lang, raw)
            .map(|(c, _)| c)
            .unwrap_or_else(|| memory.canonical_id(raw))
    };

    for ep in memory.episodes() {
        if let Some(ds) = doc_seq_filter {
            if ep.document_seq != ds {
                continue;
            }
        }

        let agent = ep
            .roles
            .agent
            .map(|c| (canonical_role_cid(c), 1.0f32))
            .or_else(|| episode_top_world_entity(memory, lang, ep, SemanticCategory::LivingBeing));
        let location = ep
            .roles
            .location
            .map(|c| (canonical_role_cid(c), 1.0f32))
            .or_else(|| episode_top_world_entity(memory, lang, ep, SemanticCategory::Location));
        let object = ep
            .roles
            .object
            .map(|c| (canonical_role_cid(c), 1.0f32))
            .or_else(|| episode_top_world_entity(memory, lang, ep, SemanticCategory::PhysicalObject));

        if let (Some((agent_cid, _)), Some(ref surf)) = (agent, &ep.roles.agent_surface) {
            state.agent_surfaces.insert(agent_cid, surf.clone());
            state
                .surface_to_entity
                .insert(surf.to_ascii_lowercase(), agent_cid);
        }
        if let (Some((obj_cid, _)), Some(ref surf)) = (object, &ep.roles.object_surface) {
            state
                .surface_to_entity
                .insert(surf.to_ascii_lowercase(), obj_cid);
        }

        // Skip episodes with neither a Location nor an (Agent, Object) interaction (e.g. questions).
        if location.is_none() && !(agent.is_some() && object.is_some()) {
            continue;
        }

        let role = match ep.roles.action_role {
            EpisodeActionRole::Acquire => ActionRole::Acquire,
            EpisodeActionRole::Release => ActionRole::Release,
            EpisodeActionRole::Move => ActionRole::Neutral,
            EpisodeActionRole::Neutral => classify_episode_action_role_in_lang(memory, lang, ep),
        };

        // 1. Agent movement to a Location carries all currently held objects along.
        if let (Some((agent_cid, _)), Some((loc_cid, loc_w))) = (agent, location) {
            state
                .entity_locations
                .insert(agent_cid, (loc_cid, ep.origin_epoch, loc_w));
            if let Some(ref lsurf) = ep.roles.location_surface {
                state
                    .entity_location_surfaces
                    .insert(agent_cid, lsurf.clone());
            } else {
                state.entity_location_surfaces.remove(&agent_cid);
            }
            let carried: Vec<ConceptId> = state
                .held_by
                .iter()
                .filter_map(|(&obj, &holder)| (holder == agent_cid).then_some(obj))
                .collect();
            for obj_cid in carried {
                state
                    .entity_locations
                    .insert(obj_cid, (loc_cid, ep.origin_epoch, loc_w));
                if let Some(ref lsurf) = ep.roles.location_surface {
                    state
                        .entity_location_surfaces
                        .insert(obj_cid, lsurf.clone());
                } else {
                    state.entity_location_surfaces.remove(&obj_cid);
                }
            }
        }

        // 2. Agent-Object interaction (Acquire vs Release).
        if let (Some((agent_cid, _)), Some((obj_cid, _))) = (agent, object) {
            state.last_carrier.insert(obj_cid, agent_cid);
            if role == ActionRole::Release {
                // Freeze object at agent's current location and detach from carrier.
                if let Some(&(agent_loc, _, agent_w)) = state.entity_locations.get(&agent_cid) {
                    state
                        .entity_locations
                        .insert(obj_cid, (agent_loc, ep.origin_epoch, agent_w));
                    if let Some(lsurf) = state.entity_location_surfaces.get(&agent_cid).cloned() {
                        state.entity_location_surfaces.insert(obj_cid, lsurf);
                    }
                } else if let Some((loc_cid, loc_w)) = location {
                    state
                        .entity_locations
                        .insert(obj_cid, (loc_cid, ep.origin_epoch, loc_w));
                    if let Some(ref lsurf) = ep.roles.location_surface {
                        state
                            .entity_location_surfaces
                            .insert(obj_cid, lsurf.clone());
                    }
                }
                state.held_by.remove(&obj_cid);
            } else {
                // Acquire / carry: attach object to agent and inherit agent's current location.
                state.held_by.insert(obj_cid, agent_cid);
                if let Some(&(agent_loc, _, agent_w)) = state.entity_locations.get(&agent_cid) {
                    state
                        .entity_locations
                        .insert(obj_cid, (agent_loc, ep.origin_epoch, agent_w));
                    if let Some(lsurf) = state.entity_location_surfaces.get(&agent_cid).cloned() {
                        state.entity_location_surfaces.insert(obj_cid, lsurf);
                    }
                } else if let Some((loc_cid, loc_w)) = location {
                    state
                        .entity_locations
                        .insert(obj_cid, (loc_cid, ep.origin_epoch, loc_w));
                    if let Some(ref lsurf) = ep.roles.location_surface {
                        state
                            .entity_location_surfaces
                            .insert(obj_cid, lsurf.clone());
                    }
                }
            }
        } else if let (None, Some((obj_cid, _)), Some((loc_cid, loc_w))) = (agent, object, location)
        {
            // Direct object-at-location observation without an agent.
            state
                .entity_locations
                .insert(obj_cid, (loc_cid, ep.origin_epoch, loc_w));
            if let Some(ref lsurf) = ep.roles.location_surface {
                state
                    .entity_location_surfaces
                    .insert(obj_cid, lsurf.clone());
            } else {
                state.entity_location_surfaces.remove(&obj_cid);
            }
            state.held_by.remove(&obj_cid);
        }
    }

    state
}

/// Replays `memory.episodes()` chronologically in `lang` to reconstruct entity locations and
/// carrier-object transfers (`Locate`, `Acquire`, `Release`), cleanly ignoring unanswered question
/// episodes and unifying provisional mid-story sense fissions onto their canonical entities.
pub fn trace_episodic_world_state_in_lang(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
) -> EpisodicWorldState {
    trace_episodic_world_state_with_doc_filter(memory, lang, None)
}

/// Replays `memory.episodes()` chronologically to reconstruct entity locations and carrier-object
/// transfers (`Locate`, `Acquire`, `Release`), cleanly ignoring unanswered question episodes.
pub fn trace_episodic_world_state(memory: &AssociativeMemory) -> EpisodicWorldState {
    let en = LanguageTag::en();
    trace_episodic_world_state_in_lang(memory, &en)
}

/// Resolves the latest episodic location with preserved episodic surface forms (`Tulving 1972`).
/// When `current_doc_only` is `true`, searches strictly within `memory.current_document_seq()`.
pub fn resolve_episodic_entity_location_detailed(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    all_targets: &[ConceptId],
    entity_surface: Option<&str>,
    current_doc_only: bool,
) -> Option<EpisodicLocationMatch> {
    let lookup_in_state = |state: &EpisodicWorldState| -> Option<EpisodicLocationMatch> {
        let mut candidates: Vec<ConceptId> = Vec::with_capacity(all_targets.len() + 1);
        for &raw_t in all_targets {
            let t = resolve_world_entity_sense(memory, lang, raw_t)
                .map(|(c, _)| c)
                .unwrap_or_else(|| memory.canonical_id(raw_t));
            if !candidates.contains(&t) {
                candidates.push(t);
            }
        }
        if let Some(surf) = entity_surface {
            let low = surf.trim().to_ascii_lowercase();
            if let Some(&scid) = state.surface_to_entity.get(&low) {
                if !candidates.contains(&scid) {
                    candidates.push(scid);
                }
            }
        }
        let mut best: Option<EpisodicLocationMatch> = None;
        for t in candidates {
            if let Some(&(loc_cid, loc_epoch, loc_w)) = state.entity_locations.get(&t) {
                let carrier = state
                    .held_by
                    .get(&t)
                    .copied()
                    .or_else(|| state.last_carrier.get(&t).copied());
                let loc_surface = state.entity_location_surfaces.get(&t).cloned();
                let carrier_surface = carrier.and_then(|c| state.agent_surfaces.get(&c).cloned());
                if best.as_ref().is_none_or(|b| loc_epoch > b.epoch) {
                    best = Some(EpisodicLocationMatch {
                        location_cid: loc_cid,
                        epoch: loc_epoch,
                        weight: loc_w,
                        carrier,
                        location_surface: loc_surface,
                        carrier_surface,
                    });
                }
            }
        }
        best
    };

    let cur_doc = memory.current_document_seq();
    if cur_doc > 0 {
        let doc_state = trace_episodic_world_state_with_doc_filter(memory, lang, Some(cur_doc));
        if let Some(hit) = lookup_in_state(&doc_state) {
            return Some(hit);
        }
        if current_doc_only {
            return None;
        }
    } else if current_doc_only {
        return None;
    }

    let full_state = trace_episodic_world_state_with_doc_filter(memory, lang, None);
    lookup_in_state(&full_state)
}

/// Resolves the latest episodic location `(loc_cid, loc_epoch, loc_w, carrier_opt)` for any
/// concept in `all_targets` using [`trace_episodic_world_state_in_lang`], selecting the highest
/// `loc_epoch` across all unified target senses.
pub fn resolve_episodic_entity_location_in_lang(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    all_targets: &[ConceptId],
) -> Option<(ConceptId, u64, f32, Option<ConceptId>)> {
    resolve_episodic_entity_location_detailed(memory, lang, all_targets, None, false)
        .map(|m| (m.location_cid, m.epoch, m.weight, m.carrier))
}

/// Resolves the latest episodic location `(loc_cid, loc_epoch, loc_w, carrier_opt)` for any
/// canonical concept in `all_targets` using [`trace_episodic_world_state`].
pub fn resolve_episodic_entity_location(
    memory: &AssociativeMemory,
    all_targets: &[ConceptId],
) -> Option<(ConceptId, u64, f32, Option<ConceptId>)> {
    let en = LanguageTag::en();
    resolve_episodic_entity_location_in_lang(memory, &en, all_targets)
}

/// One typed conceptual hop inside an inspectable [`ReasoningChain`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReasoningStep {
    pub from: ConceptId,
    pub relation: SemanticRelationKind,
    pub to: ConceptId,
    pub weight: f32,
}

/// Inspectable multi-hop conceptual reasoning chain produced by [`AbstractReasoner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReasoningChain {
    pub steps: Vec<ReasoningStep>,
    pub confidence: f32,
    pub explanation: String,
}

/// Result of analogical transfer (`A : B :: C : ?`) over grounded concepts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalogyResult {
    pub target: ConceptId,
    pub score: f32,
    pub matched_relation: Option<SemanticRelationKind>,
    pub explanation: String,
}

/// Compressed relational schema discovered across concrete exemplars (`DreamCoder`-inspired).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptAbstraction {
    pub relation: SemanticRelationKind,
    pub exemplars: Vec<(ConceptId, ConceptId)>,
    pub support: usize,
}

/// Outcome of testing a conceptual [`Hypothesis`] against `AssociativeMemory`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HypothesisVerdict {
    Supported { chain: ReasoningChain },
    Refuted { reason: String },
    Unknown,
}

/// Lifecycle state of a persistent System 2 [`CognitiveGoal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GoalStatus {
    Active,
    Completed,
    Failed,
}

/// One hierarchical goal on System 2's persistent [`S2GoalStack`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CognitiveGoal {
    pub id: u64,
    pub parent_id: Option<u64>,
    pub description: String,
    pub target_concept: Option<ConceptId>,
    pub status: GoalStatus,
}

/// Persistent System 2 hierarchical goal & subgoal stack (`M34`).
#[derive(Debug, Clone, Default)]
pub struct S2GoalStack {
    next_id: u64,
    stack: Vec<CognitiveGoal>,
    history: Vec<CognitiveGoal>,
}

impl S2GoalStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_goal(&mut self, description: impl Into<String>, target: Option<ConceptId>) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.stack.push(CognitiveGoal {
            id,
            parent_id: None,
            description: description.into(),
            target_concept: target,
            status: GoalStatus::Active,
        });
        id
    }

    pub fn push_subgoal(&mut self, description: impl Into<String>, target: Option<ConceptId>) -> u64 {
        let parent_id = self.stack.last().map(|g| g.id);
        self.next_id += 1;
        let id = self.next_id;
        self.stack.push(CognitiveGoal {
            id,
            parent_id,
            description: description.into(),
            target_concept: target,
            status: GoalStatus::Active,
        });
        id
    }

    pub fn active_goal(&self) -> Option<&CognitiveGoal> {
        self.stack.last()
    }

    pub fn active_goals(&self) -> &[CognitiveGoal] {
        &self.stack
    }

    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    pub fn history(&self) -> &[CognitiveGoal] {
        &self.history
    }

    pub fn complete_active(&mut self) -> Option<CognitiveGoal> {
        let mut g = self.stack.pop()?;
        g.status = GoalStatus::Completed;
        self.history.push(g.clone());
        Some(g)
    }

    pub fn fail_active(&mut self) -> Option<CognitiveGoal> {
        let mut g = self.stack.pop()?;
        g.status = GoalStatus::Failed;
        self.history.push(g.clone());
        Some(g)
    }
}

/// Multi-hop deductive, analogical, and schema-compression reasoner over grounded concepts.
pub struct AbstractReasoner;

impl AbstractReasoner {
    /// Connects the dots between `from` and `to` over typed conceptual relations (`<= max_hops`).
    pub fn infer_transitive_path(
        memory: &AssociativeMemory,
        from: ConceptId,
        to: ConceptId,
        max_hops: usize,
        lang: &LanguageTag,
    ) -> Option<ReasoningChain> {
        let start = memory.canonical_id(from);
        let goal = memory.canonical_id(to);
        if start == goal || max_hops == 0 {
            return None;
        }
        let mut queue: VecDeque<(ConceptId, Vec<ReasoningStep>)> = VecDeque::new();
        let mut visited: HashSet<ConceptId> = HashSet::new();
        visited.insert(start);
        queue.push_back((start, Vec::new()));

        while let Some((cur, path)) = queue.pop_front() {
            if path.len() >= max_hops {
                continue;
            }
            for rel in memory.all_relations_for(cur) {
                let s = memory.canonical_id(rel.subject);
                let o = memory.canonical_id(rel.target);
                if s != cur || memory.is_quarantined(o) {
                    continue;
                }
                let mut next_path = path.clone();
                next_path.push(ReasoningStep {
                    from: s,
                    relation: rel.relation,
                    to: o,
                    weight: rel.weight,
                });
                if o == goal {
                    let confidence = next_path
                        .iter()
                        .map(|st| st.weight.clamp(0.05, 1.0))
                        .product::<f32>();
                    let parts: Vec<String> = next_path
                        .iter()
                        .map(|st| {
                            format!(
                                "{} --[{:?}]--> {}",
                                memory.label_for(st.from, lang),
                                st.relation,
                                memory.label_for(st.to, lang)
                            )
                        })
                        .collect();
                    return Some(ReasoningChain {
                        steps: next_path,
                        confidence,
                        explanation: parts.join(" ; "),
                    });
                }
                if visited.insert(o) {
                    queue.push_back((o, next_path));
                }
            }
        }
        None
    }

    /// Solves `A : B :: C : ?` by combining structural typed-relation matching (`A -rel-> B`
    /// transferred onto `C -rel-> ?`) with latent offset geometry `l2_norm(e_B - e_A + e_C)`.
    pub fn infer_analogy(
        memory: &AssociativeMemory,
        a: ConceptId,
        b: ConceptId,
        c: ConceptId,
        lang: &LanguageTag,
    ) -> Option<AnalogyResult> {
        let ca = memory.canonical_id(a);
        let cb = memory.canonical_id(b);
        let cc = memory.canonical_id(c);

        // 1. Check structural relation between A and B.
        let ab_rels: Vec<SemanticRelationKind> = memory
            .all_relations_for(ca)
            .into_iter()
            .filter(|r| memory.canonical_id(r.subject) == ca && memory.canonical_id(r.target) == cb)
            .map(|r| r.relation)
            .collect();

        let ea = memory.concept_embedding(ca)?;
        let eb = memory.concept_embedding(cb)?;
        let ec = memory.concept_embedding(cc)?;
        let raw_query: Vec<f32> = eb
            .iter()
            .zip(ea.iter())
            .zip(ec.iter())
            .map(|((&vb, &va), &vc)| vb - va + vc)
            .collect();
        let query = if l2_norm(&raw_query) > 1e-6 {
            l2_normalize(&raw_query)
        } else {
            l2_normalize(ec)
        };

        // Prefer structural match on C sharing the same relation kind as A -> B, ranked by latent similarity.
        if !ab_rels.is_empty() {
            let mut best_struct: Option<(ConceptId, f32, SemanticRelationKind)> = None;
            for rel in memory.all_relations_for(cc) {
                let s = memory.canonical_id(rel.subject);
                let o = memory.canonical_id(rel.target);
                if s != cc || o == ca || o == cb || o == cc || memory.is_quarantined(o) {
                    continue;
                }
                if ab_rels.contains(&rel.relation) {
                    let sim = memory
                        .concept_embedding(o)
                        .map(|eo| cosine_similarity(&query, eo))
                        .unwrap_or(0.0);
                    let score = 0.65 * rel.weight + 0.35 * sim;
                    if best_struct.is_none_or(|(_, bs, _)| score > bs) {
                        best_struct = Some((o, score, rel.relation));
                    }
                }
            }
            if let Some((target, score, rel_kind)) = best_struct {
                let explanation = format!(
                    "{}:{} :: {}:{} via {:?}",
                    memory.label_for(ca, lang),
                    memory.label_for(cb, lang),
                    memory.label_for(cc, lang),
                    memory.label_for(target, lang),
                    rel_kind
                );
                return Some(AnalogyResult {
                    target,
                    score,
                    matched_relation: Some(rel_kind),
                    explanation,
                });
            }
        }

        // Fallback: pure latent offset nearest neighbor over non-quarantined concepts.
        let mut best_lat: Option<(ConceptId, f32)> = None;
        for &raw_id in memory.concept_order() {
            let cid = memory.canonical_id(raw_id);
            if cid == ca || cid == cb || cid == cc || memory.is_quarantined(cid) {
                continue;
            }
            if let Some(emb) = memory.concept_embedding(cid) {
                let sim = cosine_similarity(&query, emb);
                if best_lat.is_none_or(|(_, bs)| sim > bs) {
                    best_lat = Some((cid, sim));
                }
            }
        }
        best_lat.map(|(target, score)| AnalogyResult {
            target,
            score,
            matched_relation: None,
            explanation: format!(
                "{}:{} :: {}:{} (latent offset cos={score:.3})",
                memory.label_for(ca, lang),
                memory.label_for(cb, lang),
                memory.label_for(cc, lang),
                memory.label_for(target, lang),
            ),
        })
    }

    /// Wake-sleep abstraction compression (`DreamCoder`-inspired): extracts recurring typed
    /// relational schemas supported by at least `min_support` concrete concept pairs.
    pub fn extract_common_abstractions(
        memory: &AssociativeMemory,
        min_support: usize,
    ) -> Vec<ConceptAbstraction> {
        let mut grouped: HashMap<SemanticRelationKind, Vec<(ConceptId, ConceptId)>> = HashMap::new();
        for rel in memory.relations() {
            let s = memory.canonical_id(rel.subject);
            let o = memory.canonical_id(rel.target);
            if memory.is_quarantined(s) || memory.is_quarantined(o) {
                continue;
            }
            let list = grouped.entry(rel.relation).or_default();
            if !list.contains(&(s, o)) {
                list.push((s, o));
            }
        }
        let mut out: Vec<ConceptAbstraction> = grouped
            .into_iter()
            .filter(|(_, ex)| ex.len() >= min_support.max(2))
            .map(|(relation, exemplars)| {
                let support = exemplars.len();
                ConceptAbstraction {
                    relation,
                    exemplars,
                    support,
                }
            })
            .collect();
        out.sort_by_key(|a| std::cmp::Reverse(a.support));
        out
    }

    /// Evaluates whether a conceptual hypothesis `(subject, relation, object)` is supported
    /// directly or transitively in `AssociativeMemory`.
    pub fn test_hypothesis(
        memory: &AssociativeMemory,
        subject: ConceptId,
        relation: SemanticRelationKind,
        object: ConceptId,
        max_hops: usize,
        lang: &LanguageTag,
    ) -> HypothesisVerdict {
        let s = memory.canonical_id(subject);
        let o = memory.canonical_id(object);
        if let Some(chain) = Self::infer_transitive_path(memory, s, o, max_hops, lang) {
            if chain.steps.iter().any(|st| st.relation == relation) {
                return HypothesisVerdict::Supported { chain };
            }
        }
        HypothesisVerdict::Unknown
    }
}

/// Policy gating sandboxed command outputs (`DecoderChannelKind::AgentBridge`, `M34`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandPolicy {
    pub allowlist: Vec<String>,
    pub max_output_bytes: usize,
}

impl Default for CommandPolicy {
    fn default() -> Self {
        Self {
            allowlist: vec![
                "echo".to_string(),
                "pwd".to_string(),
                "date".to_string(),
                "uname".to_string(),
            ],
            max_output_bytes: 4096,
        }
    }
}

/// Structured command request emitted on the `AgentBridge` output channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentCommandRequest {
    pub program: String,
    pub args: Vec<String>,
}

/// Sandboxed command execution outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentCommandResult {
    pub allowed: bool,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub rejection_reason: Option<String>,
}

/// Strictly allowlist-gated, shell-free command executor for safe autonomous tool outputs.
#[derive(Debug, Clone, Default)]
pub struct SandboxedCommandExecutor {
    policy: CommandPolicy,
}

impl SandboxedCommandExecutor {
    pub fn new(policy: CommandPolicy) -> Self {
        Self { policy }
    }

    fn has_forbidden_metachar(s: &str) -> bool {
        s.chars()
            .any(|c| matches!(c, '|' | ';' | '&' | '$' | '`' | '>' | '<' | '\n' | '\r' | '\0'))
    }

    /// Executes `req` directly via `std::process::Command` (no shell!) iff `req.program` is
    /// in the strict allowlist and neither program nor arguments contain shell metacharacters.
    pub fn execute(&self, req: &AgentCommandRequest) -> AgentCommandResult {
        let prog = req.program.trim();
        if prog.is_empty() || prog.contains('/') || Self::has_forbidden_metachar(prog) {
            return AgentCommandResult {
                allowed: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                rejection_reason: Some("invalid_or_path_program".to_string()),
            };
        }
        if !self.policy.allowlist.iter().any(|a| a == prog) {
            return AgentCommandResult {
                allowed: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                rejection_reason: Some(format!("program '{prog}' not in allowlist")),
            };
        }
        for arg in &req.args {
            if Self::has_forbidden_metachar(arg) {
                return AgentCommandResult {
                    allowed: false,
                    exit_code: None,
                    stdout: String::new(),
                    stderr: String::new(),
                    rejection_reason: Some("forbidden_shell_metacharacter_in_arg".to_string()),
                };
            }
        }

        match Command::new(prog).args(&req.args).output() {
            Ok(out) => {
                let mut stdout = String::from_utf8_lossy(&out.stdout).to_string();
                let mut stderr = String::from_utf8_lossy(&out.stderr).to_string();
                stdout.truncate(self.policy.max_output_bytes);
                stderr.truncate(self.policy.max_output_bytes);
                AgentCommandResult {
                    allowed: true,
                    exit_code: out.status.code(),
                    stdout,
                    stderr,
                    rejection_reason: None,
                }
            }
            Err(e) => AgentCommandResult {
                allowed: true,
                exit_code: None,
                stdout: String::new(),
                stderr: e.to_string(),
                rejection_reason: None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::{ModalityId, PartOfSpeech, deterministic_unit_vec, stable_hash};
    use noema_memory::{RelationSource, seed_english_lexicon};

    #[test]
    fn chronological_world_state_tracks_acquire_move_release_and_ignores_questions() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let insert = |m: &mut AssociativeMemory, w: &str, cat: SemanticCategory| -> ConceptId {
            if let Some(&(cid, _)) = m.resolve_lexeme(&en, w).first() {
                return cid;
            }
            let emb = deterministic_unit_vec(stable_hash(w.as_bytes()), 32);
            let cid = m
                .insert_concept(cat, PartOfSpeech::Noun, Some(w.to_string()), emb, None, 0)
                .expect("insert");
            m.bind_lexeme_hebbian(w, en.clone(), cid, 0.95);
            cid
        };

        let john = insert(&mut mem, "john", SemanticCategory::LivingBeing);
        let hallway = insert(&mut mem, "hallway", SemanticCategory::Location);
        let kitchen = insert(&mut mem, "kitchen", SemanticCategory::Location);
        let football = insert(&mut mem, "football", SemanticCategory::PhysicalObject);
        let dropped = mem.resolve_lexeme(&en, "dropped")[0].0;
        let grabbed = mem.resolve_lexeme(&en, "grabbed")[0].0;

        let dummy_vec = deterministic_unit_vec(1, 32);
        // 1. John grabbed football
        mem.store_episodic_trace_with_modalities_and_timestamp(
            dummy_vec.clone(),
            vec![(john, 1.0), (grabbed, 0.9), (football, 1.0)],
            0.2,
            1,
            vec![ModalityId::text()],
            1,
        );
        // 2. John went to hallway -> football moves to hallway
        mem.store_episodic_trace_with_modalities_and_timestamp(
            dummy_vec.clone(),
            vec![(john, 1.0), (hallway, 1.0)],
            0.2,
            2,
            vec![ModalityId::text()],
            2,
        );
        // 3. John dropped football -> football stays at hallway
        mem.store_episodic_trace_with_modalities_and_timestamp(
            dummy_vec.clone(),
            vec![(john, 1.0), (dropped, 0.9), (football, 1.0)],
            0.2,
            3,
            vec![ModalityId::text()],
            3,
        );
        // 4. John went to kitchen -> John is at kitchen, football remains at hallway!
        mem.store_episodic_trace_with_modalities_and_timestamp(
            dummy_vec.clone(),
            vec![(john, 1.0), (kitchen, 1.0)],
            0.2,
            4,
            vec![ModalityId::text()],
            4,
        );
        // 5. Unanswered question episode containing only [football] must be ignored!
        mem.store_episodic_trace_with_modalities_and_timestamp(
            dummy_vec,
            vec![(football, 1.0)],
            0.2,
            5,
            vec![ModalityId::text()],
            5,
        );

        let (fb_loc, _, _, _) =
            resolve_episodic_entity_location(&mem, &[football]).expect("football loc");
        let (john_loc, _, _, _) =
            resolve_episodic_entity_location(&mem, &[john]).expect("john loc");
        assert_eq!(fb_loc, hallway, "dropped football must stay in hallway");
        assert_eq!(john_loc, kitchen, "john moved to kitchen");
    }

    #[test]
    fn episodic_world_state_survives_mid_story_provisional_sense_fission() {
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();

        let john = mem
            .insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                Some("john".to_string()),
                deterministic_unit_vec(101, dim),
                None,
                0,
            )
            .expect("john");
        mem.bind_lexeme_hebbian("john", en.clone(), john, 0.95);

        let hallway = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("hallway".to_string()),
                deterministic_unit_vec(102, dim),
                None,
                0,
            )
            .expect("hallway");
        mem.bind_lexeme_hebbian("hallway", en.clone(), hallway, 0.95);

        let milk = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("milk".to_string()),
                deterministic_unit_vec(103, dim),
                None,
                0,
            )
            .expect("milk");
        mem.bind_lexeme_hebbian("milk", en.clone(), milk, 0.95);

        let kitchen = mem.resolve_lexeme(&en, "kitchen")[0].0;
        let grabbed = mem.resolve_lexeme(&en, "grabbed")[0].0;
        let dropped = mem.resolve_lexeme(&en, "dropped")[0].0;

        // Simulate mid-story provisional sense fission (`category=Unknown`, `provisional=true`, quarantined).
        let ctx = deterministic_unit_vec(201, dim);
        let john_fiss = mem
            .induce_polysemous_sense(
                "john",
                en.clone(),
                PartOfSpeech::Unknown,
                SemanticCategory::Unknown,
                &ctx,
                &[(grabbed, 0.9)],
                2,
            )
            .expect("john fission");
        let hallway_fiss = mem
            .induce_polysemous_sense(
                "hallway",
                en.clone(),
                PartOfSpeech::Unknown,
                SemanticCategory::Unknown,
                &ctx,
                &[(john, 0.9)],
                2,
            )
            .expect("hallway fission");
        let milk_fiss = mem
            .induce_polysemous_sense(
                "milk",
                en.clone(),
                PartOfSpeech::Unknown,
                SemanticCategory::Unknown,
                &ctx,
                &[(john, 0.9)],
                2,
            )
            .expect("milk fission");

        let dummy_vec = deterministic_unit_vec(77, dim);
        // 1. John grabbed milk (original senses)
        mem.store_episodic_trace_with_modalities_and_timestamp(
            dummy_vec.clone(),
            vec![(john, 0.95), (grabbed, 0.9), (milk, 0.95)],
            0.2,
            1,
            vec![ModalityId::text()],
            1,
        );
        // 2. John moved to hallway (BOTH john and hallway are fissioned provisional senses!)
        mem.store_episodic_trace_with_modalities_and_timestamp(
            dummy_vec.clone(),
            vec![(john_fiss, 0.85), (hallway_fiss, 0.85)],
            0.2,
            2,
            vec![ModalityId::text()],
            2,
        );
        // 3. John dropped milk (BOTH john and milk are fissioned provisional senses!)
        mem.store_episodic_trace_with_modalities_and_timestamp(
            dummy_vec.clone(),
            vec![(john_fiss, 0.85), (dropped, 0.9), (milk_fiss, 0.85)],
            0.2,
            3,
            vec![ModalityId::text()],
            3,
        );
        // 4. John moved to kitchen (fissioned john)
        mem.store_episodic_trace_with_modalities_and_timestamp(
            dummy_vec,
            vec![(john_fiss, 0.85), (kitchen, 0.95)],
            0.2,
            4,
            vec![ModalityId::text()],
            4,
        );

        let (milk_loc, _, _, _) =
            resolve_episodic_entity_location_in_lang(&mem, &en, &[milk, milk_fiss])
                .expect("milk loc");
        let (john_loc, _, _, _) =
            resolve_episodic_entity_location_in_lang(&mem, &en, &[john, john_fiss])
                .expect("john loc");
        assert_eq!(milk_loc, hallway, "milk must stay in hallway across fission");
        assert_eq!(john_loc, kitchen, "john must move to kitchen across fission");
    }

    #[test]
    fn abstract_reasoner_connects_multihop_dots_solves_analogy_and_tests_hypothesis() {
        let mut mem = seed_english_lexicon(32);
        let en = LanguageTag::en();
        let tree = mem.resolve_lexeme(&en, "tree")[0].0;
        let forest = mem.resolve_lexeme(&en, "forest")[0].0;
        let water = mem.resolve_lexeme(&en, "water")[0].0;
        let river = mem.resolve_lexeme(&en, "river")[0].0;
        let ocean = mem.resolve_lexeme(&en, "ocean")[0].0;

        mem.learn_relation_with_source(
            tree,
            SemanticRelationKind::PartOf,
            forest,
            0.92,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            forest,
            SemanticRelationKind::DependsOn,
            water,
            0.90,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            water,
            SemanticRelationKind::PartOf,
            river,
            0.90,
            1,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            river,
            SemanticRelationKind::LocatedIn,
            ocean,
            0.88,
            1,
            RelationSource::HumanDirect,
        );

        let chain = AbstractReasoner::infer_transitive_path(&mem, tree, water, 3, &en)
            .expect("2-hop tree -> forest -> water");
        assert_eq!(chain.steps.len(), 2);
        assert!(
            chain.confidence > 0.25,
            "expected positive 2-hop confidence, got {}",
            chain.confidence
        );

        let analogy = AbstractReasoner::infer_analogy(&mem, tree, forest, water, &en)
            .expect("analogy tree:forest :: water:?");
        assert_eq!(analogy.target, river);
        assert_eq!(analogy.matched_relation, Some(SemanticRelationKind::PartOf));

        let verdict = AbstractReasoner::test_hypothesis(
            &mem,
            tree,
            SemanticRelationKind::DependsOn,
            water,
            3,
            &en,
        );
        assert!(matches!(verdict, HypothesisVerdict::Supported { .. }));

        let abstractions = AbstractReasoner::extract_common_abstractions(&mem, 2);
        assert!(
            abstractions
                .iter()
                .any(|a| a.relation == SemanticRelationKind::PartOf && a.support >= 2)
        );
    }

    #[test]
    fn goal_stack_tracks_hierarchical_subgoals_and_completion() {
        let mut stack = S2GoalStack::new();
        let root = stack.push_goal("find milk location", None);
        let sub = stack.push_subgoal("track carrier movements", None);
        assert_eq!(stack.depth(), 2);
        assert_eq!(stack.active_goal().map(|g| g.id), Some(sub));
        assert_eq!(stack.active_goal().and_then(|g| g.parent_id), Some(root));

        let done_sub = stack.complete_active().expect("complete sub");
        assert_eq!(done_sub.status, GoalStatus::Completed);
        assert_eq!(stack.active_goal().map(|g| g.id), Some(root));
        let done_root = stack.complete_active().expect("complete root");
        assert_eq!(done_root.id, root);
        assert_eq!(stack.depth(), 0);
        assert_eq!(stack.history().len(), 2);
    }

    #[test]
    fn sandboxed_command_executor_allows_safe_echo_and_blocks_injection() {
        let exec = SandboxedCommandExecutor::default();
        let ok = exec.execute(&AgentCommandRequest {
            program: "echo".to_string(),
            args: vec!["noema_safe_output".to_string()],
        });
        assert!(ok.allowed && ok.exit_code == Some(0));
        assert_eq!(ok.stdout.trim(), "noema_safe_output");

        let blocked_prog = exec.execute(&AgentCommandRequest {
            program: "rm".to_string(),
            args: vec!["-rf".to_string(), "/".to_string()],
        });
        assert!(!blocked_prog.allowed);

        let blocked_meta = exec.execute(&AgentCommandRequest {
            program: "echo".to_string(),
            args: vec!["hi; rm -rf /".to_string()],
        });
        assert!(!blocked_meta.allowed);
    }
}
