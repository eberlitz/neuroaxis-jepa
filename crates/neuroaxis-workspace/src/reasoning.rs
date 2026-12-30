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

use neuroaxis_core::{
    CognitiveAction, ConceptExpr, ConceptId, ConceptProgram, ConceptValue, CounterfactualTwinPair,
    EpisodeActionRole, EpistemicPerturbation, EpistemicPrimitive, EpistemicProgramHost,
    LanguageTag, PartOfSpeech, ProgramTrace, RelationalDerivation, RelationalMotif, SelfModel,
    SemanticCategory, SemanticRelationKind, SpatialRelationCue, StitchConfig, cosine_similarity,
    l2_norm, l2_normalize, tokenize_words,
};
use neuroaxis_memory::{AssociativeMemory, EpisodicTrace, RelationSource, RelationTriple};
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

fn is_deictic_locative_adverb(label: &str) -> bool {
    matches!(
        label.trim().to_ascii_lowercase().as_str(),
        "there"
            | "here"
            | "everywhere"
            | "somewhere"
            | "nowhere"
            | "anywhere"
            | "lá"
            | "la"
            | "aqui"
            | "ali"
            | "aí"
            | "ai"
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
    if node.category == SemanticCategory::Location {
        let lbl = memory.label_for(cid, lang);
        if is_deictic_locative_adverb(&lbl) {
            return None;
        }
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
/// One chronological location visit `(loc_cid, epoch, weight, surface)` recorded in [`EpisodicWorldState`].
pub type EntityLocationVisit = (ConceptId, u64, f32, Option<String>);

/// One ditransitive object transfer event recorded in [`EpisodicWorldState`] (`M53b`, `qa5`/`qa7`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferEvent {
    pub agent: Option<ConceptId>,
    pub agent_surface: String,
    pub object: Option<ConceptId>,
    pub object_surface: String,
    pub recipient: Option<ConceptId>,
    pub recipient_surface: String,
    pub epoch: u64,
}

/// 2D spatial offset graph & transitive size-order DAG reconstructed from episodic statements (`M53b`).
#[derive(Debug, Clone, Default)]
pub struct SpatialMentalModel {
    /// Bidirectional 2D edges: `from_surface -> Vec<(to_surface, dx, dy, compass_char)>`.
    pub edges_2d: HashMap<String, Vec<(String, i32, i32, char)>>,
    /// Directed transitive size-order DAG: `bigger_than[A]` contains `B` iff `A > B`.
    pub bigger_than: HashMap<String, HashSet<String>>,
}

impl SpatialMentalModel {
    /// Records `subject <cue> reference` (e.g. `"hallway" EastOf "bathroom"`, `"box" BiggerThan "chocolate"`).
    pub fn record(&mut self, subject: &str, cue: SpatialRelationCue, reference: &str) {
        let s = subject.trim().to_ascii_lowercase();
        let r = reference.trim().to_ascii_lowercase();
        if s.is_empty() || r.is_empty() || s == r {
            return;
        }
        match cue {
            SpatialRelationCue::BiggerThan => {
                self.bigger_than.entry(s).or_default().insert(r);
            }
            SpatialRelationCue::FitsInside => {
                self.bigger_than.entry(r).or_default().insert(s);
            }
            other => {
                if let (Some((dx, dy, c_fwd)), Some((rdx, rdy, c_rev))) =
                    (other.delta_2d(), other.opposite().delta_2d())
                {
                    // `subject` is at `reference + (dx, dy)` -> from `reference` step `c_fwd` to `subject`
                    let fwd = self.edges_2d.entry(r.clone()).or_default();
                    if !fwd.iter().any(|(to, x, y, _)| to == &s && *x == dx && *y == dy) {
                        fwd.push((s.clone(), dx, dy, c_fwd));
                    }
                    let rev = self.edges_2d.entry(s).or_default();
                    if !rev.iter().any(|(to, x, y, _)| to == &r && *x == rdx && *y == rdy) {
                        rev.push((r, rdx, rdy, c_rev));
                    }
                }
            }
        }
    }

    /// Direct 2D neighbor of `reference` in direction `(dx, dy)` (answers `qa4`).
    pub fn direct_neighbor(&self, reference: &str, cue: SpatialRelationCue) -> Option<String> {
        let (dx, dy, _) = cue.delta_2d()?;
        let r = reference.trim().to_ascii_lowercase();
        self.edges_2d
            .get(&r)?
            .iter()
            .find(|(_, x, y, _)| *x == dx && *y == dy)
            .map(|(to, _, _, _)| to.clone())
    }

    /// Computes relative `(dx, dy)` of `subject` with respect to `reference` via BFS (`qa17`).
    pub fn relative_coords(&self, subject: &str, reference: &str) -> Option<(i32, i32)> {
        let s = subject.trim().to_ascii_lowercase();
        let r = reference.trim().to_ascii_lowercase();
        if s == r {
            return Some((0, 0));
        }
        let mut visited: HashMap<String, (i32, i32)> = HashMap::new();
        let mut q = VecDeque::new();
        visited.insert(r.clone(), (0, 0));
        q.push_back((r, 0i32, 0i32));
        while let Some((cur, cx, cy)) = q.pop_front() {
            if let Some(nbrs) = self.edges_2d.get(&cur) {
                for (nxt, dx, dy, _) in nbrs {
                    let nx = cx + dx;
                    let ny = cy + dy;
                    if nxt == &s {
                        return Some((nx, ny));
                    }
                    if !visited.contains_key(nxt) {
                        visited.insert(nxt.clone(), (nx, ny));
                        q.push_back((nxt.clone(), nx, ny));
                    }
                }
            }
        }
        None
    }

    /// Checks whether `a` is strictly bigger than `b` (`Some(true)`), smaller (`Some(false)`),
    /// or incomparable (`None`) via BFS reachability on the transitive size DAG (`qa18`).
    pub fn is_bigger_than(&self, a: &str, b: &str) -> Option<bool> {
        let a_low = a.trim().to_ascii_lowercase();
        let b_low = b.trim().to_ascii_lowercase();
        if a_low == b_low {
            return Some(false);
        }
        let reachable = |src: &str, dst: &str| -> bool {
            let mut visited: HashSet<&str> = HashSet::new();
            let mut q: VecDeque<&str> = VecDeque::new();
            visited.insert(src);
            q.push_back(src);
            while let Some(cur) = q.pop_front() {
                if let Some(nbrs) = self.bigger_than.get(cur) {
                    for nxt in nbrs {
                        if nxt == dst {
                            return true;
                        }
                        if visited.insert(nxt.as_str()) {
                            q.push_back(nxt.as_str());
                        }
                    }
                }
            }
            false
        };
        if reachable(&a_low, &b_low) {
            Some(true)
        } else if reachable(&b_low, &a_low) {
            Some(false)
        } else {
            None
        }
    }

    /// Shortest compass path (`'n'`, `'s'`, `'e'`, `'w'`) from `from` to `to` via BFS (`qa19`).
    pub fn shortest_compass_path(&self, from: &str, to: &str) -> Option<Vec<char>> {
        let start = from.trim().to_ascii_lowercase();
        let goal = to.trim().to_ascii_lowercase();
        if start == goal {
            return Some(Vec::new());
        }
        let mut visited: HashSet<String> = HashSet::new();
        let mut q: VecDeque<(String, Vec<char>)> = VecDeque::new();
        visited.insert(start.clone());
        q.push_back((start, Vec::new()));
        while let Some((cur, path)) = q.pop_front() {
            if let Some(nbrs) = self.edges_2d.get(&cur) {
                for (nxt, _, _, dir) in nbrs {
                    let mut next_path = path.clone();
                    next_path.push(*dir);
                    if nxt == &goal {
                        return Some(next_path);
                    }
                    if visited.insert(nxt.clone()) {
                        q.push_back((nxt.clone(), next_path));
                    }
                }
            }
        }
        None
    }
}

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
    /// Episodic surface form heard for each physical object (`e.g. "milk"`, `"football"`).
    pub object_surfaces: HashMap<ConceptId, String>,
    /// Maps lowercase episodic surface (`"john"`, `"sandra"`, `"apple"`) -> latest canonical `ConceptId`.
    pub surface_to_entity: HashMap<String, ConceptId>,
    /// Chronological deduplicated location history `(loc_cid, epoch, weight, surface)` per entity
    /// (including locations visited while carried by an agent, `M49`).
    pub entity_location_history: HashMap<ConceptId, Vec<EntityLocationVisit>>,
    /// Chronological ditransitive transfer log (`M53b`, `qa5`).
    pub transfers: Vec<TransferEvent>,
    /// Explicitly negated locations per entity (`M53b`, `qa9`).
    pub excluded_locations: HashMap<ConceptId, HashSet<ConceptId>>,
    /// Lowercased negated location surfaces per entity (`M53b`, `qa9`).
    pub excluded_location_surfaces: HashMap<ConceptId, HashSet<String>>,
    /// Disjunctive / indefinite candidate locations per entity (`M53b`, `qa10`).
    pub disjunctive_locations: HashMap<ConceptId, Vec<(ConceptId, Option<String>)>>,
    /// 2D spatial offset graph & transitive size-order DAG (`M53b`, `qa4`/`qa17`/`qa18`/`qa19`).
    pub spatial: SpatialMentalModel,
    /// Observed taxonomic class membership `entity_surface -> class_surface` (`M53b`, `qa16`).
    pub entity_classes: HashMap<String, String>,
    /// Observed attributes/properties `entity_surface -> Vec<attribute_surface>` (`M53b`, `qa16`).
    pub entity_attributes: HashMap<String, Vec<String>>,
    /// Latest bodily/mental state per agent `agent_surface -> state_surface` (`M53b`, `qa20`).
    pub agent_states: HashMap<String, String>,
    /// Learned episodic habit `state_surface -> destination_surface` (`M53b`, `qa20`).
    pub state_to_destination: HashMap<String, String>,
    /// Causal reason for agent moving to location `(agent_low, loc_low) -> state_surface` (`M53b`, `qa20`).
    pub last_move_reason: HashMap<(String, String), String>,
    /// Causal reason for agent acquiring object `(agent_low, obj_low) -> state_surface` (`M53b`, `qa20`).
    pub last_acquire_reason: HashMap<(String, String), String>,
}

fn record_entity_location(
    state: &mut EpisodicWorldState,
    entity_cid: ConceptId,
    loc_cid: ConceptId,
    epoch: u64,
    weight: f32,
    loc_surface: Option<String>,
) {
    state
        .entity_locations
        .insert(entity_cid, (loc_cid, epoch, weight));
    if let Some(ref lsurf) = loc_surface {
        state
            .entity_location_surfaces
            .insert(entity_cid, lsurf.clone());
    } else {
        state.entity_location_surfaces.remove(&entity_cid);
    }
    let hist = state.entity_location_history.entry(entity_cid).or_default();
    if hist.last().is_none_or(|(prev_loc, _, _, _)| *prev_loc != loc_cid) {
        hist.push((loc_cid, epoch, weight, loc_surface));
    }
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
        let object = ep
            .roles
            .object
            .map(|c| (canonical_role_cid(c), 1.0f32))
            .or_else(|| episode_top_world_entity(memory, lang, ep, SemanticCategory::PhysicalObject));
        // When construction grammar (`ep.roles.action_role != Neutral`) already parsed the clause's
        // argument structure, trust `ep.roles.location` strictly (e.g. `"John put down the football"`
        // has no location change; falling back to `active_concepts` would misread WordNet's
        // `john -> toilet` or deictic `"there"` as a location!). Even in `Neutral` fallback,
        // never let `location` alias `agent` or `object`.
        let location = if let Some(rloc) = ep.roles.location {
            Some((canonical_role_cid(rloc), 1.0f32))
        } else if ep.roles.action_role != EpisodeActionRole::Neutral {
            None
        } else {
            episode_top_world_entity(memory, lang, ep, SemanticCategory::Location).filter(
                |&(lcid, _)| {
                    agent.is_none_or(|(acid, _)| acid != lcid)
                        && object.is_none_or(|(ocid, _)| ocid != lcid)
                },
            )
        };

        if let (Some((agent_cid, _)), Some(ref surf)) = (agent, &ep.roles.agent_surface) {
            state.agent_surfaces.insert(agent_cid, surf.clone());
            state
                .surface_to_entity
                .insert(surf.to_ascii_lowercase(), agent_cid);
        }
        let mut all_agents: Vec<ConceptId> = Vec::new();
        if let Some((agent_cid, _)) = agent {
            all_agents.push(agent_cid);
        }
        for (raw_extra, surf) in &ep.roles.extra_agents {
            let extra_cid = canonical_role_cid(*raw_extra);
            state.agent_surfaces.insert(extra_cid, surf.clone());
            state
                .surface_to_entity
                .insert(surf.to_ascii_lowercase(), extra_cid);
            if !all_agents.contains(&extra_cid) {
                all_agents.push(extra_cid);
            }
        }
        if let (Some((obj_cid, _)), Some(ref surf)) = (object, &ep.roles.object_surface) {
            state.object_surfaces.insert(obj_cid, surf.clone());
            state
                .surface_to_entity
                .insert(surf.to_ascii_lowercase(), obj_cid);
        }

        // M53b explicit epistemic, spatial, taxonomic, motivation, and ditransitive transfer roles
        // handled BEFORE the standard location/acquire guard so they never get skipped or alias locations.
        match ep.roles.action_role {
            EpisodeActionRole::SpatialRelation => {
                if let (Some(cue), Some(ref subj_s), Some(ref ref_s)) = (
                    ep.roles.spatial_rel,
                    &ep.roles.agent_surface,
                    &ep.roles.location_surface,
                ) {
                    state.spatial.record(subj_s, cue, ref_s);
                }
                continue;
            }
            EpisodeActionRole::AssignClass => {
                if let (Some(ref subj_s), Some(ref cls_s)) =
                    (&ep.roles.agent_surface, &ep.roles.attribute_surface)
                {
                    state
                        .entity_classes
                        .insert(subj_s.to_ascii_lowercase(), cls_s.to_ascii_lowercase());
                }
                continue;
            }
            EpisodeActionRole::AssignAttribute => {
                if let (Some(ref subj_s), Some(ref attr_s)) =
                    (&ep.roles.agent_surface, &ep.roles.attribute_surface)
                {
                    let s_low = subj_s.to_ascii_lowercase();
                    let a_low = attr_s.to_ascii_lowercase();
                    state
                        .entity_attributes
                        .entry(s_low.clone())
                        .or_default()
                        .push(a_low.clone());
                    state.agent_states.insert(s_low, a_low);
                }
                continue;
            }
            EpisodeActionRole::NegateLocation => {
                if let Some((loc_cid, _)) = location {
                    let loc_low = ep
                        .roles
                        .location_surface
                        .as_deref()
                        .map(str::to_ascii_lowercase);
                    for &agent_cid in &all_agents {
                        state
                            .excluded_locations
                            .entry(agent_cid)
                            .or_default()
                            .insert(loc_cid);
                        if let Some(ref ll) = loc_low {
                            state
                                .excluded_location_surfaces
                                .entry(agent_cid)
                                .or_default()
                                .insert(ll.clone());
                        }
                        if state
                            .entity_locations
                            .get(&agent_cid)
                            .is_some_and(|&(cur_loc, _, _)| cur_loc == loc_cid)
                        {
                            state.entity_locations.remove(&agent_cid);
                            state.entity_location_surfaces.remove(&agent_cid);
                        }
                        if let Some(disj) = state.disjunctive_locations.get_mut(&agent_cid) {
                            disj.retain(|(c, s)| {
                                *c != loc_cid
                                    && loc_low
                                        .as_deref()
                                        .is_none_or(|ll| !s.as_deref().is_some_and(|ss| ss.eq_ignore_ascii_case(ll)))
                            });
                        }
                    }
                }
                continue;
            }
            EpisodeActionRole::UncertainLocation => {
                if let (Some((l1_cid, _)), Some(raw_l2)) = (location, ep.roles.alt_location) {
                    let l2_cid = canonical_role_cid(raw_l2);
                    for &agent_cid in &all_agents {
                        state.entity_locations.remove(&agent_cid);
                        state.entity_location_surfaces.remove(&agent_cid);
                        state.excluded_locations.remove(&agent_cid);
                        state.excluded_location_surfaces.remove(&agent_cid);
                        state.disjunctive_locations.insert(
                            agent_cid,
                            vec![
                                (l1_cid, ep.roles.location_surface.clone()),
                                (l2_cid, ep.roles.alt_location_surface.clone()),
                            ],
                        );
                    }
                }
                continue;
            }
            EpisodeActionRole::Transfer => {
                let rec_cid_opt = ep.roles.recipient.map(&canonical_role_cid);
                if let (Some(rec_cid), Some(ref rec_surf)) = (rec_cid_opt, &ep.roles.recipient_surface) {
                    state.agent_surfaces.insert(rec_cid, rec_surf.clone());
                    state
                        .surface_to_entity
                        .insert(rec_surf.to_ascii_lowercase(), rec_cid);
                }
                let a_surf = ep
                    .roles
                    .agent_surface
                    .clone()
                    .or_else(|| agent.map(|(c, _)| memory.label_for(c, lang)))
                    .unwrap_or_default();
                let o_surf = ep
                    .roles
                    .object_surface
                    .clone()
                    .or_else(|| object.map(|(c, _)| memory.label_for(c, lang)))
                    .unwrap_or_default();
                let r_surf = ep
                    .roles
                    .recipient_surface
                    .clone()
                    .or_else(|| rec_cid_opt.map(|c| memory.label_for(c, lang)))
                    .unwrap_or_default();
                if !a_surf.is_empty() && !o_surf.is_empty() && !r_surf.is_empty() {
                    state.transfers.push(TransferEvent {
                        agent: agent.map(|(c, _)| c),
                        agent_surface: a_surf,
                        object: object.map(|(c, _)| c),
                        object_surface: o_surf.clone(),
                        recipient: rec_cid_opt,
                        recipient_surface: r_surf,
                        epoch: ep.origin_epoch,
                    });
                }
                if let (Some((obj_cid, _)), Some(rec_cid)) = (object, rec_cid_opt) {
                    state.held_by.insert(obj_cid, rec_cid);
                    state.last_carrier.insert(obj_cid, rec_cid);
                    state.object_surfaces.insert(obj_cid, o_surf);
                    if let Some(&(rec_loc, _, rec_w)) = state.entity_locations.get(&rec_cid) {
                        let lsurf = state.entity_location_surfaces.get(&rec_cid).cloned();
                        record_entity_location(
                            &mut state,
                            obj_cid,
                            rec_loc,
                            ep.origin_epoch,
                            rec_w,
                            lsurf,
                        );
                    }
                }
                continue;
            }
            EpisodeActionRole::Neutral
            | EpisodeActionRole::Move
            | EpisodeActionRole::Acquire
            | EpisodeActionRole::Release => {}
        }

        // Skip episodes with neither a Location nor an (Agent, Object) interaction (e.g. questions).
        if location.is_none() && !(agent.is_some() && object.is_some()) {
            continue;
        }

        let role = match ep.roles.action_role {
            EpisodeActionRole::Acquire => ActionRole::Acquire,
            EpisodeActionRole::Release => ActionRole::Release,
            EpisodeActionRole::Move => ActionRole::Neutral,
            _ => classify_episode_action_role_in_lang(memory, lang, ep),
        };

        // 1. Agent(s) movement to a Location carries all currently held objects along.
        if let Some((loc_cid, loc_w)) = location {
            for &agent_cid in &all_agents {
                state.excluded_locations.remove(&agent_cid);
                state.excluded_location_surfaces.remove(&agent_cid);
                state.disjunctive_locations.remove(&agent_cid);
                record_entity_location(
                    &mut state,
                    agent_cid,
                    loc_cid,
                    ep.origin_epoch,
                    loc_w,
                    ep.roles.location_surface.clone(),
                );
                if let Some(a_surf) = state.agent_surfaces.get(&agent_cid).cloned() {
                    let a_low = a_surf.to_ascii_lowercase();
                    if let Some(st) = state.agent_states.get(&a_low).cloned() {
                        let l_low = ep
                            .roles
                            .location_surface
                            .clone()
                            .unwrap_or_else(|| memory.label_for(loc_cid, lang))
                            .to_ascii_lowercase();
                        state.last_move_reason.insert((a_low, l_low.clone()), st.clone());
                        state.state_to_destination.insert(st, l_low);
                    }
                }
                let carried: Vec<ConceptId> = state
                    .held_by
                    .iter()
                    .filter_map(|(&obj, &holder)| (holder == agent_cid).then_some(obj))
                    .collect();
                for obj_cid in carried {
                    record_entity_location(
                        &mut state,
                        obj_cid,
                        loc_cid,
                        ep.origin_epoch,
                        loc_w,
                        ep.roles.location_surface.clone(),
                    );
                }
            }
        }

        // 2. Agent-Object interaction (Acquire vs Release).
        if let (Some((agent_cid, _)), Some((obj_cid, _))) = (agent, object) {
            state.last_carrier.insert(obj_cid, agent_cid);
            if role == ActionRole::Release {
                // Freeze object at agent's current location and detach from carrier.
                if let Some(&(agent_loc, _, agent_w)) = state.entity_locations.get(&agent_cid) {
                    let lsurf = state.entity_location_surfaces.get(&agent_cid).cloned();
                    record_entity_location(
                        &mut state,
                        obj_cid,
                        agent_loc,
                        ep.origin_epoch,
                        agent_w,
                        lsurf,
                    );
                } else if let Some((loc_cid, loc_w)) = location {
                    record_entity_location(
                        &mut state,
                        obj_cid,
                        loc_cid,
                        ep.origin_epoch,
                        loc_w,
                        ep.roles.location_surface.clone(),
                    );
                }
                state.held_by.remove(&obj_cid);
            } else {
                // Acquire / carry: attach object to agent and inherit agent's current location.
                state.held_by.insert(obj_cid, agent_cid);
                if let Some(a_surf) = state.agent_surfaces.get(&agent_cid).cloned() {
                    let a_low = a_surf.to_ascii_lowercase();
                    if let Some(st) = state.agent_states.get(&a_low).cloned() {
                        let o_low = ep
                            .roles
                            .object_surface
                            .clone()
                            .or_else(|| state.object_surfaces.get(&obj_cid).cloned())
                            .unwrap_or_else(|| memory.label_for(obj_cid, lang))
                            .to_ascii_lowercase();
                        state.last_acquire_reason.insert((a_low, o_low), st);
                    }
                }
                if let Some(&(agent_loc, _, agent_w)) = state.entity_locations.get(&agent_cid) {
                    let lsurf = state.entity_location_surfaces.get(&agent_cid).cloned();
                    record_entity_location(
                        &mut state,
                        obj_cid,
                        agent_loc,
                        ep.origin_epoch,
                        agent_w,
                        lsurf,
                    );
                } else if let Some((loc_cid, loc_w)) = location {
                    record_entity_location(
                        &mut state,
                        obj_cid,
                        loc_cid,
                        ep.origin_epoch,
                        loc_w,
                        ep.roles.location_surface.clone(),
                    );
                }
            }
        } else if let (None, Some((obj_cid, _)), Some((loc_cid, loc_w))) = (agent, object, location)
        {
            // Direct object-at-location observation without an agent.
            record_entity_location(
                &mut state,
                obj_cid,
                loc_cid,
                ep.origin_epoch,
                loc_w,
                ep.roles.location_surface.clone(),
            );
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

/// First-order variable relational schema shape (`M43`, AMIE+-style Horn-clause induction).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RelationalSchemaKind {
    /// `?X --[rel1]--> ?Y  ∧  ?Y --[rel2]--> ?Z  ⇒  ?X --[head]--> ?Z`
    Chain2Hop {
        rel1: SemanticRelationKind,
        rel2: SemanticRelationKind,
        head: SemanticRelationKind,
    },
    /// `?X --[rel]--> ?Y  ⇒  ?Y --[rel]--> ?X`
    Symmetric { rel: SemanticRelationKind },
}

/// Induced variable relational schema rule with PCA confidence & support (`M43`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationalSchemaRule {
    pub kind: RelationalSchemaKind,
    pub support: usize,
    pub body_matches: usize,
    pub confidence: f32,
    pub formula: String,
}

/// Concrete unseen triple predicted by applying an induced [`RelationalSchemaRule`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchemaPrediction {
    pub subject: ConceptId,
    pub relation: SemanticRelationKind,
    pub target: ConceptId,
    pub confidence: f32,
    pub via_intermediate: Option<ConceptId>,
    pub rule_formula: String,
}

/// Outcome of a `do(mediator = absent)` causal counterfactual intervention (`M43`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CounterfactualResult {
    pub baseline_verdict: HypothesisVerdict,
    pub intervened_verdict: HypothesisVerdict,
    pub mediator: ConceptId,
    pub necessary_mediator: bool,
    pub explanation: String,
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

/// Typed classification of a System 2 [`CognitiveGoal`] (`M43`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GoalKind {
    #[default]
    TopLevel,
    Subgoal,
    EpistemicGap {
        target: ConceptId,
        surface: String,
    },
    ToolAction {
        program: String,
        args: Vec<String>,
    },
}

/// One hierarchical goal on System 2's persistent [`S2GoalStack`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CognitiveGoal {
    pub id: u64,
    pub parent_id: Option<u64>,
    pub description: String,
    pub target_concept: Option<ConceptId>,
    pub status: GoalStatus,
    #[serde(default)]
    pub kind: GoalKind,
}

/// Result of autonomously resolving an `AskQuestion` / `EpistemicGap` via local corpus or
/// dictionary lookup (`M43`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutonomousGapResolution {
    pub resolved: bool,
    pub target: ConceptId,
    pub surface: String,
    pub learned_relation: Option<(SemanticRelationKind, ConceptId, String)>,
    pub source_snippet: Option<String>,
    pub completed_goal_id: Option<u64>,
}

/// `true` when `cid` exists but nothing yet says what it is.
pub(crate) fn is_ungrounded(memory: &AssociativeMemory, cid: ConceptId) -> bool {
    memory.concept(cid).is_some_and(|n| {
        // `induce_concept` fills in "Induced <category> concept for ..." without knowing more.
        let defined = n.definition.as_deref().is_some_and(|d| !d.starts_with("Induced "));
        n.provisional
            || n.category == SemanticCategory::Unknown
            || (!defined && memory.all_relations_for(cid).is_empty())
    })
}

/// Bound on open epistemic gaps, so silent thinking cannot flood the goal stack.
const MAX_OPEN_GAPS: usize = 16;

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
            kind: GoalKind::TopLevel,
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
            kind: GoalKind::Subgoal,
        });
        id
    }

    /// Pushes a typed subgoal under an explicit `parent_id` (`M43`).
    pub fn push_typed_subgoal(
        &mut self,
        parent_id: Option<u64>,
        description: impl Into<String>,
        target: Option<ConceptId>,
        kind: GoalKind,
    ) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.stack.push(CognitiveGoal {
            id,
            parent_id,
            description: description.into(),
            target_concept: target,
            status: GoalStatus::Active,
            kind,
        });
        id
    }

    /// Decomposes a high-level goal into `>= 3` concrete ordered subgoals (grounding/epistemic-gap
    /// lookup, relational/causal tracing, hypothesis/tool verification, and synthesis) pushed onto
    /// the stack with `parent_id` pointing to the root goal (`M43`).
    ///
    /// Returns `(root_goal_id, subgoal_ids)` where subgoals are pushed in reverse execution order
    /// so `active_goal()` pops the first subgoal to execute next.
    pub fn decompose_goal(
        &mut self,
        goal_text: &str,
        memory: &AssociativeMemory,
        lang: &LanguageTag,
    ) -> (u64, Vec<u64>) {
        let root_id = self.push_goal(goal_text, None);
        let tokens = tokenize_words(goal_text);

        let mut grounded_concepts: Vec<(ConceptId, String)> = Vec::new();
        let mut gap_concepts: Vec<(ConceptId, String)> = Vec::new();
        let mut unknown_terms: Vec<String> = Vec::new();

        for tok in &tokens {
            if tok.len() < 3
                || matches!(
                    tok.as_str(),
                    "the"
                        | "and"
                        | "for"
                        | "with"
                        | "from"
                        | "that"
                        | "this"
                        | "how"
                        | "what"
                        | "why"
                        | "where"
                        | "when"
                        | "investigate"
                        | "explain"
                        | "verify"
                        | "check"
                        | "connect"
                        | "connects"
                        | "resolve"
                        | "understand"
                        | "learn"
                        | "about"
                        | "into"
                        | "then"
                        | "concept"
                        | "unknown"
                        | "system"
                        | "status"
                        | "using"
                        | "via"
                )
            {
                continue;
            }
            let cands = memory.resolve_lexeme(lang, tok);
            if let Some(&(raw_cid, _)) = cands.first() {
                let cid = memory.canonical_id(raw_cid);
                if is_ungrounded(memory, cid) {
                    if !gap_concepts.iter().any(|(c, _)| *c == cid) {
                        gap_concepts.push((cid, tok.clone()));
                    }
                } else if !grounded_concepts.iter().any(|(c, _)| *c == cid) {
                    grounded_concepts.push((cid, tok.clone()));
                }
            } else if !unknown_terms.contains(tok) {
                unknown_terms.push(tok.clone());
            }
        }

        // Build ordered execution steps (Step 1 executes first).
        let mut planned: Vec<(String, Option<ConceptId>, GoalKind)> = Vec::new();

        // Step 1: Ground epistemic gaps (provisional/ungrounded concepts or unknown terms).
        if let Some((cid, surf)) = gap_concepts.first() {
            planned.push((
                format!("resolve epistemic gap for '{surf}' via local dictionary/corpus"),
                Some(*cid),
                GoalKind::EpistemicGap {
                    target: *cid,
                    surface: surf.clone(),
                },
            ));
        } else if let Some(term) = unknown_terms.first() {
            planned.push((
                format!("lookup unknown term '{term}' in local corpus/dictionary"),
                None,
                GoalKind::Subgoal,
            ));
        } else if let Some((cid, surf)) = grounded_concepts.first() {
            planned.push((
                format!("retrieve grounded definition & hypernyms for '{surf}'"),
                Some(*cid),
                GoalKind::Subgoal,
            ));
        } else {
            planned.push((
                "ground key concepts from goal prompt".to_string(),
                None,
                GoalKind::Subgoal,
            ));
        }

        // Step 2: Trace multi-hop relational / causal paths or induce schemas.
        if grounded_concepts.len() >= 2 {
            let (c1, s1) = &grounded_concepts[0];
            let (_, s2) = &grounded_concepts[1];
            planned.push((
                format!("trace multi-hop relational/causal chain between '{s1}' and '{s2}'"),
                Some(*c1),
                GoalKind::Subgoal,
            ));
        } else if let Some((cid, surf)) = grounded_concepts.first() {
            planned.push((
                format!("induce relational schemas & neighbors around '{surf}'"),
                Some(*cid),
                GoalKind::Subgoal,
            ));
        } else {
            planned.push((
                "trace relational & causal paths over active concepts".to_string(),
                None,
                GoalKind::Subgoal,
            ));
        }

        // Step 3: Verification (sandboxed tool check if requested, otherwise counterfactual test).
        let low = goal_text.to_ascii_lowercase();
        if low.contains("verify") || low.contains("status") || low.contains("system") {
            planned.push((
                "verify environment state via allowlisted sandboxed tool".to_string(),
                None,
                GoalKind::ToolAction {
                    program: "uname".to_string(),
                    args: vec!["-s".to_string()],
                },
            ));
        } else {
            planned.push((
                "test causal/counterfactual hypothesis consistency".to_string(),
                grounded_concepts.first().map(|(c, _)| *c),
                GoalKind::Subgoal,
            ));
        }

        // Step 4: Synthesize grounded conclusion and close parent goal.
        planned.push((
            format!("synthesize grounded answer for '{goal_text}'"),
            grounded_concepts.first().map(|(c, _)| *c),
            GoalKind::Subgoal,
        ));

        // Push in reverse so Step 1 is at the top of the stack (`active_goal()`).
        let mut subgoal_ids = Vec::with_capacity(planned.len());
        for (desc, target, kind) in planned.into_iter().rev() {
            let sid = self.push_typed_subgoal(Some(root_id), desc, target, kind);
            subgoal_ids.push(sid);
        }
        subgoal_ids.reverse();
        (root_id, subgoal_ids)
    }

    /// Autonomously resolves an `AskQuestion` / `EpistemicGap` for `(target, surface)` by
    /// querying local memory/dictionary definitions and local corpus passages (`M43`).
    ///
    /// When a grounded relation (`Hypernym`, `Causes`, `UsedFor`, `LocatedIn`, `PartOf`) is
    /// extracted, it is learned into `memory`, any provisional target concept is promoted, and
    /// any matching active `EpistemicGap` subgoal on the stack is marked `Completed`.
    pub fn resolve_epistemic_gap_locally(
        &mut self,
        memory: &mut AssociativeMemory,
        target: ConceptId,
        surface: &str,
        lang: &LanguageTag,
        local_corpus: &[&str],
        epoch: u64,
    ) -> AutonomousGapResolution {
        let canon_target = memory.canonical_id(target);
        let surf_low = surface.trim().to_ascii_lowercase();

        let mut learned: Option<(SemanticRelationKind, ConceptId, String)> = None;
        let mut matched_snippet: Option<String> = None;

        // 1. Check local dictionary/memory first: does another grounded sense of `surface`
        //    already carry a Hypernym or definition?
        for (cand_raw, _) in memory.resolve_lexeme(lang, &surf_low) {
            let cand = memory.canonical_id(cand_raw);
            if cand == canon_target || memory.is_quarantined(cand) {
                continue;
            }
            let cand_info = memory.concept(cand).and_then(|cnode| {
                (!cnode.provisional && cnode.category != SemanticCategory::Unknown)
                    .then(|| cnode.definition.clone())
            });
            if let Some(def_clone) = cand_info {
                if let Some(rel) = memory
                    .all_relations_for(cand)
                    .into_iter()
                    .find(|r| {
                        memory.canonical_id(r.subject) == cand
                            && r.relation == SemanticRelationKind::Hypernym
                    })
                {
                    let obj = memory.canonical_id(rel.target);
                    let obj_lbl = memory.label_for(obj, lang);
                    memory.learn_relation_with_source(
                        canon_target,
                        SemanticRelationKind::Hypernym,
                        obj,
                        0.86,
                        epoch,
                        RelationSource::Corpus,
                    );
                    learned = Some((SemanticRelationKind::Hypernym, obj, obj_lbl));
                    matched_snippet = def_clone;
                    break;
                }
            }
        }

        // 2. Scan local corpus passages for definitional or typed relational statements about `surface`.
        if learned.is_none() && !surf_low.is_empty() {
            let patterns: &[(&str, SemanticRelationKind)] = &[
                (" is a ", SemanticRelationKind::Hypernym),
                (" is an ", SemanticRelationKind::Hypernym),
                (" causes ", SemanticRelationKind::Causes),
                (" is used for ", SemanticRelationKind::UsedFor),
                (" is located in ", SemanticRelationKind::LocatedIn),
                (" is part of ", SemanticRelationKind::PartOf),
                (" é um ", SemanticRelationKind::Hypernym),
                (" é uma ", SemanticRelationKind::Hypernym),
                (" causa ", SemanticRelationKind::Causes),
            ];
            'outer: for &passage in local_corpus {
                for sentence in passage.split(['.', '!', '?', '\n']) {
                    let s_trim = sentence.trim();
                    if s_trim.is_empty() {
                        continue;
                    }
                    let s_low = s_trim.to_ascii_lowercase();
                    if !s_low.contains(&surf_low) {
                        continue;
                    }
                    for &(pat, rel_kind) in patterns {
                        let needle = format!("{surf_low}{pat}");
                        if let Some(pos) = s_low.find(&needle) {
                            let rhs = &s_low[(pos + needle.len())..];
                            let rhs_tokens = tokenize_words(rhs);
                            for tok in rhs_tokens.iter().take(4) {
                                if matches!(
                                    tok.as_str(),
                                    "the" | "a" | "an" | "very" | "type" | "kind" | "of" | "green" | "small" | "large"
                                ) {
                                    continue;
                                }
                                if let Some(&(obj_raw, _)) = memory.resolve_lexeme(lang, tok).first()
                                {
                                    let obj = memory.canonical_id(obj_raw);
                                    if obj != canon_target && !memory.is_quarantined(obj) {
                                        memory.learn_relation_with_source(
                                            canon_target,
                                            rel_kind,
                                            obj,
                                            0.88,
                                            epoch,
                                            RelationSource::Corpus,
                                        );
                                        if rel_kind == SemanticRelationKind::Hypernym {
                                            memory.promote_from_quarantine(canon_target);
                                        }
                                        learned = Some((rel_kind, obj, tok.clone()));
                                        matched_snippet = Some(s_trim.to_string());
                                        break 'outer;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut completed_goal_id = None;
        if learned.is_some() {
            if let Some(pos) = self.stack.iter().rposition(|g| match &g.kind {
                GoalKind::EpistemicGap { target: t, surface: s } => {
                    *t == canon_target || s.eq_ignore_ascii_case(&surf_low)
                }
                _ => g.target_concept == Some(canon_target),
            }) {
                let mut g = self.stack.remove(pos);
                g.status = GoalStatus::Completed;
                completed_goal_id = Some(g.id);
                self.history.push(g);
            }
        }

        AutonomousGapResolution {
            resolved: learned.is_some(),
            target: canon_target,
            surface: surface.to_string(),
            learned_relation: learned,
            source_snippet: matched_snippet,
            completed_goal_id,
        }
    }

    /// Records a gap found while thinking (`M114`) below the active goal, so it never preempts the
    /// current task. Ignored when already open or when `MAX_OPEN_GAPS` are.
    pub fn note_epistemic_gap(&mut self, target: ConceptId, surface: &str) {
        let open = self.open_gaps();
        if open.len() >= MAX_OPEN_GAPS || open.iter().any(|(t, _)| *t == target) {
            return;
        }
        let surface = surface.to_string();
        self.push_typed_subgoal(
            None,
            format!("learn what '{surface}' relates to"),
            Some(target),
            GoalKind::EpistemicGap { target, surface },
        );
        self.stack.rotate_right(1);
    }

    /// Open epistemic gaps as `(concept, surface)`.
    pub fn open_gaps(&self) -> Vec<(ConceptId, String)> {
        self.stack
            .iter()
            .filter_map(|g| match &g.kind {
                GoalKind::EpistemicGap { target, surface } => Some((*target, surface.clone())),
                _ => None,
            })
            .collect()
    }

    /// Completes every open gap about `target`.
    pub fn close_epistemic_gap(&mut self, target: ConceptId) {
        let is_gap = |g: &CognitiveGoal| {
            matches!(&g.kind, GoalKind::EpistemicGap { target: t, .. } if *t == target)
        };
        let (closed, open) = std::mem::take(&mut self.stack).into_iter().partition(is_gap);
        self.stack = open;
        let closed: Vec<CognitiveGoal> = closed;
        self.history.extend(closed.into_iter().map(|g| CognitiveGoal {
            status: GoalStatus::Completed,
            ..g
        }));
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
            if rel.source == RelationSource::ThoughtHypothesis {
                continue;
            }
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

    /// Induces first-order variable relational Horn-clause schemas over `AssociativeMemory` (`M43`):
    /// - 2-hop chains: `?X --[rel1]--> ?Y  ∧  ?Y --[rel2]--> ?Z  ⇒  ?X --[head]--> ?Z`
    /// - 1-hop symmetries: `?X --[rel]--> ?Y  ⇒  ?Y --[rel]--> ?X`
    ///
    /// Uses Partial Completeness Assumption (PCA) confidence (`support / pca_matches`) so
    /// incomplete open-world graphs still discover accurate compositional laws.
    pub fn induce_relational_schemas(
        memory: &AssociativeMemory,
        min_support: usize,
        min_confidence: f32,
    ) -> Vec<RelationalSchemaRule> {
        let min_sup = min_support.max(2);
        let min_conf = min_confidence.clamp(0.05, 1.0);

        let mut outgoing: HashMap<ConceptId, Vec<(SemanticRelationKind, ConceptId)>> =
            HashMap::new();
        let mut direct_set: HashSet<(ConceptId, SemanticRelationKind, ConceptId)> = HashSet::new();
        let mut has_head_out: HashSet<(ConceptId, SemanticRelationKind)> = HashSet::new();
        let mut all_rels: Vec<(ConceptId, SemanticRelationKind, ConceptId)> = Vec::new();

        for rel in memory.relations() {
            // Rules are mined from real evidence only, never from earlier thoughts (`R-075`).
            if rel.weight < 0.25 || rel.source == RelationSource::ThoughtHypothesis {
                continue;
            }
            let s = memory.canonical_id(rel.subject);
            let o = memory.canonical_id(rel.target);
            if s == o || memory.is_quarantined(s) || memory.is_quarantined(o) {
                continue;
            }
            if direct_set.insert((s, rel.relation, o)) {
                outgoing.entry(s).or_default().push((rel.relation, o));
                has_head_out.insert((s, rel.relation));
                all_rels.push((s, rel.relation, o));
            }
        }

        // 1. Mine 2-hop compositional chains `(rel1, rel2) -> head`.
        let mut chain_pairs: HashMap<(SemanticRelationKind, SemanticRelationKind), HashSet<(ConceptId, ConceptId)>> =
            HashMap::new();
        for &(x, rel1, y) in &all_rels {
            if let Some(y_edges) = outgoing.get(&y) {
                for &(rel2, z) in y_edges {
                    if z == x || z == y {
                        continue;
                    }
                    chain_pairs.entry((rel1, rel2)).or_default().insert((x, z));
                }
            }
        }

        let mut rules: Vec<RelationalSchemaRule> = Vec::new();
        let candidate_heads = [
            SemanticRelationKind::Hypernym,
            SemanticRelationKind::PartOf,
            SemanticRelationKind::LocatedIn,
            SemanticRelationKind::Causes,
            SemanticRelationKind::DependsOn,
            SemanticRelationKind::UsedFor,
            SemanticRelationKind::HasProperty,
            SemanticRelationKind::Similar,
            SemanticRelationKind::Antonym,
        ];

        for ((rel1, rel2), xz_pairs) in &chain_pairs {
            if xz_pairs.len() < min_sup {
                continue;
            }
            for &head in &candidate_heads {
                // Avoid trivial noisy antonym chains unless strongly supported.
                if head == SemanticRelationKind::Antonym
                    && (*rel1 != SemanticRelationKind::Antonym
                        && *rel2 != SemanticRelationKind::Antonym)
                {
                    continue;
                }
                let mut support = 0usize;
                let mut pca_denom = 0usize;
                for &(x, z) in xz_pairs {
                    if direct_set.contains(&(x, head, z)) {
                        support += 1;
                        pca_denom += 1;
                    } else if has_head_out.contains(&(x, head)) {
                        pca_denom += 1;
                    }
                }
                if support < min_sup || pca_denom == 0 {
                    continue;
                }
                let confidence = support as f32 / pca_denom as f32;
                if confidence >= min_conf {
                    rules.push(RelationalSchemaRule {
                        kind: RelationalSchemaKind::Chain2Hop {
                            rel1: *rel1,
                            rel2: *rel2,
                            head,
                        },
                        support,
                        body_matches: pca_denom,
                        confidence,
                        formula: format!(
                            "?X --[{rel1:?}]--> ?Y & ?Y --[{rel2:?}]--> ?Z => ?X --[{head:?}]--> ?Z"
                        ),
                    });
                }
            }
        }

        // 2. Mine 1-hop symmetric schemas `?X --[rel]--> ?Y => ?Y --[rel]--> ?X`.
        let mut rel_counts: HashMap<SemanticRelationKind, (usize, usize)> = HashMap::new();
        for &(x, rel, y) in &all_rels {
            let entry = rel_counts.entry(rel).or_insert((0, 0));
            entry.1 += 1;
            if direct_set.contains(&(y, rel, x)) {
                entry.0 += 1;
            }
        }
        for (rel, (sym_hits, total)) in rel_counts {
            if sym_hits >= min_sup && total > 0 {
                let confidence = sym_hits as f32 / total as f32;
                if confidence >= min_conf {
                    rules.push(RelationalSchemaRule {
                        kind: RelationalSchemaKind::Symmetric { rel },
                        support: sym_hits,
                        body_matches: total,
                        confidence,
                        formula: format!("?X --[{rel:?}]--> ?Y => ?Y --[{rel:?}]--> ?X"),
                    });
                }
            }
        }

        rules.sort_by(|a, b| {
            let sa = a.confidence * (1.0 + a.support as f32).ln();
            let sb = b.confidence * (1.0 + b.support as f32).ln();
            sb.total_cmp(&sa)
        });
        rules
    }

    /// MDL-gated relational predicate invention (`M125-6`).
    ///
    /// Mines real-evidence confirmed edges (never `ThoughtHypothesis`, never quarantined,
    /// excluding internal `DependsOn`/`Holonym` bookkeeping edges from nameless abstraction concepts)
    /// across three passes:
    /// 1. Recurring 2-hop chains (`Chain2Hop { rel1, rel2 }`) with `ΔMDL = occ - 2 > 0`,
    ///    `distinct_subjects >= 3`, and `distinct_intermediates >= 2`.
    /// 2. Recurring multi-property bundles (`PropertyBundle { properties }`, `len >= 2`) with
    ///    `ΔMDL = occ * (L - 1) - L > 0` (keeping maximal bundles per supporting subject set).
    /// 3. Higher-order Level-2+ chain composition (`ComposedChain { first, second }`) over
    ///    binary `Chain2Hop` abstractions with `ΔMDL = occ - 2 > 0`, `distinct_subjects >= 3`,
    ///    and `distinct_intermediates >= 2`.
    pub fn invent_relational_abstractions(
        memory: &mut AssociativeMemory,
        epoch: u64,
    ) -> Vec<ConceptProgram> {
        const MAX_RELATIONAL_ABSTRACTIONS: usize = 64;
        const MAX_RELATIONAL_ABSTRACTION_LEVEL: u8 = 4;
        const MAX_OUT_PER_NODE: usize = 64;
        const MAX_PAIRS_PER_PRED: usize = 2048;
        const MAX_NEW_PER_PASS: usize = 8;
        const MAX_PASS3_ROUNDS: usize = 3;

        if memory.relational_programs().len() >= MAX_RELATIONAL_ABSTRACTIONS {
            return Vec::new();
        }

        let nameless_abs_ids: HashSet<ConceptId> = memory
            .relational_programs()
            .into_iter()
            .map(|a| memory.canonical_id(a.concept_id))
            .collect();

        let mut outgoing: HashMap<ConceptId, Vec<(SemanticRelationKind, ConceptId)>> =
            HashMap::new();
        let mut outgoing_weights: HashMap<ConceptId, Vec<(f32, SemanticRelationKind, ConceptId)>> =
            HashMap::new();
        let mut direct_set: HashSet<(ConceptId, SemanticRelationKind, ConceptId)> = HashSet::new();
        let mut all_rels: Vec<(ConceptId, SemanticRelationKind, ConceptId)> = Vec::new();
        let mut entity_props: HashMap<ConceptId, Vec<(SemanticRelationKind, ConceptId)>> =
            HashMap::new();

        for rel in memory.relations() {
            if !rel.is_confirmed()
                || rel.weight < 0.25
                || rel.source == RelationSource::ThoughtHypothesis
            {
                continue;
            }
            let s = memory.canonical_id(rel.subject);
            let o = memory.canonical_id(rel.target);
            if s == o || memory.is_quarantined(s) || memory.is_quarantined(o) {
                continue;
            }
            // Skip internal bookkeeping edges linking minted abstraction concepts to children.
            if matches!(
                rel.relation,
                SemanticRelationKind::DependsOn | SemanticRelationKind::Holonym
            ) && (memory.is_nameless(s)
                || memory
                    .concept_programs()
                    .skill_by_concept_id(s)
                    .is_some()
                || nameless_abs_ids.contains(&s))
            {
                continue;
            }
            if direct_set.insert((s, rel.relation, o)) {
                outgoing_weights
                    .entry(s)
                    .or_default()
                    .push((rel.weight, rel.relation, o));
                all_rels.push((s, rel.relation, o));
                if matches!(
                    rel.relation,
                    SemanticRelationKind::HasProperty
                        | SemanticRelationKind::Hypernym
                        | SemanticRelationKind::UsedFor
                        | SemanticRelationKind::LocatedIn
                        | SemanticRelationKind::PartOf
                        | SemanticRelationKind::Causes
                ) {
                    entity_props.entry(s).or_default().push((rel.relation, o));
                }
            }
        }
        // Bound hub fan-out so live sleep on large dictionaries stays fast.
        for (s, mut edges) in outgoing_weights {
            if edges.len() > MAX_OUT_PER_NODE {
                edges.sort_by(|a, b| b.0.total_cmp(&a.0));
                edges.truncate(MAX_OUT_PER_NODE);
            }
            outgoing.insert(
                s,
                edges.into_iter().map(|(_, r, o)| (r, o)).collect(),
            );
        }

        let mut newly_minted = Vec::new();

        // Pass 1: Recurring 2-hop relational chains.
        type ChainPair = (SemanticRelationKind, SemanticRelationKind);
        type ChainAccum = (
            HashSet<(ConceptId, ConceptId)>,
            HashSet<ConceptId>,
            HashSet<ConceptId>,
        );
        let mut chain_stats: HashMap<ChainPair, ChainAccum> = HashMap::new();
        for &(x, rel1, y) in &all_rels {
            if let Some(y_edges) = outgoing.get(&y) {
                for &(rel2, z) in y_edges {
                    if z == x || z == y {
                        continue;
                    }
                    let entry = chain_stats.entry((rel1, rel2)).or_default();
                    entry.0.insert((x, z));
                    entry.1.insert(x);
                    entry.2.insert(y);
                }
            }
        }
        let mut chain_candidates: Vec<(
            (SemanticRelationKind, SemanticRelationKind),
            usize,
            f32,
        )> = chain_stats
            .into_iter()
            .filter_map(|(pair, (xz, subjects, mids))| {
                let occ = xz.len();
                let delta_mdl = occ as f32 - 2.0;
                if delta_mdl > 0.0 && subjects.len() >= 3 && mids.len() >= 2 {
                    Some((pair, occ, delta_mdl))
                } else {
                    None
                }
            })
            .collect();
        chain_candidates.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| (a.0.0 as u8).cmp(&(b.0.0 as u8)))
                .then_with(|| (a.0.1 as u8).cmp(&(b.0.1 as u8)))
        });

        for ((rel1, rel2), support, mdl_gain) in chain_candidates.into_iter().take(MAX_NEW_PER_PASS) {
            if memory.relational_programs().len() >= MAX_RELATIONAL_ABSTRACTIONS {
                break;
            }
            let motif = RelationalMotif::Chain2Hop { rel1, rel2 };
            if memory
                .relational_programs()
                .iter()
                .any(|a| a.relational_motif.as_ref() == Some(&motif))
            {
                continue;
            }
            if let Ok(cid) = memory.mint_abstraction_concept(&[], None, epoch) {
                let prog = ConceptProgram::from_relational_motif(
                    cid,
                    motif,
                    1,
                    support,
                    mdl_gain,
                    epoch,
                    |rk| ConceptId(0xEE00_0000 + rk as u32),
                );
                if memory.register_relational_program(prog.clone()) {
                    newly_minted.push(prog);
                }
            }
        }

        // Pass 2: Recurring multi-property bundles (maximal per supporting subject set).
        let mut bundle_subjects: HashMap<
            Vec<(SemanticRelationKind, ConceptId)>,
            HashSet<ConceptId>,
        > = HashMap::new();
        for (&subj, props) in &entity_props {
            let mut sorted = props.clone();
            sorted.sort_by_key(|&(r, t)| (r as u8, t.0));
            sorted.dedup();
            if sorted.len() < 2 {
                continue;
            }
            let capped = sorted.len().min(10);
            let slice = &sorted[..capped];
            // Enumerate pairs and triples (bounded combinatorial cost).
            for i in 0..slice.len() {
                for j in (i + 1)..slice.len() {
                    bundle_subjects
                        .entry(vec![slice[i], slice[j]])
                        .or_default()
                        .insert(subj);
                    for k in (j + 1)..slice.len() {
                        bundle_subjects
                            .entry(vec![slice[i], slice[j], slice[k]])
                            .or_default()
                            .insert(subj);
                    }
                }
            }
        }

        type PropertyVec = Vec<(SemanticRelationKind, ConceptId)>;
        type BundleEntry = (PropertyVec, HashSet<ConceptId>, f32);

        let mut raw_bundles: Vec<BundleEntry> = bundle_subjects
            .into_iter()
            .filter_map(|(props, subjs)| {
                let l = props.len();
                let occ = subjs.len();
                let min_occ = if l == 2 { 3 } else { 2 };
                let delta_mdl = (occ * (l - 1)) as f32 - l as f32;
                if occ >= min_occ && delta_mdl > 0.0 {
                    Some((props, subjs, delta_mdl))
                } else {
                    None
                }
            })
            .collect();
        raw_bundles.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.0.len().cmp(&a.0.len()))
                .then_with(|| {
                    a.0.iter()
                        .map(|&(r, c)| (r as u8, c.0))
                        .cmp(b.0.iter().map(|&(r, c)| (r as u8, c.0)))
                })
        });
        raw_bundles.truncate(512);

        let mut maximal_bundles: Vec<BundleEntry> = Vec::new();
        for (props, subjs, mdl_gain) in raw_bundles {
            let subsumed = maximal_bundles.iter().any(|(kept_props, kept_subjs, kept_gain)| {
                kept_props.len() > props.len()
                    && *kept_subjs == subjs
                    && *kept_gain >= mdl_gain
                    && props.iter().all(|p| kept_props.contains(p))
            });
            if !subsumed {
                maximal_bundles.push((props, subjs, mdl_gain));
            }
        }

        for (properties, subjs, mdl_gain) in maximal_bundles.into_iter().take(MAX_NEW_PER_PASS) {
            if memory.relational_programs().len() >= MAX_RELATIONAL_ABSTRACTIONS {
                break;
            }
            let motif = RelationalMotif::PropertyBundle {
                properties: properties.clone(),
            };
            if memory
                .relational_programs()
                .iter()
                .any(|a| a.relational_motif.as_ref() == Some(&motif))
            {
                continue;
            }
            let child_concepts: Vec<ConceptId> = properties.iter().map(|&(_, t)| t).collect();
            if let Ok(cid) = memory.mint_abstraction_concept(&child_concepts, None, epoch) {
                let prog = ConceptProgram::from_relational_motif(
                    cid,
                    motif,
                    1,
                    subjs.len(),
                    mdl_gain,
                    epoch,
                    |rk| ConceptId(0xEE00_0000 + rk as u32),
                );
                if memory.register_relational_program(prog.clone()) {
                    newly_minted.push(prog);
                }
            }
        }

        // Pass 3: Recursive Level-2+ composition over both Chain2Hop and ComposedChain abstractions.
        let mut binary_abs: Vec<(ConceptId, u8, RelationalMotif)> = memory
            .relational_programs()
            .into_iter()
            .filter_map(|a| {
                let motif = a.relational_motif.as_ref()?;
                match motif {
                    RelationalMotif::Chain2Hop { .. } | RelationalMotif::ComposedChain { .. } => {
                        Some((a.concept_id, a.abstraction_level, motif.clone()))
                    }
                    RelationalMotif::PropertyBundle { .. }
                    | RelationalMotif::RoleGraphSchema { .. } => None,
                }
            })
            .collect();
        binary_abs.sort_by_key(|&(_, lvl, _)| lvl);

        if !binary_abs.is_empty()
            && memory.relational_programs().len() < MAX_RELATIONAL_ABSTRACTIONS
        {
            let mut pairs_by_pred: HashMap<ConceptId, Vec<(ConceptId, ConceptId)>> = HashMap::new();
            let mut out_by_pred: HashMap<(ConceptId, ConceptId), Vec<ConceptId>> = HashMap::new();
            // Populate bottom-up (lowest abstraction level first) via DP.
            for (pred_id, _, motif) in &binary_abs {
                let mut seen_xz = HashSet::new();
                match motif {
                    RelationalMotif::Chain2Hop { rel1, rel2 } => {
                        'outer_c2: for &(x, r1, y) in &all_rels {
                            if r1 != *rel1 {
                                continue;
                            }
                            if let Some(y_edges) = outgoing.get(&y) {
                                for &(r2, z) in y_edges {
                                    if r2 != *rel2 || z == x || z == y {
                                        continue;
                                    }
                                    if seen_xz.insert((x, z)) {
                                        pairs_by_pred.entry(*pred_id).or_default().push((x, z));
                                        out_by_pred.entry((*pred_id, x)).or_default().push(z);
                                        if seen_xz.len() >= MAX_PAIRS_PER_PRED {
                                            break 'outer_c2;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    RelationalMotif::ComposedChain {
                        first_predicate,
                        second_predicate,
                    } => {
                        if let Some(p1_pairs) = pairs_by_pred.get(first_predicate).cloned() {
                            'outer_cc: for (x, y) in p1_pairs {
                                if let Some(zs) = out_by_pred.get(&(*second_predicate, y)).cloned() {
                                    for z in zs {
                                        if z == x || z == y {
                                            continue;
                                        }
                                        if seen_xz.insert((x, z)) {
                                            pairs_by_pred.entry(*pred_id).or_default().push((x, z));
                                            out_by_pred.entry((*pred_id, x)).or_default().push(z);
                                            if seen_xz.len() >= MAX_PAIRS_PER_PRED {
                                                break 'outer_cc;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    RelationalMotif::PropertyBundle { .. }
                    | RelationalMotif::RoleGraphSchema { .. } => {}
                }
            }

            let mut pred_levels: Vec<(ConceptId, u8)> = binary_abs
                .iter()
                .filter(|(pid, lvl, _)| {
                    *lvl < MAX_RELATIONAL_ABSTRACTION_LEVEL
                        && pairs_by_pred.get(pid).is_some_and(|v| !v.is_empty())
                })
                .map(|(pid, lvl, _)| (*pid, *lvl))
                .collect();

            type CompCandidate = (
                ConceptId,
                ConceptId,
                u8,
                usize,
                f32,
                Vec<(ConceptId, ConceptId)>,
            );
            for _round in 0..MAX_PASS3_ROUNDS {
                if memory.relational_programs().len() >= MAX_RELATIONAL_ABSTRACTIONS {
                    break;
                }
                let mut comp_candidates: Vec<CompCandidate> = Vec::new();
                for &(p1, lvl1) in &pred_levels {
                    let Some(p1_pairs) = pairs_by_pred.get(&p1) else {
                        continue;
                    };
                    for &(p2, lvl2) in &pred_levels {
                        let next_level = 1 + lvl1.max(lvl2);
                        if next_level > MAX_RELATIONAL_ABSTRACTION_LEVEL {
                            continue;
                        }
                        let motif = RelationalMotif::ComposedChain {
                            first_predicate: p1,
                            second_predicate: p2,
                        };
                        if memory
                            .relational_programs()
                            .iter()
                            .any(|a| a.relational_motif.as_ref() == Some(&motif))
                        {
                            continue;
                        }
                        let mut xz = HashSet::new();
                        let mut subjects = HashSet::new();
                        let mut mids = HashSet::new();
                        let mut pairs = Vec::new();
                        'join: for &(x, y) in p1_pairs {
                            if let Some(zs) = out_by_pred.get(&(p2, y)) {
                                for &z in zs {
                                    if z == x || z == y {
                                        continue;
                                    }
                                    if xz.insert((x, z)) {
                                        subjects.insert(x);
                                        mids.insert(y);
                                        pairs.push((x, z));
                                        if xz.len() >= MAX_PAIRS_PER_PRED {
                                            break 'join;
                                        }
                                    }
                                }
                            }
                        }
                        let occ = xz.len();
                        let delta_mdl = occ as f32 - 2.0;
                        if delta_mdl > 0.0 && subjects.len() >= 3 && mids.len() >= 2 {
                            comp_candidates.push((p1, p2, next_level, occ, delta_mdl, pairs));
                        }
                    }
                }
                comp_candidates.sort_by(|a, b| {
                    b.4.total_cmp(&a.4)
                        .then_with(|| a.0.0.cmp(&b.0.0))
                        .then_with(|| a.1.0.cmp(&b.1.0))
                });

                let mut minted_this_round = 0usize;
                for (first_predicate, second_predicate, level, support, mdl_gain, pairs) in
                    comp_candidates.into_iter().take(MAX_NEW_PER_PASS)
                {
                    if memory.relational_programs().len() >= MAX_RELATIONAL_ABSTRACTIONS {
                        break;
                    }
                    let motif = RelationalMotif::ComposedChain {
                        first_predicate,
                        second_predicate,
                    };
                    if memory
                        .relational_programs()
                        .iter()
                        .any(|a| a.relational_motif.as_ref() == Some(&motif))
                    {
                        continue;
                    }
                    if let Ok(cid) = memory.mint_abstraction_concept(
                        &[first_predicate, second_predicate],
                        None,
                        epoch,
                    ) {
                        let prog = ConceptProgram::from_relational_motif(
                            cid,
                            motif,
                            level,
                            support,
                            mdl_gain,
                            epoch,
                            |rk| ConceptId(0xEE00_0000 + rk as u32),
                        );
                        if memory.register_relational_program(prog.clone()) {
                            for &(x, z) in &pairs {
                                out_by_pred.entry((cid, x)).or_default().push(z);
                            }
                            pairs_by_pred.insert(cid, pairs);
                            if level < MAX_RELATIONAL_ABSTRACTION_LEVEL {
                                pred_levels.push((cid, level));
                            }
                            newly_minted.push(prog);
                            minted_this_round += 1;
                        }
                    }
                }
                if minted_this_round == 0 {
                    break;
                }
            }
        }

        newly_minted
    }

    /// Discovers cross-domain 2-hop structural analogies (`?X --r1--> ?Y --r2--> ?Z` spanning
    /// `>= 2` distinct known semantic categories on `?X`, `pairs >= 2`, `mids >= 2`, `targets >= 2`,
    /// `ΔMDL > 0`) and mints `SemanticCategory::Abstract` concepts deterministically without
    /// reading any `AffectModule` state (`M137`, Gentner 1983 Structure-Mapping).
    pub fn invent_cross_domain_analogies(
        memory: &mut AssociativeMemory,
        epoch: u64,
    ) -> Vec<ConceptProgram> {
        const MAX_RELATIONAL_ABSTRACTIONS: usize = 128;
        const MAX_ANALOGIES_PER_PASS: usize = 8;

        let mut outgoing: HashMap<ConceptId, Vec<(SemanticRelationKind, ConceptId)>> =
            HashMap::new();
        let mut all_rels: Vec<(ConceptId, SemanticRelationKind, ConceptId)> = Vec::new();
        for rel in memory.relations() {
            if !rel.is_confirmed()
                || rel.weight < 0.25
                || rel.source == RelationSource::ThoughtHypothesis
            {
                continue;
            }
            let s = memory.canonical_id(rel.subject);
            let o = memory.canonical_id(rel.target);
            if s == o || memory.is_quarantined(s) || memory.is_quarantined(o) {
                continue;
            }
            if matches!(
                rel.relation,
                SemanticRelationKind::DependsOn | SemanticRelationKind::Holonym
            ) && (memory.is_nameless(s) || memory.is_invented_abstraction(s))
            {
                continue;
            }
            outgoing.entry(s).or_default().push((rel.relation, o));
            all_rels.push((s, rel.relation, o));
        }

        type ChainKey = (SemanticRelationKind, SemanticRelationKind);
        type ChainStats = (
            HashSet<(ConceptId, ConceptId)>,
            HashSet<ConceptId>,
            HashSet<ConceptId>,
            HashSet<u8>,
            Vec<(ConceptId, ConceptId, ConceptId)>,
        );
        let mut stats: HashMap<ChainKey, ChainStats> = HashMap::new();
        for &(x, r1, y) in &all_rels {
            let known_cat_x = memory.concept(x).and_then(|n| {
                if n.category == neuroaxis_core::SemanticCategory::Unknown {
                    None
                } else {
                    Some(n.category as u8)
                }
            });
            if let Some(ys) = outgoing.get(&y) {
                for &(r2, z) in ys {
                    if z == x || z == y {
                        continue;
                    }
                    let entry = stats.entry((r1, r2)).or_default();
                    entry.0.insert((x, z));
                    entry.1.insert(y);
                    entry.2.insert(z);
                    if let Some(cat) = known_cat_x {
                        entry.3.insert(cat);
                    }
                    if entry.4.len() < 32 {
                        entry.4.push((x, y, z));
                    }
                }
            }
        }

        let dim = memory.dim();
        let build_chain_grounding = |mem: &AssociativeMemory,
                                     triples: &[(ConceptId, ConceptId, ConceptId)]|
         -> (Vec<ConceptId>, Option<Vec<f32>>) {
            let mut sorted = triples.to_vec();
            sorted.sort_by_key(|&(x, y, z)| (x.0, y.0, z.0));
            let mut anchors: Vec<ConceptId> = Vec::new();
            let mut delta_acc = vec![0.0f32; dim];
            let mut mid_acc = vec![0.0f32; dim];
            let mut delta_n = 0usize;
            let mut mid_n = 0usize;
            for &(x, y, z) in &sorted {
                for cid in [y, x, z] {
                    if !anchors.contains(&cid) && anchors.len() < 16 {
                        anchors.push(cid);
                    }
                }
                if let (Some(ex), Some(ez)) = (mem.concept_embedding(x), mem.concept_embedding(z)) {
                    if ex.len() == dim && ez.len() == dim {
                        for d in 0..dim {
                            delta_acc[d] += ez[d] - ex[d];
                        }
                        delta_n += 1;
                    }
                }
                if let Some(ey) = mem.concept_embedding(y) {
                    if ey.len() == dim {
                        for d in 0..dim {
                            mid_acc[d] += ey[d];
                        }
                        mid_n += 1;
                    }
                }
            }
            let d_norm = if delta_n > 0 && l2_norm(&delta_acc) > 1e-6 {
                Some(l2_normalize(&delta_acc))
            } else {
                None
            };
            let m_norm = if mid_n > 0 && l2_norm(&mid_acc) > 1e-6 {
                Some(l2_normalize(&mid_acc))
            } else {
                None
            };
            let comp = match (d_norm, m_norm) {
                (Some(dv), Some(mv)) => {
                    let mut blended = vec![0.0f32; dim];
                    for d in 0..dim {
                        blended[d] = 0.7 * dv[d] + 0.3 * mv[d];
                    }
                    (l2_norm(&blended) > 1e-6).then(|| l2_normalize(&blended))
                }
                (Some(dv), None) => Some(dv),
                (None, Some(mv)) => Some(mv),
                (None, None) => None,
            };
            anchors.sort_by_key(|c| c.0);
            (anchors, comp)
        };

        type ChainCand = (ChainKey, usize, f32, Vec<(ConceptId, ConceptId, ConceptId)>);
        let mut candidates: Vec<ChainCand> = stats
            .into_iter()
            .filter_map(|(key, (pairs, mids, targets, cats, triples))| {
                if cats.len() < 2 || pairs.len() < 2 || mids.len() < 2 || targets.len() < 2 {
                    return None;
                }
                let mdl_gain = (cats.len() as f32 * 1.5) + (pairs.len() as f32) - 2.5;
                if mdl_gain > 0.0 {
                    Some((key, pairs.len(), mdl_gain, triples))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| (a.0.0 as u8).cmp(&(b.0.0 as u8)))
                .then_with(|| (a.0.1 as u8).cmp(&(b.0.1 as u8)))
        });

        let mut minted = Vec::new();
        for ((rel1, rel2), support, mdl_gain, triples) in
            candidates.into_iter().take(MAX_ANALOGIES_PER_PASS)
        {
            if memory.relational_programs().len() >= MAX_RELATIONAL_ABSTRACTIONS {
                break;
            }
            let motif = RelationalMotif::Chain2Hop { rel1, rel2 };
            if memory
                .relational_programs()
                .iter()
                .any(|a| a.relational_motif.as_ref() == Some(&motif))
            {
                continue;
            }
            let (anchors, comp_vec) = build_chain_grounding(memory, &triples);
            if let Ok(cid) = memory.mint_abstraction_concept(&anchors, comp_vec.as_deref(), epoch) {
                let prog = ConceptProgram::from_relational_motif(
                    cid,
                    motif,
                    1,
                    support,
                    mdl_gain,
                    epoch,
                    |rk| ConceptId(0xEE00_0000 + rk as u32),
                );
                if memory.register_relational_program(prog.clone()) {
                    minted.push(prog);
                }
            }
        }

        // Cross-domain structural role-graph anti-unification (`M140-4`): distinct non-Unknown
        // categories sharing the same sorted pair of confirmed outgoing relation kinds `(r_a, r_b)`.
        type RolePairStats = (
            HashSet<ConceptId>,
            HashSet<ConceptId>,
            HashSet<ConceptId>,
            HashSet<u8>,
            Vec<(ConceptId, ConceptId)>,
        );
        let mut role_stats: HashMap<(SemanticRelationKind, SemanticRelationKind), RolePairStats> =
            HashMap::new();
        for (&subj, edges) in &outgoing {
            let Some(cat) = memory.concept(subj).and_then(|n| {
                (n.category != SemanticCategory::Unknown).then_some(n.category as u8)
            }) else {
                continue;
            };
            let mut by_rel: HashMap<SemanticRelationKind, Vec<ConceptId>> = HashMap::new();
            for &(rel, tgt) in edges {
                if !matches!(
                    rel,
                    SemanticRelationKind::DependsOn | SemanticRelationKind::Holonym
                ) {
                    by_rel.entry(rel).or_default().push(tgt);
                }
            }
            let mut rel_kinds: Vec<SemanticRelationKind> = by_rel.keys().copied().collect();
            rel_kinds.sort_by_key(|r| *r as u8);
            for i in 0..rel_kinds.len() {
                for j in (i + 1)..rel_kinds.len() {
                    let ra = rel_kinds[i];
                    let rb = rel_kinds[j];
                    let entry = role_stats.entry((ra, rb)).or_default();
                    entry.0.insert(subj);
                    entry.3.insert(cat);
                    if let Some(ts) = by_rel.get(&ra) {
                        for &t in ts {
                            entry.1.insert(t);
                            if entry.4.len() < 32 {
                                entry.4.push((subj, t));
                            }
                        }
                    }
                    if let Some(ts) = by_rel.get(&rb) {
                        for &t in ts {
                            entry.2.insert(t);
                            if entry.4.len() < 32 {
                                entry.4.push((subj, t));
                            }
                        }
                    }
                }
            }
        }
        type RoleCand = (
            (SemanticRelationKind, SemanticRelationKind),
            usize,
            f32,
            Vec<(ConceptId, ConceptId)>,
        );
        let mut role_cands: Vec<RoleCand> =
            role_stats
                .into_iter()
                .filter_map(|(pair, (subjects, ta, tb, cats, edges))| {
                    if cats.len() < 2 || subjects.len() < 2 || ta.len() < 2 || tb.len() < 2 {
                        return None;
                    }
                    let mdl_gain = (cats.len() as f32 * 1.5) + (subjects.len() as f32) - 2.5;
                    (mdl_gain > 0.0).then_some((pair, subjects.len(), mdl_gain, edges))
                })
                .collect();
        role_cands.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| (a.0.0 as u8).cmp(&(b.0.0 as u8)))
                .then_with(|| (a.0.1 as u8).cmp(&(b.0.1 as u8)))
        });
        for ((ra, rb), support, mdl_gain, edges) in role_cands.into_iter().take(4) {
            if memory.relational_programs().len() >= MAX_RELATIONAL_ABSTRACTIONS {
                break;
            }
            let motif = RelationalMotif::RoleGraphSchema {
                relations: vec![ra, rb],
            };
            if memory
                .relational_programs()
                .iter()
                .any(|a| a.relational_motif.as_ref() == Some(&motif))
            {
                continue;
            }
            let mut sorted_edges = edges;
            sorted_edges.sort_by_key(|&(s, t)| (s.0, t.0));
            let mut anchors: Vec<ConceptId> = Vec::new();
            let mut delta_acc = vec![0.0f32; dim];
            let mut delta_n = 0usize;
            for &(s, t) in &sorted_edges {
                for cid in [s, t] {
                    if !anchors.contains(&cid) && anchors.len() < 16 {
                        anchors.push(cid);
                    }
                }
                if let (Some(es), Some(et)) = (memory.concept_embedding(s), memory.concept_embedding(t)) {
                    if es.len() == dim && et.len() == dim {
                        for d in 0..dim {
                            delta_acc[d] += et[d] - es[d];
                        }
                        delta_n += 1;
                    }
                }
            }
            anchors.sort_by_key(|c| c.0);
            let comp_vec = (delta_n > 0 && l2_norm(&delta_acc) > 1e-6)
                .then(|| l2_normalize(&delta_acc));
            if let Ok(cid) = memory.mint_abstraction_concept(&anchors, comp_vec.as_deref(), epoch) {
                let prog = ConceptProgram::from_relational_motif(
                    cid,
                    motif,
                    1,
                    support,
                    mdl_gain,
                    epoch,
                    |rk| ConceptId(0xEE00_0000 + rk as u32),
                );
                if memory.register_relational_program(prog.clone()) {
                    minted.push(prog);
                }
            }
        }
        minted
    }

    /// Induces Invariant-4-safe `SemanticCategory::Abstract` social/epistemic `ConceptProgram`s
    /// via `Stitch`-MDL compression over real `EpistemicEpisode`s gated by `EpistemicProgramHost`
    /// counterfactual twin-episode perturbations (`M148-2`, `R-386`, **zero `AffectModule` reads**).
    pub fn invent_epistemic_abstractions(
        memory: &mut AssociativeMemory,
        self_model: Option<&SelfModel>,
        epoch: u64,
    ) -> Vec<ConceptProgram> {
        let causal_edges: Vec<(ConceptId, SemanticRelationKind, ConceptId)> = memory
            .relations()
            .iter()
            .filter(|r| {
                r.is_confirmed()
                    && r.source != RelationSource::ThoughtHypothesis
                    && matches!(
                        r.relation,
                        SemanticRelationKind::Causes
                            | SemanticRelationKind::ActionTarget
                            | SemanticRelationKind::UsedFor
                    )
            })
            .map(|r| {
                (
                    memory.canonical_id(r.subject),
                    r.relation,
                    memory.canonical_id(r.target),
                )
            })
            .collect();
        let base_episodes = memory
            .epistemic_state()
            .extract_epistemic_episodes(self_model, &causal_edges);
        if base_episodes.len() < 2 {
            return Vec::new();
        }

        let mut all_episodes = Vec::with_capacity(base_episodes.len() * 3);
        let mut twin_pairs = Vec::new();
        let mut next_ep_id = (base_episodes.len() as u64) + 100;
        let mut traces = Vec::new();

        for (idx, ep) in base_episodes.iter().enumerate() {
            all_episodes.push(ep.clone());
            let mut active = ep.active_primitives();
            // Strip raw Clever Hans distractor from trace seeding unless the caller explicitly tests it.
            active.retain(|p| *p != EpistemicPrimitive::AgentExitedRoom);
            if active.len() >= 2 {
                let expr = ConceptExpr::And(
                    active
                        .into_iter()
                        .map(|p| ConceptExpr::RelMatch {
                            predicate: p.concept_id(),
                            args: vec![ConceptExpr::Var(0)],
                        })
                        .collect(),
                );
                traces.push(ProgramTrace {
                    task_id: (idx as u64) + 1,
                    expr,
                    io_samples: vec![(vec![ep.handle()], ConceptValue::Bool(true))],
                    epoch,
                    is_imagination: false,
                });
            }
            for pert in [
                EpistemicPerturbation::ToggleObservability,
                EpistemicPerturbation::ToggleTransparency,
                EpistemicPerturbation::ToggleTestimonyTrust,
            ] {
                let tid = next_ep_id;
                next_ep_id += 1;
                let twin = ep.apply_perturbation(pert, tid);
                all_episodes.push(twin);
                twin_pairs.push(CounterfactualTwinPair {
                    base_id: ep.id,
                    twin_id: tid,
                    perturbation: pert,
                    family_hint: String::new(),
                });
            }
        }
        if traces.len() < 2 {
            return Vec::new();
        }

        let mut host = EpistemicProgramHost::new(all_episodes, twin_pairs);
        for tr in traces {
            let _ = memory.record_wake_program_trace(tr, false);
        }
        let cfg = StitchConfig {
            min_task_support: 2,
            min_mdl_gain: 0.5,
            max_arity: 2,
            max_inventions_per_cycle: 8,
            ..StitchConfig::default()
        };
        let rep = memory.consolidate_concept_programs_stitch(&cfg, Some(&mut host), epoch);
        // Drain any un-admitted epistemic traces so unrelated wake runs stay clean.
        memory
            .concept_programs_mut()
            .wake_traces
            .retain(|tr| {
                !tr.io_samples.iter().any(|(args, _)| {
                    args.iter().any(|v| {
                        matches!(v, ConceptValue::Handle { domain, .. } if domain == "epistemic_ep")
                    })
                })
            });
        rep.admitted_concepts
            .into_iter()
            .filter_map(|cid| memory.concept_programs().get(cid).cloned())
            .collect()
    }

    /// Evaluates all invented relational [`ConceptProgram`]s on `subject` (including unseen entities
    /// added after invention), resolving `ComposedChain` recursively with cycle/depth guards (`M125-6`).
    pub fn infer_relational_abstractions(
        memory: &AssociativeMemory,
        subject: ConceptId,
    ) -> Vec<RelationalDerivation> {
        let s = memory.canonical_id(subject);
        if memory.is_quarantined(s) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for abs in memory.relational_programs() {
            let mut visiting = HashSet::new();
            let matches = Self::eval_relational_abstraction(
                memory,
                abs,
                s,
                0,
                6,
                &mut visiting,
            );
            for (obj, via, conf) in matches {
                out.push(RelationalDerivation {
                    predicate_concept: abs.concept_id,
                    subject: s,
                    object: obj,
                    abstraction_level: abs.abstraction_level,
                    via_intermediates: via,
                    confidence: conf,
                });
            }
        }
        out
    }

    fn eval_relational_abstraction(
        memory: &AssociativeMemory,
        abs: &ConceptProgram,
        subject: ConceptId,
        depth: usize,
        max_depth: usize,
        visiting: &mut HashSet<ConceptId>,
    ) -> Vec<(Option<ConceptId>, Vec<ConceptId>, f32)> {
        if depth >= max_depth || !visiting.insert(abs.concept_id) {
            return Vec::new();
        }
        let mut results = Vec::new();
        let mut seen_targets: HashSet<Option<ConceptId>> = HashSet::new();
        let Some(ref motif) = abs.relational_motif else {
            visiting.remove(&abs.concept_id);
            return results;
        };

        match motif {
            RelationalMotif::Chain2Hop { rel1, rel2 } => {
                for e1 in memory.all_relations_for(subject) {
                    if !e1.is_confirmed()
                        || e1.source == RelationSource::ThoughtHypothesis
                        || e1.weight < 0.25
                        || memory.canonical_id(e1.subject) != subject
                        || e1.relation != *rel1
                    {
                        continue;
                    }
                    let y = memory.canonical_id(e1.target);
                    if y == subject || memory.is_quarantined(y) {
                        continue;
                    }
                    for e2 in memory.all_relations_for(y) {
                        if !e2.is_confirmed()
                            || e2.source == RelationSource::ThoughtHypothesis
                            || e2.weight < 0.25
                            || memory.canonical_id(e2.subject) != y
                            || e2.relation != *rel2
                        {
                            continue;
                        }
                        let z = memory.canonical_id(e2.target);
                        if z == subject || z == y || memory.is_quarantined(z) {
                            continue;
                        }
                        if seen_targets.insert(Some(z)) {
                            let conf = (e1.weight.clamp(0.1, 1.0) * e2.weight.clamp(0.1, 1.0))
                                .clamp(0.0, 1.0);
                            results.push((Some(z), vec![y], conf));
                        }
                    }
                }
            }
            RelationalMotif::PropertyBundle { properties } => {
                if properties.is_empty() {
                    visiting.remove(&abs.concept_id);
                    return results;
                }
                let mut min_weight = 1.0f32;
                let mut all_present = true;
                let rels = memory.all_relations_for(subject);
                for &(rel, target) in properties {
                    let target_c = memory.canonical_id(target);
                    let found = rels.iter().find(|r| {
                        r.is_confirmed()
                            && r.source != RelationSource::ThoughtHypothesis
                            && r.weight >= 0.25
                            && memory.canonical_id(r.subject) == subject
                            && r.relation == rel
                            && memory.canonical_id(r.target) == target_c
                    });
                    if let Some(r) = found {
                        min_weight = min_weight.min(r.weight.clamp(0.1, 1.0));
                    } else {
                        all_present = false;
                        break;
                    }
                }
                if all_present {
                    results.push((None, Vec::new(), min_weight));
                }
            }
            RelationalMotif::ComposedChain {
                first_predicate,
                second_predicate,
            } => {
                if let (Some(first_abs), Some(second_abs)) = (
                    memory.relational_program_by_concept_id(*first_predicate),
                    memory.relational_program_by_concept_id(*second_predicate),
                ) {
                    let first_hits = Self::eval_relational_abstraction(
                        memory,
                        first_abs,
                        subject,
                        depth + 1,
                        max_depth,
                        visiting,
                    );
                    for (mid_opt, via1, conf1) in first_hits {
                        let Some(y) = mid_opt else {
                            continue;
                        };
                        if y == subject || memory.is_quarantined(y) {
                            continue;
                        }
                        let second_hits = Self::eval_relational_abstraction(
                            memory,
                            second_abs,
                            y,
                            depth + 1,
                            max_depth,
                            visiting,
                        );
                        for (z_opt, via2, conf2) in second_hits {
                            let Some(z) = z_opt else {
                                continue;
                            };
                            if z == subject || z == y || memory.is_quarantined(z) {
                                continue;
                            }
                            if seen_targets.insert(Some(z)) {
                                let mut via = via1.clone();
                                via.push(y);
                                via.extend(via2);
                                results.push((Some(z), via, (conf1 * conf2).clamp(0.0, 1.0)));
                            }
                        }
                    }
                }
            }
            RelationalMotif::RoleGraphSchema { relations } => {
                if relations.is_empty() {
                    visiting.remove(&abs.concept_id);
                    return results;
                }
                let rels = memory.all_relations_for(subject);
                let mut min_weight = 1.0f32;
                let mut all_present = true;
                for &rel in relations {
                    let found = rels.iter().find(|r| {
                        r.is_confirmed()
                            && r.source != RelationSource::ThoughtHypothesis
                            && r.weight >= 0.25
                            && memory.canonical_id(r.subject) == subject
                            && r.relation == rel
                    });
                    if let Some(r) = found {
                        min_weight = min_weight.min(r.weight.clamp(0.1, 1.0));
                    } else {
                        all_present = false;
                        break;
                    }
                }
                if all_present {
                    results.push((None, Vec::new(), min_weight));
                }
            }
        }

        visiting.remove(&abs.concept_id);
        results
    }

    /// Relation entailed or suggested by `X --a--> Y --b--> Z`, and whether it is deductively
    /// valid. Part-whole, causal and inherited links often fail to carry over, so those need an
    /// outside oracle (`M114`).
    fn compose_relations(
        a: SemanticRelationKind,
        b: SemanticRelationKind,
    ) -> Option<(SemanticRelationKind, bool)> {
        use SemanticRelationKind as K;
        match (a, b) {
            (K::Hypernym, K::Hypernym) | (K::LocatedIn, K::LocatedIn) => Some((a, true)),
            (K::PartOf, K::PartOf) | (K::Causes, K::Causes) | (K::DependsOn, K::DependsOn) => {
                Some((a, false))
            }
            (K::PartOf, K::LocatedIn) => Some((b, false)),
            (K::Hypernym, K::HasProperty | K::UsedFor | K::DependsOn) => Some((b, false)),
            _ => None,
        }
    }

    /// Conclusions of a thought `chain`, one per composable prefix of two or more hops, as
    /// `(relation, hops, deductively valid)`.
    pub fn conclusions_of_chain(chain: &[RelationTriple]) -> Vec<(SemanticRelationKind, usize, bool)> {
        let Some(&(_, mut kind, mut end)) = chain.first() else {
            return Vec::new();
        };
        let mut valid = true;
        let mut out = Vec::new();
        for (i, &(s, next, t)) in chain.iter().enumerate().skip(1) {
            let Some((head, ok)) = (s == end)
                .then(|| Self::compose_relations(kind, next))
                .flatten()
            else {
                break;
            };
            (kind, end, valid) = (head, t, valid && ok);
            out.push((kind, i + 1, valid));
        }
        out
    }

    /// `true` while every hop of a thought `chain` still leads toward a conclusion.
    pub fn can_conclude(chain: &[RelationTriple]) -> bool {
        use SemanticRelationKind as K;
        match chain {
            [(_, first, _)] => matches!(
                first,
                K::Hypernym | K::LocatedIn | K::PartOf | K::Causes | K::DependsOn
            ),
            _ => Self::conclusions_of_chain(chain).len() + 1 == chain.len(),
        }
    }

    /// Applies induced [`RelationalSchemaRule`]s to predict unseen `(subject, head_rel, ?Z)`
    /// triples with variable bindings (`?Y`) and calibrated rule confidence (`M43`).
    pub fn predict_from_schemas(
        memory: &AssociativeMemory,
        schemas: &[RelationalSchemaRule],
        subject: ConceptId,
        head_rel: Option<SemanticRelationKind>,
        exclude_existing: bool,
    ) -> Vec<SchemaPrediction> {
        let s = memory.canonical_id(subject);
        let mut existing: HashSet<(SemanticRelationKind, ConceptId)> = HashSet::new();
        for rel in memory.all_relations_for(s) {
            if memory.canonical_id(rel.subject) == s && rel.weight >= 0.25 {
                existing.insert((rel.relation, memory.canonical_id(rel.target)));
            }
        }

        let mut best_by_key: HashMap<(SemanticRelationKind, ConceptId), SchemaPrediction> =
            HashMap::new();

        for rule in schemas {
            match rule.kind {
                RelationalSchemaKind::Chain2Hop { rel1, rel2, head } => {
                    if head_rel.is_some_and(|h| h != head) {
                        continue;
                    }
                    for e1 in memory.all_relations_for(s) {
                        if memory.canonical_id(e1.subject) != s
                            || e1.relation != rel1
                            || e1.weight < 0.25
                        {
                            continue;
                        }
                        let y = memory.canonical_id(e1.target);
                        if y == s || memory.is_quarantined(y) {
                            continue;
                        }
                        for e2 in memory.all_relations_for(y) {
                            if memory.canonical_id(e2.subject) != y
                                || e2.relation != rel2
                                || e2.weight < 0.25
                            {
                                continue;
                            }
                            let z = memory.canonical_id(e2.target);
                            if z == s || z == y || memory.is_quarantined(z) {
                                continue;
                            }
                            if exclude_existing && existing.contains(&(head, z)) {
                                continue;
                            }
                            let conf =
                                (rule.confidence * e1.weight.clamp(0.1, 1.0) * e2.weight.clamp(0.1, 1.0))
                                    .clamp(0.0, 1.0);
                            let key = (head, z);
                            if best_by_key
                                .get(&key)
                                .is_none_or(|prev| conf > prev.confidence)
                            {
                                best_by_key.insert(
                                    key,
                                    SchemaPrediction {
                                        subject: s,
                                        relation: head,
                                        target: z,
                                        confidence: conf,
                                        via_intermediate: Some(y),
                                        rule_formula: rule.formula.clone(),
                                    },
                                );
                            }
                        }
                    }
                }
                RelationalSchemaKind::Symmetric { rel } => {
                    if head_rel.is_some_and(|h| h != rel) {
                        continue;
                    }
                    for e in memory.all_relations_for(s) {
                        if memory.canonical_id(e.target) != s
                            || e.relation != rel
                            || e.weight < 0.25
                        {
                            continue;
                        }
                        let other = memory.canonical_id(e.subject);
                        if other == s || memory.is_quarantined(other) {
                            continue;
                        }
                        if exclude_existing && existing.contains(&(rel, other)) {
                            continue;
                        }
                        let conf = (rule.confidence * e.weight.clamp(0.1, 1.0)).clamp(0.0, 1.0);
                        let key = (rel, other);
                        if best_by_key
                            .get(&key)
                            .is_none_or(|prev| conf > prev.confidence)
                        {
                            best_by_key.insert(
                                key,
                                SchemaPrediction {
                                    subject: s,
                                    relation: rel,
                                    target: other,
                                    confidence: conf,
                                    via_intermediate: None,
                                    rule_formula: rule.formula.clone(),
                                },
                            );
                        }
                    }
                }
            }
        }

        let mut preds: Vec<SchemaPrediction> = best_by_key.into_values().collect();
        preds.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        preds
    }

    fn has_antonym_link(memory: &AssociativeMemory, a: ConceptId, b: ConceptId) -> bool {
        let ca = memory.canonical_id(a);
        let cb = memory.canonical_id(b);
        memory.all_relations_for(ca).into_iter().any(|r| {
            r.relation == SemanticRelationKind::Antonym
                && r.weight >= 0.25
                && ((memory.canonical_id(r.subject) == ca && memory.canonical_id(r.target) == cb)
                    || (memory.canonical_id(r.subject) == cb
                        && memory.canonical_id(r.target) == ca))
        })
    }

    /// Evaluates whether a conceptual hypothesis `(subject, relation, object)` is `Supported`,
    /// `Refuted` (via direct/inherited `Antonym`, explicit contradiction, or incompatible
    /// functional target), or `Unknown` in `AssociativeMemory` (`M43`).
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
        let s_lbl = memory.label_for(s, lang);
        let o_lbl = memory.label_for(o, lang);

        // 1. Check direct antonym contradiction (for non-Antonym hypotheses).
        if relation != SemanticRelationKind::Antonym && Self::has_antonym_link(memory, s, o) {
            return HypothesisVerdict::Refuted {
                reason: format!("'{s_lbl}' and '{o_lbl}' are direct antonyms"),
            };
        }

        // 2. Check inherited/functional contradiction:
        //    e.g., `s --[relation]--> alt` where `alt` is an antonym of `o`, OR `s` has a
        //    strong entrenched `Hypernym`/`LocatedIn` target that is mutually exclusive with `o`.
        for rel in memory.all_relations_for(s) {
            if memory.canonical_id(rel.subject) != s || rel.weight < 0.35 {
                continue;
            }
            let alt = memory.canonical_id(rel.target);
            if alt == o {
                continue;
            }
            if rel.relation == relation && Self::has_antonym_link(memory, alt, o) {
                let alt_lbl = memory.label_for(alt, lang);
                return HypothesisVerdict::Refuted {
                    reason: format!(
                        "'{s_lbl}' has {relation:?} '{alt_lbl}', which is an antonym of '{o_lbl}'"
                    ),
                };
            }
            if relation == SemanticRelationKind::HasProperty
                && rel.relation == SemanticRelationKind::HasProperty
                && Self::has_antonym_link(memory, alt, o)
            {
                let alt_lbl = memory.label_for(alt, lang);
                return HypothesisVerdict::Refuted {
                    reason: format!(
                        "'{s_lbl}' has property '{alt_lbl}', contradicting '{o_lbl}'"
                    ),
                };
            }
        }

        // 3. Check if `s` has an explicit contradicted/suppressed edge (`weight <= 0.12`) to `o`.
        let explicitly_suppressed = memory.all_relations_for(s).into_iter().any(|r| {
            memory.canonical_id(r.subject) == s
                && memory.canonical_id(r.target) == o
                && r.relation == relation
                && r.weight <= 0.12
        });
        if explicitly_suppressed {
            return HypothesisVerdict::Refuted {
                reason: format!(
                    "relation '{s_lbl}' --[{relation:?}]--> '{o_lbl}' was previously contradicted"
                ),
            };
        }

        // 4. Check direct or transitive supporting chain (ignoring suppressed/antonym edges).
        if let Some(chain) = Self::infer_transitive_path_excluding(
            memory,
            s,
            o,
            max_hops,
            lang,
            None,
            relation != SemanticRelationKind::Antonym,
        ) {
            if chain.steps.iter().any(|st| st.relation == relation) {
                return HypothesisVerdict::Supported { chain };
            }
        }

        // 5. Check disjoint taxonomic category incompatibility for `Hypernym` hypotheses
        //    (e.g. testing whether an established `LivingBeing` is a `PhysicalObject` or vice versa).
        if relation == SemanticRelationKind::Hypernym {
            if let (Some(sn), Some(on)) = (memory.concept(s), memory.concept(o)) {
                if !sn.provisional
                    && !on.provisional
                    && matches!(
                        (sn.category, on.category),
                        (SemanticCategory::LivingBeing, SemanticCategory::Location)
                            | (SemanticCategory::Location, SemanticCategory::LivingBeing)
                            | (SemanticCategory::Action, SemanticCategory::Location)
                            | (SemanticCategory::Location, SemanticCategory::Action)
                    )
                {
                    return HypothesisVerdict::Refuted {
                        reason: format!(
                            "disjoint ontological categories: '{s_lbl}' ({:?}) vs '{o_lbl}' ({:?})",
                            sn.category, on.category
                        ),
                    };
                }
            }
        }

        HypothesisVerdict::Unknown
    }

    fn infer_transitive_path_excluding(
        memory: &AssociativeMemory,
        from: ConceptId,
        to: ConceptId,
        max_hops: usize,
        lang: &LanguageTag,
        blocked_node: Option<ConceptId>,
        skip_antonym: bool,
    ) -> Option<ReasoningChain> {
        let start = memory.canonical_id(from);
        let goal = memory.canonical_id(to);
        let blocked = blocked_node.map(|b| memory.canonical_id(b));
        if start == goal || max_hops == 0 || blocked == Some(start) || blocked == Some(goal) {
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
                if rel.weight <= 0.12 {
                    continue;
                }
                if skip_antonym && rel.relation == SemanticRelationKind::Antonym {
                    continue;
                }
                let s = memory.canonical_id(rel.subject);
                let o = memory.canonical_id(rel.target);
                if s != cur || memory.is_quarantined(o) || blocked == Some(o) {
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

    /// Evaluates a causal counterfactual intervention `do(mediator = absent)`:
    /// tests whether `(cause, relation, effect)` remains supported when `mediator` is surgically
    /// ablated from the causal graph (`M43`).
    pub fn test_counterfactual_intervention(
        memory: &AssociativeMemory,
        cause: ConceptId,
        mediator: ConceptId,
        effect: ConceptId,
        relation: SemanticRelationKind,
        max_hops: usize,
        lang: &LanguageTag,
    ) -> CounterfactualResult {
        let c = memory.canonical_id(cause);
        let m = memory.canonical_id(mediator);
        let e = memory.canonical_id(effect);
        let c_lbl = memory.label_for(c, lang);
        let m_lbl = memory.label_for(m, lang);
        let e_lbl = memory.label_for(e, lang);

        let baseline_verdict = Self::test_hypothesis(memory, c, relation, e, max_hops, lang);
        let intervened_verdict = match &baseline_verdict {
            HypothesisVerdict::Supported { .. } => {
                if let Some(alt_chain) = Self::infer_transitive_path_excluding(
                    memory,
                    c,
                    e,
                    max_hops,
                    lang,
                    Some(m),
                    relation != SemanticRelationKind::Antonym,
                ) {
                    if alt_chain.steps.iter().any(|st| st.relation == relation) {
                        HypothesisVerdict::Supported { chain: alt_chain }
                    } else {
                        HypothesisVerdict::Refuted {
                            reason: format!(
                                "under do({m_lbl}=absent), no {relation:?} path remains from '{c_lbl}' to '{e_lbl}'"
                            ),
                        }
                    }
                } else {
                    HypothesisVerdict::Refuted {
                        reason: format!(
                            "under do({m_lbl}=absent), causal path '{c_lbl}' -> '{e_lbl}' is severed"
                        ),
                    }
                }
            }
            other => other.clone(),
        };

        let necessary_mediator = matches!(baseline_verdict, HypothesisVerdict::Supported { .. })
            && matches!(intervened_verdict, HypothesisVerdict::Refuted { .. });
        let explanation = if necessary_mediator {
            format!(
                "'{m_lbl}' is a necessary causal mediator: '{c_lbl}' -> '{e_lbl}' holds at baseline but fails under do({m_lbl}=absent)."
            )
        } else if matches!(intervened_verdict, HypothesisVerdict::Supported { .. }) {
            format!(
                "'{m_lbl}' is NOT necessary: an alternate causal path from '{c_lbl}' to '{e_lbl}' survives do({m_lbl}=absent)."
            )
        } else {
            format!(
                "baseline hypothesis '{c_lbl}' --[{relation:?}]--> '{e_lbl}' was not supported."
            )
        };

        CounterfactualResult {
            baseline_verdict,
            intervened_verdict,
            mediator: m,
            necessary_mediator,
            explanation,
        }
    }

    /// Queries direct outgoing relations of `rel_kinds` on `subject`, falling back to
    /// taxonomic inheritance across `Hypernym` ancestors up to `max_hypernym_hops`
    /// (`Collins & Quillian 1969`, `Touretzky 1986` default inheritance, `M49`).
    ///
    /// Returns `(target_cid, relation_kind, effective_weight, via_ancestor_opt)`.
    pub fn query_inherited_relations(
        memory: &AssociativeMemory,
        subject: ConceptId,
        rel_kinds: &[SemanticRelationKind],
        max_hypernym_hops: usize,
    ) -> Vec<(ConceptId, SemanticRelationKind, f32, Option<ConceptId>)> {
        let s = memory.canonical_id(subject);
        let mut direct: Vec<(ConceptId, SemanticRelationKind, f32, Option<ConceptId>)> = Vec::new();
        for rel in memory.all_relations_for(s) {
            if memory.canonical_id(rel.subject) == s
                && rel_kinds.contains(&rel.relation)
                && rel.weight >= 0.20
            {
                let t = memory.canonical_id(rel.target);
                if t != s {
                    direct.push((t, rel.relation, rel.weight, None));
                }
            }
        }
        if !direct.is_empty() {
            direct.sort_by(|a, b| b.2.total_cmp(&a.2));
            return direct;
        }

        // BFS up Hypernym taxonomy (default inheritance with distance attenuation).
        let max_h = max_hypernym_hops.max(1);
        let mut visited: HashSet<ConceptId> = HashSet::new();
        visited.insert(s);
        let mut queue: VecDeque<(ConceptId, usize)> = VecDeque::new();
        queue.push_back((s, 0));

        let mut best_by_target: HashMap<ConceptId, (SemanticRelationKind, f32, ConceptId)> =
            HashMap::new();
        while let Some((cur, depth)) = queue.pop_front() {
            if depth >= max_h {
                continue;
            }
            for rel in memory.all_relations_for(cur) {
                if memory.canonical_id(rel.subject) != cur
                    || rel.relation != SemanticRelationKind::Hypernym
                    || rel.weight < 0.20
                {
                    continue;
                }
                let anc = memory.canonical_id(rel.target);
                if !visited.insert(anc) {
                    continue;
                }
                let next_depth = depth + 1;
                let decay = 0.90_f32.powi(next_depth as i32);
                for arel in memory.all_relations_for(anc) {
                    if memory.canonical_id(arel.subject) == anc
                        && rel_kinds.contains(&arel.relation)
                        && arel.weight >= 0.20
                    {
                        let tgt = memory.canonical_id(arel.target);
                        if tgt == s || tgt == anc {
                            continue;
                        }
                        let eff_w = arel.weight * decay;
                        best_by_target
                            .entry(tgt)
                            .and_modify(|e| {
                                if eff_w > e.1 {
                                    *e = (arel.relation, eff_w, anc);
                                }
                            })
                            .or_insert((arel.relation, eff_w, anc));
                    }
                }
                queue.push_back((anc, next_depth));
            }
        }

        let mut inherited: Vec<(ConceptId, SemanticRelationKind, f32, Option<ConceptId>)> =
            best_by_target
                .into_iter()
                .map(|(tgt, (rk, w, anc))| (tgt, rk, w, Some(anc)))
                .collect();
        inherited.sort_by(|a, b| b.2.total_cmp(&a.2));
        inherited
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

    /// Validates `req` against the allowlist and shell-metacharacter rules without spawning a
    /// subprocess (`M43`).
    pub fn validate(&self, req: &AgentCommandRequest) -> Result<(), String> {
        let prog = req.program.trim();
        if prog.is_empty() || prog.contains('/') || Self::has_forbidden_metachar(prog) {
            return Err("invalid_or_path_program".to_string());
        }
        if !self.policy.allowlist.iter().any(|a| a == prog) {
            return Err(format!("program '{prog}' not in allowlist"));
        }
        for arg in &req.args {
            if Self::has_forbidden_metachar(arg) {
                return Err("forbidden_shell_metacharacter_in_arg".to_string());
            }
        }
        Ok(())
    }

    /// Executes `req` directly via `std::process::Command` (no shell!) iff `req.program` is
    /// in the strict allowlist and neither program nor arguments contain shell metacharacters.
    pub fn execute(&self, req: &AgentCommandRequest) -> AgentCommandResult {
        if let Err(reason) = self.validate(req) {
            return AgentCommandResult {
                allowed: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                rejection_reason: Some(reason),
            };
        }
        let prog = req.program.trim();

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

/// Active Inference tool/command action selector (`M43`): computes Expected Free Energy
/// `G(invoke_tool) = pragmatic_risk(policy, affect) - epistemic_value(info_gain)` and only
/// invokes [`SandboxedCommandExecutor`] when the request passes allowlist validation, affect
/// is not in overload pain, and epistemic value outweighs risk (`G < 0.0`).
pub struct ActiveInferenceToolSelector;

impl ActiveInferenceToolSelector {
    /// Evaluates Expected Free Energy `G` for invoking `req`.
    /// Lower `G` is preferred; `G < 0.0` triggers execution when `validate(req)` succeeds.
    pub fn evaluate_efe(
        executor: &SandboxedCommandExecutor,
        req: &AgentCommandRequest,
        expected_info_gain: f32,
        affect_pain: f32,
        affect_overload: f32,
    ) -> (f32, Option<String>) {
        if let Err(reason) = executor.validate(req) {
            return (1e3, Some(reason));
        }
        if affect_overload > 0.35 {
            return (
                10.0 + affect_overload,
                Some("affect_overload_pain_inhibited_tool".to_string()),
            );
        }
        let pragmatic_risk = 0.20 + 0.80 * affect_pain.clamp(0.0, 2.0);
        let epistemic_val = expected_info_gain.clamp(0.0, 2.0);
        let efe = pragmatic_risk - epistemic_val;
        (efe, None)
    }

    /// Decides via Active Inference whether to execute `req` through `executor` and returns
    /// `(CognitiveAction::InvokeTool, Option<AgentCommandResult>)`.
    pub fn decide_and_execute(
        executor: &SandboxedCommandExecutor,
        req: &AgentCommandRequest,
        expected_info_gain: f32,
        affect_pain: f32,
        affect_overload: f32,
    ) -> (CognitiveAction, Option<AgentCommandResult>) {
        let (efe, block_reason) = Self::evaluate_efe(
            executor,
            req,
            expected_info_gain,
            affect_pain,
            affect_overload,
        );
        if let Some(reason) = block_reason {
            let blocked = AgentCommandResult {
                allowed: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                rejection_reason: Some(reason.clone()),
            };
            return (
                CognitiveAction::InvokeTool {
                    program: req.program.clone(),
                    args: req.args.clone(),
                    allowed: false,
                    output: format!("blocked: {reason}"),
                    expected_free_energy: efe,
                },
                Some(blocked),
            );
        }
        if efe >= 0.0 {
            return (
                CognitiveAction::InvokeTool {
                    program: req.program.clone(),
                    args: req.args.clone(),
                    allowed: false,
                    output: format!("abstained: G={efe:.3} >= 0"),
                    expected_free_energy: efe,
                },
                None,
            );
        }
        let res = executor.execute(req);
        let action = CognitiveAction::InvokeTool {
            program: req.program.clone(),
            args: req.args.clone(),
            allowed: res.allowed && res.exit_code == Some(0),
            output: if res.allowed {
                res.stdout.trim().to_string()
            } else {
                res.rejection_reason.clone().unwrap_or_default()
            },
            expected_free_energy: efe,
        };
        (action, Some(res))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{ModalityId, PartOfSpeech, deterministic_unit_vec, stable_hash};
    use neuroaxis_memory::{RelationSource, seed_english_lexicon};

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
            args: vec!["neuroaxis_safe_output".to_string()],
        });
        assert!(ok.allowed && ok.exit_code == Some(0));
        assert_eq!(ok.stdout.trim(), "neuroaxis_safe_output");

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

    #[test]
    fn episodic_world_state_ignores_deictic_there_and_agent_location_sense_clash() {
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();

        // Simulate WordNet's `john -> toilet (Location)` and `there -> Location` sense clashes.
        let john = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("a room equipped with toilets".to_string()),
                deterministic_unit_vec(901, dim),
                None,
                0,
            )
            .expect("john");
        mem.bind_lexeme_hebbian("john", en.clone(), john, 0.95);
        mem.set_canonical_label(john, en.clone(), "toilet");

        let there = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("a location other than here".to_string()),
                deterministic_unit_vec(902, dim),
                None,
                0,
            )
            .expect("there");
        mem.bind_lexeme_hebbian("there", en.clone(), there, 0.95);
        mem.set_canonical_label(there, en.clone(), "there");

        let hallway = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("hallway".to_string()),
                deterministic_unit_vec(903, dim),
                None,
                0,
            )
            .expect("hallway");
        mem.bind_lexeme_hebbian("hallway", en.clone(), hallway, 0.95);

        let football = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some("football".to_string()),
                deterministic_unit_vec(904, dim),
                None,
                0,
            )
            .expect("football");
        mem.bind_lexeme_hebbian("football", en.clone(), football, 0.95);

        let kitchen = mem.resolve_lexeme(&en, "kitchen")[0].0;
        let v = deterministic_unit_vec(99, dim);

        // 1. John got the football there.
        mem.store_episodic_trace_with_modalities_and_timestamp(
            v.clone(),
            vec![(john, 1.0), (football, 1.0), (there, 0.9)],
            0.2,
            1,
            vec![ModalityId::text()],
            1,
        );
        mem.set_latest_episode_roles(neuroaxis_core::EpisodeRoles {
            agent: Some(john),
            agent_surface: Some("john".to_string()),
            object: Some(football),
            object_surface: Some("football".to_string()),
            location: None,
            location_surface: None,
            action_role: EpisodeActionRole::Acquire,
            temporal_rank: None,
            ..neuroaxis_core::EpisodeRoles::default()
        });

        // 2. John went to the hallway.
        mem.store_episodic_trace_with_modalities_and_timestamp(
            v.clone(),
            vec![(john, 1.0), (hallway, 1.0)],
            0.2,
            2,
            vec![ModalityId::text()],
            2,
        );
        mem.set_latest_episode_roles(neuroaxis_core::EpisodeRoles {
            agent: Some(john),
            agent_surface: Some("john".to_string()),
            object: None,
            object_surface: None,
            location: Some(hallway),
            location_surface: Some("hallway".to_string()),
            action_role: EpisodeActionRole::Move,
            temporal_rank: None,
            ..neuroaxis_core::EpisodeRoles::default()
        });

        // 3. John put down the football. (No location in clause -> must NOT grab `john`/`toilet`!)
        mem.store_episodic_trace_with_modalities_and_timestamp(
            v.clone(),
            vec![(john, 1.0), (football, 1.0)],
            0.2,
            3,
            vec![ModalityId::text()],
            3,
        );
        mem.set_latest_episode_roles(neuroaxis_core::EpisodeRoles {
            agent: Some(john),
            agent_surface: Some("john".to_string()),
            object: Some(football),
            object_surface: Some("football".to_string()),
            location: None,
            location_surface: None,
            action_role: EpisodeActionRole::Release,
            temporal_rank: None,
            ..neuroaxis_core::EpisodeRoles::default()
        });

        // 4. John went to the kitchen.
        mem.store_episodic_trace_with_modalities_and_timestamp(
            v,
            vec![(john, 1.0), (kitchen, 1.0)],
            0.2,
            4,
            vec![ModalityId::text()],
            4,
        );
        mem.set_latest_episode_roles(neuroaxis_core::EpisodeRoles {
            agent: Some(john),
            agent_surface: Some("john".to_string()),
            object: None,
            object_surface: None,
            location: Some(kitchen),
            location_surface: Some("kitchen".to_string()),
            action_role: EpisodeActionRole::Move,
            temporal_rank: None,
            ..neuroaxis_core::EpisodeRoles::default()
        });

        let fb = resolve_episodic_entity_location_detailed(
            &mem,
            &en,
            &[football],
            Some("football"),
            false,
        )
        .expect("football loc");
        assert_eq!(fb.location_cid, hallway, "football must remain in hallway");
        assert_eq!(fb.location_surface.as_deref(), Some("hallway"));
    }

    #[test]
    fn goal_decomposition_and_autonomous_epistemic_gap_resolution_work() {
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();

        // Mint an ungrounded provisional concept `'chlorophyll'`.
        let chloro = mem
            .insert_concept(
                SemanticCategory::Unknown,
                PartOfSpeech::Unknown,
                None,
                deterministic_unit_vec(711, dim),
                None,
                1,
            )
            .expect("chloro");
        mem.bind_lexeme_hebbian("chlorophyll", en.clone(), chloro, 0.90);

        let mut stack = S2GoalStack::new();
        let (root_id, subgoals) = stack.decompose_goal(
            "investigate chlorophyll and forest and verify system status",
            &mem,
            &en,
        );
        assert!(subgoals.len() >= 3, "expected >= 3 subgoals, got {}", subgoals.len());
        assert!(
            stack
                .active_goals()
                .iter()
                .filter(|g| g.parent_id == Some(root_id))
                .count()
                >= 3
        );
        assert!(matches!(
            stack.active_goal().map(|g| &g.kind),
            Some(GoalKind::EpistemicGap { surface, .. }) if surface == "chlorophyll"
        ));

        let local_corpus = [
            "In plant biology, chlorophyll is a tree pigment that absorbs sunlight.",
            "Forests depend on water and sunlight.",
        ];
        let res = stack.resolve_epistemic_gap_locally(
            &mut mem,
            chloro,
            "chlorophyll",
            &en,
            &local_corpus,
            2,
        );
        assert!(res.resolved, "expected autonomous local corpus gap resolution");
        assert!(res.completed_goal_id.is_some());
        assert!(res.learned_relation.is_some());
    }

    #[test]
    fn variable_relational_schema_induction_predicts_held_out_triples_above_80_percent() {
        let dim = 32;
        let mut mem = AssociativeMemory::new(dim);
        let en = LanguageTag::en();

        let mk = |m: &mut AssociativeMemory, name: &str, seed: u64| -> ConceptId {
            let cid = m
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    Some(name.to_string()),
                    deterministic_unit_vec(seed, dim),
                    None,
                    0,
                )
                .expect("insert");
            m.bind_lexeme_hebbian(name, en.clone(), cid, 0.95);
            cid
        };

        // 6 training chains: x_i --PartOf--> y_i --LocatedIn--> z_i  AND  x_i --LocatedIn--> z_i
        for i in 0..6u64 {
            let x = mk(&mut mem, &format!("part_{i}"), 100 + i * 3);
            let y = mk(&mut mem, &format!("room_{i}"), 101 + i * 3);
            let z = mk(&mut mem, &format!("city_{i}"), 102 + i * 3);
            mem.learn_relation_with_source(x, SemanticRelationKind::PartOf, y, 0.92, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(y, SemanticRelationKind::LocatedIn, z, 0.92, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(x, SemanticRelationKind::LocatedIn, z, 0.92, 1, RelationSource::HumanDirect);
        }

        // 5 held-out test chains: x_t --PartOf--> y_t --LocatedIn--> z_t (NO direct x_t -> z_t!)
        let mut held_out = Vec::new();
        for i in 0..5u64 {
            let x = mk(&mut mem, &format!("test_part_{i}"), 500 + i * 3);
            let y = mk(&mut mem, &format!("test_room_{i}"), 501 + i * 3);
            let z = mk(&mut mem, &format!("test_city_{i}"), 502 + i * 3);
            mem.learn_relation_with_source(x, SemanticRelationKind::PartOf, y, 0.92, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(y, SemanticRelationKind::LocatedIn, z, 0.92, 1, RelationSource::HumanDirect);
            held_out.push((x, z));
        }

        let schemas = AbstractReasoner::induce_relational_schemas(&mem, 3, 0.75);
        assert!(
            schemas.iter().any(|r| matches!(
                r.kind,
                RelationalSchemaKind::Chain2Hop {
                    rel1: SemanticRelationKind::PartOf,
                    rel2: SemanticRelationKind::LocatedIn,
                    head: SemanticRelationKind::LocatedIn
                }
            )),
            "expected PartOf & LocatedIn => LocatedIn schema, got {schemas:?}"
        );

        let mut correct = 0usize;
        for (x, gold_z) in &held_out {
            let preds = AbstractReasoner::predict_from_schemas(
                &mem,
                &schemas,
                *x,
                Some(SemanticRelationKind::LocatedIn),
                true,
            );
            if preds.first().is_some_and(|p| p.target == *gold_z) {
                correct += 1;
            }
        }
        let prec = correct as f32 / held_out.len() as f32;
        assert!(prec >= 0.80, "expected held-out precision >= 0.80, got {prec:.2}");
    }

    #[test]
    fn causal_hypothesis_and_counterfactual_intervention_separate_supported_refuted_unknown() {
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();

        let rain = mem
            .insert_concept(SemanticCategory::Abstract, PartOfSpeech::Noun, Some("rain".into()), deterministic_unit_vec(801, dim), None, 0)
            .expect("rain");
        let wet = mem
            .insert_concept(SemanticCategory::Property, PartOfSpeech::Adjective, Some("wet".into()), deterministic_unit_vec(802, dim), None, 0)
            .expect("wet");
        let dry = mem
            .insert_concept(SemanticCategory::Property, PartOfSpeech::Adjective, Some("dry".into()), deterministic_unit_vec(803, dim), None, 0)
            .expect("dry");
        let slip = mem
            .insert_concept(SemanticCategory::Action, PartOfSpeech::Verb, Some("slip".into()), deterministic_unit_vec(804, dim), None, 0)
            .expect("slip");
        let cloud = mem
            .insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, Some("cloud".into()), deterministic_unit_vec(805, dim), None, 0)
            .expect("cloud");

        mem.bind_lexeme_hebbian("rain", en.clone(), rain, 0.95);
        mem.bind_lexeme_hebbian("wet", en.clone(), wet, 0.95);
        mem.bind_lexeme_hebbian("dry", en.clone(), dry, 0.95);
        mem.bind_lexeme_hebbian("slip", en.clone(), slip, 0.95);
        mem.bind_lexeme_hebbian("cloud", en.clone(), cloud, 0.95);

        mem.learn_relation_with_source(rain, SemanticRelationKind::Causes, wet, 0.92, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(wet, SemanticRelationKind::Causes, slip, 0.90, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(wet, SemanticRelationKind::Antonym, dry, 0.95, 1, RelationSource::Dictionary);

        // Supported
        let sup = AbstractReasoner::test_hypothesis(&mem, rain, SemanticRelationKind::Causes, slip, 3, &en);
        assert!(matches!(sup, HypothesisVerdict::Supported { .. }));

        // Refuted (inherited antonym: rain Causes wet, wet Antonym dry => rain Causes dry is Refuted)
        let refut = AbstractReasoner::test_hypothesis(&mem, rain, SemanticRelationKind::Causes, dry, 3, &en);
        assert!(matches!(refut, HypothesisVerdict::Refuted { .. }));

        // Unknown
        let unk = AbstractReasoner::test_hypothesis(&mem, cloud, SemanticRelationKind::Causes, slip, 3, &en);
        assert!(matches!(unk, HypothesisVerdict::Unknown));

        // Counterfactual intervention: do(wet = absent) severs rain -> slip
        let cf = AbstractReasoner::test_counterfactual_intervention(
            &mem,
            rain,
            wet,
            slip,
            SemanticRelationKind::Causes,
            3,
            &en,
        );
        assert!(cf.necessary_mediator);
        assert!(matches!(cf.intervened_verdict, HypothesisVerdict::Refuted { .. }));
    }

    #[test]
    fn active_inference_tool_selector_invokes_safe_and_blocks_unsafe_and_overload() {
        let exec = SandboxedCommandExecutor::default();
        let safe_req = AgentCommandRequest {
            program: "echo".to_string(),
            args: vec!["ai_tool_ok".to_string()],
        };
        let (act_ok, res_ok) = ActiveInferenceToolSelector::decide_and_execute(&exec, &safe_req, 0.85, 0.0, 0.0);
        assert!(matches!(act_ok, CognitiveAction::InvokeTool { allowed: true, .. }));
        assert_eq!(res_ok.expect("res").stdout.trim(), "ai_tool_ok");

        let unsafe_req = AgentCommandRequest {
            program: "rm".to_string(),
            args: vec!["-rf".to_string(), "/".to_string()],
        };
        let (act_bad, res_bad) = ActiveInferenceToolSelector::decide_and_execute(&exec, &unsafe_req, 0.95, 0.0, 0.0);
        assert!(matches!(act_bad, CognitiveAction::InvokeTool { allowed: false, .. }));
        assert!(!res_bad.expect("blocked").allowed);

        // Overload pain must also inhibit tool execution even for allowlisted commands.
        let (act_ov, _) = ActiveInferenceToolSelector::decide_and_execute(&exec, &safe_req, 0.95, 0.2, 0.80);
        assert!(matches!(act_ov, CognitiveAction::InvokeTool { allowed: false, .. }));
    }

    #[test]
    fn taxonomic_inheritance_resolves_ancestor_relations_with_instance_override() {
        let mut mem = AssociativeMemory::new(32);
        let en = LanguageTag::en();
        let mut add = |name: &str, seed: u64| {
            let cid = mem
                .insert_concept(
                    SemanticCategory::LivingBeing,
                    PartOfSpeech::Noun,
                    Some(name.into()),
                    deterministic_unit_vec(seed, 32),
                    None,
                    1,
                )
                .expect("insert");
            mem.bind_lexeme_hebbian(name, en.clone(), cid, 0.95);
            cid
        };
        let winona = add("winona", 4901);
        let sheep = add("sheep", 4902);
        let mouse = add("mouse", 4903);
        let wolf = add("wolf", 4904);
        mem.learn_relation_with_source(
            winona,
            SemanticRelationKind::Hypernym,
            sheep,
            0.9,
            1,
            neuroaxis_memory::RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            sheep,
            SemanticRelationKind::ActionTarget,
            mouse,
            0.9,
            1,
            neuroaxis_memory::RelationSource::HumanDirect,
        );

        let inherited = AbstractReasoner::query_inherited_relations(
            &mem,
            winona,
            &[SemanticRelationKind::ActionTarget],
            3,
        );
        assert_eq!(inherited.len(), 1);
        assert_eq!(inherited[0].0, mouse);
        assert_eq!(inherited[0].3, Some(sheep));

        // Direct instance override supersedes ancestor default.
        mem.learn_relation_with_source(
            winona,
            SemanticRelationKind::ActionTarget,
            wolf,
            0.9,
            2,
            neuroaxis_memory::RelationSource::HumanDirect,
        );
        let overridden = AbstractReasoner::query_inherited_relations(
            &mem,
            winona,
            &[SemanticRelationKind::ActionTarget],
            3,
        );
        assert_eq!(overridden[0].0, wolf);
        assert_eq!(overridden[0].3, None);
    }

    #[test]
    fn epistemic_gaps_wait_below_the_active_goal_and_close_once_answered() {
        let mut stack = S2GoalStack::new();
        stack.push_goal("current task", None);
        stack.note_epistemic_gap(ConceptId(7), "glorb");
        stack.note_epistemic_gap(ConceptId(7), "glorb");
        assert_eq!(stack.open_gaps(), vec![(ConceptId(7), "glorb".to_string())]);
        assert_eq!(stack.active_goal().map(|g| g.description.as_str()), Some("current task"));

        stack.close_epistemic_gap(ConceptId(7));
        assert!(stack.open_gaps().is_empty());
        assert_eq!(stack.depth(), 1);
        assert_eq!(stack.history().last().map(|g| g.status), Some(GoalStatus::Completed));

        for i in 0..100 {
            stack.note_epistemic_gap(ConceptId(i), "x");
        }
        assert_eq!(stack.open_gaps().len(), MAX_OPEN_GAPS);
    }

    #[test]
    fn only_composable_chains_conclude_and_only_deductive_ones_are_valid() {
        use SemanticRelationKind as K;
        let c = |i| ConceptId(i);
        let conclude = AbstractReasoner::conclusions_of_chain;
        let located = [(c(1), K::LocatedIn, c(2)), (c(2), K::LocatedIn, c(3)), (c(3), K::LocatedIn, c(4))];
        assert_eq!(conclude(&located), vec![(K::LocatedIn, 2, true), (K::LocatedIn, 3, true)]);
        // Part-whole then location is plausible, and one weak link taints the rest of the chain.
        let mixed = [(c(1), K::PartOf, c(2)), located[1], located[2]];
        assert_eq!(conclude(&mixed), vec![(K::LocatedIn, 2, false), (K::LocatedIn, 3, false)]);
        assert!(conclude(&[(c(1), K::Causes, c(2)), located[1]]).is_empty());
        assert!(conclude(&[located[0], located[2]]).is_empty(), "links must connect");
        assert!(conclude(&[]).is_empty());
    }

    #[test]
    fn m125_6_mdl_predicate_invention_discovers_chain_and_bundle_composes_and_unfolds_zero_noise() {
        use neuroaxis_core::{DEFAULT_CONCEPT_DIM, LanguageTag, RelationalMotif};
        use crate::discourse_planner::build_thought_ir_from_relational_derivation;

        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let en = LanguageTag::new("en");
        let add_named = |mem: &mut AssociativeMemory, name: &str| {
            let emb = neuroaxis_core::deterministic_unit_vec(
                neuroaxis_core::stable_hash(name.as_bytes()),
                DEFAULT_CONCEPT_DIM,
            );
            let cid = mem
                .insert_concept(
                    SemanticCategory::Abstract,
                    PartOfSpeech::Noun,
                    None,
                    emb,
                    None,
                    1,
                )
                .unwrap();
            mem.bind_lexeme_hebbian(name, en.clone(), cid, 0.95);
            cid
        };

        // 1. Create a recurring 2-hop chain (LocatedIn -> PartOf) x 4 instances + Level-2 composition.
        let mut chain_xs = Vec::new();
        for i in 0..4 {
            let x = add_named(&mut mem, &format!("node_x_{i}"));
            let y = add_named(&mut mem, &format!("node_y_{i}"));
            let z = add_named(&mut mem, &format!("node_z_{i}"));
            let w = add_named(&mut mem, &format!("node_w_{i}"));
            let u = add_named(&mut mem, &format!("node_u_{i}"));
            mem.learn_relation_with_source(x, SemanticRelationKind::LocatedIn, y, 0.0, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(y, SemanticRelationKind::PartOf, z, 0.0, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(z, SemanticRelationKind::LocatedIn, w, 0.0, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(w, SemanticRelationKind::PartOf, u, 0.0, 1, RelationSource::HumanDirect);
            chain_xs.push(x);
        }

        // 2. Create a recurring multi-property bundle (HasProperty warm + Hypernym mammal) x 3.
        let p_warm = add_named(&mut mem, "warm_blooded");
        let p_mammal = add_named(&mut mem, "mammal");
        for name in ["wolf", "fox", "lynx"] {
            let e = add_named(&mut mem, name);
            mem.learn_relation_with_source(e, SemanticRelationKind::HasProperty, p_warm, 0.0, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(e, SemanticRelationKind::Hypernym, p_mammal, 0.0, 1, RelationSource::HumanDirect);
        }
        // Partial entity (must NOT match the bundle).
        let lizard = add_named(&mut mem, "lizard");
        mem.learn_relation_with_source(lizard, SemanticRelationKind::HasProperty, p_warm, 0.0, 1, RelationSource::HumanDirect);

        let invented = AbstractReasoner::invent_relational_abstractions(&mut mem, 2);
        assert!(
            invented.iter().any(|a| matches!(a.relational_motif, Some(RelationalMotif::Chain2Hop { rel1: SemanticRelationKind::LocatedIn, rel2: SemanticRelationKind::PartOf }))),
            "expected Chain2Hop(LocatedIn, PartOf)"
        );
        assert!(
            invented.iter().any(|a| matches!(a.relational_motif, Some(RelationalMotif::PropertyBundle { .. }))),
            "expected PropertyBundle"
        );
        let l2 = invented
            .iter()
            .find(|a| matches!(a.relational_motif, Some(RelationalMotif::ComposedChain { .. })))
            .expect("expected Level-2 ComposedChain");
        assert!(l2.abstraction_level >= 2);

        // Unseen entity gets Level-2 derivation; partial entity gets zero bundle derivations.
        let unseen_x = add_named(&mut mem, "unseen_x");
        let unseen_y = add_named(&mut mem, "unseen_y");
        let unseen_z = add_named(&mut mem, "unseen_z");
        let unseen_w = add_named(&mut mem, "unseen_w");
        let unseen_u = add_named(&mut mem, "unseen_u");
        mem.learn_relation_with_source(unseen_x, SemanticRelationKind::LocatedIn, unseen_y, 0.0, 3, RelationSource::HumanDirect);
        mem.learn_relation_with_source(unseen_y, SemanticRelationKind::PartOf, unseen_z, 0.0, 3, RelationSource::HumanDirect);
        mem.learn_relation_with_source(unseen_z, SemanticRelationKind::LocatedIn, unseen_w, 0.0, 3, RelationSource::HumanDirect);
        mem.learn_relation_with_source(unseen_w, SemanticRelationKind::PartOf, unseen_u, 0.0, 3, RelationSource::HumanDirect);

        let derivs = AbstractReasoner::infer_relational_abstractions(&mem, unseen_x);
        let l2_deriv = derivs
            .iter()
            .find(|d| d.predicate_concept == l2.concept_id)
            .expect("expected unseen L2 derivation");
        assert_eq!(l2_deriv.object, Some(unseen_u));

        let ir_pre = build_thought_ir_from_relational_derivation(&mem, l2_deriv, &en, None, 3);
        assert!(!ir_pre.has_raw_unnamed_id_leak(), "pre-naming leak: {}", ir_pre.to_sexpr());

        // Partial entity produces zero derivations.
        assert!(AbstractReasoner::infer_relational_abstractions(&mem, lizard).is_empty());

        // Noise memory yields zero invented predicates.
        let mut noise_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let kinds = [
            SemanticRelationKind::Hypernym,
            SemanticRelationKind::Causes,
            SemanticRelationKind::UsedFor,
            SemanticRelationKind::Similar,
            SemanticRelationKind::Antonym,
        ];
        for i in 0..20usize {
            let a = add_named(&mut noise_mem, &format!("noise_a_{i}"));
            let b = add_named(&mut noise_mem, &format!("noise_b_{i}"));
            noise_mem.learn_relation_with_source(a, kinds[i % kinds.len()], b, 0.0, 1, RelationSource::HumanDirect);
        }
        assert!(AbstractReasoner::invent_relational_abstractions(&mut noise_mem, 2).is_empty());
    }

    #[test]
    fn m125_6_composed_chain_invents_level3_and_unfolds_all_intermediates_cleanly() {
        use crate::discourse_planner::build_thought_ir_from_relational_derivation;
        use neuroaxis_core::{DEFAULT_CONCEPT_DIM, LanguageTag, RelationalMotif};

        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let en = LanguageTag::new("en");
        let add_named = |mem: &mut AssociativeMemory, name: &str| {
            let emb = neuroaxis_core::deterministic_unit_vec(
                neuroaxis_core::stable_hash(name.as_bytes()),
                DEFAULT_CONCEPT_DIM,
            );
            let cid = mem
                .insert_concept(
                    SemanticCategory::Abstract,
                    PartOfSpeech::Noun,
                    None,
                    emb,
                    None,
                    1,
                )
                .unwrap();
            mem.bind_lexeme_hebbian(name, en.clone(), cid, 0.95);
            cid
        };

        // 4 instances of an 8-hop alternating LocatedIn -> PartOf chain (n0..n8).
        for i in 0..4 {
            let nodes: Vec<ConceptId> = (0..=8)
                .map(|h| add_named(&mut mem, &format!("chain{i}_n{h}")))
                .collect();
            for h in 0..8 {
                let rel = if h % 2 == 0 {
                    SemanticRelationKind::LocatedIn
                } else {
                    SemanticRelationKind::PartOf
                };
                mem.learn_relation_with_source(
                    nodes[h],
                    rel,
                    nodes[h + 1],
                    0.0,
                    1,
                    RelationSource::HumanDirect,
                );
            }
        }

        let invented = AbstractReasoner::invent_relational_abstractions(&mut mem, 2);
        let l3 = invented
            .iter()
            .find(|a| {
                matches!(a.relational_motif, Some(RelationalMotif::ComposedChain { .. }))
                    && a.abstraction_level >= 3
            })
            .expect("expected organically invented Level-3+ ComposedChain");

        // Unseen 8-hop chain (u0..u8).
        let u: Vec<ConceptId> = (0..=8)
            .map(|h| add_named(&mut mem, &format!("u{h}")))
            .collect();
        for h in 0..8 {
            let rel = if h % 2 == 0 {
                SemanticRelationKind::LocatedIn
            } else {
                SemanticRelationKind::PartOf
            };
            mem.learn_relation_with_source(
                u[h],
                rel,
                u[h + 1],
                0.0,
                3,
                RelationSource::HumanDirect,
            );
        }

        let derivs = AbstractReasoner::infer_relational_abstractions(&mem, u[0]);
        let l3_deriv = derivs
            .iter()
            .find(|d| d.predicate_concept == l3.concept_id)
            .expect("expected unseen Level-3 derivation");
        let end_pos = u
            .iter()
            .position(|&c| Some(c) == l3_deriv.object)
            .expect("derivation object should be in unseen chain");
        assert!(end_pos >= 6, "expected >=6-hop Level-3 derivation, got {end_pos}");
        assert_eq!(l3_deriv.via_intermediates.len(), end_pos - 1);

        let ir = build_thought_ir_from_relational_derivation(&mem, l3_deriv, &en, None, 3);
        assert!(!ir.has_raw_unnamed_id_leak(), "raw id leak: {}", ir.to_sexpr());
        let sexpr = ir.to_sexpr();
        // Every adjacent pair (u_h -> u_{h+1}) must appear cleanly in order with zero corruption.
        for h in 0..end_pos {
            let expected_pair = format!(":subj \"u{h}\" :obj \"u{}\"", h + 1);
            assert!(
                sexpr.contains(&expected_pair),
                "missing expected unfolded hop '{expected_pair}' in {sexpr}"
            );
        }
    }

    #[test]
    fn m137_cross_domain_analogy_respects_affect_isolation() {
        let mut mem = AssociativeMemory::new(16);
        let make = |m: &mut AssociativeMemory, label: &str, cat: SemanticCategory, seed: u64| {
            m.insert_concept_with_synset(
                cat,
                PartOfSpeech::Noun,
                Some(label.to_string()),
                None,
                deterministic_unit_vec(seed, 16),
                None,
                1,
            )
            .expect("concept")
        };

        // Single-domain 2-pair graph must NOT mint a cross-domain analogy.
        let p_a = make(&mut mem, "valve", SemanticCategory::PhysicalObject, 1);
        let p_b = make(&mut mem, "clog", SemanticCategory::PhysicalObject, 2);
        let p_c = make(&mut mem, "stall", SemanticCategory::PhysicalObject, 3);
        let p_d = make(&mut mem, "pipe", SemanticCategory::PhysicalObject, 4);
        let p_e = make(&mut mem, "rust", SemanticCategory::PhysicalObject, 5);
        let p_f = make(&mut mem, "leak", SemanticCategory::PhysicalObject, 6);
        for (s, o) in [(p_a, p_b), (p_b, p_c), (p_d, p_e), (p_e, p_f)] {
            mem.learn_relation_with_source(
                s,
                SemanticRelationKind::Causes,
                o,
                0.0,
                1,
                RelationSource::HumanDirect,
            );
        }
        assert!(
            AbstractReasoner::invent_cross_domain_analogies(&mut mem, 2).is_empty(),
            "single-domain motif must not be minted as cross-domain analogy"
        );

        // Add a second distinct semantic domain sharing the same 2-hop causal shape.
        let a_x = make(&mut mem, "fatigue_task", SemanticCategory::Action, 7);
        let a_y = make(&mut mem, "delay_step", SemanticCategory::Action, 8);
        let a_z = make(&mut mem, "miss_deadline", SemanticCategory::Action, 9);
        mem.learn_relation_with_source(
            a_x,
            SemanticRelationKind::Causes,
            a_y,
            0.0,
            2,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            a_y,
            SemanticRelationKind::Causes,
            a_z,
            0.0,
            2,
            RelationSource::HumanDirect,
        );

        let minted = AbstractReasoner::invent_cross_domain_analogies(&mut mem, 3);
        assert_eq!(minted.len(), 1, "expected exactly 1 cross-domain analogy");
        let cid = minted[0].concept_id;
        let node = mem.concept(cid).expect("minted concept exists");
        assert_eq!(node.category, SemanticCategory::Abstract);
        assert!(node.nameless, "cross-domain analogy should start nameless");
    }

    #[test]
    fn m140_4_cross_domain_analogy_grounds_embeddings_and_edges() {
        let dim = 32;
        let mut mem = AssociativeMemory::new(dim);
        let en = LanguageTag::en();
        let make = |mem: &mut AssociativeMemory, word: &str, cat: SemanticCategory, seed: u64| {
            let cid = mem
                .insert_concept(
                    cat,
                    PartOfSpeech::Noun,
                    None,
                    neuroaxis_core::deterministic_unit_vec(seed, dim),
                    None,
                    1,
                )
                .expect("insert");
            mem.bind_lexeme_hebbian(word, en.clone(), cid, 0.95);
            cid
        };

        // Two distinct non-Unknown domains sharing Chain2Hop(Causes, Causes) + RoleGraphSchema(Causes, HasProperty).
        let p_x = make(&mut mem, "storm", SemanticCategory::PhysicalObject, 10);
        let p_y = make(&mut mem, "flood", SemanticCategory::PhysicalObject, 11);
        let p_z = make(&mut mem, "erosion", SemanticCategory::PhysicalObject, 12);
        let p_prop = make(&mut mem, "wet", SemanticCategory::Property, 13);
        let a_x = make(&mut mem, "fatigue", SemanticCategory::Action, 20);
        let a_y = make(&mut mem, "delay", SemanticCategory::Action, 21);
        let a_z = make(&mut mem, "failure", SemanticCategory::Action, 22);
        let a_prop = make(&mut mem, "costly", SemanticCategory::Property, 23);

        for (x, y, z, pr) in [(p_x, p_y, p_z, p_prop), (a_x, a_y, a_z, a_prop)] {
            mem.learn_relation_with_source(x, SemanticRelationKind::Causes, y, 0.0, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(y, SemanticRelationKind::Causes, z, 0.0, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(x, SemanticRelationKind::HasProperty, pr, 0.0, 1, RelationSource::HumanDirect);
        }

        let minted = AbstractReasoner::invent_cross_domain_analogies(&mut mem, 5);
        assert!(minted.iter().any(|a| matches!(a.relational_motif, Some(RelationalMotif::Chain2Hop { .. }))));
        assert!(minted.iter().any(|a| matches!(a.relational_motif, Some(RelationalMotif::RoleGraphSchema { .. }))));
        for abs in &minted {
            let deps = mem
                .all_relations_for(abs.concept_id)
                .into_iter()
                .filter(|r| r.subject == abs.concept_id && r.relation == SemanticRelationKind::DependsOn)
                .count();
            let hols = mem
                .all_relations_for(abs.concept_id)
                .into_iter()
                .filter(|r| r.subject == abs.concept_id && r.relation == SemanticRelationKind::Holonym)
                .count();
            assert!(deps >= 2 && hols >= 2, "expected grounded child DependsOn/Holonym edges on {:?}", abs.relational_motif);
            let emb = mem.concept_embedding(abs.concept_id).expect("emb");
            assert!(l2_norm(emb) > 0.9);
        }
        // Single-category noise must mint zero abstractions.
        let mut mono = AssociativeMemory::new(dim);
        let m1 = make(&mut mono, "n1", SemanticCategory::PhysicalObject, 101);
        let m2 = make(&mut mono, "n2", SemanticCategory::PhysicalObject, 102);
        let m3 = make(&mut mono, "n3", SemanticCategory::PhysicalObject, 103);
        let m4 = make(&mut mono, "n4", SemanticCategory::PhysicalObject, 104);
        mono.learn_relation_with_source(m1, SemanticRelationKind::PartOf, m2, 0.0, 1, RelationSource::HumanDirect);
        mono.learn_relation_with_source(m2, SemanticRelationKind::PartOf, m3, 0.0, 1, RelationSource::HumanDirect);
        mono.learn_relation_with_source(m3, SemanticRelationKind::PartOf, m4, 0.0, 1, RelationSource::HumanDirect);
        assert!(AbstractReasoner::invent_cross_domain_analogies(&mut mono, 2).is_empty());
    }

    #[test]
    fn m140_4_epistemic_tom_motifs_induce_abstract_concepts_zero_affect_reads() {
        let dim = 32;
        let mut mem = AssociativeMemory::new(dim);
        let mk = |mem: &mut AssociativeMemory, seed: u64| {
            mem.insert_concept(
                SemanticCategory::LivingBeing,
                PartOfSpeech::Noun,
                None,
                neuroaxis_core::deterministic_unit_vec(seed, dim),
                None,
                1,
            )
            .expect("concept")
        };
        let alice = mk(&mut mem, 1);
        let bob = mk(&mut mem, 2);
        let room_a = mk(&mut mem, 3);
        let room_b = mk(&mut mem, 4);
        let box_1 = mk(&mut mem, 5);
        let box_2 = mk(&mut mem, 6);
        let marble = mk(&mut mem, 7);
        let key = mk(&mut mem, 8);
        let coin = mk(&mut mem, 9);
        let ring = mk(&mut mem, 10);
        let lamp = mk(&mut mem, 11);
        let book = mk(&mut mem, 12);
        let unknown_x = mk(&mut mem, 13);
        let unknown_y = mk(&mut mem, 14);

        {
            let ep = mem.epistemic_state_mut();
            // False-belief divergence on marble & key (isolated from consensus/testimony).
            ep.observe_agent_enter(alice, room_a, 1);
            ep.observe_object_event(Some(alice), marble, box_1, Some(room_a), false, 1);
            ep.observe_agent_exit(alice, 2);
            ep.observe_object_event(None, marble, box_2, Some(room_a), false, 3);
            ep.observe_agent_enter(bob, room_a, 4);
            ep.observe_object_event(Some(bob), key, box_1, Some(room_a), false, 4);
            ep.observe_agent_exit(bob, 5);
            ep.observe_object_event(None, key, box_2, Some(room_a), false, 6);
            // Multi-agent consensus on two fresh objects (coin, ring) inside room_b.
            ep.observe_agent_enter(alice, room_b, 7);
            ep.observe_agent_enter(bob, room_b, 7);
            ep.observe_object_event(Some(alice), coin, box_2, Some(room_b), false, 7);
            ep.observe_object_event(Some(alice), ring, box_2, Some(room_b), false, 7);
            // Testimony conflict across two speakers on two fresh objects (lamp, book).
            ep.observe_testimony(alice, None, lamp, SemanticRelationKind::LocatedIn, box_1, 8, false);
            ep.observe_testimony(bob, None, lamp, SemanticRelationKind::LocatedIn, box_2, 9, false);
            ep.observe_testimony(alice, None, book, SemanticRelationKind::LocatedIn, box_1, 10, false);
            ep.observe_testimony(bob, None, book, SemanticRelationKind::LocatedIn, box_2, 11, false);
            // Epistemic abstention unknown concept gaps.
            ep.record_agent_lacks_concept(alice, unknown_x);
            ep.record_agent_lacks_concept(bob, unknown_y);
        }
        let mut self_model = SelfModel::default();
        self_model.record_outcome(0.2, false);
        self_model.record_outcome(0.3, false);

        // Also verify `invent_epistemic_abstractions` surfaces non-empty programs and prints report if empty.
        let minted = AbstractReasoner::invent_epistemic_abstractions(&mut mem, Some(&self_model), 12);
        assert!(
            !minted.is_empty(),
            "expected epistemic ConceptPrograms minted via counterfactual-gated Stitch; eps={:?}",
            mem.epistemic_state()
                .extract_epistemic_episodes(Some(&self_model), &[])
                .into_iter()
                .map(|ep| (ep.id, ep.subject.0, ep.speaker.0, ep.active_primitives()))
                .collect::<Vec<_>>()
        );
        for abs in &minted {
            assert_eq!(
                mem.concept(abs.concept_id).expect("node").category,
                SemanticCategory::Abstract
            );
            assert!(abs.mdl_gain > 0.0);
        }
    }
}
