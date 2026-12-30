//! Multi-agent epistemic belief attribution, Dynamic Epistemic Logic (`DEL`) observability rules,
//! and Subjective Logic source-trust fusion (`M62`, `R-114`, `R-115`, `R-118`, `R-119`, `R-121`, `R-122`).
//!
//! Strictly language-agnostic (`ConceptId`-keyed) and CBOR v4 / WAL backwards-compatible via
//! [`EpistemicWorldSnapshot`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::speaker::ProsodyObservation;
use neuroaxis_core::{
    AgentTrustProfile, BeliefScope, ConceptId, EpistemicBeliefRecord, EpistemicClaimRecord,
    EpistemicEpisode, EpistemicWorldFact, SelfModel, SemanticRelationKind, SubjectiveOpinion,
};
use serde::{Deserialize, Serialize};

/// Attributed belief entry scoped to [`BeliefScope::Agent`] or [`BeliefScope::NestedAgent`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentBeliefEntry {
    pub scope: BeliefScope,
    pub subject: ConceptId,
    pub relation: SemanticRelationKind,
    pub target: ConceptId,
    pub opinion: SubjectiveOpinion,
    pub observed_epoch: u64,
    #[serde(default)]
    pub source_agent: Option<ConceptId>,
}

/// Grounded world-truth belief entry with initial-state memory and conflict flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldTruthEntry {
    pub target: ConceptId,
    pub initial_target: ConceptId,
    pub opinion: SubjectiveOpinion,
    pub observed_epoch: u64,
    #[serde(default)]
    pub conflict_detected: bool,
}

/// Single speaker claim `(speaker, claimed_target, observed_epoch)`.
pub type SpeakerClaim = (ConceptId, ConceptId, u64);

/// Serialized per-`(subject, relation)` speaker claims entry.
pub type SpeakerClaimEntry = (ConceptId, SemanticRelationKind, Vec<SpeakerClaim>);

/// Flat `Vec`-backed CBOR/JSON-safe snapshot of [`EpistemicWorldState`] for backwards-compatible
/// persistence inside `AssociativeMemorySnapshot`.
/// Recorded consent decision for optional speaker-conditioned voice imitation (`M88`, `AUDIO-4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceImitationConsent {
    pub speaker_id: ConceptId,
    pub granted: bool,
    #[serde(default = "default_true_disclosure")]
    pub disclosure_required: bool,
    pub recorded_epoch: u64,
    #[serde(default)]
    pub note: String,
}

fn default_true_disclosure() -> bool {
    true
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpistemicWorldSnapshot {
    #[serde(default)]
    pub agent_locations: Vec<(ConceptId, ConceptId)>,
    #[serde(default)]
    pub container_rooms: Vec<(ConceptId, ConceptId)>,
    #[serde(default)]
    pub transparent_containers: Vec<ConceptId>,
    #[serde(default)]
    pub known_agents: Vec<ConceptId>,
    #[serde(default)]
    pub scoped_beliefs: Vec<AgentBeliefEntry>,
    #[serde(default)]
    pub world_truth: Vec<(ConceptId, SemanticRelationKind, WorldTruthEntry)>,
    #[serde(default)]
    pub trust_profiles: Vec<AgentTrustProfile>,
    #[serde(default)]
    pub speaker_claims: Vec<SpeakerClaimEntry>,
    #[serde(default)]
    pub speaker_prosody: Vec<(ConceptId, Vec<(u64, ProsodyObservation)>)>,
    #[serde(default)]
    pub voice_imitation_consents: Vec<VoiceImitationConsent>,
    #[serde(default)]
    pub agent_known_concepts: BTreeMap<ConceptId, BTreeSet<ConceptId>>,
    #[serde(default)]
    pub agent_unknown_concepts: BTreeMap<ConceptId, BTreeSet<ConceptId>>,
}

    /// Multi-agent observability & belief-state tracker (`R-114` SymbolicToM + `R-118` DEL + `R-119`
    /// Subjective Logic Epistemic Vigilance).
    #[derive(Debug, Clone, Default)]
    pub struct EpistemicWorldState {
        agent_locations: HashMap<ConceptId, ConceptId>,
        container_rooms: HashMap<ConceptId, ConceptId>,
        transparent_containers: HashSet<ConceptId>,
        known_agents: HashSet<ConceptId>,
        scoped_beliefs: HashMap<(BeliefScope, ConceptId, SemanticRelationKind), AgentBeliefEntry>,
        world_truth: HashMap<(ConceptId, SemanticRelationKind), WorldTruthEntry>,
        trust_profiles: HashMap<ConceptId, AgentTrustProfile>,
        speaker_claims: HashMap<(ConceptId, SemanticRelationKind), Vec<SpeakerClaim>>,
        speaker_prosody: HashMap<ConceptId, Vec<(u64, ProsodyObservation)>>,
        voice_imitation_consents: HashMap<ConceptId, VoiceImitationConsent>,
        agent_known_concepts: BTreeMap<ConceptId, BTreeSet<ConceptId>>,
        agent_unknown_concepts: BTreeMap<ConceptId, BTreeSet<ConceptId>>,
    }

impl EpistemicWorldState {
    /// Returns `true` when no epistemic beliefs, agents, or trust profiles have been recorded.
    pub fn is_empty(&self) -> bool {
        self.agent_locations.is_empty()
            && self.scoped_beliefs.is_empty()
            && self.world_truth.is_empty()
            && self.trust_profiles.is_empty()
            && self.speaker_claims.is_empty()
            && self.speaker_prosody.is_empty()
            && self.voice_imitation_consents.is_empty()
            && self.agent_known_concepts.is_empty()
            && self.agent_unknown_concepts.is_empty()
    }

    /// Clears transient scene co-presence, world truth, and scoped beliefs while preserving
    /// durable per-speaker [`AgentTrustProfile`] track records.
    pub fn clear_scene_state(&mut self) {
        self.agent_locations.clear();
        self.container_rooms.clear();
        self.transparent_containers.clear();
        self.known_agents.clear();
        self.scoped_beliefs.clear();
        self.world_truth.clear();
        self.speaker_claims.clear();
    }

    /// Clears all epistemic state including durable trust profiles.
    pub fn clear_all(&mut self) {
        self.clear_scene_state();
        self.trust_profiles.clear();
        self.speaker_prosody.clear();
        self.voice_imitation_consents.clear();
        self.agent_known_concepts.clear();
        self.agent_unknown_concepts.clear();
    }

    /// Serializes this epistemic state into a CBOR/JSON-safe snapshot.
    pub fn to_snapshot(&self) -> EpistemicWorldSnapshot {
        EpistemicWorldSnapshot {
            agent_locations: self.agent_locations.iter().map(|(&a, &r)| (a, r)).collect(),
            container_rooms: self.container_rooms.iter().map(|(&c, &r)| (c, r)).collect(),
            transparent_containers: self.transparent_containers.iter().copied().collect(),
            known_agents: self.known_agents.iter().copied().collect(),
            scoped_beliefs: self.scoped_beliefs.values().cloned().collect(),
            world_truth: self
                .world_truth
                .iter()
                .map(|(&(s, rel), entry)| (s, rel, entry.clone()))
                .collect(),
            trust_profiles: self.trust_profiles.values().cloned().collect(),
            speaker_claims: self
                .speaker_claims
                .iter()
                .map(|(&(s, rel), claims)| (s, rel, claims.clone()))
                .collect(),
            speaker_prosody: self.speaker_prosody.clone().into_iter().collect(),
            voice_imitation_consents: self.voice_imitation_consents.values().cloned().collect(),
            agent_known_concepts: self.agent_known_concepts.clone(),
            agent_unknown_concepts: self.agent_unknown_concepts.clone(),
        }
    }

    /// Restores an [`EpistemicWorldState`] from a persisted [`EpistemicWorldSnapshot`].
    pub fn from_snapshot(snap: EpistemicWorldSnapshot) -> Self {
        let mut st = Self::default();
        for (a, r) in snap.agent_locations {
            st.agent_locations.insert(a, r);
        }
        for (c, r) in snap.container_rooms {
            st.container_rooms.insert(c, r);
        }
        for c in snap.transparent_containers {
            st.transparent_containers.insert(c);
        }
        for a in snap.known_agents {
            st.known_agents.insert(a);
        }
        for entry in snap.scoped_beliefs {
            st.scoped_beliefs
                .insert((entry.scope, entry.subject, entry.relation), entry);
        }
        for (s, rel, entry) in snap.world_truth {
            st.world_truth.insert((s, rel), entry);
        }
        for prof in snap.trust_profiles {
            st.trust_profiles.insert(prof.agent, prof);
        }
        for (s, rel, claims) in snap.speaker_claims {
            st.speaker_claims.insert((s, rel), claims);
        }
        st.speaker_prosody = snap.speaker_prosody.into_iter().collect();
        for c in snap.voice_imitation_consents {
            st.voice_imitation_consents.insert(c.speaker_id, c);
        }
        st.agent_known_concepts = snap.agent_known_concepts;
        st.agent_unknown_concepts = snap.agent_unknown_concepts;
        st
    }

    /// Marks `container` as physically transparent (`Ullman` `R-121` observability modifier):
    /// any agent entering or present in the container's room directly sees objects inside it.
    pub fn mark_container_transparent(&mut self, container: ConceptId) {
        self.transparent_containers.insert(container);
    }

    /// Returns `true` if `container` has been marked transparent.
    pub fn is_container_transparent(&self, container: ConceptId) -> bool {
        self.transparent_containers.contains(&container)
    }

    /// Returns the list of agents currently co-present in `room`.
    pub fn agents_in_room(&self, room: ConceptId) -> Vec<ConceptId> {
        let mut out: Vec<ConceptId> = self
            .agent_locations
            .iter()
            .filter_map(|(&a, &r)| if r == room { Some(a) } else { None })
            .collect();
        out.sort_by_key(|c| c.0);
        out
    }

    /// Records `agent` entering `room` at `epoch` (`DEL` co-presence + `Ullman` transparency rule).
    pub fn observe_agent_enter(&mut self, agent: ConceptId, room: ConceptId, epoch: u64) {
        self.known_agents.insert(agent);
        self.agent_locations.insert(agent, room);

        let direct_op = SubjectiveOpinion::from_evidence(9.0, 0.0, 1.0, 0.5);
        // Update agent's own belief and co-present observers' beliefs about objects in transparent
        // containers inside `room`.
        let visible_objects: Vec<(ConceptId, ConceptId)> = self
            .world_truth
            .iter()
            .filter_map(|(&(obj, rel), entry)| {
                if rel != SemanticRelationKind::LocatedIn {
                    return None;
                }
                let in_this_room = self.container_rooms.get(&entry.target).copied() == Some(room);
                let is_trans = self.transparent_containers.contains(&entry.target);
                if in_this_room && is_trans {
                    Some((obj, entry.target))
                } else {
                    None
                }
            })
            .collect();

        let co_present = self.agents_in_room(room);
        for (obj, container) in visible_objects {
            self.set_scoped_belief(
                BeliefScope::Agent(agent),
                obj,
                SemanticRelationKind::LocatedIn,
                container,
                direct_op,
                epoch,
                None,
            );
            for &other in &co_present {
                if other != agent {
                    self.set_scoped_belief(
                        BeliefScope::NestedAgent {
                            holder: other,
                            about: agent,
                        },
                        obj,
                        SemanticRelationKind::LocatedIn,
                        container,
                        direct_op,
                        epoch,
                        None,
                    );
                }
            }
        }
    }

    /// Records `agent` exiting their current room at `epoch`.
    ///
    /// Remaining co-present observers freeze their 2nd-order model of `agent`'s beliefs at
    /// departure time so subsequent moves in the room create accurate 1st- and 2nd-order beliefs.
    pub fn observe_agent_exit(&mut self, agent: ConceptId, epoch: u64) {
        self.known_agents.insert(agent);
        let prev_room = self.agent_locations.remove(&agent);
        if let Some(room) = prev_room {
            let remaining = self.agents_in_room(room);
            // Snapshot agent's current 1st-order beliefs so remaining observers know what `agent`
            // believed at the moment they left.
            let agent_snapshot: Vec<(ConceptId, SemanticRelationKind, ConceptId, SubjectiveOpinion)> =
                self.scoped_beliefs
                    .values()
                    .filter(|e| e.scope == BeliefScope::Agent(agent))
                    .map(|e| (e.subject, e.relation, e.target, e.opinion))
                    .collect();

            for other in remaining {
                if other == agent {
                    continue;
                }
                for &(subj, rel, tgt, op) in &agent_snapshot {
                    self.set_scoped_belief(
                        BeliefScope::NestedAgent {
                            holder: other,
                            about: agent,
                        },
                        subj,
                        rel,
                        tgt,
                        op,
                        epoch,
                        None,
                    );
                }
            }
        }
    }

    /// Records an object placement or move (`object -> container`) by optional `actor` in optional
    /// `room`, updating `WorldTruth` and co-present 1st/2nd-order beliefs while preserving absent
    /// agents' stale beliefs (`DEL` observability semantics).
    pub fn observe_object_event(
        &mut self,
        actor: Option<ConceptId>,
        object: ConceptId,
        container: ConceptId,
        room: Option<ConceptId>,
        is_transparent: bool,
        epoch: u64,
    ) {
        let direct_op = SubjectiveOpinion::from_evidence(9.0, 0.0, 1.0, 0.5);
        if is_transparent {
            self.transparent_containers.insert(container);
        }

        let effective_room = room
            .or_else(|| actor.and_then(|a| self.agent_locations.get(&a).copied()))
            .or_else(|| self.container_rooms.get(&container).copied());

        if let Some(r) = effective_room {
            self.container_rooms.insert(container, r);
        }
        if let Some(a) = actor {
            self.known_agents.insert(a);
            if let Some(r) = effective_room {
                self.agent_locations.entry(a).or_insert(r);
            }
        }

        // Update WorldTruth while preserving the object's initial location for memory controls.
        let initial_target = self
            .world_truth
            .get(&(object, SemanticRelationKind::LocatedIn))
            .map(|e| e.initial_target)
            .unwrap_or(container);
        self.world_truth.insert(
            (object, SemanticRelationKind::LocatedIn),
            WorldTruthEntry {
                target: container,
                initial_target,
                opinion: direct_op,
                observed_epoch: epoch,
                conflict_detected: false,
            },
        );

        // Determine co-present observers.
        let mut co_present: Vec<ConceptId> = effective_room
            .map(|r| self.agents_in_room(r))
            .unwrap_or_default();
        if let Some(a) = actor {
            if !co_present.contains(&a) {
                co_present.push(a);
            }
        }
        co_present.sort_by_key(|c| c.0);
        co_present.dedup();

        // Snapshot pre-event 1st-order beliefs of absent agents so co-present observers accurately
        // maintain 2nd-order beliefs about what absent agents still believe.
        let absent_agents: Vec<ConceptId> = self
            .known_agents
            .iter()
            .copied()
            .filter(|a| !co_present.contains(a))
            .collect();
        let absent_prev: Vec<(ConceptId, Option<(ConceptId, SubjectiveOpinion)>)> = absent_agents
            .iter()
            .map(|&ab| {
                let prev = self
                    .scoped_beliefs
                    .get(&(
                        BeliefScope::Agent(ab),
                        object,
                        SemanticRelationKind::LocatedIn,
                    ))
                    .map(|e| (e.target, e.opinion));
                (ab, prev)
            })
            .collect();

        // Update 1st-order beliefs for every co-present observer.
        for &obs in &co_present {
            self.set_scoped_belief(
                BeliefScope::Agent(obs),
                object,
                SemanticRelationKind::LocatedIn,
                container,
                direct_op,
                epoch,
                actor,
            );
        }

        // Update 2nd-order beliefs among co-present pairs (mutual awareness).
        for &obs1 in &co_present {
            for &obs2 in &co_present {
                if obs1 != obs2 {
                    self.set_scoped_belief(
                        BeliefScope::NestedAgent {
                            holder: obs1,
                            about: obs2,
                        },
                        object,
                        SemanticRelationKind::LocatedIn,
                        container,
                        direct_op,
                        epoch,
                        actor,
                    );
                }
            }
            // Ensure co-present observers retain their 2nd-order model of absent agents' stale beliefs.
            for &(ab, prev_opt) in &absent_prev {
                let key = (
                    BeliefScope::NestedAgent {
                        holder: obs1,
                        about: ab,
                    },
                    object,
                    SemanticRelationKind::LocatedIn,
                );
                if !self.scoped_beliefs.contains_key(&key) {
                    if let Some((prev_tgt, prev_op)) = prev_opt {
                        self.set_scoped_belief(
                            BeliefScope::NestedAgent {
                                holder: obs1,
                                about: ab,
                            },
                            object,
                            SemanticRelationKind::LocatedIn,
                            prev_tgt,
                            prev_op,
                            epoch,
                            None,
                        );
                    }
                }
            }
        }
    }

    /// Records a private peek/inspection by `agent` seeing `object` in `container` at `epoch`.
    /// Updates only `Agent(agent)` without altering other agents' 2nd-order models of `agent`.
    pub fn observe_agent_peek(
        &mut self,
        agent: ConceptId,
        object: ConceptId,
        container: ConceptId,
        epoch: u64,
    ) {
        self.known_agents.insert(agent);
        let direct_op = SubjectiveOpinion::from_evidence(9.0, 0.0, 1.0, 0.5);
        self.set_scoped_belief(
            BeliefScope::Agent(agent),
            object,
            SemanticRelationKind::LocatedIn,
            container,
            direct_op,
            epoch,
            None,
        );
    }

    /// Records direct 1st-order belief attribution inferred non-verbally (e.g., via `BToM`
    /// trajectory inverse planning, `R-116`/`R-117`) without touching `WorldTruth`.
    pub fn record_inferred_agent_belief(
        &mut self,
        agent: ConceptId,
        subject: ConceptId,
        relation: SemanticRelationKind,
        target: ConceptId,
        posterior_prob: f32,
        epoch: u64,
    ) {
        self.known_agents.insert(agent);
        let p = posterior_prob.clamp(0.05, 0.99);
        let op = SubjectiveOpinion::new_clamped(p * 0.90, 0.0, 1.0 - p * 0.90, 0.5);
        self.set_scoped_belief(
            BeliefScope::Agent(agent),
            subject,
            relation,
            target,
            op,
            epoch,
            None,
        );
    }

    /// Records testimony from `speaker` (optionally addressed to `listener`, or `None` when
    /// addressed to Neuroaxis) using Epistemic Vigilance & Subjective Logic (`R-119`).
    ///
    /// - Always preserves `Believes(speaker, (subject, relation, claimed_target))` separately.
    /// - If `listener` is `Some(l)`, updates `l`'s belief unless `speaker` is known unreliable.
    /// - If `listener` is `None` and `dictionary_locked == false`, fuses all speakers' latest
    ///   trust-discounted claims into `WorldTruth`, setting `conflict_detected = true` and high
    ///   `uncertainty` when equal-trust speakers contradict.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_testimony(
        &mut self,
        speaker: ConceptId,
        listener: Option<ConceptId>,
        subject: ConceptId,
        relation: SemanticRelationKind,
        claimed_target: ConceptId,
        epoch: u64,
        dictionary_locked: bool,
    ) {
        self.known_agents.insert(speaker);
        let sp_trust = self
            .trust_profiles
            .entry(speaker)
            .or_insert_with(|| AgentTrustProfile::new(speaker, epoch))
            .clone();

        let speaker_self_op = SubjectiveOpinion::from_evidence(6.0, 0.0, 2.0, 0.5);
        self.set_scoped_belief(
            BeliefScope::Agent(speaker),
            subject,
            relation,
            claimed_target,
            speaker_self_op,
            epoch,
            Some(speaker),
        );

        let claims = self.speaker_claims.entry((subject, relation)).or_default();
        if let Some(existing) = claims.iter_mut().find(|(sp, _, _)| *sp == speaker) {
            existing.1 = claimed_target;
            existing.2 = epoch;
        } else {
            claims.push((speaker, claimed_target, epoch));
        }

        if let Some(l) = listener {
            self.known_agents.insert(l);
            if !sp_trust.is_unreliable() {
                let discounted = speaker_self_op.discount(&sp_trust.trust_opinion());
                // Boost slightly for neutral in-story testimony so valid communication updates cleanly.
                let listener_op = SubjectiveOpinion::new_clamped(
                    discounted.belief.max(0.55),
                    discounted.disbelief,
                    (1.0 - discounted.belief.max(0.55) - discounted.disbelief).max(0.05),
                    0.5,
                );
                self.set_scoped_belief(
                    BeliefScope::Agent(l),
                    subject,
                    relation,
                    claimed_target,
                    listener_op,
                    epoch,
                    Some(speaker),
                );
                self.set_scoped_belief(
                    BeliefScope::NestedAgent {
                        holder: speaker,
                        about: l,
                    },
                    subject,
                    relation,
                    claimed_target,
                    listener_op,
                    epoch,
                    Some(speaker),
                );
            }
            return;
        }

        // Direct claim addressed to Neuroaxis: never override foundational Dictionary facts.
        if dictionary_locked {
            return;
        }

        // Fuse all speakers' trust-discounted opinions per candidate target.
        let snapshot_claims = self
            .speaker_claims
            .get(&(subject, relation))
            .cloned()
            .unwrap_or_default();
        let mut by_target: HashMap<ConceptId, SubjectiveOpinion> = HashMap::new();
        for (sp, tgt, _) in snapshot_claims {
            let prof = self
                .trust_profiles
                .get(&sp)
                .cloned()
                .unwrap_or_else(|| AgentTrustProfile::new(sp, epoch));
            if prof.is_unreliable() {
                // Unreliable/deceptive speaker's testimony is heavily discounted.
                let weak = SubjectiveOpinion::from_evidence(0.5, 0.0, 2.0, 0.5)
                    .discount(&prof.trust_opinion());
                by_target
                    .entry(tgt)
                    .and_modify(|acc| *acc = acc.cumulative_fuse(&weak))
                    .or_insert(weak);
            } else {
                let disc = SubjectiveOpinion::from_evidence(6.0, 0.0, 2.0, 0.5)
                    .discount(&prof.trust_opinion());
                by_target
                    .entry(tgt)
                    .and_modify(|acc| *acc = acc.cumulative_fuse(&disc))
                    .or_insert(disc);
            }
        }

        let mut ranked: Vec<(ConceptId, SubjectiveOpinion)> = by_target.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.belief
                .partial_cmp(&a.1.belief)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.0.cmp(&b.0.0))
        });

        if let Some((best_tgt, best_op)) = ranked.first().copied() {
            let second_b = ranked.get(1).map(|(_, op)| op.belief).unwrap_or(0.0);
            let conflict = ranked.len() >= 2 && (best_op.belief - second_b) < 0.15;
            let final_op = if conflict {
                // Equal-trust conflicting testimony -> high epistemic uncertainty so SelfModel abstains.
                SubjectiveOpinion::new_clamped(0.11, 0.11, 0.78, 0.5)
            } else {
                // One trusted source clearly dominates: use projected trust-supported belief so
                // corroborated speakers clear the SelfModel Answer threshold cleanly.
                let net_b = (best_op.projected_probability() - second_b * 0.5).clamp(0.62, 0.95);
                SubjectiveOpinion::new_clamped(net_b, 0.0, 1.0 - net_b, 0.5)
            };
            let initial_target = self
                .world_truth
                .get(&(subject, relation))
                .map(|e| e.initial_target)
                .unwrap_or(best_tgt);
            self.world_truth.insert(
                (subject, relation),
                WorldTruthEntry {
                    target: best_tgt,
                    initial_target,
                    opinion: final_op,
                    observed_epoch: epoch,
                    conflict_detected: conflict,
                },
            );
        }
    }

    /// Records direct ground-truth observation for `(subject, relation) == true_target` and updates
    /// every speaker's [`AgentTrustProfile`] (corroborating accurate speakers and refuting wrong ones).
    pub fn verify_ground_truth(
        &mut self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        true_target: ConceptId,
        epoch: u64,
    ) {
        let direct_op = SubjectiveOpinion::from_evidence(9.0, 0.0, 1.0, 0.5);
        let initial_target = self
            .world_truth
            .get(&(subject, relation))
            .map(|e| e.initial_target)
            .unwrap_or(true_target);
        self.world_truth.insert(
            (subject, relation),
            WorldTruthEntry {
                target: true_target,
                initial_target,
                opinion: direct_op,
                observed_epoch: epoch,
                conflict_detected: false,
            },
        );

        let claims = self
            .speaker_claims
            .get(&(subject, relation))
            .cloned()
            .unwrap_or_default();
        for (speaker, claimed, _) in claims {
            let prof = self
                .trust_profiles
                .entry(speaker)
                .or_insert_with(|| AgentTrustProfile::new(speaker, epoch));
            if claimed == true_target {
                prof.record_corroboration(1.0, epoch);
            } else {
                prof.record_refutation(1.0, epoch);
            }
        }
    }

    /// Queries a scoped belief (`World`, `Agent`, or `NestedAgent`) with staleness decay applied.
    pub fn query_belief(
        &self,
        scope: BeliefScope,
        subject: ConceptId,
        relation: SemanticRelationKind,
        now_epoch: u64,
        half_life_epochs: f32,
    ) -> Option<(ConceptId, SubjectiveOpinion, bool)> {
        match scope {
            BeliefScope::World => self.query_world_truth(subject, relation, now_epoch, half_life_epochs),
            BeliefScope::Agent(_) | BeliefScope::NestedAgent { .. } => {
                let entry = self.scoped_beliefs.get(&(scope, subject, relation))?;
                let elapsed = now_epoch.saturating_sub(entry.observed_epoch);
                let decayed = entry.opinion.staleness_decay(elapsed, half_life_epochs);
                Some((entry.target, decayed, false))
            }
        }
    }

    /// Queries `WorldTruth` for `(subject, relation)` with staleness decay and conflict flag.
    pub fn query_world_truth(
        &self,
        subject: ConceptId,
        relation: SemanticRelationKind,
        now_epoch: u64,
        half_life_epochs: f32,
    ) -> Option<(ConceptId, SubjectiveOpinion, bool)> {
        let entry = self.world_truth.get(&(subject, relation))?;
        let elapsed = now_epoch.saturating_sub(entry.observed_epoch);
        let decayed = entry.opinion.staleness_decay(elapsed, half_life_epochs);
        Some((entry.target, decayed, entry.conflict_detected))
    }

    /// Returns the earliest observed location of `object` (for ToMi memory-control queries).
    pub fn query_initial_location(&self, object: ConceptId) -> Option<ConceptId> {
        self.world_truth
            .get(&(object, SemanticRelationKind::LocatedIn))
            .map(|e| e.initial_target)
    }

    /// Returns a speaker's [`AgentTrustProfile`] if tracked.
    pub fn trust_profile(&self, agent: ConceptId) -> Option<&AgentTrustProfile> {
        self.trust_profiles.get(&agent)
    }

    /// Registers an agent `ConceptId` in `known_agents` without assigning any string label (`M79`).
    pub fn register_agent(&mut self, agent: ConceptId) {
        self.known_agents.insert(agent);
    }

    /// Returns a mutable handle to a speaker's [`AgentTrustProfile`] (creating a neutral prior if absent).
    pub fn trust_profile_mut(&mut self, agent: ConceptId, epoch: u64) -> &mut AgentTrustProfile {
        self.trust_profiles
            .entry(agent)
            .or_insert_with(|| AgentTrustProfile::new(agent, epoch))
    }

    /// Records a heard-prosody observation for `speaker` (capped at the latest 16 entries, `M80`).
    /// Strictly ToM-only — never routed into `AffectModule` (invariant 4).
    pub fn observe_speaker_prosody(
        &mut self,
        speaker: ConceptId,
        obs: ProsodyObservation,
        epoch: u64,
    ) {
        self.known_agents.insert(speaker);
        let hist = self.speaker_prosody.entry(speaker).or_default();
        if hist.len() >= 16 {
            hist.remove(0);
        }
        hist.push((epoch, obs));
    }

    /// Returns the most recent heard-prosody observation recorded for `speaker` (`M80`).
    pub fn latest_speaker_prosody(&self, speaker: ConceptId) -> Option<&ProsodyObservation> {
        self.speaker_prosody
            .get(&speaker)
            .and_then(|v| v.last())
            .map(|(_, obs)| obs)
    }

    /// Records explicit consent (or revocation) for optional speaker-conditioned voice imitation (`M88`).
    pub fn record_voice_imitation_consent(
        &mut self,
        speaker_id: ConceptId,
        granted: bool,
        disclosure_required: bool,
        epoch: u64,
        note: impl Into<String>,
    ) {
        self.voice_imitation_consents.insert(
            speaker_id,
            VoiceImitationConsent {
                speaker_id,
                granted,
                disclosure_required,
                recorded_epoch: epoch,
                note: note.into(),
            },
        );
    }

    /// Revokes any previously granted voice-imitation consent for `speaker_id` (`M88`).
    pub fn revoke_voice_imitation_consent(&mut self, speaker_id: ConceptId, epoch: u64) {
        self.voice_imitation_consents
            .entry(speaker_id)
            .and_modify(|c| {
                c.granted = false;
                c.recorded_epoch = epoch;
            })
            .or_insert(VoiceImitationConsent {
                speaker_id,
                granted: false,
                disclosure_required: true,
                recorded_epoch: epoch,
                note: "revoked".to_string(),
            });
    }

    /// Returns the recorded voice-imitation consent entry for `speaker_id`, if any (`M88`).
    pub fn voice_imitation_consent(
        &self,
        speaker_id: ConceptId,
    ) -> Option<&VoiceImitationConsent> {
        self.voice_imitation_consents.get(&speaker_id)
    }

    /// Returns `true` iff explicit consent is recorded with `granted == true` (`M88`).
    pub fn has_voice_imitation_consent(&self, speaker_id: ConceptId) -> bool {
        self.voice_imitation_consents
            .get(&speaker_id)
            .is_some_and(|c| c.granted)
    }

    /// Transfers all epistemic state (`known_agents`, `trust_profiles`, `speaker_claims`,
    /// `agent_locations`, and `scoped_beliefs`) from `from` to `to` when two nameless
    /// speaker `ConceptId`s unify during sleep (`M79`).
    pub fn remap_agent_id(&mut self, from: ConceptId, to: ConceptId) {
        if from == to {
            return;
        }
        if self.known_agents.remove(&from) {
            self.known_agents.insert(to);
        }
        if let Some(loc) = self.agent_locations.remove(&from) {
            self.agent_locations.entry(to).or_insert(loc);
        }
        if let Some(src_prof) = self.trust_profiles.remove(&from) {
            self.trust_profiles
                .entry(to)
                .and_modify(|dst| {
                    dst.corroborated += src_prof.corroborated;
                    dst.refuted += src_prof.refuted;
                    dst.last_updated_epoch = dst.last_updated_epoch.max(src_prof.last_updated_epoch);
                })
                .or_insert_with(|| AgentTrustProfile {
                    agent: to,
                    corroborated: src_prof.corroborated,
                    refuted: src_prof.refuted,
                    last_updated_epoch: src_prof.last_updated_epoch,
                });
        }
        for claims in self.speaker_claims.values_mut() {
            for entry in claims.iter_mut() {
                if entry.0 == from {
                    entry.0 = to;
                }
            }
            // Keep the most recent claim per speaker if both ids appeared for the same key.
            let mut deduped: Vec<SpeakerClaim> = Vec::with_capacity(claims.len());
            for c in claims.drain(..) {
                if let Some(existing) = deduped.iter_mut().find(|e| e.0 == c.0) {
                    if c.2 >= existing.2 {
                        *existing = c;
                    }
                } else {
                    deduped.push(c);
                }
            }
            *claims = deduped;
        }
        let old_beliefs = std::mem::take(&mut self.scoped_beliefs);
        for ((scope, subj, rel), mut entry) in old_beliefs {
            let new_scope = match scope {
                BeliefScope::Agent(a) if a == from => BeliefScope::Agent(to),
                BeliefScope::NestedAgent { holder, about } => BeliefScope::NestedAgent {
                    holder: if holder == from { to } else { holder },
                    about: if about == from { to } else { about },
                },
                other => other,
            };
            entry.scope = new_scope;
            if entry.source_agent == Some(from) {
                entry.source_agent = Some(to);
            }
            self.scoped_beliefs
                .entry((new_scope, subj, rel))
                .and_modify(|existing| {
                    if entry.observed_epoch >= existing.observed_epoch {
                        *existing = entry.clone();
                    }
                })
                .or_insert(entry);
        }
        if let Some(src_p) = self.speaker_prosody.remove(&from) {
            let dst = self.speaker_prosody.entry(to).or_default();
            dst.extend(src_p);
            dst.sort_by_key(|(ep, _)| *ep);
            if dst.len() > 16 {
                let drop_n = dst.len() - 16;
                dst.drain(0..drop_n);
            }
        }
        if let Some(mut src_c) = self.voice_imitation_consents.remove(&from) {
            src_c.speaker_id = to;
            self.voice_imitation_consents
                .entry(to)
                .and_modify(|dst| {
                    if src_c.recorded_epoch >= dst.recorded_epoch {
                        *dst = src_c.clone();
                    }
                })
                .or_insert(src_c);
        }
        if let Some(known) = self.agent_known_concepts.remove(&from) {
            self.agent_known_concepts
                .entry(to)
                .or_default()
                .extend(known);
        }
        if let Some(unknown) = self.agent_unknown_concepts.remove(&from) {
            let dst = self.agent_unknown_concepts.entry(to).or_default();
            for c in unknown {
                if !self
                    .agent_known_concepts
                    .get(&to)
                    .is_some_and(|k| k.contains(&c))
                {
                    dst.insert(c);
                }
            }
        }
    }

    /// Records that `agent` explicitly knows the label/meaning of `concept` (`M125-1` ToM).
    pub fn record_agent_knows_concept(&mut self, agent: ConceptId, concept: ConceptId) {
        self.known_agents.insert(agent);
        if let Some(unknown) = self.agent_unknown_concepts.get_mut(&agent) {
            unknown.remove(&concept);
            if unknown.is_empty() {
                self.agent_unknown_concepts.remove(&agent);
            }
        }
        self.agent_known_concepts
            .entry(agent)
            .or_default()
            .insert(concept);
    }

    /// Records that `agent` explicitly lacks knowledge of `concept` (`M125-1` ToM).
    pub fn record_agent_lacks_concept(&mut self, agent: ConceptId, concept: ConceptId) {
        self.known_agents.insert(agent);
        if let Some(known) = self.agent_known_concepts.get_mut(&agent) {
            known.remove(&concept);
            if known.is_empty() {
                self.agent_known_concepts.remove(&agent);
            }
        }
        self.agent_unknown_concepts
            .entry(agent)
            .or_default()
            .insert(concept);
    }

    /// Queries whether `agent` knows `concept` (`M125-1` ToM-gated `ThoughtIR` unfolding).
    ///
    /// Returns `Some(false)` if explicitly marked unknown, `Some(true)` if explicitly marked
    /// known or referenced by a confident scoped belief (`belief >= 0.45`) for `agent`, and
    /// `None` if unobserved.
    pub fn agent_knows_concept(&self, agent: ConceptId, concept: ConceptId) -> Option<bool> {
        if self
            .agent_unknown_concepts
            .get(&agent)
            .is_some_and(|s| s.contains(&concept))
        {
            return Some(false);
        }
        if self
            .agent_known_concepts
            .get(&agent)
            .is_some_and(|s| s.contains(&concept))
        {
            return Some(true);
        }
        let target_scope = BeliefScope::Agent(agent);
        if self.scoped_beliefs.values().any(|entry| {
            entry.scope == target_scope
                && entry.opinion.belief >= 0.45
                && (entry.subject == concept || entry.target == concept)
        }) {
            return Some(true);
        }
        None
    }

    /// Projects live DEL / Subjective Logic / `M80` prosody / `SelfModel` state for
    /// `(speaker, subject, relation)` into a pure-domain [`EpistemicEpisode`] (`M148-2`,
    /// **zero `AffectModule` reads**).
    #[allow(clippy::too_many_arguments)]
    pub fn to_epistemic_episode(
        &self,
        episode_id: u64,
        speaker: ConceptId,
        listener: Option<ConceptId>,
        subject: ConceptId,
        relation: SemanticRelationKind,
        self_model: Option<&SelfModel>,
        causal_intent_edges: Vec<(ConceptId, SemanticRelationKind, ConceptId)>,
    ) -> EpistemicEpisode {
        let mut world_facts = Vec::new();
        let mut container_transparent = false;
        let mut speaker_room = self.agent_locations.get(&speaker).copied();
        if let Some(wt) = self.world_truth.get(&(subject, relation)) {
            world_facts.push(EpistemicWorldFact {
                subject,
                relation,
                target: wt.target,
                opinion: wt.opinion,
                conflict_detected: wt.conflict_detected,
            });
            if self.transparent_containers.contains(&wt.target)
                || self.transparent_containers.contains(&wt.initial_target)
            {
                container_transparent = true;
            }
            if let Some(c_room) = self.container_rooms.get(&wt.target) {
                if speaker_room.is_none() {
                    speaker_room = None;
                } else if speaker_room != Some(*c_room) {
                    // Speaker is outside the room containing the target container.
                }
            }
        }
        let agent_exited_room = self
            .world_truth
            .get(&(subject, relation))
            .and_then(|wt| self.container_rooms.get(&wt.target))
            .is_some_and(|c_room| speaker_room != Some(*c_room));

        let mut scoped_beliefs = Vec::new();
        let mut by_target_agents: HashMap<ConceptId, BTreeSet<ConceptId>> = HashMap::new();
        let mut echo_propagation = false;
        for entry in self.scoped_beliefs.values() {
            if entry.subject == subject && entry.relation == relation {
                if entry.source_agent.is_some() && entry.source_agent != Some(speaker) {
                    echo_propagation = true;
                }
                if let BeliefScope::Agent(ag) = entry.scope {
                    by_target_agents.entry(entry.target).or_default().insert(ag);
                }
                scoped_beliefs.push(EpistemicBeliefRecord {
                    scope: entry.scope,
                    subject: entry.subject,
                    relation: entry.relation,
                    target: entry.target,
                    opinion: entry.opinion,
                    source_agent: entry.source_agent,
                });
            }
        }
        let multi_agent_consensus = by_target_agents.values().any(|s| s.len() >= 2);

        let mut claims = Vec::new();
        if let Some(list) = self.speaker_claims.get(&(subject, relation)) {
            for &(sp, tgt, ep) in list {
                claims.push(EpistemicClaimRecord {
                    speaker: sp,
                    listener: if sp == speaker { listener } else { Some(speaker) },
                    subject,
                    relation,
                    claimed_target: tgt,
                    observed_epoch: ep,
                });
            }
        }

        let trust_profiles: Vec<AgentTrustProfile> = self.trust_profiles.values().cloned().collect();
        let prosody_arousal_delta = self
            .speaker_prosody
            .get(&speaker)
            .and_then(|list| list.last())
            .map(|(_, obs)| obs.arousal.abs())
            .unwrap_or(0.0);
        let (failed_cal, _inactive_caps) = self_model
            .map(SelfModel::abstention_gap_summary)
            .unwrap_or((0, 0));
        let unk_count = self
            .agent_unknown_concepts
            .values()
            .map(BTreeSet::len)
            .sum::<usize>();
        let self_model_gap_count = failed_cal.saturating_add(unk_count);
        let self_model_uncertainty = self
            .world_truth
            .get(&(subject, relation))
            .map(|wt| wt.opinion.uncertainty)
            .unwrap_or(if self_model_gap_count > 0 { 0.65 } else { 0.15 });
        let agent_observed_truth = match (
            self.scoped_beliefs
                .get(&(BeliefScope::Agent(speaker), subject, relation)),
            self.world_truth.get(&(subject, relation)),
        ) {
            (Some(b), Some(wt)) => b.target == wt.target && b.source_agent.is_none(),
            _ => container_transparent || !agent_exited_room,
        };

        EpistemicEpisode {
            id: episode_id,
            speaker,
            listener,
            subject,
            relation,
            world_facts,
            scoped_beliefs,
            claims,
            trust_profiles,
            causal_intent_edges,
            prosody_arousal_delta,
            self_model_gap_count,
            self_model_uncertainty,
            agent_exited_room,
            container_transparent,
            agent_observed_truth,
            multi_agent_consensus,
            echo_propagation,
        }
    }

    /// Deterministically enumerates all active `(speaker, subject, relation)` scenarios in
    /// [`EpistemicWorldState`] as [`EpistemicEpisode`]s (`M148-2`, zero `AffectModule` reads).
    pub fn extract_epistemic_episodes(
        &self,
        self_model: Option<&SelfModel>,
        causal_intent_edges: &[(ConceptId, SemanticRelationKind, ConceptId)],
    ) -> Vec<EpistemicEpisode> {
        let mut keys: BTreeMap<(ConceptId, ConceptId, u8), SemanticRelationKind> = BTreeMap::new();
        for entry in self.scoped_beliefs.values() {
            if let BeliefScope::Agent(ag) = entry.scope {
                keys.insert((ag, entry.subject, entry.relation as u8), entry.relation);
            }
        }
        for (&(subj, rel), claims) in &self.speaker_claims {
            for &(sp, _, _) in claims {
                keys.insert((sp, subj, rel as u8), rel);
            }
        }
        let mut agents: Vec<ConceptId> = self.known_agents.iter().copied().collect();
        agents.sort_by_key(|c| c.0);
        let mut out = Vec::with_capacity(keys.len());
        for (idx, ((sp, subj, _), rel)) in keys.into_iter().enumerate() {
            let listener = agents.iter().copied().find(|&a| a != sp);
            out.push(self.to_epistemic_episode(
                (idx as u64) + 1,
                sp,
                listener,
                subj,
                rel,
                self_model,
                causal_intent_edges.to_vec(),
            ));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn set_scoped_belief(
        &mut self,
        scope: BeliefScope,
        subject: ConceptId,
        relation: SemanticRelationKind,
        target: ConceptId,
        opinion: SubjectiveOpinion,
        observed_epoch: u64,
        source_agent: Option<ConceptId>,
    ) {
        self.scoped_beliefs.insert(
            (scope, subject, relation),
            AgentBeliefEntry {
                scope,
                subject,
                relation,
                target,
                opinion,
                observed_epoch,
                source_agent,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn del_sally_anne_first_and_second_order_plus_ullman_alterations() {
        let mut st = EpistemicWorldState::default();
        let sally = ConceptId(1);
        let anne = ConceptId(2);
        let room = ConceptId(10);
        let marble = ConceptId(20);
        let basket = ConceptId(30);
        let box_c = ConceptId(31);

        // Classic Sally-Anne: both in room, Sally puts marble in basket, Sally leaves, Anne moves marble to box.
        st.observe_agent_enter(sally, room, 1);
        st.observe_agent_enter(anne, room, 1);
        st.observe_object_event(Some(sally), marble, basket, Some(room), false, 2);
        st.observe_agent_exit(sally, 3);
        st.observe_object_event(Some(anne), marble, box_c, Some(room), false, 4);

        // 1st-order false belief: Sally still thinks basket; Anne and World know box.
        assert_eq!(
            st.query_belief(BeliefScope::Agent(sally), marble, SemanticRelationKind::LocatedIn, 5, 50.0)
                .map(|x| x.0),
            Some(basket)
        );
        assert_eq!(
            st.query_belief(BeliefScope::Agent(anne), marble, SemanticRelationKind::LocatedIn, 5, 50.0)
                .map(|x| x.0),
            Some(box_c)
        );
        assert_eq!(
            st.query_world_truth(marble, SemanticRelationKind::LocatedIn, 5, 50.0)
                .map(|x| x.0),
            Some(box_c)
        );
        assert_eq!(st.query_initial_location(marble), Some(basket));

        // 2nd-order: Anne knows Sally thinks basket; Sally thinks Anne still thinks basket!
        assert_eq!(
            st.query_belief(
                BeliefScope::NestedAgent {
                    holder: anne,
                    about: sally
                },
                marble,
                SemanticRelationKind::LocatedIn,
                5,
                50.0
            )
            .map(|x| x.0),
            Some(basket)
        );
        assert_eq!(
            st.query_belief(
                BeliefScope::NestedAgent {
                    holder: sally,
                    about: anne
                },
                marble,
                SemanticRelationKind::LocatedIn,
                5,
                50.0
            )
            .map(|x| x.0),
            Some(basket)
        );

        // Ullman communication rule: Anne tells Sally -> Sally updates to box.
        st.observe_testimony(
            anne,
            Some(sally),
            marble,
            SemanticRelationKind::LocatedIn,
            box_c,
            6,
            false,
        );
        assert_eq!(
            st.query_belief(BeliefScope::Agent(sally), marble, SemanticRelationKind::LocatedIn, 7, 50.0)
                .map(|x| x.0),
            Some(box_c)
        );
    }

    #[test]
    fn conflicting_speakers_and_epistemic_vigilance_trust_calibration() {
        let mut st = EpistemicWorldState::default();
        let alice = ConceptId(1);
        let bob = ConceptId(2);
        let key = ConceptId(10);
        let drawer = ConceptId(20);
        let table = ConceptId(21);

        // Equal-trust conflicting speakers: both attributed beliefs preserved, WorldTruth flags conflict.
        st.observe_testimony(alice, None, key, SemanticRelationKind::LocatedIn, drawer, 1, false);
        st.observe_testimony(bob, None, key, SemanticRelationKind::LocatedIn, table, 2, false);

        assert_eq!(
            st.query_belief(BeliefScope::Agent(alice), key, SemanticRelationKind::LocatedIn, 3, 50.0)
                .map(|x| x.0),
            Some(drawer)
        );
        assert_eq!(
            st.query_belief(BeliefScope::Agent(bob), key, SemanticRelationKind::LocatedIn, 3, 50.0)
                .map(|x| x.0),
            Some(table)
        );
        let (_, world_op, conflict) = st
            .query_world_truth(key, SemanticRelationKind::LocatedIn, 3, 50.0)
            .expect("world truth");
        assert!(conflict, "equal-trust disagreement must flag conflict");
        assert!(world_op.uncertainty >= 0.65);

        // Ground truth corroborates Alice & refutes Bob (3 rounds -> Bob becomes unreliable).
        for ep in 4..7u64 {
            let item = ConceptId(100 + ep as u32);
            let good = ConceptId(200);
            let bad = ConceptId(201);
            st.observe_testimony(alice, None, item, SemanticRelationKind::LocatedIn, good, ep, false);
            st.observe_testimony(bob, None, item, SemanticRelationKind::LocatedIn, bad, ep, false);
            st.verify_ground_truth(item, SemanticRelationKind::LocatedIn, good, ep);
        }
        assert!(!st.trust_profile(alice).expect("alice").is_unreliable());
        assert!(st.trust_profile(bob).expect("bob").is_unreliable());

        // On a new disagreement, WorldTruth trusts Alice over unreliable Bob, while preserving Bob's claim.
        let coin = ConceptId(300);
        let jar = ConceptId(301);
        let cup = ConceptId(302);
        st.observe_testimony(alice, None, coin, SemanticRelationKind::LocatedIn, jar, 10, false);
        st.observe_testimony(bob, None, coin, SemanticRelationKind::LocatedIn, cup, 10, false);
        let (wt, _, conflict2) = st
            .query_world_truth(coin, SemanticRelationKind::LocatedIn, 11, 50.0)
            .expect("world truth");
        assert_eq!(wt, jar);
        assert!(!conflict2);
        assert_eq!(
            st.query_belief(BeliefScope::Agent(bob), coin, SemanticRelationKind::LocatedIn, 11, 50.0)
                .map(|x| x.0),
            Some(cup)
        );
    }

    #[test]
    fn epistemic_world_state_roundtrips_through_memory_cbor_v4() {
        let mut mem = crate::AssociativeMemory::new(16);
        let alice = ConceptId(11);
        let bob = ConceptId(12);
        let ball = ConceptId(13);
        let box_c = ConceptId(14);
        let room = ConceptId(15);
        mem.epistemic_state_mut().observe_agent_enter(alice, room, 1);
        mem.epistemic_state_mut()
            .observe_object_event(Some(alice), ball, box_c, Some(room), true, 2);
        mem.epistemic_state_mut()
            .trust_profile_mut(bob, 3)
            .record_refutation(2.0, 3);

        let path = std::env::temp_dir().join("neuroaxis_test_m62_epistemic_cbor.cbor");
        mem.save_cbor(&path).expect("save cbor");
        let loaded = crate::AssociativeMemory::load_cbor(&path).expect("load cbor");
        let _ = std::fs::remove_file(&path);

        assert!(loaded.epistemic_state().is_container_transparent(box_c));
        assert_eq!(
            loaded
                .epistemic_state()
                .query_belief(BeliefScope::Agent(alice), ball, SemanticRelationKind::LocatedIn, 4, 50.0)
                .map(|x| x.0),
            Some(box_c)
        );
        assert!(
            loaded
                .epistemic_state()
                .trust_profile(bob)
                .expect("bob")
                .is_unreliable()
        );
    }

    #[test]
    fn procedural_skill_library_roundtrips_through_memory_cbor_v4() {
        use neuroaxis_core::{GroundedActionStep, GroundedAtom};
        let mut mem = crate::AssociativeMemory::new(16);
        let trace = vec![
            GroundedActionStep {
                action_kind: ConceptId(1),
                args: vec![ConceptId(10), ConceptId(20)],
                pre: vec![GroundedAtom { predicate: ConceptId(100), args: vec![ConceptId(10)] }],
                add: vec![GroundedAtom { predicate: ConceptId(101), args: vec![ConceptId(20)] }],
                del: vec![],
            },
            GroundedActionStep {
                action_kind: ConceptId(2),
                args: vec![ConceptId(20)],
                pre: vec![GroundedAtom { predicate: ConceptId(101), args: vec![ConceptId(20)] }],
                add: vec![GroundedAtom { predicate: ConceptId(102), args: vec![ConceptId(20)] }],
                del: vec![],
            },
        ];
        let sid = mem
            .concept_programs_mut()
            .compile_trace_to_skill("cbor_test_skill", &trace, 1)
            .expect("compile");
        let path = std::env::temp_dir().join("neuroaxis_test_m63_skills_cbor.cbor");
        mem.save_cbor(&path).expect("save cbor");
        let loaded = crate::AssociativeMemory::load_cbor(&path).expect("load cbor");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.concept_programs().procedural_skill_count(), 1);
        assert!(loaded.concept_programs().skill_by_id(sid).is_some());
    }
}
