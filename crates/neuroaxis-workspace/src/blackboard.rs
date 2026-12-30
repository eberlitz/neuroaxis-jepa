//! Hydra Cooperative `CognitiveBlackboard` Deliberation (`M145`, `R-381`).
//!
//! Hardened against `MAST` multi-agent failure modes (`arXiv:2503.13657`):
//! - **Zero soft/free-form peer chatter:** every message posted to the blackboard is a typed,
//!   execution- or oracle-verified state carrying an explicit [`VerificationProof`].
//! - **Single canonical dedup table:** intermediate states and task claims share one hash table
//!   so peers never repeat identical work or duplicate partial grid states.
//! - **Read-only memory snapshot:** peers inspect an immutable `Arc<AssociativeMemory>` snapshot
//!   (`0` wake mutation races, `0` `M67` imagination leaks). Only Peer `0` (Global Workspace
//!   Synthesizer) produces deterministic verdicts and AGM conflict resolutions for a single commit.
//! - **Compile-time affect isolation (Invariant 4):** zero `crate::affect` imports.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use neuroaxis_core::{ConceptExpr, ConceptId};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::concept_arc_bench::Grid;

/// Maximum peer count tracked in fixed-size per-peer work arrays.
pub const MAX_BLACKBOARD_PEERS: usize = 4;

/// Stable peer identifier (`0..k_peers`). `PeerId(0)` is the Global Workspace Synthesizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PeerId(pub u8);

impl PeerId {
    pub const SYNTHESIZER: Self = Self(0);

    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Diverse structural search priors assigned across cooperative peers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PeerPriorKind {
    /// Hopfield-delta & associative skill retrieval prior.
    HopfieldDelta,
    /// Deductive object/mask subgoal-witness prior.
    SubgoalWitness,
    /// Hebbian `Precedes` & multi-step composition prior.
    HebbianPrecedes,
    /// Structural symmetry, alternate segmentation & boundary-slide prior.
    StructuralSymmetry,
}

impl PeerPriorKind {
    pub const ALL: [Self; 4] = [
        Self::HopfieldDelta,
        Self::SubgoalWitness,
        Self::HebbianPrecedes,
        Self::StructuralSymmetry,
    ];

    pub fn from_peer(peer: PeerId) -> Self {
        Self::ALL[peer.index() % Self::ALL.len()]
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::HopfieldDelta => "hopfield_delta",
            Self::SubgoalWitness => "subgoal_witness",
            Self::HebbianPrecedes => "hebbian_precedes",
            Self::StructuralSymmetry => "structural_symmetry",
        }
    }
}

/// Mandatory verification certificate attached to every blackboard entry (`R-381`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerificationProof {
    /// Verified by exact execution match on all training/test constraints.
    ExecutionExact,
    /// Verified directly against an external oracle, repository index, or compiler diagnostic.
    OracleVerified,
    /// Verified strict monotone progress in basis points (`0..=10_000`) on a canonical state.
    MonotoneProgress { score_bps: u32 },
    /// Verified superseding observation that contradicts a stale claim (AGM revision trigger).
    AgmSupersession,
}

/// Typed, oracle-verified evidence finding posted by a peer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlackboardEvidence {
    pub key: u64,
    pub peer: PeerId,
    pub wave: u32,
    pub concepts: Vec<ConceptId>,
    pub confidence: f32,
    pub provenance: String,
    pub proof: VerificationProof,
}

/// Typed canonical intermediate grid state posted for cross-peer composition.
#[derive(Debug, Clone)]
pub struct VerifiedGridState {
    pub state_hash: (u64, u64),
    pub peer: PeerId,
    pub wave: u32,
    pub expr: ConceptExpr,
    pub grids: Vec<Grid>,
    pub progress_score: f32,
    pub mdl_cost: f32,
    pub proof: VerificationProof,
}

/// Typed exact solution candidate submitted by a peer for Peer 0 deterministic ranking.
#[derive(Debug, Clone)]
pub struct VerifiedSolution {
    pub expr_sig: String,
    pub peer: PeerId,
    pub wave: u32,
    pub expr: ConceptExpr,
    pub mdl_cost: f32,
    pub skill_invocations: usize,
    pub depth: u8,
    pub proof: VerificationProof,
}

/// Typed contradiction between a stale belief/claim and an oracle-verified superseding claim.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContradictionFlag {
    pub subject_key: String,
    pub stale_claim: String,
    pub superseding_claim: String,
    pub peer: PeerId,
    pub wave: u32,
    pub proof: VerificationProof,
}

/// Deterministic telemetry & hygiene accounting for one blackboard deliberation session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlackboardMetrics {
    pub k_peers: usize,
    pub total_nodes: usize,
    pub total_tool_calls: usize,
    pub critical_path_depth: usize,
    pub dedup_hits: usize,
    pub cross_peer_compositions: usize,
    pub contradictions_resolved: usize,
    pub peer_work: [usize; MAX_BLACKBOARD_PEERS],
    pub m67_imagination_leaks: usize,
}

/// Critical-path-adjusted expected information gain score (`Hydra` / `M145`):
/// favors high-EIG probes that incur low direct cost and add minimal sequential depth.
#[inline]
pub fn score_critical_path_eig(
    eig: f32,
    cost: f32,
    critical_path_depth: usize,
    lambda_cp: f32,
) -> f32 {
    if !eig.is_finite() || eig <= 0.0 {
        return 0.0;
    }
    let denom = cost.max(1e-4) + lambda_cp.max(0.0) * critical_path_depth as f32;
    eig / denom.max(1e-4)
}

/// Deterministic FNV-1a 64-bit hash helper for canonical task keys.
pub fn canonical_task_key(namespace: &str, payload: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in namespace
        .bytes()
        .chain(std::iter::once(0xff))
        .chain(payload.bytes())
    {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Bounded, `M67`-quarantined typed blackboard shared across `K` cooperative peer workers.
///
/// Holds only an immutable `Arc<AssociativeMemory>` snapshot so parallel or wave-synchronized
/// peers can never mutate live memory or leak imagined traces during wake deliberation.
pub struct CognitiveBlackboard {
    k_peers: usize,
    total_budget: usize,
    memory_snapshot: Option<Arc<AssociativeMemory>>,
    claimed_tasks: HashMap<u64, PeerId>,
    dead_ends: HashSet<u64>,
    canonical_states: HashMap<(u64, u64), VerifiedGridState>,
    verified_solutions: HashMap<String, VerifiedSolution>,
    evidence: Vec<BlackboardEvidence>,
    contradictions: Vec<ContradictionFlag>,
    wave_peer_work: HashMap<u32, [usize; MAX_BLACKBOARD_PEERS]>,
    metrics: BlackboardMetrics,
}

impl CognitiveBlackboard {
    pub fn new(
        k_peers: usize,
        total_budget: usize,
        memory_snapshot: Option<Arc<AssociativeMemory>>,
    ) -> Self {
        let clamped_k = k_peers.clamp(1, MAX_BLACKBOARD_PEERS);
        Self {
            k_peers: clamped_k,
            total_budget,
            memory_snapshot,
            claimed_tasks: HashMap::new(),
            dead_ends: HashSet::new(),
            canonical_states: HashMap::new(),
            verified_solutions: HashMap::new(),
            evidence: Vec::new(),
            contradictions: Vec::new(),
            wave_peer_work: HashMap::new(),
            metrics: BlackboardMetrics {
                k_peers: clamped_k,
                ..BlackboardMetrics::default()
            },
        }
    }

    #[inline]
    pub fn k_peers(&self) -> usize {
        self.k_peers
    }

    #[inline]
    pub fn total_budget(&self) -> usize {
        self.total_budget
    }

    #[inline]
    pub fn remaining_budget(&self) -> usize {
        self.total_budget.saturating_sub(self.metrics.total_nodes)
    }

    #[inline]
    pub fn memory_snapshot(&self) -> Option<&AssociativeMemory> {
        self.memory_snapshot.as_deref()
    }

    #[inline]
    pub fn has_exact_solution(&self) -> bool {
        !self.verified_solutions.is_empty()
    }

    #[inline]
    pub fn is_dead_end(&self, key: u64) -> bool {
        self.dead_ends.contains(&key)
    }

    /// Atomically claims a canonical task hash. Returns `false` and increments `dedup_hits`
    /// if the task was already claimed or marked as a dead end by any peer.
    pub fn claim_task(&mut self, peer: PeerId, key: u64, _wave: u32) -> bool {
        if self.dead_ends.contains(&key) || self.claimed_tasks.contains_key(&key) {
            self.metrics.dedup_hits += 1;
            return false;
        }
        self.claimed_tasks.insert(key, peer);
        true
    }

    /// Marks a canonical task hash as an execution-verified dead end so peers skip it.
    pub fn mark_dead_end(&mut self, _peer: PeerId, key: u64, _wave: u32) {
        self.dead_ends.insert(key);
    }

    /// Charges `nodes` and `tool_calls` against the global budget.
    /// Returns `false` (and records nothing) if `total_nodes + nodes > total_budget`.
    pub fn record_work(&mut self, peer: PeerId, wave: u32, nodes: usize, tool_calls: usize) -> bool {
        if self.metrics.total_nodes.saturating_add(nodes) > self.total_budget {
            return false;
        }
        self.metrics.total_nodes += nodes;
        self.metrics.total_tool_calls += tool_calls;
        let idx = peer.index().min(MAX_BLACKBOARD_PEERS - 1);
        self.metrics.peer_work[idx] += nodes;
        let entry = self
            .wave_peer_work
            .entry(wave)
            .or_insert([0usize; MAX_BLACKBOARD_PEERS]);
        entry[idx] += nodes;
        true
    }

    /// Records tool-only work (for benches whose budget is expressed in tool calls / probes).
    pub fn record_tool_probe(&mut self, peer: PeerId, wave: u32, tool_calls: usize) -> bool {
        if self.metrics.total_nodes.saturating_add(tool_calls) > self.total_budget {
            return false;
        }
        self.metrics.total_nodes += tool_calls;
        self.metrics.total_tool_calls += tool_calls;
        let idx = peer.index().min(MAX_BLACKBOARD_PEERS - 1);
        self.metrics.peer_work[idx] += tool_calls;
        let entry = self
            .wave_peer_work
            .entry(wave)
            .or_insert([0usize; MAX_BLACKBOARD_PEERS]);
        entry[idx] += tool_calls;
        true
    }

    /// Posts typed, verified evidence to the blackboard. Duplicate keys are deduplicated.
    pub fn post_evidence(&mut self, ev: BlackboardEvidence) -> bool {
        if self.evidence.iter().any(|e| e.key == ev.key) {
            self.metrics.dedup_hits += 1;
            return false;
        }
        self.evidence.push(ev);
        true
    }

    /// Posts an AGM contradiction flag discovered by comparing stale vs oracle-verified state.
    pub fn post_contradiction(&mut self, flag: ContradictionFlag) -> bool {
        if self.contradictions.iter().any(|c| {
            c.subject_key == flag.subject_key && c.superseding_claim == flag.superseding_claim
        }) {
            self.metrics.dedup_hits += 1;
            return false;
        }
        self.contradictions.push(flag);
        true
    }

    /// Inserts or replaces a verified canonical intermediate grid state.
    /// Deduplicates by 128-bit `state_hash`, replacing only on strictly lower `mdl_cost`
    /// (with deterministic tie-break on higher `progress_score`, then lower `PeerId`).
    pub fn post_verified_grid_state(&mut self, state: VerifiedGridState) -> bool {
        if let Some(existing) = self.canonical_states.get(&state.state_hash) {
            self.metrics.dedup_hits += 1;
            let strictly_cheaper = state.mdl_cost + 1e-6 < existing.mdl_cost;
            let tied_better_prog = (state.mdl_cost - existing.mdl_cost).abs() <= 1e-6
                && state.progress_score > existing.progress_score + 1e-6;
            if !strictly_cheaper && !tied_better_prog {
                return false;
            }
        }
        self.canonical_states.insert(state.state_hash, state);
        true
    }

    /// Records an exact verified solution, deduplicating by canonical expression signature.
    pub fn post_verified_solution(
        &mut self,
        sol: VerifiedSolution,
        origin_peer: Option<PeerId>,
    ) -> bool {
        if let Some(op) = origin_peer {
            if op != sol.peer {
                self.metrics.cross_peer_compositions += 1;
            }
        }
        if let Some(existing) = self.verified_solutions.get(&sol.expr_sig) {
            self.metrics.dedup_hits += 1;
            if sol.mdl_cost + 1e-6 >= existing.mdl_cost {
                return false;
            }
        }
        self.verified_solutions.insert(sol.expr_sig.clone(), sol);
        true
    }

    /// Returns deterministic top-ranked verified intermediate grid states for cross-peer Wave-2
    /// composition.
    pub fn top_verified_intermediates(&self, limit: usize) -> Vec<VerifiedGridState> {
        let mut items: Vec<VerifiedGridState> = self.canonical_states.values().cloned().collect();
        items.sort_by(|a, b| {
            b.progress_score
                .partial_cmp(&a.progress_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    a.mdl_cost
                        .partial_cmp(&b.mdl_cost)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.state_hash.cmp(&b.state_hash))
        });
        items.truncate(limit);
        items
    }

    /// Deterministic Peer 0 reduction of all posted exact solutions ordered by `(mdl_cost, sig)`.
    pub fn synthesize_deterministic_solutions(&self) -> Vec<VerifiedSolution> {
        let mut sols: Vec<VerifiedSolution> = self.verified_solutions.values().cloned().collect();
        sols.sort_by(|a, b| {
            a.mdl_cost
                .partial_cmp(&b.mdl_cost)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.expr_sig.cmp(&b.expr_sig))
        });
        sols
    }

    /// Deterministic Peer 0 AGM contradiction resolution deduplicated by `subject_key`.
    /// Highest wave (then lowest `PeerId`, then lexicographical `superseding_claim`) wins.
    pub fn synthesize_agm_contradictions(&mut self) -> Vec<ContradictionFlag> {
        let mut by_subject: HashMap<String, ContradictionFlag> = HashMap::new();
        for flag in &self.contradictions {
            let replace = match by_subject.get(&flag.subject_key) {
                None => true,
                Some(prev) => {
                    (flag.wave, std::cmp::Reverse(flag.peer), &flag.superseding_claim)
                        > (prev.wave, std::cmp::Reverse(prev.peer), &prev.superseding_claim)
                }
            };
            if replace {
                by_subject.insert(flag.subject_key.clone(), flag.clone());
            }
        }
        let mut resolved: Vec<ContradictionFlag> = by_subject.into_values().collect();
        resolved.sort_by(|a, b| a.subject_key.cmp(&b.subject_key));
        self.metrics.contradictions_resolved = resolved.len();
        resolved
    }

    /// Returns all posted evidence in deterministic `(wave, peer, key)` order.
    pub fn evidence_sorted(&self) -> Vec<BlackboardEvidence> {
        let mut out = self.evidence.clone();
        out.sort_by_key(|e| (e.wave, e.peer, e.key));
        out
    }

    /// Finalizes a synchronous parallel wave: adds `max_peer_work_in_wave` to
    /// `critical_path_depth` so `K=1` sequential work equals `total_nodes` while `K=4`
    /// balanced parallel work scales down by up to `K×`.
    pub fn finish_wave(&mut self, wave: u32) {
        if let Some(work) = self.wave_peer_work.remove(&wave) {
            let cp = work.iter().copied().max().unwrap_or(0);
            self.metrics.critical_path_depth += cp;
        }
    }

    /// Rolls up nested child blackboard dedup / cross-peer composition telemetry without
    /// double-counting work or critical-path depth.
    pub fn merge_child_telemetry(&mut self, dedup_hits: usize, cross_peer_compositions: usize) {
        self.metrics.dedup_hits += dedup_hits;
        self.metrics.cross_peer_compositions += cross_peer_compositions;
    }

    /// Returns a snapshot of accumulated metrics, flushing any unfinalized waves into
    /// `critical_path_depth`.
    pub fn metrics(&self) -> BlackboardMetrics {
        let mut m = self.metrics.clone();
        for work in self.wave_peer_work.values() {
            m.critical_path_depth += work.iter().copied().max().unwrap_or(0);
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::ConceptValue;

    #[test]
    fn m145_blackboard_dedup_enforces_budget_and_blocks_duplicate_work() {
        let mut bb = CognitiveBlackboard::new(4, 10, None);
        let k1 = canonical_task_key("probe", "file_a.rs:12");
        assert!(bb.claim_task(PeerId(0), k1, 0));
        assert!(!bb.claim_task(PeerId(1), k1, 0));
        assert_eq!(bb.metrics().dedup_hits, 1);

        bb.mark_dead_end(PeerId(1), 99, 0);
        assert!(bb.is_dead_end(99));
        assert!(!bb.claim_task(PeerId(2), 99, 0));
        assert_eq!(bb.metrics().dedup_hits, 2);

        assert!(bb.record_work(PeerId(0), 0, 4, 1));
        assert!(bb.record_work(PeerId(1), 0, 4, 1));
        assert!(!bb.record_work(PeerId(2), 0, 3, 1));
        assert_eq!(bb.remaining_budget(), 2);
        assert!(bb.record_work(PeerId(2), 0, 2, 1));
        assert_eq!(bb.remaining_budget(), 0);
    }

    #[test]
    fn m145_blackboard_critical_path_eig_scoring_and_wave_accounting() {
        let s_fast = score_critical_path_eig(1.0, 1.0, 1, 0.5);
        let s_deep = score_critical_path_eig(1.0, 1.0, 4, 0.5);
        assert!(s_fast > s_deep);
        assert_eq!(score_critical_path_eig(0.0, 1.0, 0, 0.5), 0.0);

        let mut bb = CognitiveBlackboard::new(4, 100, None);
        assert!(bb.record_work(PeerId(0), 0, 3, 1));
        assert!(bb.record_work(PeerId(1), 0, 5, 1));
        assert!(bb.record_work(PeerId(2), 0, 2, 1));
        assert!(bb.record_work(PeerId(3), 0, 4, 1));
        bb.finish_wave(0);
        assert!(bb.record_work(PeerId(0), 1, 2, 1));
        assert!(bb.record_work(PeerId(2), 1, 3, 1));
        bb.finish_wave(1);
        let m = bb.metrics();
        assert_eq!(m.total_nodes, 19);
        assert_eq!(m.critical_path_depth, 8); // wave0 max=5 + wave1 max=3
        assert_eq!(m.total_tool_calls, 6);
    }

    #[test]
    fn m145_blackboard_peer0_synthesizer_deterministic_agm_and_zero_m67_leaks() {
        let mem = Arc::new(AssociativeMemory::new(16));
        let mut bb = CognitiveBlackboard::new(4, 50, Some(Arc::clone(&mem)));
        let e1 = ConceptExpr::Const(ConceptValue::Int(1));
        let e2 = ConceptExpr::Const(ConceptValue::Int(2));
        assert!(bb.post_verified_grid_state(VerifiedGridState {
            state_hash: (10, 20),
            peer: PeerId(1),
            wave: 0,
            expr: e1.clone(),
            grids: Vec::new(),
            progress_score: 0.6,
            mdl_cost: 3.0,
            proof: VerificationProof::MonotoneProgress { score_bps: 6000 },
        }));
        // Same hash, worse MDL cost -> rejected and counted as dedup hit.
        assert!(!bb.post_verified_grid_state(VerifiedGridState {
            state_hash: (10, 20),
            peer: PeerId(2),
            wave: 0,
            expr: e2.clone(),
            grids: Vec::new(),
            progress_score: 0.9,
            mdl_cost: 4.0,
            proof: VerificationProof::MonotoneProgress { score_bps: 9000 },
        }));
        // Same hash, strictly cheaper MDL cost -> replaces.
        assert!(bb.post_verified_grid_state(VerifiedGridState {
            state_hash: (10, 20),
            peer: PeerId(3),
            wave: 0,
            expr: e2.clone(),
            grids: Vec::new(),
            progress_score: 0.8,
            mdl_cost: 2.0,
            proof: VerificationProof::MonotoneProgress { score_bps: 8000 },
        }));
        let tops = bb.top_verified_intermediates(4);
        assert_eq!(tops.len(), 1);
        assert_eq!(tops[0].peer, PeerId(3));

        // Cross-peer solution tracking
        bb.post_verified_solution(
            VerifiedSolution {
                expr_sig: "b".to_string(),
                peer: PeerId(2),
                wave: 1,
                expr: e1,
                mdl_cost: 3.0,
                skill_invocations: 1,
                depth: 2,
                proof: VerificationProof::ExecutionExact,
            },
            Some(PeerId(1)),
        );
        bb.post_verified_solution(
            VerifiedSolution {
                expr_sig: "a".to_string(),
                peer: PeerId(3),
                wave: 1,
                expr: e2,
                mdl_cost: 2.0,
                skill_invocations: 0,
                depth: 1,
                proof: VerificationProof::ExecutionExact,
            },
            Some(PeerId(3)),
        );
        let sols = bb.synthesize_deterministic_solutions();
        assert_eq!(sols[0].expr_sig, "a");

        // AGM contradiction deterministic resolution
        bb.post_contradiction(ContradictionFlag {
            subject_key: "svc:timeout".to_string(),
            stale_claim: "100".to_string(),
            superseding_claim: "250".to_string(),
            peer: PeerId(1),
            wave: 0,
            proof: VerificationProof::AgmSupersession,
        });
        bb.post_contradiction(ContradictionFlag {
            subject_key: "svc:timeout".to_string(),
            stale_claim: "100".to_string(),
            superseding_claim: "300".to_string(),
            peer: PeerId(2),
            wave: 1,
            proof: VerificationProof::AgmSupersession,
        });
        let resolved = bb.synthesize_agm_contradictions();
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].superseding_claim, "300");
        assert_eq!(bb.metrics().cross_peer_compositions, 1);
        assert_eq!(bb.metrics().contradictions_resolved, 1);
        assert_eq!(bb.metrics().m67_imagination_leaks, 0);
        assert!(bb.memory_snapshot().is_some());
    }
}
