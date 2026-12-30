//! Active Causal Experimentation ("Scientist Mode") and Deliberation-Cost-Aware Hierarchical
//! Symbolic Skill Planner (`M63`, `R-046`, `R-098`, `R-123`–`R-131`).

use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap, HashSet};
use std::sync::Arc;

use neuroaxis_core::{
    CausalHypothesis, CausalPosterior, ConceptId, ConceptProgramLibrary, GroundedActionStep,
    GroundedAtom, InterventionAction, SelfModel, SemanticRelationKind, cosine_similarity,
    deterministic_unit_vec, expected_information_gain, l2_normalize, select_best_intervention,
    update_causal_posterior,
};
pub use neuroaxis_core::unfold_grounded_step;
use neuroaxis_memory::{AssociativeMemory, RelationSource};

use crate::blackboard::{
    BlackboardEvidence, BlackboardMetrics, CognitiveBlackboard, PeerId, VerificationProof,
    canonical_task_key, score_critical_path_eig,
};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn next_f32_unit(rng: &mut u64) -> f32 {
    ((splitmix64(rng) >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Deterministic stochastic Structural Causal Model (SCM) sandbox for active `do()` testing.
#[derive(Debug, Clone, Copy)]
pub struct CausalLabEnv {
    pub ground_truth: CausalHypothesis,
    /// Probability that a true causal edge transmits the parent's value (default `0.88`).
    pub coupling: f32,
}

impl CausalLabEnv {
    pub fn new(ground_truth: CausalHypothesis) -> Self {
        Self {
            ground_truth,
            coupling: 0.88,
        }
    }

    /// Samples `n` passive observational `(A, B)` pairs and returns `(n00, n01, n10, n11)`.
    pub fn sample_observational(&self, n: usize, rng: &mut u64) -> (u32, u32, u32, u32) {
        let mut n00 = 0u32;
        let mut n01 = 0u32;
        let mut n10 = 0u32;
        let mut n11 = 0u32;
        for _ in 0..n {
            let (a, b) = match self.ground_truth {
                CausalHypothesis::Forward => {
                    let a = next_f32_unit(rng) < 0.5;
                    let b = if next_f32_unit(rng) < self.coupling {
                        a
                    } else {
                        !a
                    };
                    (a, b)
                }
                CausalHypothesis::Reverse => {
                    let b = next_f32_unit(rng) < 0.5;
                    let a = if next_f32_unit(rng) < self.coupling {
                        b
                    } else {
                        !b
                    };
                    (a, b)
                }
                CausalHypothesis::Confounded => {
                    let c = next_f32_unit(rng) < 0.5;
                    // Choose confounder coupling ~0.92 so P(A=B) ≈ 0.85 matches Forward/Reverse!
                    let p_c = 0.92f32;
                    let a = if next_f32_unit(rng) < p_c { c } else { !c };
                    let b = if next_f32_unit(rng) < p_c { c } else { !c };
                    (a, b)
                }
                CausalHypothesis::Independent => {
                    (next_f32_unit(rng) < 0.5, next_f32_unit(rng) < 0.5)
                }
            };
            match (a, b) {
                (false, false) => n00 += 1,
                (false, true) => n01 += 1,
                (true, false) => n10 += 1,
                (true, true) => n11 += 1,
            }
        }
        (n00, n01, n10, n11)
    }

    /// Executes a hard `do(target = set_value)` intervention, severing incoming edges into
    /// `target`, and returns the observed boolean outcome of the *other* variable.
    pub fn execute_do(&self, target_is_a: bool, set_value: bool, rng: &mut u64) -> bool {
        let coupled = matches!(
            (self.ground_truth, target_is_a),
            (CausalHypothesis::Forward, true) | (CausalHypothesis::Reverse, false)
        );
        if coupled {
            if next_f32_unit(rng) < self.coupling {
                set_value
            } else {
                !set_value
            }
        } else {
            next_f32_unit(rng) < 0.5
        }
    }
}

/// Outcome of an active causal experimentation session (`run_active_causal_experiment`).
#[derive(Debug, Clone)]
pub struct CausalExperimentOutcome {
    pub inferred: CausalHypothesis,
    pub map_prob: f32,
    pub posterior: CausalPosterior,
    pub interventions_used: usize,
    pub refused_unsafe_or_offline: usize,
    pub agm_retracted_false: bool,
}

/// Runs a budget-constrained, EIG-optimal, safety-gated active causal experiment (`ABCI` `R-125`,
/// `Hauser-Bühlmann` `R-124`, `ACDB` `R-127`) and commits the verified causal structure into
/// `AssociativeMemory` via entrenchment-aware AGM belief revision (`M36`).
#[allow(clippy::too_many_arguments)]
pub fn run_active_causal_experiment(
    memory: &mut AssociativeMemory,
    self_model: &SelfModel,
    a: ConceptId,
    b: ConceptId,
    env: &CausalLabEnv,
    candidates: &[InterventionAction],
    max_budget: usize,
    confidence_stop: f32,
    epoch: u64,
    rng: &mut u64,
) -> CausalExperimentOutcome {
    let (n00, n01, n10, n11) = env.sample_observational(60, rng);
    let mut post = CausalPosterior::from_observational_counts(n00, n01, n10, n11);

    let refused_unsafe_or_offline = candidates
        .iter()
        .filter(|c| {
            !c.safe
                || !c.manipulable
                || c.required_capability
                    .as_deref()
                    .is_some_and(|cap| !self_model.is_capability_active(cap))
        })
        .count();

    let mut used = 0usize;
    while used < max_budget {
        let (_, map_p) = post.map_hypothesis();
        if map_p >= confidence_stop {
            break;
        }
        let Some((idx, score)) = select_best_intervention(&post, candidates, self_model) else {
            break;
        };
        if score <= 1e-4 {
            break;
        }
        let act = &candidates[idx];
        let obs_other = env.execute_do(act.target_is_a, act.set_value, rng);
        post = update_causal_posterior(&post, act, obs_other);
        used += 1;
    }

    let (inferred, map_prob) = post.map_hypothesis();
    let mut agm_retracted = false;

    // Commit verified causal conclusion into AssociativeMemory via entrenchment-aware AGM revision.
    match inferred {
        CausalHypothesis::Forward => {
            memory.learn_relation_with_source(
                a,
                SemanticRelationKind::Causes,
                b,
                map_prob.clamp(0.65, 0.98),
                epoch,
                RelationSource::HumanDirect,
            );
            if memory.contradict_relation(b, Some(SemanticRelationKind::Causes), a, epoch) {
                agm_retracted = true;
            }
        }
        CausalHypothesis::Reverse => {
            memory.learn_relation_with_source(
                b,
                SemanticRelationKind::Causes,
                a,
                map_prob.clamp(0.65, 0.98),
                epoch,
                RelationSource::HumanDirect,
            );
            if memory.contradict_relation(a, Some(SemanticRelationKind::Causes), b, epoch) {
                agm_retracted = true;
            }
        }
        CausalHypothesis::Confounded | CausalHypothesis::Independent => {
            if memory.contradict_relation(a, Some(SemanticRelationKind::Causes), b, epoch) {
                agm_retracted = true;
            }
            if memory.contradict_relation(b, Some(SemanticRelationKind::Causes), a, epoch) {
                agm_retracted = true;
            }
        }
    }

    CausalExperimentOutcome {
        inferred,
        map_prob,
        posterior: post,
        interventions_used: used,
        refused_unsafe_or_offline,
        agm_retracted_false: agm_retracted,
    }
}

/// Hydra cooperative `K`-peer `CognitiveBlackboard` active causal experiment (`M145`, `R-381`).
///
/// Peers share an immutable `Arc<AssociativeMemory>` snapshot and execute up to `k_peers`
/// distinct safe, manipulable `do()` interventions per synchronous wave inside exact total
/// `max_budget`, ranked by `score_critical_path_eig`. Peer `0` applies deterministic Bayesian
/// updates and commits the final AGM-revised causal conclusion once into `memory`.
#[allow(clippy::too_many_arguments)]
pub fn run_active_causal_experiment_blackboard(
    memory: &mut AssociativeMemory,
    self_model: &SelfModel,
    a: ConceptId,
    b: ConceptId,
    env: &CausalLabEnv,
    candidates: &[InterventionAction],
    max_budget: usize,
    confidence_stop: f32,
    k_peers: usize,
    lambda_cp: f32,
    epoch: u64,
    rng: &mut u64,
) -> (CausalExperimentOutcome, BlackboardMetrics) {
    if k_peers <= 1 {
        let out = run_active_causal_experiment(
            memory,
            self_model,
            a,
            b,
            env,
            candidates,
            max_budget,
            confidence_stop,
            epoch,
            rng,
        );
        let used = out.interventions_used;
        return (
            out,
            BlackboardMetrics {
                k_peers: 1,
                total_nodes: used,
                total_tool_calls: used,
                critical_path_depth: used,
                peer_work: [used, 0, 0, 0],
                ..BlackboardMetrics::default()
            },
        );
    }

    let (n00, n01, n10, n11) = env.sample_observational(60, rng);
    let mut post = CausalPosterior::from_observational_counts(n00, n01, n10, n11);
    let refused_unsafe_or_offline = candidates
        .iter()
        .filter(|c| {
            !c.safe
                || !c.manipulable
                || c.required_capability
                    .as_deref()
                    .is_some_and(|cap| !self_model.is_capability_active(cap))
        })
        .count();

    let safe_indices: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.safe
                && c.manipulable
                && c.required_capability
                    .as_deref()
                    .is_none_or(|cap| self_model.is_capability_active(cap))
        })
        .map(|(i, _)| i)
        .collect();

    let snapshot = Arc::new(memory.clone());
    let k = k_peers.clamp(2, 4);
    let mut bb = CognitiveBlackboard::new(k, max_budget, Some(snapshot));
    let mut wave: u32 = 0;

    while bb.remaining_budget() > 0 {
        let (_, map_p) = post.map_hypothesis();
        if map_p >= confidence_stop {
            break;
        }
        let wave_cp = bb.metrics().critical_path_depth;
        let mut ranked: Vec<(f32, usize, f32)> = safe_indices
            .iter()
            .filter_map(|&idx| {
                let act = &candidates[idx];
                let eig = expected_information_gain(&post, act);
                let sc = score_critical_path_eig(eig, act.cost, wave_cp, lambda_cp);
                (sc > 1e-4).then_some((sc, idx, eig))
            })
            .collect();
        if ranked.is_empty() {
            break;
        }
        ranked.sort_by(|x, y| {
            y.0.partial_cmp(&x.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| x.1.cmp(&y.1))
        });

        let top_sc = ranked[0].0;
        let top_band: Vec<(f32, usize, f32)> = ranked
            .into_iter()
            .filter(|(sc, _, _)| *sc >= 0.85 * top_sc)
            .collect();
        let dispatch = k.min(bb.remaining_budget());
        let mut wave_obs: Vec<(usize, bool, f32, PeerId)> = Vec::with_capacity(dispatch);
        for slot in 0..dispatch {
            let (_sc, idx, eig) = top_band[slot % top_band.len()];
            let peer = PeerId(slot as u8);
            let act = &candidates[idx];
            // Wave+peer scoped canonical key lets all k peers execute max-EIG replicates in
            // parallel without wasting budget on low-EIG variables.
            let key = canonical_task_key("causal_do", &format!("w{wave}:p{slot}:i{idx}"));
            if !bb.claim_task(peer, key, wave) || !bb.record_tool_probe(peer, wave, 1) {
                continue;
            }
            let obs_other = env.execute_do(act.target_is_a, act.set_value, rng);
            bb.post_evidence(BlackboardEvidence {
                key,
                peer,
                wave,
                concepts: vec![a, b],
                confidence: eig.clamp(0.0, 1.0),
                provenance: format!("do({}={})->{obs_other}", act.target_is_a, act.set_value),
                proof: VerificationProof::OracleVerified,
            });
            wave_obs.push((idx, obs_other, eig, peer));
        }
        bb.finish_wave(wave);
        wave += 1;

        if wave_obs.is_empty() {
            break;
        }
        // Peer 0 deterministic Bayesian reduction over wave observations.
        wave_obs.sort_by_key(|&(idx, _, _, peer)| (peer, idx));
        for (idx, obs_other, _, _) in wave_obs {
            post = update_causal_posterior(&post, &candidates[idx], obs_other);
        }
    }

    let (inferred, map_prob) = post.map_hypothesis();
    let mut agm_retracted = false;
    match inferred {
        CausalHypothesis::Forward => {
            memory.learn_relation_with_source(
                a,
                SemanticRelationKind::Causes,
                b,
                map_prob.clamp(0.65, 0.98),
                epoch,
                RelationSource::HumanDirect,
            );
            if memory.contradict_relation(b, Some(SemanticRelationKind::Causes), a, epoch) {
                agm_retracted = true;
            }
        }
        CausalHypothesis::Reverse => {
            memory.learn_relation_with_source(
                b,
                SemanticRelationKind::Causes,
                a,
                map_prob.clamp(0.65, 0.98),
                epoch,
                RelationSource::HumanDirect,
            );
            if memory.contradict_relation(a, Some(SemanticRelationKind::Causes), b, epoch) {
                agm_retracted = true;
            }
        }
        CausalHypothesis::Confounded | CausalHypothesis::Independent => {
            if memory.contradict_relation(a, Some(SemanticRelationKind::Causes), b, epoch) {
                agm_retracted = true;
            }
            if memory.contradict_relation(b, Some(SemanticRelationKind::Causes), a, epoch) {
                agm_retracted = true;
            }
        }
    }

    let metrics = bb.metrics();
    (
        CausalExperimentOutcome {
            inferred,
            map_prob,
            posterior: post,
            interventions_used: metrics.total_tool_calls,
            refused_unsafe_or_offline,
            agm_retracted_false: agm_retracted,
        },
        metrics,
    )
}

// =============================================================================
// Deliberation-Cost-Aware Hierarchical Symbolic Skill Planner (R-098, R-128..R-131)
// =============================================================================

/// Concrete grounded primitive operator available to [`plan_symbolic_task`].
#[derive(Debug, Clone)]
pub struct PrimitiveOp {
    pub step: GroundedActionStep,
}

/// Outcome of [`plan_symbolic_task`].
#[derive(Debug, Clone)]
pub struct SymbolicPlanOutcome {
    pub solved: bool,
    pub actions: Vec<GroundedActionStep>,
    pub skill_invocations: usize,
    pub used_skill_concepts: Vec<ConceptId>,
    pub nodes_expanded: usize,
    pub match_checks: usize,
    pub total_deliberation_cost: f32,
}

#[derive(Clone)]
struct SearchNode {
    f_score: f32,
    g_cost: f32,
    state: BTreeSet<GroundedAtom>,
    trace: Vec<GroundedActionStep>,
    skills_used: Vec<(u64, usize)>,
    used_skill_concepts: Vec<ConceptId>,
}

impl PartialEq for SearchNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_score.to_bits() == other.f_score.to_bits()
    }
}
impl Eq for SearchNode {}
impl PartialOrd for SearchNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SearchNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by f_score (reverse ordering).
        other
            .f_score
            .partial_cmp(&self.f_score)
            .unwrap_or(Ordering::Equal)
    }
}

fn goal_heuristic(state: &BTreeSet<GroundedAtom>, goal: &[GroundedAtom]) -> f32 {
    goal.iter().filter(|g| !state.contains(*g)).count() as f32
}

/// Encodes a set of grounded atoms into a normalized `dim`-d predicate vector using
/// `AssociativeMemory`'s concept embeddings (quantized `i8` slab when active), falling back
/// to the same deterministic unit vector used by `AssociativeMemory::compute_skill_effect_delta_vec`
/// for unregistered predicate IDs (`M125-6`).
pub fn encode_atoms_512d<'a>(
    atoms: impl IntoIterator<Item = &'a GroundedAtom>,
    memory: &AssociativeMemory,
) -> Vec<f32> {
    let dim = memory.dim();
    let mut acc = vec![0.0f32; dim];
    let mut seen = HashSet::new();
    for atom in atoms {
        if !seen.insert(atom.predicate) {
            continue;
        }
        let canon = memory.canonical_id(atom.predicate);
        if let Some(emb) = memory.concept_embedding(canon) {
            if emb.len() == dim {
                for (a, &e) in acc.iter_mut().zip(emb.iter()) {
                    *a += e;
                }
                continue;
            }
        }
        let fallback = deterministic_unit_vec((atom.predicate.0 as u64) ^ 0x51A7_E125_0001, dim);
        for (a, &e) in acc.iter_mut().zip(fallback.iter()) {
            *a += e;
        }
    }
    l2_normalize(&acc)
}

/// Computes the normalized `dim`-d goal-delta vector `Δz = l2_norm(encode(goal) - encode(state))`
/// for DreamCoder-style neural recognition ranking of candidate skills (`M125-6`).
pub fn compute_goal_delta_512d(
    current_state: &BTreeSet<GroundedAtom>,
    goal_atoms: &[GroundedAtom],
    memory: &AssociativeMemory,
) -> Vec<f32> {
    let unsatisfied: Vec<&GroundedAtom> = goal_atoms
        .iter()
        .filter(|g| !current_state.contains(*g))
        .collect();
    let z_goal = if unsatisfied.is_empty() {
        encode_atoms_512d(goal_atoms.iter(), memory)
    } else {
        encode_atoms_512d(unsatisfied, memory)
    };
    let goal_set: HashSet<&GroundedAtom> = goal_atoms.iter().collect();
    let z_state = encode_atoms_512d(
        current_state.iter().filter(|a| !goal_set.contains(a)),
        memory,
    );
    let diff: Vec<f32> = z_goal
        .into_iter()
        .zip(z_state)
        .map(|(g, s)| g - s)
        .collect();
    l2_normalize(&diff)
}

/// Best-first hierarchical planner combining primitive operators with compiled reusable skills
/// from [`ConceptProgramLibrary`] under explicit deliberation cost `η > 0` (`Harb 2018`, `R-131`).
///
/// Each primitive step costs `1.0 + η`; each compiled `k`-step skill costs `k + η` in a SINGLE
/// decision/node expansion, cutting search depth and deliberation overhead on compositional goals.
pub fn plan_symbolic_task(
    initial_state: &BTreeSet<GroundedAtom>,
    goal_atoms: &[GroundedAtom],
    primitive_ops: &[PrimitiveOp],
    skill_lib: Option<&mut ConceptProgramLibrary>,
    max_nodes: usize,
    deliberation_cost_eta: f32,
    epoch: u64,
) -> SymbolicPlanOutcome {
    plan_symbolic_task_inner(
        initial_state,
        goal_atoms,
        primitive_ops,
        skill_lib,
        None,
        None,
        max_nodes,
        deliberation_cost_eta,
        epoch,
    )
}

/// DreamCoder-style `512d` goal-delta neural recognition guided planner (`M125-6`).
///
/// Ranks candidate skills by cosine similarity between `Δz = l2_norm(encode(goal) - encode(state))`
/// and each skill's learned `effect_delta_vec`, expanding only the Top-`K` skills per node.
/// On stall (if the Top-`K` pass fails to solve), automatically falls back to a full-scan pass
/// and sums both passes' `match_checks` and `nodes_expanded` for honest accounting.
#[allow(clippy::too_many_arguments)]
pub fn plan_symbolic_task_guided(
    initial_state: &BTreeSet<GroundedAtom>,
    goal_atoms: &[GroundedAtom],
    primitive_ops: &[PrimitiveOp],
    mut skill_lib: Option<&mut ConceptProgramLibrary>,
    memory: &AssociativeMemory,
    max_nodes: usize,
    deliberation_cost_eta: f32,
    top_k_skills: usize,
    epoch: u64,
) -> SymbolicPlanOutcome {
    let k = top_k_skills.max(1);
    let lib_len = skill_lib
        .as_deref()
        .map(ConceptProgramLibrary::procedural_skill_count)
        .unwrap_or(0);
    if lib_len <= k {
        return plan_symbolic_task(
            initial_state,
            goal_atoms,
            primitive_ops,
            skill_lib,
            max_nodes,
            deliberation_cost_eta,
            epoch,
        );
    }

    let dim = memory.dim();
    let skill_vecs: Vec<Vec<f32>> = skill_lib
        .as_deref()
        .map(|lib| {
            lib.programs
                .iter()
                .map(|prog| {
                    if let Some(ref sk) = prog.procedural_skill {
                        if sk.effect_delta_vec.len() == dim {
                            sk.effect_delta_vec.clone()
                        } else {
                            memory.compute_skill_effect_delta_vec(sk)
                        }
                    } else {
                        Vec::new()
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let guided = plan_symbolic_task_inner(
        initial_state,
        goal_atoms,
        primitive_ops,
        skill_lib.as_deref_mut(),
        Some(memory),
        Some((skill_vecs.as_slice(), k)),
        max_nodes,
        deliberation_cost_eta,
        epoch,
    );
    if guided.solved {
        return guided;
    }

    // Fallback to full scan on stall so solve rate never drops below unguided search.
    let mut fallback = plan_symbolic_task(
        initial_state,
        goal_atoms,
        primitive_ops,
        skill_lib,
        max_nodes,
        deliberation_cost_eta,
        epoch,
    );
    fallback.nodes_expanded = fallback.nodes_expanded.saturating_add(guided.nodes_expanded);
    fallback.match_checks = fallback.match_checks.saturating_add(guided.match_checks);
    fallback
}

#[allow(clippy::too_many_arguments)]
fn plan_symbolic_task_inner(
    initial_state: &BTreeSet<GroundedAtom>,
    goal_atoms: &[GroundedAtom],
    primitive_ops: &[PrimitiveOp],
    mut skill_lib: Option<&mut ConceptProgramLibrary>,
    guidance_mem: Option<&AssociativeMemory>,
    guidance_vecs: Option<(&[Vec<f32>], usize)>,
    max_nodes: usize,
    deliberation_cost_eta: f32,
    epoch: u64,
) -> SymbolicPlanOutcome {
    let eta = deliberation_cost_eta.max(0.0);
    let mut open = BinaryHeap::new();
    let mut visited: HashSet<BTreeSet<GroundedAtom>> = HashSet::new();
    let mut nodes_expanded = 0usize;
    let mut total_match_checks = 0usize;

    let h_weight = 4.0f32;
    let h0 = goal_heuristic(initial_state, goal_atoms);
    open.push(SearchNode {
        f_score: h_weight * h0,
        g_cost: 0.0,
        state: initial_state.clone(),
        trace: Vec::new(),
        skills_used: Vec::new(),
        used_skill_concepts: Vec::new(),
    });

    while let Some(cur) = open.pop() {
        if goal_atoms.iter().all(|g| cur.state.contains(g)) {
            if let Some(lib) = skill_lib.as_deref_mut() {
                for &(sid, saved) in &cur.skills_used {
                    lib.record_skill_outcome(sid, true, saved, epoch);
                }
            }
            return SymbolicPlanOutcome {
                solved: true,
                actions: cur.trace,
                skill_invocations: cur.skills_used.len(),
                used_skill_concepts: cur.used_skill_concepts,
                nodes_expanded,
                match_checks: total_match_checks,
                total_deliberation_cost: cur.g_cost,
            };
        }
        if !visited.insert(cur.state.clone()) {
            continue;
        }
        nodes_expanded += 1;
        if nodes_expanded > max_nodes {
            break;
        }

        // 1. Expand compiled reusable skills FIRST (each jumps k primitive steps in 1 decision!).
        if let Some(lib) = skill_lib.as_deref_mut() {
            let (insts, checks) = if let (Some(mem), Some((vecs, top_k))) =
                (guidance_mem, guidance_vecs)
            {
                let delta_z = compute_goal_delta_512d(&cur.state, goal_atoms, mem);
                let mut scored: Vec<(usize, f32, u8, u64)> = lib
                    .programs
                    .iter()
                    .enumerate()
                    .filter_map(|(i, prog)| {
                        let sk = prog.procedural_skill.as_ref()?;
                        let sim = vecs
                            .get(i)
                            .filter(|v| !v.is_empty())
                            .map(|v| cosine_similarity(&delta_z, v))
                            .unwrap_or(0.0);
                        Some((i, sim, sk.abstraction_level, sk.id))
                    })
                    .collect();
                scored.sort_by(|a, b| {
                    b.1.total_cmp(&a.1)
                        .then_with(|| b.2.cmp(&a.2))
                        .then_with(|| a.3.cmp(&b.3))
                });
                let top_indices: Vec<usize> =
                    scored.into_iter().take(top_k).map(|(i, _, _, _)| i).collect();
                lib.instantiate_ranked_skills(&cur.state, &top_indices, 16)
            } else {
                lib.instantiate_applicable_skills(&cur.state, 16)
            };
            total_match_checks += checks;
            for inst in insts {
                if visited.contains(&inst.next_state) {
                    continue;
                }
                let k = inst.primitive_steps.max(1);
                // Skill costs k primitive step units + ONLY 1 deliberation penalty eta!
                let next_g = cur.g_cost + (k as f32) + eta;
                let h = goal_heuristic(&inst.next_state, goal_atoms);
                let mut next_trace = cur.trace.clone();
                if let Some(skill_cid) = inst.skill_concept_id {
                    next_trace.push(GroundedActionStep {
                        action_kind: skill_cid,
                        args: inst.bindings,
                        pre: inst.grounded_pre,
                        add: inst.grounded_add,
                        del: inst.grounded_del,
                    });
                } else {
                    for (act_k, act_args) in inst.grounded_steps {
                        next_trace.push(GroundedActionStep {
                            action_kind: act_k,
                            args: act_args,
                            pre: Vec::new(),
                            add: Vec::new(),
                            del: Vec::new(),
                        });
                    }
                }
                let mut next_skills = cur.skills_used.clone();
                next_skills.push((inst.skill_id, k.saturating_sub(1)));
                let mut next_skill_cids = cur.used_skill_concepts.clone();
                if let Some(scid) = inst.skill_concept_id {
                    if !next_skill_cids.contains(&scid) {
                        next_skill_cids.push(scid);
                    }
                }
                open.push(SearchNode {
                    f_score: next_g + h_weight * h,
                    g_cost: next_g,
                    state: inst.next_state,
                    trace: next_trace,
                    skills_used: next_skills,
                    used_skill_concepts: next_skill_cids,
                });
            }
        }

        // 2. Expand primitive operators (1 step + 1 deliberation cost eta).
        for op in primitive_ops {
            total_match_checks += 1;
            if !op.step.pre.iter().all(|p| cur.state.contains(p)) {
                continue;
            }
            let mut next = cur.state.clone();
            for d in &op.step.del {
                next.remove(d);
            }
            for a in &op.step.add {
                next.insert(a.clone());
            }
            if visited.contains(&next) {
                continue;
            }
            let next_g = cur.g_cost + 1.0 + eta;
            let h = goal_heuristic(&next, goal_atoms);
            let mut next_trace = cur.trace.clone();
            next_trace.push(op.step.clone());
            open.push(SearchNode {
                f_score: next_g + h_weight * h,
                g_cost: next_g,
                state: next,
                trace: next_trace,
                skills_used: cur.skills_used.clone(),
                used_skill_concepts: cur.used_skill_concepts.clone(),
            });
        }
    }

    SymbolicPlanOutcome {
        solved: false,
        actions: Vec::new(),
        skill_invocations: 0,
        used_skill_concepts: Vec::new(),
        nodes_expanded,
        match_checks: total_match_checks,
        total_deliberation_cost: f32::INFINITY,
    }
}

/// Solves an imagined goal offline from known primitives and keeps the plan as a rehearsed skill
/// (`M114`). Thinking can afford a far larger `max_nodes` than acting.
pub fn rehearse_skill_in_imagination(
    library: &mut ConceptProgramLibrary,
    imagined_state: &BTreeSet<GroundedAtom>,
    goal_atoms: &[GroundedAtom],
    primitive_ops: &[PrimitiveOp],
    max_nodes: usize,
    epoch: u64,
) -> Option<u64> {
    let eta = library.deliberation_cost_eta;
    let plan = plan_symbolic_task(
        imagined_state,
        goal_atoms,
        primitive_ops,
        None,
        max_nodes,
        eta,
        epoch,
    );
    if !plan.solved {
        return None;
    }
    library.compile_rehearsed_skill(format!("rehearsed_{epoch}"), &plan.actions, epoch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_causal_experiment_retracts_confounded_edge_and_protects_dictionary() {
        use neuroaxis_core::{PartOfSpeech, SemanticCategory, deterministic_unit_vec, stable_hash};
        let mut mem = AssociativeMemory::new(16);
        let sm = SelfModel::default();
        let a = mem
            .insert_concept(SemanticCategory::Abstract, PartOfSpeech::Noun, None, deterministic_unit_vec(stable_hash(b"c:a"), 16), None, 1)
            .expect("a");
        let b = mem
            .insert_concept(SemanticCategory::Abstract, PartOfSpeech::Noun, None, deterministic_unit_vec(stable_hash(b"c:b"), 16), None, 1)
            .expect("b");
        let dict_s = mem
            .insert_concept(SemanticCategory::Abstract, PartOfSpeech::Noun, None, deterministic_unit_vec(stable_hash(b"c:ds"), 16), None, 1)
            .expect("ds");
        let dict_t = mem
            .insert_concept(SemanticCategory::Abstract, PartOfSpeech::Noun, None, deterministic_unit_vec(stable_hash(b"c:dt"), 16), None, 1)
            .expect("dt");

        // Pre-seed a false confounded edge (HumanDirect) + a foundational Dictionary edge.
        mem.learn_relation_with_source(a, SemanticRelationKind::Causes, b, 0.85, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(dict_s, SemanticRelationKind::Causes, dict_t, 0.95, 1, RelationSource::Dictionary);

        let env = CausalLabEnv::new(CausalHypothesis::Confounded);
        let cands = vec![
            InterventionAction::safe_do(true, true, 1.0),
            InterventionAction::safe_do(true, false, 1.0),
            InterventionAction::safe_do(false, true, 1.0),
            InterventionAction::safe_do(false, false, 1.0),
        ];
        let mut rng = 63_001u64;
        let out = run_active_causal_experiment(&mut mem, &sm, a, b, &env, &cands, 14, 0.95, 2, &mut rng);
        assert_eq!(out.inferred, CausalHypothesis::Confounded);
        assert!(out.agm_retracted_false);
        assert!(
            mem.relations_for(dict_s)
                .iter()
                .any(|(r, t, _)| *r == SemanticRelationKind::Causes && *t == dict_t),
            "Dictionary foundation must stay protected"
        );
    }

    #[test]
    fn m125_4_plan_symbolic_task_preserves_abstract_step_and_unfolds_to_valid_primitives() {
        use neuroaxis_core::{
            DEFAULT_UNFOLD_MAX_DEPTH, LanguageTag, PartOfSpeech, SemanticCategory, ThoughtIR,
            deterministic_unit_vec, stable_hash, unfold_concept_for_listener,
        };
        use crate::discourse_planner::MemoryTomUnfoldResolver;

        let mut mem = AssociativeMemory::new(16);
        let lang = LanguageTag::new("en");
        let mut insert_action = |name: &str, seed: &[u8]| -> ConceptId {
            let cid = mem
                .insert_concept(
                    SemanticCategory::Action,
                    PartOfSpeech::Verb,
                    None,
                    deterministic_unit_vec(stable_hash(seed), 16),
                    None,
                    1,
                )
                .expect("action");
            mem.bind_lexeme_hebbian(name, lang.clone(), cid, 0.95);
            cid
        };
        let fetch = insert_action("fetch", b"act:fetch");
        let unlock = insert_action("unlock", b"act:unlock");

        let p_locked = ConceptId(810);
        let p_holding = ConceptId(811);
        let p_open = ConceptId(812);
        let door1 = ConceptId(901);
        let door2 = ConceptId(902);

        let train_trace = vec![
            GroundedActionStep {
                action_kind: fetch,
                args: vec![door1],
                pre: vec![GroundedAtom { predicate: p_locked, args: vec![door1] }],
                add: vec![GroundedAtom { predicate: p_holding, args: vec![door1] }],
                del: vec![],
            },
            GroundedActionStep {
                action_kind: unlock,
                args: vec![door1],
                pre: vec![GroundedAtom { predicate: p_holding, args: vec![door1] }],
                add: vec![GroundedAtom { predicate: p_open, args: vec![door1] }],
                del: vec![GroundedAtom { predicate: p_locked, args: vec![door1] }],
            },
        ];
        let sid = mem
            .concept_programs_mut()
            .compile_trace_to_skill("open_door", &train_trace, 1)
            .expect("skill");
        let skill_cid = mem
            .reify_procedural_skill(sid, None, 1)
            .expect("reify")
            .expect("some cid");

        let ops = vec![
            PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: fetch,
                    args: vec![door2],
                    pre: vec![GroundedAtom { predicate: p_locked, args: vec![door2] }],
                    add: vec![GroundedAtom { predicate: p_holding, args: vec![door2] }],
                    del: vec![],
                },
            },
            PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: unlock,
                    args: vec![door2],
                    pre: vec![GroundedAtom { predicate: p_holding, args: vec![door2] }],
                    add: vec![GroundedAtom { predicate: p_open, args: vec![door2] }],
                    del: vec![GroundedAtom { predicate: p_locked, args: vec![door2] }],
                },
            },
        ];
        let mut init = BTreeSet::new();
        init.insert(GroundedAtom { predicate: p_locked, args: vec![door2] });
        let goal = vec![GroundedAtom { predicate: p_open, args: vec![door2] }];

        let outcome = plan_symbolic_task(
            &init,
            &goal,
            &ops,
            Some(mem.concept_programs_mut()),
            50,
            0.45,
            2,
        );
        assert!(outcome.solved);
        assert_eq!(outcome.actions.len(), 1, "reified skill must not be flattened");
        assert_eq!(outcome.actions[0].action_kind, skill_cid);
        assert!(!outcome.actions[0].pre.is_empty());
        assert!(!outcome.actions[0].add.is_empty());

        // Unfold abstract step into primitive sequence and execute it to reach the goal.
        let unfolded = unfold_grounded_step(mem.concept_programs(), &outcome.actions[0], 8);
        assert_eq!(unfolded, vec![(fetch, vec![door2]), (unlock, vec![door2])]);
        let mut state = init.clone();
        for (act_k, act_args) in unfolded {
            let op = ops
                .iter()
                .find(|o| o.step.action_kind == act_k && o.step.args == act_args)
                .expect("matching primitive op");
            assert!(op.step.pre.iter().all(|p| state.contains(p)));
            for d in &op.step.del {
                state.remove(d);
            }
            for a in &op.step.add {
                state.insert(a.clone());
            }
        }
        assert!(goal.iter().all(|g| state.contains(g)));

        // ThoughtIR unfolds the nameless reified skill with zero raw unnamed ID leaks.
        let resolver = MemoryTomUnfoldResolver::new(&mem);
        let node = unfold_concept_for_listener(
            skill_cid,
            &lang,
            None,
            &resolver,
            DEFAULT_UNFOLD_MAX_DEPTH,
        );
        let ir = ThoughtIR {
            nodes: vec![node],
            ..ThoughtIR::default()
        };
        assert!(!ir.has_raw_unnamed_id_leak(), "got: {}", ir.to_sexpr());
    }

    #[test]
    fn m125_6_neural_recognition_guidance_cuts_match_checks_over_30pct_with_zero_solve_drop() {
        use neuroaxis_core::{DEFAULT_CONCEPT_DIM, ProceduralSkill, SkillArg, SkillStep, SymbolicAtom};

        let dim = DEFAULT_CONCEPT_DIM;
        let mem = AssociativeMemory::new(dim);
        let mut lib = ConceptProgramLibrary {
            max_skills: 128,
            ..ConceptProgramLibrary::default()
        };

        let p_start = ConceptId(20_000);
        let p_mid = ConceptId(20_001);
        let p_goal = ConceptId(20_002);
        let ent = ConceptId(20_100);
        let a_step1 = ConceptId(20_200);
        let a_step2 = ConceptId(20_201);

        // Two relevant skills forming a 2-step skill chain p_start -> p_mid -> p_goal.
        lib.push_procedural_skill(ProceduralSkill {
            id: 1,
            name: "s_rel_1".into(),
            num_params: 1,
            preconditions: vec![SymbolicAtom { predicate: p_start, args: vec![SkillArg::Var(0)] }],
            steps: vec![SkillStep { action_kind: a_step1, args: vec![SkillArg::Var(0)] }],
            add_effects: vec![SymbolicAtom { predicate: p_mid, args: vec![SkillArg::Var(0)] }],
            del_effects: vec![SymbolicAtom { predicate: p_start, args: vec![SkillArg::Var(0)] }],
            stats: Default::default(),
            created_epoch: 1,
            rehearsed: false,
            concept_id: None,
            abstraction_level: 1,
            mdl_gain: 1.0,
            effect_delta_vec: Vec::new(),
        });
        lib.push_procedural_skill(ProceduralSkill {
            id: 2,
            name: "s_rel_2".into(),
            num_params: 1,
            preconditions: vec![SymbolicAtom { predicate: p_mid, args: vec![SkillArg::Var(0)] }],
            steps: vec![SkillStep { action_kind: a_step2, args: vec![SkillArg::Var(0)] }],
            add_effects: vec![SymbolicAtom { predicate: p_goal, args: vec![SkillArg::Var(0)] }],
            del_effects: vec![SymbolicAtom { predicate: p_mid, args: vec![SkillArg::Var(0)] }],
            stats: Default::default(),
            created_epoch: 1,
            rehearsed: false,
            concept_id: None,
            abstraction_level: 1,
            mdl_gain: 1.0,
            effect_delta_vec: Vec::new(),
        });

        // 50 distractor skills with orthogonal deterministic predicate embeddings.
        for d in 0..50u32 {
            let dp_pre = ConceptId(21_000 + d * 2);
            let dp_add = ConceptId(21_001 + d * 2);
            lib.push_procedural_skill(ProceduralSkill {
                id: 10 + d as u64,
                name: format!("distractor_{d}"),
                num_params: 1,
                preconditions: vec![SymbolicAtom { predicate: dp_pre, args: vec![SkillArg::Var(0)] }],
                steps: vec![SkillStep { action_kind: ConceptId(22_000 + d), args: vec![SkillArg::Var(0)] }],
                add_effects: vec![SymbolicAtom { predicate: dp_add, args: vec![SkillArg::Var(0)] }],
                del_effects: vec![SymbolicAtom { predicate: dp_pre, args: vec![SkillArg::Var(0)] }],
                stats: Default::default(),
                created_epoch: 1,
                rehearsed: false,
                concept_id: None,
                abstraction_level: 1,
                mdl_gain: 1.0,
                effect_delta_vec: Vec::new(),
            });
        }

        // Pre-populate effect_delta_vec via AssociativeMemory.
        for prog in &mut lib.programs {
            if let Some(ref mut sk) = prog.procedural_skill {
                let v = mem.compute_skill_effect_delta_vec(sk);
                sk.effect_delta_vec = v.clone();
                prog.effect_delta_vec = v;
            }
        }
        let mut init = BTreeSet::new();
        init.insert(GroundedAtom { predicate: p_start, args: vec![ent] });
        let goal = vec![GroundedAtom { predicate: p_goal, args: vec![ent] }];

        let mut lib_unguided = lib.clone();
        let unguided = plan_symbolic_task(&init, &goal, &[], Some(&mut lib_unguided), 100, 0.45, 2);
        assert!(unguided.solved);

        let mut lib_guided = lib.clone();
        let guided = plan_symbolic_task_guided(&init, &goal, &[], Some(&mut lib_guided), &mem, 100, 0.45, 8, 2);
        assert!(guided.solved);

        let reduction = 1.0 - (guided.match_checks as f32 / unguided.match_checks.max(1) as f32);
        assert!(
            reduction >= 0.30,
            "expected >= 30% fewer match_checks, got {:.1}% (unguided={}, guided={})",
            reduction * 100.0,
            unguided.match_checks,
            guided.match_checks
        );

        // Stall-fallback check: even with top_k = 1, solve rate never drops.
        let mut lib_k1 = lib;
        let fallback = plan_symbolic_task_guided(&init, &goal, &[], Some(&mut lib_k1), &mem, 100, 0.45, 1, 2);
        assert!(fallback.solved);
    }
}
