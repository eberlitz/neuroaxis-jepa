//! Milestone 25a: Pure Cognitive Hierarchical Multi-Step Goal Planning ($H > 1$),
//! Graph-Grounded Sub-Goal Ranking & Residual-Error + Time Stall Breaker.
//!
//! Combines Core v2's trained asymmetric quasimetric `progress_head[32]`
//! ([`HostProgressHeadCache`], `Intrinsic-Energy JEPA` `2602.12245` / `SD-JEPA` `2605.31111`),
//! symbolic `AssociativeMemory` graph grounding (`Identifiability Without Gaussianity`
//! `2606.12471`), multi-step $H > 1$ beam rollouts over [`SensorimotorForwardModel`], and a
//! residual prediction-error + wall-clock stall breaker to escape failing retry loops while
//! remaining 100% egocentric and LLM-free.

use std::collections::{HashSet, VecDeque};
use std::time::Instant;

use neuroaxis_core::{
    ConceptId, LanguageTag, cosine_similarity, l2_norm, l2_normalize,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::embodied::{MotorPrimitive, SensorimotorForwardModel};
use crate::model::HostProgressHeadCache;

/// Hyperparameters for hierarchical multi-step goal planning ($H > 1$) and stall breaking (`M25a`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannerConfig {
    /// Rollout lookahead horizon $H \ge 2$ (clamped to `1..=5`).
    pub horizon: usize,
    /// Beam width kept at each rollout depth.
    pub beam_width: usize,
    /// Per-step temporal discount $\gamma \in (0, 1]$.
    pub discount_gamma: f32,
    /// Weight on asymmetric quasimetric cost-to-go improvement $d(z_0 \to g) - d(\hat{z}_h \to g)$.
    pub quasimetric_weight: f32,
    /// Sliding window length for progress stall detection.
    pub stall_window_steps: usize,
    /// Minimum similarity/cost progress required across the window before triggering a stall.
    pub stall_min_progress: f32,
    /// Mean forward-model L2 prediction residual above which a blocked/oscillating retry is detected.
    pub stall_error_threshold: f32,
    /// Elapsed wall-clock seconds without measurable progress before triggering a stall.
    pub stall_elapsed_secs: f32,
    /// Number of ticks a detour escape maneuver stays active once a stall triggers.
    pub detour_cooldown_steps: usize,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            horizon: 3,
            beam_width: 6,
            discount_gamma: 0.88,
            quasimetric_weight: 0.55,
            stall_window_steps: 5,
            stall_min_progress: 0.03,
            stall_error_threshold: 0.72,
            stall_elapsed_secs: 5.0,
            detour_cooldown_steps: 4,
        }
    }
}

/// Origin of a proposed intermediate sub-goal (`M25a`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SubGoalSource {
    DirectGoal,
    GraphNeighbor,
    EpisodicWaypoint,
    DetourEscape,
}

/// Ranked candidate sub-goal grounded in `AssociativeMemory` or detour escape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubGoalCandidate {
    pub concept_id: Option<ConceptId>,
    pub label: String,
    pub embedding: Vec<f32>,
    pub graph_hops: usize,
    pub directed_cost: f32,
    pub source: SubGoalSource,
}

/// Output of [`StallBreaker::observe`] indicating whether a failing retry loop was broken.
#[derive(Debug, Clone, PartialEq)]
pub struct StallStatus {
    pub stalled: bool,
    pub reason: Option<String>,
    pub detour_active: bool,
    pub detour_turn_sign: f32,
}

#[derive(Debug, Clone, Copy)]
struct StallSample {
    goal_sim: f32,
    directed_cost: f32,
    pred_error: f32,
    dt_secs: f32,
}

/// Residual prediction-error + elapsed-time stall breaker escaping blocked/oscillating loops (`M25a`).
#[derive(Debug, Clone, Default)]
pub struct StallBreaker {
    window: VecDeque<StallSample>,
    detour_remaining: usize,
    detour_turn_sign: f32,
    stalled_secs: f32,
    total_escapes: u64,
}

impl StallBreaker {
    pub fn new() -> Self {
        Self {
            window: VecDeque::with_capacity(12),
            detour_remaining: 0,
            detour_turn_sign: 1.0,
            stalled_secs: 0.0,
            total_escapes: 0,
        }
    }

    pub fn reset(&mut self) {
        self.window.clear();
        self.detour_remaining = 0;
        self.stalled_secs = 0.0;
    }

    pub fn total_escapes(&self) -> u64 {
        self.total_escapes
    }

    pub fn detour_active(&self) -> bool {
        self.detour_remaining > 0
    }

    /// Observes current egocentric progress, forward prediction residual, elapsed time, and
    /// left/right lidar clearance, returning whether a detour escape maneuver should fire.
    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &mut self,
        goal_sim: f32,
        directed_cost: f32,
        pred_error: f32,
        dt_secs: f32,
        left_prox: f32,
        right_prox: f32,
        bumped: bool,
        cfg: &PlannerConfig,
    ) -> StallStatus {
        let win_len = cfg.stall_window_steps.max(2);
        if self.window.len() >= win_len {
            self.window.pop_front();
        }
        let dt_safe = if dt_secs.is_finite() {
            dt_secs.clamp(0.0, 60.0)
        } else {
            0.1
        };
        let err_safe = if pred_error.is_finite() {
            pred_error.max(0.0)
        } else {
            0.0
        };
        self.window.push_back(StallSample {
            goal_sim,
            directed_cost,
            pred_error: err_safe,
            dt_secs: dt_safe,
        });

        if self.detour_remaining > 0 {
            self.detour_remaining = self.detour_remaining.saturating_sub(1);
            return StallStatus {
                stalled: false,
                reason: None,
                detour_active: true,
                detour_turn_sign: self.detour_turn_sign,
            };
        }

        if self.window.len() < win_len {
            if bumped {
                self.detour_turn_sign = if left_prox <= right_prox { 1.0 } else { -1.0 };
                self.detour_remaining = cfg.detour_cooldown_steps.max(2);
                self.total_escapes = self.total_escapes.saturating_add(1);
                return StallStatus {
                    stalled: true,
                    reason: Some("bumper_contact_detour".to_string()),
                    detour_active: true,
                    detour_turn_sign: self.detour_turn_sign,
                };
            }
            return StallStatus {
                stalled: false,
                reason: None,
                detour_active: false,
                detour_turn_sign: self.detour_turn_sign,
            };
        }

        let first = self.window.front().copied().unwrap_or(StallSample {
            goal_sim,
            directed_cost,
            pred_error: 0.0,
            dt_secs: 0.0,
        });
        let last = self.window.back().copied().unwrap_or(first);
        let sim_gain = last.goal_sim - first.goal_sim;
        let cost_drop = first.directed_cost - last.directed_cost;
        let made_progress = sim_gain >= cfg.stall_min_progress || cost_drop >= cfg.stall_min_progress;

        let mean_err: f32 =
            self.window.iter().map(|s| s.pred_error).sum::<f32>() / (self.window.len() as f32);
        let win_dt: f32 = self.window.iter().map(|s| s.dt_secs).sum();
        if made_progress {
            self.stalled_secs = 0.0;
        } else {
            self.stalled_secs += dt_safe.max(win_dt / (win_len as f32));
        }

        let trigger_reason = if bumped {
            Some("bumper_contact_detour".to_string())
        } else if !made_progress && mean_err >= cfg.stall_error_threshold {
            Some(format!("residual_error_stall(err={mean_err:.2})"))
        } else if !made_progress && self.stalled_secs >= cfg.stall_elapsed_secs {
            Some(format!("elapsed_time_stall({:.1}s)", self.stalled_secs))
        } else if !made_progress && goal_sim < 0.78 {
            Some(format!(
                "no_progress_window(d_sim={sim_gain:.3}, d_cost={cost_drop:.3})"
            ))
        } else {
            None
        };

        if let Some(reason) = trigger_reason {
            // Turn away from the tighter lidar side (left_prox < right_prox => turn left +1.0).
            self.detour_turn_sign = if (left_prox - right_prox).abs() > 0.04 {
                if left_prox < right_prox { 1.0 } else { -1.0 }
            } else {
                -self.detour_turn_sign
            };
            self.detour_remaining = cfg.detour_cooldown_steps.max(2);
            self.stalled_secs = 0.0;
            self.window.clear();
            self.total_escapes = self.total_escapes.saturating_add(1);
            return StallStatus {
                stalled: true,
                reason: Some(reason),
                detour_active: true,
                detour_turn_sign: self.detour_turn_sign,
            };
        }

        StallStatus {
            stalled: false,
            reason: None,
            detour_active: false,
            detour_turn_sign: self.detour_turn_sign,
        }
    }
}

/// Complete result of one $H > 1$ hierarchical planning step (`M25a`).
#[derive(Debug, Clone)]
pub struct HorizonPlan {
    pub chosen_primitive: MotorPrimitive,
    pub action_sequence: Vec<MotorPrimitive>,
    pub horizon: usize,
    pub expected_g: f32,
    pub directed_cost_to_go: f32,
    pub active_subgoal: Option<SubGoalCandidate>,
    pub stall_triggered: bool,
    pub stall_reason: Option<String>,
    pub plan_ms: f32,
}

fn directed_cost(
    u: &[f32],
    v: &[f32],
    progress: Option<&HostProgressHeadCache>,
) -> f32 {
    if let Some(cache) = progress {
        if u.len() == cache.in_dim() && v.len() == cache.in_dim() {
            return cache.quasimetric_distance(u, v);
        }
    }
    (1.0 - cosine_similarity(u, v)).max(0.0)
}

/// Retrieves and ranks realizable intermediate sub-goals from [`AssociativeMemory`]
/// (Hebbian synapses, typed `ConceptRelation` edges, and `EpisodicTrace` predecessors)
/// using directed quasimetric cost-to-go $d(z_{\text{curr}} \to s) + d(s \to z_{\text{goal}})$.
pub fn propose_graph_subgoals(
    memory: &AssociativeMemory,
    current_concepts: &[ConceptId],
    current_latent: &[f32],
    goal_concept: Option<ConceptId>,
    goal_latent: &[f32],
    progress: Option<&HostProgressHeadCache>,
    max_candidates: usize,
) -> Vec<SubGoalCandidate> {
    if max_candidates == 0 || goal_latent.is_empty() {
        return Vec::new();
    }
    let en = LanguageTag::en();
    let goal_canon = goal_concept.map(|g| memory.canonical_id(g));
    let mut seen: HashSet<ConceptId> = HashSet::new();
    let mut raw_cands: Vec<(ConceptId, usize, SubGoalSource)> = Vec::new();

    if let Some(gc) = goal_canon {
        seen.insert(gc);
        // Episodic predecessors directly preceding the goal in past experience.
        for ep in memory.episodes_before_concept(gc, 4) {
            for &(cid, _) in &ep.active_concepts {
                let c = memory.canonical_id(cid);
                if seen.insert(c) {
                    raw_cands.push((c, 1, SubGoalSource::EpisodicWaypoint));
                }
            }
        }
        // Incoming/outgoing graph neighbors of the goal.
        for (nbr, _lbl, w) in memory.top_neighbors(gc, &en, 8) {
            let c = memory.canonical_id(nbr);
            if w >= 0.15 && seen.insert(c) {
                raw_cands.push((c, 1, SubGoalSource::GraphNeighbor));
            }
        }
        for rel in memory.incoming_relations_for(gc) {
            let c = memory.canonical_id(rel.subject);
            if seen.insert(c) {
                raw_cands.push((c, 1, SubGoalSource::GraphNeighbor));
            }
        }
    }

    for &cur in current_concepts.iter().take(4) {
        let cc = memory.canonical_id(cur);
        seen.insert(cc);
        for (nbr, _lbl, w) in memory.top_neighbors(cc, &en, 8) {
            let c = memory.canonical_id(nbr);
            if w >= 0.15 && seen.insert(c) {
                raw_cands.push((c, 1, SubGoalSource::GraphNeighbor));
            }
        }
        for rel in memory.relations_for(cc) {
            let c = memory.canonical_id(rel.1);
            if seen.insert(c) {
                raw_cands.push((c, 1, SubGoalSource::GraphNeighbor));
            }
        }
    }

    let mut ranked: Vec<SubGoalCandidate> = Vec::with_capacity(raw_cands.len());
    for (cid, hops, source) in raw_cands {
        if memory.is_quarantined(cid) {
            continue;
        }
        let Some(emb) = memory.concept_embedding(cid) else {
            continue;
        };
        if l2_norm(emb) <= 1e-5 {
            continue;
        }
        let cost = directed_cost(current_latent, emb, progress)
            + directed_cost(emb, goal_latent, progress);
        ranked.push(SubGoalCandidate {
            concept_id: Some(cid),
            label: memory.label_for(cid, &en),
            embedding: emb.to_vec(),
            graph_hops: hops,
            directed_cost: cost,
            source,
        });
    }

    ranked.sort_by(|a, b| {
        a.directed_cost
            .total_cmp(&b.directed_cost)
            .then_with(|| a.graph_hops.cmp(&b.graph_hops))
    });
    ranked.truncate(max_candidates);
    ranked
}

/// Propagates egocentric hemifield embeddings and 8-ray lidar proximity forward by 1 simulated
/// step under `prim` using local kinematics (zero privileged arena coordinates).
fn step_simulated_egocentric_state(
    prim: MotorPrimitive,
    fields: &[Vec<f32>; 4],
    next_z: &[f32],
    sensor: &[f32],
    arc_sign: f32,
) -> ([Vec<f32>; 4], Vec<f32>) {
    let mut next_sensor = sensor.to_vec();
    if next_sensor.len() < 10 {
        next_sensor.resize(10, 0.0);
    }
    // Clear transient bumpers on simulated future steps.
    next_sensor[8] = 0.0;
    next_sensor[9] = 0.0;

    let mut rays = [0.0f32; 8];
    for (i, dst) in rays.iter_mut().enumerate() {
        *dst = sensor.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    }

    let next_fields = match prim {
        MotorPrimitive::MoveForward => {
            for r in &mut rays[2..6] {
                *r = (*r + 0.12).clamp(0.0, 1.0);
            }
            [
                fields[0].clone(),
                next_z.to_vec(),
                fields[2].clone(),
                next_z.to_vec(),
            ]
        }
        MotorPrimitive::TurnLeft => {
            let mut shifted = [0.0f32; 8];
            for i in 0..8 {
                shifted[i] = rays[(i + 1).min(7)];
            }
            rays = shifted;
            [
                fields[0].clone(),
                fields[0].clone(),
                fields[1].clone(),
                next_z.to_vec(),
            ]
        }
        MotorPrimitive::TurnRight => {
            let mut shifted = [0.0f32; 8];
            for i in 0..8 {
                shifted[i] = rays[i.saturating_sub(1)];
            }
            rays = shifted;
            [
                fields[1].clone(),
                fields[2].clone(),
                fields[2].clone(),
                next_z.to_vec(),
            ]
        }
        MotorPrimitive::ExploreArc => {
            let mut shifted = [0.0f32; 8];
            if arc_sign >= 0.0 {
                for i in 0..8 {
                    shifted[i] = (rays[(i + 1).min(7)] + 0.06).clamp(0.0, 1.0);
                }
                rays = shifted;
                [
                    fields[0].clone(),
                    next_z.to_vec(),
                    fields[1].clone(),
                    next_z.to_vec(),
                ]
            } else {
                for i in 0..8 {
                    shifted[i] = (rays[i.saturating_sub(1)] + 0.06).clamp(0.0, 1.0);
                }
                rays = shifted;
                [
                    fields[1].clone(),
                    next_z.to_vec(),
                    fields[2].clone(),
                    next_z.to_vec(),
                ]
            }
        }
        MotorPrimitive::BackTurn => {
            for r in &mut rays[2..6] {
                *r = (*r - 0.25).clamp(0.0, 1.0);
            }
            [
                fields[2].clone(),
                next_z.to_vec(),
                fields[0].clone(),
                next_z.to_vec(),
            ]
        }
    };

    for (i, &r) in rays.iter().enumerate() {
        next_sensor[i] = r;
    }
    (next_fields, next_sensor)
}

#[derive(Clone)]
struct BeamNode {
    seq: Vec<MotorPrimitive>,
    fields: [Vec<f32>; 4],
    sensor: Vec<f32>,
    cumulative_g: f32,
    terminal_cost: f32,
}

/// Runs an $H$-step beam search over [`SensorimotorForwardModel`] scored by cosine alignment,
/// asymmetric quasimetric cost-to-go ([`HostProgressHeadCache`]), epistemic novelty, hazard risk,
/// and active [`StallBreaker`] detour escape bias (`M25a`).
#[allow(clippy::too_many_arguments)]
pub fn plan_motor_horizon(
    forward_model: &SensorimotorForwardModel,
    initial_fields: &[Vec<f32>; 4],
    initial_sensor: &[f32],
    goal_latent: Option<&[f32]>,
    active_subgoal: Option<SubGoalCandidate>,
    progress: Option<&HostProgressHeadCache>,
    stall: &StallStatus,
    prev_action: Option<MotorPrimitive>,
    epist_drive: f32,
    arc_sign: f32,
    cfg: &PlannerConfig,
) -> HorizonPlan {
    plan_motor_horizon_with_affect(
        forward_model,
        initial_fields,
        initial_sensor,
        goal_latent,
        active_subgoal,
        progress,
        stall,
        prev_action,
        epist_drive,
        arc_sign,
        cfg,
        None,
    )
}

/// Affect-modulated $H$-step beam search (`M40`), scaling hazard risk under `affect.pain` and
/// penalizing high-effort forward/exploration arcs under `affect.overload_pain`.
#[allow(clippy::too_many_arguments)]
pub fn plan_motor_horizon_with_affect(
    forward_model: &SensorimotorForwardModel,
    initial_fields: &[Vec<f32>; 4],
    initial_sensor: &[f32],
    goal_latent: Option<&[f32]>,
    active_subgoal: Option<SubGoalCandidate>,
    progress: Option<&HostProgressHeadCache>,
    stall: &StallStatus,
    prev_action: Option<MotorPrimitive>,
    epist_drive: f32,
    arc_sign: f32,
    cfg: &PlannerConfig,
    affect: Option<&neuroaxis_core::AffectSnapshot>,
) -> HorizonPlan {
    let t0 = Instant::now();
    let horizon = cfg.horizon.clamp(1, 5);
    let beam_width = cfg.beam_width.clamp(1, 16);
    let gamma = cfg.discount_gamma.clamp(0.2, 1.0);

    let target_vec: Option<Vec<f32>> = active_subgoal
        .as_ref()
        .map(|sg| l2_normalize(&sg.embedding))
        .or_else(|| goal_latent.map(l2_normalize));

    let init_cost = target_vec
        .as_deref()
        .map(|g| directed_cost(&initial_fields[3], g, progress))
        .unwrap_or(0.0);

    let mut beam: Vec<BeamNode> = vec![BeamNode {
        seq: Vec::with_capacity(horizon),
        fields: initial_fields.clone(),
        sensor: initial_sensor.to_vec(),
        cumulative_g: 0.0,
        terminal_cost: init_cost,
    }];

    for depth in 0..horizon {
        let discount = gamma.powi(depth as i32);
        let mut next_beam: Vec<BeamNode> = Vec::with_capacity(beam.len() * 5);

        for node in &beam {
            let front_prox = node
                .sensor
                .get(2..6)
                .map(|s| s.iter().copied().fold(0.0f32, f32::max))
                .unwrap_or(0.0);
            let left_prox = node
                .sensor
                .get(5..8)
                .map(|s| s.iter().copied().fold(0.0f32, f32::max))
                .unwrap_or(0.0);
            let right_prox = node
                .sensor
                .get(0..3)
                .map(|s| s.iter().copied().fold(0.0f32, f32::max))
                .unwrap_or(0.0);
            let bumped = node.sensor.get(8).copied().unwrap_or(0.0) > 0.4
                || node.sensor.get(9).copied().unwrap_or(0.0) > 0.4;
            let goal_centered_safe = target_vec.as_ref().is_some_and(|tgt| {
                let c_sim = cosine_similarity(&node.fields[1], tgt)
                    .max(cosine_similarity(&node.fields[3], tgt));
                let c_haz = forward_model
                    .hazard_prototypes()
                    .iter()
                    .map(|h| cosine_similarity(&node.fields[1], h))
                    .fold(0.0f32, f32::max);
                c_sim > 0.56 && c_haz < 0.62
            });
            let obstacle_ahead = bumped || (front_prox > 0.78 && !goal_centered_safe);

            for prim in MotorPrimitive::ALL {
                let (pred_z, p_haz) =
                    forward_model.predict_next(prim, &node.fields, &node.sensor);
                let novelty = (1.0 - forward_model.max_visited_similarity_public(&pred_z))
                    .clamp(0.0, 1.0);

                let (pragmatic, next_cost) = if let Some(ref tgt) = target_vec {
                    let cos_t = cosine_similarity(&pred_z, tgt);
                    let d_next = directed_cost(&pred_z, tgt, progress);
                    let progress_gain = (node.terminal_cost - d_next).clamp(-1.0, 1.0);
                    let dir_term = cfg.quasimetric_weight * progress_gain;
                    // Also check direct hemifield visual alignment on depth 0 for sharp turning.
                    let hemi_bonus = if depth == 0 {
                        match prim {
                            MotorPrimitive::TurnLeft => 0.45 * cosine_similarity(&node.fields[0], tgt),
                            MotorPrimitive::MoveForward => {
                                0.65 * cosine_similarity(&node.fields[1], tgt)
                                    + if goal_centered_safe { 0.35 } else { 0.0 }
                            }
                            MotorPrimitive::TurnRight => 0.45 * cosine_similarity(&node.fields[2], tgt),
                            MotorPrimitive::ExploreArc => 0.30 * cosine_similarity(&node.fields[1], tgt),
                            MotorPrimitive::BackTurn => -0.10,
                        }
                    } else {
                        0.0
                    };
                    (2.4 * cos_t + dir_term + hemi_bonus, d_next)
                } else {
                    (0.0, 0.0)
                };

                let epistemic = epist_drive * (0.45 * novelty + 0.15)
                    + if !obstacle_ahead && matches!(prim, MotorPrimitive::ExploreArc | MotorPrimitive::MoveForward) {
                        0.28
                    } else {
                        0.0
                    };
                let pain_mult = affect
                    .filter(|a| a.pain > 0.20)
                    .map(|a| 1.0 + 0.50 * a.pain.min(1.5))
                    .unwrap_or(1.0);
                let mut risk = 2.6 * p_haz * pain_mult;

                if let Some(aff) = affect {
                    if aff.pain > 0.20
                        && matches!(prim, MotorPrimitive::MoveForward | MotorPrimitive::ExploreArc)
                    {
                        risk += 0.85 * aff.pain.min(1.5);
                    }
                    if aff.overload_pain > 0.25
                        && matches!(prim, MotorPrimitive::MoveForward | MotorPrimitive::ExploreArc)
                    {
                        risk += 0.90 * aff.overload_pain.min(1.5);
                    }
                }

                // Visual hazard proximity on the predicted direction.
                let vis_haz = forward_model
                    .hazard_prototypes()
                    .iter()
                    .map(|h| cosine_similarity(&pred_z, h))
                    .fold(0.0f32, f32::max);
                if vis_haz > 0.58 {
                    risk += 2.2 * (vis_haz - 0.58);
                }

                if obstacle_ahead {
                    match prim {
                        MotorPrimitive::MoveForward => risk += 2.8 + 1.5 * front_prox,
                        MotorPrimitive::ExploreArc => risk += 1.6,
                        MotorPrimitive::BackTurn => {
                            if bumped || (left_prox > 0.78 && right_prox > 0.78) {
                                risk -= 0.55;
                            } else {
                                risk += 0.40;
                            }
                        }
                        MotorPrimitive::TurnLeft => {
                            if left_prox <= right_prox + 0.04 {
                                risk -= 0.95;
                            } else {
                                risk += 0.85;
                            }
                        }
                        MotorPrimitive::TurnRight => {
                            if right_prox < left_prox - 0.04 {
                                risk -= 0.95;
                            } else {
                                risk += 0.85;
                            }
                        }
                    }
                } else if prim == MotorPrimitive::BackTurn {
                    risk += 0.90;
                }

                // Stall-breaker detour bias: turn away from tight side, then translate around barrier.
                if stall.detour_active {
                    let preferred_turn = if stall.detour_turn_sign >= 0.0 {
                        MotorPrimitive::TurnLeft
                    } else {
                        MotorPrimitive::TurnRight
                    };
                    if (prim == preferred_turn && front_prox > 0.70)
                        || (prim == MotorPrimitive::MoveForward && front_prox <= 0.70)
                    {
                        risk -= 1.35;
                    } else if prim == MotorPrimitive::ExploreArc && front_prox <= 0.70 {
                        risk -= 0.75;
                    } else if prim == MotorPrimitive::MoveForward && front_prox > 0.70 {
                        risk += 1.80;
                    }
                }

                // Penalize immediate left<->right oscillation against previous real or planned action.
                let ref_prev = node.seq.last().copied().or(if depth == 0 && !goal_centered_safe {
                    prev_action
                } else {
                    None
                });
                if let Some(prev_p) = ref_prev {
                    if (prev_p == MotorPrimitive::TurnLeft && prim == MotorPrimitive::TurnRight)
                        || (prev_p == MotorPrimitive::TurnRight && prim == MotorPrimitive::TurnLeft)
                    {
                        risk += 0.85;
                    }
                }

                let (next_fields, next_sensor) = step_simulated_egocentric_state(
                    prim,
                    &node.fields,
                    &pred_z,
                    &node.sensor,
                    if stall.detour_active {
                        -stall.detour_turn_sign
                    } else {
                        arc_sign
                    },
                );
                if !goal_centered_safe {
                    let next_front_prox = next_sensor
                        .get(2..6)
                        .map(|s| s.iter().copied().fold(0.0f32, f32::max))
                        .unwrap_or(0.0);
                    risk += 0.65 * next_front_prox;
                }
                let step_g = -pragmatic - epistemic + risk;
                let mut seq = node.seq.clone();
                seq.push(prim);
                next_beam.push(BeamNode {
                    seq,
                    fields: next_fields,
                    sensor: next_sensor,
                    cumulative_g: node.cumulative_g + discount * step_g,
                    terminal_cost: next_cost,
                });
            }
        }

        next_beam.sort_by(|a, b| a.cumulative_g.total_cmp(&b.cumulative_g));
        next_beam.truncate(beam_width);
        beam = next_beam;
    }

    let best = beam.into_iter().next().unwrap_or(BeamNode {
        seq: vec![MotorPrimitive::ExploreArc],
        fields: initial_fields.clone(),
        sensor: initial_sensor.to_vec(),
        cumulative_g: 0.0,
        terminal_cost: init_cost,
    });
    let chosen_primitive = best
        .seq
        .first()
        .copied()
        .unwrap_or(MotorPrimitive::ExploreArc);

    HorizonPlan {
        chosen_primitive,
        action_sequence: best.seq,
        horizon,
        expected_g: best.cumulative_g,
        directed_cost_to_go: best.terminal_cost,
        active_subgoal,
        stall_triggered: stall.stalled,
        stall_reason: stall.reason.clone(),
        plan_ms: t0.elapsed().as_secs_f32() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::*;
    use neuroaxis_core::{
        EpochTelemetry, PartOfSpeech, PolicyActionKind, RuntimeMemoryStats, SemanticCategory,
        ThoughtState, deterministic_unit_vec, stable_hash,
    };

    use crate::embodied::{ActiveInferenceMotorController, SimWorld2D};
    use crate::model::{WorkspaceConfig, WorkspaceModel};

    #[test]
    fn host_progress_cache_matches_burn_quasimetric_within_1e4() {
        let dim = 64;
        let device = Device::flex();
        let cfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let cache = model.host_progress_cache().expect("host progress cache");

        let u = deterministic_unit_vec(101, dim);
        let v = deterministic_unit_vec(202, dim);

        let u_t = Tensor::<2>::from_data(TensorData::new(u.clone(), [1, dim]), &device);
        let v_t = Tensor::<2>::from_data(TensorData::new(v.clone(), [1, dim]), &device);
        let burn_uv = model
            .quasimetric_distance(u_t.clone(), v_t.clone())
            .into_data()
            .try_to_vec::<f32>()
            .expect("burn uv")[0];
        let burn_vu = model
            .quasimetric_distance(v_t, u_t)
            .into_data()
            .try_to_vec::<f32>()
            .expect("burn vu")[0];

        let host_uv = cache.quasimetric_distance(&u, &v);
        let host_vu = cache.quasimetric_distance(&v, &u);

        assert!(
            (burn_uv - host_uv).abs() < 1e-4,
            "d(u->v) mismatch: burn={burn_uv}, host={host_uv}"
        );
        assert!(
            (burn_vu - host_vu).abs() < 1e-4,
            "d(v->u) mismatch: burn={burn_vu}, host={host_vu}"
        );
    }

    #[test]
    fn graph_subgoal_proposer_ranks_waypoints_and_stall_breaker_escapes_loop() {
        let dim = 64;
        let mut mem = AssociativeMemory::new(dim);
        let start_e = deterministic_unit_vec(stable_hash(b"start_room"), dim);
        let goal_e = deterministic_unit_vec(stable_hash(b"goal_room"), dim);
        // Waypoint is the midpoint between start and goal, while distractor is orthogonal.
        let waypoint_e = l2_normalize(
            &start_e
                .iter()
                .zip(goal_e.iter())
                .map(|(a, b)| 0.5 * a + 0.5 * b)
                .collect::<Vec<_>>(),
        );
        let distractor_e = deterministic_unit_vec(stable_hash(b"far_distractor"), dim);

        let c_start = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("start_room".to_string()),
                start_e.clone(),
                None,
                0,
            )
            .expect("start");
        let c_wp = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("hallway_waypoint".to_string()),
                waypoint_e,
                None,
                0,
            )
            .expect("wp");
        let c_dist = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("far_distractor".to_string()),
                distractor_e,
                None,
                0,
            )
            .expect("dist");
        let c_goal = mem
            .insert_concept(
                SemanticCategory::Location,
                PartOfSpeech::Noun,
                Some("goal_room".to_string()),
                goal_e.clone(),
                None,
                0,
            )
            .expect("goal");
        mem.bind_lexeme_hebbian("hallway_waypoint", LanguageTag::en(), c_wp, 0.95);
        mem.bind_lexeme_hebbian("far_distractor", LanguageTag::en(), c_dist, 0.95);
        mem.strengthen_hebbian(&[(c_start, 0.9), (c_wp, 0.9)], 0.6, 0.0);
        mem.strengthen_hebbian(&[(c_start, 0.9), (c_dist, 0.9)], 0.6, 0.0);
        mem.strengthen_hebbian(&[(c_wp, 0.9), (c_goal, 0.9)], 0.6, 0.0);

        let cands = propose_graph_subgoals(
            &mem,
            &[c_start],
            &start_e,
            Some(c_goal),
            &goal_e,
            None,
            4,
        );
        assert!(!cands.is_empty());
        assert_eq!(cands[0].concept_id, Some(c_wp));

        // Verify StallBreaker triggers escape after window with zero progress & high error.
        let mut sb = StallBreaker::new();
        let cfg = PlannerConfig {
            stall_window_steps: 4,
            stall_error_threshold: 0.60,
            detour_cooldown_steps: 3,
            ..PlannerConfig::default()
        };
        let mut triggered = false;
        for _ in 0..5 {
            let st = sb.observe(0.30, 0.80, 0.78, 0.5, 0.15, 0.75, false, &cfg);
            if st.stalled {
                triggered = true;
                assert!(st.detour_active);
                assert!(st.detour_turn_sign > 0.0, "should turn left away from tighter right wall");
                break;
            }
        }
        assert!(triggered, "expected StallBreaker to trigger on stagnant high-error loop");
        assert_eq!(sb.total_escapes(), 1);
    }

    #[test]
    fn hierarchical_h3_planner_navigates_detour_arena_avoiding_hazards() {
        let dim = 64;
        let mut world = SimWorld2D::detour_arena();
        let mut ctrl = ActiveInferenceMotorController::new(dim);
        let cfg = PlannerConfig::default();

        // Capture egocentric goal embedding from a closeup peek at amber_beacon (id=1),
        // identical to body-demo's strictly egocentric goal grounding.
        let mut peek = world.clone();
        peek.reset_pose(8.0, 6.0, 0.0);
        let goal_rgb = peek.render_egocentric_rgb().expect("goal rgb");
        let goal_desc = crate::perceptual::extract_vision_descriptor_96(&goal_rgb);
        let goal_emb =
            crate::perceptual::project_perceptual_base(&neuroaxis_core::ModalityId::vision(), &goal_desc, dim)
                .expect("goal emb");
        ctrl.set_goal(ConceptId(1), "amber_beacon".to_string(), goal_emb);

        let goal_obj = world.objects().iter().find(|o| o.id == 1).expect("goal").clone();
        let start_dist =
            ((world.agent().x - goal_obj.x).powi(2) + (world.agent().y - goal_obj.y).powi(2))
                .sqrt();
        let mut min_dist = start_dist;
        let mut hazard_hits = 0usize;
        let mut prev_val = 0.0f32;
        let mut max_plan_ms = 0.0f32;

        for step in 0..65u64 {
            let obs = world.build_sensory_input(dim).expect("obs");
            let thought = ThoughtState {
                epoch: step + 1,
                elapsed_ms: step * 480,
                step_latency_ms: 2.0,
                preferred_lang: LanguageTag::en(),
                is_idle: false,
                idle_streak: 0,
                sleep_cycles: 0,
                telemetry: EpochTelemetry {
                    epoch: step + 1,
                    input_summary: "detour".to_string(),
                    active_concepts: Vec::new(),
                    recalled_associations: Vec::new(),
                    workspace_energy: 1.0,
                    slot_energies: vec![0.4; 8],
                    prediction_surprise: 0.2,
                    active_specialists: Vec::new(),
                    active_dynamic_specialists: Vec::new(),
                    policy_probs: [
                        (PolicyActionKind::FocusAssociation, 0.45),
                        (PolicyActionKind::StoreEpisode, 0.30),
                        (PolicyActionKind::EmitConceptualResponse, 0.15),
                        (PolicyActionKind::InternalRuminate, 0.10),
                    ],
                    free_energy: 0.3,
                    epistemic_dispersion: 0.1,
                    aleatoric_spread: 0.0,
                    elapsed_dt_secs: 0.48,
                    subjective_time_density: 0.4,
                    timestamp_unix_secs: 1_700_000_000 + step,
                    router_gates: Vec::new(),
                    is_inner_voice: false,
                    is_imagination: false,
                    affect: neuroaxis_core::AffectSnapshot::default(),
                    thought_ir: None,
                    turn_speech_plan: None,
                    contrast_correction: None,
                    actions: Vec::new(),
                },
                context_state: vec![0.0; dim],
                memory_stats: RuntimeMemoryStats::default(),
            };
            let (dec, plan) = ctrl
                .decide_hierarchical(
                    &thought,
                    &obs.rgb_frame,
                    &obs.sensor_channels,
                    prev_val,
                    None,
                    None,
                    None,
                    &cfg,
                )
                .expect("decide hierarchical");
            assert_eq!(plan.horizon, 3);
            assert_eq!(plan.action_sequence.len(), 3);
            max_plan_ms = max_plan_ms.max(plan.plan_ms);

            let outcome = world.apply_motor_command(&dec.command);
            prev_val = outcome.valence;
            if outcome.valence < -0.5 {
                hazard_hits += 1;
            }
            let d = ((outcome.x - goal_obj.x).powi(2) + (outcome.y - goal_obj.y).powi(2)).sqrt();
            if d < min_dist {
                min_dist = d;
            }
            if d < 1.6 {
                break;
            }
        }

        assert!(
            max_plan_ms < 12.0,
            "expected H=3 planning latency < 12 ms, got {max_plan_ms:.3} ms"
        );
        assert!(
            min_dist < start_dist - 1.5,
            "expected hierarchical planner to navigate around central barrier (start={start_dist:.2}, min={min_dist:.2}, hazard_hits={hazard_hits})"
        );
        assert!(
            hazard_hits <= 1,
            "expected hazard avoidance in detour arena, got {hazard_hits} hazard hits"
        );
    }

    #[test]
    fn plan_motor_horizon_with_affect_matches_calm_and_penalizes_pain() {
        let dim = 32;
        let fm = SensorimotorForwardModel::new(dim);
        let z = l2_normalize(&vec![0.25f32; dim]);
        let fields = [z.clone(), z.clone(), z.clone(), z.clone()];
        let sensor = vec![0.1f32; 10];
        let stall = StallStatus {
            stalled: false,
            reason: None,
            detour_active: false,
            detour_turn_sign: 1.0,
        };
        let cfg = PlannerConfig::default();

        let base = plan_motor_horizon(
            &fm,
            &fields,
            &sensor,
            Some(&z),
            None,
            None,
            &stall,
            None,
            0.5,
            1.0,
            &cfg,
        );
        let calm = neuroaxis_core::AffectSnapshot::default();
        let with_calm = plan_motor_horizon_with_affect(
            &fm,
            &fields,
            &sensor,
            Some(&z),
            None,
            None,
            &stall,
            None,
            0.5,
            1.0,
            &cfg,
            Some(&calm),
        );
        assert_eq!(base.chosen_primitive, with_calm.chosen_primitive);
        assert!((base.expected_g - with_calm.expected_g).abs() < 1e-5);

        let painful = neuroaxis_core::AffectSnapshot {
            pain: 1.2,
            overload_pain: 0.9,
            ..Default::default()
        };
        let with_pain = plan_motor_horizon_with_affect(
            &fm,
            &fields,
            &sensor,
            Some(&z),
            None,
            None,
            &stall,
            None,
            0.5,
            1.0,
            &cfg,
            Some(&painful),
        );
        assert!(
            with_pain.expected_g > base.expected_g
                || !matches!(
                    with_pain.chosen_primitive,
                    MotorPrimitive::MoveForward | MotorPrimitive::ExploreArc
                ),
            "expected pain/overload to raise expected_g or divert from MoveForward/ExploreArc"
        );
    }
}
