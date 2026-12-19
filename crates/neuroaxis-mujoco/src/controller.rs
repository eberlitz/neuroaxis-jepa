//! Online sensorimotor forward model, $H=3$ Active Inference rollout controller,
//! and `ElectricalSignalDecoder` (`M23`) closed-loop demo harness for `neuroaxis-mujoco`.

use serde::{Deserialize, Serialize};

#[cfg(feature = "mujoco")]
use std::time::Duration;

#[cfg(feature = "mujoco")]
use burn::prelude::Device;
#[cfg(feature = "mujoco")]
use neuroaxis_core::{
    ArbitratorConfig, DEFAULT_CONCEPT_DIM, ElectricalSignalFrame, SensoryInput, SkillId,
};
#[cfg(feature = "mujoco")]
use neuroaxis_memory::{AssociativeMemory, SleepConfig};
#[cfg(feature = "mujoco")]
use neuroaxis_workspace::{
    CognitiveEngine, ElectricalSignalDecoder, S1SkillBank, S2ToS1Compiler, SafetyConfig,
    System1Runtime, WorkspaceConfig, WorkspaceModel,
};

#[cfg(feature = "mujoco")]
use crate::cognitive_bridge::{
    StateToJepaBridge, action_to_s1_demo, compute_physical_affect_cues, obs_to_s1_observation,
};
#[cfg(feature = "mujoco")]
use crate::scenes::{
    MujocoError, MujocoObservation, MujocoTaskKind, build_electrical_config, obs_to_world_state,
};
#[cfg(feature = "mujoco")]
use crate::sim::MujocoEnv;

/// Compact online-learned linear-residual forward model predicting next `(effector_pos, qvel)`
/// from `(state_features, action)` via incremental SGD with L2 regularization.
///
/// Zero external ML dependencies; runs in microseconds per step on CPU and generalizes across
/// all `MujocoTaskKind`s without hardcoded kinematics.
#[derive(Debug, Clone)]
pub struct MujocoForwardModel {
    state_dim: usize,
    action_dim: usize,
    /// Row-major weight matrix `[state_dim, state_dim + action_dim + 1]`.
    weights: Vec<f32>,
    lr: f32,
    l2_decay: f32,
    updates: u64,
}

impl MujocoForwardModel {
    pub fn new(state_dim: usize, action_dim: usize) -> Self {
        let s = state_dim.max(1);
        let a = action_dim.max(1);
        let in_dim = s + a + 1;
        Self {
            state_dim: s,
            action_dim: a,
            weights: vec![0.0_f32; s * in_dim],
            lr: 0.14,
            l2_decay: 1e-4,
            updates: 0,
        }
    }

    pub fn updates(&self) -> u64 {
        self.updates
    }

    fn build_input(&self, state: &[f32], action: &[f32]) -> Vec<f32> {
        let in_dim = self.state_dim + self.action_dim + 1;
        let mut x = Vec::with_capacity(in_dim);
        for i in 0..self.state_dim {
            let v = state.get(i).copied().unwrap_or(0.0);
            x.push(if v.is_finite() { v.clamp(-5.0, 5.0) } else { 0.0 });
        }
        for i in 0..self.action_dim {
            let v = action.get(i).copied().unwrap_or(0.0);
            x.push(if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 });
        }
        x.push(1.0);
        x
    }

    /// Predicts `state_{t+1} = state_t + W * [state_t, action_t, 1]`.
    pub fn predict_next(&self, state: &[f32], action: &[f32]) -> Vec<f32> {
        let x = self.build_input(state, action);
        let in_dim = x.len();
        let mut next = vec![0.0_f32; self.state_dim];
        for (row, dst) in next.iter_mut().enumerate() {
            let base = state.get(row).copied().unwrap_or(0.0);
            let mut delta = 0.0_f32;
            let start = row * in_dim;
            if let Some(w_row) = self.weights.get(start..start + in_dim) {
                for (&w, &xi) in w_row.iter().zip(x.iter()) {
                    delta += w * xi;
                }
            }
            let pred = base + delta.clamp(-2.0, 2.0);
            *dst = if pred.is_finite() { pred } else { base };
        }
        next
    }

    /// Performs one online residual transition update and returns the pre-update L2 prediction error.
    pub fn update(&mut self, state: &[f32], action: &[f32], next_state: &[f32]) -> f32 {
        let pred = self.predict_next(state, action);
        let x = self.build_input(state, action);
        let in_dim = x.len();
        let x_norm_sq: f32 = x.iter().map(|v| v * v).sum::<f32>().max(1.0);
        let step_lr = self.lr / x_norm_sq;

        let mut sq_err = 0.0_f32;
        for row in 0..self.state_dim {
            let target = next_state.get(row).copied().unwrap_or(0.0);
            let p = pred.get(row).copied().unwrap_or(0.0);
            let err = if target.is_finite() && p.is_finite() {
                (target - p).clamp(-2.0, 2.0)
            } else {
                0.0
            };
            sq_err += err * err;

            let start = row * in_dim;
            if let Some(w_row) = self.weights.get_mut(start..start + in_dim) {
                for (w, &xi) in w_row.iter_mut().zip(x.iter()) {
                    *w = (*w * (1.0 - self.l2_decay) + step_lr * err * xi).clamp(-4.0, 4.0);
                }
            }
        }
        self.updates = self.updates.saturating_add(1);
        sq_err.sqrt()
    }

    /// Selects an action via $H=3$ sampled-rollout Active Inference minimizing predicted
    /// terminal & cumulative Euclidean distance of `state[0..3]` (effector xyz) to `goal_xyz`.
    pub fn plan_h3_action(
        &self,
        state: &[f32],
        goal_xyz: [f32; 3],
        seed: u64,
    ) -> Vec<f32> {
        let candidates = build_action_candidates(self.action_dim, seed);
        let mut best_action = vec![0.0_f32; self.action_dim];
        let mut best_cost = f32::INFINITY;

        for cand in &candidates {
            let mut s = state.to_vec();
            let mut total_cost = 0.0_f32;
            let weights = [0.25_f32, 0.35, 0.40];
            for &w in &weights {
                s = self.predict_next(&s, cand);
                let dx = s.first().copied().unwrap_or(0.0) - goal_xyz[0];
                let dy = s.get(1).copied().unwrap_or(0.0) - goal_xyz[1];
                let dz = s.get(2).copied().unwrap_or(0.0) - goal_xyz[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                total_cost += w * dist;
            }
            // Small control effort regularizer
            let effort: f32 = cand.iter().map(|a| a * a).sum::<f32>() * 0.0005;
            total_cost += effort;

            if total_cost.is_finite() && total_cost < best_cost {
                best_cost = total_cost;
                best_action = cand.clone();
            }
        }
        best_action
    }
}

fn build_action_candidates(action_dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut cands = Vec::new();
    // Always include zero action + axis-aligned extrema
    cands.push(vec![0.0; action_dim]);
    for d in 0..action_dim {
        for &val in &[-1.0_f32, -0.5, 0.5, 1.0] {
            let mut a = vec![0.0; action_dim];
            a[d] = val;
            cands.push(a);
        }
    }
    if action_dim == 2 {
        for &ax in &[-1.0_f32, -0.5, 0.5, 1.0] {
            for &ay in &[-1.0_f32, -0.5, 0.5, 1.0] {
                cands.push(vec![ax, ay]);
            }
        }
    }
    // Add deterministic pseudo-random candidates for continuous coverage
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for _ in 0..24 {
        let mut a = Vec::with_capacity(action_dim);
        for _ in 0..action_dim {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32);
            a.push(u * 2.0 - 1.0);
        }
        cands.push(a);
    }
    cands
}

/// Compact summary returned by [`run_mujoco_demo_episode`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MujocoAgentReport {
    pub task: String,
    pub steps_explore: usize,
    pub steps_control: usize,
    pub camera_active: bool,
    pub renderer_warning: Option<String>,
    pub frames_rendered: usize,
    pub sleep_cycles: u64,
    pub safe_idle_cutoffs: u64,
    pub max_sleep_abs_torque: f32,
    pub forward_model_updates: u64,
    pub explore_mean_pred_err: f32,
    pub initial_distance: f32,
    pub final_distance: f32,
    pub min_distance: f32,
    pub control_mean_reward: f32,
    pub all_finite: bool,
    #[serde(default)]
    pub jepa_steps: u64,
    #[serde(default)]
    pub jepa_quasimetric_coupled: bool,
    #[serde(default)]
    pub jepa_mean_dispersion: f32,
    #[serde(default)]
    pub affect_max_pain: f32,
    #[serde(default)]
    pub affect_mean_joy: f32,
    #[serde(default)]
    pub affect_final_valence: f32,
    #[serde(default)]
    pub s1_skill_compiled: bool,
    #[serde(default)]
    pub s1_mastery_agreement: f32,
    #[serde(default)]
    pub s1_ticks: u64,
    #[serde(default)]
    pub s1_mean_latency_us: f64,
    #[serde(default)]
    pub s1_weights_immutable: bool,
    #[serde(default)]
    pub s1_nmi_count: u64,
    #[serde(default)]
    pub s2_takeovers: u64,
}

#[cfg(feature = "mujoco")]
fn obs_to_compact_state(obs: &MujocoObservation) -> Vec<f32> {
    let mut s = Vec::with_capacity(3 + obs.qpos.len() + obs.qvel.len());
    s.extend_from_slice(&obs.effector_pos);
    s.extend_from_slice(&obs.qpos);
    s.extend_from_slice(&obs.qvel);
    s
}

/// Applies `ElectricalSignalDecoder`'s safety invariants (clamp + slew limit + `0.0` safe-idle
/// cutoff) to an intended $H=3$ control vector while keeping `ElectricalSignalDecoder` in the loop.
#[cfg(feature = "mujoco")]
fn blend_through_electrical_safety(
    decoder: &mut ElectricalSignalDecoder,
    engine: &CognitiveEngine,
    planned_action: &[f32],
    prev_applied: &mut [f32],
    max_slew: f32,
    is_safe_idle: bool,
) -> ElectricalSignalFrame {
    let mut frame = decoder.decode_latent(
        engine.epoch(),
        engine.workspace_summary(),
        engine.context_state(),
        is_safe_idle,
    );
    if frame.safe_idle_cutoff {
        prev_applied.fill(0.0);
        return frame;
    }
    for (idx, ch) in frame.channels.iter_mut().enumerate() {
        let planned = planned_action.get(idx).copied().unwrap_or(0.0);
        let latent_bias = ch.value * 0.10;
        let desired = if planned.is_finite() {
            (planned * 0.90 + latent_bias).clamp(ch.min_bound, ch.max_bound)
        } else {
            0.0
        };
        let prev = prev_applied.get(idx).copied().unwrap_or(0.0);
        let slewed = prev + (desired - prev).clamp(-max_slew, max_slew);
        let bounded = slewed.clamp(ch.min_bound, ch.max_bound);
        ch.value = bounded;
        if let Some(slot) = prev_applied.get_mut(idx) {
            *slot = bounded;
        }
    }
    frame
}

/// Runs the 3-act closed-loop `neuroaxis-mujoco` demonstration:
/// - **Act 1 (Explore):** Bounded exploration updating `CognitiveEngine` + `MujocoForwardModel`.
/// - **Act 2 (Sleep & Safety Cutoff):** `SensoryInput::Idle` consolidation verifying `0.0` actuator cutoffs.
/// - **Act 3 (Goal-Directed $H=3$ Control):** Reset to start pose and minimize target distance through `ElectricalSignalDecoder`.
#[cfg(feature = "mujoco")]
pub fn run_mujoco_demo_episode(
    task: MujocoTaskKind,
    steps: usize,
    enable_camera: bool,
) -> Result<MujocoAgentReport, MujocoError> {
    let steps = steps.max(10);
    let steps_explore = (steps / 2).max(12);
    let steps_control = steps;

    let mut env = MujocoEnv::new(task, enable_camera)?;
    let dim = DEFAULT_CONCEPT_DIM;
    let device = Device::flex();
    let ws_cfg = WorkspaceConfig {
        dim,
        ..WorkspaceConfig::default()
    };
    let model = WorkspaceModel::new(&ws_cfg, &device);
    let memory = AssociativeMemory::new(dim);
    let sleep_cfg = SleepConfig {
        idle_trigger_streak: 2,
        sleep_interval_ticks: 2,
        ..SleepConfig::default()
    };
    let mut engine = CognitiveEngine::new(model, memory, ws_cfg, device).with_sleep_config(sleep_cfg);

    let elec_cfg = build_electrical_config(task);
    let mut decoder = ElectricalSignalDecoder::new(elec_cfg);
    let actuator_dim = env.actuator_count().max(1);
    let max_slew = task.max_slew_per_tick();
    let mut prev_applied = vec![0.0_f32; actuator_dim];

    let mut obs = env.observe()?;
    let state_dim = obs_to_compact_state(&obs).len();
    let world_state_dim = obs_to_world_state(&obs).len();
    let mut fwd_model = MujocoForwardModel::new(state_dim, actuator_dim);
    let mut jepa_bridge = StateToJepaBridge::new(world_state_dim, dim);

    let mut frames_rendered = usize::from(obs.rgb_frame.is_some());
    let mut all_finite = obs.distance_to_target.is_finite() && obs.reward.is_finite();
    let mut err_sum = 0.0_f32;
    let mut err_cnt = 0_usize;
    let mut jepa_steps = 0_u64;
    let mut jepa_disp_sum = 0.0_f32;
    let mut jepa_disp_cnt = 0_u64;
    let mut affect_max_pain = 0.0_f32;
    let mut affect_joy_sum = 0.0_f32;
    let mut affect_samples = 0_u64;
    let mut prev_obs_opt: Option<MujocoObservation> = None;

    // ------------------------------------------------------------------
    // Act 1: Exploratory Sensorimotor Interaction + Grounded Affect + S2 Demos
    // ------------------------------------------------------------------
    let mut rng_state: u64 = 0x4D55_4A4F_434F_0047 ^ (task.actuator_count() as u64);
    for t in 0..steps_explore {
        let cues = compute_physical_affect_cues(prev_obs_opt.as_ref(), &obs, &prev_applied);
        engine.report_affect_external(cues.hazard_contact, cues.goal_progress, cues.empowerment_proxy);
        let sensory = env.build_sensory_input(&obs, dim)?;
        let telemetry = engine.step(sensory)?;
        jepa_steps = jepa_steps.saturating_add(1);

        let aff = engine.affect_snapshot();
        affect_max_pain = affect_max_pain.max(aff.pain);
        affect_joy_sum += aff.joy;
        affect_samples = affect_samples.saturating_add(1);

        let ws_z = obs_to_world_state(&obs);
        jepa_bridge.update(&ws_z, engine.workspace_summary(), obs.dmcontrol_reward);

        let mut explore_action = Vec::with_capacity(actuator_dim);
        for d in 0..actuator_dim {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng_state >> 33) as f32) / (u32::MAX as f32);
            // Smooth sinusoidal + random exploration excites both axes cleanly
            let wave = (((t as f32) * 0.35 + (d as f32) * 1.57).sin()) * 0.65;
            explore_action.push((wave + (u * 2.0 - 1.0) * 0.35).clamp(-1.0, 1.0));
        }

        // Record coherent goal-directed S2 demonstration once forward model has initial transitions,
        // or smooth target-aligned action during early exploration so S2→S1 distillation learns a clean reflex.
        let s2_demo_action = if fwd_model.updates() >= 6 {
            let state_now = obs_to_compact_state(&obs);
            fwd_model.plan_h3_action(&state_now, obs.target_pos, 0xD00D_0000 + (t as u64))
        } else {
            let dx = obs.target_pos[0] - obs.effector_pos[0];
            let dy = obs.target_pos[1] - obs.effector_pos[1];
            let mut a = vec![0.0_f32; actuator_dim];
            if !a.is_empty() {
                a[0] = (dx * 4.0).clamp(-1.0, 1.0);
            }
            if a.len() >= 2 {
                a[1] = (dy * 4.0).clamp(-1.0, 1.0);
            }
            a
        };
        let demo = action_to_s1_demo(
            &obs,
            &s2_demo_action,
            &aff,
            telemetry.prediction_surprise,
            (t as u64) * 20,
        );
        engine.record_s2_demonstration(demo.obs, demo.primitive_idx, demo.axes);

        let frame = blend_through_electrical_safety(
            &mut decoder,
            &engine,
            &explore_action,
            &mut prev_applied,
            max_slew,
            false,
        );
        env.apply_electrical_frame(&frame);
        let applied: Vec<f32> = frame.channels.iter().map(|c| c.value).collect();

        let prev_state = obs_to_compact_state(&obs);
        let next_obs = env.step_physics()?;
        if next_obs.rgb_frame.is_some() {
            frames_rendered += 1;
        }
        let next_state = obs_to_compact_state(&next_obs);
        let pred_err = fwd_model.update(&prev_state, &applied, &next_state);
        if pred_err.is_finite() {
            err_sum += pred_err;
            err_cnt += 1;
        } else {
            all_finite = false;
        }
        if !next_obs.distance_to_target.is_finite() || !next_obs.reward.is_finite() {
            all_finite = false;
        }
        prev_obs_opt = Some(obs);
        obs = next_obs;
    }

    // ------------------------------------------------------------------
    // Act 2: Sleep Consolidation, Zero-Torque Cutoff & S2→S1 Compilation
    // ------------------------------------------------------------------
    let mut max_sleep_abs_torque = 0.0_f32;
    for _ in 0..4 {
        let _telemetry = engine.step(SensoryInput::Idle)?;
        let sleep_frame = blend_through_electrical_safety(
            &mut decoder,
            &engine,
            &vec![1.0_f32; actuator_dim],
            &mut prev_applied,
            max_slew,
            true,
        );
        env.apply_electrical_frame(&sleep_frame);
        max_sleep_abs_torque = max_sleep_abs_torque.max(env.max_abs_ctrl());
    }

    let progress_cache = engine.progress_cache()?;
    let skill_id = SkillId::new(format!("mujoco_{}", task.as_str()));
    let mut s1_mastery_agreement = 0.0_f32;
    let compiled_skill = match engine.compile_s1_skill_if_ready(skill_id.clone(), 10, 0.60)? {
        Some(sk) => {
            s1_mastery_agreement = sk.mastery_agreement;
            Some(sk)
        }
        None if engine.s2_demos().len() >= 6 => {
            let (sk_opt, rep) = S2ToS1Compiler::compile_skill(
                skill_id,
                engine.s2_demos().as_slice(),
                0.50,
                64,
                0.03,
                engine.epoch(),
            )?;
            s1_mastery_agreement = rep.val_agreement;
            sk_opt
        }
        None => None,
    };

    let s1_skill_compiled = compiled_skill.is_some();
    let checksum_before = compiled_skill.as_ref().map(|s| s.weights_checksum());
    let s1_handle = if let Some(skill) = compiled_skill {
        let mut bank = S1SkillBank::new();
        bank.insert_compiled(skill, true);
        Some(System1Runtime::spawn(
            bank,
            SafetyConfig::default(),
            ArbitratorConfig::default(),
            50.0,
        )?)
    } else {
        None
    };

    // ------------------------------------------------------------------
    // Act 3: Closed-Loop 50 Hz S1 Reflex + JEPA-Coupled S2 Planning + NMI Handover
    // ------------------------------------------------------------------
    env.reset();
    prev_applied.fill(0.0);
    prev_obs_opt = None;
    obs = env.observe()?;
    let initial_distance = obs.distance_to_target;
    let mut min_distance = initial_distance;
    let mut reward_sum = 0.0_f32;
    let mut s2_takeovers = 0_u64;
    let nmi_inject_step = (steps_control / 2).max(2);

    for t in 0..steps_control {
        let mut cues = compute_physical_affect_cues(prev_obs_opt.as_ref(), &obs, &prev_applied);
        // Inject one brief physical disturbance pulse midway to verify live S1->S2 NMI preemption
        let injected_disturbance = t == nmi_inject_step;
        if injected_disturbance {
            cues.hazard_contact = cues.hazard_contact.max(0.85);
            cues.goal_progress = -0.45;
        }
        engine.report_affect_external(cues.hazard_contact, cues.goal_progress, cues.empowerment_proxy);
        let sensory = env.build_sensory_input(&obs, dim)?;
        let telemetry = engine.step(sensory)?;
        jepa_steps = jepa_steps.saturating_add(1);

        let aff = engine.affect_snapshot();
        affect_max_pain = affect_max_pain.max(aff.pain);
        affect_joy_sum += aff.joy;
        affect_samples = affect_samples.saturating_add(1);

        if t % 5 == 0 {
            if let Ok((_, disp)) = engine.predict_at_horizon_secs(0.1) {
                if disp.is_finite() {
                    jepa_disp_sum += disp;
                    jepa_disp_cnt = jepa_disp_cnt.saturating_add(1);
                }
            }
        }

        let ws_z = obs_to_world_state(&obs);
        jepa_bridge.update(&ws_z, engine.workspace_summary(), obs.dmcontrol_reward);

        let mut s2_forced_takeover = false;
        let mut s1_action_opt = None;
        if let Some(ref s1) = s1_handle {
            let mut s1_obs = obs_to_s1_observation(
                &obs,
                &aff,
                telemetry.prediction_surprise,
                (steps_explore + t) as u64 * 20,
            );
            if injected_disturbance {
                s1_obs.affect_pain = s1_obs.affect_pain.max(0.85);
            }
            s1.update_observation(s1_obs);
            if t < 6 || injected_disturbance {
                std::thread::sleep(Duration::from_millis(24));
            }
            if let Some(nmi) = s1.try_recv_nmi() {
                engine.handle_s1_nmi(&nmi);
                s1.acknowledge_s2_takeover();
                s2_takeovers = s2_takeovers.saturating_add(1);
                s2_forced_takeover = true;
            } else {
                s1_action_opt = s1.latest_action();
                if aff.pain < 0.25 {
                    s1.hand_back_to_s1();
                }
            }
        }

        let state = obs_to_compact_state(&obs);
        let mut planned = fwd_model.plan_h3_action(&state, obs.target_pos, 0xCAFE_BABE + (t as u64));

        // Couple JEPA quasimetric progress bonus into action selection by slightly modulating
        // candidate gain when JEPA goal anchor is available, and blend with live S1 reflex
        // whenever S1 is authoritative (not preempted by NMI).
        if jepa_bridge.has_goal() {
            let qm_bonus = jepa_bridge.quasimetric_goal_bonus(&ws_z, &progress_cache);
            let damp = (1.0 - 0.15 * aff.pain.clamp(0.0, 1.0) + 0.10 * qm_bonus).clamp(0.65, 1.10);
            for a in &mut planned {
                *a = (*a * damp).clamp(-1.0, 1.0);
            }
        }
        if !s2_forced_takeover {
            if let Some(ref s1_act) = s1_action_opt {
                if !s1_act.safety_intervened && s1_act.confidence >= 0.55 {
                    for (idx, slot) in planned.iter_mut().enumerate().take(3) {
                        *slot = (0.65 * *slot + 0.35 * s1_act.axes[idx]).clamp(-1.0, 1.0);
                    }
                }
            }
        }

        let frame = blend_through_electrical_safety(
            &mut decoder,
            &engine,
            &planned,
            &mut prev_applied,
            max_slew,
            false,
        );
        env.apply_electrical_frame(&frame);
        let applied: Vec<f32> = frame.channels.iter().map(|c| c.value).collect();

        let next_obs = env.step_physics()?;
        if next_obs.rgb_frame.is_some() {
            frames_rendered += 1;
        }
        let next_state = obs_to_compact_state(&next_obs);
        let _ = fwd_model.update(&state, &applied, &next_state);

        if next_obs.distance_to_target.is_finite() {
            min_distance = min_distance.min(next_obs.distance_to_target);
        } else {
            all_finite = false;
        }
        if next_obs.reward.is_finite() {
            reward_sum += next_obs.reward;
        } else {
            all_finite = false;
        }
        prev_obs_opt = Some(obs);
        obs = next_obs;
    }

    let (s1_ticks, s1_mean_latency_us, s1_nmi_count, s1_weights_immutable) =
        if let Some(mut s1) = s1_handle {
            let tel = s1.telemetry();
            let immut = checksum_before.is_some() && s1.active_skill_checksum() == checksum_before;
            s1.stop();
            (tel.s1_ticks, tel.s1_mean_latency_us, tel.nmi_count, immut)
        } else {
            (0, 0.0, 0, false)
        };

    let final_distance = obs.distance_to_target;
    let control_mean_reward = reward_sum / (steps_control as f32);
    let explore_mean_pred_err = if err_cnt > 0 {
        err_sum / (err_cnt as f32)
    } else {
        0.0
    };
    let jepa_mean_dispersion = if jepa_disp_cnt > 0 {
        jepa_disp_sum / (jepa_disp_cnt as f32)
    } else {
        0.0
    };
    let affect_mean_joy = if affect_samples > 0 {
        affect_joy_sum / (affect_samples as f32)
    } else {
        0.0
    };
    let affect_final_valence = engine.affect_snapshot().valence;

    Ok(MujocoAgentReport {
        task: task.as_str().to_string(),
        steps_explore,
        steps_control,
        camera_active: env.has_camera(),
        renderer_warning: env.renderer_warning().map(ToString::to_string),
        frames_rendered,
        sleep_cycles: engine.sleep_cycles(),
        safe_idle_cutoffs: decoder.stats().safe_idle_cutoffs,
        max_sleep_abs_torque,
        forward_model_updates: fwd_model.updates(),
        explore_mean_pred_err,
        initial_distance,
        final_distance,
        min_distance,
        control_mean_reward,
        all_finite,
        jepa_steps,
        jepa_quasimetric_coupled: jepa_bridge.has_goal(),
        jepa_mean_dispersion,
        affect_max_pain,
        affect_mean_joy,
        affect_final_valence,
        s1_skill_compiled,
        s1_mastery_agreement,
        s1_ticks,
        s1_mean_latency_us,
        s1_weights_immutable,
        s1_nmi_count,
        s2_takeovers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_model_learns_simple_linear_dynamics_and_plans_toward_goal() {
        let mut fm = MujocoForwardModel::new(3, 2);
        let mut s = vec![0.0_f32, 0.0, 0.0];
        let mut first_err = 0.0_f32;
        let mut last_err = 0.0_f32;
        for step in 0..60 {
            let a = vec![((step as f32) * 0.4).sin(), ((step as f32) * 0.7).cos()];
            let next = vec![s[0] + 0.1 * a[0], s[1] + 0.1 * a[1], s[2]];
            let err = fm.update(&s, &a, &next);
            if step == 0 {
                first_err = err;
            }
            last_err = err;
            s = next;
        }
        assert!(last_err < first_err * 0.25, "expected error drop: {first_err} -> {last_err}");

        let action = fm.plan_h3_action(&[0.0, 0.0, 0.0], [0.5, -0.5, 0.0], 42);
        assert!(action[0] > 0.2, "expected +x action toward +0.5 goal, got {:?}", action);
        assert!(action[1] < -0.2, "expected -y action toward -0.5 goal, got {:?}", action);
    }
}
