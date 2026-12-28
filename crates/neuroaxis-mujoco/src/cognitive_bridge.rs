//! Cognitive JEPA, `50 Hz` System 1 autonomic reflex, and causally isolated `AffectModule`
//! coupling primitives for `neuroaxis-mujoco` (`M47 Step 3`).
//!
//! Compiles unconditionally (zero C-FFI) so workspace-wide `cargo clippy` and `cargo test`
//! always validate physical affect grounding, S2→S1 observation/action mapping, and the
//! online `StateToJepaBridge` quasimetric coupling.

use neuroaxis_core::{AffectSnapshot, S1Observation, l2_normalize};
use neuroaxis_workspace::{HostProgressHeadCache, S2Demonstration};

use crate::scenes::{MujocoObservation, MujocoTaskKind, obs_to_world_state};

/// Objective physical affect signals extracted strictly from MuJoCo telemetry (zero policy tampering).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PhysicalAffectCues {
    /// Physical contact impact, wall/joint-limit hit, fall, or severe saturation in `[0.0, 1.0]`.
    pub hazard_contact: f32,
    /// Objective goal/reward progress delta in `[-1.0, 1.0]`.
    pub goal_progress: f32,
    /// Controllability / upright mobility proxy in `[0.0, 1.0]`.
    pub empowerment_proxy: f32,
}

#[inline]
fn clean_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Computes objective physical affect cues from consecutive MuJoCo observations and applied torques.
pub fn compute_physical_affect_cues(
    prev_obs: Option<&MujocoObservation>,
    obs: &MujocoObservation,
    applied_ctrl: &[f32],
) -> PhysicalAffectCues {
    let ctrl_rms = if applied_ctrl.is_empty() {
        0.0
    } else {
        let sum_sq: f32 = applied_ctrl
            .iter()
            .map(|&c| {
                let v = clean_f32(c);
                v * v
            })
            .sum();
        (sum_sq / (applied_ctrl.len() as f32)).sqrt().clamp(0.0, 1.0)
    };

    // 1. Real physical hazard / contact / fall pain proxy
    let mut hazard = 0.0_f32;
    match obs.task {
        MujocoTaskKind::PointMass => {
            let touch = clean_f32(obs.sensordata.first().copied().unwrap_or(0.0)).abs();
            let x = clean_f32(obs.qpos.first().copied().unwrap_or(0.0)).abs();
            let y = clean_f32(obs.qpos.get(1).copied().unwrap_or(0.0)).abs();
            if x > 0.27 || y > 0.27 {
                hazard = hazard.max(((x.max(y) - 0.27) / 0.025).clamp(0.25, 1.0));
            }
            if touch > 0.05 {
                hazard = hazard.max((touch * 0.5).clamp(0.0, 1.0));
            }
        }
        MujocoTaskKind::Reacher => {
            let touch = clean_f32(obs.sensordata.first().copied().unwrap_or(0.0)).abs();
            let wrist = clean_f32(obs.qpos.get(1).copied().unwrap_or(0.0)).abs();
            if wrist > 2.65 {
                hazard = hazard.max(((wrist - 2.65) / 0.25).clamp(0.2, 0.9));
            }
            if touch > 0.05 {
                hazard = hazard.max((touch * 0.4).clamp(0.0, 1.0));
            }
        }
        MujocoTaskKind::CartPole => {
            let cart_x = clean_f32(obs.qpos.first().copied().unwrap_or(0.0)).abs();
            if cart_x > 1.65 {
                hazard = hazard.max(((cart_x - 1.65) / 0.15).clamp(0.3, 1.0));
            }
        }
        MujocoTaskKind::WalkerWalk | MujocoTaskKind::HopperHop => {
            let h = clean_f32(obs.torso_height);
            let up = clean_f32(obs.torso_upright);
            let min_h = if obs.task == MujocoTaskKind::WalkerWalk { 0.80 } else { 0.55 };
            if h < min_h {
                hazard = hazard.max(((min_h - h) / 0.45).clamp(0.35, 1.0));
            }
            if up < 0.45 {
                hazard = hazard.max(((0.45 - up) / 0.70).clamp(0.30, 1.0));
            }
        }
        MujocoTaskKind::CheetahRun | MujocoTaskKind::QuadrupedWalk => {
            let up = clean_f32(obs.torso_upright);
            if up < 0.25 {
                hazard = hazard.max(((0.25 - up) / 0.75).clamp(0.30, 1.0));
            }
        }
    }
    // Mild overload/effort stress when actuators are fully saturated
    if ctrl_rms > 0.96 {
        hazard = hazard.max(0.12);
    }

    // 2. Objective goal/reward progress
    let goal_progress = if let Some(prev) = prev_obs {
        let dr = (clean_f32(obs.dmcontrol_reward) - clean_f32(prev.dmcontrol_reward)) * 2.5;
        let dd = if obs.task.is_goal_reaching() {
            (clean_f32(prev.distance_to_target) - clean_f32(obs.distance_to_target)) * 3.0
        } else {
            0.0
        };
        (dr + dd).clamp(-1.0, 1.0)
    } else {
        (clean_f32(obs.dmcontrol_reward) - 0.5).clamp(-1.0, 1.0)
    };

    // 3. Controllability / upright mobility empowerment proxy
    let empowerment_proxy = match obs.task {
        MujocoTaskKind::WalkerWalk | MujocoTaskKind::HopperHop => {
            let up = clean_f32(obs.torso_upright).clamp(0.0, 1.0);
            let denom = if obs.task == MujocoTaskKind::WalkerWalk { 1.2 } else { 0.8 };
            let h = (clean_f32(obs.torso_height) / denom).clamp(0.0, 1.0);
            (up * h).clamp(0.05, 1.0)
        }
        MujocoTaskKind::CheetahRun | MujocoTaskKind::QuadrupedWalk => {
            let up = clean_f32(obs.torso_upright).clamp(0.0, 1.0);
            (up * (1.0 - 0.25 * ctrl_rms)).clamp(0.10, 1.0)
        }
        _ => (1.0 - 0.35 * ctrl_rms).clamp(0.20, 1.0),
    };

    PhysicalAffectCues {
        hazard_contact: hazard.clamp(0.0, 1.0),
        goal_progress,
        empowerment_proxy,
    }
}

/// Converts a MuJoCo observation + live `AffectSnapshot` into a compact, zero-allocation
/// [`S1Observation`] consumed by the `50 Hz` read-only `System1Runtime`.
pub fn obs_to_s1_observation(
    obs: &MujocoObservation,
    affect: &AffectSnapshot,
    prediction_surprise: f32,
    timestamp_ms: u64,
) -> S1Observation {
    let ws = obs_to_world_state(obs);
    let mut channels = [0.0_f32; 12];

    // Pack first 8 world-state features cleanly into non-bump channels [0..2, 6..8, 10..12]
    // while keeping [2..6] strictly for physical hazard/proximity so SafetyLayer's frontal
    // collision guard fires ONLY on genuine physical boundary/fall danger.
    channels[0] = clean_f32(ws.first().copied().unwrap_or(0.0) * 0.25).clamp(-1.0, 1.0);
    channels[1] = clean_f32(ws.get(1).copied().unwrap_or(0.0) * 0.25).clamp(-1.0, 1.0);
    channels[6] = clean_f32(ws.get(2).copied().unwrap_or(0.0) * 0.25).clamp(-1.0, 1.0);
    channels[7] = clean_f32(ws.get(3).copied().unwrap_or(0.0) * 0.25).clamp(-1.0, 1.0);
    channels[10] = clean_f32(ws.get(4).copied().unwrap_or(0.0) * 0.25).clamp(-1.0, 1.0);
    channels[11] = clean_f32(ws.get(5).copied().unwrap_or(0.0) * 0.25).clamp(-1.0, 1.0);

    // Physical hazard channels [2..6] and bump channels [8..10]
    let cues = compute_physical_affect_cues(None, obs, &obs.actuator_ctrl);
    if cues.hazard_contact > 0.20 {
        channels[3] = cues.hazard_contact.clamp(0.0, 1.0);
        channels[4] = (cues.hazard_contact * 0.9).clamp(0.0, 1.0);
    }
    if cues.hazard_contact > 0.65 {
        channels[8] = cues.hazard_contact.clamp(0.0, 1.0);
    }

    let dx = clean_f32(obs.target_pos[0] - obs.effector_pos[0]);
    let dy = clean_f32(obs.target_pos[1] - obs.effector_pos[1]);
    let goal_heading_delta = if dx.abs() + dy.abs() > 1e-4 {
        (dy.atan2(dx) / std::f32::consts::PI).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    S1Observation {
        sensor_channels: channels,
        goal_heading_delta,
        goal_distance: clean_f32(obs.distance_to_target).clamp(0.0, 10.0),
        affect_pain: clean_f32(affect.pain).clamp(0.0, 2.0),
        affect_overload_pain: clean_f32(affect.overload_pain).clamp(0.0, 2.0),
        prediction_surprise: clean_f32(prediction_surprise).clamp(0.0, 5.0),
        timestamp_ms,
    }
}

/// Maps a deliberate System-2 continuous control vector into a discrete primitive index (`0..5`)
/// and bounded 3-axis target for offline S2→S1 compilation.
pub fn action_to_s1_demo(
    obs: &MujocoObservation,
    planned_action: &[f32],
    affect: &AffectSnapshot,
    prediction_surprise: f32,
    timestamp_ms: u64,
) -> S2Demonstration {
    let a0 = clean_f32(planned_action.first().copied().unwrap_or(0.0)).clamp(-1.0, 1.0);
    let a1 = clean_f32(planned_action.get(1).copied().unwrap_or(0.0)).clamp(-1.0, 1.0);
    let a2 = clean_f32(planned_action.get(2).copied().unwrap_or(0.0)).clamp(-1.0, 1.0);

    let norm = (a0 * a0 + a1 * a1).sqrt();
    let primitive_idx = if norm < 0.12 {
        4 // Hold / low-torque settle
    } else if a0.abs() >= a1.abs() {
        if a0 >= 0.0 { 0 } else { 3 }
    } else if a1 >= 0.0 {
        1
    } else {
        2
    };

    S2Demonstration {
        obs: obs_to_s1_observation(obs, affect, prediction_surprise, timestamp_ms),
        primitive_idx,
        axes: [a0, a1, a2],
    }
}

/// Lightweight online-learned linear bridge projecting compact world-model states `z_state`
/// into `CognitiveEngine`'s `dim`-D JEPA workspace latent space so CEM rollouts can be scored
/// directly by `WorkspaceModel`'s trained asymmetric quasimetric `progress_head`.
///
/// Tracks an online EMA goal latent `goal_jepa_latent` anchored purely on high-reward real
/// experience (zero simulator oracle cheats).
#[derive(Debug, Clone)]
pub struct StateToJepaBridge {
    state_dim: usize,
    jepa_dim: usize,
    /// Optional `(lo, hi)` slice selecting target-relative features (e.g. `goal_err_slice` on
    /// randomized-target tasks like `Reacher` so `goal_jepa_latent` is target-angle invariant).
    feature_slice: Option<(usize, usize)>,
    /// Row-major weights `[jepa_dim, state_dim + 1]`.
    weights: Vec<f32>,
    lr: f32,
    goal_jepa_latent: Option<Vec<f32>>,
    best_goal_reward: f32,
    updates: u64,
}

impl StateToJepaBridge {
    pub fn new(state_dim: usize, jepa_dim: usize) -> Self {
        Self::new_with_slice(state_dim, jepa_dim, None)
    }

    pub fn new_with_slice(
        state_dim: usize,
        jepa_dim: usize,
        feature_slice: Option<(usize, usize)>,
    ) -> Self {
        let s = match feature_slice {
            Some((lo, hi)) if hi > lo => hi - lo,
            _ => state_dim.max(1),
        };
        let d = jepa_dim.max(4);
        let in_dim = s + 1;
        // Deterministic tiny orthogonal-ish initialization so initial projection is non-zero
        let mut weights = vec![0.0_f32; d * in_dim];
        for row in 0..d {
            let col = row % s;
            let sign = if (row / s).is_multiple_of(2) { 1.0 } else { -1.0 };
            weights[row * in_dim + col] = sign * 0.15;
        }
        Self {
            state_dim: s,
            jepa_dim: d,
            feature_slice,
            weights,
            lr: 0.12,
            goal_jepa_latent: None,
            best_goal_reward: 0.0,
            updates: 0,
        }
    }

    #[inline]
    fn select_features<'a>(&self, z_state: &'a [f32]) -> &'a [f32] {
        match self.feature_slice {
            Some((lo, hi)) if hi <= z_state.len() && hi > lo => &z_state[lo..hi],
            _ => z_state,
        }
    }

    pub fn updates(&self) -> u64 {
        self.updates
    }

    pub fn has_goal(&self) -> bool {
        self.goal_jepa_latent.is_some()
    }

    pub fn best_goal_reward(&self) -> f32 {
        self.best_goal_reward
    }

    /// Pre-projects `goal_jepa_latent` through `progress_cache` once outside a CEM loop.
    pub fn goal_coords(&self, progress_cache: &HostProgressHeadCache) -> Option<Vec<f32>> {
        self.goal_jepa_latent
            .as_ref()
            .map(|g| progress_cache.project(g))
    }

    /// Projects `z_state` into a unit-normalized `jepa_dim`-D workspace latent vector.
    pub fn project(&self, z_state: &[f32]) -> Vec<f32> {
        let feats = self.select_features(z_state);
        let in_dim = self.state_dim + 1;
        let mut raw = vec![0.0_f32; self.jepa_dim];
        for (row, dst) in raw.iter_mut().enumerate() {
            let start = row * in_dim;
            let mut acc = 0.0_f32;
            for c in 0..self.state_dim {
                let x = clean_f32(feats.get(c).copied().unwrap_or(0.0)).clamp(-5.0, 5.0);
                acc += self.weights[start + c] * x;
            }
            acc += self.weights[start + self.state_dim];
            *dst = if acc.is_finite() { acc } else { 0.0 };
        }
        l2_normalize(&raw)
    }

    /// Updates the linear bridge from a real `(z_state, engine.workspace_summary())` pair
    /// and refreshes the online JEPA goal anchor whenever `reward` meets or exceeds the running
    /// high-reward frontier.
    pub fn update(&mut self, z_state: &[f32], workspace_latent: &[f32], reward: f32) {
        if workspace_latent.len() != self.jepa_dim {
            return;
        }
        let feats = self.select_features(z_state);
        let target = l2_normalize(workspace_latent);
        let in_dim = self.state_dim + 1;

        let mut x = vec![0.0_f32; in_dim];
        for (c, dst) in x.iter_mut().enumerate().take(self.state_dim) {
            *dst = clean_f32(feats.get(c).copied().unwrap_or(0.0)).clamp(-5.0, 5.0);
        }
        x[self.state_dim] = 1.0;

        let x_norm_sq: f32 = x.iter().map(|v| v * v).sum::<f32>().max(1.0);
        let step_lr = self.lr / x_norm_sq;

        for (row, &tgt_v) in target.iter().enumerate() {
            let start = row * in_dim;
            let mut pred = 0.0_f32;
            for (c, &xc) in x.iter().enumerate() {
                pred += self.weights[start + c] * xc;
            }
            let err = (clean_f32(tgt_v) - clean_f32(pred)).clamp(-2.0, 2.0);
            for (c, &xc) in x.iter().enumerate() {
                let updated = self.weights[start + c] * 0.9995 + step_lr * err * xc;
                self.weights[start + c] = if updated.is_finite() {
                    updated.clamp(-3.0, 3.0)
                } else {
                    0.0
                };
            }
        }

        let r = clean_f32(reward).clamp(0.0, 1.0);
        if self.goal_jepa_latent.is_none() || r >= (self.best_goal_reward * 0.92).max(0.05) {
            if r > self.best_goal_reward {
                self.best_goal_reward = r;
            }
            match &mut self.goal_jepa_latent {
                Some(goal) => {
                    for (g, &t) in goal.iter_mut().zip(target.iter()) {
                        *g = 0.75 * *g + 0.25 * t;
                    }
                    let normed = l2_normalize(goal);
                    goal.copy_from_slice(&normed);
                }
                None => {
                    self.goal_jepa_latent = Some(target);
                }
            }
        }
        self.updates = self.updates.saturating_add(1);
    }

    /// Fast quasimetric goal bonus using pre-projected `goal_coords`.
    pub fn quasimetric_goal_bonus_preprojected(
        &self,
        z_state: &[f32],
        progress_cache: &HostProgressHeadCache,
        goal_coords: &[f32],
    ) -> f32 {
        let z_jepa = self.project(z_state);
        let fu = progress_cache.project(&z_jepa);
        let d = HostProgressHeadCache::quasimetric_from_host_coords(&fu, goal_coords);
        if d.is_finite() {
            0.45 * (-0.85 * d.max(0.0)).exp()
        } else {
            0.0
        }
    }

    /// Scores an imagined terminal state `z_state` using `WorkspaceModel`'s asymmetric
    /// quasimetric distance `d(z_pred -> z_goal)` in `[0.0, 0.45]`.
    pub fn quasimetric_goal_bonus(
        &self,
        z_state: &[f32],
        progress_cache: &HostProgressHeadCache,
    ) -> f32 {
        let Some(goal_coords) = self.goal_coords(progress_cache) else {
            return 0.0;
        };
        self.quasimetric_goal_bonus_preprojected(z_state, progress_cache, &goal_coords)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use burn::prelude::Device;
    use neuroaxis_core::{ArbitratorConfig, NmiReason, SkillId};
    use neuroaxis_workspace::{
        S1SkillBank, S2ToS1Compiler, SafetyConfig, System1Runtime, WorkspaceConfig, WorkspaceModel,
    };

    fn sample_obs(task: MujocoTaskKind) -> MujocoObservation {
        MujocoObservation {
            task,
            step: 1,
            sim_time: 0.02,
            qpos: vec![0.0; 9],
            qvel: vec![0.0; 9],
            sensordata: vec![0.0; 10],
            actuator_ctrl: vec![0.0; task.actuator_count()],
            effector_pos: [0.0, 0.0, 0.01],
            target_pos: [0.15, 0.0, 0.01],
            distance_to_target: 0.15,
            torso_height: 1.25,
            torso_upright: 0.98,
            horizontal_vel: 0.2,
            pole_cos: 1.0,
            dmcontrol_reward: 0.5,
            reward: 0.5,
            valence: 0.0,
            rgb_frame: None,
            depth_frame_m: None,
            camera_extrinsics: None,
        }
    }

    #[test]
    fn physical_affect_cues_detect_walker_fall_and_wall_hazard() {
        let mut upright = sample_obs(MujocoTaskKind::WalkerWalk);
        let cues_ok = compute_physical_affect_cues(None, &upright, &[0.2; 6]);
        assert!(cues_ok.hazard_contact < 0.15);
        assert!(cues_ok.empowerment_proxy > 0.7);

        upright.torso_height = 0.42;
        upright.torso_upright = 0.10;
        let cues_fall = compute_physical_affect_cues(None, &upright, &[0.2; 6]);
        assert!(
            cues_fall.hazard_contact >= 0.70,
            "expected high fall hazard, got {}",
            cues_fall.hazard_contact
        );
        assert!(cues_fall.empowerment_proxy < 0.25);

        let mut pm = sample_obs(MujocoTaskKind::PointMass);
        pm.qpos[0] = 0.289;
        let cues_wall = compute_physical_affect_cues(None, &pm, &[0.3, 0.0]);
        assert!(cues_wall.hazard_contact >= 0.25);
    }

    #[test]
    fn state_to_jepa_bridge_converges_and_ranks_goal_closer_via_quasimetric() {
        let dim = 32;
        let device = Device::flex();
        let cfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let cache = model.host_progress_cache().expect("progress cache");

        let mut bridge = StateToJepaBridge::new(4, dim);
        let goal_ws = l2_normalize(&(0..dim).map(|i| if i < 16 { 1.0 } else { -0.5 }).collect::<Vec<_>>());
        let far_ws = l2_normalize(&(0..dim).map(|i| if i < 16 { -1.0 } else { 0.8 }).collect::<Vec<_>>());
        let z_goal = vec![0.0_f32, 0.0, 0.0, 0.0];
        let z_far = vec![2.5_f32, -2.0, 1.5, -1.0];

        for _ in 0..45 {
            bridge.update(&z_far, &far_ws, 0.05);
            bridge.update(&z_goal, &goal_ws, 0.95);
        }
        assert!(bridge.has_goal());
        let b_goal = bridge.quasimetric_goal_bonus(&z_goal, &cache);
        let b_far = bridge.quasimetric_goal_bonus(&z_far, &cache);
        assert!(
            b_goal > b_far,
            "expected quasimetric bonus higher at goal ({b_goal:.4}) than far ({b_far:.4})"
        );
    }

    #[test]
    fn s2_demos_compile_into_immutable_s1_skill_and_trigger_nmi_on_pain_spike() {
        let mut demos = Vec::new();
        let calm = AffectSnapshot::default();
        for i in 0..24 {
            let mut obs = sample_obs(MujocoTaskKind::PointMass);
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            obs.qpos[0] = -0.2 * sign;
            obs.effector_pos = [-0.2 * sign, 0.0, 0.01];
            obs.target_pos = [0.0, 0.0, 0.01];
            let act = [0.8 * sign, 0.0];
            demos.push(action_to_s1_demo(&obs, &act, &calm, 0.05, i as u64 * 20));
        }

        let (skill_opt, rep) = S2ToS1Compiler::compile_skill(
            SkillId::new("mujoco_point_mass_test"),
            &demos,
            0.70,
            48,
            0.03,
            10,
        )
        .expect("compile s1");
        let skill = skill_opt.expect("skill graduated");
        assert!(rep.graduated && rep.val_agreement >= 0.70);
        let cksum_before = skill.weights_checksum();

        let mut bank = S1SkillBank::new();
        bank.insert_compiled(skill, true);
        let mut s1 = System1Runtime::spawn(
            bank,
            SafetyConfig::default(),
            ArbitratorConfig::default(),
            50.0,
        )
        .expect("spawn s1");

        let obs = sample_obs(MujocoTaskKind::PointMass);
        s1.update_observation(obs_to_s1_observation(&obs, &calm, 0.05, 100));
        std::thread::sleep(Duration::from_millis(60));
        let tel = s1.telemetry();
        assert!(tel.s1_ticks >= 1, "expected live S1 ticks, got {}", tel.s1_ticks);

        // Inject real pain spike -> S1 Arbitrator must fire PainSpike NMI
        let painful = AffectSnapshot {
            pain: 0.85,
            ..AffectSnapshot::default()
        };
        s1.update_observation(obs_to_s1_observation(&obs, &painful, 0.1, 160));
        let nmi = s1
            .recv_nmi_timeout(Duration::from_millis(250))
            .expect("expected NMI on pain spike");
        assert_eq!(nmi.reason, NmiReason::PainSpike);
        assert_eq!(
            s1.active_skill_checksum(),
            Some(cksum_before),
            "S1 weights must remain strictly read-only"
        );
        s1.stop();
    }
}
