//! Real 3D MuJoCo physics & headless EGL camera wrapper (`#[cfg(feature = "mujoco")]`).

use std::f64::consts::PI;
use std::sync::Arc;

use mujoco_rs::prelude::*;
use mujoco_rs::renderer::MjRenderer;
use neuroaxis_core::{
    ElectricalSignalFrame, ModalityId, SensoryFrame, SensoryInput, l2_norm, l2_normalize,
};
use neuroaxis_workspace::{
    InputPipeline, RgbImageFrame, SensorRawInput, SensorTelemetryPipeline,
    VisionFileOrFramePipeline, encode_motion_delta,
};

use crate::rewards::{
    reward_cartpole_swingup, reward_cheetah_run, reward_hopper_hop, reward_point_mass_easy,
    reward_quadruped_walk, reward_reacher_easy, reward_walker_walk,
};
use crate::scenes::{
    DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH, MujocoCameraExtrinsics, MujocoError,
    MujocoObservation, MujocoTaskKind, obs_to_sensor_channels,
};

/// Safe wrapper around MuJoCo's `MjModel`, `MjData`, and optional headless EGL `MjRenderer`.
pub struct MujocoEnv {
    task: MujocoTaskKind,
    model: Arc<MjModel>,
    data: MjData<Arc<MjModel>>,
    renderer: Option<MjRenderer>,
    renderer_warning: Option<String>,
    substeps: usize,
    camera_width: u32,
    camera_height: u32,
    enable_depth: bool,
    active_cam_id: Option<usize>,
    step_count: u64,
    last_vision_z: Option<Vec<f32>>,
}

impl MujocoEnv {
    /// Loads the MJCF scene for `task` and optionally initializes a `128x128` headless EGL camera.
    pub fn new(task: MujocoTaskKind, enable_camera: bool) -> Result<Self, MujocoError> {
        Self::new_inner(task, enable_camera, false, DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT)
    }

    /// Loads the MJCF scene with synchronized RGB, metric depth (`Z` in metres), and 6-DoF
    /// camera extrinsics rendering enabled (`M136-1`).
    pub fn new_with_rgbd(
        task: MujocoTaskKind,
        width: u32,
        height: u32,
    ) -> Result<Self, MujocoError> {
        Self::new_inner(task, true, true, width, height)
    }

    fn new_inner(
        task: MujocoTaskKind,
        enable_camera: bool,
        enable_depth: bool,
        camera_width: u32,
        camera_height: u32,
    ) -> Result<Self, MujocoError> {
        let model = Arc::new(MjModel::from_xml_string(task.mjcf_xml()).map_err(|e| {
            MujocoError::Physics(format!("failed loading MJCF '{}': {e}", task.as_str()))
        })?);
        let data = MjData::new(Arc::clone(&model));

        let mut renderer = None;
        let mut renderer_warning = None;
        let mut active_cam_id = None;
        if enable_camera {
            let mut builder = MjRenderer::builder()
                .width(camera_width)
                .height(camera_height)
                .rgb(true)
                .depth(enable_depth);
            if let Some(cam_id) = model.name_to_id(MjtObjBase::mjOBJ_CAMERA, "ego_cam") {
                builder = builder.camera(MjvCamera::new_fixed(cam_id));
                if cam_id >= 0 {
                    active_cam_id = Some(cam_id as usize);
                }
            } else if model.ffi().ncam > 0 {
                active_cam_id = Some(0);
            }
            match builder.build(&model) {
                Ok(r) => {
                    renderer = Some(r);
                }
                Err(e) => {
                    renderer_warning = Some(format!(
                        "headless EGL renderer unavailable ({e}); continuing with proprioception+touch"
                    ));
                }
            }
        }

        let mut env = Self {
            task,
            model,
            data,
            renderer,
            renderer_warning,
            substeps: task.default_substeps(),
            camera_width,
            camera_height,
            enable_depth,
            active_cam_id,
            step_count: 0,
            last_vision_z: None,
        };
        env.reset();
        Ok(env)
    }

    pub fn task(&self) -> MujocoTaskKind {
        self.task
    }

    pub fn actuator_count(&self) -> usize {
        self.data.ctrl().len()
    }

    pub fn has_camera(&self) -> bool {
        self.renderer.is_some()
    }

    pub fn renderer_warning(&self) -> Option<&str> {
        self.renderer_warning.as_deref()
    }

    /// Resets the simulation to the deterministic demo initial pose.
    pub fn reset(&mut self) {
        self.data.reset();
        let init_q = self.task.initial_qpos();
        {
            let qpos = self.data.qpos_mut();
            for (dst, &val) in qpos.iter_mut().zip(init_q.iter()) {
                *dst = val;
            }
        }
        if self.task == MujocoTaskKind::Reacher && !self.data.mocap_pos().is_empty() {
            self.data.mocap_pos_mut()[0] = [0.14, 0.10, 0.01];
        }
        self.data.ctrl_mut().fill(0.0);
        self.data.forward();
        self.step_count = 0;
        self.last_vision_z = None;
    }

    /// Resets the simulation using official DMControl randomized episode initialization for `seed`.
    pub fn reset_dmcontrol(&mut self, seed: u64) {
        self.data.reset();
        let mut rng = seed ^ 0xA5A5_5A5A_F00D_CAFE;
        let next_u = |st: &mut u64| -> f64 {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*st >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let next_range = |st: &mut u64, lo: f64, hi: f64| -> f64 { lo + (hi - lo) * next_u(st) };

        match self.task {
            MujocoTaskKind::PointMass => {
                // Random position away from origin target (so agent must genuinely navigate to target)
                let angle = next_range(&mut rng, -PI, PI);
                let radius = next_range(&mut rng, 0.12, 0.26);
                let qpos = self.data.qpos_mut();
                if qpos.len() >= 2 {
                    qpos[0] = (radius * angle.cos()).clamp(-0.27, 0.27);
                    qpos[1] = (radius * angle.sin()).clamp(-0.27, 0.27);
                }
            }
            MujocoTaskKind::Reacher => {
                let q0 = next_range(&mut rng, -PI, PI);
                let q1 = next_range(&mut rng, -2.2, 2.2);
                {
                    let qpos = self.data.qpos_mut();
                    if qpos.len() >= 2 {
                        qpos[0] = q0;
                        qpos[1] = q1;
                    }
                }
                if !self.data.mocap_pos().is_empty() {
                    let t_angle = next_range(&mut rng, -PI, PI);
                    let t_rad = next_range(&mut rng, 0.06, 0.20);
                    self.data.mocap_pos_mut()[0] =
                        [t_rad * t_angle.cos(), t_rad * t_angle.sin(), 0.01];
                }
            }
            MujocoTaskKind::CartPole => {
                // Official DMControl `cartpole-swingup`: pole starts hanging straight down (theta ~ PI)
                let qpos = self.data.qpos_mut();
                if qpos.len() >= 2 {
                    qpos[0] = next_range(&mut rng, -0.02, 0.02);
                    qpos[1] = PI + next_range(&mut rng, -0.02, 0.02);
                }
            }
            MujocoTaskKind::WalkerWalk => {
                let qpos = self.data.qpos_mut();
                if qpos.len() >= 9 {
                    qpos[0] = 0.0;
                    qpos[1] = 0.0;
                    qpos[2] = next_range(&mut rng, -0.05, 0.05);
                    for slot in qpos.iter_mut().take(9).skip(3) {
                        *slot = next_range(&mut rng, -0.15, 0.15);
                    }
                }
            }
            MujocoTaskKind::CheetahRun => {
                let qpos = self.data.qpos_mut();
                if qpos.len() >= 9 {
                    qpos[0] = 0.0;
                    qpos[1] = 0.0;
                    qpos[2] = next_range(&mut rng, -0.05, 0.05);
                    for slot in qpos.iter_mut().take(9).skip(3) {
                        *slot = next_range(&mut rng, -0.10, 0.10);
                    }
                }
            }
            MujocoTaskKind::HopperHop => {
                let qpos = self.data.qpos_mut();
                if qpos.len() >= 7 {
                    qpos[0] = 0.0;
                    qpos[1] = 0.0;
                    qpos[2] = next_range(&mut rng, -0.05, 0.05);
                    for slot in qpos.iter_mut().take(7).skip(3) {
                        *slot = next_range(&mut rng, -0.10, 0.10);
                    }
                }
            }
            MujocoTaskKind::QuadrupedWalk => {
                let qpos = self.data.qpos_mut();
                if qpos.len() >= 19 {
                    qpos[0] = 0.0;
                    qpos[1] = 0.0;
                    qpos[2] = 0.42;
                    qpos[3] = 1.0;
                    qpos[4] = 0.0;
                    qpos[5] = 0.0;
                    qpos[6] = 0.0;
                    for slot in qpos.iter_mut().take(19).skip(7) {
                        *slot = next_range(&mut rng, -0.10, 0.10);
                    }
                }
            }
        }
        self.data.ctrl_mut().fill(0.0);
        self.data.forward();
        self.step_count = 0;
        self.last_vision_z = None;
    }

    /// Applies bounded continuous controls (clamped to `[-1.0, 1.0]`, sanitizing non-finite values).
    pub fn apply_controls(&mut self, ctrls: &[f32]) {
        let ctrl_slice = self.data.ctrl_mut();
        for (idx, dst) in ctrl_slice.iter_mut().enumerate() {
            let raw = ctrls.get(idx).copied().unwrap_or(0.0);
            *dst = if raw.is_finite() {
                f64::from(raw.clamp(-1.0, 1.0))
            } else {
                0.0
            };
        }
    }

    /// Applies a safety-bounded [`ElectricalSignalFrame`] (`M23`), strictly enforcing `0.0`
    /// torques whenever `frame.safe_idle_cutoff` is true.
    pub fn apply_electrical_frame(&mut self, frame: &ElectricalSignalFrame) {
        let ctrl_slice = self.data.ctrl_mut();
        if frame.safe_idle_cutoff {
            ctrl_slice.fill(0.0);
            return;
        }
        for (idx, dst) in ctrl_slice.iter_mut().enumerate() {
            let val = frame
                .channels
                .get(idx)
                .map(|c| {
                    if c.value.is_finite() {
                        c.value.clamp(c.min_bound, c.max_bound).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .unwrap_or(0.0);
            *dst = f64::from(val);
        }
    }

    /// Returns the maximum absolute actuator control currently applied.
    pub fn max_abs_ctrl(&self) -> f32 {
        self.data
            .ctrl()
            .iter()
            .map(|&v| v.abs() as f32)
            .fold(0.0_f32, f32::max)
    }

    /// Advances physics by `self.substeps` integration steps and returns the new observation.
    pub fn step_physics(&mut self) -> Result<MujocoObservation, MujocoError> {
        for _ in 0..self.substeps {
            self.data.step();
        }
        self.step_count = self.step_count.saturating_add(1);
        self.observe_with_camera(true)
    }

    /// Executes `action_repeat` official DMControl control steps (each running
    /// `task.dmcontrol_control_substeps()` physics steps) and sums the exact official per-step
    /// DMControl reward across every control step.
    pub fn step_dmcontrol_action(
        &mut self,
        ctrls: &[f32],
        action_repeat: usize,
        render_camera: bool,
    ) -> Result<(MujocoObservation, f32), MujocoError> {
        self.apply_controls(ctrls);
        let repeat = action_repeat.max(1);
        let substeps = self.task.dmcontrol_control_substeps();
        let mut reward_sum = 0.0_f64;

        for _ in 0..repeat {
            for _ in 0..substeps {
                self.data.step();
            }
            self.step_count = self.step_count.saturating_add(1);
            self.data.forward();
            reward_sum += self.compute_current_dmcontrol_reward();
        }

        let obs = self.observe_with_camera(render_camera)?;
        Ok((obs, reward_sum as f32))
    }

    /// Reads the current observation (rendering camera if enabled).
    pub fn observe(&mut self) -> Result<MujocoObservation, MujocoError> {
        self.observe_with_camera(true)
    }

    /// Reads the current observation, optionally skipping EGL rendering on training steps.
    pub fn observe_with_camera(
        &mut self,
        render_camera: bool,
    ) -> Result<MujocoObservation, MujocoError> {
        self.data.forward();

        let qpos: Vec<f32> = self.data.qpos().iter().map(|&v| v as f32).collect();
        let qvel: Vec<f32> = self.data.qvel().iter().map(|&v| v as f32).collect();
        let sensordata: Vec<f32> = self.data.sensordata().iter().map(|&v| v as f32).collect();
        let actuator_ctrl: Vec<f32> = self.data.ctrl().iter().map(|&v| v as f32).collect();

        let (effector_pos, target_pos, torso_height, torso_upright, horizontal_vel, pole_cos) =
            match self.task {
                MujocoTaskKind::PointMass | MujocoTaskKind::Reacher => {
                    let eff = [
                        sensordata.get(1).copied().unwrap_or(0.0),
                        sensordata.get(2).copied().unwrap_or(0.0),
                        sensordata.get(3).copied().unwrap_or(0.0),
                    ];
                    let tgt = [
                        sensordata.get(4).copied().unwrap_or(0.0),
                        sensordata.get(5).copied().unwrap_or(0.0),
                        sensordata.get(6).copied().unwrap_or(0.0),
                    ];
                    (eff, tgt, 0.0, 1.0, 0.0, 1.0)
                }
                MujocoTaskKind::CartPole => {
                    let eff = [
                        sensordata.get(1).copied().unwrap_or(0.0),
                        sensordata.get(2).copied().unwrap_or(0.0),
                        sensordata.get(3).copied().unwrap_or(0.0),
                    ];
                    let tgt = [
                        sensordata.get(4).copied().unwrap_or(0.0),
                        sensordata.get(5).copied().unwrap_or(0.0),
                        sensordata.get(6).copied().unwrap_or(0.0),
                    ];
                    // pole_zaxis sensor starts at index 7: [zx, zy, zz]
                    let p_cos = sensordata
                        .get(9)
                        .copied()
                        .unwrap_or_else(|| qpos.get(1).copied().unwrap_or(0.0).cos());
                    (eff, tgt, 0.0, p_cos, qvel.first().copied().unwrap_or(0.0), p_cos)
                }
                MujocoTaskKind::WalkerWalk | MujocoTaskKind::CheetahRun | MujocoTaskKind::HopperHop => {
                    // sensors: [subtreelinvel(3), torso_pos(3), torso_zaxis(3), ...]
                    let hvel = sensordata.first().copied().unwrap_or(0.0);
                    let tpos = [
                        sensordata.get(3).copied().unwrap_or(0.0),
                        sensordata.get(4).copied().unwrap_or(0.0),
                        sensordata.get(5).copied().unwrap_or(1.0),
                    ];
                    let upright = sensordata.get(8).copied().unwrap_or(1.0);
                    let target = [tpos[0] + 1.0, 0.0, tpos[2]];
                    (tpos, target, tpos[2], upright, hvel, upright)
                }
                MujocoTaskKind::QuadrupedWalk => {
                    let hvel = sensordata.first().copied().unwrap_or(0.0);
                    let tpos = [
                        sensordata.get(3).copied().unwrap_or(0.0),
                        sensordata.get(4).copied().unwrap_or(0.0),
                        sensordata.get(5).copied().unwrap_or(0.42),
                    ];
                    let upright = sensordata.get(8).copied().unwrap_or(1.0);
                    let target = [tpos[0] + 1.0, tpos[1], 0.42];
                    (tpos, target, tpos[2], upright, hvel, upright)
                }
            };

        let dx = target_pos[0] - effector_pos[0];
        let dy = target_pos[1] - effector_pos[1];
        let dz = target_pos[2] - effector_pos[2];
        let distance_to_target = match self.task {
            MujocoTaskKind::PointMass | MujocoTaskKind::Reacher => (dx * dx + dy * dy).sqrt(),
            MujocoTaskKind::CartPole
            | MujocoTaskKind::WalkerWalk
            | MujocoTaskKind::CheetahRun
            | MujocoTaskKind::HopperHop
            | MujocoTaskKind::QuadrupedWalk => (dx * dx + dy * dy + dz * dz).sqrt(),
        };

        let dmcontrol_reward = self.compute_current_dmcontrol_reward() as f32;
        let reward = dmcontrol_reward;
        let valence = (reward * 2.0 - 1.0).clamp(-1.0, 1.0);

        let (rgb_frame, depth_frame_m, camera_extrinsics) = if render_camera {
            self.render_rgbd_pose_frame()?
        } else {
            (None, None, None)
        };

        Ok(MujocoObservation {
            task: self.task,
            step: self.step_count,
            sim_time: self.data.time(),
            qpos,
            qvel,
            sensordata,
            actuator_ctrl,
            effector_pos,
            target_pos,
            distance_to_target,
            torso_height,
            torso_upright,
            horizontal_vel,
            pole_cos,
            dmcontrol_reward,
            reward,
            valence,
            rgb_frame,
            depth_frame_m,
            camera_extrinsics,
        })
    }

    fn compute_current_dmcontrol_reward(&self) -> f64 {
        let sd = self.data.sensordata();
        let ctrl = self.data.ctrl();
        match self.task {
            MujocoTaskKind::PointMass => {
                let ex = sd.get(1).copied().unwrap_or(0.0);
                let ey = sd.get(2).copied().unwrap_or(0.0);
                let tx = sd.get(4).copied().unwrap_or(0.0);
                let ty = sd.get(5).copied().unwrap_or(0.0);
                let dist = ((tx - ex).powi(2) + (ty - ey).powi(2)).sqrt();
                reward_point_mass_easy(dist, 0.015, ctrl)
            }
            MujocoTaskKind::Reacher => {
                let ex = sd.get(1).copied().unwrap_or(0.0);
                let ey = sd.get(2).copied().unwrap_or(0.0);
                let tx = sd.get(4).copied().unwrap_or(0.0);
                let ty = sd.get(5).copied().unwrap_or(0.0);
                let dist = ((tx - ex).powi(2) + (ty - ey).powi(2)).sqrt();
                reward_reacher_easy(dist, 0.05, 0.01)
            }
            MujocoTaskKind::CartPole => {
                let cart_x = self.data.qpos().first().copied().unwrap_or(0.0);
                let pole_cos = sd
                    .get(9)
                    .copied()
                    .unwrap_or_else(|| self.data.qpos().get(1).copied().unwrap_or(0.0).cos());
                let ctrl0 = ctrl.first().copied().unwrap_or(0.0);
                let ang_vel = self.data.qvel().get(1).copied().unwrap_or(0.0);
                reward_cartpole_swingup(cart_x, pole_cos, ctrl0, ang_vel)
            }
            MujocoTaskKind::WalkerWalk => {
                let horiz_vel = sd.first().copied().unwrap_or(0.0);
                let torso_h = sd.get(5).copied().unwrap_or(0.0);
                let torso_up = sd.get(8).copied().unwrap_or(0.0);
                reward_walker_walk(torso_h, torso_up, horiz_vel)
            }
            MujocoTaskKind::CheetahRun => {
                let horiz_vel = sd.first().copied().unwrap_or(0.0);
                reward_cheetah_run(horiz_vel)
            }
            MujocoTaskKind::HopperHop => {
                let horiz_vel = sd.first().copied().unwrap_or(0.0);
                let torso_h = sd.get(5).copied().unwrap_or(0.0);
                let foot_h = sd.get(11).copied().unwrap_or(0.0);
                reward_hopper_hop(torso_h, foot_h, horiz_vel)
            }
            MujocoTaskKind::QuadrupedWalk => {
                let vx = sd.first().copied().unwrap_or(0.0);
                let torso_up = sd.get(8).copied().unwrap_or(0.0);
                reward_quadruped_walk(torso_up, vx)
            }
        }
    }

    fn current_camera_extrinsics(&self) -> Option<MujocoCameraExtrinsics> {
        let cam_id = self.active_cam_id?;
        let xpos = self.data.cam_xpos();
        let xmat = self.data.cam_xmat();
        let fovys = self.model.cam_fovy();
        let p = xpos.get(cam_id)?;
        let m = xmat.get(cam_id)?;
        let fovy = fovys.get(cam_id).copied().unwrap_or(45.0) as f32;
        Some(MujocoCameraExtrinsics {
            cam_pos: [p[0] as f32, p[1] as f32, p[2] as f32],
            cam_rot_row_major: [
                m[0] as f32, m[1] as f32, m[2] as f32,
                m[3] as f32, m[4] as f32, m[5] as f32,
                m[6] as f32, m[7] as f32, m[8] as f32,
            ],
            fovy_deg: if fovy.is_finite() && fovy > 5.0 { fovy } else { 45.0 },
        })
    }

    fn render_rgbd_pose_frame(
        &mut self,
    ) -> Result<
        (
            Option<RgbImageFrame>,
            Option<Vec<f32>>,
            Option<MujocoCameraExtrinsics>,
        ),
        MujocoError,
    > {
        let Some(renderer) = self.renderer.as_mut() else {
            return Ok((None, None, None));
        };
        renderer
            .sync_data(&mut self.data)
            .map_err(|e| MujocoError::Renderer(e.to_string()))?;
        renderer
            .render()
            .map_err(|e| MujocoError::Renderer(e.to_string()))?;
        let expected_px = (self.camera_width as usize).saturating_mul(self.camera_height as usize);
        let rgb = if let Some(flat) = renderer.rgb_flat() {
            let expected_rgb = expected_px.saturating_mul(3);
            if flat.len() == expected_rgb {
                Some(RgbImageFrame::new(
                    self.camera_width,
                    self.camera_height,
                    flat.to_vec(),
                )?)
            } else {
                None
            }
        } else {
            None
        };
        let depth = if self.enable_depth {
            renderer.depth_flat().and_then(|d| {
                if d.len() == expected_px {
                    Some(d.to_vec())
                } else {
                    None
                }
            })
        } else {
            None
        };
        let extrinsics = self.current_camera_extrinsics();
        Ok((rgb, depth, extrinsics))
    }

    /// Rolls out `n_frames` with deterministic varied controls and returns synchronized
    /// `(rgb_frame, metric_depth_m, camera_extrinsics)` tuples (`M136-1`).
    pub fn render_rgbd_pose_clip(
        &mut self,
        n_frames: usize,
        seed: u64,
    ) -> Result<Vec<(RgbImageFrame, Vec<f32>, MujocoCameraExtrinsics)>, MujocoError> {
        if !self.enable_depth {
            return Err(MujocoError::Renderer(
                "render_rgbd_pose_clip requires MujocoEnv::new_with_rgbd".to_string(),
            ));
        }
        self.reset();
        let nu = self.actuator_count();
        let mut rng = seed ^ 0xA3C5_9AC3_0013_6001;
        let next_f = |s: &mut u64| -> f32 {
            *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let phase: Vec<f32> = (0..nu).map(|_| next_f(&mut rng) * 6.283_185).collect();
        let freq: Vec<f32> = (0..nu).map(|_| 0.25 + next_f(&mut rng) * 0.55).collect();
        let amp: Vec<f32> = (0..nu).map(|_| 0.35 + next_f(&mut rng) * 0.65).collect();
        let mut out = Vec::with_capacity(n_frames);
        for ti in 0..n_frames {
            let ctrls: Vec<f32> = (0..nu)
                .map(|j| (amp[j] * (phase[j] + freq[j] * ti as f32).sin()).clamp(-1.0, 1.0))
                .collect();
            self.apply_controls(&ctrls);
            for _ in 0..self.substeps {
                self.data.step();
            }
            self.step_count = self.step_count.saturating_add(1);
            let (rgb_opt, depth_opt, ext_opt) = self.render_rgbd_pose_frame()?;
            if let (Some(rgb), Some(depth), Some(ext)) = (rgb_opt, depth_opt, ext_opt) {
                out.push((rgb, depth, ext));
            }
        }
        Ok(out)
    }

    /// Encodes a [`MujocoObservation`] into `neuroaxis`'s multimodal [`SensoryInput::MultiFrame`]
    /// combining proprioception/touch (`SensorTelemetryPipeline`), egocentric `128x128` RGB
    /// (`VisionFileOrFramePipeline`), and visual motion delta (`encode_motion_delta`).
    pub fn build_sensory_input(
        &mut self,
        obs: &MujocoObservation,
        dim: usize,
    ) -> Result<SensoryInput, MujocoError> {
        let mut frames: Vec<SensoryFrame> = Vec::with_capacity(3);

        let sensor_channels = obs_to_sensor_channels(obs);
        frames.push(
            SensorTelemetryPipeline::sensor()
                .encode_frame(SensorRawInput::Snapshot(sensor_channels), dim)?,
        );

        if let Some(ref rgb) = obs.rgb_frame {
            let vis_frame = VisionFileOrFramePipeline::new().encode_rgb_frame(rgb, dim)?;
            let curr_z = l2_normalize(&vis_frame.embedding);
            if let Some(ref prev_z) = self.last_vision_z {
                let delta = encode_motion_delta(prev_z, &curr_z);
                if delta.len() == dim && l2_norm(&delta) > 1e-4 {
                    frames.push(SensoryFrame {
                        modality: ModalityId::new("vision_motion"),
                        embedding: delta,
                        raw_features: None,
                        text: None,
                        salience: 0.75,
                        source_summary: None,
                        is_imagination: false,
                        slots: Vec::new(),
                        slot_boxes: Vec::new(),
                    });
                }
            }
            self.last_vision_z = Some(curr_z);
            frames.push(vis_frame);
        }

        if frames.len() == 1 {
            Ok(SensoryInput::PerceptualFrame(frames.remove(0)))
        } else {
            Ok(SensoryInput::MultiFrame(frames))
        }
    }

    /// Exposes the underlying model DOF count for diagnostics.
    pub fn nq(&self) -> usize {
        self.model.nq() as usize
    }

    /// Returns the instantaneous contact-impulse activity magnitude (`H6`): combines active
    /// contact count (`ncon`) with the L2 norm of joint accelerations (`qacc`) so landings,
    /// collisions, and bounces produce a sharp spike relative to smooth airborne/idle frames.
    pub fn contact_impulse_norm(&self) -> f32 {
        let ncon = self.data.ncon() as f32;
        if ncon <= 0.0 {
            return 0.0;
        }
        let qacc_sq: f64 = self.data.qacc().iter().map(|&a| a * a).sum();
        let qacc_norm = (qacc_sq.sqrt() as f32).min(500.0);
        ncon * (1.0 + qacc_norm * 0.05)
    }
}
