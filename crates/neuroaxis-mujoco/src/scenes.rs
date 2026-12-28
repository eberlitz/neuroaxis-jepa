//! Official DMControl-faithful 3D MuJoCo MJCF scenes, observation contracts, state feature
//! encoders, and electrical channel configs.
//!
//! This module compiles unconditionally (without requiring `libmujoco.so`) so workspace-wide
//! `cargo clippy` and `cargo test` always validate scene definitions, sensor normalization, and
//! `ElectricalSignalConfig` mappings.

use neuroaxis_workspace::{ElectricalChannelSpec, ElectricalSignalConfig, RgbImageFrame};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default egocentric camera resolution matching `neuroaxis`'s `128x128` vision encoder (`M20b`).
pub const DEFAULT_CAMERA_WIDTH: u32 = 128;
pub const DEFAULT_CAMERA_HEIGHT: u32 = 128;

/// Structured errors returned by `neuroaxis-mujoco` (zero panics in production code).
#[derive(Debug, Error)]
pub enum MujocoError {
    #[error(
        "unknown MuJoCo task '{0}' (expected one of: point_mass, reacher, cartpole, walker)"
    )]
    UnknownTask(String),
    #[error("MuJoCo physics error: {0}")]
    Physics(String),
    #[error("MuJoCo renderer error: {0}")]
    Renderer(String),
    #[error("workspace error: {0}")]
    Workspace(#[from] neuroaxis_workspace::WorkspaceError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error(
        "feature `mujoco` is not enabled; rebuild with `--features mujoco` and `MUJOCO_DYNAMIC_LINK_DIR` set"
    )]
    FeatureDisabled,
}

/// Supported DMControl-faithful 3D physics tasks in `neuroaxis-mujoco`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MujocoTaskKind {
    /// 2-DOF planar point mass (`point_mass-easy`).
    PointMass,
    /// 2-DOF articulated planar robot arm (`reacher-easy`).
    Reacher,
    /// 1-DOF underactuated cart-pole (`cartpole-swingup`).
    CartPole,
    /// 6-DOF planar bipedal walker (`walker-walk`).
    WalkerWalk,
    /// 6-DOF planar cheetah (`cheetah-run`); simplified approximation of the DMControl scene,
    /// returns are not directly comparable to published DMControl scores.
    CheetahRun,
    /// 4-DOF planar hopper (`hopper-hop`); simplified approximation of the DMControl scene,
    /// returns are not directly comparable to published DMControl scores.
    HopperHop,
    /// 12-DOF 3D quadruped (`quadruped-walk`); simplified approximation of the DMControl scene,
    /// returns are not directly comparable to published DMControl scores.
    QuadrupedWalk,
}

impl MujocoTaskKind {
    pub fn from_str_name(raw: &str) -> Result<Self, MujocoError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "point_mass" | "pointmass" | "point-mass" | "point_mass-easy" => Ok(Self::PointMass),
            "reacher" | "arm" | "reacher-easy" | "reacher_easy" => Ok(Self::Reacher),
            "cartpole" | "cart_pole" | "cart-pole" | "cartpole-swingup" | "cartpole_swingup" => {
                Ok(Self::CartPole)
            }
            "walker" | "walker_walk" | "walker-walk" => Ok(Self::WalkerWalk),
            "cheetah" | "cheetah_run" | "cheetah-run" => Ok(Self::CheetahRun),
            "hopper" | "hopper_hop" | "hopper-hop" => Ok(Self::HopperHop),
            "quadruped" | "quadruped_walk" | "quadruped-walk" => Ok(Self::QuadrupedWalk),
            other => Err(MujocoError::UnknownTask(other.to_string())),
        }
    }

    /// Canonical headline DMControl set (official scenes with published baselines).
    pub fn all_dmcontrol() -> [Self; 4] {
        [
            Self::PointMass,
            Self::Reacher,
            Self::CartPole,
            Self::WalkerWalk,
        ]
    }

    /// Extended tasks backed by simplified approximate scenes (no published baselines).
    pub fn extended_dmcontrol() -> [Self; 3] {
        [Self::CheetahRun, Self::HopperHop, Self::QuadrupedWalk]
    }

    /// Every supported task (canonical + extended).
    pub fn all_tasks() -> [Self; 7] {
        [
            Self::PointMass,
            Self::Reacher,
            Self::CartPole,
            Self::WalkerWalk,
            Self::CheetahRun,
            Self::HopperHop,
            Self::QuadrupedWalk,
        ]
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::PointMass => "point_mass",
            Self::Reacher => "reacher",
            Self::CartPole => "cartpole",
            Self::WalkerWalk => "walker",
            Self::CheetahRun => "cheetah",
            Self::HopperHop => "hopper",
            Self::QuadrupedWalk => "quadruped",
        }
    }

    pub fn dmcontrol_name(self) -> &'static str {
        match self {
            Self::PointMass => "point_mass-easy",
            Self::Reacher => "reacher-easy",
            Self::CartPole => "cartpole-swingup",
            Self::WalkerWalk => "walker-walk",
            Self::CheetahRun => "cheetah-run",
            Self::HopperHop => "hopper-hop",
            Self::QuadrupedWalk => "quadruped-walk",
        }
    }

    pub fn actuator_names(self) -> &'static [&'static str] {
        match self {
            Self::PointMass => &["force_x", "force_y"],
            Self::Reacher => &["shoulder_torque", "elbow_torque"],
            Self::CartPole => &["cart_force"],
            Self::WalkerWalk => &[
                "right_hip",
                "right_knee",
                "right_ankle",
                "left_hip",
                "left_knee",
                "left_ankle",
            ],
            Self::CheetahRun => &["bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"],
            Self::HopperHop => &["waist", "hip", "knee", "ankle"],
            Self::QuadrupedWalk => &[
                "yaw_fl",
                "lift_fl",
                "extend_fl",
                "yaw_fr",
                "lift_fr",
                "extend_fr",
                "yaw_br",
                "lift_br",
                "extend_br",
                "yaw_bl",
                "lift_bl",
                "extend_bl",
            ],
        }
    }

    pub fn actuator_count(self) -> usize {
        self.actuator_names().len()
    }

    /// Maximum per-tick slew rate for `ElectricalSignalDecoder` safety limiting.
    pub fn max_slew_per_tick(self) -> f32 {
        match self {
            Self::PointMass => 0.65,
            Self::Reacher => 0.75,
            Self::CartPole | Self::WalkerWalk | Self::CheetahRun | Self::HopperHop | Self::QuadrupedWalk => 1.0,
        }
    }

    /// Number of physics integration substeps per cognitive demo epoch.
    pub fn default_substeps(self) -> usize {
        match self {
            Self::PointMass | Self::Reacher | Self::CartPole => 4,
            Self::WalkerWalk => 10,
            Self::CheetahRun | Self::HopperHop | Self::QuadrupedWalk => 4,
        }
    }

    /// Official DMControl physics substeps per 1 environment control step:
    /// - `point_mass` (`dt=0.02`, `control_dt=0.02`): `1`
    /// - `reacher` (`dt=0.02`, `control_dt=0.02`): `1`
    /// - `cartpole` (`dt=0.01`, `control_dt=0.01`): `1`
    /// - `walker` (`dt=0.0025`, `control_dt=0.025`): `10`
    /// - `cheetah` (`dt=0.01`, `control_dt=0.01`): `1`
    /// - `hopper` (`dt=0.005`, `control_dt=0.02`): `4`
    /// - `quadruped` (`dt=0.005`, `control_dt=0.02`): `4`
    pub fn dmcontrol_control_substeps(self) -> usize {
        match self {
            Self::PointMass | Self::Reacher | Self::CartPole | Self::CheetahRun => 1,
            Self::WalkerWalk => 10,
            Self::HopperHop | Self::QuadrupedWalk => 4,
        }
    }

    /// Standard action repeat (`2`, matching DreamerV3 & TD-MPC2 Table 12: 500 decisions x 2 = 1,000 steps).
    pub fn dmcontrol_action_repeat(self) -> usize {
        2
    }

    /// Whether this task has a continuous spatial goal-reaching distance (`PointMass`, `Reacher`).
    pub fn is_goal_reaching(self) -> bool {
        matches!(self, Self::PointMass | Self::Reacher)
    }

    /// Returns the self-contained MJCF XML definition for this task.
    /// Every scene defines `<visual><global offwidth="128" offheight="128"/></visual>` and
    /// a named camera `"ego_cam"`.
    pub fn mjcf_xml(self) -> &'static str {
        match self {
            Self::PointMass => POINT_MASS_MJCF,
            Self::Reacher => REACHER_MJCF,
            Self::CartPole => CARTPOLE_MJCF,
            Self::WalkerWalk => WALKER_WALK_MJCF,
            Self::CheetahRun => CHEETAH_RUN_MJCF,
            Self::HopperHop => HOPPER_HOP_MJCF,
            Self::QuadrupedWalk => QUADRUPED_WALK_MJCF,
        }
    }

    /// Default deterministic initial `qpos` for the short interactive `demo` mode.
    pub fn initial_qpos(self) -> &'static [f64] {
        match self {
            Self::PointMass => &[-0.22, -0.18],
            Self::Reacher => &[-0.95, 0.75],
            Self::CartPole => &[0.0, 0.14],
            Self::WalkerWalk => &[0.0, 0.0, 0.0, 0.1, -0.2, 0.05, -0.1, -0.2, 0.05],
            Self::CheetahRun => &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            Self::HopperHop => &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            Self::QuadrupedWalk => &[
                0.0, 0.0, 0.42, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.2, -0.4, 0.0, 0.2, -0.4, 0.0, 0.2, -0.4, 0.0, 0.2, -0.4,
            ],
        }
    }
}

/// 6-DoF camera extrinsics and vertical FOV exported alongside MuJoCo RGB-D frames (`M136-1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MujocoCameraExtrinsics {
    /// Camera world position `(x, y, z)` in metres.
    pub cam_pos: [f32; 3],
    /// Camera-to-world rotation matrix (row-major `3x3`, `det ≈ +1.0`).
    pub cam_rot_row_major: [f32; 9],
    /// Vertical field of view in degrees.
    pub fovy_deg: f32,
}

impl MujocoCameraExtrinsics {
    /// Normalized pinhole focal length `f / H = 0.5 / tan(fovy / 2)`.
    pub fn focal_norm(&self) -> f32 {
        let half_rad = (self.fovy_deg.clamp(10.0, 150.0) * 0.5).to_radians();
        0.5 / half_rad.tan().max(1e-4)
    }

    /// Determinant of `cam_rot_row_major` (for orthonormality checks).
    pub fn rot_det(&self) -> f32 {
        let r = &self.cam_rot_row_major;
        r[0] * (r[4] * r[8] - r[5] * r[7])
            - r[1] * (r[3] * r[8] - r[5] * r[6])
            + r[2] * (r[3] * r[7] - r[4] * r[6])
    }
}

/// Snapshot of a single MuJoCo physics step (strictly bounded & finite).
#[derive(Debug, Clone)]
pub struct MujocoObservation {
    pub task: MujocoTaskKind,
    pub step: u64,
    pub sim_time: f64,
    pub qpos: Vec<f32>,
    pub qvel: Vec<f32>,
    pub sensordata: Vec<f32>,
    pub actuator_ctrl: Vec<f32>,
    pub effector_pos: [f32; 3],
    pub target_pos: [f32; 3],
    pub distance_to_target: f32,
    pub torso_height: f32,
    pub torso_upright: f32,
    pub horizontal_vel: f32,
    pub pole_cos: f32,
    /// Official exact DMControl per-step reward in `[0.0, 1.0]`.
    pub dmcontrol_reward: f32,
    /// Task reward exposed to interactive demos (`== dmcontrol_reward`).
    pub reward: f32,
    pub valence: f32,
    pub rgb_frame: Option<RgbImageFrame>,
    /// Optional metric depth buffer (`width * height`, metres) when rendered with `depth=true` (`M136-1`).
    pub depth_frame_m: Option<Vec<f32>>,
    /// Optional 6-DoF camera extrinsics paired with `rgb_frame`/`depth_frame_m` (`M136-1`).
    pub camera_extrinsics: Option<MujocoCameraExtrinsics>,
}

/// Builds a safety-bounded [`ElectricalSignalConfig`] matching the task's actuators.
pub fn build_electrical_config(task: MujocoTaskKind) -> ElectricalSignalConfig {
    let slew = task.max_slew_per_tick();
    let channels = task
        .actuator_names()
        .iter()
        .map(|name| ElectricalChannelSpec::continuous(*name, -1.0, 1.0, slew))
        .collect();
    ElectricalSignalConfig {
        channels,
        ..ElectricalSignalConfig::default()
    }
}

/// Converts a [`MujocoObservation`] into a finite, normalized sensor channel vector
/// suitable for `SensorTelemetryPipeline` and `HardwareSensorPacket`.
pub fn obs_to_sensor_channels(obs: &MujocoObservation) -> Vec<f32> {
    let mut channels = Vec::with_capacity(obs.qpos.len() + obs.qvel.len() + obs.sensordata.len() + 7);
    for &q in &obs.qpos {
        channels.push(sanitize_unit(q));
    }
    for &v in &obs.qvel {
        channels.push(sanitize_unit(v * 0.25));
    }
    for &s in &obs.sensordata {
        channels.push(sanitize_unit(s));
    }
    let dx = obs.target_pos[0] - obs.effector_pos[0];
    let dy = obs.target_pos[1] - obs.effector_pos[1];
    let dz = obs.target_pos[2] - obs.effector_pos[2];
    channels.push(sanitize_unit(dx * 2.0));
    channels.push(sanitize_unit(dy * 2.0));
    channels.push(sanitize_unit(dz * 2.0));
    channels.push(sanitize_unit(obs.distance_to_target));
    channels.push(sanitize_unit(obs.reward));
    channels.push(sanitize_unit(obs.valence));
    // Constant non-zero reference channel so equilibrium observations never hit zero-energy projection
    channels.push(1.0);
    channels
}

/// Encodes a [`MujocoObservation`] into a compact, angle-wrap-free state vector for
/// `OnlineWorldModel` dynamics & value prediction (matches official DMControl proprioceptive obs).
pub fn obs_to_world_state(obs: &MujocoObservation) -> Vec<f32> {
    match obs.task {
        MujocoTaskKind::PointMass => {
            let x = obs.qpos.first().copied().unwrap_or(0.0);
            let y = obs.qpos.get(1).copied().unwrap_or(0.0);
            let vx = obs.qvel.first().copied().unwrap_or(0.0);
            let vy = obs.qvel.get(1).copied().unwrap_or(0.0);
            let dx = obs.target_pos[0] - obs.effector_pos[0];
            let dy = obs.target_pos[1] - obs.effector_pos[1];
            vec![
                sanitize_state(x * 3.0),
                sanitize_state(y * 3.0),
                sanitize_state(vx * 2.0),
                sanitize_state(vy * 2.0),
                sanitize_state(dx * 3.0),
                sanitize_state(dy * 3.0),
            ]
        }
        MujocoTaskKind::Reacher => {
            let q0 = obs.qpos.first().copied().unwrap_or(0.0);
            let q1 = obs.qpos.get(1).copied().unwrap_or(0.0);
            let v0 = obs.qvel.first().copied().unwrap_or(0.0);
            let v1 = obs.qvel.get(1).copied().unwrap_or(0.0);
            let dx = obs.target_pos[0] - obs.effector_pos[0];
            let dy = obs.target_pos[1] - obs.effector_pos[1];
            vec![
                sanitize_state(q0.sin()),
                sanitize_state(q0.cos()),
                sanitize_state(q1.sin()),
                sanitize_state(q1.cos()),
                sanitize_state(v0 * 0.05),
                sanitize_state(v1 * 0.05),
                sanitize_state(dx * 4.0),
                sanitize_state(dy * 4.0),
            ]
        }
        MujocoTaskKind::CartPole => {
            let x = obs.qpos.first().copied().unwrap_or(0.0);
            let th = obs.qpos.get(1).copied().unwrap_or(0.0);
            let vx = obs.qvel.first().copied().unwrap_or(0.0);
            let vth = obs.qvel.get(1).copied().unwrap_or(0.0);
            vec![
                sanitize_state(x * 0.55),
                sanitize_state(th.sin()),
                sanitize_state(obs.pole_cos),
                sanitize_state(vx * 0.25),
                sanitize_state(vth * 0.15),
            ]
        }
        MujocoTaskKind::WalkerWalk => {
            let rooty = obs.qpos.get(2).copied().unwrap_or(0.0);
            let mut s = Vec::with_capacity(19);
            s.push(sanitize_state(obs.torso_height - 1.2));
            s.push(sanitize_state(obs.torso_upright));
            s.push(sanitize_state(obs.horizontal_vel * 0.5));
            s.push(sanitize_state(obs.qvel.first().copied().unwrap_or(0.0) * 0.3));
            s.push(sanitize_state(obs.qvel.get(2).copied().unwrap_or(0.0) * 0.15));
            s.push(sanitize_state(rooty.sin()));
            s.push(sanitize_state(rooty.cos()));
            for idx in 3..9 {
                let q = obs.qpos.get(idx).copied().unwrap_or(0.0);
                s.push(sanitize_state(q));
            }
            for idx in 3..9 {
                let v = obs.qvel.get(idx).copied().unwrap_or(0.0);
                s.push(sanitize_state(v * 0.15));
            }
            s
        }
        MujocoTaskKind::CheetahRun => {
            let rooty = obs.qpos.get(2).copied().unwrap_or(0.0);
            let mut s = Vec::with_capacity(19);
            s.push(sanitize_state(obs.torso_height - 0.7));
            s.push(sanitize_state(obs.torso_upright));
            s.push(sanitize_state(obs.horizontal_vel * 0.1));
            s.push(sanitize_state(obs.qvel.get(1).copied().unwrap_or(0.0) * 0.2));
            s.push(sanitize_state(obs.qvel.get(2).copied().unwrap_or(0.0) * 0.15));
            s.push(sanitize_state(rooty.sin()));
            s.push(sanitize_state(rooty.cos()));
            for idx in 3..9 {
                s.push(sanitize_state(obs.qpos.get(idx).copied().unwrap_or(0.0)));
            }
            for idx in 3..9 {
                s.push(sanitize_state(obs.qvel.get(idx).copied().unwrap_or(0.0) * 0.15));
            }
            s
        }
        MujocoTaskKind::HopperHop => {
            let rooty = obs.qpos.get(2).copied().unwrap_or(0.0);
            let mut s = Vec::with_capacity(15);
            s.push(sanitize_state(obs.torso_height - 0.8));
            s.push(sanitize_state(obs.torso_upright));
            s.push(sanitize_state(obs.horizontal_vel * 0.35));
            s.push(sanitize_state(obs.qvel.first().copied().unwrap_or(0.0) * 0.25));
            s.push(sanitize_state(obs.qvel.get(2).copied().unwrap_or(0.0) * 0.15));
            s.push(sanitize_state(rooty.sin()));
            s.push(sanitize_state(rooty.cos()));
            for idx in 3..7 {
                s.push(sanitize_state(obs.qpos.get(idx).copied().unwrap_or(0.0)));
            }
            for idx in 3..7 {
                s.push(sanitize_state(obs.qvel.get(idx).copied().unwrap_or(0.0) * 0.15));
            }
            s
        }
        MujocoTaskKind::QuadrupedWalk => {
            let mut s = Vec::with_capacity(32);
            s.push(sanitize_state(obs.torso_height - 0.35));
            s.push(sanitize_state(obs.torso_upright));
            s.push(sanitize_state(obs.sensordata.first().copied().unwrap_or(0.0) * 0.5));
            s.push(sanitize_state(obs.sensordata.get(1).copied().unwrap_or(0.0) * 0.5));
            s.push(sanitize_state(obs.qvel.get(2).copied().unwrap_or(0.0) * 0.3));
            for idx in 3..6 {
                s.push(sanitize_state(obs.qvel.get(idx).copied().unwrap_or(0.0) * 0.15));
            }
            for idx in 7..19 {
                s.push(sanitize_state(obs.qpos.get(idx).copied().unwrap_or(0.0)));
            }
            for idx in 6..18 {
                s.push(sanitize_state(obs.qvel.get(idx).copied().unwrap_or(0.0) * 0.15));
            }
            s
        }
    }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-10.0, 10.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_state(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-5.0, 5.0)
    } else {
        0.0
    }
}

// Official DMControl `point_mass.xml` parameters (contact disabled, mass=0.3, damping=1, gear=0.1, target r=0.015).
const POINT_MASS_MJCF: &str = r#"
<mujoco model="neuroaxis_dmc_point_mass">
  <option timestep="0.02">
    <flag contact="disable"/>
  </option>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.18 0.22 0.26" rgb2="0.26 0.30 0.36"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.4" dir="0 0 -1" diffuse="0.95 0.95 0.95"/>
    <camera name="ego_cam" pos="0 0 0.75" quat="1 0 0 0"/>
    <geom name="ground" type="plane" pos="0 0 0" size="0.3 0.3 0.1" material="grid_mat"/>
    <geom name="wall_n" type="box" pos="0 0.31 0.02" size="0.32 0.01 0.02" rgba="0.4 0.45 0.5 1"/>
    <geom name="wall_s" type="box" pos="0 -0.31 0.02" size="0.32 0.01 0.02" rgba="0.4 0.45 0.5 1"/>
    <geom name="wall_e" type="box" pos="0.31 0 0.02" size="0.01 0.32 0.02" rgba="0.4 0.45 0.5 1"/>
    <geom name="wall_w" type="box" pos="-0.31 0 0.02" size="0.01 0.32 0.02" rgba="0.4 0.45 0.5 1"/>
    <geom name="target_geom" type="sphere" pos="0 0 0.01" size="0.015" rgba="0.15 0.92 0.35 0.9"/>
    <site name="target" pos="0 0 0.01" size="0.015" type="sphere" rgba="0.15 0.92 0.35 0.9"/>
    <body name="pointmass" pos="0 0 0.01">
      <joint name="root_x" type="slide" axis="1 0 0" limited="true" range="-0.29 0.29" damping="1.0"/>
      <joint name="root_y" type="slide" axis="0 1 0" limited="true" range="-0.29 0.29" damping="1.0"/>
      <geom name="pointmass_geom" type="sphere" size="0.01" mass="0.3" rgba="0.92 0.32 0.22 1"/>
      <site name="effector" pos="0 0 0" size="0.012" type="sphere" rgba="0.95 0.45 0.2 0.6"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="force_x" joint="root_x" gear="0.1" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="force_y" joint="root_y" gear="0.1" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="agent_touch" site="effector"/>
    <framepos name="effector_pos" objtype="site" objname="effector"/>
    <framepos name="target_pos" objtype="site" objname="target"/>
  </sensor>
</mujoco>
"#;

// Official DMControl `reacher.xml` parameters (`reacher-easy`: target r=0.05, finger r=0.01, gear=0.05).
// Target lives on a mocap body so each episode seed randomizes target pose cleanly without mutating MjModel.
const REACHER_MJCF: &str = r#"
<mujoco model="neuroaxis_dmc_reacher">
  <option timestep="0.02">
    <flag contact="disable"/>
  </option>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.15 0.19 0.24" rgb2="0.22 0.27 0.33"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.2" dir="0 0 -1" diffuse="0.95 0.95 0.95"/>
    <camera name="ego_cam" pos="0 0 0.75" quat="1 0 0 0"/>
    <geom name="ground" type="plane" pos="0 0 0" size="0.3 0.3 0.1" material="grid_mat"/>
    <geom name="root" type="cylinder" fromto="0 0 0 0 0 0.02" size="0.011" rgba="0.5 0.55 0.6 1"/>
    <body name="arm" pos="0 0 0.01">
      <geom name="arm" type="capsule" fromto="0 0 0 0.12 0 0" size="0.01" rgba="0.28 0.58 0.92 1"/>
      <joint name="shoulder" type="hinge" axis="0 0 1" damping="0.01"/>
      <body name="hand" pos="0.12 0 0">
        <geom name="hand" type="capsule" fromto="0 0 0 0.10 0 0" size="0.01" rgba="0.36 0.72 0.96 1"/>
        <joint name="wrist" type="hinge" axis="0 0 1" limited="true" range="-160 160" damping="0.01"/>
        <body name="finger" pos="0.12 0 0">
          <geom name="finger" type="sphere" size="0.01" rgba="0.96 0.35 0.24 1"/>
          <site name="effector" pos="0 0 0" size="0.01" type="sphere" rgba="0.96 0.35 0.24 1"/>
        </body>
      </body>
    </body>
    <body name="target_body" mocap="true" pos="0.14 0.10 0.01">
      <geom name="target_geom" type="sphere" size="0.05" rgba="0.18 0.92 0.38 0.85"/>
      <site name="target" pos="0 0 0" size="0.05" type="sphere" rgba="0.18 0.92 0.38 0.85"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_torque" joint="shoulder" gear="0.05" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="elbow_torque" joint="wrist" gear="0.05" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="tip_touch" site="effector"/>
    <framepos name="effector_pos" objtype="site" objname="effector"/>
    <framepos name="target_pos" objtype="site" objname="target"/>
  </sensor>
</mujoco>
"#;

// Official DMControl `cartpole.xml` parameters (`cartpole-swingup`: dt=0.01 RK4, gear=10, pole L=1.0).
const CARTPOLE_MJCF: &str = r#"
<mujoco model="neuroaxis_dmc_cartpole">
  <option timestep="0.01" integrator="RK4">
    <flag contact="disable"/>
  </option>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.16 0.20 0.25" rgb2="0.24 0.29 0.35"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" diffuse="0.95 0.95 0.95"/>
    <camera name="ego_cam" pos="0 -3.6 1.2" xyaxes="1 0 0 0 0.15 0.98"/>
    <geom name="floor" pos="0 0 -0.05" size="4 4 0.2" type="plane" material="grid_mat"/>
    <geom name="rail1" type="capsule" pos="0 0.07 1" zaxis="1 0 0" size="0.02 2" rgba="0.5 0.5 0.55 1"/>
    <geom name="rail2" type="capsule" pos="0 -0.07 1" zaxis="1 0 0" size="0.02 2" rgba="0.5 0.5 0.55 1"/>
    <site name="target" pos="0 0 2.0" size="0.04" type="sphere" rgba="0.18 0.92 0.38 0.85"/>
    <body name="cart" pos="0 0 1">
      <joint name="slider" type="slide" limited="true" axis="1 0 0" range="-1.8 1.8" solreflimit="0.08 1" damping="5e-4"/>
      <geom name="cart" type="box" size="0.2 0.15 0.1" mass="1.0" rgba="0.28 0.58 0.92 1"/>
      <body name="pole_1" pos="0 0 0">
        <joint name="hinge_1" type="hinge" axis="0 1 0" damping="2e-6"/>
        <geom name="pole_1" type="capsule" fromto="0 0 0 0 0 1" size="0.045" mass="0.1" rgba="0.94 0.38 0.24 1"/>
        <site name="effector" pos="0 0 1" size="0.05" type="sphere" rgba="0.98 0.65 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="cart_force" joint="slider" gear="10" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="tip_touch" site="effector"/>
    <framepos name="effector_pos" objtype="site" objname="effector"/>
    <framepos name="target_pos" objtype="site" objname="target"/>
    <framezaxis name="pole_zaxis" objtype="xbody" objname="pole_1"/>
  </sensor>
</mujoco>
"#;

// Self-contained official DMControl `walker.xml` (`walker-walk`: dt=0.0025, 6 actuators, gears 100/50/20).
const WALKER_WALK_MJCF: &str = r#"
<mujoco model="neuroaxis_dmc_walker">
  <option timestep="0.0025"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.18 0.22 0.28" rgb2="0.25 0.30 0.37"/>
    <material name="grid_mat" texture="grid" texrepeat="40 4" reflectance="0.1"/>
  </asset>
  <default>
    <joint damping="0.1" armature="0.01" limited="true" solimplimit="0 0.99 0.01"/>
    <geom contype="1" conaffinity="0" friction="0.7 0.1 0.1"/>
    <motor ctrlrange="-1 1" ctrllimited="true"/>
    <default class="walker">
      <geom type="capsule" rgba="0.30 0.62 0.92 1"/>
      <joint axis="0 -1 0"/>
    </default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" conaffinity="1" pos="248 0 0" size="250 0.8 0.2" material="grid_mat" zaxis="0 0 1"/>
    <body name="torso" pos="0 0 1.3" childclass="walker">
      <light name="light" pos="0 0 2" mode="trackcom"/>
      <camera name="ego_cam" pos="0 -2.2 0.7" euler="60 0 0" mode="trackcom"/>
      <joint name="rootz" axis="0 0 1" type="slide" limited="false" armature="0" damping="0"/>
      <joint name="rootx" axis="1 0 0" type="slide" limited="false" armature="0" damping="0"/>
      <joint name="rooty" axis="0 1 0" type="hinge" limited="false" armature="0" damping="0"/>
      <geom name="torso" size="0.07 0.3" rgba="0.92 0.42 0.24 1"/>
      <body name="right_thigh" pos="0 -0.05 -0.3">
        <joint name="right_hip" range="-20 100"/>
        <geom name="right_thigh" pos="0 0 -0.225" size="0.05 0.225"/>
        <body name="right_leg" pos="0 0 -0.7">
          <joint name="right_knee" pos="0 0 0.25" range="-150 0"/>
          <geom name="right_leg" size="0.04 0.25"/>
          <body name="right_foot" pos="0.06 0 -0.25">
            <joint name="right_ankle" pos="-0.06 0 0" range="-45 45"/>
            <geom name="right_foot" zaxis="1 0 0" size="0.05 0.1"/>
          </body>
        </body>
      </body>
      <body name="left_thigh" pos="0 0.05 -0.3">
        <joint name="left_hip" range="-20 100"/>
        <geom name="left_thigh" pos="0 0 -0.225" size="0.05 0.225"/>
        <body name="left_leg" pos="0 0 -0.7">
          <joint name="left_knee" pos="0 0 0.25" range="-150 0"/>
          <geom name="left_leg" size="0.04 0.25"/>
          <body name="left_foot" pos="0.06 0 -0.25">
            <joint name="left_ankle" pos="-0.06 0 0" range="-45 45"/>
            <geom name="left_foot" zaxis="1 0 0" size="0.05 0.1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <sensor>
    <subtreelinvel name="torso_subtreelinvel" body="torso"/>
    <framepos name="torso_pos" objtype="xbody" objname="torso"/>
    <framezaxis name="torso_zaxis" objtype="xbody" objname="torso"/>
  </sensor>
  <actuator>
    <motor name="right_hip" joint="right_hip" gear="100"/>
    <motor name="right_knee" joint="right_knee" gear="50"/>
    <motor name="right_ankle" joint="right_ankle" gear="20"/>
    <motor name="left_hip" joint="left_hip" gear="100"/>
    <motor name="left_knee" joint="left_knee" gear="50"/>
    <motor name="left_ankle" joint="left_ankle" gear="20"/>
  </actuator>
</mujoco>
"#;

// Self-contained simplified approximation of DMControl `cheetah.xml` (`cheetah-run`: dt=0.01, 6 actuators);
// returns are not directly comparable to published DMControl scores.
const CHEETAH_RUN_MJCF: &str = r#"
<mujoco model="neuroaxis_dmc_cheetah">
  <option timestep="0.01"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.18 0.22 0.28" rgb2="0.25 0.30 0.37"/>
    <material name="grid_mat" texture="grid" texrepeat="40 4" reflectance="0.1"/>
  </asset>
  <default>
    <joint armature="0.1" damping="0.01" limited="true" solimplimit="0 0.8 0.03" stiffness="8"/>
    <geom conaffinity="0" condim="3" contype="1" friction="0.4 0.1 0.1" rgba="0.30 0.62 0.92 1"/>
    <motor ctrllimited="true" ctrlrange="-1 1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" conaffinity="1" pos="248 0 0" size="250 0.8 0.2" material="grid_mat" zaxis="0 0 1"/>
    <body name="torso" pos="0 0 0.7">
      <light name="light" pos="0 0 2" mode="trackcom"/>
      <camera name="ego_cam" pos="0 -2.4 0.6" euler="70 0 0" mode="trackcom"/>
      <joint name="rootx" axis="1 0 0" type="slide" limited="false" armature="0" damping="0" stiffness="0"/>
      <joint name="rootz" axis="0 0 1" type="slide" limited="false" armature="0" damping="0" stiffness="0"/>
      <joint name="rooty" axis="0 1 0" type="hinge" limited="false" armature="0" damping="0" stiffness="0"/>
      <geom name="torso" type="capsule" fromto="-0.5 0 0 0.5 0 0" size="0.046" rgba="0.92 0.42 0.24 1"/>
      <geom name="head" type="capsule" pos="0.6 0 0.1" euler="0 50 0" size="0.046 0.15"/>
      <body name="bthigh" pos="-0.5 0 0">
        <joint name="bthigh" axis="0 1 0" range="-30 60" stiffness="240" damping="6"/>
        <geom name="bthigh" type="capsule" pos="0.1 0 -0.13" euler="0 -218 0" size="0.046 0.145"/>
        <body name="bshin" pos="0.16 0 -0.25">
          <joint name="bshin" axis="0 1 0" range="-50 50" stiffness="180" damping="4.5"/>
          <geom name="bshin" type="capsule" pos="-0.14 0 -0.07" euler="0 -116 0" size="0.046 0.15"/>
          <body name="bfoot" pos="-0.28 0 -0.14">
            <joint name="bfoot" axis="0 1 0" range="-23 45" stiffness="120" damping="3"/>
            <geom name="bfoot" type="capsule" pos="0.03 0 -0.097" euler="0 -15 0" size="0.046 0.094"/>
          </body>
        </body>
      </body>
      <body name="fthigh" pos="0.5 0 0">
        <joint name="fthigh" axis="0 1 0" range="-57 40" stiffness="180" damping="4.5"/>
        <geom name="fthigh" type="capsule" pos="-0.07 0 -0.12" euler="0 30 0" size="0.046 0.133"/>
        <body name="fshin" pos="-0.14 0 -0.24">
          <joint name="fshin" axis="0 1 0" range="-70 50" stiffness="120" damping="3"/>
          <geom name="fshin" type="capsule" pos="0.065 0 -0.09" euler="0 -34 0" size="0.046 0.106"/>
          <body name="ffoot" pos="0.13 0 -0.18">
            <joint name="ffoot" axis="0 1 0" range="-28 28" stiffness="60" damping="1.5"/>
            <geom name="ffoot" type="capsule" pos="0.045 0 -0.07" euler="0 -34 0" size="0.046 0.07"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <sensor>
    <subtreelinvel name="torso_subtreelinvel" body="torso"/>
    <framepos name="torso_pos" objtype="xbody" objname="torso"/>
    <framezaxis name="torso_zaxis" objtype="xbody" objname="torso"/>
  </sensor>
  <actuator>
    <motor name="bthigh" joint="bthigh" gear="120"/>
    <motor name="bshin" joint="bshin" gear="90"/>
    <motor name="bfoot" joint="bfoot" gear="60"/>
    <motor name="fthigh" joint="fthigh" gear="120"/>
    <motor name="fshin" joint="fshin" gear="60"/>
    <motor name="ffoot" joint="ffoot" gear="30"/>
  </actuator>
</mujoco>
"#;

// Self-contained simplified approximation of DMControl `hopper.xml` (`hopper-hop`: dt=0.005, 4 actuators);
// returns are not directly comparable to published DMControl scores.
const HOPPER_HOP_MJCF: &str = r#"
<mujoco model="neuroaxis_dmc_hopper">
  <option timestep="0.005"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.18 0.22 0.28" rgb2="0.25 0.30 0.37"/>
    <material name="grid_mat" texture="grid" texrepeat="40 4" reflectance="0.1"/>
  </asset>
  <default>
    <joint armature="2" damping="0.5" limited="true"/>
    <geom contype="1" conaffinity="0" friction="0.9 0.1 0.1" rgba="0.30 0.62 0.92 1"/>
    <motor ctrllimited="true" ctrlrange="-1 1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" conaffinity="1" pos="248 0 0" size="250 0.8 0.2" material="grid_mat" zaxis="0 0 1"/>
    <body name="torso" pos="0 0 1.25">
      <light name="light" pos="0 0 2" mode="trackcom"/>
      <camera name="ego_cam" pos="0 -2.4 0.7" euler="70 0 0" mode="trackcom"/>
      <joint name="rootz" axis="0 0 1" type="slide" limited="false" armature="0" damping="0"/>
      <joint name="rootx" axis="1 0 0" type="slide" limited="false" armature="0" damping="0"/>
      <joint name="rooty" axis="0 1 0" type="hinge" limited="false" armature="0" damping="0"/>
      <geom name="torso" type="capsule" fromto="0 0 -0.2 0 0 0.2" size="0.05" rgba="0.92 0.42 0.24 1"/>
      <body name="pelvis" pos="0 0 -0.2">
        <joint name="waist" axis="0 1 0" range="-30 30"/>
        <geom name="pelvis" type="capsule" fromto="0 0 0 0 0 -0.2" size="0.05"/>
        <body name="thigh" pos="0 0 -0.2">
          <joint name="hip" axis="0 1 0" range="-150 30"/>
          <geom name="thigh" type="capsule" fromto="0 0 0 0 0 -0.45" size="0.045"/>
          <body name="calf" pos="0 0 -0.45">
            <joint name="knee" axis="0 1 0" range="-150 0"/>
            <geom name="calf" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.04"/>
            <body name="foot" pos="0 0 -0.40">
              <joint name="ankle" axis="0 1 0" range="-45 45"/>
              <geom name="foot" type="capsule" fromto="-0.13 0 0 0.26 0 0" size="0.04"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <sensor>
    <subtreelinvel name="torso_subtreelinvel" body="torso"/>
    <framepos name="torso_pos" objtype="xbody" objname="torso"/>
    <framezaxis name="torso_zaxis" objtype="xbody" objname="torso"/>
    <framepos name="foot_pos" objtype="xbody" objname="foot"/>
  </sensor>
  <actuator>
    <motor name="waist" joint="waist" gear="100"/>
    <motor name="hip" joint="hip" gear="150"/>
    <motor name="knee" joint="knee" gear="150"/>
    <motor name="ankle" joint="ankle" gear="100"/>
  </actuator>
</mujoco>
"#;

// Self-contained simplified approximation of the DMControl quadruped (`quadruped-walk`: dt=0.005, 12 actuators);
// returns are not directly comparable to published DMControl scores.
const QUADRUPED_WALK_MJCF: &str = r#"
<mujoco model="neuroaxis_dmc_quadruped">
  <option timestep="0.005"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.18 0.22 0.28" rgb2="0.25 0.30 0.37"/>
    <material name="grid_mat" texture="grid" texrepeat="40 40" reflectance="0.1"/>
  </asset>
  <default>
    <joint armature="0.05" damping="1.0" limited="true"/>
    <geom contype="1" conaffinity="0" friction="0.8 0.1 0.1" rgba="0.30 0.62 0.92 1"/>
    <motor ctrllimited="true" ctrlrange="-1 1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" conaffinity="1" pos="0 0 0" size="250 250 0.2" material="grid_mat" zaxis="0 0 1"/>
    <body name="torso" pos="0 0 0.42">
      <light name="light" pos="0 0 3" mode="trackcom"/>
      <camera name="ego_cam" pos="-1.8 -1.8 1.1" euler="60 0 -45" mode="trackcom"/>
      <freejoint name="root"/>
      <geom name="torso" type="ellipsoid" size="0.28 0.18 0.10" rgba="0.92 0.42 0.24 1"/>
      <body name="hip_fl" pos="0.20 0.16 0">
        <joint name="yaw_fl" axis="0 0 1" range="-35 35"/>
        <geom name="hip_fl" type="capsule" fromto="0 0 0 0 0.10 0" size="0.04"/>
        <body name="thigh_fl" pos="0 0.10 0">
          <joint name="lift_fl" axis="1 0 0" range="-45 45"/>
          <geom name="thigh_fl" type="capsule" fromto="0 0 0 0 0.16 -0.14" size="0.04"/>
          <body name="shin_fl" pos="0 0.16 -0.14">
            <joint name="extend_fl" axis="1 0 0" range="-60 60"/>
            <geom name="shin_fl" type="capsule" fromto="0 0 0 0 0.04 -0.26" size="0.035"/>
          </body>
        </body>
      </body>
      <body name="hip_fr" pos="0.20 -0.16 0">
        <joint name="yaw_fr" axis="0 0 1" range="-35 35"/>
        <geom name="hip_fr" type="capsule" fromto="0 0 0 0 -0.10 0" size="0.04"/>
        <body name="thigh_fr" pos="0 -0.10 0">
          <joint name="lift_fr" axis="1 0 0" range="-45 45"/>
          <geom name="thigh_fr" type="capsule" fromto="0 0 0 0 -0.16 -0.14" size="0.04"/>
          <body name="shin_fr" pos="0 -0.16 -0.14">
            <joint name="extend_fr" axis="1 0 0" range="-60 60"/>
            <geom name="shin_fr" type="capsule" fromto="0 0 0 0 -0.04 -0.26" size="0.035"/>
          </body>
        </body>
      </body>
      <body name="hip_br" pos="-0.20 -0.16 0">
        <joint name="yaw_br" axis="0 0 1" range="-35 35"/>
        <geom name="hip_br" type="capsule" fromto="0 0 0 0 -0.10 0" size="0.04"/>
        <body name="thigh_br" pos="0 -0.10 0">
          <joint name="lift_br" axis="1 0 0" range="-45 45"/>
          <geom name="thigh_br" type="capsule" fromto="0 0 0 0 -0.16 -0.14" size="0.04"/>
          <body name="shin_br" pos="0 -0.16 -0.14">
            <joint name="extend_br" axis="1 0 0" range="-60 60"/>
            <geom name="shin_br" type="capsule" fromto="0 0 0 0 -0.04 -0.26" size="0.035"/>
          </body>
        </body>
      </body>
      <body name="hip_bl" pos="-0.20 0.16 0">
        <joint name="yaw_bl" axis="0 0 1" range="-35 35"/>
        <geom name="hip_bl" type="capsule" fromto="0 0 0 0 0.10 0" size="0.04"/>
        <body name="thigh_bl" pos="0 0.10 0">
          <joint name="lift_bl" axis="1 0 0" range="-45 45"/>
          <geom name="thigh_bl" type="capsule" fromto="0 0 0 0 0.16 -0.14" size="0.04"/>
          <body name="shin_bl" pos="0 0.16 -0.14">
            <joint name="extend_bl" axis="1 0 0" range="-60 60"/>
            <geom name="shin_bl" type="capsule" fromto="0 0 0 0 0.04 -0.26" size="0.035"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <sensor>
    <subtreelinvel name="torso_subtreelinvel" body="torso"/>
    <framepos name="torso_pos" objtype="xbody" objname="torso"/>
    <framezaxis name="torso_zaxis" objtype="xbody" objname="torso"/>
  </sensor>
  <actuator>
    <motor name="yaw_fl" joint="yaw_fl" gear="60"/>
    <motor name="lift_fl" joint="lift_fl" gear="80"/>
    <motor name="extend_fl" joint="extend_fl" gear="80"/>
    <motor name="yaw_fr" joint="yaw_fr" gear="60"/>
    <motor name="lift_fr" joint="lift_fr" gear="80"/>
    <motor name="extend_fr" joint="extend_fr" gear="80"/>
    <motor name="yaw_br" joint="yaw_br" gear="60"/>
    <motor name="lift_br" joint="lift_br" gear="80"/>
    <motor name="extend_br" joint="extend_br" gear="80"/>
    <motor name="yaw_bl" joint="yaw_bl" gear="60"/>
    <motor name="lift_bl" joint="lift_bl" gear="80"/>
    <motor name="extend_bl" joint="extend_bl" gear="80"/>
  </actuator>
</mujoco>
"#;

/// Multi-body 3D rigid-physics playground scenes for Dorsal-3D RGB-D + 6-DoF training (`M139-0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PhysicsSceneKind {
    /// 2–4 solid spheres with elastic/inelastic impacts on a checkered floor.
    MultiBallCollision,
    /// Moving rigid objects passing behind a central solid occluder pillar.
    PillarOcclusionPass,
    /// Gravity roll down an inclined ramp onto a horizontal plane toward an obstacle.
    InclinedRampRoll,
    /// 2–3 stacked blocks resting under gravity and lateral impulse perturbation.
    BlockStackSupport,
    /// Open-top container moving together with an enclosed rigid object.
    OpenBoxContainment,
}

impl PhysicsSceneKind {
    pub const ALL: [Self; 5] = [
        Self::MultiBallCollision,
        Self::PillarOcclusionPass,
        Self::InclinedRampRoll,
        Self::BlockStackSupport,
        Self::OpenBoxContainment,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MultiBallCollision => "multi_ball_collision",
            Self::PillarOcclusionPass => "pillar_occlusion_pass",
            Self::InclinedRampRoll => "inclined_ramp_roll",
            Self::BlockStackSupport => "block_stack_support",
            Self::OpenBoxContainment => "open_box_containment",
        }
    }

    pub fn mjcf_xml(self) -> &'static str {
        match self {
            Self::MultiBallCollision => MULTI_BALL_COLLISION_MJCF,
            Self::PillarOcclusionPass => PILLAR_OCCLUSION_PASS_MJCF,
            Self::InclinedRampRoll => INCLINED_RAMP_ROLL_MJCF,
            Self::BlockStackSupport => BLOCK_STACK_SUPPORT_MJCF,
            Self::OpenBoxContainment => OPEN_BOX_CONTAINMENT_MJCF,
        }
    }
}

pub const MULTI_BALL_COLLISION_MJCF: &str = r#"
<mujoco model="multi_ball_collision">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual><global offwidth="256" offheight="256"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.72 0.70 0.66" rgb2="0.46 0.45 0.43"/>
    <material name="floor_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="1.5 -2.5 4.0" dir="-0.3 0.5 -1.0" diffuse="0.9 0.9 0.9"/>
    <camera name="ego_cam" pos="0.0 -3.4 1.35" xyaxes="1 0 0 0 0.32 0.95" fovy="52"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat" friction="0.15 0.005 0.0001"/>
    <geom name="back_wall" type="box" pos="0 2.8 1.2" size="4.0 0.12 1.4" rgba="0.62 0.65 0.68 1"/>
    <body name="ball_a" pos="-1.1 0.0 0.28"><freejoint/><geom type="sphere" size="0.28" rgba="0.88 0.24 0.20 1" mass="1.0" solref="0.005 0.2"/></body>
    <body name="ball_b" pos="0.9 0.1 0.25"><freejoint/><geom type="sphere" size="0.25" rgba="0.22 0.52 0.88 1" mass="1.0" solref="0.005 0.2"/></body>
    <body name="ball_c" pos="0.0 0.6 0.22"><freejoint/><geom type="sphere" size="0.22" rgba="0.25 0.78 0.38 1" mass="0.8" solref="0.005 0.2"/></body>
    <body name="ball_d" pos="-0.3 -0.5 0.20"><freejoint/><geom type="sphere" size="0.20" rgba="0.90 0.76 0.18 1" mass="0.7" solref="0.005 0.2"/></body>
  </worldbody>
</mujoco>
"#;

pub const PILLAR_OCCLUSION_PASS_MJCF: &str = r#"
<mujoco model="pillar_occlusion_pass">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual><global offwidth="256" offheight="256"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.70 0.72 0.74" rgb2="0.44 0.46 0.48"/>
    <material name="floor_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0.0 -3.0 3.8" dir="0 0.6 -1.0" diffuse="0.9 0.9 0.9"/>
    <camera name="ego_cam" pos="0.0 -3.5 1.3" xyaxes="1 0 0 0 0.30 0.95" fovy="52"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat" friction="0.1 0.005 0.0001"/>
    <geom name="back_wall" type="box" pos="0 2.9 1.2" size="4.0 0.12 1.4" rgba="0.58 0.60 0.64 1"/>
    <geom name="occluder" type="box" pos="0.0 -0.65 0.85" size="0.42 0.18 0.85" rgba="0.28 0.32 0.38 1"/>
    <body name="mover_a" pos="-1.5 0.2 0.28"><freejoint/><geom type="sphere" size="0.28" rgba="0.86 0.30 0.22 1" mass="1.0"/></body>
    <body name="mover_b" pos="1.4 0.55 0.24"><freejoint/><geom type="box" size="0.24 0.24 0.24" rgba="0.22 0.68 0.80 1" mass="1.0"/></body>
  </worldbody>
</mujoco>
"#;

pub const INCLINED_RAMP_ROLL_MJCF: &str = r#"
<mujoco model="inclined_ramp_roll">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual><global offwidth="256" offheight="256"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.74 0.71 0.66" rgb2="0.48 0.46 0.42"/>
    <material name="floor_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="1.2 -2.8 4.0" dir="-0.25 0.55 -1.0" diffuse="0.9 0.9 0.9"/>
    <camera name="ego_cam" pos="0.0 -3.6 1.4" xyaxes="1 0 0 0 0.34 0.94" fovy="52"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat" friction="0.2 0.01 0.0001"/>
    <geom name="ramp" type="box" pos="-1.0 0.0 0.38" euler="0 0.34 0" size="1.15 0.65 0.06" rgba="0.52 0.44 0.34 1"/>
    <geom name="bumper" type="box" pos="1.45 0.0 0.35" size="0.22 0.65 0.35" rgba="0.32 0.36 0.42 1"/>
    <body name="roller" pos="-1.75 0.0 0.95"><freejoint/><geom type="sphere" size="0.22" rgba="0.90 0.36 0.18 1" mass="1.0"/></body>
  </worldbody>
</mujoco>
"#;

pub const BLOCK_STACK_SUPPORT_MJCF: &str = r#"
<mujoco model="block_stack_support">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual><global offwidth="256" offheight="256"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.72 0.72 0.70" rgb2="0.46 0.46 0.44"/>
    <material name="floor_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="-1.0 -2.6 4.0" dir="0.2 0.5 -1.0" diffuse="0.9 0.9 0.9"/>
    <camera name="ego_cam" pos="0.0 -3.4 1.35" xyaxes="1 0 0 0 0.32 0.95" fovy="52"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat" friction="0.6 0.01 0.0001"/>
    <geom name="back_wall" type="box" pos="0 2.8 1.2" size="4.0 0.12 1.4" rgba="0.60 0.62 0.66 1"/>
    <body name="blk_0" pos="0.0 0.0 0.22"><freejoint/><geom type="box" size="0.30 0.30 0.22" rgba="0.26 0.54 0.86 1" mass="2.0"/></body>
    <body name="blk_1" pos="0.0 0.0 0.64"><freejoint/><geom type="box" size="0.25 0.25 0.20" rgba="0.88 0.58 0.20 1" mass="1.2"/></body>
    <body name="blk_2" pos="0.0 0.0 1.02"><freejoint/><geom type="box" size="0.20 0.20 0.18" rgba="0.28 0.80 0.42 1" mass="0.7"/></body>
    <body name="striker" pos="-1.4 0.0 0.24"><freejoint/><geom type="sphere" size="0.22" rgba="0.88 0.22 0.22 1" mass="1.4"/></body>
  </worldbody>
</mujoco>
"#;

pub const OPEN_BOX_CONTAINMENT_MJCF: &str = r#"
<mujoco model="open_box_containment">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual><global offwidth="256" offheight="256"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.71 0.72 0.71" rgb2="0.46 0.47 0.46"/>
    <material name="floor_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0.8 -2.8 4.2" dir="-0.15 0.55 -1.0" diffuse="0.9 0.9 0.9"/>
    <camera name="ego_cam" pos="0.0 -3.5 1.55" xyaxes="1 0 0 0 0.38 0.92" fovy="52"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor_mat" friction="0.25 0.005 0.0001"/>
    <body name="tray" pos="-0.6 0.0 0.05">
      <freejoint/>
      <geom name="tray_base" type="box" pos="0 0 0" size="0.48 0.42 0.05" rgba="0.34 0.40 0.48 1" mass="2.0"/>
      <geom name="tray_w1" type="box" pos="-0.43 0 0.20" size="0.05 0.42 0.16" rgba="0.34 0.40 0.48 1" mass="0.3"/>
      <geom name="tray_w2" type="box" pos="0.43 0 0.20" size="0.05 0.42 0.16" rgba="0.34 0.40 0.48 1" mass="0.3"/>
      <geom name="tray_w3" type="box" pos="0 -0.37 0.20" size="0.38 0.05 0.16" rgba="0.34 0.40 0.48 1" mass="0.3"/>
      <geom name="tray_w4" type="box" pos="0 0.37 0.20" size="0.38 0.05 0.16" rgba="0.34 0.40 0.48 1" mass="0.3"/>
    </body>
    <body name="payload" pos="-0.6 0.0 0.30"><freejoint/><geom type="sphere" size="0.18" rgba="0.92 0.34 0.24 1" mass="0.5"/></body>
  </worldbody>
</mujoco>
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m139_0_physics_playground_scenes_valid() {
        for kind in PhysicsSceneKind::ALL {
            let xml = kind.mjcf_xml();
            assert!(xml.contains("offwidth=\"256\""));
            assert!(xml.contains("offheight=\"256\""));
            assert!(xml.contains("name=\"ego_cam\""));
            assert!(!kind.as_str().is_empty());
        }
    }

    #[test]
    fn all_tasks_have_valid_mjcf_and_electrical_configs() {
        for task in MujocoTaskKind::all_tasks() {
            let xml = task.mjcf_xml();
            assert!(xml.contains("offwidth=\"128\""));
            assert!(xml.contains("offheight=\"128\""));
            assert!(xml.contains("name=\"ego_cam\""));

            let cfg = build_electrical_config(task);
            assert_eq!(cfg.channels.len(), task.actuator_count());
            for ch in &cfg.channels {
                assert_eq!(ch.min_bound, -1.0);
                assert_eq!(ch.max_bound, 1.0);
                assert!(ch.max_slew_per_tick > 0.0);
            }
            assert_eq!(MujocoTaskKind::from_str_name(task.as_str()).unwrap(), task);
            assert_eq!(
                MujocoTaskKind::from_str_name(task.dmcontrol_name()).unwrap(),
                task
            );
        }
    }

    #[test]
    fn obs_to_sensor_channels_sanitizes_non_finite_values() {
        let obs = MujocoObservation {
            task: MujocoTaskKind::PointMass,
            step: 1,
            sim_time: 0.1,
            qpos: vec![0.1, f32::NAN],
            qvel: vec![f32::INFINITY, -0.5],
            sensordata: vec![0.0, 0.1, 0.2],
            actuator_ctrl: vec![0.0, 0.0],
            effector_pos: [0.0, 0.0, 0.01],
            target_pos: [0.0, 0.0, 0.01],
            distance_to_target: 0.0,
            torso_height: 0.0,
            torso_upright: 1.0,
            horizontal_vel: 0.0,
            pole_cos: 1.0,
            dmcontrol_reward: 1.0,
            reward: 1.0,
            valence: 1.0,
            rgb_frame: None,
            depth_frame_m: None,
            camera_extrinsics: None,
        };
        let ch = obs_to_sensor_channels(&obs);
        assert!(ch.len() >= 10);
        assert!(ch.iter().all(|v| v.is_finite()));
        let ws = obs_to_world_state(&obs);
        assert!(ws.iter().all(|v| v.is_finite()));
    }
}
