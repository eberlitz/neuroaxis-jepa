//! Official DMControl-faithful 3D MuJoCo MJCF scenes, observation contracts, state feature
//! encoders, and electrical channel configs.
//!
//! This module compiles unconditionally (without requiring `libmujoco.so`) so workspace-wide
//! `cargo clippy` and `cargo test` always validate scene definitions, sensor normalization, and
//! `ElectricalSignalConfig` mappings.

use noema_workspace::{ElectricalChannelSpec, ElectricalSignalConfig, RgbImageFrame};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default egocentric camera resolution matching `noema`'s `128x128` vision encoder (`M20b`).
pub const DEFAULT_CAMERA_WIDTH: u32 = 128;
pub const DEFAULT_CAMERA_HEIGHT: u32 = 128;

/// Structured errors returned by `noema-mujoco` (zero panics in production code).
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
    Workspace(#[from] noema_workspace::WorkspaceError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error(
        "feature `mujoco` is not enabled; rebuild with `--features mujoco` and `MUJOCO_DYNAMIC_LINK_DIR` set"
    )]
    FeatureDisabled,
}

/// Supported DMControl-faithful 3D physics tasks in `noema-mujoco`.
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
            other => Err(MujocoError::UnknownTask(other.to_string())),
        }
    }

    pub fn all_dmcontrol() -> [Self; 4] {
        [
            Self::PointMass,
            Self::Reacher,
            Self::CartPole,
            Self::WalkerWalk,
        ]
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::PointMass => "point_mass",
            Self::Reacher => "reacher",
            Self::CartPole => "cartpole",
            Self::WalkerWalk => "walker",
        }
    }

    pub fn dmcontrol_name(self) -> &'static str {
        match self {
            Self::PointMass => "point_mass-easy",
            Self::Reacher => "reacher-easy",
            Self::CartPole => "cartpole-swingup",
            Self::WalkerWalk => "walker-walk",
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
            Self::CartPole => 1.0,
            Self::WalkerWalk => 1.0,
        }
    }

    /// Number of physics integration substeps per cognitive demo epoch.
    pub fn default_substeps(self) -> usize {
        match self {
            Self::PointMass => 4,
            Self::Reacher => 4,
            Self::CartPole => 4,
            Self::WalkerWalk => 10,
        }
    }

    /// Official DMControl physics substeps per 1 environment control step:
    /// - `point_mass` (`dt=0.02`, `control_dt=0.02`): `1`
    /// - `reacher` (`dt=0.02`, `control_dt=0.02`): `1`
    /// - `cartpole` (`dt=0.01`, `control_dt=0.01`): `1`
    /// - `walker` (`dt=0.0025`, `control_dt=0.025`): `10`
    pub fn dmcontrol_control_substeps(self) -> usize {
        match self {
            Self::PointMass => 1,
            Self::Reacher => 1,
            Self::CartPole => 1,
            Self::WalkerWalk => 10,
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
        }
    }

    /// Default deterministic initial `qpos` for the short interactive `demo` mode.
    pub fn initial_qpos(self) -> &'static [f64] {
        match self {
            Self::PointMass => &[-0.22, -0.18],
            Self::Reacher => &[-0.95, 0.75],
            Self::CartPole => &[0.0, 0.14],
            Self::WalkerWalk => &[0.0, 0.0, 0.0, 0.1, -0.2, 0.05, -0.1, -0.2, 0.05],
        }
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
<mujoco model="noema_dmc_point_mass">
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
<mujoco model="noema_dmc_reacher">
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
<mujoco model="noema_dmc_cartpole">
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
<mujoco model="noema_dmc_walker">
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_tasks_have_valid_mjcf_and_electrical_configs() {
        for task in MujocoTaskKind::all_dmcontrol() {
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
        };
        let ch = obs_to_sensor_channels(&obs);
        assert!(ch.len() >= 10);
        assert!(ch.iter().all(|v| v.is_finite()));
        let ws = obs_to_world_state(&obs);
        assert!(ws.iter().all(|v| v.is_finite()));
    }
}
