//! DMControl-style 3D MuJoCo MJCF scenes, observation contracts, and electrical channel configs.
//!
//! This module compiles unconditionally (without requiring `libmujoco.so`) so workspace-wide
//! `cargo clippy` and `cargo test` always validate scene definitions, sensor normalization, and
//! `ElectricalSignalConfig` mappings.

use noema_workspace::{
    ElectricalChannelSpec, ElectricalSignalConfig, RgbImageFrame,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default egocentric camera resolution matching `noema`'s `128x128` vision encoder (`M20b`).
pub const DEFAULT_CAMERA_WIDTH: u32 = 128;
pub const DEFAULT_CAMERA_HEIGHT: u32 = 128;

/// Structured errors returned by `noema-mujoco` (zero panics in production code).
#[derive(Debug, Error)]
pub enum MujocoError {
    #[error("unknown MuJoCo task '{0}' (expected one of: point_mass, reacher, cartpole)")]
    UnknownTask(String),
    #[error("MuJoCo physics error: {0}")]
    Physics(String),
    #[error("MuJoCo renderer error: {0}")]
    Renderer(String),
    #[error("workspace error: {0}")]
    Workspace(#[from] noema_workspace::WorkspaceError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("feature `mujoco` is not enabled; rebuild with `--features mujoco` and `MUJOCO_DYNAMIC_LINK_DIR` set")]
    FeatureDisabled,
}

/// Supported DMControl-style 3D physics tasks in `noema-mujoco`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MujocoTaskKind {
    /// 2-DOF planar point mass sliding in a bounded 3D arena toward a visual target beacon.
    PointMass,
    /// 2-DOF articulated planar robot arm reaching a 3D visual target sphere.
    Reacher,
    /// 1-DOF cart-pole balance & swing-up environment.
    CartPole,
}

impl MujocoTaskKind {
    pub fn from_str_name(raw: &str) -> Result<Self, MujocoError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "point_mass" | "pointmass" | "point-mass" => Ok(Self::PointMass),
            "reacher" | "arm" => Ok(Self::Reacher),
            "cartpole" | "cart_pole" | "cart-pole" => Ok(Self::CartPole),
            other => Err(MujocoError::UnknownTask(other.to_string())),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::PointMass => "point_mass",
            Self::Reacher => "reacher",
            Self::CartPole => "cartpole",
        }
    }

    pub fn actuator_names(self) -> &'static [&'static str] {
        match self {
            Self::PointMass => &["force_x", "force_y"],
            Self::Reacher => &["shoulder_torque", "elbow_torque"],
            Self::CartPole => &["cart_force"],
        }
    }

    pub fn actuator_count(self) -> usize {
        self.actuator_names().len()
    }

    /// Maximum per-tick slew rate for `ElectricalSignalDecoder` safety limiting.
    pub fn max_slew_per_tick(self) -> f32 {
        match self {
            Self::PointMass => 0.45,
            Self::Reacher => 0.45,
            Self::CartPole => 0.60,
        }
    }

    /// Number of physics integration substeps per cognitive epoch.
    pub fn default_substeps(self) -> usize {
        match self {
            Self::PointMass => 5,
            Self::Reacher => 5,
            Self::CartPole => 4,
        }
    }

    /// Returns the self-contained MJCF XML definition for this task.
    /// Every scene defines:
    /// - `<visual><global offwidth="128" offheight="128"/></visual>`
    /// - A named camera `"ego_cam"`
    /// - A visual `"target"` site and `"effector"` site
    /// - Bounded `ctrlrange="-1 1"` actuators and proprioceptive/touch sensors.
    pub fn mjcf_xml(self) -> &'static str {
        match self {
            Self::PointMass => POINT_MASS_MJCF,
            Self::Reacher => REACHER_MJCF,
            Self::CartPole => CARTPOLE_MJCF,
        }
    }

    /// Default deterministic initial `qpos` offset so the agent starts away from the goal.
    pub fn initial_qpos(self) -> &'static [f64] {
        match self {
            Self::PointMass => &[-0.22, -0.18],
            Self::Reacher => &[-0.95, 0.75],
            Self::CartPole => &[0.0, 0.14],
        }
    }
}

/// Snapshot of a single MuJoCo physics step (strictly bounded & serializable).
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
    let mut channels = Vec::with_capacity(obs.qpos.len() + obs.qvel.len() + obs.sensordata.len() + 6);
    for &q in &obs.qpos {
        channels.push(sanitize_unit(q));
    }
    for &v in &obs.qvel {
        channels.push(sanitize_unit(v * 0.25));
    }
    for &s in &obs.sensordata {
        channels.push(sanitize_unit(s));
    }
    // Relative vector from effector to target (egocentric error cue)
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

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-10.0, 10.0)
    } else {
        0.0
    }
}

const POINT_MASS_MJCF: &str = r#"
<mujoco model="noema_point_mass">
  <option timestep="0.01" integrator="implicitfast" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.18 0.22 0.26" rgb2="0.26 0.30 0.36"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.8" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="ego_cam" pos="0 -0.68 0.72" xyaxes="1 0 0 0 0.72 0.69"/>
    <geom name="floor" type="plane" size="0.5 0.5 0.05" material="grid_mat" friction="0.02 0.005 0.0001"/>
    <geom name="wall_n" type="box" pos="0 0.34 0.03" size="0.35 0.01 0.03" rgba="0.4 0.45 0.5 1"/>
    <geom name="wall_s" type="box" pos="0 -0.34 0.03" size="0.35 0.01 0.03" rgba="0.4 0.45 0.5 1"/>
    <geom name="wall_e" type="box" pos="0.34 0 0.03" size="0.01 0.35 0.03" rgba="0.4 0.45 0.5 1"/>
    <geom name="wall_w" type="box" pos="-0.34 0 0.03" size="0.01 0.35 0.03" rgba="0.4 0.45 0.5 1"/>
    <site name="target" pos="0.14 0.12 0.025" size="0.032" type="sphere" rgba="0.15 0.92 0.35 0.9"/>
    <body name="agent" pos="0 0 0.026">
      <joint name="slide_x" type="slide" axis="1 0 0" limited="true" range="-0.29 0.29" damping="1.2"/>
      <joint name="slide_y" type="slide" axis="0 1 0" limited="true" range="-0.29 0.29" damping="1.2"/>
      <geom name="agent_geom" type="sphere" size="0.025" mass="1.0" friction="0.02 0.005 0.0001" rgba="0.92 0.32 0.22 1"/>
      <site name="effector" pos="0 0 0" size="0.028" type="sphere" rgba="0.95 0.45 0.2 0.6"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="force_x" joint="slide_x" gear="2.8" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="force_y" joint="slide_y" gear="2.8" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="agent_touch" site="effector"/>
    <framepos name="effector_pos" objtype="site" objname="effector"/>
    <framepos name="target_pos" objtype="site" objname="target"/>
  </sensor>
</mujoco>
"#;

const REACHER_MJCF: &str = r#"
<mujoco model="noema_reacher">
  <option timestep="0.01" integrator="implicitfast" gravity="0 0 0"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.15 0.19 0.24" rgb2="0.22 0.27 0.33"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.6" dir="0 0 -1" diffuse="0.95 0.95 0.95"/>
    <camera name="ego_cam" pos="0 -0.58 0.76" xyaxes="1 0 0 0 0.78 0.62"/>
    <geom name="floor" type="plane" size="0.5 0.5 0.05" material="grid_mat" contype="0" conaffinity="0"/>
    <site name="target" pos="0.14 0.12 0.02" size="0.026" type="sphere" rgba="0.18 0.92 0.38 0.92"/>
    <body name="upper_arm" pos="0 0 0.02">
      <joint name="shoulder" type="hinge" axis="0 0 1" damping="0.18"/>
      <geom name="upper_link" type="capsule" fromto="0 0 0 0.14 0 0" size="0.012" mass="0.4" contype="0" conaffinity="0" rgba="0.28 0.58 0.92 1"/>
      <body name="forearm" pos="0.14 0 0">
        <joint name="elbow" type="hinge" axis="0 0 1" limited="true" range="-2.6 2.6" damping="0.12"/>
        <geom name="lower_link" type="capsule" fromto="0 0 0 0.12 0 0" size="0.010" mass="0.3" contype="0" conaffinity="0" rgba="0.36 0.72 0.96 1"/>
        <site name="effector" pos="0.12 0 0" size="0.016" type="sphere" rgba="0.96 0.35 0.24 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_torque" joint="shoulder" gear="0.28" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="elbow_torque" joint="elbow" gear="0.20" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="tip_touch" site="effector"/>
    <framepos name="effector_pos" objtype="site" objname="effector"/>
    <framepos name="target_pos" objtype="site" objname="target"/>
  </sensor>
</mujoco>
"#;

const CARTPOLE_MJCF: &str = r#"
<mujoco model="noema_cartpole">
  <option timestep="0.01" integrator="implicitfast" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="64" height="64" rgb1="0.16 0.20 0.25" rgb2="0.24 0.29 0.35"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 -1 2.2" dir="0 0.4 -1" diffuse="0.95 0.95 0.95"/>
    <camera name="ego_cam" pos="0 -1.35 0.55" xyaxes="1 0 0 0 0.25 0.97"/>
    <geom name="floor" type="plane" size="2.0 2.0 0.05" material="grid_mat"/>
    <geom name="rail" type="capsule" fromto="-1.0 0 0.2 1.0 0 0.2" size="0.012" rgba="0.5 0.5 0.55 1"/>
    <site name="target" pos="0 0 0.65" size="0.03" type="sphere" rgba="0.18 0.92 0.38 0.85"/>
    <body name="cart" pos="0 0 0.2">
      <joint name="slider" type="slide" axis="1 0 0" limited="true" range="-0.9 0.9" damping="0.3"/>
      <geom name="cart_geom" type="box" size="0.08 0.05 0.04" mass="1.0" rgba="0.28 0.58 0.92 1"/>
      <body name="pole" pos="0 0 0.04">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.05"/>
        <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 0.42" size="0.016" mass="0.2" rgba="0.94 0.38 0.24 1"/>
        <site name="effector" pos="0 0 0.42" size="0.022" type="sphere" rgba="0.98 0.65 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="cart_force" joint="slider" gear="8.0" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <touch name="tip_touch" site="effector"/>
    <framepos name="effector_pos" objtype="site" objname="effector"/>
    <framepos name="target_pos" objtype="site" objname="target"/>
  </sensor>
</mujoco>
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_tasks_have_valid_mjcf_and_electrical_configs() {
        for task in [
            MujocoTaskKind::PointMass,
            MujocoTaskKind::Reacher,
            MujocoTaskKind::CartPole,
        ] {
            let xml = task.mjcf_xml();
            assert!(xml.contains("offwidth=\"128\""));
            assert!(xml.contains("offheight=\"128\""));
            assert!(xml.contains("name=\"ego_cam\""));
            assert!(xml.contains("name=\"effector\""));
            assert!(xml.contains("name=\"target\""));

            let cfg = build_electrical_config(task);
            assert_eq!(cfg.channels.len(), task.actuator_count());
            for ch in &cfg.channels {
                assert_eq!(ch.min_bound, -1.0);
                assert_eq!(ch.max_bound, 1.0);
                assert!(ch.max_slew_per_tick > 0.0);
            }
            assert_eq!(MujocoTaskKind::from_str_name(task.as_str()).unwrap(), task);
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
            effector_pos: [0.0, 0.0, 0.02],
            target_pos: [0.14, 0.12, 0.02],
            distance_to_target: 0.184,
            reward: 0.88,
            valence: 0.38,
            rgb_frame: None,
        };
        let ch = obs_to_sensor_channels(&obs);
        assert!(ch.len() >= 10);
        assert!(ch.iter().all(|v| v.is_finite()));
    }
}
