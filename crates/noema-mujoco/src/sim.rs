//! Real 3D MuJoCo physics & headless EGL camera wrapper (`#[cfg(feature = "mujoco")]`).

use std::sync::Arc;

use mujoco_rs::prelude::*;
use mujoco_rs::renderer::MjRenderer;
use noema_core::{
    ElectricalSignalFrame, ModalityId, SensoryFrame, SensoryInput, l2_norm, l2_normalize,
};
use noema_workspace::{
    InputPipeline, RgbImageFrame, SensorRawInput, SensorTelemetryPipeline,
    VisionFileOrFramePipeline, encode_motion_delta,
};

use crate::scenes::{
    DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH, MujocoError, MujocoObservation, MujocoTaskKind,
    obs_to_sensor_channels,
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
    step_count: u64,
    last_vision_z: Option<Vec<f32>>,
}

impl MujocoEnv {
    /// Loads the MJCF scene for `task` and optionally initializes a `128x128` headless EGL camera.
    pub fn new(task: MujocoTaskKind, enable_camera: bool) -> Result<Self, MujocoError> {
        let model = Arc::new(
            MjModel::from_xml_string(task.mjcf_xml())
                .map_err(|e| MujocoError::Physics(format!("failed loading MJCF '{}': {e}", task.as_str())))?,
        );
        let data = MjData::new(Arc::clone(&model));

        let mut renderer = None;
        let mut renderer_warning = None;
        if enable_camera {
            let mut builder = MjRenderer::builder()
                .width(DEFAULT_CAMERA_WIDTH)
                .height(DEFAULT_CAMERA_HEIGHT)
                .rgb(true)
                .depth(false);
            if let Some(cam_id) = model.name_to_id(MjtObjBase::mjOBJ_CAMERA, "ego_cam") {
                builder = builder.camera(MjvCamera::new_fixed(cam_id));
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
            camera_width: DEFAULT_CAMERA_WIDTH,
            camera_height: DEFAULT_CAMERA_HEIGHT,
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

    /// Resets the simulation to a deterministic non-zero initial pose away from the target.
    pub fn reset(&mut self) {
        self.data.reset();
        let init_q = self.task.initial_qpos();
        {
            let qpos = self.data.qpos_mut();
            for (dst, &val) in qpos.iter_mut().zip(init_q.iter()) {
                *dst = val;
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
        self.observe()
    }

    /// Reads the current observation without advancing simulation time.
    pub fn observe(&mut self) -> Result<MujocoObservation, MujocoError> {
        self.data.forward();

        let qpos: Vec<f32> = self.data.qpos().iter().map(|&v| v as f32).collect();
        let qvel: Vec<f32> = self.data.qvel().iter().map(|&v| v as f32).collect();
        let sensordata: Vec<f32> = self.data.sensordata().iter().map(|&v| v as f32).collect();
        let actuator_ctrl: Vec<f32> = self.data.ctrl().iter().map(|&v| v as f32).collect();

        // Sensor layout defined in scenes.rs: [touch(1), effector_pos(3), target_pos(3)]
        let effector_pos = [
            sensordata.get(1).copied().unwrap_or(0.0),
            sensordata.get(2).copied().unwrap_or(0.0),
            sensordata.get(3).copied().unwrap_or(0.0),
        ];
        let target_pos = [
            sensordata.get(4).copied().unwrap_or(0.0),
            sensordata.get(5).copied().unwrap_or(0.0),
            sensordata.get(6).copied().unwrap_or(0.0),
        ];

        let dx = target_pos[0] - effector_pos[0];
        let dy = target_pos[1] - effector_pos[1];
        let dz = target_pos[2] - effector_pos[2];
        let distance_to_target = (dx * dx + dy * dy + dz * dz).sqrt();

        let reward = match self.task {
            MujocoTaskKind::PointMass | MujocoTaskKind::Reacher => {
                1.0 / (1.0 + 18.0 * distance_to_target * distance_to_target)
            }
            MujocoTaskKind::CartPole => {
                let theta = qpos.get(1).copied().unwrap_or(0.0);
                let upright = 0.5 * (1.0 + theta.cos());
                let centered = 1.0 / (1.0 + qpos.first().copied().unwrap_or(0.0).powi(2));
                (upright * centered).clamp(0.0, 1.0)
            }
        };
        let valence = (reward * 2.0 - 1.0).clamp(-1.0, 1.0);

        let rgb_frame = self.render_rgb_frame()?;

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
            reward,
            valence,
            rgb_frame,
        })
    }

    fn render_rgb_frame(&mut self) -> Result<Option<RgbImageFrame>, MujocoError> {
        let Some(renderer) = self.renderer.as_mut() else {
            return Ok(None);
        };
        renderer
            .sync_data(&mut self.data)
            .map_err(|e| MujocoError::Renderer(e.to_string()))?;
        renderer
            .render()
            .map_err(|e| MujocoError::Renderer(e.to_string()))?;
        if let Some(flat) = renderer.rgb_flat() {
            let expected = (self.camera_width as usize)
                .saturating_mul(self.camera_height as usize)
                .saturating_mul(3);
            if flat.len() == expected {
                let frame = RgbImageFrame::new(
                    self.camera_width,
                    self.camera_height,
                    flat.to_vec(),
                )?;
                return Ok(Some(frame));
            }
        }
        Ok(None)
    }

    /// Encodes a [`MujocoObservation`] into `noema`'s multimodal [`SensoryInput::MultiFrame`]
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

    /// Exposes the underlying model pointer count for diagnostics.
    pub fn nq(&self) -> usize {
        self.model.nq() as usize
    }
}
