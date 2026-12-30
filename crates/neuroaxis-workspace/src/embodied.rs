//! Closed 2D sensorimotor environment (`SimWorld2D`), online-learned visuomotor forward
//! predictor (`SensorimotorForwardModel`), and Active Inference motor controller
//! (`ActiveInferenceMotorController`).
//!
//! Strictly enforces egocentric embodiment: neither `CognitiveEngine` nor
//! `ActiveInferenceMotorController` receives privileged arena coordinates `(x, y)` or object
//! labels—only egocentric `64x48` RGB renders, multi-channel lidar/proprioceptive telemetry,
//! distance-attenuated audio tones, and `ThoughtState` vectors.

use std::collections::VecDeque;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use neuroaxis_core::{
    CognitiveAction, ConceptId, ModalityId, MotorActionKind, MotorCommand, PolicyActionKind,
    SensoryInput, ThoughtState, cosine_similarity, l2_distance, l2_norm, l2_normalize,
};
use serde::{Deserialize, Serialize};

use crate::input_pipeline::InputPipeline;
use crate::model::{HostProgressHeadCache, WorkspaceError};
use crate::perceptual::{
    AudioRawInput, AudioSpectrogramPipeline, RgbImageFrame, SensorRawInput, SensorTelemetryPipeline,
    VisionFileOrFramePipeline, extract_vision_descriptor_96, project_perceptual_base,
};
use crate::perceptual_adapter::HostAdapterCache;
use crate::planner::{
    HorizonPlan, PlannerConfig, StallBreaker, propose_graph_subgoals,
};
use neuroaxis_memory::AssociativeMemory;

/// Surface visual texture pattern distinguishing simulated 2.5D cylindrical objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObjectPattern {
    VerticalStripes,
    HorizontalRings,
    Checkerboard,
    DiagonalHazard,
}

/// Interactive cylindrical object inside [`SimWorld2D`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldObject {
    pub id: u32,
    /// Diagnostic label for human UI / CLI reports only; never sent to `CognitiveEngine`.
    pub ui_label: String,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub rgb: [u8; 3],
    pub pattern: ObjectPattern,
    pub acoustic_hz: f32,
    pub contact_valence: f32,
}

/// Arena geometry, camera intrinsics, and physical actuator constants for [`SimWorld2D`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldConfig {
    pub width: f32,
    pub height: f32,
    pub agent_radius: f32,
    pub max_lidar_range: f32,
    pub fov_rad: f32,
    pub camera_width: u32,
    pub camera_height: u32,
    pub dt: f32,
    pub max_linear_speed: f32,
    pub max_yaw_rate: f32,
    pub enable_audio: bool,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            width: 12.0,
            height: 12.0,
            agent_radius: 0.38,
            max_lidar_range: 10.0,
            fov_rad: FRAC_PI_2,
            camera_width: 64,
            camera_height: 48,
            dt: 0.48,
            max_linear_speed: 1.05,
            max_yaw_rate: 0.72,
            enable_audio: true,
        }
    }
}

/// Dynamic pose, velocity, bumper contact, and valence state of the embodied agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentBody {
    pub x: f32,
    pub y: f32,
    pub heading_rad: f32,
    pub gaze_pitch: f32,
    pub linear_vel: f32,
    pub angular_yaw: f32,
    pub bumper_left: f32,
    pub bumper_right: f32,
    pub contact_object_id: Option<u32>,
    pub last_valence: f32,
    pub step_count: u64,
}

/// Physics outcome returned after applying a [`MotorCommand`] to [`SimWorld2D`].
#[derive(Debug, Clone, PartialEq)]
pub struct WorldStepOutcome {
    pub bumped_wall: bool,
    pub bumped_object: Option<u32>,
    pub valence: f32,
    pub moved_dist: f32,
    pub x: f32,
    pub y: f32,
    pub heading_rad: f32,
}

/// Raw & neural-encoded egocentric sensory snapshot emitted by [`SimWorld2D`].
#[derive(Debug, Clone)]
pub struct EmbodiedObservation {
    pub sensory_input: SensoryInput,
    pub rgb_frame: RgbImageFrame,
    pub sensor_channels: Vec<f32>,
    pub audio_waveform: Option<(Vec<f32>, u32)>,
    pub valence: f32,
}

/// Interactive 2D continuous world with 2.5D raycast vision, 8-ray lidar, bumpers,
/// proprioception, and distance-attenuated spatial audio beacons.
#[derive(Debug, Clone)]
pub struct SimWorld2D {
    config: WorldConfig,
    agent: AgentBody,
    objects: Vec<WorldObject>,
    sensor_history: VecDeque<Vec<f32>>,
    trail: VecDeque<(f32, f32)>,
    last_vision_z: Option<Vec<f32>>,
}

impl SimWorld2D {
    /// Constructs a new empty world with custom `config` and initial agent pose.
    pub fn new(config: WorldConfig, start_x: f32, start_y: f32, heading_rad: f32) -> Self {
        let mut trail = VecDeque::with_capacity(160);
        trail.push_back((start_x, start_y));
        Self {
            config,
            agent: AgentBody {
                x: start_x,
                y: start_y,
                heading_rad: heading_rad.rem_euclid(TAU),
                gaze_pitch: 0.0,
                linear_vel: 0.0,
                angular_yaw: 0.0,
                bumper_left: 0.0,
                bumper_right: 0.0,
                contact_object_id: None,
                last_valence: 0.0,
                step_count: 0,
            },
            objects: Vec::new(),
            sensor_history: VecDeque::with_capacity(6),
            trail,
            last_vision_z: None,
        }
    }

    /// Standard 12x12 arena containing 4 visually & acoustically distinct cylindrical objects:
    /// 1: amber beacon (`+1.0`), 2: cyan pillar (`+0.2`), 3: emerald mound (`+0.2`),
    /// 4: crimson hazard (`-1.0`).
    pub fn default_arena() -> Self {
        let mut world = Self::new(WorldConfig::default(), 6.0, 6.0, -1.55);
        world.objects = vec![
            WorldObject {
                id: 1,
                ui_label: "amber_beacon".to_string(),
                x: 9.6,
                y: 8.8,
                radius: 0.62,
                rgb: [255, 185, 20],
                pattern: ObjectPattern::VerticalStripes,
                acoustic_hz: 440.0,
                contact_valence: 1.0,
            },
            WorldObject {
                id: 2,
                ui_label: "cyan_pillar".to_string(),
                x: 2.4,
                y: 9.2,
                radius: 0.62,
                rgb: [20, 215, 245],
                pattern: ObjectPattern::HorizontalRings,
                acoustic_hz: 880.0,
                contact_valence: 0.2,
            },
            WorldObject {
                id: 3,
                ui_label: "emerald_mound".to_string(),
                x: 2.6,
                y: 2.8,
                radius: 0.62,
                rgb: [30, 225, 75],
                pattern: ObjectPattern::Checkerboard,
                acoustic_hz: 220.0,
                contact_valence: 0.2,
            },
            WorldObject {
                id: 4,
                ui_label: "crimson_hazard".to_string(),
                x: 8.4,
                y: 4.2,
                radius: 0.62,
                rgb: [245, 28, 52],
                pattern: ObjectPattern::DiagonalHazard,
                acoustic_hz: 145.0,
                contact_valence: -1.0,
            },
        ];
        world
    }

    /// Challenging 12x12 detour arena (`M25a`): central crimson hazard + southern blocker lie
    /// directly between the agent `(2.4, 6.0)` and the amber beacon `(9.6, 6.0)`, leaving a clear
    /// northern detour corridor past a cyan waypoint pillar `(6.0, 9.2)`.
    pub fn detour_arena() -> Self {
        let mut world = Self::new(WorldConfig::default(), 2.4, 6.0, 0.0);
        world.objects = vec![
            WorldObject {
                id: 1,
                ui_label: "amber_beacon".to_string(),
                x: 9.6,
                y: 6.0,
                radius: 0.65,
                rgb: [255, 185, 20],
                pattern: ObjectPattern::VerticalStripes,
                acoustic_hz: 440.0,
                contact_valence: 1.0,
            },
            WorldObject {
                id: 2,
                ui_label: "cyan_waypoint".to_string(),
                x: 6.0,
                y: 9.2,
                radius: 0.58,
                rgb: [20, 215, 245],
                pattern: ObjectPattern::HorizontalRings,
                acoustic_hz: 880.0,
                contact_valence: 0.25,
            },
            WorldObject {
                id: 3,
                ui_label: "crimson_barrier".to_string(),
                x: 5.8,
                y: 6.0,
                radius: 0.85,
                rgb: [245, 28, 52],
                pattern: ObjectPattern::DiagonalHazard,
                acoustic_hz: 145.0,
                contact_valence: -1.0,
            },
            WorldObject {
                id: 4,
                ui_label: "south_blocker".to_string(),
                x: 5.8,
                y: 4.1,
                radius: 0.70,
                rgb: [215, 45, 70],
                pattern: ObjectPattern::DiagonalHazard,
                acoustic_hz: 165.0,
                contact_valence: -0.8,
            },
        ];
        world
    }

    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    pub fn agent(&self) -> &AgentBody {
        &self.agent
    }

    pub fn objects(&self) -> &[WorldObject] {
        &self.objects
    }

    pub fn objects_mut(&mut self) -> &mut Vec<WorldObject> {
        &mut self.objects
    }

    /// Repositions the agent inside arena bounds without altering world objects.
    pub fn set_agent_pose(&mut self, x: f32, y: f32, heading_rad: f32) {
        self.reset_pose(x, y, heading_rad);
    }

    pub fn trail(&self) -> &VecDeque<(f32, f32)> {
        &self.trail
    }

    /// Repositions the agent inside arena bounds and clears transient motion/bumper buffers.
    pub fn reset_pose(&mut self, x: f32, y: f32, heading_rad: f32) {
        let r = self.config.agent_radius;
        self.agent.x = x.clamp(r, (self.config.width - r).max(r));
        self.agent.y = y.clamp(r, (self.config.height - r).max(r));
        self.agent.heading_rad = heading_rad.rem_euclid(TAU);
        self.agent.gaze_pitch = 0.0;
        self.agent.linear_vel = 0.0;
        self.agent.angular_yaw = 0.0;
        self.agent.bumper_left = 0.0;
        self.agent.bumper_right = 0.0;
        self.agent.contact_object_id = None;
        self.agent.last_valence = 0.0;
        self.sensor_history.clear();
        self.trail.clear();
        self.trail.push_back((self.agent.x, self.agent.y));
        self.last_vision_z = None;
    }

    /// Euclidean center-to-center distance from the agent to object `id`.
    pub fn distance_to_object(&self, id: u32) -> Option<f32> {
        self.objects.iter().find(|o| o.id == id).map(|o| {
            let dx = o.x - self.agent.x;
            let dy = o.y - self.agent.y;
            (dx * dx + dy * dy).sqrt()
        })
    }

    /// Closest object `(id, center_distance)`.
    pub fn nearest_object(&self) -> Option<(u32, f32)> {
        self.objects
            .iter()
            .map(|o| {
                let dx = o.x - self.agent.x;
                let dy = o.y - self.agent.y;
                (o.id, (dx * dx + dy * dy).sqrt())
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
    }

    /// Returns `true` when object `id` lies within the central +/-15 deg of the agent camera.
    pub fn object_in_center_fov(&self, id: u32) -> bool {
        let Some(obj) = self.objects.iter().find(|o| o.id == id) else {
            return false;
        };
        let dx = obj.x - self.agent.x;
        let dy = obj.y - self.agent.y;
        let angle = wrap_angle_diff(dy.atan2(dx) - self.agent.heading_rad);
        angle.abs() <= 0.28
    }

    fn cast_wall_distance(&self, angle: f32) -> f32 {
        let dx = angle.cos();
        let dy = angle.sin();
        let mut best = self.config.max_lidar_range;
        if dx.abs() > 1e-6 {
            let tx0 = (0.0 - self.agent.x) / dx;
            let tx1 = (self.config.width - self.agent.x) / dx;
            if tx0 > 1e-4 {
                best = best.min(tx0);
            }
            if tx1 > 1e-4 {
                best = best.min(tx1);
            }
        }
        if dy.abs() > 1e-6 {
            let ty0 = (0.0 - self.agent.y) / dy;
            let ty1 = (self.config.height - self.agent.y) / dy;
            if ty0 > 1e-4 {
                best = best.min(ty0);
            }
            if ty1 > 1e-4 {
                best = best.min(ty1);
            }
        }
        best.clamp(0.05, self.config.max_lidar_range)
    }

    fn cast_ray(&self, angle: f32) -> (f32, Option<(usize, f32)>) {
        let wall_dist = self.cast_wall_distance(angle);
        let rx = angle.cos();
        let ry = angle.sin();
        let mut best_dist = wall_dist;
        let mut best_obj: Option<(usize, f32)> = None;

        for (idx, obj) in self.objects.iter().enumerate() {
            let fx = self.agent.x - obj.x;
            let fy = self.agent.y - obj.y;
            let b = 2.0 * (fx * rx + fy * ry);
            let c = fx * fx + fy * fy - obj.radius * obj.radius;
            let disc = b * b - 4.0 * c;
            if disc < 0.0 {
                continue;
            }
            let sqrt_d = disc.sqrt();
            let t1 = (-b - sqrt_d) * 0.5;
            let t2 = (-b + sqrt_d) * 0.5;
            let t = if t1 > 0.02 {
                t1
            } else if t2 > 0.02 {
                t2
            } else {
                continue;
            };
            if t < best_dist {
                best_dist = t;
                let hx = self.agent.x + t * rx - obj.x;
                let hy = self.agent.y + t * ry - obj.y;
                let surf_u = (hy.atan2(hx).rem_euclid(TAU)) / TAU;
                best_obj = Some((idx, surf_u));
            }
        }

        (best_dist, best_obj)
    }

    /// World-space line segments `((ax, ay), (bx, by), proximity)` for all 8 lidar beams (for UI).
    pub fn lidar_endpoints(&self) -> Vec<LidarRaySegment> {
        let mut out = Vec::with_capacity(8);
        let max_r = self.config.max_lidar_range.max(1e-3);
        for i in 0..8usize {
            let frac = (i as f32) / 7.0 - 0.5;
            let angle = self.agent.heading_rad + frac * (140.0 * PI / 180.0);
            let (dist, _) = self.cast_ray(angle);
            let bx = self.agent.x + dist * angle.cos();
            let by = self.agent.y + dist * angle.sin();
            let prox = (1.0 - (dist / max_r)).clamp(0.0, 1.0);
            out.push(((self.agent.x, self.agent.y), (bx, by), prox));
        }
        out
    }

    /// Renders a 2.5D raycast egocentric RGB view (`width x height`) from the agent's pose.
    pub fn render_egocentric_rgb(&self) -> Result<RgbImageFrame, WorkspaceError> {
        Ok(self.render_rgb_frame())
    }

    /// Renders a 2.5D raycast egocentric RGB view at the configured camera resolution.
    pub fn render_rgb_frame(&self) -> RgbImageFrame {
        self.render_rgb_frame_sized(self.config.camera_width, self.config.camera_height)
    }

    /// Renders a 2.5D raycast egocentric RGB view at an explicit `(width, height)`.
    pub fn render_rgb_frame_sized(&self, width: u32, height: u32) -> RgbImageFrame {
        let w = width.max(16) as usize;
        let h = height.max(16) as usize;
        let mut rgb = vec![0u8; w * h * 3];
        let horizon = (h as f32) * 0.5 + self.agent.gaze_pitch * ((h as f32) * 0.18);

        for col in 0..w {
            let norm_x = if w > 1 {
                (col as f32) / ((w - 1) as f32) - 0.5
            } else {
                0.0
            };
            let rel_angle = -norm_x * self.config.fov_rad;
            let ray_angle = self.agent.heading_rad + rel_angle;
            let (hit_dist, hit_obj) = self.cast_ray(ray_angle);
            let perp_dist = (hit_dist * rel_angle.cos()).max(0.22);

            let wall_half = ((h as f32) * 0.72 / perp_dist).clamp(2.0, (h as f32) * 0.46);
            let wall_top = (horizon - wall_half).floor() as isize;
            let wall_bot = (horizon + wall_half).ceil() as isize;

            let obj_span = hit_obj.map(|(obj_idx, surf_u)| {
                let obj = &self.objects[obj_idx];
                let obj_half = ((h as f32) * 1.18 / perp_dist).clamp(3.0, (h as f32) * 0.49);
                let top = (horizon - obj_half).floor() as isize;
                let bot = (horizon + obj_half).ceil() as isize;
                (obj, surf_u, top, bot)
            });

            let wall_shade = (0.35 + 0.65 * (1.0 - (perp_dist / self.config.max_lidar_range)).clamp(0.0, 1.0))
                .clamp(0.25, 1.0);
            let wall_r = (48.0 * wall_shade).round() as u8;
            let wall_g = (56.0 * wall_shade).round() as u8;
            let wall_b = (82.0 * wall_shade).round() as u8;

            for row in 0..h {
                let row_i = row as isize;
                let px = (row * w + col) * 3;
                let color = if let Some((obj, surf_u, top, bot)) = obj_span {
                    if row_i >= top && row_i <= bot {
                        let span_h = (bot - top).max(1) as f32;
                        let surf_v = ((row_i - top) as f32 / span_h).clamp(0.0, 1.0);
                        shade_object_pixel(obj, surf_u, surf_v, perp_dist, self.config.max_lidar_range)
                    } else if (row as f32) < horizon {
                        [24, 28, 34]
                    } else {
                        [38, 42, 48]
                    }
                } else if row_i >= wall_top && row_i <= wall_bot {
                    [wall_r, wall_g, wall_b]
                } else if (row as f32) < horizon {
                    [24, 28, 34]
                } else {
                    [38, 42, 48]
                };
                rgb[px] = color[0];
                rgb[px + 1] = color[1];
                rgb[px + 2] = color[2];
            }
        }

        RgbImageFrame {
            width: w as u32,
            height: h as u32,
            rgb,
        }
    }

    /// Samples the 16 proprioceptive/exteroceptive sensor channels:
    /// `0..8` lidar proximities, `8..10` bumpers, `10..12` velocities, `12..14` heading trig,
    /// `14..16` gaze & last contact valence.
    pub fn sample_sensor_channels(&self) -> Vec<f32> {
        let mut ch = Vec::with_capacity(16);
        let max_r = self.config.max_lidar_range.max(1e-3);
        for i in 0..8usize {
            let frac = (i as f32) / 7.0 - 0.5;
            let angle = self.agent.heading_rad + frac * (140.0 * PI / 180.0);
            let (dist, _) = self.cast_ray(angle);
            let prox = (1.0 - (dist / max_r)).clamp(0.0, 1.0);
            ch.push(prox);
        }
        ch.push(self.agent.bumper_left);
        ch.push(self.agent.bumper_right);
        ch.push(self.agent.linear_vel);
        ch.push(self.agent.angular_yaw);
        ch.push(self.agent.heading_rad.cos());
        ch.push(self.agent.heading_rad.sin());
        ch.push(self.agent.gaze_pitch);
        ch.push(self.agent.last_valence);
        ch
    }

    /// Synthesizes distance-attenuated `8 kHz` audio tones (`512` samples) from nearby objects.
    pub fn sample_audio_waveform(&self) -> Option<(Vec<f32>, u32)> {
        if !self.config.enable_audio || self.objects.is_empty() {
            return None;
        }
        let sample_rate = 8000u32;
        let len = 512usize;
        let mut contribs: Vec<(f32, f32, bool)> = Vec::new();
        for obj in &self.objects {
            let dx = obj.x - self.agent.x;
            let dy = obj.y - self.agent.y;
            let dist = (dx * dx + dy * dy).sqrt();
            let amp = (1.0 - dist / 6.5).max(0.0);
            if amp >= 0.04 {
                contribs.push((obj.acoustic_hz.max(40.0), amp, obj.contact_valence < -0.25));
            }
        }
        if contribs.is_empty() {
            return None;
        }
        let mut samples = vec![0.0f32; len];
        let sr_f = sample_rate as f32;
        for (idx, dst) in samples.iter_mut().enumerate() {
            let t = (idx as f32) / sr_f;
            let mut sum = 0.0f32;
            for &(freq, amp, is_hazard) in &contribs {
                let fundamental = (TAU * freq * t).sin();
                let overtone = if is_hazard {
                    0.45 * (TAU * (freq * 1.5) * t).sin() + 0.30 * (TAU * (freq * 2.3) * t).sin()
                } else {
                    0.20 * (TAU * (freq * 2.0) * t).sin()
                };
                sum += amp * (fundamental + overtone);
            }
            *dst = sum.clamp(-1.0, 1.0);
        }
        Some((samples, sample_rate))
    }

    /// Captures all active modalities and packs them into `SensoryInput::MultiFrame`.
    pub fn build_sensory_input(&mut self, dim: usize) -> Result<EmbodiedObservation, WorkspaceError> {
        let rgb_frame = self.render_egocentric_rgb()?;
        let mut vision_frame = VisionFileOrFramePipeline::new().encode_rgb_frame(&rgb_frame, dim)?;
        let raw_vis_z = vision_frame.embedding.clone();
        vision_frame.embedding =
            crate::perceptual::fuse_pose_and_motion(&raw_vis_z, self.last_vision_z.as_deref(), 0.20);
        self.last_vision_z = Some(raw_vis_z);

        let sensor_channels = self.sample_sensor_channels();
        if self.sensor_history.len() >= 4 {
            self.sensor_history.pop_front();
        }
        self.sensor_history.push_back(sensor_channels.clone());

        let sensor_pipe = SensorTelemetryPipeline::sensor();
        let sensor_frame = if self.sensor_history.len() <= 1 {
            sensor_pipe.encode_frame(SensorRawInput::Snapshot(sensor_channels.clone()), dim)?
        } else {
            let n_ch = sensor_channels.len();
            let mut cols = vec![Vec::with_capacity(self.sensor_history.len()); n_ch];
            for snap in &self.sensor_history {
                for (c, dst) in cols.iter_mut().enumerate() {
                    dst.push(snap.get(c).copied().unwrap_or(0.0));
                }
            }
            sensor_pipe.encode_frame(
                SensorRawInput::TimeSeries {
                    channels: cols,
                    sample_rate_hz: 10.0,
                },
                dim,
            )?
        };

        let mut frames = vec![vision_frame, sensor_frame];
        let audio_waveform = self.sample_audio_waveform();
        if let Some((ref samples, sr)) = audio_waveform {
            let audio_frame = AudioSpectrogramPipeline::new().encode_frame(
                AudioRawInput::Waveform {
                    samples: samples.clone(),
                    sample_rate: sr,
                },
                dim,
            )?;
            frames.push(audio_frame);
        }

        Ok(EmbodiedObservation {
            sensory_input: SensoryInput::MultiFrame(frames),
            rgb_frame,
            sensor_channels,
            audio_waveform,
            valence: self.agent.last_valence,
        })
    }

    /// Convenience helper to advance physics with `[linear_vel, angular_yaw, gaze_pitch]`.
    pub fn step_axes(&mut self, linear_vel: f32, angular_yaw: f32, gaze_pitch: f32) -> WorldStepOutcome {
        let cmd = MotorCommand {
            epoch: self.agent.step_count,
            kind: neuroaxis_core::MotorActionKind::Approach,
            target_concept: None,
            target_label: None,
            axes: [linear_vel, angular_yaw, gaze_pitch],
            intensity: 1.0,
            reason: String::new(),
        };
        self.apply_motor_command(&cmd)
    }

    /// Advances physics and collisions for one tick using `cmd.axes = [linear_vel, angular_yaw, gaze_pitch]`.
    pub fn apply_motor_command(&mut self, cmd: &MotorCommand) -> WorldStepOutcome {
        let lin_norm = if cmd.axes[0].is_finite() {
            cmd.axes[0].clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let yaw_norm = if cmd.axes[1].is_finite() {
            cmd.axes[1].clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let gaze_delta = if cmd.axes[2].is_finite() {
            cmd.axes[2].clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let (v_cmd, w_cmd) = if cmd.kind == MotorActionKind::Rest {
            (0.0, 0.0)
        } else {
            (
                lin_norm * self.config.max_linear_speed,
                yaw_norm * self.config.max_yaw_rate,
            )
        };

        let dt = self.config.dt.max(0.01);
        let old_x = self.agent.x;
        let old_y = self.agent.y;

        self.agent.heading_rad = (self.agent.heading_rad + w_cmd * dt).rem_euclid(TAU);
        self.agent.gaze_pitch = (self.agent.gaze_pitch + gaze_delta * 0.25).clamp(-0.6, 0.6);
        self.agent.linear_vel = v_cmd;
        self.agent.angular_yaw = w_cmd;

        let mut nx = old_x + self.agent.heading_rad.cos() * v_cmd * dt;
        let mut ny = old_y + self.agent.heading_rad.sin() * v_cmd * dt;

        let r = self.config.agent_radius;
        let mut bumped_wall = false;
        let mut bumper_left = 0.0f32;
        let mut bumper_right = 0.0f32;

        if nx < r {
            nx = r;
            bumped_wall = true;
        } else if nx > self.config.width - r {
            nx = self.config.width - r;
            bumped_wall = true;
        }
        if ny < r {
            ny = r;
            bumped_wall = true;
        } else if ny > self.config.height - r {
            ny = self.config.height - r;
            bumped_wall = true;
        }
        if bumped_wall {
            bumper_left = 0.7;
            bumper_right = 0.7;
        }

        let mut bumped_object: Option<u32> = None;
        let mut valence = if bumped_wall { -0.35 } else { 0.0 };

        for obj in &self.objects {
            let dx = nx - obj.x;
            let dy = ny - obj.y;
            let dist = (dx * dx + dy * dy).sqrt();
            let min_dist = r + obj.radius + 0.01;
            if dist < min_dist {
                let (ux, uy) = if dist > 1e-5 {
                    (dx / dist, dy / dist)
                } else {
                    (-self.agent.heading_rad.cos(), -self.agent.heading_rad.sin())
                };
                nx = obj.x + ux * min_dist;
                ny = obj.y + uy * min_dist;
                nx = nx.clamp(r, (self.config.width - r).max(r));
                ny = ny.clamp(r, (self.config.height - r).max(r));
                bumped_object = Some(obj.id);
                valence = obj.contact_valence;

                let rel_bearing = wrap_angle_diff((obj.y - ny).atan2(obj.x - nx) - self.agent.heading_rad);
                if rel_bearing >= -0.20 {
                    bumper_left = 1.0;
                }
                if rel_bearing <= 0.20 {
                    bumper_right = 1.0;
                }
            }
        }

        self.agent.x = nx;
        self.agent.y = ny;
        self.agent.bumper_left = bumper_left;
        self.agent.bumper_right = bumper_right;
        self.agent.contact_object_id = bumped_object;
        self.agent.last_valence = valence;
        self.agent.step_count = self.agent.step_count.saturating_add(1);

        let moved_dist = ((nx - old_x).powi(2) + (ny - old_y).powi(2)).sqrt();
        if self.trail.len() >= 160 {
            self.trail.pop_front();
        }
        self.trail.push_back((nx, ny));

        WorldStepOutcome {
            bumped_wall,
            bumped_object,
            valence,
            moved_dist,
            x: nx,
            y: ny,
            heading_rad: self.agent.heading_rad,
        }
    }
}

fn wrap_angle_diff(mut diff: f32) -> f32 {
    while diff > PI {
        diff -= TAU;
    }
    while diff < -PI {
        diff += TAU;
    }
    diff
}

fn shade_object_pixel(
    obj: &WorldObject,
    surf_u: f32,
    surf_v: f32,
    perp_dist: f32,
    max_range: f32,
) -> [u8; 3] {
    let mod_factor = match obj.pattern {
        ObjectPattern::VerticalStripes => {
            if ((surf_u * 14.0).floor() as i32) % 2 == 0 {
                1.08
            } else {
                0.38
            }
        }
        ObjectPattern::HorizontalRings => {
            if ((surf_v * 10.0).floor() as i32) % 2 == 0 {
                1.05
            } else {
                0.34
            }
        }
        ObjectPattern::Checkerboard => {
            let cu = (surf_u * 12.0).floor() as i32;
            let cv = (surf_v * 8.0).floor() as i32;
            if (cu + cv) % 2 == 0 {
                1.08
            } else {
                0.30
            }
        }
        ObjectPattern::DiagonalHazard => {
            let band = ((surf_u * 12.0 + surf_v * 8.0).floor() as i32).rem_euclid(2);
            if band == 0 {
                1.10
            } else {
                0.24
            }
        }
    };
    let dist_att = (1.0 - 0.55 * (perp_dist / max_range).clamp(0.0, 1.0)).clamp(0.35, 1.0);
    let scale = mod_factor * dist_att;
    [
        ((obj.rgb[0] as f32) * scale).clamp(0.0, 255.0).round() as u8,
        ((obj.rgb[1] as f32) * scale).clamp(0.0, 255.0).round() as u8,
        ((obj.rgb[2] as f32) * scale).clamp(0.0, 255.0).round() as u8,
    ]
}

// ============================================================================
// Egocentric Visuomotor Forward Model & Active Inference Controller
// ============================================================================

/// Discrete motor primitives evaluated by [`ActiveInferenceMotorController`] under $G(\pi)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MotorPrimitive {
    MoveForward,
    TurnLeft,
    TurnRight,
    ExploreArc,
    BackTurn,
}

impl MotorPrimitive {
    pub const ALL: [Self; 5] = [
        Self::MoveForward,
        Self::TurnLeft,
        Self::TurnRight,
        Self::ExploreArc,
        Self::BackTurn,
    ];

    pub const fn index(self) -> usize {
        match self {
            Self::MoveForward => 0,
            Self::TurnLeft => 1,
            Self::TurnRight => 2,
            Self::ExploreArc => 3,
            Self::BackTurn => 4,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::MoveForward => "move_forward",
            Self::TurnLeft => "turn_left",
            Self::TurnRight => "turn_right",
            Self::ExploreArc => "explore_arc",
            Self::BackTurn => "back_turn",
        }
    }

    pub const fn action_kind(self) -> MotorActionKind {
        match self {
            Self::MoveForward => MotorActionKind::Approach,
            Self::TurnLeft | Self::TurnRight => MotorActionKind::OrientFocus,
            Self::ExploreArc | Self::BackTurn => MotorActionKind::Explore,
        }
    }

    pub fn axes(self, arc_sign: f32) -> [f32; 3] {
        match self {
            Self::MoveForward => [0.85, 0.0, 0.0],
            Self::TurnLeft => [0.18, 0.72, 0.0],
            Self::TurnRight => [0.18, -0.72, 0.0],
            Self::ExploreArc => [0.65, 0.30 * arc_sign.signum(), 0.0],
            Self::BackTurn => [-0.42, 0.92, 0.0],
        }
    }
}

/// Active navigation target specified purely as a `256d` perceptual/concept vector.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbodiedGoal {
    pub concept_id: ConceptId,
    pub label: String,
    pub embedding: Vec<f32>,
}

/// Action decision returned by [`ActiveInferenceMotorController::decide`].
#[derive(Debug, Clone)]
pub struct MotorDecision {
    pub command: MotorCommand,
    pub chosen_primitive: MotorPrimitive,
    pub candidate_g: [(MotorPrimitive, f32); 5],
    pub chosen_g: f32,
    pub predicted_next_z: Vec<f32>,
    pub last_action_pred_error: Option<f32>,
}

/// Crops `[left, center, right]` visual fields from an egocentric camera frame and projects each
/// into the agent's `dim`-dimensional concept space.
pub fn extract_hemifield_embeddings(
    rgb: &RgbImageFrame,
    dim: usize,
    adapter: Option<&HostAdapterCache>,
) -> Result<[Vec<f32>; 3], WorkspaceError> {
    let w = rgb.width as usize;
    let h = rgb.height as usize;
    if w < 12 || h < 8 {
        return Err(WorkspaceError::InvalidConfig(
            "camera frame too small for hemifield cropping".to_string(),
        ));
    }

    let y0 = (h / 12).min(h.saturating_sub(4));
    let y1 = (h - y0).max(y0 + 4);
    let left_x1 = ((w * 44) / 100).max(4).min(w);
    let cen_x0 = (w * 28) / 100;
    let cen_x1 = ((w * 72) / 100).max(cen_x0 + 4).min(w);
    let right_x0 = (w * 56) / 100;

    let spans = [(0, left_x1), (cen_x0, cen_x1), (right_x0, w)];
    let mut out = Vec::with_capacity(3);

    for (x0, x1) in spans {
        let cw = x1 - x0;
        let ch = y1 - y0;
        let mut buf = Vec::with_capacity(cw * ch * 3);
        for row in y0..y1 {
            let start = (row * w + x0) * 3;
            let end = (row * w + x1) * 3;
            if let Some(slice) = rgb.rgb.get(start..end) {
                buf.extend_from_slice(slice);
            }
        }
        let sub = RgbImageFrame::new(cw as u32, ch as u32, buf)?;
        let raw96 = extract_vision_descriptor_96(&sub);
        let emb = match adapter {
            Some(cache) => cache
                .project_single_fast(&raw96)
                .or_else(|_| project_perceptual_base(&ModalityId::vision(), &raw96, dim))?,
            None => project_perceptual_base(&ModalityId::vision(), &raw96, dim)?,
        };
        out.push(emb);
    }

    let [l, c, r]: [Vec<f32>; 3] = out
        .try_into()
        .map_err(|_| WorkspaceError::InvalidConfig("expected 3 visual hemifields".to_string()))?;
    Ok([l, c, r])
}

#[derive(Debug, Clone)]
struct SensorimotorTransition {
    action: MotorPrimitive,
    fields: [Vec<f32>; 4],
    sensor_feat: [f32; 11],
    next_z: Vec<f32>,
    hazard_target: f32,
}

/// World-space lidar ray `((ax, ay), (bx, by), proximity)` for debug / UI visualization.
pub type LidarRaySegment = ((f32, f32), (f32, f32), f32);

/// Online-learned action-conditioned visuomotor forward & hazard model initialized with zero
/// left/right directional priors.
#[derive(Debug, Clone)]
pub struct SensorimotorForwardModel {
    dim: usize,
    field_logits: [[f32; 4]; 5],
    residual_bias: Vec<Vec<f32>>,
    hazard_weights: [[f32; 11]; 5],
    hazard_prototypes: Vec<Vec<f32>>,
    transition_buffer: VecDeque<SensorimotorTransition>,
    visited_states: VecDeque<Vec<f32>>,
}

#[derive(Clone, Copy)]
struct ForwardStepRates {
    logits: f32,
    bias: f32,
    hazard: f32,
}

impl SensorimotorForwardModel {
    pub fn new(dim: usize) -> Self {
        let d = dim.max(1);
        Self {
            dim: d,
            field_logits: [[0.0; 4]; 5],
            residual_bias: vec![vec![0.0; d]; 5],
            hazard_weights: [[0.0; 11]; 5],
            hazard_prototypes: Vec::new(),
            transition_buffer: VecDeque::with_capacity(128),
            visited_states: VecDeque::with_capacity(64),
        }
    }

    /// Learned softmax routing weights `[left, center, right, curr]` for `action`.
    pub fn routing_weights(&self, action: MotorPrimitive) -> [f32; 4] {
        softmax4(&self.field_logits[action.index()])
    }

    pub fn hazard_prototype_count(&self) -> usize {
        self.hazard_prototypes.len()
    }

    pub fn transition_count(&self) -> usize {
        self.transition_buffer.len()
    }

    fn sensor_features(sensor_channels: &[f32]) -> [f32; 11] {
        let mut f = [0.0f32; 11];
        for (i, dst) in f[..10].iter_mut().enumerate() {
            let v = sensor_channels.get(i).copied().unwrap_or(0.0);
            *dst = if v.is_finite() { v } else { 0.0 };
        }
        f[10] = 1.0;
        f
    }

    fn predict_raw(
        &self,
        action: MotorPrimitive,
        fields: &[Vec<f32>; 4],
    ) -> (Vec<f32>, Vec<f32>, f32, [f32; 4]) {
        let idx = action.index();
        let w = softmax4(&self.field_logits[idx]);
        let mut raw = vec![0.0f32; self.dim];
        for (wk, fk) in w.iter().zip(fields.iter()) {
            for (dst, &src) in raw.iter_mut().zip(fk.iter()) {
                *dst += wk * src;
            }
        }
        if let Some(bias) = self.residual_bias.get(idx) {
            for (dst, &b) in raw.iter_mut().zip(bias.iter()) {
                *dst += 0.15 * b;
            }
        }
        let norm = l2_norm(&raw).max(1e-6);
        let unit = raw.iter().map(|&v| v / norm).collect();
        (unit, raw, norm, w)
    }

    /// Predicts `(next_visual_256d, hazard_probability)` conditioned on `action` and current percepts.
    pub fn predict_next(
        &self,
        action: MotorPrimitive,
        fields: &[Vec<f32>; 4],
        sensor_channels: &[f32],
    ) -> (Vec<f32>, f32) {
        let (pred_z, _, _, _) = self.predict_raw(action, fields);
        let feat = Self::sensor_features(sensor_channels);
        let dot: f32 = self.hazard_weights[action.index()]
            .iter()
            .zip(feat.iter())
            .map(|(&w, &x)| w * x)
            .sum();
        let p_bump = sigmoid(dot);
        let p_vis = self
            .hazard_prototypes
            .iter()
            .map(|h| cosine_similarity(&pred_z, h))
            .fold(0.0f32, f32::max);
        let vis_risk = ((p_vis - 0.62).max(0.0)) / 0.38;
        let p_haz = (0.55 * p_bump + 0.85 * vis_risk).clamp(0.0, 1.0);
        (pred_z, p_haz)
    }

    fn apply_gradient_step(
        &mut self,
        action: MotorPrimitive,
        fields: &[Vec<f32>; 4],
        sensor_feat: &[f32; 11],
        next_z: &[f32],
        hazard_target: f32,
        rates: ForwardStepRates,
    ) -> f32 {
        let idx = action.index();
        let (pred_z, _raw, norm, w) = self.predict_raw(action, fields);
        let err = l2_distance(&pred_z, next_z);
        let cos_py = cosine_similarity(&pred_z, next_z);

        let mut d_p = vec![0.0f32; self.dim];
        for i in 0..self.dim {
            let ny = next_z.get(i).copied().unwrap_or(0.0);
            d_p[i] = (ny - cos_py * pred_z[i]) / norm;
        }

        let mut d_w = [0.0f32; 4];
        for k in 0..4 {
            d_w[k] = d_p
                .iter()
                .zip(fields[k].iter())
                .map(|(&g, &f)| g * f)
                .sum();
        }
        let mean_dw: f32 = w.iter().zip(d_w.iter()).map(|(&wk, &gk)| wk * gk).sum();
        for k in 0..4 {
            let g_logit = w[k] * (d_w[k] - mean_dw);
            self.field_logits[idx][k] =
                (self.field_logits[idx][k] + rates.logits * g_logit).clamp(-4.0, 4.0);
        }

        if let Some(bias) = self.residual_bias.get_mut(idx) {
            for (b, &g) in bias.iter_mut().zip(d_p.iter()) {
                *b = ((*b * 0.995) + rates.bias * 0.15 * g).clamp(-1.5, 1.5);
            }
        }

        let hw = &mut self.hazard_weights[idx];
        let dot: f32 = hw.iter().zip(sensor_feat.iter()).map(|(&wi, &xi)| wi * xi).sum();
        let p_bump = sigmoid(dot);
        let diff = p_bump - hazard_target;
        for (wi, &xi) in hw.iter_mut().zip(sensor_feat.iter()) {
            *wi = (*wi * 0.99 - rates.hazard * diff * xi).clamp(-5.0, 5.0);
        }

        err
    }

    /// Updates online routing, hazard predictor, and transition replay buffer after one real step.
    pub fn observe_transition(
        &mut self,
        action: MotorPrimitive,
        prev_fields: &[Vec<f32>; 4],
        prev_sensor: &[f32],
        next_z: &[f32],
        next_sensor: &[f32],
        valence: f32,
    ) -> f32 {
        let bumped = next_sensor.get(8).copied().unwrap_or(0.0) > 0.4
            || next_sensor.get(9).copied().unwrap_or(0.0) > 0.4;
        let hazard_target = if valence < -0.20 || (bumped && valence <= 0.05) {
            1.0
        } else {
            0.0
        };
        let sensor_feat = Self::sensor_features(prev_sensor);

        let err = self.apply_gradient_step(
            action,
            prev_fields,
            &sensor_feat,
            next_z,
            hazard_target,
            ForwardStepRates {
                logits: 1.25,
                bias: 0.08,
                hazard: 0.45,
            },
        );

        if valence < -0.25 {
            self.push_hazard_prototype(next_z);
            self.push_hazard_prototype(&prev_fields[1]);
        }

        let unit_next = l2_normalize(next_z);
        if self.transition_buffer.len() >= 128 {
            self.transition_buffer.pop_front();
        }
        self.transition_buffer.push_back(SensorimotorTransition {
            action,
            fields: prev_fields.clone(),
            sensor_feat,
            next_z: unit_next.clone(),
            hazard_target,
        });

        self.record_visited(&unit_next);
        err
    }

    /// Replays buffered sensorimotor transitions during sleep; returns `(mean_err_before, mean_err_after)`.
    pub fn consolidate_sleep(&mut self, passes: usize) -> (f32, f32) {
        if self.transition_buffer.is_empty() {
            return (0.0, 0.0);
        }
        let before = self.mean_buffer_error();
        let n_passes = passes.max(1);
        let len = self.transition_buffer.len();
        for _ in 0..n_passes {
            for idx in 0..len {
                let (action, fields, sensor_feat, next_z, hazard_target) = {
                    let tr = &self.transition_buffer[idx];
                    (
                        tr.action,
                        tr.fields.clone(),
                        tr.sensor_feat,
                        tr.next_z.clone(),
                        tr.hazard_target,
                    )
                };
                self.apply_gradient_step(
                    action,
                    &fields,
                    &sensor_feat,
                    &next_z,
                    hazard_target,
                    ForwardStepRates {
                        logits: 0.75,
                        bias: 0.05,
                        hazard: 0.25,
                    },
                );
            }
        }
        let after = self.mean_buffer_error();
        (before, after)
    }

    /// Evaluates mean action-conditioned `L2` error across all buffered transitions.
    pub fn mean_buffer_error(&self) -> f32 {
        if self.transition_buffer.is_empty() {
            return 0.0;
        }
        let sum: f32 = self
            .transition_buffer
            .iter()
            .map(|tr| {
                let (pred_z, _, _, _) = self.predict_raw(tr.action, &tr.fields);
                l2_distance(&pred_z, &tr.next_z)
            })
            .sum();
        sum / (self.transition_buffer.len() as f32)
    }

    pub fn record_visited(&mut self, z: &[f32]) {
        let unit = l2_normalize(z);
        if l2_norm(&unit) <= 1e-6 {
            return;
        }
        if self
            .visited_states
            .iter()
            .any(|v| cosine_similarity(v, &unit) > 0.94)
        {
            return;
        }
        if self.visited_states.len() >= 64 {
            self.visited_states.pop_front();
        }
        self.visited_states.push_back(unit);
    }

    fn max_visited_similarity(&self, z: &[f32]) -> f32 {
        self.visited_states
            .iter()
            .map(|v| cosine_similarity(v, z))
            .fold(0.0f32, f32::max)
    }

    /// Public read-only novelty similarity lookup for hierarchical rollout planners (`M25a`).
    pub fn max_visited_similarity_public(&self, z: &[f32]) -> f32 {
        self.max_visited_similarity(z)
    }

    /// Learned visual hazard prototypes for multi-step rollout risk scoring (`M25a`).
    pub fn hazard_prototypes(&self) -> &[Vec<f32>] {
        &self.hazard_prototypes
    }

    fn push_hazard_prototype(&mut self, z: &[f32]) {
        let unit = l2_normalize(z);
        if l2_norm(&unit) <= 1e-6 {
            return;
        }
        if self
            .hazard_prototypes
            .iter()
            .any(|h| cosine_similarity(h, &unit) > 0.88)
        {
            return;
        }
        if self.hazard_prototypes.len() >= 16 {
            self.hazard_prototypes.remove(0);
        }
        self.hazard_prototypes.push(unit);
    }
}

/// Active Inference sensorimotor planner scoring candidate motor primitives by Expected Free
/// Energy $G(\pi) = -\text{Pragmatic}(g) - \text{Epistemic}(\text{novelty}) + \text{Risk}$.
#[derive(Debug, Clone)]
pub struct ActiveInferenceMotorController {
    dim: usize,
    forward_model: SensorimotorForwardModel,
    goal: Option<EmbodiedGoal>,
    prev_fields: Option<[Vec<f32>; 4]>,
    prev_sensor: Option<Vec<f32>>,
    prev_action: Option<MotorPrimitive>,
    arc_sign: f32,
    recent_actions: VecDeque<MotorPrimitive>,
    action_counts: [u64; 5],
    precision_gamma: f32,
    stall_breaker: StallBreaker,
}

impl ActiveInferenceMotorController {
    pub fn new(dim: usize) -> Self {
        Self {
            dim: dim.max(1),
            forward_model: SensorimotorForwardModel::new(dim),
            goal: None,
            prev_fields: None,
            prev_sensor: None,
            prev_action: None,
            arc_sign: 1.0,
            recent_actions: VecDeque::with_capacity(8),
            action_counts: [0; 5],
            precision_gamma: 4.0,
            stall_breaker: StallBreaker::new(),
        }
    }

    pub fn forward_model(&self) -> &SensorimotorForwardModel {
        &self.forward_model
    }

    pub fn forward_model_mut(&mut self) -> &mut SensorimotorForwardModel {
        &mut self.forward_model
    }

    pub fn goal(&self) -> Option<&EmbodiedGoal> {
        self.goal.as_ref()
    }

    pub fn set_goal(&mut self, concept_id: ConceptId, label: String, embedding: Vec<f32>) {
        self.goal = Some(EmbodiedGoal {
            concept_id,
            label,
            embedding: l2_normalize(&embedding),
        });
    }

    pub fn clear_goal(&mut self) {
        self.goal = None;
    }

    /// Clears transient previous-step transition state after a teleport/reset without erasing
    /// learned forward or hazard parameters.
    pub fn reset_episode_state(&mut self) {
        self.prev_fields = None;
        self.prev_sensor = None;
        self.prev_action = None;
        self.recent_actions.clear();
        self.stall_breaker.reset();
    }

    pub fn stall_breaker(&self) -> &StallBreaker {
        &self.stall_breaker
    }

    /// Runs sleep replay consolidation on the learned forward model.
    pub fn consolidate_sleep(&mut self, passes: usize) -> (f32, f32) {
        self.forward_model.consolidate_sleep(passes)
    }

    /// Selects the next [`MotorCommand`] purely from `thought`, `rgb`, `sensor_channels`,
    /// `prev_valence`, and the optional adapted vision projection cache.
    pub fn decide(
        &mut self,
        thought: &ThoughtState,
        rgb: &RgbImageFrame,
        sensor_channels: &[f32],
        prev_valence: f32,
        adapter: Option<&HostAdapterCache>,
    ) -> Result<MotorDecision, WorkspaceError> {
        let [v_left, v_center, v_right] = extract_hemifield_embeddings(rgb, self.dim, adapter)?;
        let raw_full = extract_vision_descriptor_96(rgb);
        let z_curr = match adapter {
            Some(cache) => cache
                .project_single_fast(&raw_full)
                .or_else(|_| project_perceptual_base(&ModalityId::vision(), &raw_full, self.dim))?,
            None => project_perceptual_base(&ModalityId::vision(), &raw_full, self.dim)?,
        };
        let fields = [v_left, v_center, v_right, z_curr];

        let last_action_pred_error = match (
            self.prev_action,
            self.prev_fields.as_ref(),
            self.prev_sensor.as_ref(),
        ) {
            (Some(act), Some(pf), Some(ps)) => Some(self.forward_model.observe_transition(
                act,
                pf,
                ps,
                &fields[3],
                sensor_channels,
                prev_valence,
            )),
            _ => {
                self.forward_model.record_visited(&fields[3]);
                None
            }
        };

        let p_ruminate = policy_prob(thought, PolicyActionKind::InternalRuminate);
        let p_focus = policy_prob(thought, PolicyActionKind::FocusAssociation);
        let p_store = policy_prob(thought, PolicyActionKind::StoreEpisode);
        let is_sleeping = thought
            .telemetry
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }));

        let affect = thought.telemetry.affect;
        if affect.overload_pain > 0.25 {
            self.prev_action = None;
            let rest_g = [
                (MotorPrimitive::MoveForward, 1.0),
                (MotorPrimitive::TurnLeft, 1.0),
                (MotorPrimitive::TurnRight, 1.0),
                (MotorPrimitive::ExploreArc, 1.0),
                (MotorPrimitive::BackTurn, 1.0),
            ];
            return Ok(MotorDecision {
                command: MotorCommand {
                    epoch: thought.epoch,
                    kind: MotorActionKind::Rest,
                    target_concept: None,
                    target_label: None,
                    axes: [0.0, 0.0, 0.0],
                    intensity: 0.15,
                    reason: "affect_overload_recovery".to_string(),
                },
                chosen_primitive: MotorPrimitive::MoveForward,
                candidate_g: rest_g,
                chosen_g: 1.0,
                predicted_next_z: fields[3].clone(),
                last_action_pred_error,
            });
        }

        if is_sleeping || (thought.is_idle && p_ruminate >= 0.40) {
            self.prev_action = None;
            let rest_g = [
                (MotorPrimitive::MoveForward, 1.0),
                (MotorPrimitive::TurnLeft, 1.0),
                (MotorPrimitive::TurnRight, 1.0),
                (MotorPrimitive::ExploreArc, 1.0),
                (MotorPrimitive::BackTurn, 1.0),
            ];
            return Ok(MotorDecision {
                command: MotorCommand {
                    epoch: thought.epoch,
                    kind: MotorActionKind::Rest,
                    target_concept: None,
                    target_label: None,
                    axes: [0.0, 0.0, 0.0],
                    intensity: 0.15,
                    reason: "sleep_or_idle_inhibition".to_string(),
                },
                chosen_primitive: MotorPrimitive::MoveForward,
                candidate_g: rest_g,
                chosen_g: 1.0,
                predicted_next_z: fields[3].clone(),
                last_action_pred_error,
            });
        }

        let front_prox = sensor_channels
            .get(2..6)
            .map(|s| s.iter().copied().fold(0.0f32, f32::max))
            .unwrap_or(0.0);
        let left_prox = sensor_channels
            .get(5..8)
            .map(|s| s.iter().copied().fold(0.0f32, f32::max))
            .unwrap_or(0.0);
        let right_prox = sensor_channels
            .get(0..3)
            .map(|s| s.iter().copied().fold(0.0f32, f32::max))
            .unwrap_or(0.0);
        let bumped_l = sensor_channels.get(8).copied().unwrap_or(0.0) > 0.4;
        let bumped_r = sensor_channels.get(9).copied().unwrap_or(0.0) > 0.4;

        let goal_center_sim = self
            .goal
            .as_ref()
            .map(|g| cosine_similarity(&fields[1], &g.embedding))
            .unwrap_or(0.0);
        let goal_curr_sim = self
            .goal
            .as_ref()
            .map(|g| cosine_similarity(&fields[3], &g.embedding))
            .unwrap_or(0.0);
        let max_goal_field_sim = self
            .goal
            .as_ref()
            .map(|g| {
                fields
                    .iter()
                    .map(|f| cosine_similarity(f, &g.embedding))
                    .fold(0.0f32, f32::max)
            })
            .unwrap_or(0.0);

        let goal_centered_safe = self.goal.is_some()
            && goal_center_sim.max(goal_curr_sim) > 0.56
            && self
                .forward_model
                .hazard_prototypes
                .iter()
                .map(|h| cosine_similarity(&fields[1], h))
                .fold(0.0f32, f32::max)
                < 0.62;

        let epist_drive = 0.65 + 0.55 * (p_store + p_focus);
        let last_turn = self
            .recent_actions
            .iter()
            .rev()
            .copied()
            .find(|a| matches!(a, MotorPrimitive::TurnLeft | MotorPrimitive::TurnRight));
        let consecutive_back = self
            .recent_actions
            .iter()
            .rev()
            .take_while(|&&a| a == MotorPrimitive::BackTurn)
            .count();

        let mut g_scores = [(MotorPrimitive::MoveForward, 0.0f32); 5];
        let mut pred_candidates: Vec<(MotorPrimitive, Vec<f32>)> = Vec::with_capacity(5);

        for (i, &prim) in MotorPrimitive::ALL.iter().enumerate() {
            let (pred_z, p_haz) =
                self.forward_model
                    .predict_next(prim, &fields, sensor_channels);

            let pragmatic = if let Some(ref g) = self.goal {
                let g_sim = cosine_similarity(&pred_z, &g.embedding);
                let approach_bonus = if prim == MotorPrimitive::MoveForward && goal_centered_safe {
                    0.35
                } else {
                    0.0
                };
                3.4 * g_sim + approach_bonus
            } else {
                0.0
            };

            let novelty = (1.0 - self.forward_model.max_visited_similarity(&pred_z)).clamp(0.0, 1.0);
            let mut epistemic = epist_drive * novelty;
            if self.goal.is_some() && max_goal_field_sim < 0.54 {
                if matches!(prim, MotorPrimitive::TurnLeft | MotorPrimitive::TurnRight) {
                    epistemic += 0.48;
                } else if prim == MotorPrimitive::ExploreArc && front_prox < 0.72 {
                    epistemic += 0.35;
                }
            } else if self.goal.is_none() {
                if !matches!(prim, MotorPrimitive::BackTurn) {
                    let c = self.action_counts[prim.index()] as f32;
                    epistemic += 0.85 / (1.0 + 0.50 * c);
                }
                if prim == MotorPrimitive::ExploreArc && front_prox < 0.76 {
                    epistemic += 0.10;
                }
            }

            let mut risk = 2.1 * p_haz;
            if affect.pain > 0.20 {
                match prim {
                    MotorPrimitive::MoveForward => risk += 1.5 * affect.pain * front_prox,
                    MotorPrimitive::ExploreArc => risk += 0.9 * affect.pain * front_prox,
                    MotorPrimitive::BackTurn => risk -= 0.35 * affect.pain.min(1.0),
                    MotorPrimitive::TurnLeft | MotorPrimitive::TurnRight => {}
                }
            }
            let obstacle_ahead = (front_prox > 0.80 && !goal_centered_safe) || bumped_l || bumped_r;
            if obstacle_ahead {
                match prim {
                    MotorPrimitive::MoveForward => risk += 3.2,
                    MotorPrimitive::ExploreArc => risk += 2.2,
                    MotorPrimitive::BackTurn => risk -= 0.45,
                    MotorPrimitive::TurnLeft => {
                        if left_prox > right_prox + 0.05 || bumped_l {
                            risk += 0.65;
                        }
                    }
                    MotorPrimitive::TurnRight => {
                        if right_prox > left_prox + 0.05 || bumped_r {
                            risk += 0.65;
                        }
                    }
                }
            }

            if self.goal.is_some() && max_goal_field_sim < 0.54 {
                if let Some(lt) = last_turn {
                    if (lt == MotorPrimitive::TurnLeft && prim == MotorPrimitive::TurnRight)
                        || (lt == MotorPrimitive::TurnRight && prim == MotorPrimitive::TurnLeft)
                    {
                        risk += 0.85;
                    }
                }
            } else if self.goal.is_none() {
                if let Some(pa) = self.prev_action {
                    if (pa == MotorPrimitive::TurnLeft && prim == MotorPrimitive::TurnRight)
                        || (pa == MotorPrimitive::TurnRight && prim == MotorPrimitive::TurnLeft)
                    {
                        risk += 0.85;
                    }
                }
            }
            if prim == MotorPrimitive::BackTurn && !obstacle_ahead {
                risk += 0.85 + 0.30 * (consecutive_back as f32);
            }

            let g_val = -pragmatic - epistemic + risk;
            g_scores[i] = (prim, g_val);
            pred_candidates.push((prim, pred_z));
        }

        let (best_idx, (chosen_primitive, chosen_g)) = g_scores
            .iter()
            .copied()
            .enumerate()
            .min_by(|a, b| a.1.1.total_cmp(&b.1.1))
            .unwrap_or((0, g_scores[0]));

        let mut probs = [0.0f32; 5];
        let min_g = g_scores.iter().map(|(_, g)| *g).fold(f32::INFINITY, f32::min);
        let mut p_sum = 0.0f32;
        for (idx, (_, g)) in g_scores.iter().enumerate() {
            let e = (-self.precision_gamma * (*g - min_g)).clamp(-20.0, 20.0).exp();
            probs[idx] = e;
            p_sum += e;
        }
        let intensity = if p_sum > 1e-6 {
            (0.45 + 0.55 * (probs[best_idx] / p_sum)).clamp(0.35, 1.0)
        } else {
            0.5
        };

        let arc_sign = self.arc_sign;
        if chosen_primitive == MotorPrimitive::ExploreArc
            && self
                .recent_actions
                .iter()
                .rev()
                .take(4)
                .filter(|&&a| a == MotorPrimitive::ExploreArc)
                .count()
                >= 4
        {
            self.arc_sign = -self.arc_sign;
        }
        if self.recent_actions.len() >= 8 {
            self.recent_actions.pop_front();
        }
        self.recent_actions.push_back(chosen_primitive);
        self.action_counts[chosen_primitive.index()] =
            self.action_counts[chosen_primitive.index()].saturating_add(1);

        let predicted_next_z = pred_candidates
            .into_iter()
            .find(|(p, _)| *p == chosen_primitive)
            .map(|(_, z)| z)
            .unwrap_or_else(|| fields[3].clone());

        self.prev_fields = Some(fields);
        self.prev_sensor = Some(sensor_channels.to_vec());
        self.prev_action = Some(chosen_primitive);

        let (target_concept, target_label) = match &self.goal {
            Some(g) => (Some(g.concept_id), Some(g.label.clone())),
            None => (
                thought.telemetry.active_concepts.first().map(|(c, _, _)| *c),
                thought
                    .telemetry
                    .active_concepts
                    .first()
                    .map(|(_, l, _)| l.clone()),
            ),
        };

        let command = MotorCommand {
            epoch: thought.epoch,
            kind: chosen_primitive.action_kind(),
            target_concept,
            target_label,
            axes: chosen_primitive.axes(arc_sign),
            intensity,
            reason: format!(
                "active_inference({}, G={chosen_g:.2})",
                chosen_primitive.label()
            ),
        };

        Ok(MotorDecision {
            command,
            chosen_primitive,
            candidate_g: g_scores,
            chosen_g,
            predicted_next_z,
            last_action_pred_error,
        })
    }

    /// Selects the next [`MotorCommand`] via hierarchical $H > 1$ multi-step beam rollouts
    /// scored by Core v2's asymmetric quasimetric `progress_head` ([`HostProgressHeadCache`]),
    /// graph-grounded [`AssociativeMemory`] sub-goals, and [`StallBreaker`] detour escape (`M25a`).
    #[allow(clippy::too_many_arguments)]
    pub fn decide_hierarchical(
        &mut self,
        thought: &ThoughtState,
        rgb: &RgbImageFrame,
        sensor_channels: &[f32],
        prev_valence: f32,
        adapter: Option<&HostAdapterCache>,
        progress_cache: Option<&HostProgressHeadCache>,
        memory: Option<&AssociativeMemory>,
        planner_cfg: &PlannerConfig,
    ) -> Result<(MotorDecision, HorizonPlan), WorkspaceError> {
        let [v_left, v_center, v_right] = extract_hemifield_embeddings(rgb, self.dim, adapter)?;
        let raw_full = extract_vision_descriptor_96(rgb);
        let z_curr = match adapter {
            Some(cache) => cache
                .project_single_fast(&raw_full)
                .or_else(|_| project_perceptual_base(&ModalityId::vision(), &raw_full, self.dim))?,
            None => project_perceptual_base(&ModalityId::vision(), &raw_full, self.dim)?,
        };
        let fields = [v_left, v_center, v_right, z_curr];

        let last_action_pred_error = match (
            self.prev_action,
            self.prev_fields.as_ref(),
            self.prev_sensor.as_ref(),
        ) {
            (Some(act), Some(pf), Some(ps)) => Some(self.forward_model.observe_transition(
                act,
                pf,
                ps,
                &fields[3],
                sensor_channels,
                prev_valence,
            )),
            _ => {
                self.forward_model.record_visited(&fields[3]);
                None
            }
        };

        let p_ruminate = policy_prob(thought, PolicyActionKind::InternalRuminate);
        let p_focus = policy_prob(thought, PolicyActionKind::FocusAssociation);
        let p_store = policy_prob(thought, PolicyActionKind::StoreEpisode);
        let is_sleeping = thought
            .telemetry
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }));

        let affect = thought.telemetry.affect;
        if affect.overload_pain > 0.25 {
            self.prev_action = None;
            let rest_g = [
                (MotorPrimitive::MoveForward, 1.0),
                (MotorPrimitive::TurnLeft, 1.0),
                (MotorPrimitive::TurnRight, 1.0),
                (MotorPrimitive::ExploreArc, 1.0),
                (MotorPrimitive::BackTurn, 1.0),
            ];
            let dec = MotorDecision {
                command: MotorCommand {
                    epoch: thought.epoch,
                    kind: MotorActionKind::Rest,
                    target_concept: None,
                    target_label: None,
                    axes: [0.0, 0.0, 0.0],
                    intensity: 0.15,
                    reason: "affect_overload_recovery".to_string(),
                },
                chosen_primitive: MotorPrimitive::MoveForward,
                candidate_g: rest_g,
                chosen_g: 1.0,
                predicted_next_z: fields[3].clone(),
                last_action_pred_error,
            };
            let plan = HorizonPlan {
                chosen_primitive: MotorPrimitive::MoveForward,
                action_sequence: vec![MotorPrimitive::MoveForward; planner_cfg.horizon.clamp(1, 5)],
                horizon: planner_cfg.horizon.clamp(1, 5),
                expected_g: 1.0,
                directed_cost_to_go: 0.0,
                active_subgoal: None,
                stall_triggered: false,
                stall_reason: None,
                plan_ms: 0.0,
            };
            return Ok((dec, plan));
        }

        if is_sleeping || (thought.is_idle && p_ruminate >= 0.40) {
            self.prev_action = None;
            let rest_g = [
                (MotorPrimitive::MoveForward, 1.0),
                (MotorPrimitive::TurnLeft, 1.0),
                (MotorPrimitive::TurnRight, 1.0),
                (MotorPrimitive::ExploreArc, 1.0),
                (MotorPrimitive::BackTurn, 1.0),
            ];
            let dec = MotorDecision {
                command: MotorCommand {
                    epoch: thought.epoch,
                    kind: MotorActionKind::Rest,
                    target_concept: None,
                    target_label: None,
                    axes: [0.0, 0.0, 0.0],
                    intensity: 0.15,
                    reason: "sleep_or_idle_inhibition".to_string(),
                },
                chosen_primitive: MotorPrimitive::MoveForward,
                candidate_g: rest_g,
                chosen_g: 1.0,
                predicted_next_z: fields[3].clone(),
                last_action_pred_error,
            };
            let plan = HorizonPlan {
                chosen_primitive: MotorPrimitive::MoveForward,
                action_sequence: vec![MotorPrimitive::MoveForward; planner_cfg.horizon.clamp(1, 5)],
                horizon: planner_cfg.horizon.clamp(1, 5),
                expected_g: 1.0,
                directed_cost_to_go: 0.0,
                active_subgoal: None,
                stall_triggered: false,
                stall_reason: None,
                plan_ms: 0.0,
            };
            return Ok((dec, plan));
        }

        let left_prox = sensor_channels
            .get(5..8)
            .map(|s| s.iter().copied().fold(0.0f32, f32::max))
            .unwrap_or(0.0);
        let right_prox = sensor_channels
            .get(0..3)
            .map(|s| s.iter().copied().fold(0.0f32, f32::max))
            .unwrap_or(0.0);
        let bumped = sensor_channels.get(8).copied().unwrap_or(0.0) > 0.4
            || sensor_channels.get(9).copied().unwrap_or(0.0) > 0.4;

        let goal_sim = self
            .goal
            .as_ref()
            .map(|g| cosine_similarity(&fields[3], &g.embedding))
            .unwrap_or(0.0);
        let goal_cost = self
            .goal
            .as_ref()
            .map(|g| match progress_cache {
                Some(pc) if fields[3].len() == pc.in_dim() && g.embedding.len() == pc.in_dim() => {
                    pc.quasimetric_distance(&fields[3], &g.embedding)
                }
                _ => (1.0 - goal_sim).max(0.0),
            })
            .unwrap_or(0.0);

        let stall_status = self.stall_breaker.observe(
            goal_sim,
            goal_cost,
            last_action_pred_error.unwrap_or(0.0),
            thought.telemetry.elapsed_dt_secs.max(0.1),
            left_prox,
            right_prox,
            bumped,
            planner_cfg,
        );

        let active_subgoal = if let (Some(mem), Some(goal)) = (memory, self.goal.as_ref()) {
            let cur_ids: Vec<ConceptId> = thought
                .telemetry
                .active_concepts
                .iter()
                .map(|(cid, _, _)| *cid)
                .collect();
            let cands = propose_graph_subgoals(
                mem,
                &cur_ids,
                &fields[3],
                Some(goal.concept_id),
                &goal.embedding,
                progress_cache,
                3,
            );
            // Promote a graph waypoint when stalled or when goal is not directly visible ahead.
            if stall_status.detour_active || goal_sim < 0.42 {
                cands.into_iter().next()
            } else {
                None
            }
        } else {
            None
        };

        if stall_status.stalled {
            self.arc_sign = stall_status.detour_turn_sign;
        }
        let epist_drive = 0.65 + 0.55 * (p_store + p_focus);
        let plan = crate::planner::plan_motor_horizon_with_affect(
            &self.forward_model,
            &fields,
            sensor_channels,
            self.goal.as_ref().map(|g| g.embedding.as_slice()),
            active_subgoal,
            progress_cache,
            &stall_status,
            self.prev_action,
            epist_drive,
            self.arc_sign,
            planner_cfg,
            Some(&thought.telemetry.affect),
        );

        let chosen_primitive = plan.chosen_primitive;
        let (predicted_next_z, _) =
            self.forward_model
                .predict_next(chosen_primitive, &fields, sensor_channels);

        let mut g_scores = [(MotorPrimitive::MoveForward, 0.0f32); 5];
        for (i, prim) in MotorPrimitive::ALL.iter().copied().enumerate() {
            g_scores[i] = (
                prim,
                if prim == chosen_primitive {
                    plan.expected_g
                } else {
                    plan.expected_g + 0.5
                },
            );
        }

        let arc_sign = if stall_status.detour_active {
            -stall_status.detour_turn_sign
        } else {
            self.arc_sign
        };
        if self.recent_actions.len() >= 8 {
            self.recent_actions.pop_front();
        }
        self.recent_actions.push_back(chosen_primitive);
        self.action_counts[chosen_primitive.index()] =
            self.action_counts[chosen_primitive.index()].saturating_add(1);
        self.prev_fields = Some(fields);
        self.prev_sensor = Some(sensor_channels.to_vec());
        self.prev_action = Some(chosen_primitive);

        let (target_concept, target_label) = match &self.goal {
            Some(g) => (Some(g.concept_id), Some(g.label.clone())),
            None => (None, None),
        };
        let stall_tag = if plan.stall_triggered {
            " [STALL-ESCAPE]"
        } else if stall_status.detour_active {
            " [DETOUR]"
        } else {
            ""
        };
        let sg_tag = plan
            .active_subgoal
            .as_ref()
            .map(|s| format!(" sg={}", s.label))
            .unwrap_or_default();

        let command = MotorCommand {
            epoch: thought.epoch,
            kind: chosen_primitive.action_kind(),
            target_concept,
            target_label,
            axes: chosen_primitive.axes(arc_sign),
            intensity: 0.78,
            reason: format!(
                "hierarchical_H{}({}, G={:.2}, d={:.2}{sg_tag}{stall_tag})",
                plan.horizon,
                chosen_primitive.label(),
                plan.expected_g,
                plan.directed_cost_to_go
            ),
        };
        let dec = MotorDecision {
            command,
            chosen_primitive,
            candidate_g: g_scores,
            chosen_g: plan.expected_g,
            predicted_next_z,
            last_action_pred_error,
        };
        Ok((dec, plan))
    }
}

fn policy_prob(thought: &ThoughtState, kind: PolicyActionKind) -> f32 {
    thought
        .telemetry
        .policy_probs
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, p)| *p)
        .unwrap_or(0.0)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-16.0, 16.0)).exp())
}

fn softmax4(logits: &[f32; 4]) -> [f32; 4] {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps = [0.0f32; 4];
    let mut sum = 0.0f32;
    for (dst, &l) in exps.iter_mut().zip(logits.iter()) {
        let e = (l - max_l).exp();
        *dst = e;
        sum += e;
    }
    if sum > 1e-6 {
        for v in &mut exps {
            *v /= sum;
        }
    } else {
        return [0.25; 4];
    }
    exps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CognitiveEngine;
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use crate::policy::{ActiveInferencePolicy, PolicyConfig};
    use crate::rim::{RimConfig, RimSpecialistBank};
    use burn::prelude::*;
    use neuroaxis_core::LanguageTag;
    use neuroaxis_memory::{AssociativeMemory, SleepConfig};

    fn make_thought(epoch: u64, is_idle: bool) -> ThoughtState {
        ThoughtState {
            epoch,
            elapsed_ms: epoch * 100,
            step_latency_ms: 2.0,
            preferred_lang: LanguageTag::en(),
            is_idle,
            idle_streak: if is_idle { 4 } else { 0 },
            sleep_cycles: 0,
            telemetry: neuroaxis_core::EpochTelemetry {
                epoch,
                input_summary: "MultiFrame".to_string(),
                active_concepts: Vec::new(),
                recalled_associations: Vec::new(),
                workspace_energy: 1.0,
                slot_energies: vec![0.25; 4],
                prediction_surprise: 0.4,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (PolicyActionKind::FocusAssociation, 0.45),
                    (PolicyActionKind::StoreEpisode, 0.35),
                    (PolicyActionKind::EmitConceptualResponse, 0.10),
                    (
                        PolicyActionKind::InternalRuminate,
                        if is_idle { 0.70 } else { 0.10 },
                    ),
                ],
                free_energy: 0.3,
                epistemic_dispersion: 0.0,
                aleatoric_spread: 0.0,
                elapsed_dt_secs: 0.0,
                subjective_time_density: 0.0,
                timestamp_unix_secs: 0,
                router_gates: Vec::new(),
                is_inner_voice: false,
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
                thought_ir: None,
                turn_speech_plan: None,
                contrast_correction: None,
                actions: if is_idle {
                    vec![CognitiveAction::InternalRuminate]
                } else {
                    Vec::new()
                },
            },
            context_state: vec![0.0; 256],
            memory_stats: neuroaxis_core::RuntimeMemoryStats {
                concept_count: 10,
                nameless_count: 2,
                ..Default::default()
            },
        }
    }

    #[test]
    fn egocentric_vision_separates_world_objects_and_mints_nameless_concepts() {
        let mut world = SimWorld2D::default_arena();
        let mut mem = AssociativeMemory::new(256);
        let pipe = VisionFileOrFramePipeline::new();

        let mut embeddings = Vec::new();
        let mut assigned_ids = Vec::new();
        let objects = world.objects().to_vec();
        for obj in &objects {
            let view_x = (obj.x - 2.4 * 0.85).clamp(1.0, 11.0);
            let view_y = (obj.y - 2.4 * 0.52).clamp(1.0, 11.0);
            let heading = (obj.y - view_y).atan2(obj.x - view_x);
            world.reset_pose(view_x, view_y, heading);

            let rgb = world.render_egocentric_rgb().expect("render object view");
            let frame = pipe.encode_rgb_frame(&rgb, 256).expect("encode rgb frame");
            let (cid, _sim, induced) = mem
                .match_or_induce_perceptual_concept(
                    ModalityId::vision(),
                    &frame.embedding,
                    0.58,
                    &[],
                    obj.id as u64,
                )
                .expect("induce nameless concept");
            assert!(
                induced,
                "object {} ({}) unexpectedly matched prior concept instead of minting nameless node",
                obj.id, obj.ui_label
            );
            assigned_ids.push(cid);
            embeddings.push(frame.embedding);

            // Slight +/- 7 deg viewpoint shift should stay high-similarity (> 0.65)
            world.reset_pose(view_x, view_y, heading + 0.12);
            let shifted_rgb = world.render_egocentric_rgb().expect("shifted view");
            let shifted_frame = pipe.encode_rgb_frame(&shifted_rgb, 256).expect("shifted frame");
            let same_cos = cosine_similarity(embeddings.last().expect("emb"), &shifted_frame.embedding);
            assert!(
                same_cos > 0.65,
                "expected +/-7deg viewpoint stability > 0.65 for {}, got {same_cos:.3}",
                obj.ui_label
            );
        }

        for i in 0..embeddings.len() {
            for j in (i + 1)..embeddings.len() {
                let cos = cosine_similarity(&embeddings[i], &embeddings[j]);
                assert!(
                    cos < 0.58,
                    "inter-object cosine ({}, {}) = {cos:.3} exceeded match threshold",
                    objects[i].ui_label,
                    objects[j].ui_label
                );
            }
        }
        assert_eq!(assigned_ids.len(), 4);
    }

    #[test]
    fn forward_model_learns_visuomotor_routing_online() {
        let mut world = SimWorld2D::default_arena();
        let mut fm = SensorimotorForwardModel::new(256);
        let pipe = VisionFileOrFramePipeline::new();

        // Sweep near objects with explicit MoveForward / TurnLeft / TurnRight transitions so all
        // primitives observe diverse optical flow across left/center/right hemifields.
        let targets = [
            (7.4, 7.6, 0.55),
            (4.4, 7.8, 2.55),
            (4.5, 4.3, 3.85),
            (6.8, 5.4, -0.55),
        ];
        let schedule = [
            MotorPrimitive::TurnLeft,
            MotorPrimitive::TurnRight,
            MotorPrimitive::MoveForward,
            MotorPrimitive::TurnRight,
            MotorPrimitive::TurnLeft,
            MotorPrimitive::MoveForward,
            MotorPrimitive::TurnLeft,
            MotorPrimitive::MoveForward,
            MotorPrimitive::TurnRight,
        ];

        for (block_idx, &(tx, ty, th)) in targets.iter().enumerate() {
            world.reset_pose(tx, ty, th);
            for (step_idx, &prim) in schedule.iter().enumerate() {
                let rgb = world.render_egocentric_rgb().expect("rgb");
                let sens = world.sample_sensor_channels();
                let [vl, vc, vr] = extract_hemifield_embeddings(&rgb, 256, None).expect("fields");
                let frame = pipe.encode_rgb_frame(&rgb, 256).expect("full");
                let fields = [vl, vc, vr, frame.embedding];

                let cmd = MotorCommand {
                    epoch: (block_idx * 16 + step_idx) as u64,
                    kind: prim.action_kind(),
                    target_concept: None,
                    target_label: None,
                    axes: prim.axes(1.0),
                    intensity: 0.8,
                    reason: "calibration".to_string(),
                };
                let outcome = world.apply_motor_command(&cmd);

                let next_rgb = world.render_egocentric_rgb().expect("next rgb");
                let next_sens = world.sample_sensor_channels();
                let next_frame = pipe.encode_rgb_frame(&next_rgb, 256).expect("next full");

                fm.observe_transition(
                    prim,
                    &fields,
                    &sens,
                    &next_frame.embedding,
                    &next_sens,
                    outcome.valence,
                );
            }
        }

        let (err_before, err_after) = fm.consolidate_sleep(14);
        assert!(
            err_after <= err_before + 1e-4,
            "expected sleep consolidation not to worsen error (before={err_before:.4}, after={err_after:.4})"
        );
        let w_left = fm.routing_weights(MotorPrimitive::TurnLeft);
        let w_right = fm.routing_weights(MotorPrimitive::TurnRight);
        let w_fwd = fm.routing_weights(MotorPrimitive::MoveForward);
        assert!(
            w_left[0] > w_left[2],
            "TurnLeft should route more strongly from left field than right: {w_left:?}"
        );
        assert!(
            w_right[2] > w_right[0],
            "TurnRight should route more strongly from right field than left: {w_right:?}"
        );
        assert!(
            w_fwd[1].max(w_fwd[3]) >= w_fwd[0] && w_fwd[1].max(w_fwd[3]) >= w_fwd[2],
            "MoveForward should rely on center/current view more than peripheral fields: {w_fwd:?}"
        );
    }

    #[test]
    fn active_inference_minimizes_g_and_reaches_learned_goal() {
        let device = Device::flex();
        device.seed(42);
        let ws_cfg = WorkspaceConfig {
            dim: 256,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&ws_cfg, &device);
        let mem = AssociativeMemory::new(256);
        let mut engine = CognitiveEngine::new(model, mem, ws_cfg, device.clone())
            .with_rim_bank(RimSpecialistBank::new(&RimConfig::for_dim(256), &device))
            .with_policy(ActiveInferencePolicy::new(&PolicyConfig::for_dim(256), &device))
            .with_sleep_config(SleepConfig {
                idle_trigger_streak: 4,
                ..Default::default()
            });

        let mut world = SimWorld2D::default_arena();
        let mut controller = ActiveInferenceMotorController::new(256);

        // Phase 1: Explore & sweep objects so forward model learns visuomotor flow + hazard
        let sweep = [
            (7.4, 7.6, 0.55, MotorPrimitive::TurnLeft),
            (7.4, 7.6, 0.55, MotorPrimitive::TurnRight),
            (7.4, 7.6, 0.55, MotorPrimitive::MoveForward),
            (4.4, 7.8, 2.55, MotorPrimitive::TurnLeft),
            (4.4, 7.8, 2.55, MotorPrimitive::TurnRight),
            (4.4, 7.8, 2.55, MotorPrimitive::MoveForward),
        ];
        for (idx, &(x, y, h, prim)) in sweep.iter().enumerate() {
            world.reset_pose(x, y, h);
            let obs = world.build_sensory_input(256).expect("obs");
            let _ = engine.step(obs.sensory_input).expect("step");
            let [vl, vc, vr] = extract_hemifield_embeddings(&obs.rgb_frame, 256, None).expect("hf");
            let raw = extract_vision_descriptor_96(&obs.rgb_frame);
            let zc = project_perceptual_base(&ModalityId::vision(), &raw, 256).expect("zc");
            let fields = [vl, vc, vr, zc];
            let cmd = MotorCommand {
                epoch: idx as u64,
                kind: prim.action_kind(),
                target_concept: None,
                target_label: None,
                axes: prim.axes(1.0),
                intensity: 0.8,
                reason: "train".to_string(),
            };
            let out = world.apply_motor_command(&cmd);
            let next_rgb = world.render_egocentric_rgb().expect("next");
            let next_raw = extract_vision_descriptor_96(&next_rgb);
            let next_z = project_perceptual_base(&ModalityId::vision(), &next_raw, 256).expect("nz");
            let next_s = world.sample_sensor_channels();
            controller.forward_model_mut().observe_transition(
                prim,
                &fields,
                &obs.sensor_channels,
                &next_z,
                &next_s,
                out.valence,
            );
        }
        controller.consolidate_sleep(10);

        // Learn Amber Beacon's visual prototype cleanly via egocentric inspection
        world.reset_pose(7.8, 7.6, (8.8f32 - 7.6).atan2(9.6 - 7.8));
        let beacon_obs = world.build_sensory_input(256).expect("beacon obs");
        let beacon_tel = engine.step(beacon_obs.sensory_input).expect("beacon step");
        let beacon_cid = beacon_tel
            .active_concepts
            .first()
            .map(|(cid, _, _)| *cid)
            .expect("beacon active concept");
        let beacon_proto = engine
            .memory()
            .modality_prototype(beacon_cid, &ModalityId::vision())
            .expect("beacon prototype")
            .to_vec();
        controller.set_goal(beacon_cid, "beacon".to_string(), beacon_proto);

        // Phase 2: Reset facing AWAY from Amber Beacon (near center-west), close loop under G(pi)
        world.reset_pose(4.8, 6.2, PI);
        controller.reset_episode_state();
        let initial_dist = world.distance_to_object(1).expect("beacon exists");
        let mut min_dist = initial_dist;
        let mut hit_hazard = false;

        for step_idx in 0..55u64 {
            let obs = world.build_sensory_input(256).expect("obs");
            let tel = engine.step(obs.sensory_input).expect("engine step");
            let thought = make_thought(tel.epoch, false);
            let thought = ThoughtState {
                telemetry: tel,
                ..thought
            };
            let decision = controller
                .decide(
                    &thought,
                    &obs.rgb_frame,
                    &obs.sensor_channels,
                    obs.valence,
                    None,
                )
                .expect("decide");
            let outcome = world.apply_motor_command(&decision.command);
            engine.record_motor_command(&decision.command);
            if outcome.bumped_object == Some(4) {
                hit_hazard = true;
            }
            let d = world.distance_to_object(1).expect("dist");
            min_dist = min_dist.min(d);
            if d < 1.35 || outcome.bumped_object == Some(1) {
                break;
            }
            if step_idx == 54 {
                break;
            }
        }

        assert!(
            min_dist < 1.35,
            "Active Inference failed to reach Amber Beacon goal (initial={initial_dist:.2}, min_dist={min_dist:.2})"
        );
        assert!(!hit_hazard, "agent collided with Crimson Hazard on the way to goal");
    }

    #[test]
    fn embodied_controller_backs_off_on_affect_overload_pain() {
        let mut world = SimWorld2D::default_arena();
        let mut controller = ActiveInferenceMotorController::new(256);
        let obs = world.build_sensory_input(256).expect("obs");
        let mut thought = make_thought(1, false);
        thought.telemetry.affect.overload_pain = 0.65;
        thought.telemetry.affect.pain = 0.65;
        thought.telemetry.affect.valence = -0.55;

        let dec = controller
            .decide(&thought, &obs.rgb_frame, &obs.sensor_channels, -0.55, None)
            .expect("decide under overload");
        assert_eq!(dec.command.kind, MotorActionKind::Rest);
        assert_eq!(dec.command.reason, "affect_overload_recovery");
    }

    #[test]
    fn m83_learning_progress_beats_random_exploration_coverage() {
        let cfg = LearningProgressConfig::default();
        let steps = 240usize;
        let rand_m = run_sim_exploration_episode(
            ExplorationPolicyMode::Random,
            steps,
            None,
            &cfg,
            42,
        );
        let lp_m = run_sim_exploration_episode(
            ExplorationPolicyMode::LearningProgress,
            steps,
            None,
            &cfg,
            42,
        );
        assert!(
            lp_m.unique_cells_visited > rand_m.unique_cells_visited,
            "LP exploration must beat random coverage at equal steps ({steps}): lp={} vs random={}",
            lp_m.unique_cells_visited,
            rand_m.unique_cells_visited
        );
        assert!(lp_m.mean_empowerment.is_finite() && lp_m.mean_empowerment >= 0.0);
        assert!(lp_m.noisy_tv_steps == 0 && rand_m.noisy_tv_steps == 0);
    }

    #[test]
    fn m83_learning_progress_immune_to_noisy_tv_trap() {
        let cfg = LearningProgressConfig::default();
        let steps = 240usize;
        // Synthetic Noisy-TV zone directly ahead of default_arena() start (6.0, 6.0, h=-1.55).
        let noisy_tv_bounds = Some((5.0_f32, 7.0_f32, 4.0_f32, 5.8_f32));
        let surp_m = run_sim_exploration_episode(
            ExplorationPolicyMode::RawSurprise,
            steps,
            noisy_tv_bounds,
            &cfg,
            7,
        );
        let lp_m = run_sim_exploration_episode(
            ExplorationPolicyMode::LearningProgress,
            steps,
            noisy_tv_bounds,
            &cfg,
            7,
        );
        assert!(
            lp_m.noisy_tv_steps < surp_m.noisy_tv_steps,
            "LP must spend fewer steps in Noisy-TV trap than RawSurprise: lp={} vs raw_surprise={}",
            lp_m.noisy_tv_steps,
            surp_m.noisy_tv_steps
        );
        assert!(
            lp_m.unique_cells_visited >= surp_m.unique_cells_visited,
            "LP coverage ({}) should match or beat RawSurprise ({}) under Noisy-TV",
            lp_m.unique_cells_visited,
            surp_m.unique_cells_visited
        );
    }
}

/// Exploration policy mode for controlled `M83` `SimWorld2D` A/B benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExplorationPolicyMode {
    /// Uniform pseudo-random baseline over `MotorPrimitive::ALL`.
    Random,
    /// Raw prediction-surprise curiosity (`R-029`, `R-194` — susceptible to Noisy-TV trap).
    RawSurprise,
    /// Learning-Progress + Empowerment intrinsic drive (`M83`, `R-027`, `R-028`, `R-193`, `R-218`).
    LearningProgress,
}

/// Hyperparameters for [`LearningProgressExplorer`] (`M83`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LearningProgressConfig {
    /// Spatial cell discretization size in arena meters.
    pub cell_size: f32,
    /// Fast EMA smoothing rate for region prediction error.
    pub alpha_fast: f32,
    /// Slow EMA smoothing rate for region prediction error.
    pub alpha_slow: f32,
    /// Optimistic initial LP prior for completely unvisited cells.
    pub unvisited_prior: f32,
    /// Decaying novelty bonus (`novelty_scale / (1 + visits)`).
    pub novelty_scale: f32,
    /// Weight on local action-controllability empowerment proxy (`R-028`).
    pub w_empowerment: f32,
    /// Penalty applied to predicted wall collisions.
    pub wall_penalty: f32,
    /// Per-visit saturation penalty discouraging looping in mastered or noisy cells.
    pub visit_penalty: f32,
}

impl Default for LearningProgressConfig {
    fn default() -> Self {
        Self {
            cell_size: 1.0,
            alpha_fast: 0.35,
            alpha_slow: 0.08,
            unvisited_prior: 0.45,
            novelty_scale: 0.08,
            w_empowerment: 0.15,
            wall_penalty: 0.90,
            visit_penalty: 0.04,
        }
    }
}

/// Summary metrics emitted by [`run_sim_exploration_episode`] (`M83`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LearningProgressMetrics {
    pub steps: usize,
    pub unique_cells_visited: usize,
    pub noisy_tv_steps: usize,
    pub wall_collisions: usize,
    pub mean_empowerment: f32,
    pub final_mean_lp: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct RegionProgressTracker {
    err_fast: f32,
    err_slow: f32,
    visits: u32,
}

/// CPU-only, simulation-only Learning-Progress + Empowerment explorer (`M83`, `R-027`, `R-028`,
/// `R-193`, `R-218`). Immune to the Noisy-TV trap (`R-029`, `R-194`): cells with persistent high
/// unpredictable error converge to `err_fast ≈ err_slow`, collapsing learning progress to `0`.
#[derive(Debug, Clone)]
pub struct LearningProgressExplorer {
    config: LearningProgressConfig,
    regions: std::collections::HashMap<(i32, i32), RegionProgressTracker>,
}

impl LearningProgressExplorer {
    pub fn new(config: LearningProgressConfig) -> Self {
        Self {
            config,
            regions: std::collections::HashMap::new(),
        }
    }

    pub fn config(&self) -> &LearningProgressConfig {
        &self.config
    }

    pub fn unique_cells_visited(&self) -> usize {
        self.regions.len()
    }

    pub fn cell_for(&self, x: f32, y: f32) -> (i32, i32) {
        let cs = self.config.cell_size.max(0.25);
        ((x / cs).floor() as i32, (y / cs).floor() as i32)
    }

    /// Updates fast/slow error EMAs and visit count for `cell` after observing `prediction_error`.
    pub fn observe_transition(&mut self, cell: (i32, i32), prediction_error: f32) {
        let err = if prediction_error.is_finite() {
            prediction_error.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let entry = self.regions.entry(cell).or_default();
        if entry.visits == 0 {
            entry.err_fast = err;
            entry.err_slow = err;
        } else {
            entry.err_fast += self.config.alpha_fast * (err - entry.err_fast);
            entry.err_slow += self.config.alpha_slow * (err - entry.err_slow);
        }
        entry.visits = entry.visits.saturating_add(1);
    }

    /// Learning-progress score for `cell`: optimistic for unvisited cells, decays to `~0` for both
    /// mastered (`err ≈ 0`) and unpredictable Noisy-TV (`err_fast ≈ err_slow ≈ high`) cells.
    pub fn learning_progress(&self, cell: (i32, i32)) -> f32 {
        let Some(entry) = self.regions.get(&cell) else {
            return self.config.unvisited_prior;
        };
        let lp = (entry.err_slow - entry.err_fast).max(0.0);
        let novelty = self.config.novelty_scale / (1.0 + entry.visits as f32);
        lp + novelty
    }

    /// Mean raw error proxy for `cell` (used strictly for the `RawSurprise` counterpoint arm).
    pub fn raw_surprise(&self, cell: (i32, i32)) -> f32 {
        let Some(entry) = self.regions.get(&cell) else {
            return 0.35;
        };
        entry.err_fast
    }

    /// Local action-controllability empowerment proxy (`R-028`): mean pairwise cosine distance
    /// between predicted next latents across moving primitives.
    pub fn empowerment_score(
        forward_model: &SensorimotorForwardModel,
        fields: &[Vec<f32>; 4],
    ) -> f32 {
        let prims = [
            MotorPrimitive::MoveForward,
            MotorPrimitive::TurnLeft,
            MotorPrimitive::TurnRight,
            MotorPrimitive::BackTurn,
        ];
        let preds: Vec<Vec<f32>> = prims
            .iter()
            .map(|&p| forward_model.predict_raw(p, fields).0)
            .collect();
        let mut sum = 0.0_f32;
        let mut count = 0usize;
        for i in 0..preds.len() {
            for j in (i + 1)..preds.len() {
                sum += (1.0 - cosine_similarity(&preds[i], &preds[j])).clamp(0.0, 2.0);
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            (sum / (count as f32)).clamp(0.0, 1.0)
        }
    }

    fn lookahead_pose(world: &SimWorld2D, prim: MotorPrimitive, arc_sign: f32) -> (f32, f32, bool) {
        let cfg = world.config();
        let ag = world.agent();
        let [lin, yaw, _] = prim.axes(arc_sign);
        let v = lin.clamp(-1.0, 1.0) * cfg.max_linear_speed;
        let w = yaw.clamp(-1.0, 1.0) * cfg.max_yaw_rate;
        let dt = cfg.dt.max(0.01);
        let next_h = ag.heading_rad + w * dt;
        let raw_x = ag.x + v * next_h.cos() * dt;
        let raw_y = ag.y + v * next_h.sin() * dt;
        let r = cfg.agent_radius;
        let hit_wall = raw_x < r || raw_x > cfg.width - r || raw_y < r || raw_y > cfg.height - r;
        let nx = raw_x.clamp(r, cfg.width - r);
        let ny = raw_y.clamp(r, cfg.height - r);
        let hit_obj = world
            .objects()
            .iter()
            .any(|o| ((nx - o.x).powi(2) + (ny - o.y).powi(2)).sqrt() < r + o.radius);
        (nx, ny, hit_wall || hit_obj)
    }

    /// Selects an exploration primitive using `mode`, kinematic lookahead on `world`, and optional
    /// forward-model empowerment (`R-028`).
    pub fn choose_action(
        &self,
        world: &SimWorld2D,
        forward_model: &SensorimotorForwardModel,
        fields: Option<&[Vec<f32>; 4]>,
        mode: ExplorationPolicyMode,
        rng_state: &mut u64,
    ) -> MotorPrimitive {
        let next_u01 = |s: &mut u64| -> f32 {
            *s ^= *s >> 12;
            *s ^= *s << 25;
            *s ^= *s >> 27;
            (((*s).wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32) / ((1u32 << 24) as f32)
        };
        if matches!(mode, ExplorationPolicyMode::Random) {
            let idx = ((next_u01(rng_state) * 5.0) as usize).min(4);
            return MotorPrimitive::ALL[idx];
        }

        let emp_bonus = fields
            .map(|f| self.config.w_empowerment * Self::empowerment_score(forward_model, f))
            .unwrap_or(0.0);
        let arc_sign = if next_u01(rng_state) > 0.5 { 1.0 } else { -1.0 };

        let mut best_prim = MotorPrimitive::MoveForward;
        let mut best_score = f32::NEG_INFINITY;
        let cfg = world.config();
        let ag = world.agent();
        let r = cfg.agent_radius;
        for &prim in &MotorPrimitive::ALL {
            let (nx, ny, collided) = Self::lookahead_pose(world, prim, arc_sign);
            let [_, yaw, _] = prim.axes(arc_sign);
            let next_h = ag.heading_rad + yaw.clamp(-1.0, 1.0) * cfg.max_yaw_rate * cfg.dt.max(0.01);
            let cell = self.cell_for(nx, ny);
            let visits = self.regions.get(&cell).map(|rk| rk.visits).unwrap_or(0) as f32;
            let wall_pen = if collided {
                self.config.wall_penalty
            } else {
                0.0
            };
            // Multi-step ray lookahead so 1-step moves inside a 1m cell still steer toward high-LP
            // (or high-surprise in the counterpoint arm) frontier regions.
            let mut ray_best = match mode {
                ExplorationPolicyMode::LearningProgress => self.learning_progress(cell),
                ExplorationPolicyMode::RawSurprise => self.raw_surprise(cell),
                ExplorationPolicyMode::Random => 0.0,
            };
            for &(dist, discount) in &[(0.8_f32, 0.90_f32), (1.8_f32, 0.72_f32), (3.0_f32, 0.55_f32)] {
                let rx = ag.x + next_h.cos() * dist;
                let ry = ag.y + next_h.sin() * dist;
                if rx < r || rx > cfg.width - r || ry < r || ry > cfg.height - r {
                    break;
                }
                let rc = self.cell_for(rx, ry);
                let val = match mode {
                    ExplorationPolicyMode::LearningProgress => {
                        let rv = self.regions.get(&rc).map(|rk| rk.visits).unwrap_or(0) as f32;
                        discount * (self.learning_progress(rc) - 0.015 * rv.sqrt())
                    }
                    ExplorationPolicyMode::RawSurprise => discount * self.raw_surprise(rc),
                    ExplorationPolicyMode::Random => 0.0,
                };
                if val > ray_best {
                    ray_best = val;
                }
            }
            let jitter = 0.015 * next_u01(rng_state);
            let score = match mode {
                ExplorationPolicyMode::LearningProgress => {
                    ray_best + emp_bonus - wall_pen - self.config.visit_penalty * visits.sqrt() + jitter
                }
                ExplorationPolicyMode::RawSurprise => {
                    ray_best - 0.5 * wall_pen + jitter
                }
                ExplorationPolicyMode::Random => 0.0,
            };
            if score > best_score {
                best_score = score;
                best_prim = prim;
            }
        }
        best_prim
    }
}

/// Runs a deterministic, CPU-only `SimWorld2D::default_arena()` exploration episode comparing
/// `Random`, `RawSurprise`, and `LearningProgress` policies (`M83`). Zero `.bpk` writes.
pub fn run_sim_exploration_episode(
    mode: ExplorationPolicyMode,
    steps: usize,
    noisy_tv_bounds: Option<(f32, f32, f32, f32)>,
    config: &LearningProgressConfig,
    seed: u64,
) -> LearningProgressMetrics {
    let mut world = SimWorld2D::default_arena();
    let fm = SensorimotorForwardModel::new(16);
    let mut explorer = LearningProgressExplorer::new(*config);
    let mut rng = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut noisy_tv_steps = 0usize;
    let mut wall_collisions = 0usize;
    let mut emp_sum = 0.0_f32;
    let mut visited_set = std::collections::HashSet::new();

    // Deterministic synthetic 4-field descriptor proxy for CPU-only empowerment measurement.
    let synth_fields = |w: &SimWorld2D| -> [Vec<f32>; 4] {
        let a = w.agent();
        let h = a.heading_rad;
        [
            l2_normalize(&(0..16).map(|i| ((i as f32) * 0.3 + h + 0.6).sin()).collect::<Vec<_>>()),
            l2_normalize(&(0..16).map(|i| ((i as f32) * 0.3 + h).sin()).collect::<Vec<_>>()),
            l2_normalize(&(0..16).map(|i| ((i as f32) * 0.3 + h - 0.6).sin()).collect::<Vec<_>>()),
            l2_normalize(&(0..16).map(|i| ((i as f32) * 0.2 + a.x + a.y).cos()).collect::<Vec<_>>()),
        ]
    };

    for step in 0..steps {
        let fields = synth_fields(&world);
        emp_sum += LearningProgressExplorer::empowerment_score(&fm, &fields);
        let prim = explorer.choose_action(&world, &fm, Some(&fields), mode, &mut rng);
        let arc_sign = if step % 2 == 0 { 1.0 } else { -1.0 };
        let [lin, yaw, gaze] = prim.axes(arc_sign);
        let outcome = world.step_axes(lin, yaw, gaze);
        if outcome.bumped_wall || outcome.bumped_object.is_some() {
            wall_collisions += 1;
        }
        let ag = world.agent();
        let cell = explorer.cell_for(ag.x, ag.y);
        visited_set.insert(cell);

        let in_noisy_tv = noisy_tv_bounds.is_some_and(|(x0, x1, y0, y1)| {
            ag.x >= x0 && ag.x <= x1 && ag.y >= y0 && ag.y <= y1
        });
        let pred_err = if in_noisy_tv {
            noisy_tv_steps += 1;
            rng ^= rng >> 12;
            rng ^= rng << 25;
            0.85 + 0.30 * (((rng >> 40) as f32) / ((1u32 << 24) as f32))
        } else {
            // Learnable domain: error decays smoothly with local visits.
            let prev_v = explorer.regions.get(&cell).map(|r| r.visits).unwrap_or(0) as f32;
            0.55 / (1.0 + 0.45 * prev_v)
        };
        explorer.observe_transition(cell, pred_err);
    }

    let final_mean_lp = if explorer.regions.is_empty() {
        0.0
    } else {
        explorer
            .regions
            .keys()
            .map(|&c| explorer.learning_progress(c))
            .sum::<f32>()
            / (explorer.regions.len() as f32)
    };
    LearningProgressMetrics {
        steps,
        unique_cells_visited: visited_set.len(),
        noisy_tv_steps,
        wall_collisions,
        mean_empowerment: emp_sum / (steps.max(1) as f32),
        final_mean_lp,
    }
}
