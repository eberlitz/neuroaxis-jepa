//! Live Camera Capture (`--cam`), `MeRoPE` Norm-Preserving Camera-Pose Conditioning (`R-109`),
//! and `WorldCrafter` Pose-Queried Spatial Canvas (`R-112`, `M64`).
//!
//! Pure-Rust, zero new Cargo dependencies:
//! - **`apply_merope_pose_embedding` (`R-109`, Qiao et al. `arXiv:2609.01252`):** Strictly
//!   norm-preserving block-diagonal `2×2` orthogonal rotations encoding `(yaw, pitch, roll)` +
//!   multi-frequency rotary metric translation `(tx, ty, tz)`. Mathematically guarantees
//!   `||MeRoPE(x, pose)||_2 == ||x||_2` across arbitrary translation scales (eliminating projective
//!   attention norm blowup).
//! - **`PoseQueriedCanvas` (`R-112`, Yu et al. 2026):** Pose-bucketed persistent spatial landmark
//!   memory paired with M60-style motion-gated foreground overwrite (`alpha = sigmoid(k*(d - th))`),
//!   solving look-away object amnesia while preserving instant dynamic-object freshness.
//! - **`LiveCameraSource`:** Non-blocking V4L2/PipeWire camera reader via `ffmpeg` (`128×128` RGB24)
//!   with graceful zero-panic shutdown + `SyntheticPoseCamera` for deterministic headless CI tests.

use std::collections::HashMap;
use std::io::{Cursor, Read};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use image::{ImageFormat, RgbImage};
use neuroaxis_core::{cosine_similarity, l2_norm, l2_normalize};
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;
use crate::perceptual::{RgbImageFrame, resize_letterbox_area_rgb};

pub const CAMERA_DEFAULT_SIZE: usize = 128;
pub const CAMERA_CAPTURE_WIDTH: usize = 640;
pub const CAMERA_CAPTURE_HEIGHT: usize = 360;
pub const CAMERA_THUMB_SIZE: usize = 64;

/// 6-DoF metric camera pose `(tx, ty, tz)` in meters and `(yaw, pitch, roll)` in radians.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraPose {
    pub tx: f32,
    pub ty: f32,
    pub tz: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
}

/// Predicted or measured relative 6-DoF ego-motion delta `(t-1 -> t)` plus normalized focal
/// length `f / H` emitted by Dorsal `Pose6DHead` (`M136-2`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose6DDelta {
    /// Relative translation `(tx, ty, tz)` in camera coordinates.
    pub trans: [f32; 3],
    /// Relative rotation as axis-angle vector `(rx, ry, rz)` in radians (`SO(3)` Lie algebra).
    pub rot_axis_angle: [f32; 3],
    /// Self-calibrated normalized pinhole focal length `f / H`.
    pub focal_norm: f32,
}

impl Default for Pose6DDelta {
    fn default() -> Self {
        Self {
            trans: [0.0; 3],
            rot_axis_angle: [0.0; 3],
            focal_norm: 0.85,
        }
    }
}

/// Exact `SO(3)` Rodrigues exponential map `omega -> R (3x3)` with small-angle Taylor fallback.
pub fn rodrigues_so3(omega: [f32; 3]) -> [[f32; 3]; 3] {
    let [wx, wy, wz] = omega;
    let theta_sq = wx * wx + wy * wy + wz * wz;
    let (a, b) = if theta_sq < 1e-8 {
        (1.0 - theta_sq / 6.0, 0.5 - theta_sq / 24.0)
    } else {
        let theta = theta_sq.sqrt();
        (theta.sin() / theta, (1.0 - theta.cos()) / theta_sq)
    };
    let xx = wx * wx;
    let yy = wy * wy;
    let zz = wz * wz;
    let xy = wx * wy;
    let xz = wx * wz;
    let yz = wy * wz;
    [
        [1.0 - b * (yy + zz), b * xy - a * wz, b * xz + a * wy],
        [b * xy + a * wz, 1.0 - b * (xx + zz), b * yz - a * wx],
        [b * xz - a * wy, b * yz + a * wx, 1.0 - b * (xx + yy)],
    ]
}

/// Exact `3x3` matrix multiplication `A * B`.
pub fn mat3_mul(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut c = [[0.0_f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Exact `3x3` matrix transpose.
pub fn mat3_transpose(a: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// Exact `3x3` matrix-vector product `A * v`.
pub fn mat3_vec(a: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Exact `SE(3)` inverse `(R, t) -> (R^T, -R^T t)`.
pub fn se3_inverse(r: &[[f32; 3]; 3], t: [f32; 3]) -> ([[f32; 3]; 3], [f32; 3]) {
    let rt = mat3_transpose(r);
    let mt = mat3_vec(&rt, [-t[0], -t[1], -t[2]]);
    (rt, mt)
}

/// Exact `SE(3)` composition `(R_ab, t_ab) * (R_bc, t_bc) = (R_ab R_bc, R_ab t_bc + t_ab)`.
pub fn se3_compose(
    r_ab: &[[f32; 3]; 3],
    t_ab: [f32; 3],
    r_bc: &[[f32; 3]; 3],
    t_bc: [f32; 3],
) -> ([[f32; 3]; 3], [f32; 3]) {
    let r = mat3_mul(r_ab, r_bc);
    let rt = mat3_vec(r_ab, t_bc);
    (r, [rt[0] + t_ab[0], rt[1] + t_ab[1], rt[2] + t_ab[2]])
}

/// Appearance-keyed visual landmark stored for bounded `SE(3)` loop closure (`R-363`, `R-364`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisualLandmarkEntry {
    pub rot: [[f32; 3]; 3],
    pub pos: [f32; 3],
    pub descriptor: Vec<f32>,
    pub step_idx: u64,
    /// Must become `true` after the camera physically departs from this landmark before
    /// loop-closure snapping is permitted (prevents outbound frames from snapping back to origin).
    #[serde(default)]
    pub has_departed: bool,
}

const MAX_LOOP_CLOSURE_LANDMARKS: usize = 64;

/// Computes the geodesic rotation angle in radians between two `SO(3)` matrices.
#[inline]
pub fn so3_geodesic_angle(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> f32 {
    let tr = (a[0][0] * b[0][0] + a[1][0] * b[1][0] + a[2][0] * b[2][0])
        + (a[0][1] * b[0][1] + a[1][1] * b[1][1] + a[2][1] * b[2][1])
        + (a[0][2] * b[0][2] + a[1][2] * b[1][2] + a[2][2] * b[2][2]);
    ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos()
}

/// Re-orthonormalizes a `3×3` matrix onto `SO(3)` via Gram-Schmidt on rows.
fn orthonormalize_so3(mut r: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let norm = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    let n0 = norm(r[0]);
    r[0] = [r[0][0] / n0, r[0][1] / n0, r[0][2] / n0];
    let dot01 = r[0][0] * r[1][0] + r[0][1] * r[1][1] + r[0][2] * r[1][2];
    let r1 = [
        r[1][0] - dot01 * r[0][0],
        r[1][1] - dot01 * r[0][1],
        r[1][2] - dot01 * r[0][2],
    ];
    let n1 = norm(r1);
    r[1] = [r1[0] / n1, r1[1] / n1, r1[2] / n1];
    r[2] = [
        r[0][1] * r[1][2] - r[0][2] * r[1][1],
        r[0][2] * r[1][0] - r[0][0] * r[1][2],
        r[0][0] * r[1][1] - r[0][1] * r[1][0],
    ];
    r
}

/// Drift-reduced `SE(3)` accumulator turning monocular `Pose6DHead` deltas into world-frame
/// [`CameraPose`] values with optional appearance-keyed visual landmark loop closure
/// (`R-363`, `R-364`) for zero-external-sensor [`PoseQueriedCanvas`] (`M136-2` / `M139-1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraPoseAccumulator {
    rot: [[f32; 3]; 3],
    pos: [f32; 3],
    step_count: u64,
    #[serde(default)]
    landmarks: Vec<VisualLandmarkEntry>,
    #[serde(default)]
    loop_closures: u64,
}

impl Default for CameraPoseAccumulator {
    fn default() -> Self {
        Self {
            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            pos: [0.0; 3],
            step_count: 0,
            landmarks: Vec::new(),
            loop_closures: 0,
        }
    }
}

impl CameraPoseAccumulator {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn loop_closure_count(&self) -> u64 {
        self.loop_closures
    }

    /// Integrates a relative `T_{prev <- cur}` camera motion delta (`P_prev = R_d * P_cur + t_d`)
    /// into world pose (`T_{world <- cur} = T_{world <- prev} * T_{prev <- cur}`) and periodically
    /// re-orthonormalizes `rot` via Gram-Schmidt so floating-point drift stays bounded.
    pub fn integrate(&mut self, delta: &Pose6DDelta) -> CameraPose {
        self.integrate_with_landmark(delta, None)
    }

    /// Integrates `delta` and, when a roll-invariant visual landmark descriptor is supplied,
    /// performs bounded `SE(3)` loop-closure pose-graph correction against previously visited
    /// keyframes (`R-363`, `R-364`: high similarity threshold + pose-distance gate).
    pub fn integrate_with_landmark(
        &mut self,
        delta: &Pose6DDelta,
        visual_desc: Option<&[f32]>,
    ) -> CameraPose {
        let r_d = rodrigues_so3(delta.rot_axis_angle);
        let (mut r_new, mut t_new) = se3_compose(&self.rot, self.pos, &r_d, delta.trans);
        self.step_count = self.step_count.saturating_add(1);
        if self.step_count.is_multiple_of(16) {
            r_new = orthonormalize_so3(r_new);
        }

        // Mark any previously visited landmark as departed once camera moves away.
        for lm in &mut self.landmarks {
            if !lm.has_departed {
                let dx = t_new[0] - lm.pos[0];
                let dy = t_new[1] - lm.pos[1];
                let dz = t_new[2] - lm.pos[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let ang = so3_geodesic_angle(&r_new, &lm.rot);
                if dist >= 0.50 || ang >= 0.30 {
                    lm.has_departed = true;
                }
            }
        }

        if let Some(raw_desc) = visual_desc {
            if l2_norm(raw_desc) > 1e-6 {
                let desc = l2_normalize(raw_desc);
                // Check departed older keyframes for loop closure (must have traveled away in between).
                let mut best_match: Option<(usize, f32)> = None;
                for (i, lm) in self.landmarks.iter().enumerate() {
                    if !lm.has_departed || self.step_count.saturating_sub(lm.step_idx) < 6 {
                        continue;
                    }
                    let cos = cosine_similarity(&desc, &lm.descriptor);
                    if cos < 0.965 {
                        continue;
                    }
                    let dx = t_new[0] - lm.pos[0];
                    let dy = t_new[1] - lm.pos[1];
                    let dz = t_new[2] - lm.pos[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    let ang = so3_geodesic_angle(&r_new, &lm.rot);
                    let in_gate = (cos >= 0.985 && dist <= 4.0 && ang <= 1.25)
                        || (cos >= 0.965 && dist <= 1.8 && ang <= 0.75);
                    if in_gate {
                        if best_match.is_none_or(|(_, bc)| cos > bc) {
                            best_match = Some((i, cos));
                        }
                    }
                }
                if let Some((best_i, best_cos)) = best_match {
                    let lm = &self.landmarks[best_i];
                    let w_lc = ((best_cos - 0.965) / 0.025).clamp(0.0, 1.0);
                    t_new = [
                        t_new[0] * (1.0 - w_lc) + lm.pos[0] * w_lc,
                        t_new[1] * (1.0 - w_lc) + lm.pos[1] * w_lc,
                        t_new[2] * (1.0 - w_lc) + lm.pos[2] * w_lc,
                    ];
                    let mut r_blend = [[0.0_f32; 3]; 3];
                    for rr in 0..3 {
                        for cc in 0..3 {
                            r_blend[rr][cc] =
                                r_new[rr][cc] * (1.0 - w_lc) + lm.rot[rr][cc] * w_lc;
                        }
                    }
                    r_new = orthonormalize_so3(r_blend);
                    self.loop_closures = self.loop_closures.saturating_add(1);
                } else {
                    // Add a new keyframe when sufficiently separated in pose or appearance.
                    let should_add = self.landmarks.is_empty()
                        || self.landmarks.last().is_some_and(|last| {
                            let dx = t_new[0] - last.pos[0];
                            let dy = t_new[1] - last.pos[1];
                            let dz = t_new[2] - last.pos[2];
                            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                            let ang = so3_geodesic_angle(&r_new, &last.rot);
                            let cos = cosine_similarity(&desc, &last.descriptor);
                            dist >= 0.15 || ang >= 0.12 || cos < 0.96
                        });
                    if should_add {
                        if self.landmarks.len() >= MAX_LOOP_CLOSURE_LANDMARKS {
                            // Keep landmark 0 (origin anchor) and evict oldest non-origin entry.
                            if self.landmarks.len() > 1 {
                                self.landmarks.remove(1);
                            }
                        }
                        self.landmarks.push(VisualLandmarkEntry {
                            rot: r_new,
                            pos: t_new,
                            descriptor: desc,
                            step_idx: self.step_count,
                            has_departed: false,
                        });
                    }
                }
            }
        }

        self.rot = r_new;
        self.pos = t_new;
        self.current_pose()
    }

    /// Extracts `(tx, ty, tz, yaw, pitch, roll)` from the current optical `SO(3)` rotation matrix
    /// (`+X` right, `+Y` down, `+Z` forward).
    pub fn current_pose(&self) -> CameraPose {
        let r = &self.rot;
        let yaw = r[0][2].atan2(r[2][2]);
        let pitch = r[1][2].clamp(-1.0, 1.0).asin();
        let roll = r[1][0].atan2(r[1][1]);
        CameraPose {
            tx: self.pos[0],
            ty: self.pos[1],
            tz: self.pos[2],
            yaw,
            pitch,
            roll,
        }
    }
}

/// Applies `MeRoPE` (`R-109`) strictly norm-preserving orthogonal `2×2` rotary blocks encoding
/// both orientation `(yaw, pitch, roll)` and multi-frequency metric translation `(tx, ty, tz)`.
///
/// Every `(2k, 2k+1)` coordinate pair is rotated by a pure `SO(2)` rotation matrix, guaranteeing
/// `||apply_merope_pose_embedding(x, pose)||_2 == ||x||_2` to floating-point precision regardless
/// of translation magnitude.
pub fn apply_merope_pose_embedding(vec: &[f32], pose: &CameraPose) -> Vec<f32> {
    let n = vec.len();
    let pairs = n / 2;
    let mut out = vec.to_vec();
    if pairs == 0 {
        return out;
    }
    let coords = [pose.yaw, pose.pitch, pose.roll, pose.tx, pose.ty, pose.tz];
    for p in 0..pairs {
        let axis = p % 6;
        let band = p / 6;
        let n_bands = (pairs / 6).max(1);
        let inv_freq = 10_000.0f32.powf(-(band as f32) / (n_bands as f32));
        let angle = coords[axis] * inv_freq;
        let (s, c) = angle.sin_cos();
        let x0 = vec[2 * p];
        let x1 = vec[2 * p + 1];
        out[2 * p] = x0 * c - x1 * s;
        out[2 * p + 1] = x0 * s + x1 * c;
    }
    out
}

/// Inverse `MeRoPE` rotation (`-pose`) recovering canonical world-frame features from camera-frame
/// features with exact `SO(2)` orthogonality.
pub fn apply_merope_pose_inverse(vec: &[f32], pose: &CameraPose) -> Vec<f32> {
    apply_merope_pose_embedding(
        vec,
        &CameraPose {
            tx: -pose.tx,
            ty: -pose.ty,
            tz: -pose.tz,
            yaw: -pose.yaw,
            pitch: -pose.pitch,
            roll: -pose.roll,
        },
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PoseBucketKey {
    yaw_bin: i32,
    pitch_bin: i32,
    tx_bin: i32,
    tz_bin: i32,
}

impl PoseBucketKey {
    fn from_pose(pose: &CameraPose) -> Self {
        let yaw_step = 0.25f32; // ~14.3 deg buckets
        let pitch_step = 0.25f32;
        let trans_step = 0.50f32; // 0.5 m spatial buckets
        Self {
            yaw_bin: (pose.yaw / yaw_step).round() as i32,
            pitch_bin: (pose.pitch / pitch_step).round() as i32,
            tx_bin: (pose.tx / trans_step).round() as i32,
            tz_bin: (pose.tz / trans_step).round() as i32,
        }
    }
}

/// `WorldCrafter`-style (`R-112`) pose-queried spatial canvas memory paired with M60-style
/// motion-gated foreground overwrite.
#[derive(Debug, Clone)]
pub struct PoseQueriedCanvas {
    dim: usize,
    max_buckets: usize,
    buckets: HashMap<PoseBucketKey, (Vec<f32>, u64)>,
    motion_thresh: f32,
    motion_sharpness: f32,
    tick: u64,
    pub revisit_hits: u64,
    pub last_motion_alpha: f32,
}

impl PoseQueriedCanvas {
    pub fn new(dim: usize, max_buckets: usize) -> Self {
        Self {
            dim: dim.max(4),
            max_buckets: max_buckets.max(4),
            buckets: HashMap::new(),
            motion_thresh: 0.22,
            motion_sharpness: 12.0,
            tick: 0,
            revisit_hits: 0,
            last_motion_alpha: 1.0,
        }
    }

    /// Queries stored canonical memory at `pose` (returns `Some(world_feat)` if previously visited).
    pub fn query(&self, pose: &CameraPose) -> Option<Vec<f32>> {
        let key = PoseBucketKey::from_pose(pose);
        self.buckets.get(&key).map(|(mem, _)| mem.clone())
    }

    /// Observes a camera-frame feature vector at `pose`, updating the pose-indexed landmark bucket
    /// with motion-gated overwrite (`alpha = sigmoid(k * (delta - thresh))`) so static landmarks
    /// persist across look-aways while dynamic foreground changes overwrite immediately.
    ///
    /// Returns `(recalled_or_updated_canonical_vec, was_revisit_hit, motion_alpha)`.
    pub fn observe(&mut self, obs_feat: &[f32], pose: &CameraPose) -> (Vec<f32>, bool, f32) {
        self.tick = self.tick.saturating_add(1);
        let norm_obs = if l2_norm(obs_feat) > 1e-6 {
            l2_normalize(obs_feat)
        } else {
            vec![0.0f32; self.dim]
        };
        let merope_obs = apply_merope_pose_embedding(&norm_obs, pose);
        let canonical = apply_merope_pose_inverse(&merope_obs, pose);
        let key = PoseBucketKey::from_pose(pose);

        if let Some((prev, last_t)) = self.buckets.get_mut(&key) {
            let gap = self.tick.saturating_sub(*last_t);
            let is_revisit = gap > 1;
            let cos = cosine_similarity(prev, &canonical).clamp(-1.0, 1.0);
            let delta = 1.0 - cos;
            // Sigmoid motion gate: ~0.07 on static scenes, ~0.99 on real foreground change.
            let logit = self.motion_sharpness * (delta - self.motion_thresh);
            let alpha = 1.0 / (1.0 + (-logit).exp());
            let mut blended = Vec::with_capacity(prev.len());
            for (&p, &c) in prev.iter().zip(canonical.iter()) {
                blended.push((1.0 - alpha) * p + alpha * c);
            }
            *prev = l2_normalize(&blended);
            *last_t = self.tick;
            if is_revisit {
                self.revisit_hits = self.revisit_hits.saturating_add(1);
            }
            self.last_motion_alpha = alpha;
            (prev.clone(), is_revisit, alpha)
        } else {
            if self.buckets.len() >= self.max_buckets {
                if let Some((oldest_k, _)) = self
                    .buckets
                    .iter()
                    .min_by_key(|(_, (_, t))| *t)
                    .map(|(k, v)| (*k, v.1))
                {
                    self.buckets.remove(&oldest_k);
                }
            }
            self.buckets.insert(key, (canonical.clone(), self.tick));
            self.last_motion_alpha = 1.0;
            (canonical, false, 1.0)
        }
    }

    pub fn num_stored_poses(&self) -> usize {
        self.buckets.len()
    }
}

/// Live telemetry snapshot for `--cam` surfaced in `DaemonStatus` & zero-GPU `neuroaxis ui`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraTelemetrySnapshot {
    pub active: bool,
    pub device: String,
    pub frames_captured: u64,
    pub fps: f32,
    pub last_pose: CameraPose,
    pub stored_poses: usize,
    pub revisit_hits: u64,
    pub mean_motion_alpha: f32,
    pub last_frame_epoch: u64,
}

/// Pure-Rust base64 encoder (zero extra dependencies) for streaming `64×64` PNG previews over IPC/HTTP.
pub fn encode_base64_standard(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Encodes an [`RgbImageFrame`] into a compact `thumb_size × thumb_size` base64 PNG string for
/// zero-GPU `neuroaxis ui` preview (`GET /api/camera/frame`).
pub fn encode_rgb_frame_png_base64(
    frame: &RgbImageFrame,
    thumb_size: usize,
) -> Result<String, WorkspaceError> {
    let sz = thumb_size.clamp(16, 256);
    let (hwc, _) = resize_letterbox_area_rgb(frame, sz, sz);
    let mut raw = Vec::with_capacity(sz * sz * 3);
    for v in hwc {
        raw.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let Some(img) = RgbImage::from_raw(sz as u32, sz as u32, raw) else {
        return Err(WorkspaceError::InvalidConfig(
            "failed constructing thumbnail RgbImage".to_string(),
        ));
    };
    let mut png_bytes = Vec::with_capacity(4096);
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .map_err(|e| WorkspaceError::Store(format!("png encode failed: {e}")))?;
    Ok(encode_base64_standard(&png_bytes))
}

/// Non-blocking V4L2/PipeWire live camera stream via `ffmpeg` (`128×128` RGB24).
pub struct LiveCameraSource {
    stop: Arc<AtomicBool>,
    rx: mpsc::Receiver<RgbImageFrame>,
    child: Option<Child>,
    reader_thread: Option<JoinHandle<()>>,
    device_name: String,
}

impl LiveCameraSource {
    /// Spawns a non-blocking `ffmpeg` capture process reading raw `size×size` RGB24 frames from
    /// Linux V4L2 `device` (e.g. `"/dev/video0"`). Returns an error gracefully if `ffmpeg` or
    /// the camera device is unavailable (never panics).
    /// Spawns a non-blocking `ffmpeg` V4L2/AVFoundation capture loop preserving aspect ratio
    /// inside `width × height` (letterboxed RGB24).
    pub fn spawn_v4l2_wh(
        device: &str,
        fps: f32,
        width: usize,
        height: usize,
    ) -> Result<Self, WorkspaceError> {
        let w = width.clamp(32, 1920);
        let h = height.clamp(32, 1080);
        let fps_str = format!("{:.1}", fps.clamp(1.0, 30.0));
        let scale_arg = format!(
            "scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
        );
        let mut args: Vec<String> = vec![
            "-hide_banner".to_string(),
            "-loglevel".to_string(),
            "error".to_string(),
        ];
        #[cfg(target_os = "macos")]
        {
            args.extend([
                "-f".to_string(),
                "avfoundation".to_string(),
                "-framerate".to_string(),
                fps_str.clone(),
                "-i".to_string(),
                device.to_string(),
            ]);
        }
        #[cfg(not(target_os = "macos"))]
        {
            args.extend([
                "-f".to_string(),
                "v4l2".to_string(),
                "-i".to_string(),
                device.to_string(),
            ]);
        }
        args.extend([
            "-vf".to_string(),
            scale_arg,
            "-pix_fmt".to_string(),
            "rgb24".to_string(),
            "-r".to_string(),
            fps_str,
            "-f".to_string(),
            "rawvideo".to_string(),
            "pipe:1".to_string(),
        ]);
        let mut child = Command::new("ffmpeg")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| WorkspaceError::Store(format!("failed spawning ffmpeg camera '{device}': {e}")))?;

        let Some(mut stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(WorkspaceError::Store("ffmpeg stdout pipe unavailable".to_string()));
        };

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let (tx, rx) = mpsc::sync_channel::<RgbImageFrame>(2);
        let frame_bytes = w * h * 3;
        let dev_label = device.to_string();

        let reader_thread = thread::Builder::new()
            .name("neuroaxis-live-cam".to_string())
            .spawn(move || {
                let mut buf = vec![0u8; frame_bytes];
                while !stop_bg.load(Ordering::Relaxed) {
                    if stdout.read_exact(&mut buf).is_err() {
                        break;
                    }
                    let frame = RgbImageFrame {
                        width: w as u32,
                        height: h as u32,
                        rgb: buf.clone(),
                    };
                    // Non-blocking try_send keeps only freshest frame without backpressure stall.
                    let _ = tx.try_send(frame);
                }
            })
            .map_err(|e| WorkspaceError::Store(format!("failed spawning camera reader thread: {e}")))?;

        Ok(Self {
            stop,
            rx,
            child: Some(child),
            reader_thread: Some(reader_thread),
            device_name: dev_label,
        })
    }

    pub fn spawn_v4l2(device: &str, fps: f32, size: usize) -> Result<Self, WorkspaceError> {
        let sz = size.clamp(32, 1080);
        Self::spawn_v4l2_wh(device, fps, sz, sz)
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Returns the newest available RGB frame without blocking.
    pub fn try_next_frame(&self) -> Option<RgbImageFrame> {
        let mut latest = None;
        while let Ok(f) = self.rx.try_recv() {
            latest = Some(f);
        }
        latest
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(h) = self.reader_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for LiveCameraSource {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Deterministic headless moving-camera simulator for CI tests & `m64-bench` Probe 4.
pub struct SyntheticPoseCamera {
    size: usize,
}

impl SyntheticPoseCamera {
    pub fn new(size: usize) -> Self {
        Self {
            size: size.clamp(32, 256),
        }
    }

    /// Renders a deterministic RGB scene corresponding to `pose` and an optional moving foreground
    /// color shift (`dynamic_fg = Some([r, g, b])`).
    pub fn render(&self, pose: &CameraPose, scene_seed: u64, dynamic_fg: Option<[u8; 3]>) -> RgbImageFrame {
        let s = self.size;
        let mut rgb = vec![0u8; s * s * 3];
        // Quantized view signature so identical poses render identical static background landmarks
        // while panned-away poses render completely distinct scenes.
        let view_hash = ((pose.yaw * 4.0).round() as i32 as u64)
            .wrapping_mul(0x9E37_79B9)
            ^ ((pose.tx * 2.0).round() as i32 as u64).wrapping_mul(0xBF58_476D)
            ^ scene_seed;
        let bg_r = (30 + (view_hash % 180)) as u8;
        let bg_g = (30 + ((view_hash >> 8) % 180)) as u8;
        let bg_b = (30 + ((view_hash >> 16) % 180)) as u8;

        let cx = ((s / 4) + ((view_hash >> 24) as usize % (s / 2))).min(s - 1);
        let cy = ((s / 4) + ((view_hash >> 32) as usize % (s / 2))).min(s - 1);
        let rad = (s / 6).max(6);

        for y in 0..s {
            for x in 0..s {
                let off = (y * s + x) * 3;
                let dx = x.abs_diff(cx);
                let dy = y.abs_diff(cy);
                if dx * dx + dy * dy <= rad * rad {
                    if let Some(fg) = dynamic_fg {
                        rgb[off] = fg[0];
                        rgb[off + 1] = fg[1];
                        rgb[off + 2] = fg[2];
                    } else {
                        rgb[off] = bg_r.wrapping_add(90);
                        rgb[off + 1] = bg_g.wrapping_add(40);
                        rgb[off + 2] = bg_b.wrapping_add(140);
                    }
                } else {
                    rgb[off] = bg_r;
                    rgb[off + 1] = bg_g;
                    rgb[off + 2] = bg_b;
                }
            }
        }
        RgbImageFrame {
            width: s as u32,
            height: s as u32,
            rgb,
        }
    }

    /// Measures synthetic camera rendering + thumbnail PNG encoding throughput (FPS).
    pub fn benchmark_pipeline_fps(&self, n_frames: usize) -> f32 {
        let t0 = Instant::now();
        let n = n_frames.max(4);
        for i in 0..n {
            let pose = CameraPose {
                yaw: (i as f32) * 0.15,
                ..CameraPose::default()
            };
            let frame = self.render(&pose, 64, None);
            let _ = encode_rgb_frame_png_base64(&frame, CAMERA_THUMB_SIZE);
        }
        let secs = t0.elapsed().as_secs_f32().max(1e-4);
        let _ = Duration::from_millis(0);
        n as f32 / secs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::deterministic_unit_vec;

    #[test]
    fn merope_preserves_exact_l2_norm_across_extreme_poses() {
        let base = deterministic_unit_vec(6409, 512);
        let n0 = l2_norm(&base);
        let poses = [
            CameraPose::default(),
            CameraPose {
                tx: 0.5,
                ty: -1.2,
                tz: 3.4,
                yaw: 1.05,
                pitch: -0.35,
                roll: 0.22,
            },
            CameraPose {
                tx: 1000.0,
                ty: -500.0,
                tz: 2500.0,
                yaw: std::f32::consts::TAU,
                pitch: -1.5,
                roll: std::f32::consts::PI,
            },
        ];
        for pose in &poses {
            let rot = apply_merope_pose_embedding(&base, pose);
            let n1 = l2_norm(&rot);
            assert!(
                (n1 - n0).abs() < 1e-5,
                "MeRoPE norm drift too large: n0={n0}, n1={n1}"
            );
            let inv = apply_merope_pose_inverse(&rot, pose);
            let cos = cosine_similarity(&base, &inv);
            assert!(cos > 0.99999, "MeRoPE inverse mismatch: cos={cos}");
        }
    }

    #[test]
    fn pose_queried_canvas_solves_look_away_amnesia_and_tracks_dynamic_changes() {
        let mut canvas = PoseQueriedCanvas::new(128, 32);
        let pose_home = CameraPose::default();
        let pose_away = CameraPose {
            yaw: 1.05, // +60 deg away
            ..CameraPose::default()
        };
        let home_landmark = deterministic_unit_vec(101, 128);
        let away_scene = deterministic_unit_vec(202, 128);
        let changed_home = deterministic_unit_vec(303, 128);

        // 1. Observe home landmark, then pan away for 8 frames.
        let (_, rev0, _) = canvas.observe(&home_landmark, &pose_home);
        assert!(!rev0);
        for _ in 0..8 {
            let _ = canvas.observe(&away_scene, &pose_away);
        }

        // 2. Query before returning: exact static landmark retained despite 8 away frames!
        let recalled = canvas.query(&pose_home).expect("home pose must persist");
        assert!(cosine_similarity(&recalled, &home_landmark) > 0.99);

        // 3. Revisit home with dynamic foreground change: motion gate overwrites immediately!
        let (updated, rev1, alpha) = canvas.observe(&changed_home, &pose_home);
        assert!(rev1, "returning after 8 away frames must register revisit_hit");
        assert!(alpha > 0.90, "dynamic change must trigger high motion alpha, got {alpha}");
        assert!(cosine_similarity(&updated, &changed_home) > 0.95);
    }

    #[test]
    fn camera_png_base64_roundtrip() {
        let cam = SyntheticPoseCamera::new(64);
        let frame = cam.render(&CameraPose::default(), 42, None);
        let b64 = encode_rgb_frame_png_base64(&frame, 32).expect("encode png base64");
        assert!(b64.len() > 64);
        // PNG magic header `\x89PNG` starts with `iVBOR` in standard base64!
        assert!(b64.starts_with("iVBOR"), "expected PNG base64 prefix, got {}", &b64[..8]);
    }

    #[test]
    fn m136_3_se3_accumulator_and_warp_sign_consistency() {
        let mut acc = CameraPoseAccumulator::default();
        let fwd = Pose6DDelta {
            trans: [0.25, -0.05, 0.40],
            rot_axis_angle: [0.06, -0.14, 0.08],
            focal_norm: 0.85,
        };
        let r_fwd = rodrigues_so3(fwd.rot_axis_angle);
        let (r_inv, t_inv) = se3_inverse(&r_fwd, fwd.trans);
        // Inverse delta in the `T_{prev <- cur}` convention maps back to exact origin.
        let r_back = mat3_transpose(&r_fwd);
        let trace = r_back[0][0] + r_back[1][1] + r_back[2][2];
        let theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
        let s = theta / (2.0 * theta.sin().max(1e-6));
        let back = Pose6DDelta {
            trans: t_inv,
            rot_axis_angle: [
                s * (r_inv[2][1] - r_inv[1][2]),
                s * (r_inv[0][2] - r_inv[2][0]),
                s * (r_inv[1][0] - r_inv[0][1]),
            ],
            focal_norm: 0.85,
        };
        let mid = acc.integrate(&fwd);
        assert!(
            (mid.tx - 0.25).abs() < 1e-4 && (mid.tz - 0.40).abs() < 1e-4,
            "forward pose mismatch: {mid:?}"
        );
        let end = acc.integrate(&back);
        let pos_err = (end.tx * end.tx + end.ty * end.ty + end.tz * end.tz).sqrt();
        let ang_err = (end.yaw * end.yaw + end.pitch * end.pitch + end.roll * end.roll).sqrt();
        assert!(pos_err < 1e-4, "expected pos_err < 1e-4, got {pos_err}");
        assert!(ang_err < 1e-4, "expected ang_err < 1e-4, got {ang_err}");
    }

    #[test]
    fn m139_1_loop_closure_requires_departure_and_closes_27_step_return() {
        let mut acc = CameraPoseAccumulator::default();
        let home_desc = vec![1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0];
        let away_desc = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0];
        // Slight outbound motion with identical descriptor must NOT prematurely snap before departure.
        let tiny_step = Pose6DDelta {
            trans: [0.05, 0.0, 0.0],
            rot_axis_angle: [0.0, 0.0, 0.0],
            focal_norm: 0.85,
        };
        let _ = acc.integrate_with_landmark(&tiny_step, Some(&home_desc));
        for _ in 0..8 {
            let p = acc.integrate_with_landmark(&tiny_step, Some(&home_desc));
            assert!(p.tx > 0.08, "must accumulate outbound motion without premature snap, got {}", p.tx);
        }
        assert_eq!(acc.loop_closure_count(), 0);
        // Travel far away with distinct descriptor, then return with small drift + home descriptor.
        let big_out = Pose6DDelta {
            trans: [0.10, 0.0, 0.0],
            rot_axis_angle: [0.0, 0.0, 0.0],
            focal_norm: 0.85,
        };
        for _ in 0..5 {
            let _ = acc.integrate_with_landmark(&big_out, Some(&away_desc));
        }
        let drift_back = Pose6DDelta {
            trans: [-0.15, 0.0, 0.0],
            rot_axis_angle: [0.0, 0.0, 0.0],
            focal_norm: 0.85,
        };
        for _ in 0..6 {
            let _ = acc.integrate_with_landmark(&drift_back, Some(&away_desc));
        }
        let last = acc.integrate_with_landmark(&tiny_step, Some(&home_desc));
        assert!(acc.loop_closure_count() >= 1, "expected loop closure after departure + revisit");
        assert!((last.tx - 0.05).abs() < 0.05, "expected pose snapped near home landmark, got {}", last.tx);
    }
}
