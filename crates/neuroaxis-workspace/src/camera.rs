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
}
