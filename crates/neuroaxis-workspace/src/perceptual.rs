//! Real perceptual front-end pipelines (`VisionFileOrFramePipeline`, `AudioSpectrogramPipeline`,
//! `SensorTelemetryPipeline`) extracting view-, loudness-, and scale-tolerant descriptors into
//! fixed-size feature spaces (`96d` / `64d` / `48d`) and projecting into `neuroaxis`'s `256d` concept space.

use std::f32::consts::{PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};

use image::{ImageFormat, ImageReader, RgbImage};
use serde::{Deserialize, Serialize};
use neuroaxis_core::{
    LanguageTag, ModalityId, SensoryFrame, deterministic_unit_vec, l2_norm, l2_normalize,
    stable_hash,
};

use crate::input_pipeline::InputPipeline;
use crate::model::WorkspaceError;
use crate::neural_encoders::NeuralPerceptualEncoders;

/// Descriptor dimensionality emitted by [`VisionFileOrFramePipeline`].
pub const PERCEPTUAL_VISION_FEAT_DIM: usize = 96;
/// Descriptor dimensionality emitted by [`AudioSpectrogramPipeline`].
pub const PERCEPTUAL_AUDIO_FEAT_DIM: usize = 64;
/// Descriptor dimensionality emitted by [`SensorTelemetryPipeline`].
pub const PERCEPTUAL_SENSOR_FEAT_DIM: usize = 48;

/// Builds the deterministic frozen Johnson-Lindenstrauss base projection matrix `[in_dim, out_dim]`
/// (row-major) shared between [`project_perceptual_base`] and neural `ModalAdapterModule`s.
pub fn base_projection_matrix(modality: &ModalityId, in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut matrix = Vec::with_capacity(in_dim.saturating_mul(out_dim));
    for idx in 0..in_dim {
        let mut key = Vec::with_capacity(modality.as_str().len() + 32);
        key.extend_from_slice(b"noema:perceptual_base:v1:");
        key.extend_from_slice(modality.as_str().as_bytes());
        key.push(b':');
        key.extend_from_slice(&(idx as u64).to_le_bytes());
        let basis = deterministic_unit_vec(stable_hash(&key), out_dim);
        matrix.extend_from_slice(&basis);
    }
    matrix
}

/// Projects raw perceptual descriptor features into the unit-normalized `dim`-dimensional conceptual space
/// using the modality's deterministic frozen base projection.
pub fn project_perceptual_base(
    modality: &ModalityId,
    raw_features: &[f32],
    dim: usize,
) -> Result<Vec<f32>, WorkspaceError> {
    if dim == 0 || raw_features.is_empty() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "cannot project empty raw features or zero dim for modality '{}'",
            modality
        )));
    }
    let norm_in = l2_normalize(raw_features);
    if l2_norm(&norm_in) <= 1e-6 {
        return Err(WorkspaceError::InvalidConfig(format!(
            "zero-energy perceptual feature vector for modality '{}'",
            modality
        )));
    }

    let matrix = base_projection_matrix(modality, norm_in.len(), dim);
    let mut out = vec![0.0f32; dim];
    for (idx, &v) in norm_in.iter().enumerate() {
        if !v.is_finite() || v.abs() <= 1e-7 {
            continue;
        }
        let start = idx * dim;
        if let Some(row) = matrix.get(start..start + dim) {
            for (dst, &b) in out.iter_mut().zip(row.iter()) {
                *dst += v * b;
            }
        }
    }

    let unit = l2_normalize(&out);
    if l2_norm(&unit) <= 1e-6 {
        return Err(WorkspaceError::InvalidConfig(format!(
            "degenerate perceptual projection for modality '{}'",
            modality
        )));
    }
    Ok(unit)
}

fn push_zero_mean_block(dst: &mut Vec<f32>, raw: &[f32], weight: f32) {
    if raw.is_empty() {
        return;
    }
    let mut sum = 0.0f32;
    let mut cnt = 0usize;
    for &v in raw {
        if v.is_finite() {
            sum += v;
            cnt += 1;
        }
    }
    let mean = if cnt > 0 { sum / (cnt as f32) } else { 0.0 };
    let centered: Vec<f32> = raw
        .iter()
        .map(|&v| if v.is_finite() { v - mean } else { 0.0 })
        .collect();
    let norm = l2_norm(&centered);
    if norm > 1e-6 {
        for c in centered {
            dst.push((c / norm) * weight);
        }
    } else {
        dst.extend(std::iter::repeat_n(0.0, raw.len()));
    }
}

fn push_signed_block(dst: &mut Vec<f32>, raw: &[f32], weight: f32) {
    if raw.is_empty() {
        return;
    }
    let clean: Vec<f32> = raw
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let norm = l2_norm(&clean);
    if norm > 1e-6 {
        for c in clean {
            dst.push((c / norm) * weight);
        }
    } else {
        dst.extend(std::iter::repeat_n(0.0, raw.len()));
    }
}

// ============================================================================
// Vision / Video Perceptual Pipeline (96d)
// ============================================================================

/// Interleaved 8-bit sRGB image buffer (`[height, width, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImageFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl RgbImageFrame {
    /// Constructs a validated RGB image buffer (`rgb.len() == width * height * 3`).
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self, WorkspaceError> {
        if width == 0 || height == 0 {
            return Err(WorkspaceError::InvalidConfig(
                "image width and height must be non-zero".to_string(),
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| WorkspaceError::InvalidConfig("image dimensions overflow".to_string()))?;
        if rgb.len() != expected {
            return Err(WorkspaceError::InvalidConfig(format!(
                "image buffer length {} does not match {width}x{height}x3 ({expected})",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }

    /// Decodes a `.png`, `.jpg`/`.jpeg`, or binary `.ppm` (P6) image from disk into RGB8.
    pub fn from_file(path: &Path) -> Result<Self, WorkspaceError> {
        if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("ppm"))
        {
            if let Ok(ppm) = parse_ppm_p6(path) {
                return Ok(ppm);
            }
        }
        let reader = ImageReader::open(path)
            .map_err(|e| WorkspaceError::Store(format!("failed opening image '{}': {e}", path.display())))?
            .with_guessed_format()
            .map_err(|e| WorkspaceError::Store(format!("failed guessing format '{}': {e}", path.display())))?;
        let dyn_img = reader
            .decode()
            .map_err(|e| WorkspaceError::Store(format!("failed decoding image '{}': {e}", path.display())))?;
        let rgb8 = dyn_img.to_rgb8();
        let (w, h) = rgb8.dimensions();
        Self::new(w, h, rgb8.into_raw())
    }

    /// Encodes and writes the frame to `path` as a PNG image.
    pub fn save_png(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| WorkspaceError::Store(format!("failed creating image dir: {e}")))?;
            }
        }
        let img = RgbImage::from_raw(self.width, self.height, self.rgb.clone()).ok_or_else(|| {
            WorkspaceError::InvalidConfig("invalid RGB buffer for PNG encode".to_string())
        })?;
        img.save_with_format(path, ImageFormat::Png)
            .map_err(|e| WorkspaceError::Store(format!("failed writing PNG '{}': {e}", path.display())))
    }
}

fn parse_ppm_p6(path: &Path) -> Result<RgbImageFrame, WorkspaceError> {
    let bytes = fs::read(path)
        .map_err(|e| WorkspaceError::Store(format!("failed reading PPM '{}': {e}", path.display())))?;
    let mut pos = 0usize;
    let next_token = |data: &[u8], cursor: &mut usize| -> Result<String, WorkspaceError> {
        while *cursor < data.len() {
            let b = data[*cursor];
            if b.is_ascii_whitespace() {
                *cursor += 1;
            } else if b == b'#' {
                while *cursor < data.len() && data[*cursor] != b'\n' {
                    *cursor += 1;
                }
            } else {
                break;
            }
        }
        let start = *cursor;
        while *cursor < data.len() && !data[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        String::from_utf8(data[start..*cursor].to_vec())
            .map_err(|e| WorkspaceError::Store(format!("invalid PPM header: {e}")))
    };

    let magic = next_token(&bytes, &mut pos)?;
    if magic != "P6" {
        return Err(WorkspaceError::Store("not a binary P6 PPM".to_string()));
    }
    let w: u32 = next_token(&bytes, &mut pos)?
        .parse()
        .map_err(|_| WorkspaceError::Store("invalid PPM width".to_string()))?;
    let h: u32 = next_token(&bytes, &mut pos)?
        .parse()
        .map_err(|_| WorkspaceError::Store("invalid PPM height".to_string()))?;
    let maxval: u32 = next_token(&bytes, &mut pos)?
        .parse()
        .map_err(|_| WorkspaceError::Store("invalid PPM maxval".to_string()))?;
    if maxval != 255 {
        return Err(WorkspaceError::Store("unsupported PPM maxval (expected 255)".to_string()));
    }
    if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let needed = (w as usize) * (h as usize) * 3;
    let payload = bytes
        .get(pos..pos + needed)
        .ok_or_else(|| WorkspaceError::Store("truncated PPM pixel payload".to_string()))?;
    RgbImageFrame::new(w, h, payload.to_vec())
}

/// Raw visual input supported by [`VisionFileOrFramePipeline`].
#[derive(Debug, Clone)]
pub enum VisionRawInput {
    ImageFile(PathBuf),
    RgbFrame(RgbImageFrame),
    VideoClip(Vec<RgbImageFrame>),
}

/// Real multi-resolution, view-tolerant image & video front-end pipeline.
/// Uses [`NeuralPerceptualEncoders`] (`VisionEncoder512`) when loaded for `dim`, falling back
/// transparently to the `96d` descriptor + `raw_features` pipeline otherwise.
#[derive(Debug, Clone, Default)]
pub struct VisionFileOrFramePipeline {
    neural: Option<NeuralPerceptualEncoders>,
}

impl VisionFileOrFramePipeline {
    pub fn new() -> Self {
        Self { neural: None }
    }

    /// Constructs a pipeline backed by pre-loaded neural perceptual encoders.
    pub fn with_neural(encoders: NeuralPerceptualEncoders) -> Self {
        Self {
            neural: Some(encoders),
        }
    }

    /// Returns `true` if a loaded neural vision encoder matches `dim`.
    pub fn is_neural_active(&self, dim: usize) -> bool {
        self.neural
            .as_ref()
            .is_some_and(|e| e.has_vision() && e.dim() == dim)
    }

    /// Decodes an image file (`.png`/`.jpg`/`.jpeg`/`.ppm`) and encodes a perceptual [`SensoryFrame`].
    pub fn encode_file(&self, path: &Path, dim: usize) -> Result<SensoryFrame, WorkspaceError> {
        let frame = RgbImageFrame::from_file(path)?;
        self.encode_captioned_frame(&frame, None, Some(path), dim)
    }

    /// Encodes an [`RgbImageFrame`] into a [`ModalityId::vision()`] [`SensoryFrame`].
    pub fn encode_rgb_frame(
        &self,
        frame: &RgbImageFrame,
        dim: usize,
    ) -> Result<SensoryFrame, WorkspaceError> {
        self.encode_captioned_frame(frame, None, None, dim)
    }

    /// Encodes an [`RgbImageFrame`] with an optional linguistic caption into a [`SensoryFrame`].
    pub fn encode_captioned(
        &self,
        frame: &RgbImageFrame,
        caption: Option<(LanguageTag, String)>,
        dim: usize,
    ) -> Result<SensoryFrame, WorkspaceError> {
        self.encode_captioned_frame(frame, caption, None, dim)
    }

    /// Encodes a sequence of video frames into a [`ModalityId::video()`] [`SensoryFrame`].
    pub fn encode_video_clip(
        &self,
        frames: &[RgbImageFrame],
        dim: usize,
    ) -> Result<SensoryFrame, WorkspaceError> {
        if frames.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "video clip cannot be empty".to_string(),
            ));
        }
        let max_sampled = 12usize;
        let step = (frames.len() / max_sampled).max(1);
        let mut sampled_indices: Vec<usize> = (0..frames.len()).step_by(step).collect();
        if sampled_indices.len() > max_sampled {
            sampled_indices.truncate(max_sampled);
        }

        if let Some(enc) = self
            .neural
            .as_ref()
            .filter(|e| e.has_vision() && e.dim() == dim)
        {
            let sampled_frames: Vec<RgbImageFrame> = sampled_indices
                .iter()
                .filter_map(|&idx| frames.get(idx).cloned())
                .collect();
            if sampled_frames.len() >= 4 && enc.has_temporal_vision() {
                if let Some(outcome) = enc.encode_video_clip_spatial_temporal(&sampled_frames)? {
                    let mut slots = Vec::with_capacity(2);
                    slots.push(outcome.pred_next_slot);
                    if let Some(vel_slot) = outcome.velocity_slot {
                        slots.push(vel_slot);
                    }
                    let slot_boxes = vec![[0.0, 0.0, 1.0, 1.0]; slots.len()];
                    return Ok(SensoryFrame {
                        modality: ModalityId::video(),
                        embedding: outcome.clip_embedding,
                        raw_features: None,
                        text: None,
                        salience: outcome.salience,
                        source_summary: Some(format!(
                            "VideoSpatialTemporalClip(frames={}, surprise={:.3})",
                            frames.len(),
                            outcome.predictive_surprise
                        )),
                        is_imagination: false,
                        slots,
                        slot_boxes,
                    });
                }
            }
            if let Some(frame_embs) = enc.encode_rgb_batch(&sampled_frames)? {
                if !frame_embs.is_empty() {
                    let mut mean_vec = vec![0.0f32; dim];
                    for emb in &frame_embs {
                        for (dst, &src) in mean_vec.iter_mut().zip(emb.iter()) {
                            *dst += src;
                        }
                    }
                    let inv = 1.0 / (frame_embs.len() as f32);
                    for v in &mut mean_vec {
                        *v *= inv;
                    }
                    let base_emb = l2_normalize(&mean_vec);
                    let embedding = if frame_embs.len() >= 2 {
                        let first = l2_normalize(&frame_embs[0]);
                        let last = l2_normalize(&frame_embs[frame_embs.len() - 1]);
                        let delta = encode_motion_delta(&first, &last);
                        if l2_norm(&delta) < 1e-5 {
                            base_emb
                        } else {
                            let w = 0.20f32;
                            let mixed: Vec<f32> = base_emb
                                .iter()
                                .zip(delta.iter())
                                .map(|(b, d)| (1.0 - w) * b + w * d)
                                .collect();
                            l2_normalize(&mixed)
                        }
                    } else {
                        base_emb
                    };
                    return Ok(SensoryFrame {
                        modality: ModalityId::video(),
                        embedding,
                        raw_features: None,
                        text: None,
                        salience: 1.0,
                        source_summary: Some(format!("VideoNeuralClip(frames={})", frames.len())),
                        is_imagination: false,
                        slots: Vec::new(),
                        slot_boxes: Vec::new(),
                    });
                }
            }
        }

        let mut acc = vec![0.0f32; PERCEPTUAL_VISION_FEAT_DIM];
        let mut prev_lum: Option<Vec<f32>> = None;
        let mut motion_energy = 0.0f32;
        let mut motion_pairs = 0usize;

        for &idx in &sampled_indices {
            if let Some(frame) = frames.get(idx) {
                let feat = extract_vision_descriptor_96(frame);
                for (dst, &src) in acc.iter_mut().zip(feat.iter()) {
                    *dst += src;
                }
                let rgb32 = resize_center_crop_rgb(frame, 1.0, 32, 32);
                let lum = rgb_to_luminance(&rgb32);
                if let Some(ref prev) = prev_lum {
                    let diff: f32 = lum
                        .iter()
                        .zip(prev.iter())
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f32>()
                        / (lum.len().max(1) as f32);
                    motion_energy += diff;
                    motion_pairs += 1;
                }
                prev_lum = Some(lum);
            }
        }
        let inv = 1.0 / (sampled_indices.len().max(1) as f32);
        for v in &mut acc {
            *v *= inv;
        }
        if motion_pairs > 0 {
            let mean_motion = motion_energy / (motion_pairs as f32);
            // Modulate the temporal motion summary into the last crop smoothness slot cleanly.
            if let Some(last) = acc.last_mut() {
                *last += ((mean_motion - 0.08) * 3.0).clamp(-0.6, 0.6);
            }
        }
        let raw_features = l2_normalize(&acc);
        let modality = ModalityId::video();
        let base_emb = project_perceptual_base(&modality, &raw_features, dim)?;
        let embedding = if sampled_indices.len() >= 2 {
            if let (Some(first_idx), Some(last_idx)) =
                (sampled_indices.first().copied(), sampled_indices.last().copied())
            {
                if let (Some(first_f), Some(last_f)) = (frames.get(first_idx), frames.get(last_idx))
                {
                    let first_feat = l2_normalize(&extract_vision_descriptor_96(first_f));
                    let last_feat = l2_normalize(&extract_vision_descriptor_96(last_f));
                    let first_emb = project_perceptual_base(&modality, &first_feat, dim)?;
                    let last_emb = project_perceptual_base(&modality, &last_feat, dim)?;
                    let delta = encode_motion_delta(&first_emb, &last_emb);
                    if l2_norm(&delta) < 1e-5 {
                        base_emb
                    } else {
                        let w = 0.20f32;
                        let mixed: Vec<f32> = base_emb
                            .iter()
                            .zip(delta.iter())
                            .map(|(b, d)| (1.0 - w) * b + w * d)
                            .collect();
                        l2_normalize(&mixed)
                    }
                } else {
                    base_emb
                }
            } else {
                base_emb
            }
        } else {
            base_emb
        };
        Ok(SensoryFrame {
            modality,
            embedding,
            raw_features: Some(raw_features),
            text: None,
            salience: 1.0,
            source_summary: Some(format!("VideoClip(frames={})", frames.len())),
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        })
    }

    fn encode_captioned_frame(
        &self,
        frame: &RgbImageFrame,
        caption: Option<(LanguageTag, String)>,
        path: Option<&Path>,
        dim: usize,
    ) -> Result<SensoryFrame, WorkspaceError> {
        let modality = ModalityId::vision();
        let format_summary = |neural: bool| match path {
            Some(p) => format!(
                "{}({}x{}, {})",
                if neural {
                    "VisionNeuralFile"
                } else {
                    "VisionFile"
                },
                frame.width,
                frame.height,
                p.file_name().and_then(|s| s.to_str()).unwrap_or("image")
            ),
            None => format!(
                "{}({}x{})",
                if neural {
                    "VisionNeuralRgb"
                } else {
                    "VisionRgb"
                },
                frame.width,
                frame.height
            ),
        };

        if let Some(enc) = self
            .neural
            .as_ref()
            .filter(|e| e.has_vision() && e.dim() == dim)
        {
            if let Some((raw_emb, slots)) = enc.encode_rgb_frame_with_slots(frame)? {
                let slot_boxes = vec![[0.0, 0.0, 1.0, 1.0]; slots.len()];
                return Ok(SensoryFrame {
                    modality,
                    embedding: l2_normalize(&raw_emb),
                    raw_features: None,
                    text: caption,
                    salience: 1.0,
                    source_summary: Some(format_summary(true)),
                    is_imagination: false,
                    slots,
                    slot_boxes,
                });
            }
        }

        let raw_features = extract_vision_descriptor_96(frame);
        let embedding = project_perceptual_base(&modality, &raw_features, dim)?;
        Ok(SensoryFrame {
            modality,
            embedding,
            raw_features: Some(raw_features),
            text: caption,
            salience: 1.0,
            source_summary: Some(format_summary(false)),
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        })
    }
}

impl InputPipeline for VisionFileOrFramePipeline {
    type RawInput = VisionRawInput;

    fn modality(&self) -> ModalityId {
        ModalityId::vision()
    }

    fn encode_frame(&self, raw: Self::RawInput, dim: usize) -> Result<SensoryFrame, WorkspaceError> {
        match raw {
            VisionRawInput::ImageFile(path) => self.encode_file(&path, dim),
            VisionRawInput::RgbFrame(frame) => self.encode_rgb_frame(&frame, dim),
            VisionRawInput::VideoClip(frames) => self.encode_video_clip(&frames, dim),
        }
    }
}

/// Geometry mapping produced by [`resize_letterbox_area_rgb`], allowing exact
/// roundtrip conversion between letterboxed destination coordinates and native source pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxMapping {
    pub src_w: u32,
    pub src_h: u32,
    pub dst_w: usize,
    pub dst_h: usize,
    pub scale: f32,
    pub pad_x: usize,
    pub pad_y: usize,
    pub content_w: usize,
    pub content_h: usize,
}

impl LetterboxMapping {
    /// Maps a destination pixel coordinate `(dx, dy)` back into native source pixel coordinates.
    pub fn dst_to_src(&self, dx: f32, dy: f32) -> (f32, f32) {
        let inv_s = if self.scale > 1e-6 {
            1.0 / self.scale
        } else {
            1.0
        };
        let sx = ((dx - self.pad_x as f32) * inv_s).clamp(0.0, self.src_w.max(1) as f32);
        let sy = ((dy - self.pad_y as f32) * inv_s).clamp(0.0, self.src_h.max(1) as f32);
        (sx, sy)
    }

    /// Maps a native source pixel coordinate `(sx, sy)` into letterboxed destination coordinates.
    pub fn src_to_dst(&self, sx: f32, sy: f32) -> (f32, f32) {
        let dx = (self.pad_x as f32 + sx * self.scale).clamp(0.0, self.dst_w.max(1) as f32);
        let dy = (self.pad_y as f32 + sy * self.scale).clamp(0.0, self.dst_h.max(1) as f32);
        (dx, dy)
    }
}

/// Axis-aligned pixel rectangle in native source-frame coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PixelRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl PixelRect {
    /// Clamps this rectangle to fit cleanly within `[0..frame_w, 0..frame_h]`.
    pub fn clamp_to(&self, frame_w: u32, frame_h: u32) -> PixelRect {
        if frame_w == 0 || frame_h == 0 {
            return PixelRect {
                x: 0,
                y: 0,
                w: 0,
                h: 0,
            };
        }
        let x = self.x.min(frame_w.saturating_sub(1));
        let y = self.y.min(frame_h.saturating_sub(1));
        let max_w = frame_w.saturating_sub(x).max(1);
        let max_h = frame_h.saturating_sub(y).max(1);
        let w = self.w.clamp(1, max_w);
        let h = self.h.clamp(1, max_h);
        PixelRect { x, y, w, h }
    }

    /// Converts this pixel rect into normalized `[x, y, w, h]` coordinates in `0.0..=1.0`.
    pub fn to_normalized(&self, frame_w: u32, frame_h: u32) -> [f32; 4] {
        let fw = frame_w.max(1) as f32;
        let fh = frame_h.max(1) as f32;
        [
            (self.x as f32 / fw).clamp(0.0, 1.0),
            (self.y as f32 / fh).clamp(0.0, 1.0),
            (self.w as f32 / fw).clamp(0.0, 1.0),
            (self.h as f32 / fh).clamp(0.0, 1.0),
        ]
    }

    /// Converts normalized `[x, y, w, h]` coordinates into a clamped pixel rectangle.
    pub fn from_normalized(norm: [f32; 4], frame_w: u32, frame_h: u32) -> PixelRect {
        let fw = frame_w.max(1) as f32;
        let fh = frame_h.max(1) as f32;
        let x = (norm[0].clamp(0.0, 1.0) * fw).floor() as u32;
        let y = (norm[1].clamp(0.0, 1.0) * fh).floor() as u32;
        let w = (norm[2].clamp(0.0, 1.0) * fw).round().max(1.0) as u32;
        let h = (norm[3].clamp(0.0, 1.0) * fh).round().max(1.0) as u32;
        PixelRect { x, y, w, h }.clamp_to(frame_w, frame_h)
    }

    /// Maps a resized crop pixel coordinate `(dx, dy)` back into native source pixel coordinates.
    pub fn dst_to_src(&self, dx: f32, dy: f32, dst_w: usize, dst_h: usize) -> (f32, f32) {
        let sx = self.x as f32 + dx * (self.w as f32) / (dst_w.max(1) as f32);
        let sy = self.y as f32 + dy * (self.h as f32) / (dst_h.max(1) as f32);
        (sx, sy)
    }
}

/// Samples a rectangular region `[sx0, sx1) x [sy0, sy1)` from `frame` in `[0.0, 1.0]` RGB.
/// Uses exact area-weighted integration when downscaling so thin `1 px` edges/lines are never
/// dropped or aliased, exact lookup on aligned `1:1` pixels, and bilinear interpolation when upscaling.
pub(crate) fn sample_area_or_bilinear_rgb(
    frame: &RgbImageFrame,
    sx0: f32,
    sy0: f32,
    sx1: f32,
    sy1: f32,
) -> [f32; 3] {
    let sw = frame.width as usize;
    let sh = frame.height as usize;
    if sw == 0 || sh == 0 || frame.rgb.len() < 3 {
        return [0.0; 3];
    }
    let bw = (sx1 - sx0).max(1e-6);
    let bh = (sy1 - sy0).max(1e-6);
    let inv255 = 1.0f32 / 255.0;

    // Aligned 1:1 exact pixel lookup.
    if (bw - 1.0).abs() < 1e-4 && (bh - 1.0).abs() < 1e-4 {
        let ix = sx0.round() as isize;
        let iy = sy0.round() as isize;
        if (sx0 - ix as f32).abs() < 1e-4
            && (sy0 - iy as f32).abs() < 1e-4
            && ix >= 0
            && iy >= 0
            && (ix as usize) < sw
            && (iy as usize) < sh
        {
            let base = ((iy as usize) * sw + (ix as usize)) * 3;
            if base + 2 < frame.rgb.len() {
                return [
                    frame.rgb[base] as f32 * inv255,
                    frame.rgb[base + 1] as f32 * inv255,
                    frame.rgb[base + 2] as f32 * inv255,
                ];
            }
        }
    }

    // Area-weighted box integration when downscaling along either axis.
    if bw > 1.0 || bh > 1.0 {
        let cx0 = sx0.clamp(0.0, sw as f32);
        let cy0 = sy0.clamp(0.0, sh as f32);
        let cx1 = sx1.clamp(cx0, sw as f32);
        let cy1 = sy1.clamp(cy0, sh as f32);
        if cx1 > cx0 && cy1 > cy0 {
            let x_start = (cx0.floor() as usize).min(sw - 1);
            let x_end = ((cx1.ceil() as usize).min(sw)).max(x_start + 1);
            let y_start = (cy0.floor() as usize).min(sh - 1);
            let y_end = ((cy1.ceil() as usize).min(sh)).max(y_start + 1);
            let mut acc = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for py in y_start..y_end {
                let wy = (cy1.min((py + 1) as f32) - cx_max(cy0, py as f32)).max(0.0);
                if wy <= 0.0 {
                    continue;
                }
                let row_off = py * sw;
                for px in x_start..x_end {
                    let wx = (cx1.min((px + 1) as f32) - cx_max(cx0, px as f32)).max(0.0);
                    let w = wx * wy;
                    if w <= 0.0 {
                        continue;
                    }
                    let base = (row_off + px) * 3;
                    if base + 2 < frame.rgb.len() {
                        acc[0] += frame.rgb[base] as f32 * w;
                        acc[1] += frame.rgb[base + 1] as f32 * w;
                        acc[2] += frame.rgb[base + 2] as f32 * w;
                        w_sum += w;
                    }
                }
            }
            if w_sum > 0.0 {
                let norm = inv255 / w_sum;
                return [acc[0] * norm, acc[1] * norm, acc[2] * norm];
            }
        }
    }

    // Bilinear interpolation at box center for upscaling / sub-pixel crops.
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    let fx = (((sx0 + sx1) * 0.5) - 0.5).clamp(0.0, max_x);
    let fy = (((sy0 + sy1) * 0.5) - 0.5).clamp(0.0, max_y);
    let x0 = (fx.floor() as usize).min(sw - 1);
    let x1 = (x0 + 1).min(sw - 1);
    let y0 = (fy.floor() as usize).min(sh - 1);
    let y1 = (y0 + 1).min(sh - 1);
    let wx = fx - x0 as f32;
    let wy = fy - y0 as f32;
    let i00 = (y0 * sw + x0) * 3;
    let i10 = (y0 * sw + x1) * 3;
    let i01 = (y1 * sw + x0) * 3;
    let i11 = (y1 * sw + x1) * 3;
    let mut out = [0.0f32; 3];
    for (c, slot) in out.iter_mut().enumerate() {
        let v00 = frame.rgb.get(i00 + c).copied().unwrap_or(0) as f32;
        let v10 = frame.rgb.get(i10 + c).copied().unwrap_or(0) as f32;
        let v01 = frame.rgb.get(i01 + c).copied().unwrap_or(0) as f32;
        let v11 = frame.rgb.get(i11 + c).copied().unwrap_or(0) as f32;
        let top = v00 * (1.0 - wx) + v10 * wx;
        let bot = v01 * (1.0 - wx) + v11 * wx;
        *slot = (top * (1.0 - wy) + bot * wy) * inv255;
    }
    out
}

#[inline]
fn cx_max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Resizes `frame` into `dst_w x dst_h` HWC floats (`[0.0, 1.0]`) preserving aspect ratio via
/// centered letterboxing (padded with ImageNet RGB mean `[0.485, 0.456, 0.406]`) and anti-aliased
/// area-weighted downsampling so thin `1 px` edges/text remain visible.
pub fn resize_letterbox_area_rgb(
    frame: &RgbImageFrame,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<f32>, LetterboxMapping) {
    let sw = frame.width.max(1) as f32;
    let sh = frame.height.max(1) as f32;
    let dw = dst_w.max(1);
    let dh = dst_h.max(1);
    let scale = (dw as f32 / sw).min(dh as f32 / sh);
    let content_w = ((sw * scale).round() as usize).clamp(1, dw);
    let content_h = ((sh * scale).round() as usize).clamp(1, dh);
    let pad_x = (dw - content_w) / 2;
    let pad_y = (dh - content_h) / 2;

    let pad_rgb = [0.485f32, 0.456f32, 0.406f32];
    let mut out = vec![0.0f32; dw * dh * 3];
    for idx in 0..(dw * dh) {
        let base = idx * 3;
        out[base] = pad_rgb[0];
        out[base + 1] = pad_rgb[1];
        out[base + 2] = pad_rgb[2];
    }

    let step_x = sw / (content_w as f32);
    let step_y = sh / (content_h as f32);
    for dy in 0..content_h {
        let sy0 = dy as f32 * step_y;
        let sy1 = (dy + 1) as f32 * step_y;
        let dst_row = (pad_y + dy) * dw;
        for dx in 0..content_w {
            let sx0 = dx as f32 * step_x;
            let sx1 = (dx + 1) as f32 * step_x;
            let px = sample_area_or_bilinear_rgb(frame, sx0, sy0, sx1, sy1);
            let base = (dst_row + pad_x + dx) * 3;
            out[base] = px[0];
            out[base + 1] = px[1];
            out[base + 2] = px[2];
        }
    }

    let mapping = LetterboxMapping {
        src_w: frame.width,
        src_h: frame.height,
        dst_w: dw,
        dst_h: dh,
        scale,
        pad_x,
        pad_y,
        content_w,
        content_h,
    };
    (out, mapping)
}

/// Crops `rect` from the native full-resolution `frame` *before* resizing into `dst_w x dst_h`
/// HWC floats (`[0.0, 1.0]`), returning both the resized pixels and the clamped source rect.
pub fn crop_roi_rgb(
    frame: &RgbImageFrame,
    rect: PixelRect,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<f32>, PixelRect) {
    let clamped = rect.clamp_to(frame.width, frame.height);
    let dw = dst_w.max(1);
    let dh = dst_h.max(1);
    let mut out = vec![0.0f32; dw * dh * 3];
    if clamped.w == 0 || clamped.h == 0 {
        return (out, clamped);
    }
    let rx0 = clamped.x as f32;
    let ry0 = clamped.y as f32;
    let step_x = clamped.w as f32 / dw as f32;
    let step_y = clamped.h as f32 / dh as f32;
    for dy in 0..dh {
        let sy0 = ry0 + dy as f32 * step_y;
        let sy1 = ry0 + (dy + 1) as f32 * step_y;
        let row = dy * dw;
        for dx in 0..dw {
            let sx0 = rx0 + dx as f32 * step_x;
            let sx1 = rx0 + (dx + 1) as f32 * step_x;
            let px = sample_area_or_bilinear_rgb(frame, sx0, sy0, sx1, sy1);
            let base = (row + dx) * 3;
            out[base] = px[0];
            out[base + 1] = px[1];
            out[base + 2] = px[2];
        }
    }
    (out, clamped)
}

/// Lightweight grid-based dirty-rectangle detector for skipping unchanged image regions.
#[derive(Debug, Clone)]
pub struct FrameDiffGrid {
    grid_w: usize,
    grid_h: usize,
    diff_thresh: f32,
    prev_cells: Vec<[f32; 3]>,
    prev_dims: (u32, u32),
}

impl FrameDiffGrid {
    pub fn new(grid_w: usize, grid_h: usize, diff_thresh: f32) -> Self {
        Self {
            grid_w: grid_w.max(1),
            grid_h: grid_h.max(1),
            diff_thresh: diff_thresh.clamp(0.001, 1.0),
            prev_cells: Vec::new(),
            prev_dims: (0, 0),
        }
    }

    pub fn reset(&mut self) {
        self.prev_cells.clear();
        self.prev_dims = (0, 0);
    }

    fn compute_cells(&self, frame: &RgbImageFrame) -> Vec<[f32; 3]> {
        let n = self.grid_w * self.grid_h;
        let mut cells = vec![[0.0f32; 3]; n];
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w == 0 || h == 0 {
            return cells;
        }
        let inv255 = 1.0f32 / 255.0;
        for gy in 0..self.grid_h {
            let y0 = (gy * h) / self.grid_h;
            let y1 = (((gy + 1) * h) / self.grid_h).max(y0 + 1).min(h);
            let step_y = ((y1 - y0) / 6).max(1);
            for gx in 0..self.grid_w {
                let x0 = (gx * w) / self.grid_w;
                let x1 = (((gx + 1) * w) / self.grid_w).max(x0 + 1).min(w);
                let step_x = ((x1 - x0) / 6).max(1);
                let mut acc = [0.0f32; 3];
                let mut cnt = 0.0f32;
                let mut py = y0;
                while py < y1 {
                    let row_off = py * w;
                    let mut px = x0;
                    while px < x1 {
                        let base = (row_off + px) * 3;
                        if base + 2 < frame.rgb.len() {
                            acc[0] += frame.rgb[base] as f32 * inv255;
                            acc[1] += frame.rgb[base + 1] as f32 * inv255;
                            acc[2] += frame.rgb[base + 2] as f32 * inv255;
                            cnt += 1.0;
                        }
                        px += step_x;
                    }
                    py += step_y;
                }
                if cnt > 0.0 {
                    cells[gy * self.grid_w + gx] = [acc[0] / cnt, acc[1] / cnt, acc[2] / cnt];
                }
            }
        }
        cells
    }

    /// Updates internal baseline and returns up to `max_rects` bounding rectangles covering
    /// changed grid cells, sorted by total change magnitude (descending). On the first frame
    /// or after a resolution change, establishes baseline and returns an empty list.
    pub fn update_and_dirty_rects(
        &mut self,
        frame: &RgbImageFrame,
        max_rects: usize,
    ) -> Vec<PixelRect> {
        let cells = self.compute_cells(frame);
        let dims = (frame.width, frame.height);
        if self.prev_cells.len() != cells.len() || self.prev_dims != dims {
            self.prev_cells = cells;
            self.prev_dims = dims;
            return Vec::new();
        }
        let n = self.grid_w * self.grid_h;
        let mut diffs = vec![0.0f32; n];
        let mut dirty = vec![false; n];
        for i in 0..n {
            let l1 = ((cells[i][0] - self.prev_cells[i][0]).abs()
                + (cells[i][1] - self.prev_cells[i][1]).abs()
                + (cells[i][2] - self.prev_cells[i][2]).abs())
                / 3.0;
            diffs[i] = l1;
            dirty[i] = l1 >= self.diff_thresh;
        }
        self.prev_cells = cells;
        if max_rects == 0 || !dirty.iter().any(|&d| d) {
            return Vec::new();
        }

        // 4-connected components of dirty grid cells -> bounding PixelRects.
        let mut visited = vec![false; n];
        let mut rects: Vec<(f32, PixelRect)> = Vec::new();
        let w = frame.width as usize;
        let h = frame.height as usize;
        for start in 0..n {
            if !dirty[start] || visited[start] {
                continue;
            }
            let mut stack = vec![start];
            visited[start] = true;
            let mut min_gx = self.grid_w;
            let mut max_gx = 0usize;
            let mut min_gy = self.grid_h;
            let mut max_gy = 0usize;
            let mut mag = 0.0f32;
            while let Some(idx) = stack.pop() {
                let gx = idx % self.grid_w;
                let gy = idx / self.grid_w;
                min_gx = min_gx.min(gx);
                max_gx = max_gx.max(gx);
                min_gy = min_gy.min(gy);
                max_gy = max_gy.max(gy);
                mag += diffs[idx];
                if gx > 0 {
                    let nb = idx - 1;
                    if dirty[nb] && !visited[nb] {
                        visited[nb] = true;
                        stack.push(nb);
                    }
                }
                if gx + 1 < self.grid_w {
                    let nb = idx + 1;
                    if dirty[nb] && !visited[nb] {
                        visited[nb] = true;
                        stack.push(nb);
                    }
                }
                if gy > 0 {
                    let nb = idx - self.grid_w;
                    if dirty[nb] && !visited[nb] {
                        visited[nb] = true;
                        stack.push(nb);
                    }
                }
                if gy + 1 < self.grid_h {
                    let nb = idx + self.grid_w;
                    if dirty[nb] && !visited[nb] {
                        visited[nb] = true;
                        stack.push(nb);
                    }
                }
            }
            let x0 = (min_gx * w) / self.grid_w;
            let y0 = (min_gy * h) / self.grid_h;
            let x1 = (((max_gx + 1) * w) / self.grid_w).max(x0 + 1).min(w);
            let y1 = (((max_gy + 1) * h) / self.grid_h).max(y0 + 1).min(h);
            rects.push((
                mag,
                PixelRect {
                    x: x0 as u32,
                    y: y0 as u32,
                    w: (x1 - x0) as u32,
                    h: (y1 - y0) as u32,
                },
            ));
        }
        rects.sort_by(|a, b| b.0.total_cmp(&a.0));
        rects.into_iter().take(max_rects).map(|(_, r)| r).collect()
    }
}

pub(crate) fn resize_center_crop_rgb(
    frame: &RgbImageFrame,
    crop_frac: f32,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let sw = frame.width as f32;
    let sh = frame.height as f32;
    let frac = crop_frac.clamp(0.2, 1.0);
    let cw = sw * frac;
    let ch = sh * frac;
    let x0 = (sw - cw) * 0.5;
    let y0 = (sh - ch) * 0.5;

    let max_x = (frame.width.saturating_sub(1)) as usize;
    let max_y = (frame.height.saturating_sub(1)) as usize;
    let w_usize = frame.width as usize;

    let mut out = Vec::with_capacity(dst_w * dst_h * 3);
    for dy in 0..dst_h {
        let fy = if dst_h > 1 {
            (dy as f32) / ((dst_h - 1) as f32)
        } else {
            0.5
        };
        let sy = (y0 + fy * (ch - 1.0).max(0.0)).clamp(0.0, max_y as f32);
        let y_lo = (sy.floor() as usize).min(max_y);
        let y_hi = (y_lo + 1).min(max_y);
        let wy = sy - (y_lo as f32);

        for dx in 0..dst_w {
            let fx = if dst_w > 1 {
                (dx as f32) / ((dst_w - 1) as f32)
            } else {
                0.5
            };
            let sx = (x0 + fx * (cw - 1.0).max(0.0)).clamp(0.0, max_x as f32);
            let x_lo = (sx.floor() as usize).min(max_x);
            let x_hi = (x_lo + 1).min(max_x);
            let wx = sx - (x_lo as f32);

            let i00 = (y_lo * w_usize + x_lo) * 3;
            let i10 = (y_lo * w_usize + x_hi) * 3;
            let i01 = (y_hi * w_usize + x_lo) * 3;
            let i11 = (y_hi * w_usize + x_hi) * 3;

            for c in 0..3 {
                let v00 = frame.rgb.get(i00 + c).copied().unwrap_or(0) as f32;
                let v10 = frame.rgb.get(i10 + c).copied().unwrap_or(0) as f32;
                let v01 = frame.rgb.get(i01 + c).copied().unwrap_or(0) as f32;
                let v11 = frame.rgb.get(i11 + c).copied().unwrap_or(0) as f32;
                let top = v00 * (1.0 - wx) + v10 * wx;
                let bot = v01 * (1.0 - wx) + v11 * wx;
                out.push((top * (1.0 - wy) + bot * wy) / 255.0);
            }
        }
    }
    out
}

fn rgb_to_luminance(rgb: &[f32]) -> Vec<f32> {
    rgb.as_chunks::<3>()
        .0
        .iter()
        .map(|px| 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2])
        .collect()
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let s = if max_c > 1e-6 { delta / max_c } else { 0.0 };
    let h = if delta <= 1e-6 {
        0.0
    } else if (max_c - r).abs() <= 1e-6 {
        ((g - b) / delta).rem_euclid(6.0) / 6.0
    } else if (max_c - g).abs() <= 1e-6 {
        (((b - r) / delta) + 2.0) / 6.0
    } else {
        (((r - g) / delta) + 4.0) / 6.0
    };
    (h.clamp(0.0, 0.9999), s.clamp(0.0, 1.0), max_c.clamp(0.0, 1.0))
}

fn z_score_luminance(lum: &[f32]) -> Vec<f32> {
    if lum.is_empty() {
        return Vec::new();
    }
    let n = lum.len() as f32;
    let mean = lum.iter().sum::<f32>() / n;
    let var = lum
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    let std = var.sqrt().max(0.05);
    lum.iter().map(|&v| (v - mean) / std).collect()
}

fn sobel_orientation_bins_and_grad(lum_z: &[f32], w: usize, h: usize) -> ([f32; 8], Vec<f32>) {
    let mut bins = [0.0f32; 8];
    let mut grads = vec![0.0f32; w * h];
    if w < 3 || h < 3 {
        return (bins, grads);
    }
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let p = |px: usize, py: usize| lum_z[py * w + px];
            let gx = -p(x - 1, y - 1) + p(x + 1, y - 1) - 2.0 * p(x - 1, y) + 2.0 * p(x + 1, y)
                - p(x - 1, y + 1)
                + p(x + 1, y + 1);
            let gy = -p(x - 1, y - 1) - 2.0 * p(x, y - 1) - p(x + 1, y - 1)
                + p(x - 1, y + 1)
                + 2.0 * p(x, y + 1)
                + p(x + 1, y + 1);
            let mag = (gx * gx + gy * gy).sqrt();
            grads[y * w + x] = mag;
            if mag > 0.08 {
                let angle = gy.atan2(gx).rem_euclid(PI);
                let bin = ((angle / PI) * 8.0).floor() as usize % 8;
                bins[bin] += mag;
            }
        }
    }
    (bins, grads)
}

fn crop_structural_stats(frame: &RgbImageFrame, crop_frac: f32) -> [f32; 6] {
    let rgb = resize_center_crop_rgb(frame, crop_frac, 32, 32);
    let lum = rgb_to_luminance(&rgb);
    let lum_z = z_score_luminance(&lum);
    let (_, grads) = sobel_orientation_bins_and_grad(&lum_z, 32, 32);

    let mut chrom_sum = 0.0f32;
    let mut grad_sum = 0.0f32;
    let mut inner_grad = 0.0f32;
    let mut inner_cnt = 0.0f32;
    let mut outer_grad = 0.0f32;
    let mut outer_cnt = 0.0f32;
    let mut in_rg = 0.0f32;
    let mut in_by = 0.0f32;
    let mut out_rg = 0.0f32;
    let mut out_by = 0.0f32;
    let mut lum_hist = [0.0f32; 8];

    for y in 0..32usize {
        for x in 0..32usize {
            let idx = y * 32 + x;
            let r = rgb[idx * 3];
            let g = rgb[idx * 3 + 1];
            let b = rgb[idx * 3 + 2];
            let s = r + g + b + 0.15;
            let rg = (r - g) / s;
            let by = (0.5 * (r + g) - b) / s;
            chrom_sum += rg.abs() + by.abs();
            let gm = grads[idx];
            grad_sum += gm;

            let dx = ((x as f32) + 0.5) / 16.0 - 1.0;
            let dy = ((y as f32) + 0.5) / 16.0 - 1.0;
            let rad = (dx * dx + dy * dy).sqrt();
            if rad < 0.55 {
                inner_grad += gm;
                in_rg += rg;
                in_by += by;
                inner_cnt += 1.0;
            } else {
                outer_grad += gm;
                out_rg += rg;
                out_by += by;
                outer_cnt += 1.0;
            }
            let z01 = ((lum_z[idx] * 0.45).tanh() * 0.5 + 0.5).clamp(0.0, 0.9999);
            lum_hist[(z01 * 8.0) as usize] += 1.0;
        }
    }

    let n = 1024.0f32;
    let mean_chrom = chrom_sum / n - 0.18;
    let mean_grad = grad_sum / n - 0.55;
    let salience_diff =
        (inner_grad / inner_cnt.max(1.0)) - (outer_grad / outer_cnt.max(1.0));
    let fg_bg_dist = (((in_rg / inner_cnt.max(1.0)) - (out_rg / outer_cnt.max(1.0))).powi(2)
        + ((in_by / inner_cnt.max(1.0)) - (out_by / outer_cnt.max(1.0))).powi(2))
    .sqrt()
        - 0.08;

    let mut entropy = 0.0f32;
    for c in lum_hist {
        let p = c / n;
        if p > 1e-6 {
            entropy -= p * p.ln();
        }
    }
    let entropy_norm = entropy / (8.0f32.ln()) - 0.72;

    let mut lap_energy = 0.0f32;
    for y in 1..31usize {
        for x in 1..31usize {
            let center = lum_z[y * 32 + x];
            let avg4 = 0.25
                * (lum_z[y * 32 + x - 1]
                    + lum_z[y * 32 + x + 1]
                    + lum_z[(y - 1) * 32 + x]
                    + lum_z[(y + 1) * 32 + x]);
            lap_energy += (center - avg4).abs();
        }
    }
    let lap_norm = (lap_energy / 900.0) - 0.18;

    [
        mean_chrom,
        mean_grad * 0.35,
        salience_diff * 0.45,
        fg_bg_dist,
        entropy_norm,
        lap_norm,
    ]
}

/// Extracts a `96d` multi-resolution, view-tolerant, zero-mean normalized visual descriptor.
pub fn extract_vision_descriptor_96(frame: &RgbImageFrame) -> Vec<f32> {
    let rgb64 = resize_center_crop_rgb(frame, 1.0, 64, 64);
    let lum64 = rgb_to_luminance(&rgb64);
    let lum64_z = z_score_luminance(&lum64);

    // Block 1 (36d): Global & center-weighted foreground HSV histograms.
    let mut hue_global = [0.0f32; 12];
    let mut sat_global = [0.0f32; 6];
    let mut val_global = [0.0f32; 6];
    let mut hue_fg = [0.0f32; 12];

    // Block 2 (18d): 3 concentric radial rings (illumination-normalized chromaticity).
    let mut ring_sum = [[0.0f32; 3]; 3];
    let mut ring_sq = [[0.0f32; 3]; 3];
    let mut ring_cnt = [0.0f32; 3];

    for y in 0..64usize {
        for x in 0..64usize {
            let idx = y * 64 + x;
            let r = rgb64[idx * 3];
            let g = rgb64[idx * 3 + 1];
            let b = rgb64[idx * 3 + 2];
            let (h, s, _) = rgb_to_hsv(r, g, b);
            let h_bin = ((h * 12.0).floor() as usize).min(11);
            let s_bin = ((s * 6.0).floor() as usize).min(5);
            let v_rel = ((lum64_z[idx] * 0.5).tanh() * 0.5 + 0.5).clamp(0.0, 0.9999);
            let v_bin = ((v_rel * 6.0).floor() as usize).min(5);

            let dx = ((x as f32) + 0.5) / 32.0 - 1.0;
            let dy = ((y as f32) + 0.5) / 32.0 - 1.0;
            let rad2 = dx * dx + dy * dy;
            let fg_w = (-rad2 / (2.0 * 0.38 * 0.38)).exp();

            let color_w = s + 0.05;
            hue_global[h_bin] += color_w;
            sat_global[s_bin] += 1.0;
            val_global[v_bin] += 1.0;
            hue_fg[h_bin] += fg_w * (s + 0.08);

            let chrom_s = r + g + b + 0.15;
            let rg = (r - g) / chrom_s;
            let by = (0.5 * (r + g) - b) / chrom_s;
            let lc = lum64_z[idx] * 0.25;
            let rad = rad2.sqrt();
            let ring_idx = if rad < 0.35 {
                0
            } else if rad < 0.68 {
                1
            } else {
                2
            };
            ring_sum[ring_idx][0] += rg;
            ring_sum[ring_idx][1] += by;
            ring_sum[ring_idx][2] += lc;
            ring_sq[ring_idx][0] += rg * rg;
            ring_sq[ring_idx][1] += by * by;
            ring_sq[ring_idx][2] += lc * lc;
            ring_cnt[ring_idx] += 1.0;
        }
    }

    let mut ring_feats = Vec::with_capacity(18);
    for r_i in 0..3 {
        let cnt = ring_cnt[r_i].max(1.0);
        let m0 = ring_sum[r_i][0] / cnt;
        let m1 = ring_sum[r_i][1] / cnt;
        let m2 = ring_sum[r_i][2] / cnt;
        let s0 = (ring_sq[r_i][0] / cnt - m0 * m0).max(0.0).sqrt() - 0.10;
        let s1 = (ring_sq[r_i][1] / cnt - m1 * m1).max(0.0).sqrt() - 0.10;
        let s2 = (ring_sq[r_i][2] / cnt - m2 * m2).max(0.0).sqrt() - 0.20;
        ring_feats.extend_from_slice(&[m0, m1, m2, s0, s1, s2]);
    }

    // Block 3 (24d): Multi-scale Sobel edge orientations + patch texture variance.
    let (sobel64, grads64) = sobel_orientation_bins_and_grad(&lum64_z, 64, 64);
    let rgb32 = resize_center_crop_rgb(frame, 1.0, 32, 32);
    let lum32 = rgb_to_luminance(&rgb32);
    let lum32_z = z_score_luminance(&lum32);
    let (sobel32, grads32) = sobel_orientation_bins_and_grad(&lum32_z, 32, 32);

    // 4x4 grid (16x16 patches on 64x64) luminance variance + gradient density stats -> 8 dims.
    let mut patch_vars = Vec::with_capacity(16);
    let mut patch_grads = Vec::with_capacity(16);
    for py in 0..4usize {
        for px in 0..4usize {
            let mut sum = 0.0f32;
            let mut sq = 0.0f32;
            let mut g_sum = 0.0f32;
            for yy in (py * 16)..((py + 1) * 16) {
                for xx in (px * 16)..((px + 1) * 16) {
                    let v = lum64_z[yy * 64 + xx];
                    sum += v;
                    sq += v * v;
                    g_sum += grads64[yy * 64 + xx];
                }
            }
            let n = 256.0f32;
            let m = sum / n;
            patch_vars.push((sq / n - m * m).max(0.0));
            patch_grads.push(g_sum / n);
        }
    }
    let mean_pv = patch_vars.iter().sum::<f32>() / 16.0;
    let std_pv = (patch_vars.iter().map(|v| (v - mean_pv).powi(2)).sum::<f32>() / 16.0)
        .sqrt();
    let max_pv = patch_vars.iter().copied().fold(0.0f32, f32::max);
    let mean_pg = patch_grads.iter().sum::<f32>() / 16.0;
    let std_pg = (patch_grads.iter().map(|v| (v - mean_pg).powi(2)).sum::<f32>() / 16.0)
        .sqrt();

    let center_pg = (patch_grads[5] + patch_grads[6] + patch_grads[9] + patch_grads[10]) * 0.25;
    let border_pg = (patch_grads[0] + patch_grads[3] + patch_grads[12] + patch_grads[15]) * 0.25;
    let top_pg: f32 = patch_grads[0..8].iter().sum::<f32>() / 8.0;
    let bot_pg: f32 = patch_grads[8..16].iter().sum::<f32>() / 8.0;
    let fine_coarse_ratio =
        ((mean_pg / (grads32.iter().sum::<f32>() / 1024.0).max(0.1)) - 1.0).clamp(-1.0, 1.0);

    let texture_stats = [
        mean_pv - 0.55,
        std_pv - 0.22,
        max_pv - 1.0,
        mean_pg * 0.35 - 0.25,
        std_pg * 0.45 - 0.12,
        (center_pg - border_pg) * 0.40,
        (top_pg - bot_pg) * 0.40,
        fine_coarse_ratio,
    ];

    // Block 4 (18d): Multi-crop (full, 75%, 55%) structural descriptors.
    let mut multicrop = Vec::with_capacity(18);
    for &frac in &[1.0f32, 0.75, 0.55] {
        multicrop.extend_from_slice(&crop_structural_stats(frame, frac));
    }

    let mut feat = Vec::with_capacity(PERCEPTUAL_VISION_FEAT_DIM);
    push_zero_mean_block(&mut feat, &hue_global, 1.35);
    push_zero_mean_block(&mut feat, &sat_global, 0.85);
    push_zero_mean_block(&mut feat, &val_global, 0.65);
    push_zero_mean_block(&mut feat, &hue_fg, 1.25);
    push_signed_block(&mut feat, &ring_feats, 1.25);
    push_zero_mean_block(&mut feat, &sobel64, 1.00);
    push_zero_mean_block(&mut feat, &sobel32, 0.90);
    push_signed_block(&mut feat, &texture_stats, 0.85);
    push_signed_block(&mut feat, &multicrop, 0.80);

    debug_assert_eq!(feat.len(), PERCEPTUAL_VISION_FEAT_DIM);
    let norm = l2_normalize(&feat);
    if l2_norm(&norm) <= 1e-6 {
        let mut fallback = vec![0.0f32; PERCEPTUAL_VISION_FEAT_DIM];
        fallback[0] = 1.0;
        fallback
    } else {
        norm
    }
}

// ============================================================================
// Audio Spectrogram Perceptual Pipeline (64d)
// ============================================================================

/// Channel layout of a decoded PCM/float audio buffer (`M31`).
#[derive(Debug, Clone, PartialEq)]
pub enum AudioChannelLayout {
    Mono(Vec<f32>),
    Stereo { left: Vec<f32>, right: Vec<f32> },
}

/// Decoded audio buffer preserving mono or stereo channel layout (`M31`).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub layout: AudioChannelLayout,
}

impl AudioBuffer {
    /// Constructs a mono [`AudioBuffer`].
    pub fn mono(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self {
            sample_rate,
            layout: AudioChannelLayout::Mono(samples),
        }
    }

    /// Constructs a stereo [`AudioBuffer`], truncating to the shorter channel length if unequal.
    pub fn stereo(mut left: Vec<f32>, mut right: Vec<f32>, sample_rate: u32) -> Self {
        let n = left.len().min(right.len());
        left.truncate(n);
        right.truncate(n);
        Self {
            sample_rate,
            layout: AudioChannelLayout::Stereo { left, right },
        }
    }

    /// Returns `true` when this buffer carries distinct left and right stereo channels.
    pub fn is_stereo(&self) -> bool {
        matches!(self.layout, AudioChannelLayout::Stereo { .. })
    }

    /// Returns the number of audio sample frames per channel.
    pub fn num_frames(&self) -> usize {
        match &self.layout {
            AudioChannelLayout::Mono(s) => s.len(),
            AudioChannelLayout::Stereo { left, right } => left.len().min(right.len()),
        }
    }

    /// Returns a mono downmix (`0.5 * (L + R)` for stereo, cloned samples for mono).
    pub fn to_mono(&self) -> Vec<f32> {
        match &self.layout {
            AudioChannelLayout::Mono(s) => s.clone(),
            AudioChannelLayout::Stereo { left, right } => left
                .iter()
                .zip(right.iter())
                .map(|(&l, &r)| 0.5 * (l + r))
                .collect(),
        }
    }
}

/// Reads an uncompressed PCM (8/16/24/32-bit) or IEEE 32-bit float RIFF/WAVE file,
/// preserving mono (`1ch`) and stereo (`2ch`) layouts (`3+ch` is folded into stereo by
/// averaging even channels into left and odd channels into right).
pub fn read_wav_audio(path: &Path) -> Result<AudioBuffer, WorkspaceError> {
    let bytes = fs::read(path)
        .map_err(|e| WorkspaceError::Store(format!("failed reading WAV '{}': {e}", path.display())))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(WorkspaceError::Store(format!(
            "invalid RIFF/WAVE header in '{}'",
            path.display()
        )));
    }

    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(chunk_size).min(bytes.len());
        let chunk = &bytes[pos..end];
        if chunk_id == b"fmt " {
            if chunk.len() < 16 {
                return Err(WorkspaceError::Store("truncated WAV fmt chunk".to_string()));
            }
            let raw_fmt = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            audio_format = Some(if raw_fmt == 0xFFFE && chunk.len() >= 26 {
                u16::from_le_bytes([chunk[24], chunk[25]])
            } else {
                raw_fmt
            });
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
        }
        pos = end + (chunk_size % 2);
    }

    let fmt = audio_format.ok_or_else(|| WorkspaceError::Store("missing WAV fmt chunk".to_string()))?;
    let payload = data_slice.ok_or_else(|| WorkspaceError::Store("missing WAV data chunk".to_string()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "WAV channels and sample_rate must be positive".to_string(),
        ));
    }

    let bytes_per_sample = (bits_per_sample / 8).max(1) as usize;
    let frame_bytes = bytes_per_sample * (channels as usize);
    if frame_bytes == 0 || payload.len() < frame_bytes {
        return Err(WorkspaceError::Store("empty or truncated WAV sample data".to_string()));
    }
    let num_frames = payload.len() / frame_bytes;
    let decode_sample = |off: usize| -> Result<f32, WorkspaceError> {
        let sample = match (fmt, bits_per_sample) {
            (1, 8) => (payload[off] as f32 - 128.0) / 128.0,
            (1, 16) => {
                let v = i16::from_le_bytes([payload[off], payload[off + 1]]);
                (v as f32) / 32768.0
            }
            (1, 24) => {
                let sign = if (payload[off + 2] & 0x80) != 0 {
                    0xFFu8
                } else {
                    0x00u8
                };
                let v = i32::from_le_bytes([payload[off], payload[off + 1], payload[off + 2], sign]);
                (v as f32) / 8_388_608.0
            }
            (1, 32) => {
                let v = i32::from_le_bytes([
                    payload[off],
                    payload[off + 1],
                    payload[off + 2],
                    payload[off + 3],
                ]);
                (v as f32) / 2_147_483_648.0
            }
            (3, 32) => f32::from_le_bytes([
                payload[off],
                payload[off + 1],
                payload[off + 2],
                payload[off + 3],
            ]),
            _ => {
                return Err(WorkspaceError::Store(format!(
                    "unsupported WAV format={fmt} bits={bits_per_sample}"
                )));
            }
        };
        Ok(if sample.is_finite() { sample } else { 0.0 })
    };

    if channels == 1 {
        let mut mono = Vec::with_capacity(num_frames);
        for f in 0..num_frames {
            mono.push(decode_sample(f * frame_bytes)?);
        }
        return Ok(AudioBuffer::mono(mono, sample_rate));
    }

    let mut left = Vec::with_capacity(num_frames);
    let mut right = Vec::with_capacity(num_frames);
    if channels == 2 {
        for f in 0..num_frames {
            let base = f * frame_bytes;
            left.push(decode_sample(base)?);
            right.push(decode_sample(base + bytes_per_sample)?);
        }
    } else {
        let n_left = (channels as usize).div_ceil(2) as f32;
        let n_right = ((channels as usize) / 2).max(1) as f32;
        for f in 0..num_frames {
            let base = f * frame_bytes;
            let mut l_sum = 0.0f32;
            let mut r_sum = 0.0f32;
            for ch in 0..(channels as usize) {
                let s = decode_sample(base + ch * bytes_per_sample)?;
                if ch % 2 == 0 {
                    l_sum += s;
                } else {
                    r_sum += s;
                }
            }
            left.push(l_sum / n_left);
            right.push(r_sum / n_right);
        }
    }

    Ok(AudioBuffer::stereo(left, right, sample_rate))
}

/// Reads an uncompressed PCM (8/16/24/32-bit) or IEEE 32-bit float RIFF/WAVE file, downmixing
/// multi-channel recordings cleanly to mono `f32` samples in `[-1.0, 1.0]`.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32), WorkspaceError> {
    let buf = read_wav_audio(path)?;
    let sr = buf.sample_rate;
    Ok((buf.to_mono(), sr))
}

/// Writes mono `f32` samples (`[-1.0, 1.0]`) to a canonical 16-bit PCM RIFF/WAVE file.
pub fn write_wav_pcm16(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
) -> Result<(), WorkspaceError> {
    if sample_rate == 0 || samples.is_empty() {
        return Err(WorkspaceError::InvalidConfig(
            "cannot write empty WAV or zero sample rate".to_string(),
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| WorkspaceError::Store(format!("failed creating WAV dir: {e}")))?;
        }
    }
    let data_len = (samples.len() * 2) as u32;
    let riff_len = 36u32.saturating_add(data_len);
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out)
        .map_err(|e| WorkspaceError::Store(format!("failed writing WAV '{}': {e}", path.display())))
}

/// Writes interleaved stereo `f32` samples (`[-1.0, 1.0]`) to a canonical 16-bit PCM RIFF/WAVE file.
pub fn write_wav_stereo_pcm16(
    path: &Path,
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
) -> Result<(), WorkspaceError> {
    let n = left.len().min(right.len());
    if sample_rate == 0 || n == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "cannot write empty stereo WAV or zero sample rate".to_string(),
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| WorkspaceError::Store(format!("failed creating WAV dir: {e}")))?;
        }
    }
    let data_len = (n * 4) as u32;
    let riff_len = 36u32.saturating_add(data_len);
    let mut out = Vec::with_capacity(44 + n * 4);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // stereo
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..n {
        for &s in &[left[i], right[i]] {
            let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            let q = (clamped * 32767.0).round() as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
    fs::write(path, out).map_err(|e| {
        WorkspaceError::Store(format!("failed writing stereo WAV '{}': {e}", path.display()))
    })
}

/// Raw audio inputs supported by [`AudioSpectrogramPipeline`].
#[derive(Debug, Clone)]
pub enum AudioRawInput {
    WavFile(PathBuf),
    Waveform { samples: Vec<f32>, sample_rate: u32 },
    StereoWaveform { left: Vec<f32>, right: Vec<f32>, sample_rate: u32 },
    Spectrogram(Vec<Vec<f32>>),
    Bands(Vec<f32>),
}

/// Real audio spectrogram front-end.
/// Uses [`NeuralPerceptualEncoders`] (`AudioEncoder512`) when loaded for `dim`, falling back
/// transparently to the `64d` log-Mel/MFCC descriptor + `raw_features` pipeline otherwise.
#[derive(Debug, Clone, Default)]
pub struct AudioSpectrogramPipeline {
    neural: Option<NeuralPerceptualEncoders>,
}

impl AudioSpectrogramPipeline {
    pub fn new() -> Self {
        Self { neural: None }
    }

    /// Constructs an audio pipeline backed by pre-loaded neural perceptual encoders.
    pub fn with_neural(encoders: NeuralPerceptualEncoders) -> Self {
        Self {
            neural: Some(encoders),
        }
    }

    /// Returns `true` if a loaded neural audio encoder matches `dim`.
    pub fn is_neural_active(&self, dim: usize) -> bool {
        self.neural
            .as_ref()
            .is_some_and(|e| e.has_audio() && e.dim() == dim)
    }

    fn encode_waveform_with_tag(
        &self,
        samples: &[f32],
        sample_rate: u32,
        dim: usize,
        kind: &str,
        meta: String,
    ) -> Result<SensoryFrame, WorkspaceError> {
        let modality = ModalityId::audio();
        if let Some(enc) = self
            .neural
            .as_ref()
            .filter(|e| (e.has_audio() || e.has_speech_stream()) && e.dim() == dim)
        {
            if let Some((raw_emb, text, conf, slots)) =
                enc.encode_and_transcribe_waveform_with_slots(samples, sample_rate)?
            {
                let text_opt = (!text.trim().is_empty() && conf >= 0.35)
                    .then(|| (LanguageTag::en(), text));
                return Ok(SensoryFrame {
                    modality,
                    embedding: l2_normalize(&raw_emb),
                    raw_features: None,
                    text: text_opt,
                    salience: 1.0,
                    source_summary: Some(format!("AudioNeural{kind}({meta})")),
                    is_imagination: false,
                    slots,
                    slot_boxes: Vec::new(),
                });
            }
        }
        let raw_features = extract_audio_descriptor_from_waveform(samples, sample_rate)?;
        let embedding = project_perceptual_base(&modality, &raw_features, dim)?;
        Ok(SensoryFrame {
            modality,
            embedding,
            raw_features: Some(raw_features),
            text: None,
            salience: 1.0,
            source_summary: Some(format!("Audio{kind}({meta})")),
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        })
    }

    pub fn encode_wav_file(&self, path: &Path, dim: usize) -> Result<SensoryFrame, WorkspaceError> {
        let (samples, sample_rate) = read_wav_mono(path)?;
        let meta = format!(
            "{}Hz, {} samples, {}",
            sample_rate,
            samples.len(),
            path.file_name().and_then(|s| s.to_str()).unwrap_or("clip.wav")
        );
        self.encode_waveform_with_tag(&samples, sample_rate, dim, "Wav", meta)
    }

    pub fn encode_waveform(
        &self,
        samples: &[f32],
        sample_rate: u32,
        dim: usize,
    ) -> Result<SensoryFrame, WorkspaceError> {
        let meta = format!("{sample_rate}Hz, n={}", samples.len());
        self.encode_waveform_with_tag(samples, sample_rate, dim, "Wave", meta)
    }

    /// Encodes an arbitrarily long WAV clip into ordered sliding-window [`SensoryFrame`]s.
    /// Clips shorter than `window_secs` yield a single frame; longer recordings are split by
    /// `hop_secs` and batched in a single GPU forward pass when `AudioEncoder512` is active.
    pub fn encode_wav_windows(
        &self,
        path: &Path,
        window_secs: f32,
        hop_secs: f32,
        dim: usize,
    ) -> Result<Vec<SensoryFrame>, WorkspaceError> {
        let (samples, sample_rate) = read_wav_mono(path)?;
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("clip.wav");
        let ranges = compute_audio_window_ranges(samples.len(), sample_rate, window_secs, hop_secs);
        let total = ranges.len().max(1);
        let sr_f = sample_rate.max(1) as f32;
        let modality = ModalityId::audio();

        if let Some(enc) = self
            .neural
            .as_ref()
            .filter(|e| e.has_audio() && e.dim() == dim)
        {
            let mels: Vec<Vec<f32>> = ranges
                .iter()
                .map(|&(s, e)| {
                    crate::neural_encoders::waveform_to_log_mel_40x64(&samples[s..e], sample_rate)
                })
                .collect();
            if enc.has_audio_env() {
                if let Some(duals) = enc.encode_mels_dual_stream_batch(&mels)? {
                    let mut frames = Vec::with_capacity(duals.len());
                    for (idx, (dual, &(s, e))) in duals.into_iter().zip(ranges.iter()).enumerate() {
                        let t0 = s as f32 / sr_f;
                        let t1 = e as f32 / sr_f;
                        let slots = dual.plane1_slots();
                        frames.push(SensoryFrame {
                            modality: modality.clone(),
                            embedding: l2_normalize(&dual.fused_embedding),
                            raw_features: None,
                            text: None,
                            salience: 1.0,
                            source_summary: Some(format!(
                                "AudioNeuralWavWin({}/{total}, {t0:.1}s-{t1:.1}s, {fname})",
                                idx + 1
                            )),
                            is_imagination: false,
                            slots,
                            slot_boxes: Vec::new(),
                        });
                    }
                    return Ok(frames);
                }
            } else if let Some(embs) = enc.encode_mels_batch(&mels)? {
                let mut frames = Vec::with_capacity(embs.len());
                for (idx, (emb, &(s, e))) in embs.into_iter().zip(ranges.iter()).enumerate() {
                    let t0 = s as f32 / sr_f;
                    let t1 = e as f32 / sr_f;
                    frames.push(SensoryFrame {
                        modality: modality.clone(),
                        embedding: l2_normalize(&emb),
                        raw_features: None,
                        text: None,
                        salience: 1.0,
                        source_summary: Some(format!(
                            "AudioNeuralWavWin({}/{total}, {t0:.1}s-{t1:.1}s, {fname})",
                            idx + 1
                        )),
                        is_imagination: false,
                        slots: Vec::new(),
                        slot_boxes: Vec::new(),
                    });
                }
                return Ok(frames);
            }
        }

        let mut frames = Vec::with_capacity(ranges.len());
        for (idx, &(s, e)) in ranges.iter().enumerate() {
            let t0 = s as f32 / sr_f;
            let t1 = e as f32 / sr_f;
            let raw_features = extract_audio_descriptor_from_waveform(&samples[s..e], sample_rate)?;
            let embedding = project_perceptual_base(&modality, &raw_features, dim)?;
            frames.push(SensoryFrame {
                modality: modality.clone(),
                embedding,
                raw_features: Some(raw_features),
                text: None,
                salience: 1.0,
                source_summary: Some(format!(
                    "AudioWavWin({}/{total}, {t0:.1}s-{t1:.1}s, {fname})",
                    idx + 1
                )),
                is_imagination: false,
                slots: Vec::new(),
                slot_boxes: Vec::new(),
            });
        }
        Ok(frames)
    }
}

/// Computes ordered `(start, end)` sample ranges for sliding-window audio chunking.
pub(crate) fn compute_audio_window_ranges(
    total_samples: usize,
    sample_rate: u32,
    window_secs: f32,
    hop_secs: f32,
) -> Vec<(usize, usize)> {
    if total_samples == 0 {
        return vec![(0, 0)];
    }
    let sr = sample_rate.max(1) as f32;
    let win_samples = ((window_secs.max(0.25) * sr).round() as usize).max(256);
    let hop_samples = ((hop_secs.max(0.10) * sr).round() as usize).max(128);
    if total_samples <= win_samples {
        return vec![(0, total_samples)];
    }
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start + win_samples <= total_samples {
        ranges.push((start, start + win_samples));
        start = start.saturating_add(hop_samples);
    }
    let covered_end = ranges.last().map(|&(_, e)| e).unwrap_or(0);
    if total_samples.saturating_sub(covered_end) >= (win_samples / 4).max(1) {
        ranges.push((total_samples - win_samples, total_samples));
    }
    ranges
}

impl InputPipeline for AudioSpectrogramPipeline {
    type RawInput = AudioRawInput;

    fn modality(&self) -> ModalityId {
        ModalityId::audio()
    }

    fn encode_frame(&self, raw: Self::RawInput, dim: usize) -> Result<SensoryFrame, WorkspaceError> {
        match raw {
            AudioRawInput::WavFile(path) => self.encode_wav_file(&path, dim),
            AudioRawInput::Waveform {
                samples,
                sample_rate,
            } => self.encode_waveform(&samples, sample_rate, dim),
            AudioRawInput::StereoWaveform {
                left,
                right,
                sample_rate,
            } => {
                let mono = AudioBuffer::stereo(left, right, sample_rate).to_mono();
                self.encode_waveform(&mono, sample_rate, dim)
            }
            AudioRawInput::Spectrogram(frames) => {
                let raw_features = extract_audio_descriptor_from_spectrogram(&frames)?;
                let modality = ModalityId::audio();
                let embedding = project_perceptual_base(&modality, &raw_features, dim)?;
                Ok(SensoryFrame {
                    modality,
                    embedding,
                    raw_features: Some(raw_features),
                    text: None,
                    salience: 1.0,
                    source_summary: Some(format!("AudioSpec(frames={})", frames.len())),
                    is_imagination: false,
                    slots: Vec::new(),
                    slot_boxes: Vec::new(),
                })
            }
            AudioRawInput::Bands(bands) => {
                let raw_features = extract_audio_descriptor_from_spectrogram(&[bands])?;
                let modality = ModalityId::audio();
                let embedding = project_perceptual_base(&modality, &raw_features, dim)?;
                Ok(SensoryFrame {
                    modality,
                    embedding,
                    raw_features: Some(raw_features),
                    text: None,
                    salience: 1.0,
                    source_summary: Some("AudioBandsFrame".to_string()),
                    is_imagination: false,
                    slots: Vec::new(),
                    slot_boxes: Vec::new(),
                })
            }
        }
    }
}

/// Computes a Hann-windowed radix-2 complex FFT of a power-of-two slice, returning the
/// non-redundant positive-frequency bins `(re, im)` of length `n / 2 + 1`.
pub(crate) fn fft_radix2_complex_slice(frame: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = frame.len();
    if n == 0 || !n.is_power_of_two() {
        return (Vec::new(), Vec::new());
    }
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    let denom_win = (n.saturating_sub(1)).max(1) as f32;
    for (i, &x) in frame.iter().enumerate() {
        let win = 0.5 * (1.0 - (TAU * (i as f32) / denom_win).cos());
        re[i] = x * win;
    }

    let bits = n.trailing_zeros();
    for i in 0..n {
        let rev = i.reverse_bits() >> (usize::BITS - bits);
        if i < rev {
            re.swap(i, rev);
        }
    }

    let mut len = 2usize;
    let mut tw_re = Vec::with_capacity(n / 2);
    let mut tw_im = Vec::with_capacity(n / 2);
    while len <= n {
        let half = len / 2;
        let angle_step = -TAU / (len as f32);
        tw_re.clear();
        tw_im.clear();
        for k in 0..half {
            let angle = angle_step * (k as f32);
            tw_re.push(angle.cos());
            tw_im.push(angle.sin());
        }
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let wr = tw_re[k];
                let wi = tw_im[k];
                let u_re = re[start + k];
                let u_im = im[start + k];
                let t_re = wr * re[start + k + half] - wi * im[start + k + half];
                let t_im = wr * im[start + k + half] + wi * re[start + k + half];
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
            }
        }
        len *= 2;
    }

    let bins = n / 2 + 1;
    re.truncate(bins);
    im.truncate(bins);
    (re, im)
}

pub(crate) fn fft_radix2_power_slice(frame: &[f32]) -> Vec<f32> {
    let n = frame.len();
    if n == 0 || !n.is_power_of_two() {
        return Vec::new();
    }
    let (re, im) = fft_radix2_complex_slice(frame);
    let scale = 1.0 / (n as f32);
    re.iter()
        .zip(im.iter())
        .map(|(&r, &i)| (r * r + i * i) * scale)
        .collect()
}

fn fft_radix2_power_spectrum(frame: &[f32; 256]) -> [f32; 129] {
    let bins = fft_radix2_power_slice(frame);
    let mut power = [0.0f32; 129];
    for (dst, &src) in power.iter_mut().zip(bins.iter()) {
        *dst = src;
    }
    power
}

pub(crate) fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

pub(crate) fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn mel_filterbank_24(sample_rate: u32) -> [[f32; 129]; 24] {
    let sr = sample_rate.max(1000) as f32;
    let nyq = (sr * 0.5).min(16_000.0);
    let mel_min = hz_to_mel(60.0_f32.min(nyq * 0.2));
    let mel_max = hz_to_mel(nyq);
    let mut bin_points = [0.0f32; 26];
    for (m, dst) in bin_points.iter_mut().enumerate() {
        let mel = mel_min + (mel_max - mel_min) * (m as f32) / 25.0;
        let hz = mel_to_hz(mel);
        *dst = (hz * 256.0) / sr;
    }

    let mut bank = [[0.0f32; 129]; 24];
    for band in 0..24usize {
        let left = bin_points[band];
        let center = bin_points[band + 1];
        let right = bin_points[band + 2];
        for (k, cell) in bank[band].iter_mut().enumerate() {
            let kf = k as f32;
            let w = if kf >= left && kf <= center && center > left {
                (kf - left) / (center - left)
            } else if kf > center && kf <= right && right > center {
                (right - kf) / (right - center)
            } else {
                0.0
            };
            *cell = w;
        }
    }
    bank
}

fn finalize_audio_64d(
    mel_frames: &[[f32; 24]],
    zcrs: &[f32],
    flatnesses: &[f32],
    harmonicities: &[f32],
) -> Vec<f32> {
    let n_frames = mel_frames.len().max(1) as f32;
    let mut mel_mean = [0.0f32; 24];
    for frame in mel_frames {
        for (dst, &v) in mel_mean.iter_mut().zip(frame.iter()) {
            *dst += v;
        }
    }
    for v in &mut mel_mean {
        *v /= n_frames;
    }

    let mut mel_std = [0.0f32; 24];
    for frame in mel_frames {
        for (b, &v) in frame.iter().enumerate() {
            let d = v - mel_mean[b];
            mel_std[b] += d * d;
        }
    }
    for v in &mut mel_std {
        *v = (*v / n_frames).sqrt();
    }

    // Spectral summary over average mel spectrum (positive linear energy approx via expm1).
    let lin_mean: Vec<f32> = mel_mean.iter().map(|&l| (l.exp() - 1.0).max(0.0)).collect();
    let lin_sum = lin_mean.iter().sum::<f32>().max(1e-6);
    let centroid = lin_mean
        .iter()
        .enumerate()
        .map(|(i, &e)| ((i as f32) / 23.0) * e)
        .sum::<f32>()
        / lin_sum;
    let bandwidth = (lin_mean
        .iter()
        .enumerate()
        .map(|(i, &e)| (((i as f32) / 23.0) - centroid).powi(2) * e)
        .sum::<f32>()
        / lin_sum)
        .sqrt();
    let mut cum = 0.0f32;
    let mut rolloff = 1.0f32;
    for (i, &e) in lin_mean.iter().enumerate() {
        cum += e;
        if cum >= 0.85 * lin_sum {
            rolloff = (i as f32) / 23.0;
            break;
        }
    }

    let zcr_mean = if zcrs.is_empty() {
        0.15
    } else {
        zcrs.iter().sum::<f32>() / (zcrs.len() as f32)
    };
    let zcr_std = if zcrs.is_empty() {
        0.0
    } else {
        (zcrs.iter().map(|z| (z - zcr_mean).powi(2)).sum::<f32>() / (zcrs.len() as f32)).sqrt()
    };
    let flat_mean = if flatnesses.is_empty() {
        0.35
    } else {
        flatnesses.iter().sum::<f32>() / (flatnesses.len() as f32)
    };
    let harm_mean = if harmonicities.is_empty() {
        0.4
    } else {
        harmonicities.iter().sum::<f32>() / (harmonicities.len() as f32)
    };
    let flux_mean = if mel_frames.len() >= 2 {
        let mut flux = 0.0f32;
        for pair in mel_frames.windows(2) {
            let d: f32 = pair[0]
                .iter()
                .zip(pair[1].iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt();
            flux += d;
        }
        flux / ((mel_frames.len() - 1) as f32)
    } else {
        0.0
    };

    let spec_stats = [
        centroid - 0.35,
        bandwidth - 0.18,
        rolloff - 0.55,
        flat_mean - 0.35,
        (zcr_mean - 0.12) * 2.0,
        zcr_std * 3.0 - 0.08,
        (flux_mean * 0.25) - 0.25,
        (harm_mean * 0.12) - 0.45,
    ];

    // 8 low-order DCT-II cepstral coefficients c_1..=c_8 (pitch/timbre shape, c_0 omitted).
    let mut mfcc = [0.0f32; 8];
    for (k_idx, dst) in mfcc.iter_mut().enumerate() {
        let c_ord = (k_idx + 1) as f32;
        let mut s = 0.0f32;
        for (m, &val) in mel_mean.iter().enumerate() {
            s += val * (PI * c_ord * ((m as f32) + 0.5) / 24.0).cos();
        }
        *dst = s;
    }

    let mut feat = Vec::with_capacity(PERCEPTUAL_AUDIO_FEAT_DIM);
    push_zero_mean_block(&mut feat, &mel_mean, 1.35);
    push_zero_mean_block(&mut feat, &mel_std, 1.05);
    push_signed_block(&mut feat, &spec_stats, 1.00);
    push_signed_block(&mut feat, &mfcc, 1.05);
    debug_assert_eq!(feat.len(), PERCEPTUAL_AUDIO_FEAT_DIM);

    let norm = l2_normalize(&feat);
    if l2_norm(&norm) <= 1e-6 {
        let mut fb = vec![0.0f32; PERCEPTUAL_AUDIO_FEAT_DIM];
        fb[0] = 1.0;
        fb
    } else {
        norm
    }
}

/// Extracts a `64d` loudness-invariant log-mel + modulation + cepstral descriptor from mono audio.
pub fn extract_audio_descriptor_from_waveform(
    samples: &[f32],
    sample_rate: u32,
) -> Result<Vec<f32>, WorkspaceError> {
    if samples.is_empty() || sample_rate == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "audio waveform cannot be empty or have zero sample_rate".to_string(),
        ));
    }
    let clean: Vec<f32> = samples
        .iter()
        .map(|&s| if s.is_finite() { s } else { 0.0 })
        .collect();
    let rms = (clean.iter().map(|&s| s * s).sum::<f32>() / (clean.len() as f32)).sqrt();
    if rms <= 1e-6 {
        return Err(WorkspaceError::InvalidConfig(
            "zero-energy silence waveform cannot be encoded".to_string(),
        ));
    }

    // RMS gain normalization + pre-emphasis (0.97).
    let gain = 1.0 / rms;
    let mut pre = Vec::with_capacity(clean.len());
    let mut prev = 0.0f32;
    for &x in &clean {
        let s = x * gain;
        pre.push(s - 0.97 * prev);
        prev = s;
    }

    let frame_count = if pre.len() <= 256 {
        1
    } else {
        ((pre.len() - 256) / 64 + 1).clamp(1, 64)
    };
    let bank = mel_filterbank_24(sample_rate);
    let max_start = pre.len().saturating_sub(256);

    let mut mel_frames = Vec::with_capacity(frame_count);
    let mut zcrs = Vec::with_capacity(frame_count);
    let mut flatnesses = Vec::with_capacity(frame_count);
    let mut harmonicities = Vec::with_capacity(frame_count);

    for f in 0..frame_count {
        let start = if frame_count <= 1 || max_start == 0 {
            0
        } else {
            (f * max_start) / (frame_count - 1)
        };
        let mut buf = [0.0f32; 256];
        let avail = (pre.len() - start).min(256);
        buf[..avail].copy_from_slice(&pre[start..start + avail]);

        // Compute ZCR on RMS-normalized (non-preemphasized) slice.
        let mut zc = 0usize;
        let orig_end = (start + avail).min(clean.len());
        let orig_slice = &clean[start..orig_end];
        for pair in orig_slice.windows(2) {
            if (pair[0] >= 0.0 && pair[1] < 0.0) || (pair[0] < 0.0 && pair[1] >= 0.0) {
                zc += 1;
            }
        }
        zcrs.push((zc as f32) / (avail.max(2) as f32));

        let power = fft_radix2_power_spectrum(&buf);
        let mut mel = [0.0f32; 24];
        for (band, weights) in bank.iter().enumerate() {
            let energy: f32 = power
                .iter()
                .zip(weights.iter())
                .map(|(&p, &w)| p * w)
                .sum();
            mel[band] = (1.0 + 100.0 * energy.max(0.0)).ln();
        }
        mel_frames.push(mel);

        let mean_p = (power[1..].iter().sum::<f32>() / 128.0).max(1e-8);
        let max_p = power[1..].iter().copied().fold(0.0f32, f32::max);
        let log_geom = power[1..]
            .iter()
            .map(|&p| (p.max(1e-8)).ln())
            .sum::<f32>()
            / 128.0;
        let flatness = (log_geom.exp() / mean_p).clamp(0.0, 1.0);
        let harm = (max_p / mean_p).ln_1p();
        flatnesses.push(flatness);
        harmonicities.push(harm);
    }

    Ok(finalize_audio_64d(&mel_frames, &zcrs, &flatnesses, &harmonicities))
}

fn extract_audio_descriptor_from_spectrogram(frames: &[Vec<f32>]) -> Result<Vec<f32>, WorkspaceError> {
    if frames.is_empty() || frames.iter().all(|f| f.is_empty()) {
        return Err(WorkspaceError::InvalidConfig(
            "audio spectrogram frames cannot be empty".to_string(),
        ));
    }
    let mut mel_frames = Vec::with_capacity(frames.len());
    for frame in frames {
        if frame.is_empty() {
            continue;
        }
        let mut mel = [0.0f32; 24];
        for (b, slot) in mel.iter_mut().enumerate() {
            let src_idx = (b * frame.len()) / 24;
            let raw = frame.get(src_idx).copied().unwrap_or(0.0);
            *slot = if raw.is_finite() {
                (1.0 + 100.0 * raw.max(0.0)).ln()
            } else {
                0.0
            };
        }
        mel_frames.push(mel);
    }
    Ok(finalize_audio_64d(&mel_frames, &[], &[], &[]))
}

// ============================================================================
// Sensor / Motor Telemetry Perceptual Pipeline (48d)
// ============================================================================

/// Reads a numeric CSV telemetry table (skipping optional column headers and blank/comment lines),
/// returning per-column channel time-series `Vec<Vec<f32>>`.
pub fn read_telemetry_csv(path: &Path) -> Result<Vec<Vec<f32>>, WorkspaceError> {
    let raw = fs::read_to_string(path).map_err(|e| {
        WorkspaceError::Store(format!("failed reading telemetry CSV '{}': {e}", path.display()))
    })?;
    let mut channels: Vec<Vec<f32>> = Vec::new();
    let mut saw_first = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed
            .split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
            .filter(|p| !p.is_empty())
            .collect();
        if parts.is_empty() {
            continue;
        }
        let parsed: Result<Vec<f32>, _> = parts.iter().map(|p| p.parse::<f32>()).collect();
        match parsed {
            Ok(vals) => {
                if channels.is_empty() {
                    channels.resize(vals.len(), Vec::new());
                }
                for (c_idx, dst) in channels.iter_mut().enumerate() {
                    let v = vals.get(c_idx).copied().unwrap_or(0.0);
                    dst.push(if v.is_finite() { v } else { 0.0 });
                }
                saw_first = true;
            }
            Err(_) if !saw_first => {
                // Treat leading non-numeric line as CSV header row.
                saw_first = true;
            }
            Err(e) => {
                return Err(WorkspaceError::Store(format!(
                    "invalid numeric token in telemetry CSV '{}': {e}",
                    path.display()
                )));
            }
        }
    }

    if channels.is_empty() || channels.iter().all(|c| c.is_empty()) {
        return Err(WorkspaceError::Store(format!(
            "telemetry CSV '{}' contained no numeric rows",
            path.display()
        )));
    }
    Ok(channels)
}

/// Raw telemetry inputs supported by [`SensorTelemetryPipeline`].
#[derive(Debug, Clone)]
pub enum SensorRawInput {
    TimeSeries {
        channels: Vec<Vec<f32>>,
        sample_rate_hz: f32,
    },
    Snapshot(Vec<f32>),
    CsvFile(PathBuf),
}

/// Physical sensor & motor telemetry front-end extracting a `48d` multi-channel descriptor
/// (defaulting to [`ModalityId::sensor()`], [`ModalityId::motor()`], or any custom tag).
#[derive(Debug, Clone)]
pub struct SensorTelemetryPipeline {
    modality: ModalityId,
}

impl SensorTelemetryPipeline {
    pub fn new(modality: ModalityId) -> Self {
        Self { modality }
    }

    pub fn sensor() -> Self {
        Self::new(ModalityId::sensor())
    }

    pub fn motor() -> Self {
        Self::new(ModalityId::motor())
    }

    /// Encodes multi-channel sensor telemetry directly into a [`SensoryFrame`].
    pub fn encode_time_series(
        &self,
        channels: &[Vec<f32>],
        sample_rate_hz: f32,
        dim: usize,
    ) -> Result<SensoryFrame, WorkspaceError> {
        let raw_features = extract_sensor_descriptor_48(channels, sample_rate_hz)?;
        let embedding = project_perceptual_base(&self.modality, &raw_features, dim)?;
        Ok(SensoryFrame {
            modality: self.modality.clone(),
            embedding,
            raw_features: Some(raw_features),
            text: None,
            salience: 1.0,
            source_summary: Some(format!(
                "{}Telemetry(ch={}, sr={sample_rate_hz:.1}Hz)",
                self.modality,
                channels.len()
            )),
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        })
    }
}

impl InputPipeline for SensorTelemetryPipeline {
    type RawInput = SensorRawInput;

    fn modality(&self) -> ModalityId {
        self.modality.clone()
    }

    fn encode_frame(&self, raw: Self::RawInput, dim: usize) -> Result<SensoryFrame, WorkspaceError> {
        match raw {
            SensorRawInput::TimeSeries {
                channels,
                sample_rate_hz,
            } => self.encode_time_series(&channels, sample_rate_hz, dim),
            SensorRawInput::Snapshot(vals) => {
                let channels: Vec<Vec<f32>> = vals.into_iter().map(|v| vec![v]).collect();
                self.encode_time_series(&channels, 1.0, dim)
            }
            SensorRawInput::CsvFile(path) => {
                let channels = read_telemetry_csv(&path)?;
                self.encode_time_series(&channels, 50.0, dim)
            }
        }
    }
}

/// Extracts a `48d` zero-mean normalized physical sensor / motor telemetry descriptor.
pub fn extract_sensor_descriptor_48(
    channels: &[Vec<f32>],
    sample_rate_hz: f32,
) -> Result<Vec<f32>, WorkspaceError> {
    if channels.is_empty() || channels.iter().all(|c| c.is_empty()) {
        return Err(WorkspaceError::InvalidConfig(
            "sensor telemetry channels cannot be empty".to_string(),
        ));
    }

    // Fold channels cleanly into up to 8 profiles (averaging folded groups if > 8 channels).
    let n_ch = channels.len();
    let n_slots = n_ch.min(8);
    let mut folded: Vec<Vec<f32>> = vec![Vec::new(); n_slots];
    for (idx, series) in channels.iter().enumerate() {
        let slot = idx % 8;
        if folded[slot].is_empty() {
            folded[slot] = series
                .iter()
                .map(|&v| if v.is_finite() { v } else { 0.0 })
                .collect();
        } else {
            for (dst, &src) in folded[slot].iter_mut().zip(series.iter()) {
                if src.is_finite() {
                    *dst += src;
                }
            }
        }
    }
    if n_ch > 8 {
        let counts = |s: usize| (n_ch - s).div_ceil(8).max(1) as f32;
        for (s, buf) in folded.iter_mut().enumerate() {
            let c = counts(s);
            for v in buf {
                *v /= c;
            }
        }
    }

    let mut total_sq = 0.0f32;
    let mut total_cnt = 0usize;
    let mut global_peak = 0.0f32;
    for s in &folded {
        for &v in s {
            total_sq += v * v;
            total_cnt += 1;
            global_peak = global_peak.max(v.abs());
        }
    }
    let frame_rms = (total_sq / (total_cnt.max(1) as f32)).sqrt();
    if frame_rms <= 1e-6 {
        return Err(WorkspaceError::InvalidConfig(
            "zero-energy telemetry channels cannot be encoded".to_string(),
        ));
    }

    let mut means = Vec::with_capacity(n_slots);
    let mut ch_energies = Vec::with_capacity(n_slots);
    for s in &folded {
        let n = s.len().max(1) as f32;
        means.push(s.iter().sum::<f32>() / n);
        ch_energies.push((s.iter().map(|v| v * v).sum::<f32>() / n).sqrt());
    }
    let mean_dc = means.iter().sum::<f32>() / (n_slots as f32);

    let mut profiles = [0.0f32; 40];
    let mut total_jerk = 0.0f32;
    let mut jerk_cnt = 0usize;
    let mut total_zcr = 0.0f32;

    for (slot, series) in folded.iter().enumerate() {
        let n = series.len().max(1) as f32;
        let m = means[slot];
        let var = series.iter().map(|v| (v - m).powi(2)).sum::<f32>() / n;
        let std = var.sqrt();
        let min_v = series.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = series.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let span = if min_v.is_finite() && max_v.is_finite() {
            max_v - min_v
        } else {
            0.0
        };

        let slope = if series.len() >= 2 {
            let half_t = (series.len() as f32 - 1.0) * 0.5;
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for (t, &v) in series.iter().enumerate() {
                let dt = (t as f32) - half_t;
                num += dt * (v - m);
                den += dt * dt;
            }
            if den > 1e-6 {
                ((num / den) * (series.len() as f32) / frame_rms).tanh()
            } else {
                0.0
            }
        } else {
            0.0
        };

        let mut lag1_cov = 0.0f32;
        let mut zc = 0usize;
        for w in series.windows(2) {
            lag1_cov += (w[0] - m) * (w[1] - m);
            let d = (w[1] - w[0]).abs();
            total_jerk += d;
            jerk_cnt += 1;
            if (w[0] - m) * (w[1] - m) < 0.0 {
                zc += 1;
            }
        }
        let lag1 = if var > 1e-6 && series.len() >= 2 {
            (lag1_cov / (((series.len() - 1) as f32) * var)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        total_zcr += (zc as f32) / ((series.len().saturating_sub(1)).max(1) as f32);

        let base = slot * 5;
        profiles[base] = (m - mean_dc) / frame_rms;
        profiles[base + 1] = std / frame_rms - 0.18;
        profiles[base + 2] = (span / (2.0 * frame_rms)) - 0.30;
        profiles[base + 3] = slope;
        profiles[base + 4] = lag1 * 0.65;
    }

    // Cross-channel correlation (consecutive pairs).
    let mut corr_sum = 0.0f32;
    let mut corr_cnt = 0usize;
    for a in 0..n_slots {
        let b = (a + 1) % n_slots;
        if a == b {
            continue;
        }
        let len = folded[a].len().min(folded[b].len());
        if len >= 2 {
            let ma = means[a];
            let mb = means[b];
            let mut sab = 0.0f32;
            let mut saa = 0.0f32;
            let mut sbb = 0.0f32;
            for i in 0..len {
                let da = folded[a][i] - ma;
                let db = folded[b][i] - mb;
                sab += da * db;
                saa += da * da;
                sbb += db * db;
            }
            if saa > 1e-6 && sbb > 1e-6 {
                corr_sum += sab / (saa * sbb).sqrt();
                corr_cnt += 1;
            }
        }
    }
    let mean_corr = if corr_cnt > 0 {
        corr_sum / (corr_cnt as f32)
    } else {
        0.0
    };

    let e_sum = ch_energies.iter().sum::<f32>().max(1e-6);
    let mut ch_ent = 0.0f32;
    for &e in &ch_energies {
        let p = e / e_sum;
        if p > 1e-6 {
            ch_ent -= p * p.ln();
        }
    }
    let ent_norm = if n_slots > 1 {
        ch_ent / (n_slots as f32).ln() - 0.70
    } else {
        -0.5
    };
    let dom_idx = ch_energies
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| (i as f32) / (n_slots.max(2) as f32 - 1.0) - 0.5)
        .unwrap_or(0.0);

    let globals = [
        frame_rms.tanh() - 0.45,
        mean_corr,
        (global_peak / frame_rms - 1.45) * 0.40,
        (total_jerk / (jerk_cnt.max(1) as f32)) / frame_rms - 0.25,
        ent_norm,
        dom_idx,
        (total_zcr / (n_slots as f32)) - 0.18,
        ((sample_rate_hz.max(0.1) / 100.0).ln_1p() - 0.5).clamp(-1.0, 1.0),
    ];

    let mut feat = Vec::with_capacity(PERCEPTUAL_SENSOR_FEAT_DIM);
    push_signed_block(&mut feat, &profiles, 1.30);
    push_signed_block(&mut feat, &globals, 0.85);
    debug_assert_eq!(feat.len(), PERCEPTUAL_SENSOR_FEAT_DIM);

    let norm = l2_normalize(&feat);
    if l2_norm(&norm) <= 1e-6 {
        let mut fb = vec![0.0f32; PERCEPTUAL_SENSOR_FEAT_DIM];
        fb[0] = 1.0;
        Ok(fb)
    } else {
        Ok(norm)
    }
}

/// Extracts an L2-normalized finite-difference motion vector
/// `(curr_z - prev_z) / ||curr_z - prev_z||` (`TI-JEPA` / `Frozen in a Frame` 2610.04585),
/// returning a zero vector if the frames are indistinguishable.
pub fn encode_motion_delta(prev_z: &[f32], curr_z: &[f32]) -> Vec<f32> {
    let dim = curr_z.len();
    if prev_z.len() != dim || dim == 0 {
        return vec![0.0; dim];
    }
    let diff: Vec<f32> = curr_z
        .iter()
        .zip(prev_z.iter())
        .map(|(c, p)| c - p)
        .collect();
    if l2_norm(&diff) < 1e-5 {
        vec![0.0; dim]
    } else {
        l2_normalize(&diff)
    }
}

/// Blends static pose representation `pose_z` with an explicit directional velocity delta
/// against `prev_z`, re-normalizing onto the hypersphere without mutating the caller's pose.
pub fn fuse_pose_and_motion(
    pose_z: &[f32],
    prev_z: Option<&[f32]>,
    motion_weight: f32,
) -> Vec<f32> {
    let Some(prev) = prev_z else {
        return l2_normalize(pose_z);
    };
    let delta = encode_motion_delta(prev, pose_z);
    if l2_norm(&delta) < 1e-5 {
        return l2_normalize(pose_z);
    }
    let w = motion_weight.clamp(0.0, 0.5);
    let pose_unit = l2_normalize(pose_z);
    let blended: Vec<f32> = pose_unit
        .iter()
        .zip(delta.iter())
        .map(|(p, d)| (1.0 - w) * p + w * d)
        .collect();
    l2_normalize(&blended)
}

/// Dimensionality of the pure-Rust tactile & force-torque raw descriptor (`M51`).
pub const TACTILE_RAW_DIM: usize = 64;

/// Pure-Rust tactile & force-torque perceptual pipeline (`M51`).
///
/// Converts arbitrary `TactileSnapshot` readings (dense `12x32` taxel arrays or MuJoCo contact
/// forces + slip/compliance) into a finite, scale-invariant `64d` descriptor projected into the
/// shared `512d` hub under `ModalityId::tactile()`.
#[derive(Debug, Clone, Default)]
pub struct TactilePipeline;

impl TactilePipeline {
    /// Extracts a deterministic `64d` physical tactile descriptor from `snap` and optional `prev`.
    pub fn extract_raw_features(
        snap: &neuroaxis_core::TactileSnapshot,
        prev: Option<&neuroaxis_core::TactileSnapshot>,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; TACTILE_RAW_DIM];
        let clean = |v: f32| if v.is_finite() { v } else { 0.0 };

        // 0..6: 6-axis force-torque (soft-bounded via tanh)
        for (i, &ft) in snap.force_torque.iter().enumerate() {
            out[i] = (clean(ft) * 0.25).tanh();
        }
        let ft_norm = snap
            .force_torque
            .iter()
            .take(3)
            .map(|&v| {
                let c = clean(v);
                c * c
            })
            .sum::<f32>()
            .sqrt();

        // Spatial 4x4 taxel pressure map & global pressure stats
        let rows = snap.grid_rows.max(1);
        let cols = snap.grid_cols.max(1);
        let expected = rows.saturating_mul(cols);
        let mut cur_grid = [0.0_f32; 16];
        let mut grid_cnt = [0_usize; 16];
        let mut sum_p = 0.0_f32;
        let mut peak_p = 0.0_f32;
        let mut active_cnt = 0_usize;
        let mut cx_num = 0.0_f32;
        let mut cy_num = 0.0_f32;

        if !snap.taxels.is_empty() && expected > 0 {
            let n = snap.taxels.len().min(expected);
            for (idx, &raw_v) in snap.taxels.iter().take(n).enumerate() {
                let v = clean(raw_v).max(0.0);
                let r = idx / cols;
                let c = idx % cols;
                let br = ((r * 4) / rows).min(3);
                let bc = ((c * 4) / cols).min(3);
                let b = br * 4 + bc;
                cur_grid[b] += v;
                grid_cnt[b] += 1;
                sum_p += v;
                if v > peak_p {
                    peak_p = v;
                }
                if v > 1e-3 {
                    active_cnt += 1;
                    let ny = (r as f32 + 0.5) / (rows as f32);
                    let nx = (c as f32 + 0.5) / (cols as f32);
                    cx_num += nx * v;
                    cy_num += ny * v;
                }
            }
            for b in 0..16 {
                if grid_cnt[b] > 0 {
                    cur_grid[b] /= grid_cnt[b] as f32;
                }
            }
        }

        let total_force = sum_p + ft_norm;
        let mean_p = if !snap.taxels.is_empty() {
            sum_p / (snap.taxels.len() as f32)
        } else {
            ft_norm
        };
        let contact_area = if !snap.taxels.is_empty() {
            (active_cnt as f32) / (snap.taxels.len() as f32)
        } else if snap.contact_active || ft_norm > 1e-3 {
            1.0
        } else {
            0.0
        };
        let (cx, cy) = if sum_p > 1e-5 {
            (cx_num / sum_p, cy_num / sum_p)
        } else {
            (0.5, 0.5)
        };
        let mut spread_x = 0.0_f32;
        let mut spread_y = 0.0_f32;
        let mut g_sum = 0.0_f32;
        for br in 0..4 {
            for bc in 0..4 {
                let v = cur_grid[br * 4 + bc];
                let nx = (bc as f32 + 0.5) * 0.25;
                let ny = (br as f32 + 0.5) * 0.25;
                spread_x += v * (nx - cx).abs();
                spread_y += v * (ny - cy).abs();
                g_sum += v;
            }
        }
        if g_sum > 1e-5 {
            spread_x /= g_sum;
            spread_y /= g_sum;
        }

        let mut prev_grid = [0.0_f32; 16];
        let mut prev_total_force = 0.0_f32;
        let mut prev_peak = 0.0_f32;
        if let Some(p) = prev {
            let pr = p.grid_rows.max(1);
            let pc = p.grid_cols.max(1);
            let p_exp = pr.saturating_mul(pc);
            let mut p_cnt = [0_usize; 16];
            let p_ft = p
                .force_torque
                .iter()
                .take(3)
                .map(|&v| {
                    let c = clean(v);
                    c * c
                })
                .sum::<f32>()
                .sqrt();
            let mut p_sum = 0.0_f32;
            for (idx, &raw_v) in p.taxels.iter().take(p_exp).enumerate() {
                let v = clean(raw_v).max(0.0);
                let r = idx / pc;
                let c = idx % pc;
                let b = ((r * 4) / pr).min(3) * 4 + ((c * 4) / pc).min(3);
                prev_grid[b] += v;
                p_cnt[b] += 1;
                p_sum += v;
                if v > prev_peak {
                    prev_peak = v;
                }
            }
            for b in 0..16 {
                if p_cnt[b] > 0 {
                    prev_grid[b] /= p_cnt[b] as f32;
                }
            }
            prev_total_force = p_sum + p_ft;
        }

        // 6..16: Global tactile/physical stats
        out[6] = (total_force * 0.10).tanh();
        out[7] = (peak_p * 0.25).tanh();
        out[8] = contact_area.clamp(0.0, 1.0);
        out[9] = (cx - 0.5) * 2.0;
        out[10] = (cy - 0.5) * 2.0;
        out[11] = (spread_x * 4.0).clamp(0.0, 1.0);
        out[12] = (spread_y * 4.0).clamp(0.0, 1.0);
        out[13] = (clean(snap.slip_estimate).max(0.0) * 2.0).tanh();
        out[14] = clean(snap.compliance_estimate).clamp(0.0, 1.0);
        out[15] = if snap.contact_active || total_force > 1e-3 {
            1.0
        } else {
            -1.0
        };

        // 16..32: 4x4 pooled spatial taxel pressure bins
        for b in 0..16 {
            out[16 + b] = (cur_grid[b] * 0.25).tanh();
        }
        // 32..48: 4x4 pooled temporal taxel delta bins
        for b in 0..16 {
            out[32 + b] = ((cur_grid[b] - prev_grid[b]) * 0.5).tanh();
        }
        // 48..64: spatial edge/roughness gradients + global force transients
        for br in 0..4 {
            for bc in 0..4 {
                let b = br * 4 + bc;
                let gx = cur_grid[br * 4 + (bc + 1).min(3)] - cur_grid[b];
                let gy = cur_grid[(br + 1).min(3) * 4 + bc] - cur_grid[b];
                out[48 + b] = ((gx * gx + gy * gy).sqrt() * 0.5).tanh();
            }
        }
        out[62] = ((total_force - prev_total_force) * 0.25).tanh();
        out[63] = ((peak_p - prev_peak + mean_p * 0.1) * 0.25).tanh();

        if l2_norm(&out) > 1e-6 {
            l2_normalize(&out)
        } else {
            out
        }
    }

    /// Projects a [`neuroaxis_core::TactileSnapshot`] into a `dim`-dimensional `ModalityId::tactile()`
    /// [`SensoryFrame`] carrying its raw `64d` descriptor for online/sleep adapter refinement.
    pub fn encode_snapshot(
        &self,
        snap: &neuroaxis_core::TactileSnapshot,
        prev: Option<&neuroaxis_core::TactileSnapshot>,
        _timestamp_ms: u64,
        dim: usize,
    ) -> SensoryFrame {
        let raw_64 = Self::extract_raw_features(snap, prev);
        let emb = project_perceptual_base(&ModalityId::tactile(), &raw_64, dim)
            .unwrap_or_else(|_| vec![0.0; dim]);
        let salience = if snap.contact_active { 0.92 } else { 0.70 };
        SensoryFrame {
            modality: ModalityId::tactile(),
            embedding: emb,
            raw_features: Some(raw_64),
            text: None,
            salience,
            source_summary: Some(if snap.contact_active {
                "tactile_contact".to_string()
            } else {
                "tactile_free".to_string()
            }),
            is_imagination: false,
            slots: Vec::new(),
            slot_boxes: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::cosine_similarity;

    fn make_coastal_scene(w: u32, h: u32, shift_x: i32, brightness: f32) -> RgbImageFrame {
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let fy = (y as f32) / (h as f32);
                let fx = (((x as i32 + shift_x).rem_euclid(w as i32)) as f32) / (w as f32);
                let (mut r, mut g, mut b) = if fy < 0.42 {
                    (90.0, 175.0, 245.0)
                } else if fy < 0.68 {
                    let wave = 18.0 * (fx * TAU * 4.0).sin();
                    (25.0 + wave, 115.0 + wave, 200.0)
                } else {
                    (230.0, 202.0, 145.0)
                };
                if ((fx - 0.72).powi(2) + (fy - 0.22).powi(2)).sqrt() < 0.09 {
                    r = 250.0;
                    g = 225.0;
                    b = 90.0;
                }
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = (r * brightness).clamp(0.0, 255.0) as u8;
                rgb[idx + 1] = (g * brightness).clamp(0.0, 255.0) as u8;
                rgb[idx + 2] = (b * brightness).clamp(0.0, 255.0) as u8;
            }
        }
        RgbImageFrame::new(w, h, rgb).expect("valid coastal scene")
    }

    fn make_terracotta_amphora(w: u32, h: u32) -> RgbImageFrame {
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let fx = (x as f32) / (w as f32) - 0.5;
                let fy = (y as f32) / (h as f32) - 0.5;
                let rad = (fx * fx * 3.8 + fy * fy * 1.4).sqrt();
                let (r, g, b) = if rad < 0.34 {
                    (210.0 - fy * 60.0, 95.0, 52.0)
                } else {
                    (28.0, 26.0, 32.0)
                };
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = r as u8;
                rgb[idx + 1] = g as u8;
                rgb[idx + 2] = b as u8;
            }
        }
        RgbImageFrame::new(w, h, rgb).expect("valid amphora")
    }

    #[test]
    fn hd_png_vision_pipeline_keeps_perturbed_views_close_and_unrelated_objects_far() {
        let pipe = VisionFileOrFramePipeline::new();
        let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_vision_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let p_beach1 = tmp_dir.join("beach_a.png");
        let p_beach2 = tmp_dir.join("beach_b.png");
        let p_amp = tmp_dir.join("amphora.png");

        let beach1 = make_coastal_scene(256, 192, 0, 1.0);
        let beach2 = make_coastal_scene(256, 192, 10, 0.85);
        let amp = make_terracotta_amphora(256, 192);
        beach1.save_png(&p_beach1).expect("save png");
        beach2.save_png(&p_beach2).expect("save png");
        amp.save_png(&p_amp).expect("save png");

        let f_b1 = pipe.encode_file(&p_beach1, 256).expect("encode beach1");
        let f_b2 = pipe.encode_file(&p_beach2, 256).expect("encode beach2");
        let f_amp = pipe.encode_file(&p_amp, 256).expect("encode amphora");
        let _ = fs::remove_dir_all(&tmp_dir);

        assert_eq!(f_b1.raw_features.as_ref().map(Vec::len), Some(PERCEPTUAL_VISION_FEAT_DIM));
        let same_cos = cosine_similarity(&f_b1.embedding, &f_b2.embedding);
        let diff_cos = cosine_similarity(&f_b1.embedding, &f_amp.embedding);
        assert!(same_cos > 0.75, "expected perturbed view cos > 0.75, got {same_cos:.3}");
        assert!(diff_cos < 0.40, "expected unrelated object cos < 0.40, got {diff_cos:.3}");

        let clip = pipe
            .encode_video_clip(&[beach1, beach2], 256)
            .expect("video clip encodes");
        assert_eq!(clip.modality, ModalityId::video());
        assert_eq!(clip.raw_features.as_ref().map(Vec::len), Some(PERCEPTUAL_VISION_FEAT_DIM));
    }

    #[test]
    fn wav_spectrogram_pipeline_roundtrips_and_separates_distinct_sounds() {
        let sr = 8000u32;
        let len = 4000usize;
        let mut chirp_a = Vec::with_capacity(len);
        let mut chirp_b = Vec::with_capacity(len);
        let mut drone = Vec::with_capacity(len);
        for i in 0..len {
            let t = (i as f32) / (sr as f32);
            let f_chirp = 700.0 + 1400.0 * t / 0.5;
            let s1 = (TAU * f_chirp * t).sin() + 0.3 * (TAU * 2.0 * f_chirp * t).sin();
            chirp_a.push(0.45 * s1);
            chirp_b.push(0.75 * (TAU * f_chirp * t + 0.4).sin() + 0.22 * (TAU * 2.0 * f_chirp * t).sin());
            drone.push(0.5 * (TAU * 130.0 * t).sin() + 0.35 * (TAU * 195.0 * t).sin());
        }

        let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_audio_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let wav_path = tmp_dir.join("chirp.wav");
        write_wav_pcm16(&wav_path, &chirp_a, sr).expect("write wav");

        let pipe = AudioSpectrogramPipeline::new();
        let f_c1 = pipe.encode_wav_file(&wav_path, 256).expect("read wav");
        let f_c2 = pipe.encode_waveform(&chirp_b, sr, 256).expect("encode perturbed chirp");
        let f_d = pipe.encode_waveform(&drone, sr, 256).expect("encode low drone");
        let _ = fs::remove_dir_all(&tmp_dir);

        assert_eq!(f_c1.raw_features.as_ref().map(Vec::len), Some(PERCEPTUAL_AUDIO_FEAT_DIM));
        let same_cos = cosine_similarity(&f_c1.embedding, &f_c2.embedding);
        let diff_cos = cosine_similarity(&f_c1.embedding, &f_d.embedding);
        assert!(same_cos > 0.72, "expected chirp variant cos > 0.72, got {same_cos:.3}");
        assert!(diff_cos < 0.50, "expected unrelated sound cos < 0.50, got {diff_cos:.3}");
    }

    #[test]
    fn sensor_telemetry_pipeline_reads_csv_and_distinguishes_regimes() {
        let pipe = SensorTelemetryPipeline::motor();
        let cruise = vec![
            vec![0.82, 0.83, 0.81, 0.82, 0.83, 0.82, 0.81, 0.82],
            vec![0.20, 0.21, 0.20, 0.19, 0.21, 0.20, 0.20, 0.21],
            vec![0.35, 0.35, 0.36, 0.36, 0.36, 0.37, 0.37, 0.37],
            vec![0.04, -0.03, 0.05, -0.04, 0.03, -0.03, 0.04, -0.02],
        ];
        let cruise_scaled = vec![
            vec![1.62, 1.65, 1.60, 1.63, 1.66, 1.63, 1.61, 1.64],
            vec![0.41, 0.42, 0.39, 0.39, 0.42, 0.40, 0.41, 0.42],
            vec![0.70, 0.70, 0.71, 0.72, 0.72, 0.73, 0.74, 0.74],
            vec![0.07, -0.06, 0.09, -0.08, 0.06, -0.06, 0.08, -0.05],
        ];
        let stall = vec![
            vec![0.05, 0.04, 0.06, 0.03, 0.05, 0.04, 0.05, 0.04],
            vec![0.92, 0.96, 0.90, 0.95, 0.93, 0.97, 0.91, 0.96],
            vec![0.80, 0.83, 0.85, 0.88, 0.90, 0.93, 0.95, 0.98],
            vec![0.65, -0.62, 0.70, -0.68, 0.64, -0.66, 0.69, -0.63],
        ];

        let f1 = pipe.encode_time_series(&cruise, 50.0, 256).expect("cruise encodes");
        let f2 = pipe.encode_time_series(&cruise_scaled, 50.0, 256).expect("scaled cruise");
        let f_stall = pipe.encode_time_series(&stall, 50.0, 256).expect("stall encodes");

        let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_csv_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("mkdir");
        let csv_path = tmp_dir.join("cruise.csv");
        let mut csv = String::from("speed,current,temp,vib\n");
        for i in 0..8 {
            csv.push_str(&format!(
                "{},{},{},{}\n",
                cruise[0][i], cruise[1][i], cruise[2][i], cruise[3][i]
            ));
        }
        fs::write(&csv_path, csv).expect("write csv");
        let f_csv = pipe
            .encode_frame(SensorRawInput::CsvFile(csv_path), 256)
            .expect("csv frame");
        let _ = fs::remove_dir_all(&tmp_dir);

        assert_eq!(f1.raw_features.as_ref().map(Vec::len), Some(PERCEPTUAL_SENSOR_FEAT_DIM));
        assert!(cosine_similarity(&f1.embedding, &f_csv.embedding) > 0.99);
        let same_cos = cosine_similarity(&f1.embedding, &f2.embedding);
        let diff_cos = cosine_similarity(&f1.embedding, &f_stall.embedding);
        assert!(same_cos > 0.85, "expected scaled cruise cos > 0.85, got {same_cos:.3}");
        assert!(diff_cos < 0.35, "expected stall cos < 0.35, got {diff_cos:.3}");
    }

    #[test]
    fn finite_difference_motion_delta_separates_static_left_and_right_motion() {
        let make_box_frame = |cx: usize| -> RgbImageFrame {
            let w = 32usize;
            let h = 32usize;
            let mut rgb = vec![18u8; w * h * 3];
            for y in 10..22 {
                for x in cx.saturating_sub(4)..(cx + 5).min(w) {
                    let off = (y * w + x) * 3;
                    rgb[off] = 240;
                    rgb[off + 1] = 190;
                    rgb[off + 2] = 40;
                }
            }
            RgbImageFrame::new(w as u32, h as u32, rgb).unwrap()
        };

        let left = make_box_frame(7);
        let mid = make_box_frame(15);
        let right = make_box_frame(24);

        let pipe = VisionFileOrFramePipeline::new();
        let z_left = pipe.encode_rgb_frame(&left, 64).unwrap().embedding;
        let z_mid = pipe.encode_rgb_frame(&mid, 64).unwrap().embedding;
        let z_right = pipe.encode_rgb_frame(&right, 64).unwrap().embedding;

        let static_delta = encode_motion_delta(&z_mid, &z_mid);
        assert!(l2_norm(&static_delta) < 1e-5, "static frames must have zero motion delta");
        let static_fused = fuse_pose_and_motion(&z_mid, Some(&z_mid), 0.25);
        assert!(cosine_similarity(&static_fused, &z_mid) > 0.999);

        let lr_delta = encode_motion_delta(&z_left, &z_right);
        let rl_delta = encode_motion_delta(&z_right, &z_left);
        assert!(
            cosine_similarity(&lr_delta, &rl_delta) < -0.95,
            "opposite velocity deltas must point in opposite directions"
        );

        let clip_lr = pipe.encode_video_clip(&[left.clone(), mid.clone(), right.clone()], 64).unwrap();
        let clip_rl = pipe.encode_video_clip(&[right, mid, left], 64).unwrap();
        let clip_cos = cosine_similarity(&clip_lr.embedding, &clip_rl.embedding);
        assert!(
            clip_cos < 0.96,
            "motion-fused video clips should distinguish L->R vs R->L traversal (cos={clip_cos:.3})"
        );
    }

    #[test]
    fn neural_vision_and_video_pipeline_uses_loaded_encoder_and_omits_raw_features() {
        use crate::neural_encoders::NeuralVisionEncoder;
        use burn::prelude::Device;

        let device = Device::flex();
        device.seed(11);
        let dim = 32usize;

        let tmp_dir =
            std::env::temp_dir().join(format!("neuroaxis_neural_vis_pipe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let ckpt_dir = tmp_dir.join("ckpts");
        let empty_dir = tmp_dir.join("empty_ckpts");
        fs::create_dir_all(&empty_dir).expect("mkdir empty");

        let vis_enc = NeuralVisionEncoder::new(dim, &device);
        vis_enc
            .save_checkpoint(&ckpt_dir.join(format!("vision_encoder_{dim}d.bpk")))
            .expect("save vision checkpoint");

        let loaded = NeuralPerceptualEncoders::load_from_checkpoint_dir(&ckpt_dir, dim, &device);
        assert!(loaded.has_vision() && !loaded.has_audio());

        let pipe = VisionFileOrFramePipeline::with_neural(loaded);
        assert!(pipe.is_neural_active(dim));
        assert!(!pipe.is_neural_active(dim + 32));

        let beach1 = make_coastal_scene(64, 64, 0, 1.0);
        let beach2 = make_coastal_scene(64, 64, 12, 0.85);
        let amp = make_terracotta_amphora(64, 64);
        let png_path = tmp_dir.join("beach.png");
        beach1.save_png(&png_path).expect("save png");

        let f_rgb = pipe.encode_rgb_frame(&beach1, dim).expect("neural rgb");
        let f_file = pipe.encode_file(&png_path, dim).expect("neural file");
        let direct_ref = vis_enc
            .encode_rgb_frame(&beach1, &device)
            .expect("direct encode");

        assert!(
            f_rgb.raw_features.is_none(),
            "neural vision frame must omit raw_features to bypass JL adapter projection"
        );
        assert!(f_file.raw_features.is_none());
        assert!(
            f_rgb
                .source_summary
                .as_deref()
                .unwrap_or("")
                .starts_with("VisionNeuralRgb")
        );
        assert!(
            f_file
                .source_summary
                .as_deref()
                .unwrap_or("")
                .starts_with("VisionNeuralFile")
        );
        assert!(cosine_similarity(&f_rgb.embedding, &direct_ref) > 0.9999);
        assert!(cosine_similarity(&f_file.embedding, &f_rgb.embedding) > 0.9999);

        let clip = pipe
            .encode_video_clip(&[beach1.clone(), beach2, amp], dim)
            .expect("neural video clip");
        assert_eq!(clip.modality, ModalityId::video());
        assert!(clip.raw_features.is_none());
        assert!(
            clip.source_summary
                .as_deref()
                .unwrap_or("")
                .starts_with("VideoNeuralClip")
        );
        assert!((l2_norm(&clip.embedding) - 1.0).abs() < 1e-4);

        // Dimension mismatch and missing checkpoint dir fall back cleanly to 96d handcrafted path.
        let mismatch = pipe.encode_rgb_frame(&beach1, 64).expect("fallback rgb");
        assert_eq!(
            mismatch.raw_features.as_ref().map(Vec::len),
            Some(PERCEPTUAL_VISION_FEAT_DIM)
        );
        assert!(
            mismatch
                .source_summary
                .as_deref()
                .unwrap_or("")
                .starts_with("VisionRgb")
        );

        let missing = NeuralPerceptualEncoders::load_from_checkpoint_dir(&empty_dir, dim, &device);
        assert!(!missing.has_vision());
        let fallback_pipe = VisionFileOrFramePipeline::with_neural(missing);
        let fallback = fallback_pipe
            .encode_rgb_frame(&beach1, dim)
            .expect("missing ckpt fallback");
        assert_eq!(
            fallback.raw_features.as_ref().map(Vec::len),
            Some(PERCEPTUAL_VISION_FEAT_DIM)
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn neural_audio_pipeline_uses_loaded_encoder_and_omits_raw_features() {
        use crate::neural_encoders::NeuralAudioEncoder;
        use burn::prelude::Device;

        let device = Device::flex();
        device.seed(22);
        let dim = 32usize;

        let tmp_dir =
            std::env::temp_dir().join(format!("neuroaxis_neural_aud_pipe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let ckpt_dir = tmp_dir.join("ckpts");
        let empty_dir = tmp_dir.join("empty_ckpts");
        fs::create_dir_all(&empty_dir).expect("mkdir empty");

        let aud_enc = NeuralAudioEncoder::new(dim, &device);
        aud_enc
            .save_checkpoint(&ckpt_dir.join(format!("audio_encoder_{dim}d.bpk")))
            .expect("save audio checkpoint");

        let loaded = NeuralPerceptualEncoders::load_from_checkpoint_dir(&ckpt_dir, dim, &device);
        assert!(!loaded.has_vision() && loaded.has_audio());

        let pipe = AudioSpectrogramPipeline::with_neural(loaded);
        assert!(pipe.is_neural_active(dim));
        assert!(!pipe.is_neural_active(dim + 32));

        let sr = 16_000u32;
        let samples: Vec<f32> = (0..8000)
            .map(|i| {
                let t = (i as f32) / (sr as f32);
                0.5 * (TAU * (440.0 + 400.0 * t) * t).sin()
            })
            .collect();
        let wav_path = tmp_dir.join("chirp.wav");
        write_wav_pcm16(&wav_path, &samples, sr).expect("write wav");

        let f_wave = pipe
            .encode_waveform(&samples, sr, dim)
            .expect("neural wave");
        let f_wav = pipe.encode_wav_file(&wav_path, dim).expect("neural wav");
        let direct_ref = aud_enc
            .encode_waveform(&samples, sr, &device)
            .expect("direct audio encode");

        assert!(
            f_wave.raw_features.is_none(),
            "neural audio frame must omit raw_features to bypass JL adapter projection"
        );
        assert!(f_wav.raw_features.is_none());
        assert!(
            f_wave
                .source_summary
                .as_deref()
                .unwrap_or("")
                .starts_with("AudioNeuralWave")
        );
        assert!(
            f_wav
                .source_summary
                .as_deref()
                .unwrap_or("")
                .starts_with("AudioNeuralWav")
        );
        assert!(cosine_similarity(&f_wave.embedding, &direct_ref) > 0.9999);
        assert!(cosine_similarity(&f_wav.embedding, &f_wave.embedding) > 0.99);

        // Dimension mismatch and missing checkpoint dir fall back cleanly to 64d handcrafted path.
        let mismatch = pipe
            .encode_waveform(&samples, sr, 64)
            .expect("fallback wave");
        assert_eq!(
            mismatch.raw_features.as_ref().map(Vec::len),
            Some(PERCEPTUAL_AUDIO_FEAT_DIM)
        );
        assert!(
            mismatch
                .source_summary
                .as_deref()
                .unwrap_or("")
                .starts_with("AudioWave")
        );

        let missing = NeuralPerceptualEncoders::load_from_checkpoint_dir(&empty_dir, dim, &device);
        assert!(!missing.has_audio());
        let fallback_pipe = AudioSpectrogramPipeline::with_neural(missing);
        let fallback = fallback_pipe
            .encode_waveform(&samples, sr, dim)
            .expect("missing ckpt fallback");
        assert_eq!(
            fallback.raw_features.as_ref().map(Vec::len),
            Some(PERCEPTUAL_AUDIO_FEAT_DIM)
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn audio_sliding_window_chunks_long_wav_into_ordered_frames() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "neuroaxis_audio_sliding_window_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("mkdir tmp");

        let sr = 8_000u32;
        let total_secs = 10usize;
        let n = (sr as usize) * total_secs;
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let freq = if t < 5.0 { 440.0 } else { 1320.0 };
            samples.push((TAU * freq * t).sin() * 0.65);
        }
        let wav_path = tmp_dir.join("long_transition.wav");
        write_wav_pcm16(&wav_path, &samples, sr).expect("write long wav");

        let pipe = AudioSpectrogramPipeline::new();
        let frames = pipe
            .encode_wav_windows(&wav_path, 3.0, 2.0, 32)
            .expect("encode sliding windows");
        assert!(
            frames.len() >= 4,
            "expected >= 4 sliding windows for 10s clip (win=3s, hop=2s), got {}",
            frames.len()
        );
        for f in &frames {
            assert_eq!(f.embedding.len(), 32);
            assert!(f.embedding.iter().all(|v| v.is_finite()));
            let norm = l2_norm(&f.embedding);
            assert!((norm - 1.0).abs() < 1e-3, "expected unit norm, got {norm}");
        }
        let cos_early_late = cosine_similarity(
            &frames.first().expect("first").embedding,
            &frames.last().expect("last").embedding,
        );
        assert!(
            cos_early_late < 0.99,
            "distinct 440Hz vs 1320Hz windows must produce distinct embeddings (cos={cos_early_late:.4})"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn tactile_pipeline_separates_contact_slip_and_compliance() {
        let pipe = TactilePipeline;
        let free = neuroaxis_core::TactileSnapshot::default();
        let mut rigid_press = neuroaxis_core::TactileSnapshot {
            taxels: vec![0.0; 12 * 32],
            grid_rows: 12,
            grid_cols: 32,
            force_torque: [0.0, 0.0, 8.5, 0.0, 0.0, 0.0],
            slip_estimate: 0.0,
            compliance_estimate: 0.05,
            contact_active: true,
        };
        for r in 2..6 {
            for c in 4..12 {
                rigid_press.taxels[r * 32 + c] = 5.0;
            }
        }
        let mut soft_slip = rigid_press.clone();
        soft_slip.force_torque = [2.5, -1.5, 2.0, 0.3, -0.2, 0.1];
        soft_slip.slip_estimate = 0.85;
        soft_slip.compliance_estimate = 0.90;
        soft_slip.taxels.fill(0.0);
        for r in 6..11 {
            for c in 18..28 {
                soft_slip.taxels[r * 32 + c] = 1.5;
            }
        }

        let f_free = pipe.encode_snapshot(&free, None, 1, 64);
        let f_rigid = pipe.encode_snapshot(&rigid_press, Some(&free), 2, 64);
        let f_soft = pipe.encode_snapshot(&soft_slip, Some(&rigid_press), 3, 64);
        assert_eq!(f_rigid.modality, ModalityId::tactile());
        assert_eq!(
            f_rigid.raw_features.as_ref().map(Vec::len),
            Some(TACTILE_RAW_DIM)
        );
        assert!(f_rigid.embedding.iter().all(|v| v.is_finite()));

        let cos_free_rigid = cosine_similarity(&f_free.embedding, &f_rigid.embedding);
        let cos_rigid_soft = cosine_similarity(&f_rigid.embedding, &f_soft.embedding);
        assert!(
            cos_free_rigid < 0.70,
            "expected free vs rigid contact separation, got {cos_free_rigid:.4}"
        );
        assert!(
            cos_rigid_soft < 0.80,
            "expected rigid vs soft-slip contact separation, got {cos_rigid_soft:.4}"
        );
    }

    #[test]
    fn letterbox_area_downscale_preserves_aspect_ratio_and_thin_lines() {
        // 1. Exact 1:1 on matching square frame.
        let mut sq = vec![0u8; 8 * 8 * 3];
        for i in 0..(8 * 8) {
            sq[i * 3] = (i * 3) as u8;
            sq[i * 3 + 1] = (i * 2) as u8;
            sq[i * 3 + 2] = (255 - i) as u8;
        }
        let f_sq = RgbImageFrame { width: 8, height: 8, rgb: sq.clone() };
        let (out_sq, map_sq) = resize_letterbox_area_rgb(&f_sq, 8, 8);
        assert_eq!(map_sq.pad_x, 0);
        assert_eq!(map_sq.pad_y, 0);
        assert!((map_sq.scale - 1.0).abs() < 1e-6);
        for (i, &b) in sq.iter().enumerate() {
            assert!((out_sq[i] - b as f32 / 255.0).abs() < 1e-5);
        }

        // 2. 16:9 letterbox preserves aspect ratio & retains a thin 1px white line under 4x downscale.
        let w = 640u32;
        let h = 360u32;
        let mut wide = vec![0u8; (w * h * 3) as usize];
        // Draw a 1px vertical white line at x = 321 (odd pixel likely skipped by naive point sampling).
        for y in 0..h {
            let base = ((y * w + 321) * 3) as usize;
            wide[base] = 255;
            wide[base + 1] = 255;
            wide[base + 2] = 255;
        }
        let f_wide = RgbImageFrame { width: w, height: h, rgb: wide };
        let (out_w, map_w) = resize_letterbox_area_rgb(&f_wide, 128, 128);
        assert_eq!(map_w.content_w, 128);
        assert!(map_w.content_h < 128 && map_w.pad_y > 0);
        // Roundtrip mapping accuracy.
        let (dx, dy) = map_w.src_to_dst(320.0, 180.0);
        let (sx, sy) = map_w.dst_to_src(dx, dy);
        assert!((sx - 320.0).abs() < 1.5 && (sy - 180.0).abs() < 1.5);
        // Area filter must keep positive energy from the 1px white line inside the content band.
        let mid_row = map_w.pad_y + map_w.content_h / 2;
        let max_line = (0..128)
            .map(|x| out_w[(mid_row * 128 + x) * 3])
            .fold(0.0f32, f32::max);
        assert!(max_line > 0.1, "area downscale dropped thin 1px line: max_line={max_line}");
    }

    #[test]
    fn crop_roi_and_frame_diff_grid_localize_native_changes() {
        let w = 160u32;
        let h = 120u32;
        let mut a = vec![20u8; (w * h * 3) as usize];
        let mut b = a.clone();
        // Paint a high-contrast square in the bottom-right quadrant of frame B.
        for y in 70..100 {
            for x in 100..140 {
                let base = ((y * w + x) * 3) as usize;
                b[base] = 240;
                b[base + 1] = 220;
                b[base + 2] = 30;
            }
        }
        a[0] = 200; // unique corner pixel to verify crop coordinate mapping
        let fa = RgbImageFrame { width: w, height: h, rgb: a };
        let fb = RgbImageFrame { width: w, height: h, rgb: b };

        let (crop, clamped) = crop_roi_rgb(&fa, PixelRect { x: 0, y: 0, w: 16, h: 16 }, 16, 16);
        assert_eq!(clamped, PixelRect { x: 0, y: 0, w: 16, h: 16 });
        assert!((crop[0] - 200.0 / 255.0).abs() < 1e-4);
        let (sx, sy) = clamped.dst_to_src(8.0, 8.0, 16, 16);
        assert!((sx - 8.0).abs() < 1e-4 && (sy - 8.0).abs() < 1e-4);

        let mut grid = FrameDiffGrid::new(8, 6, 0.05);
        assert!(grid.update_and_dirty_rects(&fa, 3).is_empty(), "first frame sets baseline");
        let rects = grid.update_and_dirty_rects(&fb, 3);
        assert_eq!(rects.len(), 1);
        let r = rects[0];
        assert!(r.x >= 80 && r.y >= 60, "dirty rect should localize bottom-right: {r:?}");
        assert!(grid.update_and_dirty_rects(&fb, 3).is_empty(), "unchanged frame has no dirty rects");
    }

    #[test]
    fn m124_7_encode_video_clip_runs_spatial_temporal_predictor_and_modulates_salience() {
        use crate::neural_encoders::{NeuralVisionEncoder, SpatialTemporalPredictor};
        let device = burn::prelude::Device::flex();
        device.seed(1247);
        let dim = 32usize;
        let vis = NeuralVisionEncoder::new(dim, &device);
        let sp = SpatialTemporalPredictor::new(dim, &device);
        let encs = NeuralPerceptualEncoders::for_vision_temporal_test(vis, sp, dim, device);
        let pipe = VisionFileOrFramePipeline::with_neural(encs);

        let dark = RgbImageFrame::new(32, 32, vec![12u8; 32 * 32 * 3]).expect("dark");
        let mut bright_rgb = vec![12u8; 32 * 32 * 3];
        for y in 0..32 {
            for x in 0..32 {
                let off = (y * 32 + x) * 3;
                bright_rgb[off] = if (x + y) % 2 == 0 { 245 } else { 30 };
                bright_rgb[off + 1] = 220;
                bright_rgb[off + 2] = 240;
            }
        }
        let bright = RgbImageFrame::new(32, 32, bright_rgb).expect("bright");

        let static_clip = vec![dark.clone(); 5];
        let jump_clip = vec![dark.clone(), dark.clone(), dark.clone(), dark.clone(), bright];
        let short_clip = vec![dark.clone(); 3];

        let sf_static = pipe.encode_video_clip(&static_clip, dim).expect("static");
        let sf_jump = pipe.encode_video_clip(&jump_clip, dim).expect("jump");
        let sf_short = pipe.encode_video_clip(&short_clip, dim).expect("short");

        assert!(!sf_static.slots.is_empty(), "expected pred_next Plane-1 slot");
        assert!(!sf_jump.slots.is_empty(), "expected pred_next Plane-1 slot on jump clip");
        assert_eq!(sf_static.slots.len(), sf_static.slot_boxes.len());
        assert_eq!(sf_jump.slots.len(), sf_jump.slot_boxes.len());
        assert!((0.5..=2.0).contains(&sf_static.salience));
        assert!((0.5..=2.0).contains(&sf_jump.salience));
        assert!(
            sf_jump.salience > sf_static.salience,
            "expected sudden jump salience ({}) > static salience ({})",
            sf_jump.salience,
            sf_static.salience
        );
        assert!(sf_static
            .source_summary
            .as_deref()
            .is_some_and(|s| s.starts_with("VideoSpatialTemporalClip(")));
        assert!(sf_short.slots.is_empty());
        assert!((sf_short.salience - 1.0).abs() < 1e-6);
    }
}
