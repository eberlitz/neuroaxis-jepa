//! Pure-Rust neural Vision (`VisionEncoder512`) and Audio (`AudioEncoder512`) JEPA encoders
//! trained with symmetric/prototype InfoNCE, cross-modal predictive alignment (`U-JEPA`/`LeAVJEPA`),
//! and correlated hypersphere `SIGReg` (`MM-LeJEPA`), targeting frozen `512d` linguistic concepts.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::{
    GroupNorm, GroupNormConfig, Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    PaddingConfig2d,
    conv::{Conv2d, Conv2dConfig},
    loss::CrossEntropyLossConfig,
};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData, activation};
use neuroaxis_core::{cosine_similarity, l2_normalize};
use neuroaxis_grounding::{DefinitionProjector, build_raw_gloss_batch};
use serde::Deserialize;

use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::speech_stream::{StreamingSpeechConfig, StreamingSpeechEncoder};
use crate::vision_bind::{
    CANVAS_CELLS, SPATIAL_FEAT_DIM, VISION_BIND_CKPT_BASENAME, VisionBindModule,
};
use crate::vision_dual_tower::{
    VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerEncoder, VisionDualTowerMeta,
};
use crate::perceptual::{
    PERCEPTUAL_AUDIO_FEAT_DIM, PERCEPTUAL_VISION_FEAT_DIM, PixelRect, RgbImageFrame,
    crop_roi_rgb, extract_audio_descriptor_from_waveform, extract_vision_descriptor_96,
    fft_radix2_power_slice, hz_to_mel, mel_to_hz, project_perceptual_base, read_wav_mono,
};
use crate::audio_dual_stream::{
    AUDIO_ENV_CKPT_BASENAME, AudioEnvEncoderMeta, AudioStreamGate, AudioStreamGateConfig,
    DualStreamAudioOutput, EnvironmentalAudioEncoder,
};
use crate::world_model::{compute_correlated_sigreg_loss, compute_sigreg_loss};

pub const VISION_INPUT_SIZE: usize = 128;
pub const AUDIO_MEL_BANDS: usize = 40;
pub const AUDIO_TIME_FRAMES: usize = 64;
pub const AUDIO_TARGET_SR: u32 = 16_000;
const AUDIO_FFT_SIZE: usize = 512;

const VISION_MEAN: [f32; 3] = [0.481, 0.458, 0.408];
const VISION_STD: [f32; 3] = [0.268, 0.261, 0.276];

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn rand_f32(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

fn groups_for(ch: usize) -> usize {
    for g in [16usize, 8, 4, 2, 1] {
        if ch >= g * 8 && ch.is_multiple_of(g) {
            return g;
        }
    }
    1
}

/// Converts an [`RgbImageFrame`] to normalized `[3, dst_h, dst_w]` CHW floats using
/// aspect-preserving area-filtered letterboxing (`resize_letterbox_area_rgb`).
pub fn rgb_frame_to_chw_sized(frame: &RgbImageFrame, dst_w: usize, dst_h: usize) -> Vec<f32> {
    let (hwc, _) = crate::perceptual::resize_letterbox_area_rgb(frame, dst_w, dst_h);
    let area = dst_w.max(1) * dst_h.max(1);
    let mut chw = vec![0.0f32; 3 * area];
    for idx in 0..area {
        let base = idx * 3;
        chw[idx] = (hwc[base] - VISION_MEAN[0]) / VISION_STD[0];
        chw[area + idx] = (hwc[base + 1] - VISION_MEAN[1]) / VISION_STD[1];
        chw[2 * area + idx] = (hwc[base + 2] - VISION_MEAN[2]) / VISION_STD[2];
    }
    chw
}

/// Converts an [`RgbImageFrame`] to normalized `[3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]`
/// CHW floats (`128×128`) using aspect-preserving area-filtered letterboxing.
pub fn rgb_frame_to_chw(frame: &RgbImageFrame) -> Vec<f32> {
    rgb_frame_to_chw_sized(frame, VISION_INPUT_SIZE, VISION_INPUT_SIZE)
}

/// Converts a normalized HWC float slice (`[0.0, 1.0]`, length `dst_w * dst_h * 3`) into
/// ImageNet-normalized CHW floats appended to `out`.
pub fn hwc_f32_to_chw_into(hwc: &[f32], dst_w: usize, dst_h: usize, out: &mut Vec<f32>) {
    let area = dst_w.max(1) * dst_h.max(1);
    let start = out.len();
    out.resize(start + 3 * area, 0.0);
    if hwc.len() < 3 * area {
        return;
    }
    let dst = &mut out[start..start + 3 * area];
    for idx in 0..area {
        let base = idx * 3;
        dst[idx] = (hwc[base] - VISION_MEAN[0]) / VISION_STD[0];
        dst[area + idx] = (hwc[base + 1] - VISION_MEAN[1]) / VISION_STD[1];
        dst[2 * area + idx] = (hwc[base + 2] - VISION_MEAN[2]) / VISION_STD[2];
    }
}

/// Backward-compatible alias for [`rgb_frame_to_chw`].
pub fn rgb_frame_to_chw_64(frame: &RgbImageFrame) -> Vec<f32> {
    rgb_frame_to_chw(frame)
}

/// Resizes and letterboxes an RGB frame into compact `u8` HWC (`dst_w x dst_h x 3`)
/// using anti-aliased area-weighted downsampling.
pub fn rgb_frame_to_u8_hwc_sized(frame: &RgbImageFrame, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let (hwc, _) = crate::perceptual::resize_letterbox_area_rgb(frame, dst_w, dst_h);
    hwc.into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}

/// Resizes and letterboxes an RGB frame into compact `u8` HWC (`128x128x3 = 48 KiB`), reducing
/// CPU RAM by 4x when holding tens of thousands of training images in memory.
pub fn rgb_frame_to_u8_hwc(frame: &RgbImageFrame) -> Vec<u8> {
    rgb_frame_to_u8_hwc_sized(frame, VISION_INPUT_SIZE, VISION_INPUT_SIZE)
}

/// Appends ImageNet-normalized `f32` CHW floats for a compact `u8` HWC (`128x128x3`) buffer
/// directly into `out`, avoiding per-image heap allocations during training (`M28`).
pub fn rgb_u8_hwc_to_chw_into(hwc_u8: &[u8], out: &mut Vec<f32>) {
    let area = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
    let start = out.len();
    out.resize(start + 3 * area, 0.0);
    if hwc_u8.len() < 3 * area {
        return;
    }
    let dst = &mut out[start..start + 3 * area];
    let inv255 = 1.0f32 / 255.0;
    for idx in 0..area {
        let base = idx * 3;
        dst[idx] = (hwc_u8[base] as f32 * inv255 - VISION_MEAN[0]) / VISION_STD[0];
        dst[area + idx] = (hwc_u8[base + 1] as f32 * inv255 - VISION_MEAN[1]) / VISION_STD[1];
        dst[2 * area + idx] = (hwc_u8[base + 2] as f32 * inv255 - VISION_MEAN[2]) / VISION_STD[2];
    }
}

/// Appends ImageNet-normalized `f32` CHW floats for a compact `u8` HWC (`128x128x3`) buffer,
/// resizing with aspect-preserving area-filtered letterboxing if `(dst_h, dst_w) != (128, 128)`.
pub fn rgb_u8_hwc_to_chw_hw_into(hwc_u8: &[u8], dst_h: usize, dst_w: usize, out: &mut Vec<f32>) {
    if dst_h == VISION_INPUT_SIZE && dst_w == VISION_INPUT_SIZE {
        rgb_u8_hwc_to_chw_into(hwc_u8, out);
        return;
    }
    let frame = RgbImageFrame {
        width: VISION_INPUT_SIZE as u32,
        height: VISION_INPUT_SIZE as u32,
        rgb: hwc_u8.to_vec(),
    };
    let (hwc, _) = crate::perceptual::resize_letterbox_area_rgb(&frame, dst_w, dst_h);
    hwc_f32_to_chw_into(&hwc, dst_w, dst_h, out);
}

/// Converts a compact `u8` HWC (`128x128x3`) buffer into ImageNet-normalized `f32` CHW matching
/// [`rgb_frame_to_chw`].
pub fn rgb_u8_hwc_to_chw(hwc_u8: &[u8]) -> Vec<f32> {
    let mut chw = Vec::with_capacity(3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
    rgb_u8_hwc_to_chw_into(hwc_u8, &mut chw);
    chw
}

pub fn resample_to_target_sr(samples: &[f32], src_sr: u32, target_sr: u32, max_secs: f32) -> Vec<f32> {
    if samples.is_empty() {
        return vec![0.0; AUDIO_FFT_SIZE];
    }
    let sr_in = src_sr.max(1000) as f64;
    let sr_out = target_sr.max(1000) as f64;
    let max_out = ((max_secs as f64) * sr_out).round() as usize;
    let raw_out = ((samples.len() as f64) * sr_out / sr_in).round() as usize;
    let out_len = raw_out.clamp(AUDIO_FFT_SIZE, max_out.max(AUDIO_FFT_SIZE));
    if out_len <= 1 || samples.len() == 1 {
        return vec![samples[0]; out_len];
    }
    let mut out = Vec::with_capacity(out_len);
    let max_idx = (samples.len() - 1) as f64;
    for i in 0..out_len {
        let pos = (i as f64) * max_idx / ((out_len - 1) as f64);
        let lo = (pos.floor() as usize).min(samples.len() - 1);
        let hi = (lo + 1).min(samples.len() - 1);
        let frac = (pos - (lo as f64)) as f32;
        out.push(samples[lo] * (1.0 - frac) + samples[hi] * frac);
    }
    out
}

fn build_mel_filterbank_40() -> Vec<Vec<f32>> {
    let n_bins = AUDIO_FFT_SIZE / 2 + 1; // 257
    let mel_min = hz_to_mel(50.0);
    let mel_max = hz_to_mel((AUDIO_TARGET_SR as f32) * 0.5 - 100.0);
    let mut bin_points = [0.0f32; AUDIO_MEL_BANDS + 2];
    let fft_den = (AUDIO_FFT_SIZE as f32) / (AUDIO_TARGET_SR as f32);
    for (m, dst) in bin_points.iter_mut().enumerate() {
        let mel = mel_min + (mel_max - mel_min) * (m as f32) / ((AUDIO_MEL_BANDS + 1) as f32);
        let hz = mel_to_hz(mel);
        *dst = (hz * fft_den).clamp(0.0, (n_bins - 1) as f32);
    }

    let mut bank = Vec::with_capacity(AUDIO_MEL_BANDS);
    for m in 1..=AUDIO_MEL_BANDS {
        let left = bin_points[m - 1];
        let center = bin_points[m];
        let right = bin_points[m + 1];
        let mut weights = vec![0.0f32; n_bins];
        for (k, dst) in weights.iter_mut().enumerate() {
            let kf = k as f32;
            *dst = if kf >= left && kf <= center && center > left {
                (kf - left) / (center - left)
            } else if kf > center && kf <= right && right > center {
                (right - kf) / (right - center)
            } else {
                0.0
            };
        }
        bank.push(weights);
    }
    bank
}

/// Converts a mono PCM waveform to a per-clip normalized `[1, 40, 64]` log-Mel spectrogram.
pub fn waveform_to_log_mel_40x64(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    let mono = resample_to_target_sr(samples, sample_rate, AUDIO_TARGET_SR, 5.5);
    let bank = build_mel_filterbank_40();
    let max_start = mono.len().saturating_sub(AUDIO_FFT_SIZE);

    let mut spec = vec![0.0f32; AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES];
    let mut win = vec![0.0f32; AUDIO_FFT_SIZE];
    for t in 0..AUDIO_TIME_FRAMES {
        let start = if AUDIO_TIME_FRAMES > 1 && max_start > 0 {
            t * max_start / (AUDIO_TIME_FRAMES - 1)
        } else {
            0
        };
        for (i, dst) in win.iter_mut().enumerate() {
            *dst = mono.get(start + i).copied().unwrap_or(0.0);
        }
        let power = fft_radix2_power_slice(&win);
        for (b_idx, filter) in bank.iter().enumerate() {
            let energy: f32 = filter.iter().zip(power.iter()).map(|(&w, &p)| w * p).sum();
            spec[b_idx * AUDIO_TIME_FRAMES + t] = (energy + 1e-6).ln();
        }
    }

    let n = spec.len() as f32;
    let mean = spec.iter().sum::<f32>() / n.max(1.0);
    let var = spec.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n.max(1.0);
    let inv_std = 1.0 / (var.sqrt() + 1e-5);
    for v in &mut spec {
        *v = (*v - mean) * inv_std;
    }
    spec
}

/// Squeeze-and-Excitation channel attention block (`Hu et al., CVPR 2018`).
#[derive(Module, Debug)]
struct SeBlock {
    fc1: Linear,
    fc2: Linear,
}

impl SeBlock {
    fn new(channels: usize, device: &Device) -> Self {
        let mid = (channels / 4).max(16);
        Self {
            fc1: LinearConfig::new(channels, mid).init(device),
            fc2: LinearConfig::new(mid, channels).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, c, _, _] = x.dims();
        let s = x.clone().mean_dims(&[2, 3]).reshape([b, c]);
        // Residual SE gate in [0.80, 1.20] (exact 1.0 identity at init) for stable cold-start gradients
        let delta = activation::tanh(self.fc2.forward(activation::gelu(self.fc1.forward(s))))
            .mul_scalar(0.20)
            .reshape([b, c, 1, 1]);
        x.clone() + x * delta
    }
}

/// Wider 4-stage Residual + Squeeze-and-Excitation + 2D Haar Spatial Pyramid Vision backbone
/// (`[B, 3, 128, 128] -> [B, 320, 8, 8] -> [avg, max] (640) + bias-free Haar [left-right, top-bottom] (640)`, `M50`).
#[derive(Module, Debug)]
struct SpatialResSeVisionTower {
    conv1: Conv2d,
    gn1: GroupNorm,
    conv2: Conv2d,
    gn2: GroupNorm,
    conv2_res: Conv2d,
    gn2_res: GroupNorm,
    conv3: Conv2d,
    gn3: GroupNorm,
    conv4: Conv2d,
    gn4: GroupNorm,
    conv4_res: Conv2d,
    gn4_res: GroupNorm,
    se4: SeBlock,
    fc_hidden: Linear,
    spatial_fc: Linear,
    proj: Linear,
    pred_text: Linear,
    dim: usize,
}

impl SpatialResSeVisionTower {
    fn new(in_channels: usize, dim: usize, device: &Device) -> Self {
        let c1 = 32usize;
        let c2 = 64usize;
        let c3 = 128usize;
        let c4 = 320usize;
        Self {
            conv1: Conv2dConfig::new([in_channels, c1], [5, 5])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2))
                .init(device),
            gn1: GroupNormConfig::new(groups_for(c1), c1).init(device),
            conv2: Conv2dConfig::new([c1, c2], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            gn2: GroupNormConfig::new(groups_for(c2), c2).init(device),
            conv2_res: Conv2dConfig::new([c2, c2], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            gn2_res: GroupNormConfig::new(groups_for(c2), c2).init(device),
            conv3: Conv2dConfig::new([c2, c3], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            gn3: GroupNormConfig::new(groups_for(c3), c3).init(device),
            conv4: Conv2dConfig::new([c3, c4], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            gn4: GroupNormConfig::new(groups_for(c4), c4).init(device),
            conv4_res: Conv2dConfig::new([c4, c4], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            gn4_res: GroupNormConfig::new(groups_for(c4), c4).init(device),
            se4: SeBlock::new(c4, device),
            fc_hidden: LinearConfig::new(c4 * 2, dim).init(device),
            spatial_fc: LinearConfig::new(c4 * 2, dim).with_bias(false).init(device),
            proj: LinearConfig::new(dim, dim).init(device),
            pred_text: LinearConfig::new(dim, dim).init(device),
            dim,
        }
    }

    fn forward_spatial_map(&self, input: Tensor<4>) -> Tensor<4> {
        let x = activation::gelu(self.gn1.forward(self.conv1.forward(input)));
        let x = activation::gelu(self.gn2.forward(self.conv2.forward(x)));
        let r2 = activation::gelu(self.gn2_res.forward(self.conv2_res.forward(x.clone())));
        let x = x + r2;
        let x = activation::gelu(self.gn3.forward(self.conv3.forward(x)));
        let x = activation::gelu(self.gn4.forward(self.conv4.forward(x)));
        let r4 = activation::gelu(self.gn4_res.forward(self.conv4_res.forward(x.clone())));
        self.se4.forward(x + r4)
    }

    fn forward_from_spatial_map(&self, x: Tensor<4>) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let [b, c, hh, ww] = x.dims();
        let avg = x.clone().mean_dims(&[2, 3]).reshape([b, c]);
        let max = x.clone().reshape([b, c, hh * ww]).max_dim(2).reshape([b, c]);
        let (horiz, vert) = if hh >= 2 && ww >= 2 {
            let hm = hh / 2;
            let wm = ww / 2;
            let left = x
                .clone()
                .slice([0..b, 0..c, 0..hh, 0..wm])
                .mean_dims(&[2, 3])
                .reshape([b, c]);
            let right = x
                .clone()
                .slice([0..b, 0..c, 0..hh, wm..ww])
                .mean_dims(&[2, 3])
                .reshape([b, c]);
            let top = x
                .clone()
                .slice([0..b, 0..c, 0..hm, 0..ww])
                .mean_dims(&[2, 3])
                .reshape([b, c]);
            let bot = x
                .slice([0..b, 0..c, hm..hh, 0..ww])
                .mean_dims(&[2, 3])
                .reshape([b, c]);
            ((left - right) * 0.5, (top - bot) * 0.5)
        } else {
            let z0 = Tensor::zeros([b, c], &x.device());
            (z0.clone(), z0)
        };

        let pooled = Tensor::cat(vec![avg, max], 1); // [B, 640]
        let spatial = Tensor::cat(vec![horiz, vert], 1); // [B, 640]
        let hidden = activation::gelu(self.fc_hidden.forward(pooled))
            + activation::gelu(self.spatial_fc.forward(spatial)).mul_scalar(0.25);
        let raw_z = self.proj.forward(hidden);
        let z = l2_normalize_rows(raw_z.clone(), self.dim);
        let pred_txt = l2_normalize_rows(self.pred_text.forward(z.clone()), self.dim);
        (z, raw_z, pred_txt)
    }

    fn forward_all(&self, input: Tensor<4>) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let x = self.forward_spatial_map(input);
        self.forward_from_spatial_map(x)
    }

    fn forward_spatial_and_z(&self, input: Tensor<4>) -> (Tensor<2>, Tensor<4>) {
        let feat = self.forward_spatial_map(input);
        let (z, _, _) = self.forward_from_spatial_map(feat.clone());
        (z, feat)
    }
}

/// Pure-Rust neural Spatial-Pyramid ResSE vision encoder projecting `[B, 3, 128, 128]` RGB frames
/// into the `512d` linguistic semantic hypersphere (`VisionEncoder512`, `M50`).
#[derive(Module, Debug)]
pub struct NeuralVisionEncoder {
    tower: SpatialResSeVisionTower,
}

impl NeuralVisionEncoder {
    pub fn new(dim: usize, device: &Device) -> Self {
        Self {
            tower: SpatialResSeVisionTower::new(3, dim, device),
        }
    }

    pub fn dim(&self) -> usize {
        self.tower.dim
    }

    /// Returns `(z_unit, raw_z, pred_text_unit)`.
    pub fn forward_all(&self, images: Tensor<4>) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        self.tower.forward_all(images)
    }

    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        self.forward_all(images).0
    }

    /// Returns `(z_unit [B, dim], spatial_map [B, 320, 8, 8])` without altering any weights (`M60`).
    pub fn forward_with_spatial_map(&self, images: Tensor<4>) -> (Tensor<2>, Tensor<4>) {
        self.tower.forward_spatial_and_z(images)
    }

    /// Encodes a flat `[batch_n, 3, 128, 128]` CHW batch on an already-validated inference model,
    /// returning `(z_flat [batch_n * dim], spatial_tokens_flat [batch_n * 64 * 320])` (`M60`).
    pub fn encode_chw_batch_with_spatial(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        infer_device: &Device,
    ) -> Result<(Vec<f32>, Vec<f32>), WorkspaceError> {
        if batch_n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let expected_len = batch_n * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        if flat_chw.len() != expected_len {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected_len} CHW floats for batch_n={batch_n}, got {}",
                flat_chw.len()
            )));
        }
        let t = Tensor::<4>::from_data(
            TensorData::new(
                flat_chw.to_vec(),
                [batch_n, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE],
            ),
            infer_device,
        );
        let (z, feat) = self.forward_with_spatial_map(t);
        let [b, c, hh, ww] = feat.dims();
        // Permute [B, C, H, W] -> [B, H*W, C] so each of the 64 spatial cells is a contiguous 320d token.
        let tokens = feat.reshape([b, c, hh * ww]).swap_dims(1, 2);
        let z_vec = z
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let tok_vec = tokens
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok((z_vec, tok_vec))
    }

    /// Encodes a flat `[batch_n, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]` tensor on an
    /// already-validated inference model and `without_autodiff()` device.
    pub fn forward_chw_valid(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        infer_device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if batch_n == 0 {
            return Ok(Vec::new());
        }
        let expected_len = batch_n * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        if flat_chw.len() != expected_len {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected_len} CHW floats for batch_n={batch_n}, got {}",
                flat_chw.len()
            )));
        }
        let t = Tensor::<4>::from_data(
            TensorData::new(
                flat_chw.to_vec(),
                [batch_n, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE],
            ),
            infer_device,
        );
        self.forward(t)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))
    }

    pub fn encode_chw_batch(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if batch_n == 0 {
            return Ok(Vec::new());
        }
        let infer_device = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_device);
        valid.forward_chw_valid(flat_chw, batch_n, &infer_device)
    }

    pub fn encode_rgb_frame(
        &self,
        frame: &RgbImageFrame,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let chw = rgb_frame_to_chw(frame);
        self.encode_chw_batch(&chw, 1, device)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Broadcasted 2D-frequency + 1D-temporal residual block (`BC-ResNet`, Kim et al., Interspeech 2021).
#[derive(Module, Debug)]
struct BcResBlock {
    trans_conv: Option<Conv2d>,
    trans_gn: Option<GroupNorm>,
    skip_conv: Option<Conv2d>,
    skip_gn: Option<GroupNorm>,
    freq_conv: Conv2d,
    freq_gn: GroupNorm,
    temp_conv: Conv2d,
    temp_gn: GroupNorm,
    temp_pw: Conv2d,
    temp_pw_gn: GroupNorm,
}

impl BcResBlock {
    fn new(in_c: usize, out_c: usize, stride: [usize; 2], device: &Device) -> Self {
        let need_trans = in_c != out_c || stride != [1, 1];
        let (trans_conv, trans_gn, skip_conv, skip_gn) = if need_trans {
            (
                Some(
                    Conv2dConfig::new([in_c, out_c], [3, 3])
                        .with_stride(stride)
                        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                        .init(device),
                ),
                Some(GroupNormConfig::new(groups_for(out_c), out_c).init(device)),
                Some(
                    Conv2dConfig::new([in_c, out_c], [1, 1])
                        .with_stride(stride)
                        .init(device),
                ),
                Some(GroupNormConfig::new(groups_for(out_c), out_c).init(device)),
            )
        } else {
            (None, None, None, None)
        };
        Self {
            trans_conv,
            trans_gn,
            skip_conv,
            skip_gn,
            freq_conv: Conv2dConfig::new([out_c, out_c], [3, 1])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            freq_gn: GroupNormConfig::new(groups_for(out_c), out_c).init(device),
            temp_conv: Conv2dConfig::new([out_c, out_c], [1, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            temp_gn: GroupNormConfig::new(groups_for(out_c), out_c).init(device),
            temp_pw: Conv2dConfig::new([out_c, out_c], [1, 1]).init(device),
            temp_pw_gn: GroupNormConfig::new(groups_for(out_c), out_c).init(device),
        }
    }

    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let (x, skip) = match (&self.trans_conv, &self.trans_gn, &self.skip_conv, &self.skip_gn) {
            (Some(tc), Some(tgn), Some(sc), Some(sgn)) => {
                let x_t = activation::gelu(tgn.forward(tc.forward(input.clone())));
                let s_t = sgn.forward(sc.forward(input));
                (x_t, s_t)
            }
            _ => (input.clone(), input),
        };
        let f2 = activation::gelu(self.freq_gn.forward(self.freq_conv.forward(x)));
        // Frequency-average pool -> [B, C, 1, T], 1D temporal conv + normalized pointwise, broadcast back across F
        let f_avg = f2.clone().mean_dim(2);
        let f1 = activation::gelu(self.temp_gn.forward(self.temp_conv.forward(f_avg)));
        let f1_pw = self.temp_pw_gn.forward(self.temp_pw.forward(f1));
        activation::gelu(skip + (f2 + f1_pw) * 0.5)
    }
}

/// Dedicated BC-ResNet spectrogram backbone (`[B, 1, 40, 64] -> [B, 256, 5, 16] -> dim`)
/// preserving 6.7x higher time-frequency resolution than generic vision `ConvTower2d` (`M50`).
#[derive(Module, Debug)]
struct BcResNetAudioTower {
    stem_conv: Conv2d,
    stem_gn: GroupNorm,
    b1: BcResBlock,
    b2: BcResBlock,
    b3: BcResBlock,
    b4: BcResBlock,
    b4_res: BcResBlock,
    fc_hidden: Linear,
    proj: Linear,
    pred_text: Linear,
    dim: usize,
}

impl BcResNetAudioTower {
    fn new(dim: usize, device: &Device) -> Self {
        let c0 = 48usize;
        let c1 = 64usize;
        let c2 = 128usize;
        let c3 = 192usize;
        let c4 = 256usize;
        Self {
            stem_conv: Conv2dConfig::new([1, c0], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            stem_gn: GroupNormConfig::new(groups_for(c0), c0).init(device),
            b1: BcResBlock::new(c0, c1, [2, 1], device), // 40x64 -> 20x64
            b2: BcResBlock::new(c1, c2, [2, 2], device), // 20x64 -> 10x32
            b3: BcResBlock::new(c2, c3, [2, 2], device), // 10x32 -> 5x16
            b4: BcResBlock::new(c3, c4, [1, 1], device), // 5x16 -> 5x16
            b4_res: BcResBlock::new(c4, c4, [1, 1], device),
            fc_hidden: LinearConfig::new(c4 * 2, dim).init(device),
            proj: LinearConfig::new(dim, dim).init(device),
            pred_text: LinearConfig::new(dim, dim).init(device),
            dim,
        }
    }

    fn forward_all(&self, input: Tensor<4>) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let x = activation::gelu(self.stem_gn.forward(self.stem_conv.forward(input)));
        let x = self.b1.forward(x);
        let x = self.b2.forward(x);
        let x = self.b3.forward(x);
        let x = self.b4_res.forward(self.b4.forward(x));

        let [b, c, hh, ww] = x.dims();
        let avg = x.clone().mean_dims(&[2, 3]).reshape([b, c]);
        let max = x.reshape([b, c, hh * ww]).max_dim(2).reshape([b, c]);
        let pooled = Tensor::cat(vec![avg, max], 1); // [B, 512]
        let hidden = activation::gelu(self.fc_hidden.forward(pooled));
        let raw_z = self.proj.forward(hidden);
        let z = l2_normalize_rows(raw_z.clone(), self.dim);
        let pred_txt = l2_normalize_rows(self.pred_text.forward(z.clone()), self.dim);
        (z, raw_z, pred_txt)
    }
}

/// Pure-Rust neural BC-ResNet log-Mel spectrogram encoder projecting `[B, 1, 40, 64]` audio clips
/// into the `512d` linguistic semantic hypersphere (`AudioEncoder512`, `M50`).
#[derive(Module, Debug)]
pub struct NeuralAudioEncoder {
    tower: BcResNetAudioTower,
}

impl NeuralAudioEncoder {
    pub fn new(dim: usize, device: &Device) -> Self {
        Self {
            tower: BcResNetAudioTower::new(dim, device),
        }
    }

    pub fn dim(&self) -> usize {
        self.tower.dim
    }

    /// Returns `(z_unit, raw_z, pred_text_unit)`.
    pub fn forward_all(&self, spectrograms: Tensor<4>) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        self.tower.forward_all(spectrograms)
    }

    pub fn forward(&self, spectrograms: Tensor<4>) -> Tensor<2> {
        self.forward_all(spectrograms).0
    }

    /// Encodes a flat `[batch_n, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]` tensor on an
    /// already-validated inference model and `without_autodiff()` device.
    pub fn forward_mel_valid(
        &self,
        flat_mel: &[f32],
        batch_n: usize,
        infer_device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if batch_n == 0 {
            return Ok(Vec::new());
        }
        let expected_len = batch_n * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
        if flat_mel.len() != expected_len {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected_len} Mel floats for batch_n={batch_n}, got {}",
                flat_mel.len()
            )));
        }
        let t = Tensor::<4>::from_data(
            TensorData::new(
                flat_mel.to_vec(),
                [batch_n, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES],
            ),
            infer_device,
        );
        self.forward(t)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))
    }

    pub fn encode_mel_batch(
        &self,
        flat_mel: &[f32],
        batch_n: usize,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if batch_n == 0 {
            return Ok(Vec::new());
        }
        let infer_device = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_device);
        valid.forward_mel_valid(flat_mel, batch_n, &infer_device)
    }

    pub fn encode_waveform(
        &self,
        samples: &[f32],
        sample_rate: u32,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let mel = waveform_to_log_mel_40x64(samples, sample_rate);
        self.encode_mel_batch(&mel, 1, device)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Number of consecutive frames aggregated by [`TemporalVisionEncoder`] (`V-JEPA` clip window).
pub const VIDEO_CLIP_FRAMES: usize = 4;

/// Action conditioning dimension expected by [`TemporalVisionEncoder::forward_clip`].
pub const TEMPORAL_VISION_ACTION_DIM: usize = 8;

/// Spatial grid patch count (`8x8`) matching `VisionDualTowerEncoder::forward_with_spatial_map`.
pub const SPATIAL_TEMPORAL_PATCHES: usize = 64;
/// Spatial channel width (`320`) matching `VisionDualTowerEncoder::forward_with_spatial_map`.
pub const SPATIAL_TEMPORAL_CHANNELS: usize = 320;
/// Attention heads for divided space-time blocks (`320 / 5 = 64` head dim).
pub const SPATIAL_TEMPORAL_HEADS: usize = 5;
/// FFN hidden dimension for divided space-time blocks.
pub const SPATIAL_TEMPORAL_FF_DIM: usize = 640;
/// Number of TimeSformer divided space-time Pre-LN blocks (`R-286`).
pub const SPATIAL_TEMPORAL_BLOCKS: usize = 2;

/// Converts `VisionDualTowerEncoder` spatial maps `[N, 320, 8, 8]` into patch tokens `[N, 64, 320]`.
pub fn spatial_map_to_patches(map: Tensor<4>) -> Tensor<3> {
    let [n, c, h, w] = map.dims();
    map.reshape([n, c, h * w]).swap_dims(1, 2)
}

/// Multi-head self-attention block used along temporal (`T`) or spatial (`P`) axes (`R-286`).
#[derive(Module, Debug)]
struct SpaceTimeSelfAttn {
    qkv: Linear,
    out: Linear,
    n_heads: usize,
    head_dim: usize,
}

impl SpaceTimeSelfAttn {
    fn new(d_model: usize, n_heads: usize, device: &Device) -> Self {
        let head_dim = d_model / n_heads;
        Self {
            qkv: LinearConfig::new(d_model, d_model * 3)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            out: LinearConfig::new(d_model, d_model)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            n_heads,
            head_dim,
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, s, d] = x.dims();
        let qkv = self
            .qkv
            .forward(x)
            .reshape([b, s, 3, self.n_heads, self.head_dim]);
        let q = qkv
            .clone()
            .slice([0..b, 0..s, 0..1, 0..self.n_heads, 0..self.head_dim])
            .reshape([b, s, self.n_heads, self.head_dim])
            .swap_dims(1, 2); // [B, H, S, Dh]
        let k = qkv
            .clone()
            .slice([0..b, 0..s, 1..2, 0..self.n_heads, 0..self.head_dim])
            .reshape([b, s, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..b, 0..s, 2..3, 0..self.n_heads, 0..self.head_dim])
            .reshape([b, s, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let scale = (self.head_dim as f32).sqrt().recip();
        let attn = activation::softmax(q.matmul(k.swap_dims(2, 3)).mul_scalar(scale), 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, s, d]);
        self.out.forward(ctx)
    }
}

/// TimeSformer divided space-time Pre-LN Transformer block (`R-286`):
/// temporal attention per patch (`[B*64, 4, 320]`) -> spatial attention per frame (`[B*4, 64, 320]`) -> FFN.
#[derive(Module, Debug)]
struct DividedSpaceTimeBlock {
    temp_norm: LayerNorm,
    temp_attn: SpaceTimeSelfAttn,
    spat_norm: LayerNorm,
    spat_attn: SpaceTimeSelfAttn,
    ff_norm: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}

impl DividedSpaceTimeBlock {
    fn new(d_model: usize, n_heads: usize, d_ff: usize, device: &Device) -> Self {
        Self {
            temp_norm: LayerNormConfig::new(d_model).init(device),
            temp_attn: SpaceTimeSelfAttn::new(d_model, n_heads, device),
            spat_norm: LayerNormConfig::new(d_model).init(device),
            spat_attn: SpaceTimeSelfAttn::new(d_model, n_heads, device),
            ff_norm: LayerNormConfig::new(d_model).init(device),
            ff1: LinearConfig::new(d_model, d_ff).init(device),
            ff2: LinearConfig::new(d_ff, d_model)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, t, p, c] = x.dims();
        // 1. Temporal self-attention across T independently for each spatial patch p.
        let x_temp_in = self
            .temp_norm
            .forward(x.clone())
            .swap_dims(1, 2)
            .reshape([b * p, t, c]);
        let x_temp_out = self
            .temp_attn
            .forward(x_temp_in)
            .reshape([b, p, t, c])
            .swap_dims(1, 2);
        let x = x + x_temp_out;

        // 2. Spatial self-attention across P independently for each timestep t.
        let x_spat_in = self.spat_norm.forward(x.clone()).reshape([b * t, p, c]);
        let x_spat_out = self.spat_attn.forward(x_spat_in).reshape([b, t, p, c]);
        let x = x + x_spat_out;

        // 3. Pre-LN GELU FFN.
        let h = activation::gelu(self.ff1.forward(self.ff_norm.forward(x.clone())));
        x + self.ff2.forward(h)
    }
}

/// Patch-level `SpatialTemporalPredictor` (`H6`, `R-283`/`R-284`/`R-285`/`R-286`).
///
/// Replaces the globally pooled `512d` MLP predictor: operates directly on `[B, 4, 64, 320]`
/// spatial patch grids with explicit finite-difference velocity embeddings (`R-284`),
/// divided space-time Pre-LN Transformer blocks (`R-286`), and a gated inertial prior +
/// interaction residual readout (`R-285`).
#[derive(Module, Debug)]
pub struct SpatialTemporalPredictor {
    vel_proj: Linear,
    spatial_pos: burn::module::Param<Tensor<4>>,
    temporal_pos: burn::module::Param<Tensor<4>>,
    action_proj: Linear,
    blocks: Vec<DividedSpaceTimeBlock>,
    final_norm: LayerNorm,
    inertia_gate: Linear,
    spatial_head: Linear,
    hub_head: Linear,
    dim: usize,
}

impl SpatialTemporalPredictor {
    pub fn new(dim: usize, device: &Device) -> Self {
        let d = dim.max(8);
        let c = SPATIAL_TEMPORAL_CHANNELS;
        let p = SPATIAL_TEMPORAL_PATCHES;
        let t = VIDEO_CLIP_FRAMES;
        let spatial_pos = burn::module::Param::from_tensor(Tensor::random(
            [1, 1, p, c],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            device,
        ));
        let temporal_pos = burn::module::Param::from_tensor(Tensor::random(
            [1, t, 1, c],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            device,
        ));
        let blocks = (0..SPATIAL_TEMPORAL_BLOCKS)
            .map(|_| {
                DividedSpaceTimeBlock::new(
                    c,
                    SPATIAL_TEMPORAL_HEADS,
                    SPATIAL_TEMPORAL_FF_DIM,
                    device,
                )
            })
            .collect();
        Self {
            vel_proj: LinearConfig::new(c, c)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            spatial_pos,
            temporal_pos,
            action_proj: LinearConfig::new(TEMPORAL_VISION_ACTION_DIM, c)
                .with_bias(false)
                .init(device),
            blocks,
            final_norm: LayerNormConfig::new(c).init(device),
            inertia_gate: LinearConfig::new(c, 1).init(device),
            spatial_head: LinearConfig::new(c, c)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            hub_head: LinearConfig::new(c, d)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            dim: d,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Bilinearly resamples `spatial_pos` (`[1, 1, 64, C]`, canonical `8×8` grid) onto an arbitrary
    /// `grid_h × grid_w` grid via a constant `[gh*gw, 64]` weight matrix (pure Burn, differentiable).
    fn interpolate_spatial_pos(
        spatial_pos: Tensor<4>,
        grid_h: usize,
        grid_w: usize,
    ) -> Tensor<4> {
        let [_, _, p_src, c] = spatial_pos.dims();
        if grid_h * grid_w == p_src && grid_h == 8 && grid_w == 8 {
            return spatial_pos;
        }
        let dev = spatial_pos.device();
        let src_side = 8usize;
        let gh = grid_h.max(1);
        let gw = grid_w.max(1);
        let n_dst = gh * gw;
        let mut w_mat = vec![0.0f32; n_dst * p_src];
        for dy in 0..gh {
            let sy = if gh > 1 {
                (dy as f32) * ((src_side - 1) as f32) / ((gh - 1) as f32)
            } else {
                0.5 * (src_side - 1) as f32
            };
            let y0 = (sy.floor() as usize).min(src_side - 1);
            let y1 = (y0 + 1).min(src_side - 1);
            let wy = sy - y0 as f32;
            for dx in 0..gw {
                let sx = if gw > 1 {
                    (dx as f32) * ((src_side - 1) as f32) / ((gw - 1) as f32)
                } else {
                    0.5 * (src_side - 1) as f32
                };
                let x0 = (sx.floor() as usize).min(src_side - 1);
                let x1 = (x0 + 1).min(src_side - 1);
                let wx = sx - x0 as f32;
                let row = (dy * gw + dx) * p_src;
                if y0 * src_side + x0 < p_src {
                    w_mat[row + y0 * src_side + x0] += (1.0 - wx) * (1.0 - wy);
                }
                if y0 * src_side + x1 < p_src {
                    w_mat[row + y0 * src_side + x1] += wx * (1.0 - wy);
                }
                if y1 * src_side + x0 < p_src {
                    w_mat[row + y1 * src_side + x0] += (1.0 - wx) * wy;
                }
                if y1 * src_side + x1 < p_src {
                    w_mat[row + y1 * src_side + x1] += wx * wy;
                }
            }
        }
        let w_t = Tensor::<2>::from_data(TensorData::new(w_mat, [n_dst, p_src]), &dev);
        let pos_2d = spatial_pos.reshape([p_src, c]);
        w_t.matmul(pos_2d).reshape([1, 1, n_dst, c])
    }

    /// Forward pass over arbitrary `grid_h × grid_w` spatial patch grids `[B, T, gh*gw, C]`.
    pub fn forward_spatial_clip_grid(
        &self,
        frames_spatial: Tensor<4>,
        grid_h: usize,
        grid_w: usize,
        action_opt: Option<Tensor<2>>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<3>, Tensor<2>) {
        let [b, t, p, c] = frames_spatial.dims();
        let dev = frames_spatial.device();
        let last_idx = t.saturating_sub(1);
        let prev_idx = t.saturating_sub(2);

        // Explicit finite-difference velocity input (R-284): v_0 = 0, v_t = x_t - x_{t-1}.
        let v_zero = Tensor::<4>::zeros([b, 1, p, c], &dev);
        let v_seq = if t > 1 {
            let cur = frames_spatial.clone().slice([0..b, 1..t, 0..p, 0..c]);
            let prv = frames_spatial.clone().slice([0..b, 0..(t - 1), 0..p, 0..c]);
            Tensor::cat(vec![v_zero, cur - prv], 1)
        } else {
            v_zero
        };
        let pos_sp = if grid_h == 8 && grid_w == 8 && p == SPATIAL_TEMPORAL_PATCHES {
            self.spatial_pos.val()
        } else {
            Self::interpolate_spatial_pos(self.spatial_pos.val(), grid_h, grid_w)
        };
        let mut h = frames_spatial.clone()
            + self.vel_proj.forward(v_seq)
            + pos_sp
            + self.temporal_pos.val().slice([0..1, 0..t, 0..1, 0..c]);
        if let Some(act) = action_opt {
            let act_b = self.action_proj.forward(act).reshape([b, 1, 1, c]);
            h = h + act_b;
        }

        for block in &self.blocks {
            h = block.forward(h);
        }
        h = self.final_norm.forward(h);

        // Gated inertial prior + interaction residual readout (R-285).
        let x_last = frames_spatial
            .clone()
            .slice([0..b, last_idx..(last_idx + 1), 0..p, 0..c])
            .reshape([b, p, c]);
        let x_prev = frames_spatial
            .slice([0..b, prev_idx..(prev_idx + 1), 0..p, 0..c])
            .reshape([b, p, c]);
        let h_last = h
            .clone()
            .slice([0..b, last_idx..(last_idx + 1), 0..p, 0..c])
            .reshape([b, p, c]);
        let gamma = activation::sigmoid(self.inertia_gate.forward(h_last.clone())); // [B, P, 1]
        let delta = self.spatial_head.forward(h_last); // [B, P, C]
        let pred_next_spatial = x_last.clone() + gamma * (x_last - x_prev) + delta;

        let clip_mean = h.mean_dim(1).mean_dim(2).reshape([b, c]);
        let clip_raw = self.hub_head.forward(clip_mean);
        let clip_z = l2_normalize_rows(clip_raw.clone(), self.dim);

        let pred_mean = pred_next_spatial.clone().mean_dim(1).reshape([b, c]);
        let pred_next_z = l2_normalize_rows(self.hub_head.forward(pred_mean), self.dim);

        (clip_z, clip_raw, pred_next_spatial, pred_next_z)
    }

    /// Full forward pass over `[B, T=4, P, C=320]` spatial patch grids (infers `(gh, gw)` from `P`).
    ///
    /// Returns `(clip_z_unit [B,D], clip_raw [B,D], pred_next_spatial [B,P,320], pred_next_z_unit [B,D])`.
    pub fn forward_spatial_clip_full(
        &self,
        frames_spatial: Tensor<4>,
        action_opt: Option<Tensor<2>>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<3>, Tensor<2>) {
        let [_, _, p, _] = frames_spatial.dims();
        let (gh, gw) = if p == SPATIAL_TEMPORAL_PATCHES {
            (8, 8)
        } else {
            let s = (p as f64).sqrt().round() as usize;
            if s > 0 && s * s == p {
                (s, s)
            } else {
                (1, p.max(1))
            }
        };
        self.forward_spatial_clip_grid(frames_spatial, gh, gw, action_opt)
    }

    /// Predicts `(pred_next_spatial [B, 64, 320], pred_next_z_unit [B, D])` from `[B, 4, 64, 320]`.
    pub fn forward_spatial_clip(
        &self,
        frames_spatial: Tensor<4>,
        action_opt: Option<Tensor<2>>,
    ) -> (Tensor<3>, Tensor<2>) {
        let (_, _, pred_next_spatial, pred_next_z) =
            self.forward_spatial_clip_full(frames_spatial, action_opt);
        (pred_next_spatial, pred_next_z)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)?;
        let meta_path = path.with_extension("meta.json");
        let meta = serde_json::json!({
            "arch": "SpatialTemporalPredictor",
            "dim": self.dim,
            "patches": SPATIAL_TEMPORAL_PATCHES,
            "channels": SPATIAL_TEMPORAL_CHANNELS,
            "frames": VIDEO_CLIP_FRAMES,
            "heads": SPATIAL_TEMPORAL_HEADS,
            "ff_dim": SPATIAL_TEMPORAL_FF_DIM,
            "blocks": SPATIAL_TEMPORAL_BLOCKS,
            "params": self.param_count(),
            "refs": ["R-283", "R-284", "R-285", "R-286"],
        });
        if let Ok(body) = serde_json::to_string_pretty(&meta) {
            let _ = fs::write(meta_path, body);
        }
        Ok(())
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

const ROI_LRU_CACHE_CAP: usize = 64;

#[derive(Debug, Default)]
struct RoiCropLruCache {
    order: VecDeque<(u64, usize, usize)>,
    entries: HashMap<(u64, usize, usize), Vec<f32>>,
}

impl RoiCropLruCache {
    fn get(&mut self, key: (u64, usize, usize)) -> Option<Vec<f32>> {
        let val = self.entries.get(&key)?.clone();
        if let Some(pos) = self.order.iter().position(|k| *k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
        Some(val)
    }

    fn insert(&mut self, key: (u64, usize, usize), emb: Vec<f32>) {
        use std::collections::hash_map::Entry;
        if let Entry::Occupied(mut slot) = self.entries.entry(key) {
            slot.insert(emb);
            if let Some(pos) = self.order.iter().position(|k| *k == key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            return;
        }
        if self.entries.len() >= ROI_LRU_CACHE_CAP {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            }
        }
        self.order.push_back(key);
        self.entries.insert(key, emb);
    }
}

fn fnv1a_chw_hash(chw: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in chw {
        h ^= v.to_bits() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Output of batched coarse + native-pixel ROI multi-crop encoding.
#[derive(Debug, Clone)]
pub struct MultiCropVisionOutcome {
    pub embedding: Vec<f32>,
    pub slots: Vec<Vec<f32>>,
    pub slot_boxes: Vec<[f32; 4]>,
    pub cache_hits: usize,
    pub cache_misses: usize,
}

/// Shared, pre-validated neural vision, audio, and optional temporal-video encoder holder for live pipelines.
///
#[derive(Debug, Clone)]
enum LoadedEnvAudio {
    V2(Arc<crate::audio_env_v2::AudioEnvEncoderV2>),
    Compact(Arc<EnvironmentalAudioEncoder>),
}

/// Validates and moves loaded encoders onto `device.without_autodiff()` once at construction
/// so live image, video, and audio encoding executes without repeated `.valid()` copies.
#[derive(Debug, Clone)]
pub struct NeuralPerceptualEncoders {
    vision: Option<Arc<NeuralVisionEncoder>>,
    vision_dual: Option<Arc<VisionDualTowerEncoder>>,
    vision_bind: Option<Arc<VisionBindModule>>,
    audio: Option<Arc<NeuralAudioEncoder>>,
    audio_env: Option<LoadedEnvAudio>,
    audio_gate: AudioStreamGate,
    speech_stream: Option<Arc<StreamingSpeechEncoder>>,
    temporal_vision: Option<Arc<SpatialTemporalPredictor>>,
    vision_input_hw: (usize, usize),
    roi_cache: Arc<Mutex<RoiCropLruCache>>,
    device: Device,
    dim: usize,
}

/// `(fused_embedding, plane1_slots)` returned by single-pass multi-slot vision encoding (`M119`).
pub type EmbeddingWithSlots = (Vec<f32>, Vec<Vec<f32>>);

/// `(fused_embedding, transcript, confidence, plane1_slots)` returned by dual-stream audio encoding (`M117`/`M119`).
pub type AudioTranscriptWithSlots = (Vec<f32>, String, f32, Vec<Vec<f32>>);

impl NeuralPerceptualEncoders {
    /// Returns the loaded neural vision encoder, if available.
    pub fn vision_encoder(&self) -> Option<&NeuralVisionEncoder> {
        self.vision.as_deref()
    }

    /// Returns the loaded M120 compact vision dual-tower encoder, if available.
    pub fn vision_dual_tower(&self) -> Option<&VisionDualTowerEncoder> {
        self.vision_dual.as_deref()
    }

    /// Creates an empty holder that triggers handcrafted descriptor fallbacks.
    pub fn empty(dim: usize, device: Device) -> Self {
        Self {
            vision: None,
            vision_dual: None,
            vision_bind: None,
            audio: None,
            audio_env: None,
            audio_gate: AudioStreamGate::default(),
            speech_stream: None,
            temporal_vision: None,
            vision_input_hw: (VISION_INPUT_SIZE, VISION_INPUT_SIZE),
            roi_cache: Arc::new(Mutex::new(RoiCropLruCache::default())),
            device: device.without_autodiff(),
            dim,
        }
    }

    /// Wraps optional pre-built encoders matching `dim`, validating them once on `device`.
    pub fn from_encoders(
        vision: Option<NeuralVisionEncoder>,
        audio: Option<NeuralAudioEncoder>,
        dim: usize,
        device: Device,
    ) -> Self {
        let infer_device = device.without_autodiff();
        let vision = vision
            .filter(|v| dim > 0 && v.dim() == dim)
            .map(|v| Arc::new(v.valid().to_device(&infer_device)));
        let audio = audio
            .filter(|a| dim > 0 && a.dim() == dim)
            .map(|a| Arc::new(a.valid().to_device(&infer_device)));
        Self {
            vision,
            vision_dual: None,
            vision_bind: None,
            audio,
            audio_env: None,
            audio_gate: AudioStreamGate::default(),
            speech_stream: None,
            temporal_vision: None,
            vision_input_hw: (VISION_INPUT_SIZE, VISION_INPUT_SIZE),
            roi_cache: Arc::new(Mutex::new(RoiCropLruCache::default())),
            device: infer_device,
            dim,
        }
    }

    /// Loads `vision_encoder_{dim}d.bpk`, `audio_encoder_{dim}d.bpk`, and optional
    /// `temporal_vision_{dim}d.bpk` if present in `ckpt_dir`.
    /// Missing files silently resolve to `None`; corrupt checkpoints log a warning and fall back.
    pub fn load_from_checkpoint_dir(ckpt_dir: &Path, dim: usize, device: &Device) -> Self {
        let infer_device = device.clone().without_autodiff();
        if dim == 0 {
            return Self::empty(dim, infer_device);
        }
        let dual_path = ckpt_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
        let mut vision_input_hw = (VISION_INPUT_SIZE, VISION_INPUT_SIZE);
        let vision_dual = if dual_path.is_file() {
            match VisionDualTowerEncoder::new(dim, &infer_device).load_checkpoint(&dual_path) {
                Ok(enc) => {
                    if let Some(meta) =
                        VisionDualTowerMeta::load(&VisionDualTowerMeta::meta_path_for(&dual_path))
                    {
                        let [h, w] = meta.default_input_size;
                        if h >= 32 && w >= 32 && h.is_multiple_of(16) && w.is_multiple_of(16) {
                            vision_input_hw = (h, w);
                        }
                    }
                    Some(Arc::new(enc.valid().to_device(&infer_device)))
                }
                Err(err) => {
                    eprintln!(
                        "[neural_encoders] warning: failed loading '{}': {err}; falling back to legacy vision encoder",
                        dual_path.display()
                    );
                    None
                }
            }
        } else {
            None
        };

        let vision_path = ckpt_dir.join(format!("vision_encoder_{dim}d.bpk"));
        let vision = if vision_dual.is_none() && vision_path.is_file() {
            match NeuralVisionEncoder::new(dim, &infer_device).load_checkpoint(&vision_path) {
                Ok(enc) => Some(Arc::new(enc.valid().to_device(&infer_device))),
                Err(err) => {
                    eprintln!(
                        "[neural_encoders] warning: failed loading '{}': {err}; falling back to handcrafted vision descriptor",
                        vision_path.display()
                    );
                    None
                }
            }
        } else {
            None
        };

        let audio_path = ckpt_dir.join(format!("audio_encoder_{dim}d.bpk"));
        let audio = if audio_path.is_file() {
            match NeuralAudioEncoder::new(dim, &infer_device).load_checkpoint(&audio_path) {
                Ok(enc) => Some(Arc::new(enc.valid().to_device(&infer_device))),
                Err(err) => {
                    eprintln!(
                        "[neural_encoders] warning: failed loading '{}': {err}; falling back to handcrafted audio descriptor",
                        audio_path.display()
                    );
                    None
                }
            }
        } else {
            None
        };

        let temp_path = ckpt_dir.join(format!("temporal_vision_{dim}d.bpk"));
        let temporal_vision = if temp_path.is_file() {
            match SpatialTemporalPredictor::new(dim, &infer_device).load_checkpoint(&temp_path) {
                Ok(enc) => Some(Arc::new(enc.valid().to_device(&infer_device))),
                Err(err) => {
                    eprintln!(
                        "[neural_encoders] warning: failed loading '{}': {err}; falling back to single-frame video mean",
                        temp_path.display()
                    );
                    None
                }
            }
        } else {
            None
        };

        let vb_path = ckpt_dir.join(format!("{VISION_BIND_CKPT_BASENAME}_{dim}d.bpk"));
        let vision_bind = if (vision_dual.is_some() || vision.is_some()) && vb_path.is_file() {
            match VisionBindModule::new(dim, &infer_device).load_checkpoint(&vb_path) {
                Ok(vb) => Some(Arc::new(vb.valid().to_device(&infer_device))),
                Err(err) => {
                    eprintln!(
                        "[neural_encoders] warning: failed loading '{}': {err}; skipping VisionBind slot anchor",
                        vb_path.display()
                    );
                    None
                }
            }
        } else {
            None
        };

        let ss_path = ckpt_dir.join(format!("speech_stream_{dim}d.bpk"));
        let speech_stream = if ss_path.is_file() {
            match StreamingSpeechEncoder::new(&StreamingSpeechConfig::for_dim(dim), &infer_device)
                .load_checkpoint(&ss_path)
            {
                Ok(ss) => Some(Arc::new(ss.valid().to_device(&infer_device))),
                Err(err) => {
                    eprintln!(
                        "[neural_encoders] warning: failed loading '{}': {err}; skipping StreamingSpeechEncoder",
                        ss_path.display()
                    );
                    None
                }
            }
        } else {
            None
        };

        let audio_env_path = ckpt_dir.join(format!("{AUDIO_ENV_CKPT_BASENAME}_{dim}d.bpk"));
        let (audio_env, audio_gate) = if audio_env_path.is_file() {
            let meta = AudioEnvEncoderMeta::load_for_ckpt(&audio_env_path);
            let gate = AudioStreamGate::new(meta.map(|m| m.gate).unwrap_or_default());
            if dim == crate::audio_env_v2::AUDIO_V2_OUT_DIM {
                match crate::audio_env_v2::AudioEnvEncoderV2::new(&infer_device)
                    .load_checkpoint(&audio_env_path)
                {
                    Ok(enc) => (
                        Some(LoadedEnvAudio::V2(Arc::new(enc.valid().to_device(&infer_device)))),
                        gate,
                    ),
                    Err(err) => {
                        eprintln!(
                            "[neural_encoders] warning: failed loading v2 '{}': {err}; skipping AudioEnvEncoderV2",
                            audio_env_path.display()
                        );
                        (None, AudioStreamGate::default())
                    }
                }
            } else {
                match EnvironmentalAudioEncoder::new(dim, &infer_device)
                    .load_checkpoint(&audio_env_path)
                {
                    Ok(enc) => (
                        Some(LoadedEnvAudio::Compact(Arc::new(
                            enc.valid().to_device(&infer_device),
                        ))),
                        gate,
                    ),
                    Err(err) => {
                        eprintln!(
                            "[neural_encoders] warning: failed loading '{}': {err}; skipping EnvironmentalAudioEncoder",
                            audio_env_path.display()
                        );
                        (None, AudioStreamGate::default())
                    }
                }
            }
        } else {
            (None, AudioStreamGate::default())
        };

        Self {
            vision,
            vision_dual,
            vision_bind,
            audio,
            audio_env,
            audio_gate,
            speech_stream,
            temporal_vision,
            vision_input_hw,
            roi_cache: Arc::new(Mutex::new(RoiCropLruCache::default())),
            device: infer_device,
            dim,
        }
    }

    /// Returns the preferred `(height, width)` input resolution for the active vision encoder.
    pub fn vision_input_hw(&self) -> (usize, usize) {
        self.vision_input_hw
    }

    pub fn has_vision(&self) -> bool {
        self.vision_dual.is_some() || self.vision.is_some()
    }

    pub fn has_vision_bind(&self) -> bool {
        self.vision_bind.is_some()
    }

    pub fn vision_binder(&self) -> Option<&VisionBindModule> {
        self.vision_bind.as_deref()
    }

    pub fn has_audio(&self) -> bool {
        self.audio.is_some()
    }

    pub fn has_audio_env(&self) -> bool {
        self.audio_env.is_some()
    }

    pub fn audio_env_encoder(&self) -> Option<&EnvironmentalAudioEncoder> {
        match self.audio_env.as_ref() {
            Some(LoadedEnvAudio::Compact(e)) => Some(e.as_ref()),
            _ => None,
        }
    }

    pub fn audio_env_v2_encoder(&self) -> Option<&crate::audio_env_v2::AudioEnvEncoderV2> {
        match self.audio_env.as_ref() {
            Some(LoadedEnvAudio::V2(e)) => Some(e.as_ref()),
            _ => None,
        }
    }

    pub fn audio_gate(&self) -> &AudioStreamGate {
        &self.audio_gate
    }

    /// Attaches an environmental audio encoder (`Encoder B`, `M117`) and optional gate config.
    pub fn with_audio_env(
        mut self,
        env_enc: Option<EnvironmentalAudioEncoder>,
        gate_cfg: Option<AudioStreamGateConfig>,
    ) -> Self {
        let infer_device = self.device.clone();
        self.audio_env = env_enc
            .filter(|e| self.dim > 0 && e.dim() == self.dim)
            .map(|e| LoadedEnvAudio::Compact(Arc::new(e.valid().to_device(&infer_device))));
        if let Some(cfg) = gate_cfg {
            self.audio_gate = AudioStreamGate::new(cfg);
        }
        self
    }

    pub fn has_speech_stream(&self) -> bool {
        self.speech_stream.is_some()
    }

    pub fn speech_streamer(&self) -> Option<&StreamingSpeechEncoder> {
        self.speech_stream.as_deref()
    }

    pub fn has_temporal_vision(&self) -> bool {
        self.temporal_vision.is_some()
    }

    /// Returns the loaded patch-level [`SpatialTemporalPredictor`], if available.
    pub fn spatial_predictor(&self) -> Option<&SpatialTemporalPredictor> {
        self.temporal_vision.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn for_vision_temporal_test(
        vision: NeuralVisionEncoder,
        temporal_vision: SpatialTemporalPredictor,
        dim: usize,
        device: Device,
    ) -> Self {
        let infer_device = device.without_autodiff();
        Self {
            vision: Some(Arc::new(vision.valid().to_device(&infer_device))),
            vision_dual: None,
            vision_bind: None,
            audio: None,
            audio_env: None,
            audio_gate: AudioStreamGate::default(),
            speech_stream: None,
            temporal_vision: Some(Arc::new(temporal_vision.valid().to_device(&infer_device))),
            vision_input_hw: (VISION_INPUT_SIZE, VISION_INPUT_SIZE),
            roi_cache: Arc::new(Mutex::new(RoiCropLruCache::default())),
            device: infer_device,
            dim,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Encodes a batch of flat `CHW` images at `(height, width)` returning
    /// `(z [batch_n * dim], spatial_tokens [batch_n * gh * gw * 320], gh, gw)`
    /// via [`VisionDualTowerEncoder`] when loaded, else legacy `8×8` [`NeuralVisionEncoder`], or `Ok(None)`.
    #[allow(clippy::type_complexity)]
    pub fn encode_chw_batch_with_spatial_hw(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        height: usize,
        width: usize,
    ) -> Result<Option<(Vec<f32>, Vec<f32>, usize, usize)>, WorkspaceError> {
        if let Some(ref dual) = self.vision_dual {
            return dual
                .encode_chw_hw_batch_with_spatial(flat_chw, batch_n, height, width, &self.device)
                .map(Some);
        }
        if let Some(ref vision) = self.vision {
            if height != VISION_INPUT_SIZE || width != VISION_INPUT_SIZE {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "legacy NeuralVisionEncoder requires {VISION_INPUT_SIZE}x{VISION_INPUT_SIZE}, got {height}x{width}"
                )));
            }
            let (z, tok) = vision.encode_chw_batch_with_spatial(flat_chw, batch_n, &self.device)?;
            return Ok(Some((z, tok, 8, 8)));
        }
        Ok(None)
    }

    /// Encodes a batch of flat `CHW` images returning `(z [batch_n * dim], spatial_tokens [batch_n * 64 * 320])`
    /// via [`VisionDualTowerEncoder`] when loaded, else [`NeuralVisionEncoder`], or `Ok(None)`.
    #[allow(clippy::type_complexity)]
    pub fn encode_chw_batch_with_spatial(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>, WorkspaceError> {
        Ok(self
            .encode_chw_batch_with_spatial_hw(
                flat_chw,
                batch_n,
                VISION_INPUT_SIZE,
                VISION_INPUT_SIZE,
            )?
            .map(|(z, tok, _, _)| (z, tok)))
    }

    /// Encodes a single RGB frame via [`VisionDualTowerEncoder`] or [`NeuralVisionEncoder`]
    /// (+ optional M60 [`VisionBindModule`] slot-bound anchor blend) when loaded, or `Ok(None)`.
    pub fn encode_rgb_frame(
        &self,
        frame: &RgbImageFrame,
    ) -> Result<Option<Vec<f32>>, WorkspaceError> {
        if !self.has_vision() {
            return Ok(None);
        }
        if let Some(ref dual) = self.vision_dual {
            let (in_h, in_w) = self.vision_input_hw;
            let chw = rgb_frame_to_chw_sized(frame, in_w, in_h);
            if let Some(ref vb) = self.vision_bind {
                if let Ok((z_vec, tok_vec, gh, gw)) =
                    dual.encode_chw_hw_batch_with_spatial(&chw, 1, in_h, in_w, &self.device)
                {
                    if tok_vec.len() == gh * gw * SPATIAL_FEAT_DIM {
                        let sp_t = Tensor::<3>::from_data(
                            TensorData::new(tok_vec, [1, gh * gw, SPATIAL_FEAT_DIM]),
                            &self.device,
                        );
                        let bound = vb.binder.bind_slots_grid(sp_t, gh, gw);
                        if let Ok(anchor_vec) = bound
                            .pooled_anchor
                            .into_data()
                            .convert::<f32>()
                            .try_to_vec::<f32>()
                        {
                            if anchor_vec.len() == z_vec.len() {
                                let blended: Vec<f32> = z_vec
                                    .iter()
                                    .zip(anchor_vec.iter())
                                    .map(|(&z, &a)| 0.85 * z + 0.15 * a)
                                    .collect();
                                return Ok(Some(l2_normalize(&blended)));
                            }
                        }
                    }
                    return Ok(Some(l2_normalize(&z_vec)));
                }
            }
            let out = dual.forward_chw_hw_valid(&chw, 1, in_h, in_w, &self.device)?;
            return Ok(Some(out));
        }
        let chw = rgb_frame_to_chw(frame);
        if let Some(ref vb) = self.vision_bind {
            if let Ok(Some((z_vec, tok_vec))) = self.encode_chw_batch_with_spatial(&chw, 1) {
                if tok_vec.len() == CANVAS_CELLS * SPATIAL_FEAT_DIM {
                    let sp_t = Tensor::<3>::from_data(
                        TensorData::new(tok_vec, [1, CANVAS_CELLS, SPATIAL_FEAT_DIM]),
                        &self.device,
                    );
                    let bound = vb.binder.bind_slots(sp_t);
                    if let Ok(anchor_vec) = bound
                        .pooled_anchor
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                    {
                        if anchor_vec.len() == z_vec.len() {
                            let blended: Vec<f32> = z_vec
                                .iter()
                                .zip(anchor_vec.iter())
                                .map(|(&z, &a)| 0.85 * z + 0.15 * a)
                                .collect();
                            return Ok(Some(l2_normalize(&blended)));
                        }
                    }
                }
                return Ok(Some(l2_normalize(&z_vec)));
            }
        }
        if let Some(ref vision) = self.vision {
            let out = vision.forward_chw_valid(&chw, 1, &self.device)?;
            return Ok(Some(out));
        }
        Ok(None)
    }

    /// Encodes a single RGB frame and returns `(fused_embedding, plane1_slots)` in one GPU pass.
    /// When [`VisionDualTowerEncoder`] is active, `plane1_slots` contains `[z_sem, z_spat]`.
    pub fn encode_rgb_frame_with_slots(
        &self,
        frame: &RgbImageFrame,
    ) -> Result<Option<EmbeddingWithSlots>, WorkspaceError> {
        if !self.has_vision() {
            return Ok(None);
        }
        if let Some(ref dual) = self.vision_dual {
            let (in_h, in_w) = self.vision_input_hw;
            let gh = (in_h / 16).max(1);
            let gw = (in_w / 16).max(1);
            let chw = rgb_frame_to_chw_sized(frame, in_w, in_h);
            let (z_vec, z_sem, z_spat, tok_vec) =
                dual.forward_chw_hw_valid_with_streams(&chw, 1, in_h, in_w, &self.device)?;
            let emb = if let Some(ref vb) = self.vision_bind {
                if tok_vec.len() == gh * gw * SPATIAL_FEAT_DIM {
                    let sp_t = Tensor::<3>::from_data(
                        TensorData::new(tok_vec, [1, gh * gw, SPATIAL_FEAT_DIM]),
                        &self.device,
                    );
                    let bound = vb.binder.bind_slots_grid(sp_t, gh, gw);
                    if let Ok(anchor_vec) = bound
                        .pooled_anchor
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                    {
                        if anchor_vec.len() == z_vec.len() {
                            let blended: Vec<f32> = z_vec
                                .iter()
                                .zip(anchor_vec.iter())
                                .map(|(&z, &a)| 0.85 * z + 0.15 * a)
                                .collect();
                            l2_normalize(&blended)
                        } else {
                            l2_normalize(&z_vec)
                        }
                    } else {
                        l2_normalize(&z_vec)
                    }
                } else {
                    l2_normalize(&z_vec)
                }
            } else {
                l2_normalize(&z_vec)
            };
            let slots = vec![l2_normalize(&z_sem), l2_normalize(&z_spat)];
            return Ok(Some((emb, slots)));
        }
        Ok(self.encode_rgb_frame(frame)?.map(|e| (e, Vec::new())))
    }

    /// Batched coarse + native-pixel ROI multi-crop encoding.
    ///
    /// Batches `[global_letterbox, missed_roi_0, ...]` into a **single**
    /// `VisionDualTowerEncoder::forward_chw_hw_valid_with_streams` call, caches unchanged ROI
    /// crops by content hash in a 64-entry LRU, and emits `slots = [z_sem, z_spat, roi_0, ...]`
    /// with 1:1 normalized source bounding boxes `slot_boxes` (`[x, y, w, h]`).
    /// When `vision_bind` is loaded and the frame exceeds `vision_input_hw`, also appends one
    /// native-`16×16` foveated hub slot steered toward the primary ROI (or bottom-up APT peak).
    pub fn encode_rgb_frame_multicrop(
        &self,
        frame: &RgbImageFrame,
        rois: &[PixelRect],
    ) -> Result<Option<MultiCropVisionOutcome>, WorkspaceError> {
        if !self.has_vision() {
            return Ok(None);
        }
        let Some(ref dual) = self.vision_dual else {
            return Ok(self.encode_rgb_frame(frame)?.map(|emb| MultiCropVisionOutcome {
                embedding: emb,
                slots: Vec::new(),
                slot_boxes: Vec::new(),
                cache_hits: 0,
                cache_misses: 0,
            }));
        };
        let (in_h, in_w) = self.vision_input_hw;
        let gh = (in_h / 16).max(1);
        let gw = (in_w / 16).max(1);
        let global_chw = rgb_frame_to_chw_sized(frame, in_w, in_h);
        let img_stride = global_chw.len();

        let max_rois = rois.len().min(6);
        let mut roi_slots: Vec<Option<Vec<f32>>> = vec![None; max_rois];
        let mut roi_boxes: Vec<[f32; 4]> = Vec::with_capacity(max_rois);
        let mut miss_keys: Vec<(usize, (u64, usize, usize))> = Vec::new();
        let mut batch_flat = Vec::with_capacity((1 + max_rois) * img_stride);
        batch_flat.extend_from_slice(&global_chw);
        let mut cache_hits = 0usize;
        let mut cache_misses = 0usize;

        for (i, &rect) in rois.iter().take(max_rois).enumerate() {
            let (hwc, clamped) = crop_roi_rgb(frame, rect, in_w, in_h);
            roi_boxes.push(clamped.to_normalized(frame.width, frame.height));
            let mut roi_chw = Vec::with_capacity(img_stride);
            hwc_f32_to_chw_into(&hwc, in_w, in_h, &mut roi_chw);
            let key = (fnv1a_chw_hash(&roi_chw), in_h, in_w);
            let cached = self.roi_cache.lock().ok().and_then(|mut c| c.get(key));
            if let Some(emb) = cached {
                roi_slots[i] = Some(emb);
                cache_hits += 1;
            } else {
                batch_flat.extend_from_slice(&roi_chw);
                miss_keys.push((i, key));
                cache_misses += 1;
            }
        }

        let batch_n = 1 + miss_keys.len();
        let (z_shared_all, z_sem_all, z_spat_all, tok_all) =
            dual.forward_chw_hw_valid_with_streams(&batch_flat, batch_n, in_h, in_w, &self.device)?;
        let d = self.dim;
        let global_z = &z_shared_all[0..d];
        let global_sem = &z_sem_all[0..d];
        let global_spat = &z_spat_all[0..d];
        let global_tok_len = gh * gw * SPATIAL_FEAT_DIM;

        let emb = if let Some(ref vb) = self.vision_bind {
            if tok_all.len() >= global_tok_len {
                let sp_t = Tensor::<3>::from_data(
                    TensorData::new(tok_all[0..global_tok_len].to_vec(), [1, gh * gw, SPATIAL_FEAT_DIM]),
                    &self.device,
                );
                let bound = vb.binder.bind_slots_grid(sp_t, gh, gw);
                if let Ok(anchor_vec) = bound
                    .pooled_anchor
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                {
                    if anchor_vec.len() == d {
                        let blended: Vec<f32> = global_z
                            .iter()
                            .zip(anchor_vec.iter())
                            .map(|(&z, &a)| 0.85 * z + 0.15 * a)
                            .collect();
                        l2_normalize(&blended)
                    } else {
                        l2_normalize(global_z)
                    }
                } else {
                    l2_normalize(global_z)
                }
            } else {
                l2_normalize(global_z)
            }
        } else {
            l2_normalize(global_z)
        };

        for (miss_pos, &(slot_idx, key)) in miss_keys.iter().enumerate() {
            let b_idx = 1 + miss_pos;
            let roi_emb = l2_normalize(&z_shared_all[b_idx * d..(b_idx + 1) * d]);
            if let Ok(mut c) = self.roi_cache.lock() {
                c.insert(key, roi_emb.clone());
            }
            roi_slots[slot_idx] = Some(roi_emb);
        }

        let mut slots = Vec::with_capacity(2 + max_rois + 1);
        let mut slot_boxes = Vec::with_capacity(2 + max_rois + 1);
        slots.push(l2_normalize(global_sem));
        slot_boxes.push([0.0, 0.0, 1.0, 1.0]);
        slots.push(l2_normalize(global_spat));
        slot_boxes.push([0.0, 0.0, 1.0, 1.0]);
        for (idx, maybe_emb) in roi_slots.into_iter().enumerate() {
            if let Some(re) = maybe_emb {
                slots.push(re);
                slot_boxes.push(roi_boxes[idx]);
            }
        }

        // Append 1 native-16x16 foveated hub slot when frame exceeds the coarse encoder size.
        if let Some(ref vb) = self.vision_bind {
            if frame.width.max(frame.height) > (in_h.max(in_w) as u32) {
                let priors: Vec<crate::vision_bind::FixationPrior> = roi_boxes
                    .iter()
                    .take(1)
                    .map(|b| crate::vision_bind::FixationPrior {
                        x: (b[0] + 0.5 * b[2]) * 2.0 - 1.0,
                        y: (b[1] + 0.5 * b[3]) * 2.0 - 1.0,
                        weight: 1.5,
                        radius: 0.25,
                    })
                    .collect();
                let fix = crate::vision_bind::FoveatedTokenizer::select_surprise_fixation_multi_with_priors(
                    frame,
                    &[],
                    &priors,
                );
                if let Ok(mut fov_vecs) = vb.encode_foveated_hub(frame, &[fix], &self.device) {
                    if let Some(fv) = fov_vecs.pop() {
                        let fw = frame.width.max(1) as f32;
                        let fh = frame.height.max(1) as f32;
                        let cx = (fix.0 * 0.5 + 0.5) * fw;
                        let cy = (fix.1 * 0.5 + 0.5) * fh;
                        let half = 24.0f32;
                        let x0 = ((cx - half) / fw).clamp(0.0, 1.0);
                        let y0 = ((cy - half) / fh).clamp(0.0, 1.0);
                        let x1 = ((cx + half) / fw).clamp(x0, 1.0);
                        let y1 = ((cy + half) / fh).clamp(y0, 1.0);
                        slots.push(fv);
                        slot_boxes.push([x0, y0, (x1 - x0).max(1e-4), (y1 - y0).max(1e-4)]);
                    }
                }
            }
        }

        Ok(Some(MultiCropVisionOutcome {
            embedding: emb,
            slots,
            slot_boxes,
            cache_hits,
            cache_misses,
        }))
    }

    /// Encodes a batch of CHW tensors and returns `(fused_embedding, plane1_slots)` per item
    /// in a single GPU pass (`[z_sem, z_spat]` when [`VisionDualTowerEncoder`] is active).
    pub fn encode_chw_batch_with_slots(
        &self,
        chws: &[Vec<f32>],
    ) -> Result<Option<Vec<EmbeddingWithSlots>>, WorkspaceError> {
        if self.vision_dual.is_none() && self.vision.is_none() {
            return Ok(None);
        }
        if chws.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if let Some(ref dual) = self.vision_dual {
            let per_frame = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
            let mut flat = Vec::with_capacity(chws.len() * per_frame);
            for (idx, chw) in chws.iter().enumerate() {
                if chw.len() != per_frame {
                    return Err(WorkspaceError::InvalidConfig(format!(
                        "encode_chw_batch_with_slots item {idx} length {} != expected {per_frame}",
                        chw.len()
                    )));
                }
                flat.extend_from_slice(chw);
            }
            let (z_shared, z_sem, z_spat, _tok_vec) =
                dual.forward_chw_valid_with_streams(&flat, chws.len(), &self.device)?;
            let d = self.dim.max(1);
            if z_shared.len() != chws.len() * d
                || z_sem.len() != chws.len() * d
                || z_spat.len() != chws.len() * d
            {
                return Err(WorkspaceError::TensorRead(format!(
                    "expected {} floats from dual vision CHW batch",
                    chws.len() * d
                )));
            }
            let mut out = Vec::with_capacity(chws.len());
            for i in 0..chws.len() {
                let s = i * d;
                let e = s + d;
                let emb = l2_normalize(&z_shared[s..e]);
                let slots = vec![l2_normalize(&z_sem[s..e]), l2_normalize(&z_spat[s..e])];
                out.push((emb, slots));
            }
            return Ok(Some(out));
        }
        Ok(self
            .encode_chw_batch(chws)?
            .map(|embs| embs.into_iter().map(|e| (e, Vec::new())).collect()))
    }

}

/// Output of live `SpatialTemporalPredictor` video-clip encoding (`M124-7`).
#[derive(Debug, Clone)]
pub struct VideoTemporalOutcome {
    pub clip_embedding: Vec<f32>,
    pub pred_next_slot: Vec<f32>,
    pub velocity_slot: Option<Vec<f32>>,
    pub predictive_surprise: f32,
    pub salience: f32,
}

fn top_k_patch_l1_error(pred_patch: &[f32], obs_patch: &[f32], patches: usize, channels: usize, k: usize) -> f32 {
    if patches == 0 || channels == 0 || pred_patch.len() < patches * channels || obs_patch.len() < patches * channels {
        return 0.0;
    }
    let mut errs = Vec::with_capacity(patches);
    let inv_c = 1.0 / (channels as f32);
    for p in 0..patches {
        let off = p * channels;
        let mut sum = 0.0f32;
        for c in 0..channels {
            sum += (pred_patch[off + c] - obs_patch[off + c]).abs();
        }
        let m = sum * inv_c;
        errs.push(if m.is_finite() { m } else { 0.0 });
    }
    errs.sort_by(|a, b| b.total_cmp(a));
    let take_n = k.clamp(1, errs.len());
    errs[..take_n].iter().sum::<f32>() / (take_n as f32)
}

impl NeuralPerceptualEncoders {
    /// Runs [`SpatialTemporalPredictor`] over sliding `VIDEO_CLIP_FRAMES`-frame (`4`) `8×8` spatial
    /// patch windows to produce a predictive-coding surprise score, modulated `salience`,
    /// predicted-next Plane-1 slot, and optional velocity Plane-1 slot (`M124-7`).
    /// Returns `Ok(None)` when `frames.len() < 4` or vision/`SpatialTemporalPredictor` is absent.
    pub fn encode_video_clip_spatial_temporal(
        &self,
        frames: &[RgbImageFrame],
    ) -> Result<Option<VideoTemporalOutcome>, WorkspaceError> {
        let n = frames.len();
        if n < VIDEO_CLIP_FRAMES || !self.has_vision() {
            return Ok(None);
        }
        let Some(sp_pred) = self.temporal_vision.as_deref() else {
            return Ok(None);
        };
        let per_frame_px = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut flat_chw = Vec::with_capacity(n * per_frame_px);
        for frame in frames {
            flat_chw.extend_from_slice(&rgb_frame_to_chw(frame));
        }
        let Some((z_all, tok_all)) = self.encode_chw_batch_with_spatial(&flat_chw, n)? else {
            return Ok(None);
        };
        let d = self.dim.max(1);
        let p = SPATIAL_TEMPORAL_PATCHES;
        let c = SPATIAL_TEMPORAL_CHANNELS;
        let frame_tok_stride = p * c;
        if z_all.len() != n * d || tok_all.len() != n * frame_tok_stride {
            return Ok(None);
        }

        let num_win = n - VIDEO_CLIP_FRAMES + 1;
        let mut win_data = Vec::with_capacity(num_win * VIDEO_CLIP_FRAMES * frame_tok_stride);
        for w in 0..num_win {
            let start = w * frame_tok_stride;
            let end = (w + VIDEO_CLIP_FRAMES) * frame_tok_stride;
            win_data.extend_from_slice(&tok_all[start..end]);
        }
        let win_t = Tensor::<4>::from_data(
            TensorData::new(win_data, [num_win, VIDEO_CLIP_FRAMES, p, c]),
            &self.device,
        );
        let (clip_z_t, _clip_raw, pred_sp_t, pred_z_t) =
            sp_pred.forward_spatial_clip_grid(win_t, 8, 8, None);
        let clip_z_all = clip_z_t
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let pred_sp_all = pred_sp_t
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let pred_z_all = pred_z_t
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut predictive_surprise = 0.0f32;
        if n > VIDEO_CLIP_FRAMES {
            for w in 0..(n - VIDEO_CLIP_FRAMES) {
                let pred_slice = &pred_sp_all[w * frame_tok_stride..(w + 1) * frame_tok_stride];
                let obs_idx = w + VIDEO_CLIP_FRAMES;
                let obs_slice =
                    &tok_all[obs_idx * frame_tok_stride..(obs_idx + 1) * frame_tok_stride];
                let err = top_k_patch_l1_error(pred_slice, obs_slice, p, c, 8);
                if err > predictive_surprise {
                    predictive_surprise = err;
                }
            }
        } else {
            let pred_slice = &pred_sp_all[0..frame_tok_stride];
            let obs_slice = &tok_all[(n - 1) * frame_tok_stride..n * frame_tok_stride];
            predictive_surprise = top_k_patch_l1_error(pred_slice, obs_slice, p, c, 8);
        }
        let salience = if predictive_surprise.is_finite() {
            (0.65 + (predictive_surprise * 1.5).tanh() * 1.35).clamp(0.5, 2.0)
        } else {
            1.0
        };

        let mut mean_z = vec![0.0f32; d];
        for f_emb in z_all.chunks_exact(d) {
            for (dst, &src) in mean_z.iter_mut().zip(f_emb.iter()) {
                *dst += src;
            }
        }
        let inv_n = 1.0 / (n as f32);
        for v in &mut mean_z {
            *v *= inv_n;
        }
        let mean_z = l2_normalize(&mean_z);
        let final_w = num_win - 1;
        let clip_z = l2_normalize(&clip_z_all[final_w * d..(final_w + 1) * d]);
        let pred_next_z = l2_normalize(&pred_z_all[final_w * d..(final_w + 1) * d]);
        let mixed: Vec<f32> = mean_z
            .iter()
            .zip(clip_z.iter())
            .map(|(&m, &cz)| 0.80 * m + 0.20 * cz)
            .collect();
        let clip_embedding = l2_normalize(&mixed);
        let last_z = l2_normalize(&z_all[(n - 1) * d..n * d]);
        let delta: Vec<f32> = pred_next_z
            .iter()
            .zip(last_z.iter())
            .map(|(&pn, &lz)| pn - lz)
            .collect();
        let velocity_slot =
            (neuroaxis_core::l2_norm(&delta) > 1e-5).then(|| l2_normalize(&delta));

        Ok(Some(VideoTemporalOutcome {
            clip_embedding,
            pred_next_slot: pred_next_z,
            velocity_slot,
            predictive_surprise,
            salience,
        }))
    }
}

impl NeuralPerceptualEncoders {
    /// Encodes a batch of RGB frames in one forward pass when [`NeuralVisionEncoder`] is loaded.
    pub fn encode_rgb_batch(
        &self,
        frames: &[RgbImageFrame],
    ) -> Result<Option<Vec<Vec<f32>>>, WorkspaceError> {
        if self.vision_dual.is_none() && self.vision.is_none() {
            return Ok(None);
        }
        if frames.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let per_frame = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        let mut flat = Vec::with_capacity(frames.len() * per_frame);
        for frame in frames {
            flat.extend_from_slice(&rgb_frame_to_chw(frame));
        }
        let out = if let Some(ref dual) = self.vision_dual {
            dual.forward_chw_valid(&flat, frames.len(), &self.device)?
        } else if let Some(ref vision) = self.vision {
            vision.forward_chw_valid(&flat, frames.len(), &self.device)?
        } else {
            return Ok(None);
        };
        let d = self.dim.max(1);
        if out.len() != frames.len() * d {
            return Err(WorkspaceError::TensorRead(format!(
                "expected {} floats from vision batch, got {}",
                frames.len() * d,
                out.len()
            )));
        }
        Ok(Some(out.chunks(d).map(|c| c.to_vec()).collect()))
    }

    /// Encodes a batch of precomputed `3 × height × width` CHW tensors in one GPU forward pass.
    pub fn encode_chw_batch_hw(
        &self,
        chws: &[Vec<f32>],
        height: usize,
        width: usize,
    ) -> Result<Option<Vec<Vec<f32>>>, WorkspaceError> {
        if self.vision_dual.is_none() && self.vision.is_none() {
            return Ok(None);
        }
        if chws.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let per_frame = 3 * height * width;
        let mut flat = Vec::with_capacity(chws.len() * per_frame);
        for (idx, chw) in chws.iter().enumerate() {
            if chw.len() != per_frame {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "encode_chw_batch_hw item {idx} length {} != expected {per_frame} ({height}x{width})",
                    chw.len()
                )));
            }
            flat.extend_from_slice(chw);
        }
        let out = if let Some(ref dual) = self.vision_dual {
            dual.forward_chw_hw_valid(&flat, chws.len(), height, width, &self.device)?
        } else if let Some(ref vision) = self.vision {
            if height != VISION_INPUT_SIZE || width != VISION_INPUT_SIZE {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "legacy NeuralVisionEncoder requires {VISION_INPUT_SIZE}x{VISION_INPUT_SIZE}, got {height}x{width}"
                )));
            }
            vision.forward_chw_valid(&flat, chws.len(), &self.device)?
        } else {
            return Ok(None);
        };
        let d = self.dim.max(1);
        if out.len() != chws.len() * d {
            return Err(WorkspaceError::TensorRead(format!(
                "expected {} floats from vision CHW batch, got {}",
                chws.len() * d,
                out.len()
            )));
        }
        Ok(Some(out.chunks(d).map(|c| c.to_vec()).collect()))
    }

    /// Encodes a batch of precomputed `3 × VISION_INPUT_SIZE × VISION_INPUT_SIZE` CHW tensors
    /// in one GPU forward pass when [`NeuralVisionEncoder`] is loaded.
    pub fn encode_chw_batch(
        &self,
        chws: &[Vec<f32>],
    ) -> Result<Option<Vec<Vec<f32>>>, WorkspaceError> {
        self.encode_chw_batch_hw(chws, VISION_INPUT_SIZE, VISION_INPUT_SIZE)
    }

    /// Encodes a mono waveform via dual-stream Encoder A (speech) + optional Encoder B
    /// (environmental `HTS-AT-Tiny`) gated by VAD / spectral entropy (`M117`).
    pub fn encode_waveform(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<Option<Vec<f32>>, WorkspaceError> {
        let Some(ref audio) = self.audio else {
            return Ok(None);
        };
        let mel = waveform_to_log_mel_40x64(samples, sample_rate);
        if self.audio_env.is_none() {
            let out = audio.forward_mel_valid(&mel, 1, &self.device)?;
            return Ok(Some(out));
        }
        let dual = self.encode_mel_dual_stream(&mel)?;
        Ok(dual.map(|d| d.fused_embedding))
    }

    /// Encodes a single `40×64` log-mel spectrogram exposing both stream embeddings and the
    /// VAD / spectral-entropy gate decision (`M117`).
    pub fn encode_mel_dual_stream(
        &self,
        mel: &[f32],
    ) -> Result<Option<DualStreamAudioOutput>, WorkspaceError> {
        let batch = self.encode_mels_dual_stream_batch(std::slice::from_ref(&mel.to_vec()))?;
        Ok(batch.and_then(|mut v| v.pop()))
    }

    /// Encodes a batch of `40×64` log-mel spectrograms through both Encoder A (frozen speech)
    /// and Encoder B (environmental `HTS-AT-Tiny`) when loaded, gated per clip by
    /// deterministic VAD / spectral entropy (`M117`).
    pub fn encode_mels_dual_stream_batch(
        &self,
        mels: &[Vec<f32>],
    ) -> Result<Option<Vec<DualStreamAudioOutput>>, WorkspaceError> {
        if self.audio.is_none() && self.audio_env.is_none() {
            return Ok(None);
        }
        if mels.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let per_clip = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
        let mut flat = Vec::with_capacity(mels.len() * per_clip);
        let mut decisions = Vec::with_capacity(mels.len());
        for (idx, mel) in mels.iter().enumerate() {
            if mel.len() != per_clip {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "encode_mels_dual_stream_batch item {idx} length {} != expected {per_clip}",
                    mel.len()
                )));
            }
            flat.extend_from_slice(mel);
            decisions.push(self.audio_gate.decide(mel));
        }
        let d = self.dim.max(1);
        let speech_flat = match self.audio {
            Some(ref audio) => Some(audio.forward_mel_valid(&flat, mels.len(), &self.device)?),
            None => None,
        };
        let env_flat = match self.audio_env {
            Some(LoadedEnvAudio::V2(ref env)) => {
                Some(env.forward_mel_valid(&flat, mels.len(), &self.device)?)
            }
            Some(LoadedEnvAudio::Compact(ref env)) => {
                Some(env.forward_mel_valid(&flat, mels.len(), &self.device)?)
            }
            None => None,
        };
        let mut outputs = Vec::with_capacity(mels.len());
        for (i, &gate) in decisions.iter().enumerate() {
            let s_emb = speech_flat.as_ref().map(|v| &v[i * d..(i + 1) * d]);
            let e_emb = env_flat.as_ref().map(|v| &v[i * d..(i + 1) * d]);
            let fused = self.audio_gate.fuse(s_emb, e_emb, gate);
            outputs.push(DualStreamAudioOutput {
                fused_embedding: fused,
                speech_embedding: s_emb.map(|s| s.to_vec()),
                env_embedding: e_emb.map(|e| e.to_vec()),
                gate,
            });
        }
        Ok(Some(outputs))
    }

    /// Encodes AND transcribes a mono waveform when [`StreamingSpeechEncoder`] (`speech_stream`) is
    /// loaded alongside [`NeuralAudioEncoder`], returning `(embedding_512d, transcript, confidence)`.
    pub fn encode_and_transcribe_waveform(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<Option<(Vec<f32>, String, f32)>, WorkspaceError> {
        let base_emb = self.encode_waveform(samples, sample_rate)?;
        let Some(ref ss) = self.speech_stream else {
            return Ok(base_emb.map(|e| (e, String::new(), 0.0)));
        };
        let (ss_emb, text, conf) = ss.encode_waveform(samples, sample_rate, &self.device)?;
        let merged = match base_emb {
            Some(ae) if ae.len() == ss_emb.len() => {
                let mix: Vec<f32> = ae
                    .iter()
                    .zip(ss_emb.iter())
                    .map(|(&a, &s)| 0.85 * a + 0.15 * s)
                    .collect();
                l2_normalize(&mix)
            }
            Some(ae) => ae,
            None => ss_emb,
        };
        Ok(Some((merged, text, conf)))
    }

    /// Encodes AND transcribes a mono waveform, also returning grounded per-stream Plane-1 slots
    /// (`M119`) when both Encoder A (speech) and Encoder B (environmental) are loaded.
    pub fn encode_and_transcribe_waveform_with_slots(
        &self,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<Option<AudioTranscriptWithSlots>, WorkspaceError> {
        if self.audio.is_some() && self.audio_env.is_some() {
            let mel = waveform_to_log_mel_40x64(samples, sample_rate);
            let Some(dual) = self.encode_mel_dual_stream(&mel)? else {
                return Ok(None);
            };
            let slots = dual.plane1_slots();
            let base_emb = dual.fused_embedding;
            let Some(ref ss) = self.speech_stream else {
                return Ok(Some((base_emb, String::new(), 0.0, slots)));
            };
            let (ss_emb, text, conf) = ss.encode_waveform(samples, sample_rate, &self.device)?;
            let merged = if base_emb.len() == ss_emb.len() {
                let mix: Vec<f32> = base_emb
                    .iter()
                    .zip(ss_emb.iter())
                    .map(|(&a, &s)| 0.85 * a + 0.15 * s)
                    .collect();
                l2_normalize(&mix)
            } else {
                base_emb
            };
            return Ok(Some((merged, text, conf, slots)));
        }
        Ok(self
            .encode_and_transcribe_waveform(samples, sample_rate)?
            .map(|(emb, text, conf)| (emb, text, conf, Vec::new())))
    }

    /// Encodes a batch of precomputed `40 × 64` log-Mel spectrograms in one GPU forward pass
    /// when [`NeuralAudioEncoder`] is loaded. Routes through the M117 dual-stream VAD/entropy
    /// gate automatically when [`EnvironmentalAudioEncoder`] is also loaded.
    pub fn encode_mels_batch(
        &self,
        mels: &[Vec<f32>],
    ) -> Result<Option<Vec<Vec<f32>>>, WorkspaceError> {
        let Some(ref audio) = self.audio else {
            return Ok(None);
        };
        if mels.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if self.audio_env.is_some() {
            let dual = self.encode_mels_dual_stream_batch(mels)?;
            return Ok(dual.map(|items| items.into_iter().map(|d| d.fused_embedding).collect()));
        }
        let per_clip = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
        let mut flat = Vec::with_capacity(mels.len() * per_clip);
        for (idx, mel) in mels.iter().enumerate() {
            if mel.len() != per_clip {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "encode_mels_batch item {idx} length {} != expected {per_clip}",
                    mel.len()
                )));
            }
            flat.extend_from_slice(mel);
        }
        let out = audio.forward_mel_valid(&flat, mels.len(), &self.device)?;
        let d = self.dim.max(1);
        if out.len() != mels.len() * d {
            return Err(WorkspaceError::TensorRead(format!(
                "expected {} floats from audio Mel batch, got {}",
                mels.len() * d,
                out.len()
            )));
        }
        Ok(Some(out.chunks(d).map(|c| c.to_vec()).collect()))
    }
}

#[derive(Deserialize)]
struct CocoCaptionsFile {
    images: Vec<CocoImageMeta>,
    annotations: Vec<CocoAnnMeta>,
}

#[derive(Deserialize)]
struct CocoImageMeta {
    id: u64,
    file_name: String,
}

#[derive(Deserialize)]
struct CocoAnnMeta {
    image_id: u64,
    caption: String,
}

/// One decoded natural COCO image with its captions and precomputed `96d` baseline descriptor.
#[derive(Debug, Clone)]
pub struct CocoImageRecord {
    pub image_id: u64,
    pub image_path: PathBuf,
    pub chw: Vec<f32>,
    pub raw_96: Vec<f32>,
    pub captions: Vec<String>,
}

/// Parsed deterministic `80/20` train/unseen-test split over `coco2017/val2017`.
#[derive(Debug, Clone)]
pub struct CocoValDataset {
    pub train: Vec<CocoImageRecord>,
    pub test: Vec<CocoImageRecord>,
}

impl CocoValDataset {
    /// Loads up to `max_images` decoded natural photos from `{dataset_root}/coco2017`.
    pub fn load(dataset_root: &Path, max_images: usize) -> Result<Self, WorkspaceError> {
        Self::load_coco_dir(&dataset_root.join("coco2017"), max_images)
    }

    /// Loads up to `max_images` decoded natural photos directly from a `coco2017` directory at `(width, height)`.
    pub fn load_coco_dir_sized(
        coco_dir: &Path,
        max_images: usize,
        width: usize,
        height: usize,
    ) -> Result<Self, WorkspaceError> {
        let ann_path = coco_dir.join("annotations").join("captions_val2017.json");
        let img_dir = coco_dir.join("val2017");
        let json_str = fs::read_to_string(&ann_path).map_err(|e| {
            WorkspaceError::Store(format!("failed reading COCO captions '{}': {e}", ann_path.display()))
        })?;
        let mut parsed: CocoCaptionsFile = serde_json::from_str(&json_str).map_err(|e| {
            WorkspaceError::Store(format!("failed parsing COCO captions JSON: {e}"))
        })?;
        parsed.images.sort_by_key(|m| m.id);

        let mut captions_by_id: HashMap<u64, Vec<String>> = HashMap::new();
        for ann in parsed.annotations {
            let trimmed = ann.caption.trim();
            if !trimmed.is_empty() {
                captions_by_id
                    .entry(ann.image_id)
                    .or_default()
                    .push(trimmed.to_string());
            }
        }

        let limit = max_images.max(1);
        let mut train = Vec::new();
        let mut test = Vec::new();
        for meta in parsed.images {
            if train.len() + test.len() >= limit {
                break;
            }
            let Some(caps) = captions_by_id.remove(&meta.id) else {
                continue;
            };
            if caps.is_empty() {
                continue;
            }
            let image_path = img_dir.join(&meta.file_name);
            let Ok(frame) = RgbImageFrame::from_file(&image_path) else {
                continue;
            };
            let chw = rgb_frame_to_chw_sized(&frame, width, height);
            let raw_96 = l2_normalize(&extract_vision_descriptor_96(&frame));
            let rec = CocoImageRecord {
                image_id: meta.id,
                image_path,
                chw,
                raw_96,
                captions: caps,
            };
            let count_so_far = train.len() + test.len();
            if count_so_far.is_multiple_of(5) {
                test.push(rec);
            } else {
                train.push(rec);
            }
        }

        if train.is_empty() || test.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "COCO val2017 split produced empty train or test set".to_string(),
            ));
        }
        Ok(Self { train, test })
    }

    /// Loads strictly held-out test records (`valid_idx % 5 == 0`) up to `max_test`, decoding
    /// ONLY the selected test JPEGs in parallel without computing unused `raw_96` descriptors.
    pub fn load_eval_only_sized(
        coco_dir: &Path,
        max_images: usize,
        max_test: usize,
        width: usize,
        height: usize,
    ) -> Result<Vec<CocoImageRecord>, WorkspaceError> {
        let ann_path = coco_dir.join("annotations").join("captions_val2017.json");
        let img_dir = coco_dir.join("val2017");
        let json_str = fs::read_to_string(&ann_path).map_err(|e| {
            WorkspaceError::Store(format!("failed reading COCO captions '{}': {e}", ann_path.display()))
        })?;
        let mut parsed: CocoCaptionsFile = serde_json::from_str(&json_str).map_err(|e| {
            WorkspaceError::Store(format!("failed parsing COCO captions JSON: {e}"))
        })?;
        parsed.images.sort_by_key(|m| m.id);

        let mut captions_by_id: HashMap<u64, Vec<String>> = HashMap::new();
        for ann in parsed.annotations {
            let trimmed = ann.caption.trim();
            if !trimmed.is_empty() {
                captions_by_id
                    .entry(ann.image_id)
                    .or_default()
                    .push(trimmed.to_string());
            }
        }

        let limit = max_images.max(1);
        let test_cap = max_test;
        let mut selected: Vec<(u64, PathBuf, Vec<String>)> = Vec::new();
        let mut valid_idx = 0usize;
        for meta in parsed.images {
            if valid_idx >= limit || selected.len() >= test_cap {
                break;
            }
            let Some(caps) = captions_by_id.remove(&meta.id) else {
                continue;
            };
            if caps.is_empty() {
                continue;
            }
            let image_path = img_dir.join(&meta.file_name);
            if !image_path.is_file() {
                continue;
            }
            if valid_idx.is_multiple_of(5) {
                selected.push((meta.id, image_path, caps));
            }
            valid_idx += 1;
        }
        if selected.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "COCO val2017 eval-only loader produced empty test set".to_string(),
            ));
        }

        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(selected.len())
            .max(1);
        let chunk_sz = selected.len().div_ceil(workers);
        let recs: Vec<CocoImageRecord> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in selected.chunks(chunk_sz) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for (image_id, image_path, caps) in chunk {
                        if let Ok(frame) = RgbImageFrame::from_file(image_path) {
                            let chw = rgb_frame_to_chw_sized(&frame, width, height);
                            local.push(CocoImageRecord {
                                image_id: *image_id,
                                image_path: image_path.clone(),
                                chw,
                                raw_96: Vec::new(),
                                captions: caps.clone(),
                            });
                        }
                    }
                    local
                }));
            }
            let mut out = Vec::with_capacity(selected.len());
            for h in handles {
                if let Ok(local) = h.join() {
                    out.extend(local);
                }
            }
            out
        });
        if recs.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "COCO val2017 eval-only loader failed to decode any test images".to_string(),
            ));
        }
        Ok(recs)
    }

    /// Loads up to `max_images` decoded natural photos directly from a `coco2017` directory.
    pub fn load_coco_dir(coco_dir: &Path, max_images: usize) -> Result<Self, WorkspaceError> {
        Self::load_coco_dir_sized(coco_dir, max_images, VISION_INPUT_SIZE, VISION_INPUT_SIZE)
    }
}

/// One decoded ESC-50 environmental audio clip with Fold split, Mel spectrogram, and `64d` baseline.
#[derive(Debug, Clone)]
pub struct Esc50ClipRecord {
    pub filename: String,
    pub fold: u8,
    pub target: usize,
    pub category: String,
    pub audio_path: PathBuf,
    pub mel_40x64: Vec<f32>,
    pub raw_64: Vec<f32>,
}

/// Parsed ESC-50 dataset (eval-only Fold 5; Folds 1-4 training permanently removed in H3).
#[derive(Debug, Clone)]
pub struct Esc50Dataset {
    pub train: Vec<Esc50ClipRecord>,
    pub test: Vec<Esc50ClipRecord>,
    pub categories: Vec<String>,
}

impl Esc50Dataset {
    /// Loads strictly held-out Fold 5 clips directly from `esc_dir` (zero dependency on Folds 1-4 WAVs),
    /// decoding WAVs in parallel while preserving exact CSV row order.
    pub fn load_eval_only_dir(esc_dir: &Path) -> Result<Self, WorkspaceError> {
        let csv_path = esc_dir.join("meta").join("esc50.csv");
        let audio_dir = esc_dir.join("audio");
        let raw_csv = fs::read_to_string(&csv_path).map_err(|e| {
            WorkspaceError::Store(format!("failed reading ESC-50 CSV '{}': {e}", csv_path.display()))
        })?;

        let mut jobs: Vec<(String, u8, usize, String, PathBuf)> = Vec::new();
        let mut cat_map: HashMap<usize, String> = HashMap::new();

        for (line_idx, line) in raw_csv.lines().enumerate() {
            if line_idx == 0 || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            if cols.len() < 4 {
                continue;
            }
            let filename = cols[0].trim().to_string();
            let fold = cols[1].trim().parse::<u8>().map_err(|e| {
                WorkspaceError::Store(format!("invalid ESC-50 fold in line {}: {e}", line_idx + 1))
            })?;
            let target = cols[2].trim().parse::<usize>().map_err(|e| {
                WorkspaceError::Store(format!("invalid ESC-50 target in line {}: {e}", line_idx + 1))
            })?;
            let category = cols[3].trim().replace('_', " ");
            cat_map.entry(target).or_insert_with(|| category.clone());

            if fold != 5 {
                continue;
            }
            let audio_path = audio_dir.join(&filename);
            jobs.push((filename, fold, target, category, audio_path));
        }

        let max_target = cat_map.keys().copied().max().unwrap_or(0);
        let mut categories = vec![String::new(); max_target + 1];
        for (idx, name) in cat_map {
            if let Some(slot) = categories.get_mut(idx) {
                *slot = name;
            }
        }
        if jobs.is_empty() || categories.iter().any(|c| c.is_empty()) {
            return Err(WorkspaceError::InvalidConfig(
                "ESC-50 eval-only loader produced incomplete Fold 5 split or class labels"
                    .to_string(),
            ));
        }

        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(jobs.len())
            .max(1);
        let chunk_sz = jobs.len().div_ceil(workers);
        let test: Vec<Esc50ClipRecord> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in jobs.chunks(chunk_sz) {
                handles.push(scope.spawn(move || -> Result<Vec<Esc50ClipRecord>, WorkspaceError> {
                    let mut local = Vec::with_capacity(chunk.len());
                    for (filename, fold, target, category, audio_path) in chunk {
                        let (samples, sr) = read_wav_mono(audio_path)?;
                        let mel_40x64 = waveform_to_log_mel_40x64(&samples, sr);
                        let raw_64 = l2_normalize(&extract_audio_descriptor_from_waveform(&samples, sr)?);
                        local.push(Esc50ClipRecord {
                            filename: filename.clone(),
                            fold: *fold,
                            target: *target,
                            category: category.clone(),
                            audio_path: audio_path.clone(),
                            mel_40x64,
                            raw_64,
                        });
                    }
                    Ok(local)
                }));
            }
            let mut out = Vec::with_capacity(jobs.len());
            for h in handles {
                let local = h
                    .join()
                    .map_err(|_| WorkspaceError::Store("ESC-50 decode worker panicked".to_string()))??;
                out.extend(local);
            }
            Ok::<_, WorkspaceError>(out)
        })?;

        Ok(Self {
            train: Vec::new(),
            test,
            categories,
        })
    }

    /// Loads up to `limit` round-robin class-stratified Fold 5 clips directly from `esc_dir`,
    /// selecting filenames before decoding WAVs in parallel and skipping unused `raw_64` descriptors.
    pub fn load_eval_only_stratified_mels(
        esc_dir: &Path,
        limit: usize,
    ) -> Result<Self, WorkspaceError> {
        let csv_path = esc_dir.join("meta").join("esc50.csv");
        let audio_dir = esc_dir.join("audio");
        let raw_csv = fs::read_to_string(&csv_path).map_err(|e| {
            WorkspaceError::Store(format!("failed reading ESC-50 CSV '{}': {e}", csv_path.display()))
        })?;

        let mut all_jobs: Vec<(String, u8, usize, String, PathBuf)> = Vec::new();
        let mut cat_map: HashMap<usize, String> = HashMap::new();

        for (line_idx, line) in raw_csv.lines().enumerate() {
            if line_idx == 0 || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            if cols.len() < 4 {
                continue;
            }
            let filename = cols[0].trim().to_string();
            let fold = cols[1].trim().parse::<u8>().map_err(|e| {
                WorkspaceError::Store(format!("invalid ESC-50 fold in line {}: {e}", line_idx + 1))
            })?;
            let target = cols[2].trim().parse::<usize>().map_err(|e| {
                WorkspaceError::Store(format!("invalid ESC-50 target in line {}: {e}", line_idx + 1))
            })?;
            let category = cols[3].trim().replace('_', " ");
            cat_map.entry(target).or_insert_with(|| category.clone());
            if fold != 5 {
                continue;
            }
            let audio_path = audio_dir.join(&filename);
            all_jobs.push((filename, fold, target, category, audio_path));
        }

        let max_target = cat_map.keys().copied().max().unwrap_or(0);
        let mut categories = vec![String::new(); max_target + 1];
        for (idx, name) in cat_map {
            if let Some(slot) = categories.get_mut(idx) {
                *slot = name;
            }
        }
        if all_jobs.is_empty() || categories.iter().any(|c| c.is_empty()) {
            return Err(WorkspaceError::InvalidConfig(
                "ESC-50 eval-only loader produced incomplete Fold 5 split or class labels"
                    .to_string(),
            ));
        }

        type Esc50Job = (String, u8, usize, String, PathBuf);
        let jobs: Vec<Esc50Job> = if limit >= all_jobs.len() {
            all_jobs
        } else {
            let mut by_class: std::collections::BTreeMap<usize, Vec<Esc50Job>> =
                std::collections::BTreeMap::new();
            for job in all_jobs {
                by_class.entry(job.2).or_default().push(job);
            }
            let mut selected = Vec::with_capacity(limit);
            let mut round = 0usize;
            while selected.len() < limit {
                let mut added = false;
                for group in by_class.values() {
                    if selected.len() >= limit {
                        break;
                    }
                    if let Some(item) = group.get(round) {
                        selected.push(item.clone());
                        added = true;
                    }
                }
                if !added {
                    break;
                }
                round += 1;
            }
            selected
        };

        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
            .min(jobs.len())
            .max(1);
        let chunk_sz = jobs.len().div_ceil(workers);
        let test: Vec<Esc50ClipRecord> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in jobs.chunks(chunk_sz) {
                handles.push(scope.spawn(move || -> Result<Vec<Esc50ClipRecord>, WorkspaceError> {
                    let mut local = Vec::with_capacity(chunk.len());
                    for (filename, fold, target, category, audio_path) in chunk {
                        let (samples, sr) = read_wav_mono(audio_path)?;
                        let mel_40x64 = waveform_to_log_mel_40x64(&samples, sr);
                        local.push(Esc50ClipRecord {
                            filename: filename.clone(),
                            fold: *fold,
                            target: *target,
                            category: category.clone(),
                            audio_path: audio_path.clone(),
                            mel_40x64,
                            raw_64: Vec::new(),
                        });
                    }
                    Ok(local)
                }));
            }
            let mut out = Vec::with_capacity(jobs.len());
            for h in handles {
                let local = h
                    .join()
                    .map_err(|_| WorkspaceError::Store("ESC-50 decode worker panicked".to_string()))??;
                out.extend(local);
            }
            Ok::<_, WorkspaceError>(out)
        })?;

        Ok(Self {
            train: Vec::new(),
            test,
            categories,
        })
    }
}

/// Pre-encoded multimodal sample for [`train_vision_encoder`].
#[derive(Debug, Clone)]
pub struct VisionTextPair {
    pub chw: Vec<f32>,
    pub raw_96: Vec<f32>,
    pub text_embs: Vec<Vec<f32>>,
}

/// Pre-encoded audio sample for [`train_audio_encoder`].
#[derive(Debug, Clone)]
pub struct AudioClassSample {
    pub mel_40x64: Vec<f32>,
    pub raw_64: Vec<f32>,
    pub class_idx: usize,
}

#[derive(Debug, Clone)]
pub struct EncoderTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub weight_decay: f32,
    pub temperature_inv: f32,
    pub lambda_pred_align: f32,
    pub lambda_corr_sigreg: f32,
    pub target_rho: f32,
    pub sigreg_slices: usize,
    pub seed: u64,
}

impl Default for EncoderTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 28,
            batch_size: 64,
            max_lr: 2.0e-3,
            min_lr: 2.0e-4,
            weight_decay: 1e-4,
            temperature_inv: 16.0,
            lambda_pred_align: 0.40,
            lambda_corr_sigreg: 0.15,
            target_rho: 0.78,
            sigreg_slices: 32,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncoderEpochReport {
    pub epoch: usize,
    pub train_loss: f32,
    pub train_contrastive: f32,
    pub train_pred_align: f32,
    pub train_sigreg: f32,
    pub val_metric_top1: f32,
    pub val_mean_pos_cos: f32,
    pub learning_rate: f64,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone)]
pub struct VisionEvalReport {
    pub test_count: usize,
    pub neural_r1: f32,
    pub neural_r5: f32,
    pub neural_r10: f32,
    pub neural_mean_pos_cos: f32,
    pub baseline_linear96_r1: f32,
    pub baseline_linear96_r5: f32,
    pub baseline_linear96_r10: f32,
    pub baseline_linear96_cos: f32,
    pub baseline_fixed96_r1: f32,
    pub baseline_fixed96_cos: f32,
}

#[derive(Debug, Clone)]
pub struct AudioEvalReport {
    pub test_count: usize,
    pub num_classes: usize,
    pub neural_top1: f32,
    pub neural_top5: f32,
    pub neural_mean_pos_cos: f32,
    pub baseline_linear64_top1: f32,
    pub baseline_linear64_top5: f32,
    pub baseline_linear64_cos: f32,
}

#[derive(Module, Debug)]
struct LinearProbe {
    proj: Linear,
    dim: usize,
}

impl LinearProbe {
    fn new(in_dim: usize, dim: usize, device: &Device) -> Self {
        Self {
            proj: LinearConfig::new(in_dim, dim).init(device),
            dim,
        }
    }

    fn forward_unit(&self, x: Tensor<2>) -> Tensor<2> {
        l2_normalize_rows(self.proj.forward(x), self.dim)
    }
}

pub(crate) fn augment_vision_batch_hw(
    flat_chw: &mut [f32],
    batch_n: usize,
    h: usize,
    w: usize,
    rng: &mut u64,
) {
    let plane = h * w;
    let img_stride = 3 * plane;
    for b in 0..batch_n {
        let base = b * img_stride;
        if base + img_stride > flat_chw.len() {
            break;
        }
        let img = &mut flat_chw[base..base + img_stride];
        // Horizontal flip (p = 0.5)
        if (next_u64(rng) & 1) == 1 {
            for c in 0..3usize {
                let c_off = c * plane;
                for y in 0..h {
                    let row = c_off + y * w;
                    img[row..row + w].reverse();
                }
            }
        }
        // Mild multiplicative jitter [0.88, 1.12]
        let gain = 0.88 + 0.24 * rand_f32(rng);
        for v in img.iter_mut() {
            *v *= gain;
        }
        // Spatial cutout box (patch dropout regularizer scaled with image dims)
        if rand_f32(rng) < 0.5 {
            let cut_min_h = (h / 8).max(4).min(h);
            let cut_min_w = (w / 8).max(4).min(w);
            let cut_h = (cut_min_h + ((next_u64(rng) as usize) % (cut_min_h + 1))).min(h);
            let cut_w = (cut_min_w + ((next_u64(rng) as usize) % (cut_min_w + 1))).min(w);
            let y0 = (next_u64(rng) as usize) % (h - cut_h + 1);
            let x0 = (next_u64(rng) as usize) % (w - cut_w + 1);
            for c in 0..3usize {
                let c_off = c * plane;
                for y in y0..(y0 + cut_h) {
                    let row = c_off + y * w;
                    for x in x0..(x0 + cut_w) {
                        img[row + x] = 0.0;
                    }
                }
            }
        }
    }
}

pub(crate) fn augment_vision_batch(
    flat_chw: &mut [f32],
    batch_n: usize,
    rng: &mut u64,
) {
    augment_vision_batch_hw(flat_chw, batch_n, VISION_INPUT_SIZE, VISION_INPUT_SIZE, rng);
}

fn augment_audio_batch(
    flat_mel: &mut [f32],
    batch_n: usize,
    rng: &mut u64,
) {
    let stride = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
    for b in 0..batch_n {
        let base = b * stride;
        if base + stride > flat_mel.len() {
            break;
        }
        let clip = &mut flat_mel[base..base + stride];
        let gain = 0.90 + 0.20 * rand_f32(rng);
        for v in clip.iter_mut() {
            *v *= gain;
        }
        if rand_f32(rng) < 0.7 {
            let f_w = 2 + ((next_u64(rng) as usize) % 6);
            let f0 = (next_u64(rng) as usize) % (AUDIO_MEL_BANDS - f_w + 1);
            for f in f0..(f0 + f_w) {
                let row = f * AUDIO_TIME_FRAMES;
                clip[row..row + AUDIO_TIME_FRAMES].fill(0.0);
            }
        }
        if rand_f32(rng) < 0.7 {
            let t_w = 2 + ((next_u64(rng) as usize) % 9);
            let t0 = (next_u64(rng) as usize) % (AUDIO_TIME_FRAMES - t_w + 1);
            for f in 0..AUDIO_MEL_BANDS {
                let row = f * AUDIO_TIME_FRAMES;
                for t in t0..(t0 + t_w) {
                    clip[row + t] = 0.0;
                }
            }
        }
    }
}

fn augment_audio_batch_strong(
    flat_mel: &mut [f32],
    batch_n: usize,
    rng: &mut u64,
) {
    let stride = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
    let mut row_buf = [0.0f32; AUDIO_TIME_FRAMES];
    for b in 0..batch_n {
        let base = b * stride;
        if base + stride > flat_mel.len() {
            break;
        }
        let clip = &mut flat_mel[base..base + stride];

        // 1. Random circular time-shift (+/- 6 frames) for speech onset invariance
        if rand_f32(rng) < 0.80 {
            let shift = ((next_u64(rng) as usize) % 13) as isize - 6;
            if shift != 0 {
                for f in 0..AUDIO_MEL_BANDS {
                    let row = f * AUDIO_TIME_FRAMES;
                    row_buf.copy_from_slice(&clip[row..row + AUDIO_TIME_FRAMES]);
                    for t in 0..AUDIO_TIME_FRAMES {
                        let src_i = t as isize - shift;
                        clip[row + t] = if src_i >= 0 && (src_i as usize) < AUDIO_TIME_FRAMES {
                            row_buf[src_i as usize]
                        } else {
                            0.0
                        };
                    }
                }
            }
        }

        // 2. Gain jitter + mild additive noise
        let gain = 0.85 + 0.30 * rand_f32(rng);
        let add_noise = rand_f32(rng) < 0.50;
        for v in clip.iter_mut() {
            let n = if add_noise {
                (rand_f32(rng) - 0.5) * 0.08
            } else {
                0.0
            };
            *v = *v * gain + n;
        }

        // 3. 2x SpecAugment frequency masks
        for _ in 0..2 {
            if rand_f32(rng) < 0.70 {
                let f_w = 2 + ((next_u64(rng) as usize) % 5);
                let f0 = (next_u64(rng) as usize) % (AUDIO_MEL_BANDS - f_w + 1);
                for f in f0..(f0 + f_w) {
                    let row = f * AUDIO_TIME_FRAMES;
                    clip[row..row + AUDIO_TIME_FRAMES].fill(0.0);
                }
            }
        }

        // 4. 2x SpecAugment time masks
        for _ in 0..2 {
            if rand_f32(rng) < 0.70 {
                let t_w = 2 + ((next_u64(rng) as usize) % 8);
                let t0 = (next_u64(rng) as usize) % (AUDIO_TIME_FRAMES - t_w + 1);
                for f in 0..AUDIO_MEL_BANDS {
                    let row = f * AUDIO_TIME_FRAMES;
                    for t in t0..(t0 + t_w) {
                        clip[row + t] = 0.0;
                    }
                }
            }
        }
    }
}

fn retrieval_recalls_and_cos(img_embs: &[f32], txt_embs: &[f32], dim: usize) -> (f32, f32, f32, f32) {
    let n = img_embs.len().checked_div(dim).unwrap_or(0);
    if n == 0 || txt_embs.len() != n * dim {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut r1 = 0usize;
    let mut r5 = 0usize;
    let mut r10 = 0usize;
    let mut pos_cos_sum = 0.0f32;
    let mut sims = vec![0.0f32; n];

    for i in 0..n {
        let q = &img_embs[i * dim..(i + 1) * dim];
        let pos = cosine_similarity(q, &txt_embs[i * dim..(i + 1) * dim]);
        pos_cos_sum += pos;
        for (j, dst) in sims.iter_mut().enumerate() {
            let t = &txt_embs[j * dim..(j + 1) * dim];
            *dst = q.iter().zip(t.iter()).map(|(a, b)| a * b).sum();
        }
        let target_sim = sims[i];
        let higher = sims.iter().filter(|&&s| s > target_sim + 1e-6).count();
        let rank = higher + 1;
        if rank == 1 {
            r1 += 1;
        }
        if rank <= 5 {
            r5 += 1;
        }
        if rank <= 10 {
            r10 += 1;
        }
    }

    let nf = n as f32;
    (r1 as f32 / nf, r5 as f32 / nf, r10 as f32 / nf, pos_cos_sum / nf)
}

fn train_linear_baseline_vision(
    train_pairs: &[VisionTextPair],
    dim: usize,
    device: &Device,
) -> Result<LinearProbe, WorkspaceError> {
    let train_device = device.clone().autodiff();
    let mut probe = LinearProbe::new(PERCEPTUAL_VISION_FEAT_DIM, dim, &train_device);
    let mut opt = AdamWConfig::new().with_weight_decay(1e-4).init();
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let n = train_pairs.len();
    let mut rng = 0x5151_9696_u64;
    let mut order: Vec<usize> = (0..n).collect();

    for _epoch in 0..16 {
        for i in (1..order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        for chunk in order.chunks(64) {
            if chunk.len() < 2 {
                continue;
            }
            let b = chunk.len();
            let mut x_flat = Vec::with_capacity(b * PERCEPTUAL_VISION_FEAT_DIM);
            let mut t_flat = Vec::with_capacity(b * dim);
            for &idx in chunk {
                x_flat.extend_from_slice(&train_pairs[idx].raw_96);
                let cap_i = (next_u64(&mut rng) as usize) % train_pairs[idx].text_embs.len().max(1);
                t_flat.extend_from_slice(&train_pairs[idx].text_embs[cap_i]);
            }
            let x_t = Tensor::<2>::from_data(TensorData::new(x_flat, [b, PERCEPTUAL_VISION_FEAT_DIM]), &train_device);
            let txt_t = Tensor::<2>::from_data(TensorData::new(t_flat, [b, dim]), &train_device);
            let z = probe.forward_unit(x_t);
            let logits = z.matmul(txt_t.transpose()) * 12.5;
            let labels = Tensor::<1, Int>::arange(0..(b as i64), &train_device);
            let loss = (ce.forward(logits.clone(), labels.clone()) + ce.forward(logits.transpose(), labels)) * 0.5;
            let grads = loss.backward();
            let gp = GradientsParams::from_grads(grads, &probe);
            probe = opt.step(4e-3, probe, gp);
        }
    }
    Ok(probe)
}

fn train_linear_baseline_audio(
    train_clips: &[AudioClassSample],
    class_text_embs: &[Vec<f32>],
    dim: usize,
    device: &Device,
) -> Result<LinearProbe, WorkspaceError> {
    let train_device = device.clone().autodiff();
    let mut probe = LinearProbe::new(PERCEPTUAL_AUDIO_FEAT_DIM, dim, &train_device);
    let mut opt = AdamWConfig::new().with_weight_decay(1e-4).init();
    let ce = CrossEntropyLossConfig::new().init(&train_device);
    let num_c = class_text_embs.len();
    let mut c_flat = Vec::with_capacity(num_c * dim);
    for emb in class_text_embs {
        c_flat.extend_from_slice(emb);
    }
    let class_t = Tensor::<2>::from_data(TensorData::new(c_flat, [num_c, dim]), &train_device).transpose();
    let mut rng = 0x6464_5151_u64;
    let mut order: Vec<usize> = (0..train_clips.len()).collect();

    for _epoch in 0..24 {
        for i in (1..order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        for chunk in order.chunks(64) {
            if chunk.len() < 2 {
                continue;
            }
            let b = chunk.len();
            let mut x_flat = Vec::with_capacity(b * PERCEPTUAL_AUDIO_FEAT_DIM);
            let mut labels = Vec::with_capacity(b);
            for &idx in chunk {
                x_flat.extend_from_slice(&train_clips[idx].raw_64);
                labels.push(i32::try_from(train_clips[idx].class_idx).unwrap_or(0));
            }
            let x_t = Tensor::<2>::from_data(TensorData::new(x_flat, [b, PERCEPTUAL_AUDIO_FEAT_DIM]), &train_device);
            let z = probe.forward_unit(x_t);
            let logits = z.matmul(class_t.clone()) * 14.0;
            let labels_t = Tensor::<1, Int>::from_ints(TensorData::new(labels, [b]), &train_device);
            let loss = ce.forward(logits, labels_t);
            let grads = loss.backward();
            let gp = GradientsParams::from_grads(grads, &probe);
            probe = opt.step(6e-3, probe, gp);
        }
    }
    Ok(probe)
}

/// Trains [`NeuralVisionEncoder`] against frozen text embeddings using symmetric InfoNCE,
/// `U-JEPA` cross-modal predictive alignment, and `MM-LeJEPA` correlated SIGReg.
pub fn train_vision_encoder(
    model: NeuralVisionEncoder,
    train_samples: &[VisionTextPair],
    val_samples: &[VisionTextPair],
    cfg: &EncoderTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&EncoderEpochReport),
) -> Result<(NeuralVisionEncoder, Vec<EncoderEpochReport>), WorkspaceError> {
    if train_samples.len() < 2 || val_samples.is_empty() || cfg.epochs == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "train_vision_encoder requires >=2 train samples, >=1 val sample, and epochs > 0".to_string(),
        ));
    }
    let dim = model.dim();
    let train_device = device.clone().autodiff();
    let mut model = model.valid().to_device(&train_device).train();
    let mut opt = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let ce = CrossEntropyLossConfig::new().init(&train_device);

    let mut order: Vec<usize> = (0..train_samples.len()).collect();
    let mut rng = 0x9e37_79b9_1234_5678u64;
    let mut step_counter = 0u64;
    let mut reports = Vec::with_capacity(cfg.epochs);
    let scale_target = (dim as f32).sqrt();
    let img_stride = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;

    for epoch in 0..cfg.epochs {
        let start = Instant::now();
        let prog = if cfg.epochs <= 1 {
            1.0
        } else {
            epoch as f64 / ((cfg.epochs - 1) as f64)
        };
        let lr = cfg.min_lr + 0.5 * (cfg.max_lr - cfg.min_lr) * (1.0 + (std::f64::consts::PI * prog).cos());

        for i in (1..order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut loss_acc = Tensor::<1>::zeros([1], &train_device);
        let mut con_acc = Tensor::<1>::zeros([1], &train_device);
        let mut pred_acc = Tensor::<1>::zeros([1], &train_device);
        let mut sig_acc = Tensor::<1>::zeros([1], &train_device);
        let mut steps = 0usize;

        for batch in order.chunks(cfg.batch_size.max(2)) {
            if batch.len() < 2 {
                continue;
            }
            let b = batch.len();
            let mut img_flat = Vec::with_capacity(b * img_stride);
            let mut txt_flat = Vec::with_capacity(b * dim);
            for &idx in batch {
                let sample = &train_samples[idx];
                img_flat.extend_from_slice(&sample.chw);
                let cap_idx = (next_u64(&mut rng) as usize) % sample.text_embs.len().max(1);
                if let Some(emb) = sample.text_embs.get(cap_idx) {
                    txt_flat.extend_from_slice(emb);
                } else {
                    txt_flat.extend(std::iter::repeat_n(0.0f32, dim));
                }
            }
            augment_vision_batch(&mut img_flat, b, &mut rng);

            let imgs_t = Tensor::<4>::from_data(
                TensorData::new(img_flat, [b, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
                &train_device,
            );
            let txt_t = Tensor::<2>::from_data(TensorData::new(txt_flat, [b, dim]), &train_device);
            let (z_vis, raw_z, pred_txt) = model.forward_all(imgs_t);

            let logits = z_vis.clone().matmul(txt_t.clone().transpose()) * cfg.temperature_inv;
            let labels = Tensor::<1, Int>::arange(0..(b as i64), &train_device);
            let loss_con =
                (ce.forward(logits.clone(), labels.clone()) + ce.forward(logits.transpose(), labels)) * 0.5;
            let loss_direct = (z_vis * txt_t.clone()).sum_dim(1).mul_scalar(-1.0).add_scalar(1.0).mean();
            let loss_pred = (pred_txt * txt_t.clone()).sum_dim(1).mul_scalar(-1.0).add_scalar(1.0).mean();
            let loss_sig = compute_correlated_sigreg_loss(
                raw_z,
                txt_t.mul_scalar(scale_target),
                cfg.target_rho,
                cfg.sigreg_slices,
                9100u64.wrapping_add(step_counter.wrapping_mul(131)),
            );
            let total = loss_con.clone()
                + loss_direct * 0.45
                + loss_pred.clone() * cfg.lambda_pred_align
                + loss_sig.clone() * cfg.lambda_corr_sigreg;

            loss_acc = loss_acc + total.clone().detach();
            con_acc = con_acc + loss_con.detach();
            pred_acc = pred_acc + loss_pred.detach();
            sig_acc = sig_acc + loss_sig.detach();
            steps += 1;
            step_counter += 1;

            let grads = total.backward();
            let gp = GradientsParams::from_grads(grads, &model);
            model = opt.step(lr, model, gp);
        }

        let packed = Tensor::cat(vec![loss_acc, con_acc, pred_acc, sig_acc], 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let loss_sum = packed.first().copied().unwrap_or(0.0);
        let con_sum = packed.get(1).copied().unwrap_or(0.0);
        let pred_sum = packed.get(2).copied().unwrap_or(0.0);
        let sig_sum = packed.get(3).copied().unwrap_or(0.0);

        let eval = evaluate_vision_only(&model, val_samples, device)?;
        let denom = steps.max(1) as f32;
        let rep = EncoderEpochReport {
            epoch: epoch + 1,
            train_loss: loss_sum / denom,
            train_contrastive: con_sum / denom,
            train_pred_align: pred_sum / denom,
            train_sigreg: sig_sum / denom,
            val_metric_top1: eval.0,
            val_mean_pos_cos: eval.3,
            learning_rate: lr,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
        on_epoch(&rep);
        reports.push(rep);
    }

    Ok((model.valid().to_device(&device.clone().without_autodiff()), reports))
}

fn evaluate_vision_only(
    model: &NeuralVisionEncoder,
    samples: &[VisionTextPair],
    device: &Device,
) -> Result<(f32, f32, f32, f32), WorkspaceError> {
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let valid = model.clone().valid().to_device(&infer_device);
    let mut img_embs = Vec::with_capacity(samples.len() * dim);
    let mut txt_embs = Vec::with_capacity(samples.len() * dim);
    for chunk in samples.chunks(128) {
        let mut img_flat = Vec::with_capacity(chunk.len() * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
        for s in chunk {
            img_flat.extend_from_slice(&s.chw);
            if let Some(first_txt) = s.text_embs.first() {
                txt_embs.extend_from_slice(first_txt);
            } else {
                txt_embs.extend(std::iter::repeat_n(0.0f32, dim));
            }
        }
        let batch_emb = valid.encode_chw_batch(&img_flat, chunk.len(), &infer_device)?;
        img_embs.extend_from_slice(&batch_emb);
    }
    Ok(retrieval_recalls_and_cos(&img_embs, &txt_embs, dim))
}

/// Evaluates trained [`NeuralVisionEncoder`] on unseen COCO photos against both trained-linear `96d`
/// descriptors and fixed random `base_projection_matrix` descriptors.
pub fn evaluate_vision_encoder(
    model: &NeuralVisionEncoder,
    train_samples: &[VisionTextPair],
    test_samples: &[VisionTextPair],
    device: &Device,
) -> Result<VisionEvalReport, WorkspaceError> {
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let (n_r1, n_r5, n_r10, n_cos) = evaluate_vision_only(model, test_samples, &infer_device)?;

    let linear_96 = train_linear_baseline_vision(train_samples, dim, device)?
        .valid()
        .to_device(&infer_device);

    let mut lin_embs = Vec::with_capacity(test_samples.len() * dim);
    let mut fix_embs = Vec::with_capacity(test_samples.len() * dim);
    let mut txt_embs = Vec::with_capacity(test_samples.len() * dim);
    let vis_mod = neuroaxis_core::ModalityId::vision();

    for chunk in test_samples.chunks(128) {
        let mut raw_flat = Vec::with_capacity(chunk.len() * PERCEPTUAL_VISION_FEAT_DIM);
        for s in chunk {
            raw_flat.extend_from_slice(&s.raw_96);
            if let Some(first_txt) = s.text_embs.first() {
                txt_embs.extend_from_slice(first_txt);
            } else {
                txt_embs.extend(std::iter::repeat_n(0.0f32, dim));
            }
            let fixed = project_perceptual_base(&vis_mod, &s.raw_96, dim)?;
            fix_embs.extend_from_slice(&fixed);
        }
        let raw_t = Tensor::<2>::from_data(
            TensorData::new(raw_flat, [chunk.len(), PERCEPTUAL_VISION_FEAT_DIM]),
            &infer_device,
        );
        let z_lin = linear_96
            .forward_unit(raw_t)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        lin_embs.extend_from_slice(&z_lin);
    }

    let (l_r1, l_r5, l_r10, l_cos) = retrieval_recalls_and_cos(&lin_embs, &txt_embs, dim);
    let (f_r1, _, _, f_cos) = retrieval_recalls_and_cos(&fix_embs, &txt_embs, dim);

    Ok(VisionEvalReport {
        test_count: test_samples.len(),
        neural_r1: n_r1,
        neural_r5: n_r5,
        neural_r10: n_r10,
        neural_mean_pos_cos: n_cos,
        baseline_linear96_r1: l_r1,
        baseline_linear96_r5: l_r5,
        baseline_linear96_r10: l_r10,
        baseline_linear96_cos: l_cos,
        baseline_fixed96_r1: f_r1,
        baseline_fixed96_cos: f_cos,
    })
}

/// Trains [`NeuralAudioEncoder`] against frozen class-prototype text vectors with `50`-way
/// InfoNCE, cross-modal predictive alignment, SpecAugment, and correlated SIGReg.
pub fn train_audio_encoder(
    model: NeuralAudioEncoder,
    train_clips: &[AudioClassSample],
    val_clips: &[AudioClassSample],
    class_text_embs: &[Vec<f32>],
    cfg: &EncoderTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&EncoderEpochReport),
) -> Result<(NeuralAudioEncoder, Vec<EncoderEpochReport>), WorkspaceError> {
    if train_clips.len() < 2 || val_clips.is_empty() || class_text_embs.is_empty() || cfg.epochs == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "train_audio_encoder requires valid train/val clips, class targets, and epochs > 0".to_string(),
        ));
    }
    let dim = model.dim();
    let num_classes = class_text_embs.len();
    let train_device = device.clone().autodiff();
    let mut model = model.valid().to_device(&train_device).train();
    let mut opt = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let ce = CrossEntropyLossConfig::new().init(&train_device);

    let mut c_flat = Vec::with_capacity(num_classes * dim);
    for emb in class_text_embs {
        c_flat.extend_from_slice(emb);
    }
    let class_matrix_t =
        Tensor::<2>::from_data(TensorData::new(c_flat, [num_classes, dim]), &train_device).transpose();

    let mut order: Vec<usize> = (0..train_clips.len()).collect();
    let mut rng = 0x55aa_33cc_7711_9900u64;
    let mut step_counter = 0u64;
    let mut reports = Vec::with_capacity(cfg.epochs);
    let scale_target = (dim as f32).sqrt();
    let mel_stride = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;

    for epoch in 0..cfg.epochs {
        let start = Instant::now();
        let prog = if cfg.epochs <= 1 {
            1.0
        } else {
            epoch as f64 / ((cfg.epochs - 1) as f64)
        };
        let lr = cfg.min_lr + 0.5 * (cfg.max_lr - cfg.min_lr) * (1.0 + (std::f64::consts::PI * prog).cos());

        for i in (1..order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut loss_acc = Tensor::<1>::zeros([1], &train_device);
        let mut con_acc = Tensor::<1>::zeros([1], &train_device);
        let mut pred_acc = Tensor::<1>::zeros([1], &train_device);
        let mut sig_acc = Tensor::<1>::zeros([1], &train_device);
        let mut steps = 0usize;

        for batch in order.chunks(cfg.batch_size.max(2)) {
            if batch.len() < 2 {
                continue;
            }
            let b = batch.len();
            let mut mel_flat = Vec::with_capacity(b * mel_stride);
            let mut tgt_flat = Vec::with_capacity(b * dim);
            let mut labels = Vec::with_capacity(b);
            for &idx in batch {
                let clip = &train_clips[idx];
                mel_flat.extend_from_slice(&clip.mel_40x64);
                tgt_flat.extend_from_slice(&class_text_embs[clip.class_idx]);
                labels.push(i32::try_from(clip.class_idx).unwrap_or(0));
            }
            augment_audio_batch(&mut mel_flat, b, &mut rng);

            let mel_t = Tensor::<4>::from_data(
                TensorData::new(mel_flat, [b, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                &train_device,
            );
            let tgt_t = Tensor::<2>::from_data(TensorData::new(tgt_flat, [b, dim]), &train_device);
            let labels_t = Tensor::<1, Int>::from_ints(TensorData::new(labels, [b]), &train_device);
            let (z_aud, raw_z, pred_txt) = model.forward_all(mel_t);

            let logits = z_aud.clone().matmul(class_matrix_t.clone()) * cfg.temperature_inv;
            let loss_con = ce.forward(logits, labels_t);
            let loss_direct = (z_aud * tgt_t.clone()).sum_dim(1).mul_scalar(-1.0).add_scalar(1.0).mean();
            let loss_pred = (pred_txt * tgt_t.clone()).sum_dim(1).mul_scalar(-1.0).add_scalar(1.0).mean();
            let loss_sig = compute_correlated_sigreg_loss(
                raw_z,
                tgt_t.mul_scalar(scale_target),
                cfg.target_rho,
                cfg.sigreg_slices,
                5300u64.wrapping_add(step_counter.wrapping_mul(131)),
            );
            let total = loss_con.clone()
                + loss_direct * 0.60
                + loss_pred.clone() * cfg.lambda_pred_align
                + loss_sig.clone() * cfg.lambda_corr_sigreg;

            loss_acc = loss_acc + total.clone().detach();
            con_acc = con_acc + loss_con.detach();
            pred_acc = pred_acc + loss_pred.detach();
            sig_acc = sig_acc + loss_sig.detach();
            steps += 1;
            step_counter += 1;

            let grads = total.backward();
            let gp = GradientsParams::from_grads(grads, &model);
            model = opt.step(lr, model, gp);
        }

        let packed = Tensor::cat(vec![loss_acc, con_acc, pred_acc, sig_acc], 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let loss_sum = packed.first().copied().unwrap_or(0.0);
        let con_sum = packed.get(1).copied().unwrap_or(0.0);
        let pred_sum = packed.get(2).copied().unwrap_or(0.0);
        let sig_sum = packed.get(3).copied().unwrap_or(0.0);

        let (top1, _top5, mean_cos) = evaluate_audio_embs_only(&model, val_clips, class_text_embs, device)?;
        let denom = steps.max(1) as f32;
        let rep = EncoderEpochReport {
            epoch: epoch + 1,
            train_loss: loss_sum / denom,
            train_contrastive: con_sum / denom,
            train_pred_align: pred_sum / denom,
            train_sigreg: sig_sum / denom,
            val_metric_top1: top1,
            val_mean_pos_cos: mean_cos,
            learning_rate: lr,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
        on_epoch(&rep);
        reports.push(rep);
    }

    Ok((model.valid().to_device(&device.clone().without_autodiff()), reports))
}

fn eval_class_accuracy(embs: &[f32], clips: &[AudioClassSample], class_text_embs: &[Vec<f32>], dim: usize) -> (f32, f32, f32) {
    let n = clips.len();
    if n == 0 || class_text_embs.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut top1 = 0usize;
    let mut top5 = 0usize;
    let mut cos_sum = 0.0f32;
    let mut scores = vec![0.0f32; class_text_embs.len()];

    for (i, clip) in clips.iter().enumerate() {
        let q = &embs[i * dim..(i + 1) * dim];
        let pos = cosine_similarity(q, &class_text_embs[clip.class_idx]);
        cos_sum += pos;
        for (c_idx, dst) in scores.iter_mut().enumerate() {
            *dst = q.iter().zip(class_text_embs[c_idx].iter()).map(|(a, b)| a * b).sum();
        }
        let target_sim = scores[clip.class_idx];
        let higher = scores.iter().filter(|&&s| s > target_sim + 1e-6).count();
        let rank = higher + 1;
        if rank == 1 {
            top1 += 1;
        }
        if rank <= 5 {
            top5 += 1;
        }
    }
    let nf = n as f32;
    (top1 as f32 / nf, top5 as f32 / nf, cos_sum / nf)
}

fn evaluate_audio_embs_only(
    model: &NeuralAudioEncoder,
    clips: &[AudioClassSample],
    class_text_embs: &[Vec<f32>],
    device: &Device,
) -> Result<(f32, f32, f32), WorkspaceError> {
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let valid = model.clone().valid().to_device(&infer_device);
    let mut embs = Vec::with_capacity(clips.len() * dim);
    for chunk in clips.chunks(128) {
        let mut mel_flat = Vec::with_capacity(chunk.len() * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES);
        for c in chunk {
            mel_flat.extend_from_slice(&c.mel_40x64);
        }
        let out = valid.encode_mel_batch(&mel_flat, chunk.len(), &infer_device)?;
        embs.extend_from_slice(&out);
    }
    Ok(eval_class_accuracy(&embs, clips, class_text_embs, dim))
}

/// Evaluates [`NeuralAudioEncoder`] on unseen ESC-50 Fold 5 clips vs a trained-linear `64d` baseline.
pub fn evaluate_audio_encoder(
    model: &NeuralAudioEncoder,
    train_clips: &[AudioClassSample],
    test_clips: &[AudioClassSample],
    class_text_embs: &[Vec<f32>],
    device: &Device,
) -> Result<AudioEvalReport, WorkspaceError> {
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let (n_top1, n_top5, n_cos) =
        evaluate_audio_embs_only(model, test_clips, class_text_embs, &infer_device)?;

    let linear_64 = train_linear_baseline_audio(train_clips, class_text_embs, dim, device)?
        .valid()
        .to_device(&infer_device);

    let mut lin_embs = Vec::with_capacity(test_clips.len() * dim);
    for chunk in test_clips.chunks(128) {
        let mut raw_flat = Vec::with_capacity(chunk.len() * PERCEPTUAL_AUDIO_FEAT_DIM);
        for c in chunk {
            raw_flat.extend_from_slice(&c.raw_64);
        }
        let raw_t = Tensor::<2>::from_data(
            TensorData::new(raw_flat, [chunk.len(), PERCEPTUAL_AUDIO_FEAT_DIM]),
            &infer_device,
        );
        let z_lin = linear_64
            .forward_unit(raw_t)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        lin_embs.extend_from_slice(&z_lin);
    }
    let (b_top1, b_top5, b_cos) = eval_class_accuracy(&lin_embs, test_clips, class_text_embs, dim);

    Ok(AudioEvalReport {
        test_count: test_clips.len(),
        num_classes: class_text_embs.len(),
        neural_top1: n_top1,
        neural_top5: n_top5,
        neural_mean_pos_cos: n_cos,
        baseline_linear64_top1: b_top1,
        baseline_linear64_top5: b_top5,
        baseline_linear64_cos: b_cos,
    })
}

/// Hyperparameters for [`coalign_multimodal_encoders`] (`LeAVJEPA` `2610.06226` & `VL-JEPA` `2512.10942`).
/// Batching strategy when Stage-2 co-alignment trains on a primary vision dataset (Flickr30k)
/// plus an optional secondary dense-caption dataset (DOCCI `train` split).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoAlignBatching {
    /// Pool primary + secondary vision datasets into mixed minibatches.
    Mixed,
    /// Keep each minibatch 100% homogeneous (same-dataset in-batch negatives), interleaving batches randomly.
    #[default]
    SameDataset,
}

#[derive(Debug, Clone)]
pub struct CoAlignConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub enc_lr: f64,
    pub text_lr: f64,
    pub weight_decay: f32,
    pub temperature_inv: f32,
    pub lambda_pred_align: f32,
    pub lambda_corr_sigreg: f32,
    pub lambda_anchor: f32,
    pub target_rho: f32,
    pub sigreg_slices: usize,
    pub max_anchor_drift: f32,
    pub seed: u64,
    pub batching: CoAlignBatching,
}

impl Default for CoAlignConfig {
    fn default() -> Self {
        Self {
            epochs: 6,
            batch_size: 48,
            enc_lr: 4.0e-4,
            text_lr: 8.0e-5,
            weight_decay: 1e-4,
            temperature_inv: 16.0,
            lambda_pred_align: 0.35,
            lambda_corr_sigreg: 0.15,
            lambda_anchor: 1.5,
            target_rho: 0.78,
            sigreg_slices: 32,
            max_anchor_drift: 0.08,
            seed: 42,
            batching: CoAlignBatching::SameDataset,
        }
    }
}

/// Per-epoch telemetry emitted during [`coalign_multimodal_encoders`].
#[derive(Debug, Clone)]
pub struct CoAlignEpochReport {
    pub epoch: usize,
    pub train_loss: f32,
    pub vis_con_loss: f32,
    pub aud_con_loss: f32,
    pub anchor_loss: f32,
    pub sigreg_loss: f32,
    pub anchor_cos: f32,
    pub enc_lr: f64,
    pub text_lr: f64,
    pub elapsed_secs: f64,
}

/// Final outcome emitted by [`coalign_multimodal_encoders`], including anchor-guard rollback state.
#[derive(Debug, Clone)]
pub struct CoAlignReport {
    pub epochs_ran: usize,
    pub final_anchor_cos: f32,
    pub rolled_back: bool,
    pub epoch_reports: Vec<CoAlignEpochReport>,
}

fn encode_gloss_matrix_valid(
    def: &DefinitionProjector,
    glosses: &[String],
    dim: usize,
    infer_device: &Device,
) -> Result<Vec<Vec<f32>>, WorkspaceError> {
    let mut out = Vec::with_capacity(glosses.len());
    for chunk in glosses.chunks(128) {
        let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
        let batch = build_raw_gloss_batch(&refs, infer_device);
        let vecs = def
            .forward(&batch)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        for row in vecs.chunks_exact(dim) {
            out.push(row.to_vec());
        }
    }
    Ok(out)
}

fn eval_definition_anchor_cosine(
    def: &DefinitionProjector,
    anchor_glosses: &[String],
    anchor_targets: &[Vec<f32>],
    dim: usize,
    infer_device: &Device,
) -> Result<f32, WorkspaceError> {
    if anchor_glosses.is_empty() || anchor_targets.is_empty() {
        return Ok(1.0);
    }
    let cur = encode_gloss_matrix_valid(def, anchor_glosses, dim, infer_device)?;
    let n = cur.len().min(anchor_targets.len());
    if n == 0 {
        return Ok(1.0);
    }
    let sum: f32 = (0..n)
        .map(|i| cosine_similarity(&cur[i], &anchor_targets[i]))
        .sum();
    Ok(sum / (n as f32))
}

fn shuffle_indices(order: &mut [usize], rng: &mut u64) {
    for i in (1..order.len()).rev() {
        let j = (next_u64(rng) as usize) % (i + 1);
        order.swap(i, j);
    }
}

/// Jointly co-aligns unfrozen [`DefinitionProjector`], [`NeuralVisionEncoder`], and [`NeuralAudioEncoder`]
/// with correlated subspace `SIGReg` and a WordNet anchor guard (atomic rollback when
/// `final_anchor_cos < 1.0 - cfg.max_anchor_drift`).
#[allow(clippy::too_many_arguments)]
pub fn coalign_multimodal_encoders(
    definition: DefinitionProjector,
    vision: NeuralVisionEncoder,
    audio: NeuralAudioEncoder,
    coco_train: &[CocoImageRecord],
    esc_train: &[Esc50ClipRecord],
    esc_category_glosses: &[String],
    anchor_glosses: &[String],
    cfg: &CoAlignConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&CoAlignEpochReport),
) -> Result<
    (
        DefinitionProjector,
        NeuralVisionEncoder,
        NeuralAudioEncoder,
        CoAlignReport,
    ),
    WorkspaceError,
> {
    if cfg.epochs == 0
        || coco_train.len() < 2
        || esc_train.len() < 2
        || esc_category_glosses.is_empty()
    {
        return Err(WorkspaceError::InvalidConfig(
            "coalign_multimodal_encoders requires epochs > 0, >=2 COCO/ESC samples, and category glosses"
                .to_string(),
        ));
    }
    let dim = vision.dim();
    if dim == 0 || audio.dim() != dim || definition.dim() != dim {
        return Err(WorkspaceError::InvalidConfig(format!(
            "encoder/definition dimension mismatch: vision={}, audio={}, definition={}",
            dim,
            audio.dim(),
            definition.dim()
        )));
    }

    let infer_device = device.clone().without_autodiff();
    let orig_def = definition.valid().to_device(&infer_device);
    let orig_vis = vision.valid().to_device(&infer_device);
    let orig_aud = audio.valid().to_device(&infer_device);

    let anchor_targets = encode_gloss_matrix_valid(&orig_def, anchor_glosses, dim, &infer_device)?;

    let train_device = device.clone().autodiff();
    let mut def_m = orig_def.clone().to_device(&train_device).train();
    let mut vis_m = orig_vis.clone().to_device(&train_device).train();
    let mut aud_m = orig_aud.clone().to_device(&train_device).train();

    let mut opt_vis = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let mut opt_aud = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let mut opt_def = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let ce = CrossEntropyLossConfig::new().init(&train_device);

    let mut coco_order: Vec<usize> = (0..coco_train.len()).collect();
    let mut esc_order: Vec<usize> = (0..esc_train.len()).collect();
    let mut anc_order: Vec<usize> = (0..anchor_glosses.len().min(anchor_targets.len())).collect();
    let mut rng = 0xc0a1_1600_2026_512du64;
    let mut step_counter = 0u64;
    let mut epoch_reports = Vec::with_capacity(cfg.epochs);

    let img_stride = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
    let mel_stride = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
    let batch_sz = cfg.batch_size.max(2);
    let num_cats = esc_category_glosses.len();
    let cat_refs: Vec<&str> = esc_category_glosses.iter().map(String::as_str).collect();

    for epoch in 0..cfg.epochs {
        let start = Instant::now();
        let prog = if cfg.epochs <= 1 {
            1.0
        } else {
            epoch as f64 / ((cfg.epochs - 1) as f64)
        };
        let cos_w = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
        let cur_enc_lr = cfg.enc_lr * (0.15 + 0.85 * cos_w);
        let cur_text_lr = cfg.text_lr * (0.15 + 0.85 * cos_w);

        shuffle_indices(&mut coco_order, &mut rng);
        shuffle_indices(&mut esc_order, &mut rng);
        shuffle_indices(&mut anc_order, &mut rng);

        let mut total_acc = Tensor::<1>::zeros([1], &train_device);
        let mut vis_con_acc = Tensor::<1>::zeros([1], &train_device);
        let mut aud_con_acc = Tensor::<1>::zeros([1], &train_device);
        let mut anc_acc = Tensor::<1>::zeros([1], &train_device);
        let mut sig_acc = Tensor::<1>::zeros([1], &train_device);
        let mut steps = 0usize;

        for (step_idx, coco_chunk) in coco_order.chunks(batch_sz).enumerate() {
            if coco_chunk.len() < 2 {
                continue;
            }
            let b_vis = coco_chunk.len();
            let mut img_flat = Vec::with_capacity(b_vis * img_stride);
            let mut cap_refs: Vec<&str> = Vec::with_capacity(b_vis);
            for &idx in coco_chunk {
                let rec = &coco_train[idx];
                img_flat.extend_from_slice(&rec.chw);
                let cap = if rec.captions.is_empty() {
                    "object scene"
                } else {
                    let ci = (next_u64(&mut rng) as usize) % rec.captions.len();
                    rec.captions[ci].as_str()
                };
                cap_refs.push(cap);
            }
            augment_vision_batch(&mut img_flat, b_vis, &mut rng);
            let imgs_t = Tensor::<4>::from_data(
                TensorData::new(img_flat, [b_vis, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
                &train_device,
            );
            let (z_vis, raw_vis, pred_vis_txt) = vis_m.forward_all(imgs_t);
            let (z_txt_v, raw_txt_v) =
                def_m.forward_with_raw(&build_raw_gloss_batch(&cap_refs, &train_device));

            let logits_v = z_vis.matmul(z_txt_v.clone().transpose()) * cfg.temperature_inv;
            let labels_v = Tensor::<1, Int>::arange(0..(b_vis as i64), &train_device);
            let loss_vis_con = (ce.forward(logits_v.clone(), labels_v.clone())
                + ce.forward(logits_v.transpose(), labels_v))
                * 0.5;
            let loss_vis_pred = (pred_vis_txt * z_txt_v.detach())
                .sum_dim(1)
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .mean();
            let loss_sig_v = compute_correlated_sigreg_loss(
                raw_vis,
                raw_txt_v,
                cfg.target_rho,
                cfg.sigreg_slices,
                7100u64.wrapping_add(step_counter.wrapping_mul(131)),
            );

            // Audio-Text batch
            let b_aud = batch_sz.min(esc_train.len()).max(2);
            let mut mel_flat = Vec::with_capacity(b_aud * mel_stride);
            let mut aud_labels = Vec::with_capacity(b_aud);
            let esc_start = (step_idx * b_aud) % esc_order.len();
            for j in 0..b_aud {
                let clip = &esc_train[esc_order[(esc_start + j) % esc_order.len()]];
                mel_flat.extend_from_slice(&clip.mel_40x64);
                aud_labels.push(i32::try_from(clip.target.min(num_cats - 1)).unwrap_or(0));
            }
            augment_audio_batch(&mut mel_flat, b_aud, &mut rng);
            let mel_t = Tensor::<4>::from_data(
                TensorData::new(mel_flat, [b_aud, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                &train_device,
            );
            let labels_a_t =
                Tensor::<1, Int>::from_ints(TensorData::new(aud_labels, [b_aud]), &train_device);
            let (z_aud, raw_aud, pred_aud_txt) = aud_m.forward_all(mel_t);
            let (z_cat_all, raw_cat_all) =
                def_m.forward_with_raw(&build_raw_gloss_batch(&cat_refs, &train_device));

            let logits_a = z_aud.matmul(z_cat_all.clone().transpose()) * cfg.temperature_inv;
            let loss_aud_con = ce.forward(logits_a, labels_a_t.clone());
            let z_txt_a = z_cat_all.select(0, labels_a_t.clone());
            let raw_txt_a = raw_cat_all.select(0, labels_a_t);
            let loss_aud_pred = (pred_aud_txt * z_txt_a.detach())
                .sum_dim(1)
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .mean();
            let loss_sig_a = compute_correlated_sigreg_loss(
                raw_aud,
                raw_txt_a,
                cfg.target_rho,
                cfg.sigreg_slices,
                7100u64
                    .wrapping_add(step_counter.wrapping_mul(131))
                    .wrapping_add(503),
            );

            // WordNet Anchor Preservation loss
            let loss_anchor = if anc_order.is_empty() {
                Tensor::<1>::zeros([1], &train_device)
            } else {
                let anc_n = 32usize.min(anc_order.len());
                let anc_start = (step_idx * anc_n) % anc_order.len();
                let mut anc_refs = Vec::with_capacity(anc_n);
                let mut anc_tgt_flat = Vec::with_capacity(anc_n * dim);
                for j in 0..anc_n {
                    let a_idx = anc_order[(anc_start + j) % anc_order.len()];
                    anc_refs.push(anchor_glosses[a_idx].as_str());
                    anc_tgt_flat.extend_from_slice(&anchor_targets[a_idx]);
                }
                let anc_tgt_t =
                    Tensor::<2>::from_data(TensorData::new(anc_tgt_flat, [anc_n, dim]), &train_device);
                let z_anc = def_m.forward(&build_raw_gloss_batch(&anc_refs, &train_device));
                let diff = (z_anc * anc_tgt_t)
                    .sum_dim(1)
                    .mul_scalar(-1.0)
                    .add_scalar(1.0);
                (diff.clone().square() + diff.mul_scalar(0.5)).mean()
            };

            let loss_sig = (loss_sig_v + loss_sig_a) * 0.5;
            let total_loss = (loss_vis_con.clone() + loss_vis_pred * cfg.lambda_pred_align)
                + (loss_aud_con.clone() + loss_aud_pred * cfg.lambda_pred_align)
                + loss_sig.clone() * cfg.lambda_corr_sigreg
                + loss_anchor.clone() * cfg.lambda_anchor;

            total_acc = total_acc + total_loss.clone().detach();
            vis_con_acc = vis_con_acc + loss_vis_con.detach();
            aud_con_acc = aud_con_acc + loss_aud_con.detach();
            anc_acc = anc_acc + loss_anchor.detach();
            sig_acc = sig_acc + loss_sig.detach();
            steps += 1;
            step_counter += 1;

            let mut grads = total_loss.backward();
            let gp_vis = GradientsParams::from_module(&mut grads, &vis_m);
            let gp_aud = GradientsParams::from_module(&mut grads, &aud_m);
            let gp_def = GradientsParams::from_module(&mut grads, &def_m);
            vis_m = opt_vis.step(cur_enc_lr, vis_m, gp_vis);
            aud_m = opt_aud.step(cur_enc_lr, aud_m, gp_aud);
            def_m = opt_def.step(cur_text_lr, def_m, gp_def);
        }

        let packed = Tensor::cat(
            vec![total_acc, vis_con_acc, aud_con_acc, anc_acc, sig_acc],
            0,
        )
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let total_sum = packed.first().copied().unwrap_or(0.0);
        let vis_con_sum = packed.get(1).copied().unwrap_or(0.0);
        let aud_con_sum = packed.get(2).copied().unwrap_or(0.0);
        let anc_sum = packed.get(3).copied().unwrap_or(0.0);
        let sig_sum = packed.get(4).copied().unwrap_or(0.0);

        let def_valid = def_m.clone().valid().to_device(&infer_device);
        let anchor_cos =
            eval_definition_anchor_cosine(&def_valid, anchor_glosses, &anchor_targets, dim, &infer_device)?;
        let denom = steps.max(1) as f32;
        let rep = CoAlignEpochReport {
            epoch: epoch + 1,
            train_loss: total_sum / denom,
            vis_con_loss: vis_con_sum / denom,
            aud_con_loss: aud_con_sum / denom,
            anchor_loss: anc_sum / denom,
            sigreg_loss: sig_sum / denom,
            anchor_cos,
            enc_lr: cur_enc_lr,
            text_lr: cur_text_lr,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
        on_epoch(&rep);
        epoch_reports.push(rep);
    }

    let final_anchor_cos = epoch_reports.last().map(|r| r.anchor_cos).unwrap_or(1.0);
    let rolled_back =
        !final_anchor_cos.is_finite() || final_anchor_cos < (1.0 - cfg.max_anchor_drift);
    let epochs_ran = epoch_reports.len();

    if rolled_back {
        Ok((
            orig_def,
            orig_vis,
            orig_aud,
            CoAlignReport {
                epochs_ran,
                final_anchor_cos,
                rolled_back: true,
                epoch_reports,
            },
        ))
    } else {
        Ok((
            def_m.valid().to_device(&infer_device),
            vis_m.valid().to_device(&infer_device),
            aud_m.valid().to_device(&infer_device),
            CoAlignReport {
                epochs_ran,
                final_anchor_cos,
                rolled_back: false,
                epoch_reports,
            },
        ))
    }
}

// ============================================================================
// Milestone 28 — Flickr30k + Google Speech Commands v2 + NegCLIP Co-Alignment
// ============================================================================

/// One compact `u8`-backed Flickr30k image with its 5 human captions (`M28`, `R-068`).
#[derive(Debug, Clone)]
pub struct FlickrImageRecord {
    pub filename: String,
    pub image_path: PathBuf,
    pub rgb_u8: Vec<u8>,
    pub captions: Vec<String>,
}

/// Computes a 64-bit 9x8 horizontal gradient perceptual dHash for fast duplicate/eval-leakage filtering.
pub fn compute_rgb_dhash(frame: &RgbImageFrame) -> u64 {
    let w = (frame.width as usize).max(1);
    let h = (frame.height as usize).max(1);
    let mut grid = [0.0f32; 9 * 8];
    for gy in 0..8usize {
        let sy = ((gy * h) / 8).min(h - 1);
        for gx in 0..9usize {
            let sx = ((gx * w) / 9).min(w - 1);
            let idx = (sy * w + sx) * 3;
            let r = frame.rgb.get(idx).copied().unwrap_or(0) as f32;
            let g = frame.rgb.get(idx + 1).copied().unwrap_or(0) as f32;
            let b = frame.rgb.get(idx + 2).copied().unwrap_or(0) as f32;
            grid[gy * 9 + gx] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }
    let mut hash = 0u64;
    let mut bit = 0u32;
    for gy in 0..8 {
        for gx in 0..8 {
            if grid[gy * 9 + gx] > grid[gy * 9 + gx + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Computes perceptual dHashes for all held-out `coco2017/val2017` images so training corpora
/// (e.g. Visual Genome / CC3M) never leak eval images.
pub fn compute_coco_val_dhashes(coco_val_dir: &Path) -> HashSet<u64> {
    if !coco_val_dir.is_dir() {
        return HashSet::new();
    }
    let mut paths = Vec::new();
    if let Ok(entries) = fs::read_dir(coco_val_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                paths.push(p);
            }
        }
    }
    if paths.is_empty() {
        return HashSet::new();
    }
    let workers = 4usize.min(paths.len()).max(1);
    let chunk_sz = paths.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in paths.chunks(chunk_sz) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for p in chunk {
                    if let Ok(frame) = RgbImageFrame::from_file(p) {
                        local.push(compute_rgb_dhash(&frame));
                    }
                }
                local
            }));
        }
        let mut set = HashSet::with_capacity(paths.len());
        for h in handles {
            if let Ok(local) = h.join() {
                set.extend(local);
            }
        }
        set
    })
}

#[derive(Deserialize)]
struct PermissiveManifestRow {
    image: String,
    #[serde(default)]
    captions: Vec<String>,
    #[serde(default)]
    source: String,
}

/// Permissive-only vision corpus (`D-067`, `M76b`), split by training stage.
#[derive(Debug, Clone, Default)]
pub struct PermissiveVisionCorpus {
    /// Stage 1 breadth data (PD12M photo-like sources, Open Images + Localized Narratives).
    pub stage1: Vec<FlickrImageRecord>,
    /// Stage 2 dense-caption data (DOCCI `train` split) for NegCLIP co-alignment.
    pub stage2: Vec<FlickrImageRecord>,
}

/// Permissive-only vision corpus loader: reads
/// `{dataset_root}/permissive_vision/manifest.jsonl` (`{"image": rel_path, "captions": [...],
/// "source": "pd12m"|"openimages"|"docci"}`) written by `scripts/download_permissive_vision.sh`.
/// Rows with `source == "docci"` form stage 2; all others stage 1. Images are de-duplicated
/// against `COCO val2017` by dHash.
pub struct PermissiveVisionDataset;

impl PermissiveVisionDataset {
    /// Returns an empty corpus when the manifest is absent.
    pub fn load(
        dataset_root: &Path,
        coco_val_hashes: &HashSet<u64>,
    ) -> Result<PermissiveVisionCorpus, WorkspaceError> {
        let dir = dataset_root.join("permissive_vision");
        let manifest = dir.join("manifest.jsonl");
        if !manifest.is_file() {
            return Ok(PermissiveVisionCorpus::default());
        }
        let raw = fs::read_to_string(&manifest).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed reading permissive vision manifest '{}': {e}",
                manifest.display()
            ))
        })?;
        // (is_stage2, filename, path, captions)
        let mut meta: Vec<(bool, String, PathBuf, Vec<String>)> = Vec::new();
        for line in raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let Ok(row) = serde_json::from_str::<PermissiveManifestRow>(line) else {
                continue;
            };
            let captions: Vec<String> = row
                .captions
                .into_iter()
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect();
            let path = dir.join(&row.image);
            if captions.is_empty() || !path.is_file() {
                continue;
            }
            meta.push((
                row.source == "docci",
                format!("{}:{}", row.source, row.image),
                path,
                captions,
            ));
        }
        let mut corpus = PermissiveVisionCorpus::default();
        if meta.is_empty() {
            return Ok(corpus);
        }
        let workers = 4usize.min(meta.len()).max(1);
        let chunk_sz = meta.len().div_ceil(workers);
        let decoded: Vec<(bool, FlickrImageRecord)> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in meta.chunks(chunk_sz) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for (stage2, filename, image_path, captions) in chunk {
                        let Ok(frame) = RgbImageFrame::from_file(image_path) else {
                            continue;
                        };
                        if coco_val_hashes.contains(&compute_rgb_dhash(&frame)) {
                            continue;
                        }
                        local.push((
                            *stage2,
                            FlickrImageRecord {
                                filename: filename.clone(),
                                image_path: image_path.clone(),
                                rgb_u8: rgb_frame_to_u8_hwc(&frame),
                                captions: captions.clone(),
                            },
                        ));
                    }
                    local
                }));
            }
            let mut out = Vec::with_capacity(meta.len());
            for h in handles {
                if let Ok(local) = h.join() {
                    out.extend(local);
                }
            }
            out
        });
        for (stage2, rec) in decoded {
            if stage2 {
                corpus.stage2.push(rec);
            } else {
                corpus.stage1.push(rec);
            }
        }
        Ok(corpus)
    }

    /// Loads strictly DOCCI **train-split-only** records (`source == "docci"` and
    /// `image.starts_with("images/docci/train_")`) from `permissive_vision/manifest.jsonl`,
    /// deduplicating against `coco_val_hashes` by perceptual dHash.
    /// Returns `(records, dhash_excluded_count)`.
    pub fn load_docci_train(
        dataset_root: &Path,
        coco_val_hashes: &HashSet<u64>,
    ) -> Result<(Vec<FlickrImageRecord>, usize), WorkspaceError> {
        let dir = dataset_root.join("permissive_vision");
        let manifest = dir.join("manifest.jsonl");
        if !manifest.is_file() {
            return Ok((Vec::new(), 0));
        }
        let raw = fs::read_to_string(&manifest).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed reading permissive vision manifest '{}': {e}",
                manifest.display()
            ))
        })?;
        let mut meta: Vec<(String, PathBuf, Vec<String>)> = Vec::new();
        for line in raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let Ok(row) = serde_json::from_str::<PermissiveManifestRow>(line) else {
                continue;
            };
            if row.source != "docci" || !row.image.starts_with("images/docci/train_") {
                continue;
            }
            let captions: Vec<String> = row
                .captions
                .into_iter()
                .map(|c| c.trim().to_string())
                .filter(|c| !c.is_empty())
                .collect();
            let path = dir.join(&row.image);
            if captions.is_empty() || !path.is_file() {
                continue;
            }
            meta.push((format!("{}:{}", row.source, row.image), path, captions));
        }
        if meta.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let workers = 4usize.min(meta.len()).max(1);
        let chunk_sz = meta.len().div_ceil(workers);
        let (records, dhash_excluded) = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in meta.chunks(chunk_sz) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    let mut excluded = 0usize;
                    for (filename, image_path, captions) in chunk {
                        let Ok(frame) = RgbImageFrame::from_file(image_path) else {
                            continue;
                        };
                        if coco_val_hashes.contains(&compute_rgb_dhash(&frame)) {
                            excluded += 1;
                            continue;
                        }
                        local.push(FlickrImageRecord {
                            filename: filename.clone(),
                            image_path: image_path.clone(),
                            rgb_u8: rgb_frame_to_u8_hwc(&frame),
                            captions: captions.clone(),
                        });
                    }
                    (local, excluded)
                }));
            }
            let mut out = Vec::with_capacity(meta.len());
            let mut total_excluded = 0usize;
            for h in handles {
                if let Ok((local, exc)) = h.join() {
                    out.extend(local);
                    total_excluded += exc;
                }
            }
            (out, total_excluded)
        });
        Ok((records, dhash_excluded))
    }
}

#[derive(Deserialize)]
struct VgImageEntry {
    id: u64,
    #[serde(default)]
    regions: Vec<VgRegionEntry>,
}

#[derive(Deserialize)]
struct VgRegionEntry {
    phrase: String,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

fn crop_rgb_frame(
    frame: &RgbImageFrame,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) -> Option<RgbImageFrame> {
    if w < 48 || h < 48 {
        return None;
    }
    let fw = frame.width as usize;
    let fh = frame.height as usize;
    let x0 = x.max(0) as usize;
    let y0 = y.max(0) as usize;
    let x1 = ((x + w) as usize).min(fw);
    let y1 = ((y + h) as usize).min(fh);
    if x1 <= x0 + 32 || y1 <= y0 + 32 {
        return None;
    }
    let cw = x1 - x0;
    let ch = y1 - y0;
    let mut rgb = Vec::with_capacity(cw * ch * 3);
    for row in y0..y1 {
        let start = (row * fw + x0) * 3;
        let end = (row * fw + x1) * 3;
        rgb.extend_from_slice(&frame.rgb[start..end]);
    }
    Some(RgbImageFrame {
        width: cw as u32,
        height: ch as u32,
        rgb,
    })
}

/// Visual Genome (`region_descriptions.json` + `VG_100K*`) loader with COCO `val2017` deduplication
/// and compositional region crops.
pub struct VisualGenomeDataset;

impl VisualGenomeDataset {
    fn ensure_unpacked(vg_dir: &Path) -> Result<(), WorkspaceError> {
        let json_path = vg_dir.join("region_descriptions.json");
        let json_zip = vg_dir.join("region_descriptions.json.zip");
        if !json_path.is_file() && json_zip.is_file() {
            let status = std::process::Command::new("unzip")
                .args(["-o", "-q"])
                .arg(&json_zip)
                .arg("-d")
                .arg(vg_dir)
                .status()
                .map_err(|e| WorkspaceError::Store(format!("unzip VG regions failed: {e}")))?;
            if !status.success() {
                return Err(WorkspaceError::Store("unzip VG regions failed".to_string()));
            }
        }
        let img1_dir = vg_dir.join("VG_100K");
        let img1_zip = vg_dir.join("images.zip");
        if !img1_dir.is_dir() && img1_zip.is_file() {
            let status = std::process::Command::new("unzip")
                .args(["-o", "-q"])
                .arg(&img1_zip)
                .arg("-d")
                .arg(vg_dir)
                .status()
                .map_err(|e| WorkspaceError::Store(format!("unzip VG images.zip failed: {e}")))?;
            if !status.success() {
                return Err(WorkspaceError::Store("unzip VG images.zip failed".to_string()));
            }
        }
        let img2_dir = vg_dir.join("VG_100K_2");
        let img2_zip = vg_dir.join("images2.zip");
        if !img2_dir.is_dir() && img2_zip.is_file() {
            let status = std::process::Command::new("unzip")
                .args(["-o", "-q"])
                .arg(&img2_zip)
                .arg("-d")
                .arg(vg_dir)
                .status()
                .map_err(|e| WorkspaceError::Store(format!("unzip VG images2.zip failed: {e}")))?;
            if !status.success() {
                return Err(WorkspaceError::Store("unzip VG images2.zip failed".to_string()));
            }
        }
        Ok(())
    }

    pub fn load(
        dataset_root: &Path,
        max_records: usize,
        max_regions_per_image: usize,
        coco_val_hashes: &HashSet<u64>,
    ) -> Result<Vec<FlickrImageRecord>, WorkspaceError> {
        if max_records == 0 {
            return Ok(Vec::new());
        }
        let vg_dir = dataset_root.join("visual_genome");
        if !vg_dir.is_dir() {
            return Ok(Vec::new());
        }
        Self::ensure_unpacked(&vg_dir)?;
        let json_path = vg_dir.join("region_descriptions.json");
        if !json_path.is_file() {
            return Ok(Vec::new());
        }
        let file = fs::File::open(&json_path)
            .map_err(|e| WorkspaceError::Store(format!("open VG json failed: {e}")))?;
        let reader = std::io::BufReader::new(file);
        let entries: Vec<VgImageEntry> = serde_json::from_reader(reader)
            .map_err(|e| WorkspaceError::Store(format!("parse VG json failed: {e}")))?;

        let img1_dir = vg_dir.join("VG_100K");
        let img2_dir = vg_dir.join("VG_100K_2");

        let mut meta: Vec<(u64, PathBuf, Vec<VgRegionEntry>)> = Vec::new();
        let mut approx_records = 0usize;
        for entry in entries {
            if approx_records >= max_records {
                break;
            }
            if entry.regions.is_empty() {
                continue;
            }
            let fname = format!("{}.jpg", entry.id);
            let p1 = img1_dir.join(&fname);
            let p2 = img2_dir.join(&fname);
            let img_path = if p1.is_file() {
                p1
            } else if p2.is_file() {
                p2
            } else {
                continue;
            };
            approx_records += 1 + entry.regions.len().min(max_regions_per_image);
            meta.push((entry.id, img_path, entry.regions));
        }
        if meta.is_empty() {
            return Ok(Vec::new());
        }

        let workers = 4usize.min(meta.len()).max(1);
        let chunk_sz = meta.len().div_ceil(workers);
        let mut records = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in meta.chunks(chunk_sz) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len() * (1 + max_regions_per_image));
                    for (id, img_path, regions) in chunk {
                        let Ok(frame) = RgbImageFrame::from_file(img_path) else {
                            continue;
                        };
                        if coco_val_hashes.contains(&compute_rgb_dhash(&frame)) {
                            continue;
                        }
                        let mut whole_caps: Vec<String> = Vec::new();
                        let mut seen = HashSet::new();
                        let mut added_regions = 0usize;
                        for r in regions {
                            let phrase = r.phrase.trim();
                            if phrase.len() < 4 {
                                continue;
                            }
                            if whole_caps.len() < 3 && seen.insert(phrase.to_ascii_lowercase()) {
                                whole_caps.push(phrase.to_string());
                            }
                            if added_regions < max_regions_per_image {
                                if let Some(crop) = crop_rgb_frame(&frame, r.x, r.y, r.width, r.height) {
                                    local.push(FlickrImageRecord {
                                        filename: format!("vg:{id}:reg{added_regions}"),
                                        image_path: img_path.clone(),
                                        rgb_u8: rgb_frame_to_u8_hwc(&crop),
                                        captions: vec![phrase.to_string()],
                                    });
                                    added_regions += 1;
                                }
                            }
                        }
                        if !whole_caps.is_empty() {
                            local.push(FlickrImageRecord {
                                filename: format!("vg:{id}:full"),
                                image_path: img_path.clone(),
                                rgb_u8: rgb_frame_to_u8_hwc(&frame),
                                captions: whole_caps,
                            });
                        }
                    }
                    local
                }));
            }
            let mut out = Vec::new();
            for h in handles {
                if let Ok(local) = h.join() {
                    out.extend(local);
                }
            }
            out
        });
        records.truncate(max_records);
        Ok(records)
    }
}

/// Compact `u8`-backed vision-text sample for [`train_vision_encoder_u8`].
#[derive(Debug, Clone)]
pub struct VisionTextPairU8 {
    pub rgb_u8: Vec<u8>,
    pub text_embs: Vec<Vec<f32>>,
}

/// One decoded Google Speech Commands v2 clip (`M28`, `R-069`).
#[derive(Debug, Clone)]
pub struct SpeechCommandRecord {
    pub rel_path: String,
    pub target: usize,
    pub label: String,
    pub mel_40x64: Vec<f32>,
}

/// Parsed Google Speech Commands v2 dataset (`35` spoken words) with strict official
/// `testing_list.txt` and `validation_list.txt` isolation.
#[derive(Debug, Clone)]
pub struct SpeechCommandsDataset {
    pub train: Vec<SpeechCommandRecord>,
    pub test: Vec<SpeechCommandRecord>,
    pub categories: Vec<String>,
}

fn load_split_list_set(path: &Path) -> HashSet<String> {
    fs::read_to_string(path)
        .map(|raw| {
            raw.lines()
                .map(|l| l.trim().replace('\\', "/"))
                .filter(|l| !l.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

impl SpeechCommandsDataset {
    /// Loads Google Speech Commands v2 (`{dataset_root}/speech_commands_v2`) across 35 spoken
    /// words using up to 4 CPU workers. Official `testing_list.txt` clips enter `test`; both
    /// `testing_list.txt` and `validation_list.txt` are strictly excluded from `train`.
    pub fn load(
        dataset_root: &Path,
        max_train_per_class: usize,
        max_test_per_class: usize,
    ) -> Result<Self, WorkspaceError> {
        Self::load_sc_dir(&dataset_root.join("speech_commands_v2"), max_train_per_class, max_test_per_class)
    }

    /// Loads training and internal validation splits strictly from
    /// `{train_root}/speech_commands_v2`. Always excludes `testing_list.txt` entries.
    ///
    /// If any file listed in `validation_list.txt` exists on disk under `sc_dir`, uses the
    /// official `validation_list.txt` split for `test` (validation). Otherwise (as materialized
    /// by `cargo xtask fetch-speech-commands`), partitions deterministically by speaker ID (the
    /// prefix before `_nohash_`, using `stable_hash(speaker_id) % 10 == 0` for val) so train
    /// and validation remain 100% speaker-disjoint without touching `data/eval/`.
    pub fn load_train_val(
        train_root: &Path,
        max_train_per_class: usize,
        max_val_per_class: usize,
    ) -> Result<Self, WorkspaceError> {
        let sc_dir = train_root.join("speech_commands_v2");
        if !sc_dir.is_dir() {
            return Err(WorkspaceError::Store(format!(
                "missing Speech Commands v2 directory '{}'",
                sc_dir.display()
            )));
        }
        let test_set = load_split_list_set(&sc_dir.join("testing_list.txt"));
        let val_set = load_split_list_set(&sc_dir.join("validation_list.txt"));
        let has_val_files = val_set.iter().any(|rel| sc_dir.join(rel).is_file());

        let mut categories: Vec<String> = Vec::new();
        let entries = fs::read_dir(&sc_dir).map_err(|e| {
            WorkspaceError::Store(format!("failed reading '{}': {e}", sc_dir.display()))
        })?;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if !name.starts_with('_') && !name.starts_with('.') {
                    categories.push(name.to_string());
                }
            }
        }
        categories.sort();
        if categories.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "Speech Commands v2 found 0 class directories".to_string(),
            ));
        }

        let mut train_jobs: Vec<(String, PathBuf, usize, String)> = Vec::new();
        let mut val_jobs: Vec<(String, PathBuf, usize, String)> = Vec::new();

        for (cls_idx, label) in categories.iter().enumerate() {
            let cls_dir = sc_dir.join(label);
            let Ok(files) = fs::read_dir(&cls_dir) else {
                continue;
            };
            let mut wav_names: Vec<String> = files
                .flatten()
                .filter_map(|e| {
                    let n = e.file_name().to_str()?.to_string();
                    (n.ends_with(".wav") && !n.starts_with("._")).then_some(n)
                })
                .collect();
            wav_names.sort();

            let mut tr_taken = 0usize;
            let mut va_taken = 0usize;
            for fname in wav_names {
                let rel = format!("{label}/{fname}");
                if test_set.contains(&rel) {
                    continue;
                }
                let is_val = if has_val_files {
                    val_set.contains(&rel)
                } else {
                    let speaker_id = fname.split("_nohash_").next().unwrap_or(&fname);
                    neuroaxis_core::stable_hash(speaker_id.as_bytes()).is_multiple_of(10)
                };
                let full = cls_dir.join(&fname);
                if is_val {
                    if va_taken < max_val_per_class {
                        val_jobs.push((rel, full, cls_idx, label.clone()));
                        va_taken += 1;
                    }
                } else if tr_taken < max_train_per_class {
                    train_jobs.push((rel, full, cls_idx, label.clone()));
                    tr_taken += 1;
                }
            }
        }

        let decode_jobs =
            |jobs: Vec<(String, PathBuf, usize, String)>| -> Vec<SpeechCommandRecord> {
                if jobs.is_empty() {
                    return Vec::new();
                }
                let workers = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(8)
                    .min(jobs.len())
                    .max(1);
                let chunk_sz = jobs.len().div_ceil(workers);
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for chunk in jobs.chunks(chunk_sz) {
                        handles.push(scope.spawn(move || {
                            let mut local = Vec::with_capacity(chunk.len());
                            for (rel_path, path, target, label) in chunk {
                                if let Ok((samples, sr)) = read_wav_mono(path) {
                                    let mel_40x64 = waveform_to_log_mel_40x64(&samples, sr);
                                    local.push(SpeechCommandRecord {
                                        rel_path: rel_path.clone(),
                                        target: *target,
                                        label: label.clone(),
                                        mel_40x64,
                                    });
                                }
                            }
                            local
                        }));
                    }
                    let mut out = Vec::with_capacity(jobs.len());
                    for h in handles {
                        if let Ok(local) = h.join() {
                            out.extend(local);
                        }
                    }
                    out
                })
            };

        let train = decode_jobs(train_jobs);
        let test = decode_jobs(val_jobs);
        if max_val_per_class > 0 && test.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "Speech Commands v2 produced empty internal validation split".to_string(),
            ));
        }
        Ok(Self {
            train,
            test,
            categories,
        })
    }

    /// Loads strictly the official `testing_list.txt` held-out split directly from `sc_dir`
    /// (`M65b`, zero dependency on train WAVs).
    pub fn load_eval_only_dir(
        sc_dir: &Path,
        max_test_per_class: usize,
    ) -> Result<Self, WorkspaceError> {
        Self::load_sc_dir(sc_dir, 0, max_test_per_class)
    }

    fn load_sc_dir(
        sc_dir: &Path,
        max_train_per_class: usize,
        max_test_per_class: usize,
    ) -> Result<Self, WorkspaceError> {
        if !sc_dir.is_dir() {
            return Err(WorkspaceError::Store(format!(
                "missing Speech Commands v2 directory '{}'",
                sc_dir.display()
            )));
        }
        let test_set = load_split_list_set(&sc_dir.join("testing_list.txt"));
        let val_set = load_split_list_set(&sc_dir.join("validation_list.txt"));

        let mut categories: Vec<String> = Vec::new();
        let entries = fs::read_dir(sc_dir).map_err(|e| {
            WorkspaceError::Store(format!("failed reading '{}': {e}", sc_dir.display()))
        })?;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if !name.starts_with('_') && !name.starts_with('.') {
                    categories.push(name.to_string());
                }
            }
        }
        categories.sort();
        if categories.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "Speech Commands v2 found 0 class directories".to_string(),
            ));
        }

        let mut train_jobs: Vec<(String, PathBuf, usize, String)> = Vec::new();
        let mut test_jobs: Vec<(String, PathBuf, usize, String)> = Vec::new();

        for (cls_idx, label) in categories.iter().enumerate() {
            let cls_dir = sc_dir.join(label);
            let Ok(files) = fs::read_dir(&cls_dir) else {
                continue;
            };
            let mut wav_names: Vec<String> = files
                .flatten()
                .filter_map(|e| {
                    let n = e.file_name().to_str()?.to_string();
                    (n.ends_with(".wav") && !n.starts_with("._")).then_some(n)
                })
                .collect();
            wav_names.sort();

            let mut tr_taken = 0usize;
            let mut te_taken = 0usize;
            for fname in wav_names {
                let rel = format!("{label}/{fname}");
                let full = cls_dir.join(&fname);
                if test_set.contains(&rel) {
                    if te_taken < max_test_per_class {
                        test_jobs.push((rel, full, cls_idx, label.clone()));
                        te_taken += 1;
                    }
                } else if !val_set.contains(&rel) && tr_taken < max_train_per_class {
                    train_jobs.push((rel, full, cls_idx, label.clone()));
                    tr_taken += 1;
                }
            }
        }

        let decode_jobs =
            |jobs: Vec<(String, PathBuf, usize, String)>| -> Vec<SpeechCommandRecord> {
                if jobs.is_empty() {
                    return Vec::new();
                }
                let workers = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(8)
                    .min(jobs.len())
                    .max(1);
                let chunk_sz = jobs.len().div_ceil(workers);
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for chunk in jobs.chunks(chunk_sz) {
                        handles.push(scope.spawn(move || {
                            let mut local = Vec::with_capacity(chunk.len());
                            for (rel_path, path, target, label) in chunk {
                                if let Ok((samples, sr)) = read_wav_mono(path) {
                                    let mel_40x64 = waveform_to_log_mel_40x64(&samples, sr);
                                    local.push(SpeechCommandRecord {
                                        rel_path: rel_path.clone(),
                                        target: *target,
                                        label: label.clone(),
                                        mel_40x64,
                                    });
                                }
                            }
                            local
                        }));
                    }
                    let mut out = Vec::with_capacity(jobs.len());
                    for h in handles {
                        if let Ok(local) = h.join() {
                            out.extend(local);
                        }
                    }
                    out
                })
            };

        let train = decode_jobs(train_jobs);
        let test = decode_jobs(test_jobs);
        if max_test_per_class > 0 && test.is_empty() {
            return Err(WorkspaceError::InvalidConfig(
                "Speech Commands v2 produced empty official test split".to_string(),
            ));
        }
        Ok(Self {
            train,
            test,
            categories,
        })
    }
}

/// Evaluates [`NeuralVisionEncoder`] on compact `u8` samples without holding all `f32` CHWs in RAM.
fn evaluate_vision_only_u8(
    model: &NeuralVisionEncoder,
    samples: &[VisionTextPairU8],
    device: &Device,
) -> Result<(f32, f32, f32, f32), WorkspaceError> {
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let valid = model.clone().valid().to_device(&infer_device);
    let mut img_embs = Vec::with_capacity(samples.len() * dim);
    let mut txt_embs = Vec::with_capacity(samples.len() * dim);
    for chunk in samples.chunks(128) {
        let mut img_flat = Vec::with_capacity(chunk.len() * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
        for s in chunk {
            rgb_u8_hwc_to_chw_into(&s.rgb_u8, &mut img_flat);
            if let Some(first_txt) = s.text_embs.first() {
                txt_embs.extend_from_slice(first_txt);
            } else {
                txt_embs.extend(std::iter::repeat_n(0.0f32, dim));
            }
        }
        let batch_emb = valid.encode_chw_batch(&img_flat, chunk.len(), &infer_device)?;
        img_embs.extend_from_slice(&batch_emb);
    }
    Ok(retrieval_recalls_and_cos(&img_embs, &txt_embs, dim))
}

/// Trains [`NeuralVisionEncoder`] on compact `u8` Flickr30k image-caption pairs (zero COCO images!)
/// using symmetric InfoNCE, direct alignment, `U-JEPA` predictive alignment, and correlated SIGReg.
pub fn train_vision_encoder_u8(
    model: NeuralVisionEncoder,
    train_samples: &[VisionTextPairU8],
    val_samples: &[VisionTextPairU8],
    cfg: &EncoderTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&EncoderEpochReport),
) -> Result<(NeuralVisionEncoder, Vec<EncoderEpochReport>), WorkspaceError> {
    if train_samples.len() < 2 || val_samples.is_empty() || cfg.epochs == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "train_vision_encoder_u8 requires >=2 train samples, >=1 val sample, and epochs > 0"
                .to_string(),
        ));
    }
    let dim = model.dim();
    let train_device = device.clone().autodiff();
    let mut model = model.valid().to_device(&train_device).train();
    let mut opt = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay.max(3e-4))
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let ce = CrossEntropyLossConfig::new().init(&train_device);

    let mut order: Vec<usize> = (0..train_samples.len()).collect();
    let mut rng = cfg.seed ^ 0x9e37_79b9_2828_5678u64;
    let mut step_counter = 0u64;
    let mut reports = Vec::with_capacity(cfg.epochs);
    let scale_target = (dim as f32).sqrt();
    let img_stride = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
    let mut best_val_r1 = -1.0f32;
    let mut best_model: Option<NeuralVisionEncoder> = None;

    for epoch in 0..cfg.epochs {
        let start = Instant::now();
        let lr = if cfg.epochs > 4 && epoch < 2 {
            cfg.min_lr + (cfg.max_lr - cfg.min_lr) * ((epoch + 1) as f64 / 2.0)
        } else {
            let decay_epochs = cfg.epochs.saturating_sub(2).max(1);
            let prog = if decay_epochs <= 1 {
                1.0
            } else {
                (epoch.saturating_sub(2) as f64) / ((decay_epochs - 1) as f64)
            };
            cfg.min_lr
                + 0.5 * (cfg.max_lr - cfg.min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
        };
        shuffle_indices(&mut order, &mut rng);

        let mut loss_acc = Tensor::<1>::zeros([1], &train_device);
        let mut con_acc = Tensor::<1>::zeros([1], &train_device);
        let mut pred_acc = Tensor::<1>::zeros([1], &train_device);
        let mut sig_acc = Tensor::<1>::zeros([1], &train_device);
        let mut steps = 0usize;

        for batch in order.chunks(cfg.batch_size.max(2)) {
            if batch.len() < 2 {
                continue;
            }
            let b = batch.len();
            let mut img_flat = Vec::with_capacity(b * img_stride);
            let mut txt_flat = Vec::with_capacity(b * dim);
            for &idx in batch {
                let sample = &train_samples[idx];
                rgb_u8_hwc_to_chw_into(&sample.rgb_u8, &mut img_flat);
                let cap_idx = (next_u64(&mut rng) as usize) % sample.text_embs.len().max(1);
                if let Some(emb) = sample.text_embs.get(cap_idx) {
                    txt_flat.extend_from_slice(emb);
                } else {
                    txt_flat.extend(std::iter::repeat_n(0.0f32, dim));
                }
            }
            augment_vision_batch(&mut img_flat, b, &mut rng);

            let imgs_t = Tensor::<4>::from_data(
                TensorData::new(img_flat, [b, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
                &train_device,
            );
            let txt_t = Tensor::<2>::from_data(TensorData::new(txt_flat, [b, dim]), &train_device);
            let (z_vis, raw_z, pred_txt) = model.forward_all(imgs_t);

            let logits = z_vis.clone().matmul(txt_t.clone().transpose()) * cfg.temperature_inv;
            let labels = Tensor::<1, Int>::arange(0..(b as i64), &train_device);
            let loss_con = (ce.forward(logits.clone(), labels.clone())
                + ce.forward(logits.transpose(), labels))
                * 0.5;
            let loss_direct = (z_vis * txt_t.clone())
                .sum_dim(1)
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .mean();
            let loss_pred = (pred_txt * txt_t.clone())
                .sum_dim(1)
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .mean();
            let loss_sig = compute_correlated_sigreg_loss(
                raw_z,
                txt_t.mul_scalar(scale_target),
                cfg.target_rho,
                cfg.sigreg_slices,
                9100u64.wrapping_add(step_counter.wrapping_mul(131)),
            );
            let total = loss_con.clone()
                + loss_direct * 0.35
                + loss_pred.clone() * cfg.lambda_pred_align
                + loss_sig.clone() * cfg.lambda_corr_sigreg;

            loss_acc = loss_acc + total.clone().detach();
            con_acc = con_acc + loss_con.detach();
            pred_acc = pred_acc + loss_pred.detach();
            sig_acc = sig_acc + loss_sig.detach();
            steps += 1;
            step_counter += 1;

            let grads = total.backward();
            let gp = GradientsParams::from_grads(grads, &model);
            model = opt.step(lr, model, gp);
        }

        let packed = Tensor::cat(vec![loss_acc, con_acc, pred_acc, sig_acc], 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let eval = evaluate_vision_only_u8(&model, val_samples, device)?;
        let val_score = eval.0 + 0.15 * eval.1;
        if val_score >= best_val_r1 {
            best_val_r1 = val_score;
            best_model = Some(model.clone());
        }
        let denom = steps.max(1) as f32;
        let rep = EncoderEpochReport {
            epoch: epoch + 1,
            train_loss: packed.first().copied().unwrap_or(0.0) / denom,
            train_contrastive: packed.get(1).copied().unwrap_or(0.0) / denom,
            train_pred_align: packed.get(2).copied().unwrap_or(0.0) / denom,
            train_sigreg: packed.get(3).copied().unwrap_or(0.0) / denom,
            val_metric_top1: eval.0,
            val_mean_pos_cos: eval.3,
            learning_rate: lr,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
        on_epoch(&rep);
        reports.push(rep);
    }

    let final_model = best_model.unwrap_or(model);
    Ok((
        final_model.valid().to_device(&device.clone().without_autodiff()),
        reports,
    ))
}

/// Evaluates [`NeuralAudioEncoder`] on a subset of classes `class_offset..class_offset+num_subset`.
pub fn evaluate_audio_subset(
    model: &NeuralAudioEncoder,
    clips: &[AudioClassSample],
    subset_class_embs: &[Vec<f32>],
    class_offset: usize,
    device: &Device,
) -> Result<(f32, f32, f32), WorkspaceError> {
    if clips.is_empty() || subset_class_embs.is_empty() {
        return Ok((0.0, 0.0, 0.0));
    }
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let valid = model.clone().valid().to_device(&infer_device);
    let mut mel_flat = Vec::with_capacity(clips.len() * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES);
    for c in clips {
        mel_flat.extend_from_slice(&c.mel_40x64);
    }
    let mut embs = Vec::with_capacity(clips.len() * dim);
    let mel_stride = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
    for chunk in clips.chunks(128) {
        let mut sub_flat = Vec::with_capacity(chunk.len() * mel_stride);
        for c in chunk {
            sub_flat.extend_from_slice(&c.mel_40x64);
        }
        let z = valid.encode_mel_batch(&sub_flat, chunk.len(), &infer_device)?;
        embs.extend_from_slice(&z);
    }
    let _ = mel_flat;
    let mut top1 = 0usize;
    let mut top5 = 0usize;
    let mut cos_sum = 0.0f32;
    let mut total = 0usize;
    for (i, clip) in clips.iter().enumerate() {
        let local_cls = clip.class_idx.saturating_sub(class_offset);
        if local_cls >= subset_class_embs.len() {
            continue;
        }
        let z = &embs[i * dim..(i + 1) * dim];
        let tgt = cosine_similarity(z, &subset_class_embs[local_cls]);
        let higher = subset_class_embs
            .iter()
            .filter(|ce| cosine_similarity(z, ce) > tgt + 1e-6)
            .count();
        if higher == 0 {
            top1 += 1;
        }
        if higher < 5 {
            top5 += 1;
        }
        cos_sum += tgt;
        total += 1;
    }
    let n = total.max(1) as f32;
    Ok((top1 as f32 / n, top5 as f32 / n, cos_sum / n))
}

/// Trains a single unified [`NeuralAudioEncoder`] jointly on ESC-50 (Folds 1–4, 50 classes) and
/// Google Speech Commands v2 (`train`, 35 spoken words -> 85 total classes) using intra-domain
/// Mixup + label smoothing, domain-separated sharp cosine CE, warmup + cosine LR, and best-val
/// checkpoint retention (`M50`).
#[allow(clippy::too_many_arguments)]
pub fn train_audio_encoder_joint(
    model: NeuralAudioEncoder,
    esc_train: &[AudioClassSample],
    speech_train: &[AudioClassSample],
    val_esc: &[AudioClassSample],
    val_speech: &[AudioClassSample],
    all_class_text_embs: &[Vec<f32>],
    esc_num_classes: usize,
    cfg: &EncoderTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&EncoderEpochReport),
) -> Result<(NeuralAudioEncoder, Vec<EncoderEpochReport>), WorkspaceError> {
    if esc_train.len() < 2
        || speech_train.len() < 2
        || all_class_text_embs.len() <= esc_num_classes
        || cfg.epochs == 0
    {
        return Err(WorkspaceError::InvalidConfig(
            "train_audio_encoder_joint requires non-empty ESC-50 + Speech Commands splits".to_string(),
        ));
    }
    let dim = model.dim();
    let num_classes = all_class_text_embs.len();
    let sp_num_classes = num_classes - esc_num_classes;
    let train_device = device.clone().autodiff();
    let mut model = model.valid().to_device(&train_device).train();
    let mut opt = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay.max(5e-4))
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());

    let mut esc_c_flat = Vec::with_capacity(esc_num_classes * dim);
    for emb in &all_class_text_embs[..esc_num_classes] {
        esc_c_flat.extend_from_slice(emb);
    }
    let esc_class_matrix_t =
        Tensor::<2>::from_data(TensorData::new(esc_c_flat, [esc_num_classes, dim]), &train_device)
            .transpose();

    let mut sp_c_flat = Vec::with_capacity(sp_num_classes * dim);
    for emb in &all_class_text_embs[esc_num_classes..] {
        sp_c_flat.extend_from_slice(emb);
    }
    let sp_class_matrix_t =
        Tensor::<2>::from_data(TensorData::new(sp_c_flat, [sp_num_classes, dim]), &train_device)
            .transpose();

    let mut esc_order: Vec<usize> = (0..esc_train.len()).collect();
    let mut sp_order: Vec<usize> = (0..speech_train.len()).collect();
    let mut rng = 0x55aa_5050_7711_9900u64;
    let mut step_counter = 0u64;
    let mut reports = Vec::with_capacity(cfg.epochs);
    let scale_target = (dim as f32).sqrt();
    let mel_stride = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;

    let bs = cfg.batch_size.max(8);
    let esc_b = (bs / 4).max(2);
    let sp_b = (bs - esc_b).max(2);
    let b = esc_b + sp_b;
    let steps_per_epoch = (speech_train.len() / sp_b)
        .max(esc_train.len() / esc_b)
        .clamp(1, 180);
    let tau = cfg.temperature_inv.max(30.0);
    let smooth_eps = 0.05_f32;

    let mut best_score = -1.0_f32;
    let mut best_model: Option<NeuralAudioEncoder> = None;
    let mut esc_cursor = 0usize;
    let mut sp_cursor = 0usize;
    shuffle_indices(&mut esc_order, &mut rng);
    shuffle_indices(&mut sp_order, &mut rng);

    for epoch in 0..cfg.epochs {
        let start = Instant::now();
        let lr = if cfg.epochs > 4 && epoch < 2 {
            cfg.min_lr + (cfg.max_lr - cfg.min_lr) * ((epoch + 1) as f64 / 2.0)
        } else {
            let decay_epochs = cfg.epochs.saturating_sub(2).max(1);
            let prog = if decay_epochs <= 1 {
                1.0
            } else {
                (epoch.saturating_sub(2) as f64) / ((decay_epochs - 1) as f64)
            };
            cfg.min_lr
                + 0.5 * (cfg.max_lr - cfg.min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
        };
        let mut loss_acc = Tensor::<1>::zeros([1], &train_device);
        let mut con_acc = Tensor::<1>::zeros([1], &train_device);
        let mut pred_acc = Tensor::<1>::zeros([1], &train_device);
        let mut sig_acc = Tensor::<1>::zeros([1], &train_device);

        for _step in 0..steps_per_epoch {
            let mut mel_flat = Vec::with_capacity(b * mel_stride);
            let mut txt_flat = Vec::with_capacity(b * dim);
            let mut y_esc_soft = vec![smooth_eps / (esc_num_classes as f32); esc_b * esc_num_classes];
            let mut y_sp_soft = vec![smooth_eps / (sp_num_classes as f32); sp_b * sp_num_classes];

            // 1. ESC-50 slice with intra-domain Mixup (p=0.55)
            for j in 0..esc_b {
                if esc_cursor >= esc_order.len() {
                    shuffle_indices(&mut esc_order, &mut rng);
                    esc_cursor = 0;
                }
                let e_idx = esc_order[esc_cursor];
                esc_cursor += 1;
                let rec = &esc_train[e_idx];
                let cls1 = rec.class_idx.min(esc_num_classes - 1);
                if rand_f32(&mut rng) < 0.55 {
                    let p_idx = esc_order[(next_u64(&mut rng) as usize) % esc_order.len()];
                    let prec = &esc_train[p_idx];
                    let cls2 = prec.class_idx.min(esc_num_classes - 1);
                    let lam = 0.60 + 0.40 * rand_f32(&mut rng);
                    let inv_lam = 1.0 - lam;
                    for (&a, &b_v) in rec.mel_40x64.iter().zip(prec.mel_40x64.iter()) {
                        mel_flat.push(lam * a + inv_lam * b_v);
                    }
                    let blended: Vec<f32> = all_class_text_embs[cls1]
                        .iter()
                        .zip(all_class_text_embs[cls2].iter())
                        .map(|(&a, &b_v)| lam * a + inv_lam * b_v)
                        .collect();
                    txt_flat.extend_from_slice(&l2_normalize(&blended));
                    y_esc_soft[j * esc_num_classes + cls1] += (1.0 - smooth_eps) * lam;
                    y_esc_soft[j * esc_num_classes + cls2] += (1.0 - smooth_eps) * inv_lam;
                } else {
                    mel_flat.extend_from_slice(&rec.mel_40x64);
                    txt_flat.extend_from_slice(&all_class_text_embs[cls1]);
                    y_esc_soft[j * esc_num_classes + cls1] += 1.0 - smooth_eps;
                }
            }

            // 2. Speech Commands v2 slice with intra-domain Mixup (p=0.45)
            for j in 0..sp_b {
                if sp_cursor >= sp_order.len() {
                    shuffle_indices(&mut sp_order, &mut rng);
                    sp_cursor = 0;
                }
                let s_idx = sp_order[sp_cursor];
                sp_cursor += 1;
                let rec = &speech_train[s_idx];
                let global_cls1 = rec.class_idx.min(num_classes - 1);
                let local_cls1 = global_cls1.saturating_sub(esc_num_classes).min(sp_num_classes - 1);
                if rand_f32(&mut rng) < 0.45 {
                    let p_idx = sp_order[(next_u64(&mut rng) as usize) % sp_order.len()];
                    let prec = &speech_train[p_idx];
                    let global_cls2 = prec.class_idx.min(num_classes - 1);
                    let local_cls2 = global_cls2.saturating_sub(esc_num_classes).min(sp_num_classes - 1);
                    let lam = 0.65 + 0.35 * rand_f32(&mut rng);
                    let inv_lam = 1.0 - lam;
                    for (&a, &b_v) in rec.mel_40x64.iter().zip(prec.mel_40x64.iter()) {
                        mel_flat.push(lam * a + inv_lam * b_v);
                    }
                    let blended: Vec<f32> = all_class_text_embs[global_cls1]
                        .iter()
                        .zip(all_class_text_embs[global_cls2].iter())
                        .map(|(&a, &b_v)| lam * a + inv_lam * b_v)
                        .collect();
                    txt_flat.extend_from_slice(&l2_normalize(&blended));
                    y_sp_soft[j * sp_num_classes + local_cls1] += (1.0 - smooth_eps) * lam;
                    y_sp_soft[j * sp_num_classes + local_cls2] += (1.0 - smooth_eps) * inv_lam;
                } else {
                    mel_flat.extend_from_slice(&rec.mel_40x64);
                    txt_flat.extend_from_slice(&all_class_text_embs[global_cls1]);
                    y_sp_soft[j * sp_num_classes + local_cls1] += 1.0 - smooth_eps;
                }
            }

            augment_audio_batch_strong(&mut mel_flat, b, &mut rng);

            let mel_t = Tensor::<4>::from_data(
                TensorData::new(mel_flat, [b, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                &train_device,
            );
            let txt_t = Tensor::<2>::from_data(TensorData::new(txt_flat, [b, dim]), &train_device);
            let y_esc_t = Tensor::<2>::from_data(
                TensorData::new(y_esc_soft, [esc_b, esc_num_classes]),
                &train_device,
            );
            let y_sp_t = Tensor::<2>::from_data(
                TensorData::new(y_sp_soft, [sp_b, sp_num_classes]),
                &train_device,
            );

            let (z_aud, raw_z, pred_txt) = model.forward_all(mel_t);
            let z_esc = z_aud.clone().slice([0..esc_b, 0..dim]);
            let z_sp = z_aud.clone().slice([esc_b..b, 0..dim]);

            let logits_esc = z_esc.matmul(esc_class_matrix_t.clone()) * tau;
            let loss_ce_esc = (y_esc_t * activation::log_softmax(logits_esc, 1))
                .sum_dim(1)
                .mul_scalar(-1.0)
                .mean();

            let logits_sp = z_sp.matmul(sp_class_matrix_t.clone()) * tau;
            let loss_ce_sp = (y_sp_t * activation::log_softmax(logits_sp, 1))
                .sum_dim(1)
                .mul_scalar(-1.0)
                .mean();

            let loss_ce = (loss_ce_esc + loss_ce_sp) * 0.5;
            let loss_direct = (z_aud * txt_t.clone())
                .sum_dim(1)
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .mean();
            let loss_pred = (pred_txt * txt_t.clone())
                .sum_dim(1)
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .mean();
            let loss_sig = compute_correlated_sigreg_loss(
                raw_z,
                txt_t.mul_scalar(scale_target),
                cfg.target_rho,
                cfg.sigreg_slices,
                8300u64.wrapping_add(step_counter.wrapping_mul(131)),
            );
            let total = loss_ce.clone()
                + loss_direct * 0.30
                + loss_pred.clone() * cfg.lambda_pred_align
                + loss_sig.clone() * cfg.lambda_corr_sigreg;

            loss_acc = loss_acc + total.clone().detach();
            con_acc = con_acc + loss_ce.detach();
            pred_acc = pred_acc + loss_pred.detach();
            sig_acc = sig_acc + loss_sig.detach();
            step_counter += 1;

            let grads = total.backward();
            let gp = GradientsParams::from_grads(grads, &model);
            model = opt.step(lr, model, gp);
        }

        let packed = Tensor::cat(vec![loss_acc, con_acc, pred_acc, sig_acc], 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let (esc_top1, _, esc_cos) = evaluate_audio_subset(
            &model,
            val_esc,
            &all_class_text_embs[..esc_num_classes],
            0,
            device,
        )?;
        let (sp_top1, _, sp_cos) = evaluate_audio_subset(
            &model,
            val_speech,
            &all_class_text_embs[esc_num_classes..],
            esc_num_classes,
            device,
        )?;
        let score = 0.55 * esc_top1 + 0.45 * sp_top1;
        if score >= best_score {
            best_score = score;
            best_model = Some(model.clone());
        }
        let denom = steps_per_epoch as f32;
        let rep = EncoderEpochReport {
            epoch: epoch + 1,
            train_loss: packed.first().copied().unwrap_or(0.0) / denom,
            train_contrastive: packed.get(1).copied().unwrap_or(0.0) / denom,
            train_pred_align: packed.get(2).copied().unwrap_or(0.0) / denom,
            train_sigreg: packed.get(3).copied().unwrap_or(0.0) / denom,
            val_metric_top1: 0.5 * (esc_top1 + sp_top1),
            val_mean_pos_cos: 0.5 * (esc_cos + sp_cos),
            learning_rate: lr,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
        on_epoch(&rep);
        reports.push(rep);
    }

    let final_model = best_model.unwrap_or(model);
    Ok((
        final_model.valid().to_device(&device.clone().without_autodiff()),
        reports,
    ))
}

/// Loads up to `max_clips` (`0` = all) verified ESC-50-safe FSD50K WAV clips as `40x64` log-mel
/// spectrograms. Strictly nameless (no label mapping to ESC-50 categories, Invariant 6).
pub fn load_fsd50k_mel_clips(
    audio_dir: &Path,
    freesound_ids: &[String],
    max_clips: usize,
) -> Result<Vec<Vec<f32>>, WorkspaceError> {
    let limit = if max_clips == 0 {
        freesound_ids.len()
    } else {
        max_clips.min(freesound_ids.len())
    };
    let mut mels = Vec::with_capacity(limit);
    for id in freesound_ids.iter().take(limit) {
        let wav_path = audio_dir.join(format!("{id}.wav"));
        if !wav_path.exists() {
            continue;
        }
        let Ok((samples, sr)) = read_wav_mono(&wav_path) else {
            continue;
        };
        if samples.is_empty() {
            continue;
        }
        mels.push(waveform_to_log_mel_40x64(&samples, sr));
    }
    Ok(mels)
}

/// Applies lightweight random gain jitter + circular time shift + single-band SpecAugment mask
/// for self-supervised FSD50K audio view-invariance pretraining (`M84`).
fn augment_mel_view(src: &[f32], rng: &mut u64) -> Vec<f32> {
    let n_mels = AUDIO_MEL_BANDS;
    let n_frames = AUDIO_TIME_FRAMES;
    let mut out = vec![0.0f32; n_mels * n_frames];
    let shift = ((next_u64(rng) as usize) % 13) as isize - 6;
    let gain = 0.85 + 0.30 * rand_f32(rng);
    let bias = (rand_f32(rng) - 0.5) * 0.08;
    for m in 0..n_mels {
        for t in 0..n_frames {
            let st = (t as isize - shift).rem_euclid(n_frames as isize) as usize;
            out[m * n_frames + t] = src[m * n_frames + st] * gain + bias;
        }
    }
    let f_w = 1 + (next_u64(rng) as usize) % 4;
    let f_0 = (next_u64(rng) as usize) % n_mels.saturating_sub(f_w).max(1);
    for m in f_0..(f_0 + f_w).min(n_mels) {
        for t in 0..n_frames {
            out[m * n_frames + t] = 0.0;
        }
    }
    let t_w = 2 + (next_u64(rng) as usize) % 7;
    let t_0 = (next_u64(rng) as usize) % n_frames.saturating_sub(t_w).max(1);
    for m in 0..n_mels {
        for t in t_0..(t_0 + t_w).min(n_frames) {
            out[m * n_frames + t] = 0.0;
        }
    }
    out
}

/// Self-supervised symmetric NT-Xent (SimCLR) + isotropic `SIGReg` audio broadening on
/// ESC-50-safe FSD50K clips (`M84`, nameless, Invariant 6).
///
/// Uses cosine LR decay with a 1-epoch linear warmup (when `epochs > 2`), keeps gradients on
/// both augmented views, and regularizes each view isotropically so positive pairs are never
/// pushed toward `rho < 1`.
pub fn pretrain_audio_encoder_fsd50k_ssl(
    model: NeuralAudioEncoder,
    mels: &[Vec<f32>],
    epochs: usize,
    batch_size: usize,
    lr: f64,
    device: &Device,
    mut on_epoch: impl FnMut(usize, f32, f32, f64),
) -> Result<NeuralAudioEncoder, WorkspaceError> {
    if mels.len() < 4 || epochs == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "pretrain_audio_encoder_fsd50k_ssl requires >= 4 clips and epochs > 0".to_string(),
        ));
    }
    let train_device = device.clone().autodiff();
    let mut model = model.valid().to_device(&train_device).train();
    let mut opt = AdamWConfig::new()
        .with_weight_decay(5e-4)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let mut order: Vec<usize> = (0..mels.len()).collect();
    let mut rng = 0x84f5_d50b_2026_1220u64;
    let bs = batch_size.clamp(8, mels.len());
    let steps_per_epoch = (mels.len() / bs).max(1);
    let mut step_counter = 0u64;

    let mut eye_data = vec![0.0f32; bs * bs];
    for i in 0..bs {
        eye_data[i * bs + i] = 1.0;
    }
    let eye = Tensor::<2>::from_data(TensorData::new(eye_data, [bs, bs]), &train_device);
    let lr_min = lr * 0.05;

    for epoch in 0..epochs {
        let start = Instant::now();
        let cur_lr = if epochs > 2 && epoch == 0 {
            lr_min + (lr - lr_min) * 0.5
        } else {
            let decay_epochs = epochs.saturating_sub(if epochs > 2 { 1 } else { 0 }).max(1);
            let decay_idx = if epochs > 2 { epoch - 1 } else { epoch };
            let prog = (decay_idx as f64 / decay_epochs as f64).clamp(0.0, 1.0);
            lr_min + 0.5 * (lr - lr_min) * (1.0 + (std::f64::consts::PI * prog).cos())
        };
        shuffle_indices(&mut order, &mut rng);
        let mut nce_acc = Tensor::<1>::zeros([1], &train_device);
        let mut sig_acc = Tensor::<1>::zeros([1], &train_device);

        for step in 0..steps_per_epoch {
            let base = step * bs;
            let mut a_flat = Vec::with_capacity(bs * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES);
            let mut b_flat = Vec::with_capacity(bs * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES);
            for j in 0..bs {
                let idx = order[(base + j) % order.len()];
                let src = &mels[idx];
                a_flat.extend_from_slice(&augment_mel_view(src, &mut rng));
                b_flat.extend_from_slice(&augment_mel_view(src, &mut rng));
            }
            let a_t = Tensor::<4>::from_data(
                TensorData::new(a_flat, [bs, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                &train_device,
            );
            let b_t = Tensor::<4>::from_data(
                TensorData::new(b_flat, [bs, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                &train_device,
            );
            let (z_a, raw_a, _) = model.forward_all(a_t);
            let (z_b, raw_b, _) = model.forward_all(b_t);
            let logits_ab = z_a.matmul(z_b.transpose()) * 14.0;
            let logits_ba = logits_ab.clone().transpose();
            let loss_ab = (eye.clone() * activation::log_softmax(logits_ab, 1))
                .sum_dim(1)
                .mul_scalar(-1.0)
                .mean();
            let loss_ba = (eye.clone() * activation::log_softmax(logits_ba, 1))
                .sum_dim(1)
                .mul_scalar(-1.0)
                .mean();
            let loss_nce = (loss_ab + loss_ba) * 0.5;
            let seed_a = 8400u64.wrapping_add(step_counter.wrapping_mul(131));
            let seed_b = seed_a.wrapping_add(7_919);
            let loss_sig = (compute_sigreg_loss(raw_a, 32, seed_a)
                + compute_sigreg_loss(raw_b, 32, seed_b))
                * 0.5;
            let total = loss_nce.clone() + loss_sig.clone() * 0.10;
            nce_acc = nce_acc + loss_nce.detach();
            sig_acc = sig_acc + loss_sig.detach();
            step_counter += 1;
            let grads = total.backward();
            let gp = GradientsParams::from_grads(grads, &model);
            model = opt.step(cur_lr, model, gp);
        }

        let packed = Tensor::cat(vec![nce_acc, sig_acc], 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let denom = steps_per_epoch as f32;
        on_epoch(
            epoch + 1,
            packed.first().copied().unwrap_or(0.0) / denom,
            packed.get(1).copied().unwrap_or(0.0) / denom,
            start.elapsed().as_secs_f64(),
        );
    }
    Ok(model.valid().to_device(&device.clone().without_autodiff()))
}

fn is_negclip_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "of"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "with"
            | "by"
            | "from"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "that"
            | "this"
            | "it"
            | "its"
            | "as"
            | "his"
            | "her"
            | "their"
    )
}

/// Synthesizes a compositional hard-negative caption (`NegCLIP`, Yuksekgonul et al., ICLR 2023,
/// `R-067`) by swapping two content words (`mode % 3 == 0`), replacing a content word with one
/// from `donor_caption` (`mode % 3 == 1`), or adding a spurious phrase (`mode % 3 == 2`).
pub fn synthesize_negclip_caption(
    caption: &str,
    donor_caption: &str,
    mode: u64,
    rng: &mut u64,
) -> String {
    let mut words: Vec<String> = caption
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_string())
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return format!("unrelated {donor_caption}");
    }
    let content_idxs: Vec<usize> = words
        .iter()
        .enumerate()
        .filter_map(|(i, w)| {
            let low = w.to_lowercase();
            (low.len() >= 3 && !is_negclip_stopword(&low)).then_some(i)
        })
        .collect();
    let existing_low: HashSet<String> = words.iter().map(|w| w.to_lowercase()).collect();
    let donor_words: Vec<String> = donor_caption
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_string())
        .filter(|w| {
            let low = w.to_lowercase();
            low.len() >= 3 && !is_negclip_stopword(&low) && !existing_low.contains(&low)
        })
        .collect();

    match mode % 4 {
        0 if content_idxs.len() >= 2 => {
            let a = (next_u64(rng) as usize) % content_idxs.len();
            let mut b = (next_u64(rng) as usize) % (content_idxs.len() - 1);
            if b >= a {
                b += 1;
            }
            let ia = content_idxs[a];
            let ib = content_idxs[b];
            words.swap(ia, ib);
            words.join(" ")
        }
        1 if !content_idxs.is_empty() && !donor_words.is_empty() => {
            let target = content_idxs[(next_u64(rng) as usize) % content_idxs.len()];
            let repl = &donor_words[(next_u64(rng) as usize) % donor_words.len()];
            words[target] = repl.clone();
            words.join(" ")
        }
        2 if !donor_words.is_empty() => {
            let add_w = &donor_words[(next_u64(rng) as usize) % donor_words.len()];
            let preps = ["with a", "near the", "and a"];
            let prep = preps[(next_u64(rng) as usize) % preps.len()];
            format!("{} {prep} {add_w}", words.join(" "))
        }
        3 if !content_idxs.is_empty() && !donor_words.is_empty() => {
            let target = content_idxs[(next_u64(rng) as usize) % content_idxs.len()];
            let add_w = &donor_words[(next_u64(rng) as usize) % donor_words.len()];
            words.insert(target, add_w.clone());
            words.join(" ")
        }
        _ if !donor_words.is_empty() => {
            let add_w = &donor_words[(next_u64(rng) as usize) % donor_words.len()];
            format!("{} with a {add_w}", words.join(" "))
        }
        _ => {
            words.reverse();
            words.join(" ")
        }
    }
}

/// Builds minibatch index vectors for Stage-2 co-alignment.
/// Indices `0..primary_len` address `flickr_train`; indices
/// `primary_len..(primary_len + secondary_len)` address `docci_train`.
pub fn build_coalign_batch_schedule(
    primary_len: usize,
    secondary_len: usize,
    batch_size: usize,
    batching: CoAlignBatching,
    rng: &mut u64,
) -> Vec<Vec<usize>> {
    let bs = batch_size.max(2);
    if secondary_len == 0 || batching == CoAlignBatching::Mixed {
        let mut order: Vec<usize> = (0..(primary_len + secondary_len)).collect();
        shuffle_indices(&mut order, rng);
        order
            .chunks(bs)
            .filter(|c| c.len() >= 2)
            .map(|c| c.to_vec())
            .collect()
    } else {
        let mut primary: Vec<usize> = (0..primary_len).collect();
        let mut secondary: Vec<usize> = (primary_len..(primary_len + secondary_len)).collect();
        shuffle_indices(&mut primary, rng);
        shuffle_indices(&mut secondary, rng);
        let mut batches: Vec<Vec<usize>> = Vec::new();
        for chunk in primary.chunks(bs) {
            if chunk.len() >= 2 {
                batches.push(chunk.to_vec());
            }
        }
        for chunk in secondary.chunks(bs) {
            if chunk.len() >= 2 {
                batches.push(chunk.to_vec());
            }
        }
        if batches.len() > 1 {
            for i in (1..batches.len()).rev() {
                let j = (next_u64(rng) as usize) % (i + 1);
                batches.swap(i, j);
            }
        }
        batches
    }
}

/// Stage 2 Joint Multimodal Co-Alignment with **NegCLIP** compositional hard negatives (`R-067`)
/// trained strictly on **Flickr30k** (`train`), optional **DOCCI** (`train`), **ESC-50** (Folds
/// 1–4), **Google Speech Commands v2** (`train`), and **WordNet anchors** — leaving **100% of COCO
/// val2017 & SugarCrepe strictly unseen**.
#[allow(clippy::too_many_arguments)]
pub fn coalign_multimodal_encoders_m28(
    definition: DefinitionProjector,
    vision: NeuralVisionEncoder,
    audio: NeuralAudioEncoder,
    flickr_train: &[FlickrImageRecord],
    docci_train: &[FlickrImageRecord],
    esc_train: &[Esc50ClipRecord],
    speech_train: &[SpeechCommandRecord],
    all_audio_glosses: &[String],
    esc_num_classes: usize,
    anchor_glosses: &[String],
    cfg: &CoAlignConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&CoAlignEpochReport),
) -> Result<
    (
        DefinitionProjector,
        NeuralVisionEncoder,
        NeuralAudioEncoder,
        CoAlignReport,
    ),
    WorkspaceError,
> {
    if cfg.epochs == 0
        || flickr_train.len() < 2
        || esc_train.len() < 2
        || speech_train.len() < 2
        || all_audio_glosses.len() <= esc_num_classes
    {
        return Err(WorkspaceError::InvalidConfig(
            "coalign_multimodal_encoders_m28 requires valid Flickr30k, ESC-50, and Speech Commands splits"
                .to_string(),
        ));
    }
    let dim = vision.dim();
    let infer_device = device.clone().without_autodiff();
    let orig_def = definition.valid().to_device(&infer_device);
    let orig_vis = vision.valid().to_device(&infer_device);
    let orig_aud = audio.valid().to_device(&infer_device);
    let anchor_targets = encode_gloss_matrix_valid(&orig_def, anchor_glosses, dim, &infer_device)?;

    let train_device = device.clone().autodiff();
    let mut def_m = orig_def.clone().to_device(&train_device).train();
    let mut vis_m = orig_vis.clone().to_device(&train_device).train();
    let mut aud_m = orig_aud.clone().to_device(&train_device).train();

    let mut opt_vis = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let mut opt_aud = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let mut opt_def = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let ce = CrossEntropyLossConfig::new().init(&train_device);

    let mut esc_order: Vec<usize> = (0..esc_train.len()).collect();
    let mut sp_order: Vec<usize> = (0..speech_train.len()).collect();
    let mut anc_order: Vec<usize> = (0..anchor_glosses.len().min(anchor_targets.len())).collect();
    let mut rng = cfg.seed ^ 0xc0a1_2828_2026_512du64;
    let mut step_counter = 0u64;
    let mut epoch_reports = Vec::with_capacity(cfg.epochs);

    let img_stride = 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE;
    let mel_stride = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
    let batch_sz = cfg.batch_size.max(2);
    let half_aud = (batch_sz / 2).max(2);
    let num_cats = all_audio_glosses.len();
    let cat_refs: Vec<&str> = all_audio_glosses.iter().map(String::as_str).collect();

    for epoch in 0..cfg.epochs {
        let start = Instant::now();
        let prog = if cfg.epochs <= 1 {
            1.0
        } else {
            epoch as f64 / ((cfg.epochs - 1) as f64)
        };
        let cos_w = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
        let cur_enc_lr = cfg.enc_lr * (0.15 + 0.85 * cos_w);
        let cur_text_lr = cfg.text_lr * (0.15 + 0.85 * cos_w);

        let batches = build_coalign_batch_schedule(
            flickr_train.len(),
            docci_train.len(),
            batch_sz,
            cfg.batching,
            &mut rng,
        );
        shuffle_indices(&mut esc_order, &mut rng);
        shuffle_indices(&mut sp_order, &mut rng);
        shuffle_indices(&mut anc_order, &mut rng);

        let mut total_acc = Tensor::<1>::zeros([1], &train_device);
        let mut vis_con_acc = Tensor::<1>::zeros([1], &train_device);
        let mut aud_con_acc = Tensor::<1>::zeros([1], &train_device);
        let mut anc_acc = Tensor::<1>::zeros([1], &train_device);
        let mut sig_acc = Tensor::<1>::zeros([1], &train_device);
        let mut steps = 0usize;

        for (step_idx, fl_chunk) in batches.iter().enumerate() {
            if fl_chunk.len() < 2 {
                continue;
            }
            let b_vis = fl_chunk.len();
            let mut img_flat = Vec::with_capacity(b_vis * img_stride);
            let mut pos_caps: Vec<String> = Vec::with_capacity(b_vis);
            for &idx in fl_chunk {
                let rec = if idx < flickr_train.len() {
                    &flickr_train[idx]
                } else {
                    &docci_train[idx - flickr_train.len()]
                };
                rgb_u8_hwc_to_chw_into(&rec.rgb_u8, &mut img_flat);
                let cap = if rec.captions.is_empty() {
                    "object scene".to_string()
                } else {
                    let ci = (next_u64(&mut rng) as usize) % rec.captions.len();
                    rec.captions[ci].clone()
                };
                pos_caps.push(cap);
            }
            let mut neg_caps: Vec<String> = Vec::with_capacity(b_vis);
            for i in 0..b_vis {
                let donor = &pos_caps[(i + 1 + ((next_u64(&mut rng) as usize) % (b_vis - 1))) % b_vis];
                neg_caps.push(synthesize_negclip_caption(
                    &pos_caps[i],
                    donor,
                    step_counter + i as u64,
                    &mut rng,
                ));
            }
            let mut all_caps: Vec<&str> = Vec::with_capacity(b_vis * 2);
            for c in &pos_caps {
                all_caps.push(c.as_str());
            }
            for c in &neg_caps {
                all_caps.push(c.as_str());
            }

            augment_vision_batch(&mut img_flat, b_vis, &mut rng);
            let imgs_t = Tensor::<4>::from_data(
                TensorData::new(img_flat, [b_vis, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE]),
                &train_device,
            );
            let (z_vis, raw_vis, pred_vis_txt) = vis_m.forward_all(imgs_t);
            let (z_txt_all, raw_txt_all) =
                def_m.forward_with_raw(&build_raw_gloss_batch(&all_caps, &train_device));
            let z_txt_pos = z_txt_all.clone().slice([0..b_vis, 0..dim]);
            let raw_txt_pos = raw_txt_all.slice([0..b_vis, 0..dim]);

            // NegCLIP asymmetric image-to-[pos; neg] CE + text-to-image CE on positives,
            // plus explicit 2-way pairwise hard-negative compositional margin loss (R-067).
            let logits_i2t =
                z_vis.clone().matmul(z_txt_all.clone().transpose()) * cfg.temperature_inv;
            let logits_t2i =
                z_txt_pos.clone().matmul(z_vis.clone().transpose()) * cfg.temperature_inv;
            let labels_v = Tensor::<1, Int>::arange(0..(b_vis as i64), &train_device);
            let loss_vis_con =
                (ce.forward(logits_i2t, labels_v.clone()) + ce.forward(logits_t2i, labels_v)) * 0.5;
            let z_txt_neg = z_txt_all.slice([b_vis..(b_vis * 2), 0..dim]);
            let sim_pos = (z_vis.clone() * z_txt_pos.clone()).sum_dim(1); // [B, 1]
            let sim_neg = (z_vis * z_txt_neg).sum_dim(1); // [B, 1]
            let pair_logits = Tensor::cat(
                vec![
                    sim_pos.clone() * cfg.temperature_inv,
                    sim_neg.add_scalar(0.04) * cfg.temperature_inv,
                ],
                1,
            ); // [B, 2]
            let pair_labels = Tensor::<1, Int>::zeros([b_vis], &train_device);
            let loss_hard_neg = ce.forward(pair_logits, pair_labels);
            let loss_vis_direct = sim_pos.mul_scalar(-1.0).add_scalar(1.0).mean();
            let loss_vis_pred = (pred_vis_txt * z_txt_pos.detach())
                .sum_dim(1)
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .mean();
            let loss_sig_v = compute_correlated_sigreg_loss(
                raw_vis,
                raw_txt_pos,
                cfg.target_rho,
                cfg.sigreg_slices,
                7100u64.wrapping_add(step_counter.wrapping_mul(131)),
            );

            // Balanced 50/50 ESC-50 + Speech Commands audio-text batch.
            let b_aud = half_aud * 2;
            let mut mel_flat = Vec::with_capacity(b_aud * mel_stride);
            let mut aud_labels = Vec::with_capacity(b_aud);
            for j in 0..half_aud {
                let clip = &esc_train[esc_order[(step_idx * half_aud + j) % esc_order.len()]];
                mel_flat.extend_from_slice(&clip.mel_40x64);
                aud_labels.push(i32::try_from(clip.target.min(num_cats - 1)).unwrap_or(0));
            }
            for j in 0..half_aud {
                let clip = &speech_train[sp_order[(step_idx * half_aud + j) % sp_order.len()]];
                mel_flat.extend_from_slice(&clip.mel_40x64);
                let cls = (esc_num_classes + clip.target).min(num_cats - 1);
                aud_labels.push(i32::try_from(cls).unwrap_or(0));
            }
            augment_audio_batch(&mut mel_flat, b_aud, &mut rng);
            let mel_t = Tensor::<4>::from_data(
                TensorData::new(mel_flat, [b_aud, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
                &train_device,
            );
            let labels_a_t =
                Tensor::<1, Int>::from_ints(TensorData::new(aud_labels, [b_aud]), &train_device);
            let (z_aud, raw_aud, pred_aud_txt) = aud_m.forward_all(mel_t);
            let (z_cat_all, raw_cat_all) =
                def_m.forward_with_raw(&build_raw_gloss_batch(&cat_refs, &train_device));
            let logits_a = z_aud.matmul(z_cat_all.clone().transpose()) * cfg.temperature_inv;
            let loss_aud_con = ce.forward(logits_a, labels_a_t.clone());
            let z_txt_a = z_cat_all.select(0, labels_a_t.clone());
            let raw_txt_a = raw_cat_all.select(0, labels_a_t);
            let loss_aud_pred = (pred_aud_txt * z_txt_a.detach())
                .sum_dim(1)
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .mean();
            let loss_sig_a = compute_correlated_sigreg_loss(
                raw_aud,
                raw_txt_a,
                cfg.target_rho,
                cfg.sigreg_slices,
                7100u64
                    .wrapping_add(step_counter.wrapping_mul(131))
                    .wrapping_add(503),
            );

            // WordNet Anchor Preservation loss
            let loss_anchor = if anc_order.is_empty() {
                Tensor::<1>::zeros([1], &train_device)
            } else {
                let anc_n = 32usize.min(anc_order.len());
                let anc_start = (step_idx * anc_n) % anc_order.len();
                let mut anc_refs = Vec::with_capacity(anc_n);
                let mut anc_tgt_flat = Vec::with_capacity(anc_n * dim);
                for j in 0..anc_n {
                    let a_idx = anc_order[(anc_start + j) % anc_order.len()];
                    anc_refs.push(anchor_glosses[a_idx].as_str());
                    anc_tgt_flat.extend_from_slice(&anchor_targets[a_idx]);
                }
                let anc_tgt_t = Tensor::<2>::from_data(
                    TensorData::new(anc_tgt_flat, [anc_n, dim]),
                    &train_device,
                );
                let z_anc = def_m.forward(&build_raw_gloss_batch(&anc_refs, &train_device));
                let diff = (z_anc * anc_tgt_t)
                    .sum_dim(1)
                    .mul_scalar(-1.0)
                    .add_scalar(1.0);
                (diff.clone().square() + diff.mul_scalar(0.5)).mean()
            };

            let loss_sig = (loss_sig_v + loss_sig_a) * 0.5;
            let total_loss = (loss_vis_con.clone()
                + loss_hard_neg * 0.65
                + loss_vis_direct * 0.20
                + loss_vis_pred * cfg.lambda_pred_align)
                + (loss_aud_con.clone() + loss_aud_pred * cfg.lambda_pred_align)
                + loss_sig.clone() * cfg.lambda_corr_sigreg
                + loss_anchor.clone() * cfg.lambda_anchor;

            total_acc = total_acc + total_loss.clone().detach();
            vis_con_acc = vis_con_acc + loss_vis_con.detach();
            aud_con_acc = aud_con_acc + loss_aud_con.detach();
            anc_acc = anc_acc + loss_anchor.detach();
            sig_acc = sig_acc + loss_sig.detach();
            steps += 1;
            step_counter += 1;

            let mut grads = total_loss.backward();
            let gp_vis = GradientsParams::from_module(&mut grads, &vis_m);
            let gp_aud = GradientsParams::from_module(&mut grads, &aud_m);
            let gp_def = GradientsParams::from_module(&mut grads, &def_m);
            vis_m = opt_vis.step(cur_enc_lr, vis_m, gp_vis);
            aud_m = opt_aud.step(cur_enc_lr, aud_m, gp_aud);
            def_m = opt_def.step(cur_text_lr, def_m, gp_def);
        }

        let packed = Tensor::cat(
            vec![total_acc, vis_con_acc, aud_con_acc, anc_acc, sig_acc],
            0,
        )
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let def_valid = def_m.clone().valid().to_device(&infer_device);
        let anchor_cos = eval_definition_anchor_cosine(
            &def_valid,
            anchor_glosses,
            &anchor_targets,
            dim,
            &infer_device,
        )?;
        let denom = steps.max(1) as f32;
        let rep = CoAlignEpochReport {
            epoch: epoch + 1,
            train_loss: packed.first().copied().unwrap_or(0.0) / denom,
            vis_con_loss: packed.get(1).copied().unwrap_or(0.0) / denom,
            aud_con_loss: packed.get(2).copied().unwrap_or(0.0) / denom,
            anchor_loss: packed.get(3).copied().unwrap_or(0.0) / denom,
            sigreg_loss: packed.get(4).copied().unwrap_or(0.0) / denom,
            anchor_cos,
            enc_lr: cur_enc_lr,
            text_lr: cur_text_lr,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
        on_epoch(&rep);
        epoch_reports.push(rep);
    }

    let final_anchor_cos = epoch_reports.last().map(|r| r.anchor_cos).unwrap_or(1.0);
    let rolled_back =
        !final_anchor_cos.is_finite() || final_anchor_cos < (1.0 - cfg.max_anchor_drift);
    let epochs_ran = epoch_reports.len();

    if rolled_back {
        Ok((
            orig_def,
            orig_vis,
            orig_aud,
            CoAlignReport {
                epochs_ran,
                final_anchor_cos,
                rolled_back: true,
                epoch_reports,
            },
        ))
    } else {
        Ok((
            def_m.valid().to_device(&infer_device),
            vis_m.valid().to_device(&infer_device),
            aud_m.valid().to_device(&infer_device),
            CoAlignReport {
                epochs_ran,
                final_anchor_cos,
                rolled_back: false,
                epoch_reports,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::deterministic_unit_vec;
    use std::f32::consts::TAU;

    #[test]
    fn neural_vision_and_audio_encoders_train_and_roundtrip_bpk() {
        let device = Device::flex();
        device.seed(42);
        let dim = 32usize;

        let make_color_img = |r: u8, g: u8, b: u8, stripe: bool| -> RgbImageFrame {
            let mut rgb = Vec::with_capacity(64 * 64 * 3);
            for y in 0..64 {
                let s = if stripe && (y / 8) % 2 == 0 { 1.0 } else { 0.45 };
                for _x in 0..64 {
                    rgb.push(((r as f32) * s).clamp(0.0, 255.0) as u8);
                    rgb.push(((g as f32) * s + ((y % 8) as f32)).clamp(0.0, 255.0) as u8);
                    rgb.push((b as f32 * s).clamp(0.0, 255.0) as u8);
                }
            }
            RgbImageFrame::new(64, 64, rgb).unwrap()
        };

        let class_colors = [
            (230u8, 30u8, 30u8, false),
            (30, 220, 40, false),
            (30, 50, 235, false),
            (230, 210, 30, true),
            (210, 40, 220, true),
            (30, 220, 220, true),
            (245, 130, 20, false),
            (130, 240, 120, true),
            (140, 130, 245, false),
            (245, 150, 190, true),
            (80, 170, 200, true),
            (200, 180, 140, false),
        ];
        let class_vecs: Vec<Vec<f32>> = (0..class_colors.len())
            .map(|c| deterministic_unit_vec(9000 + (c as u64) * 71, dim))
            .collect();

        let mut train_vis = Vec::new();
        let mut val_vis = Vec::new();
        for (c_idx, &(r, g, b, stripe)) in class_colors.iter().enumerate() {
            let train_frame = make_color_img(r, g, b, stripe);
            let val_frame = make_color_img(r.saturating_sub(8), g.saturating_sub(6), b.saturating_sub(4), stripe);
            train_vis.push(VisionTextPair {
                chw: rgb_frame_to_chw(&train_frame),
                raw_96: l2_normalize(&extract_vision_descriptor_96(&train_frame)),
                text_embs: vec![class_vecs[c_idx].clone()],
            });
            val_vis.push(VisionTextPair {
                chw: rgb_frame_to_chw(&val_frame),
                raw_96: l2_normalize(&extract_vision_descriptor_96(&val_frame)),
                text_embs: vec![class_vecs[c_idx].clone()],
            });
        }

        let vis_cfg = EncoderTrainConfig {
            epochs: 44,
            batch_size: 6,
            max_lr: 6e-3,
            min_lr: 8e-4,
            ..EncoderTrainConfig::default()
        };
        let vis_init = NeuralVisionEncoder::new(dim, &device);
        let (vis_trained, vis_reps) =
            train_vision_encoder(vis_init, &train_vis, &val_vis, &vis_cfg, &device, |_| {})
                .expect("vision training succeeds");
        let last_vis = vis_reps.last().unwrap();
        assert!(
            last_vis.train_loss < vis_reps.first().unwrap().train_loss * 0.75,
            "expected vision training loss drop: first={}, last={}",
            vis_reps.first().unwrap().train_loss,
            last_vis.train_loss
        );
        assert!(
            last_vis.val_metric_top1 >= 0.75 && last_vis.val_mean_pos_cos > 0.38,
            "expected vision R@1 >= 0.75 and cos > 0.38, got r1={} cos={}",
            last_vis.val_metric_top1,
            last_vis.val_mean_pos_cos
        );

        // Audio test over 6 frequency/harmonic tones
        let freqs = [160.0f32, 320.0, 620.0, 1100.0, 1850.0, 2900.0];
        let sr = 16_000u32;
        let len = 16_000usize;
        let mut train_aud = Vec::new();
        let mut val_aud = Vec::new();
        let mut sample_wave = Vec::new();
        for (c_idx, &hz) in freqs.iter().enumerate() {
            for copy in 0..4 {
                let amp = 0.45 + 0.1 * (copy as f32);
                let wave: Vec<f32> = (0..len)
                    .map(|i| amp * (TAU * (hz + (copy as f32) * 8.0) * (i as f32) / (sr as f32)).sin())
                    .collect();
                if c_idx == 0 && copy == 0 {
                    sample_wave = wave.clone();
                }
                let rec = AudioClassSample {
                    mel_40x64: waveform_to_log_mel_40x64(&wave, sr),
                    raw_64: l2_normalize(&extract_audio_descriptor_from_waveform(&wave, sr).unwrap()),
                    class_idx: c_idx,
                };
                if copy < 3 {
                    train_aud.push(rec);
                } else {
                    val_aud.push(rec);
                }
            }
        }

        let aud_cfg = EncoderTrainConfig {
            epochs: 26,
            batch_size: 6,
            max_lr: 6e-3,
            min_lr: 8e-4,
            ..EncoderTrainConfig::default()
        };
        let aud_init = NeuralAudioEncoder::new(dim, &device);
        let (aud_trained, aud_reps) = train_audio_encoder(
            aud_init,
            &train_aud,
            &val_aud,
            &class_vecs[..freqs.len()],
            &aud_cfg,
            &device,
            |_| {},
        )
        .expect("audio training succeeds");
        let last_aud = aud_reps.last().unwrap();
        assert!(
            last_aud.val_metric_top1 >= 0.80 && last_aud.val_mean_pos_cos > 0.45,
            "expected unseen synthetic tone accuracy >= 0.80 and cos > 0.45, got top1={} cos={}",
            last_aud.val_metric_top1,
            last_aud.val_mean_pos_cos
        );

        let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_enc_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        let v_ckpt = tmp_dir.join("vision.bpk");
        let a_ckpt = tmp_dir.join("audio.bpk");
        vis_trained.save_checkpoint(&v_ckpt).expect("save vision");
        aud_trained.save_checkpoint(&a_ckpt).expect("save audio");
        let vis_reloaded = NeuralVisionEncoder::new(dim, &device)
            .load_checkpoint(&v_ckpt)
            .expect("load vision");
        let aud_reloaded = NeuralAudioEncoder::new(dim, &device)
            .load_checkpoint(&a_ckpt)
            .expect("load audio");

        let probe_img = make_color_img(230, 30, 30, false);
        let z_v1 = vis_trained.encode_rgb_frame(&probe_img, &device).unwrap();
        let z_v2 = vis_reloaded.encode_rgb_frame(&probe_img, &device).unwrap();
        assert!(cosine_similarity(&z_v1, &z_v2) > 0.9999);

        let z_a1 = aud_trained.encode_waveform(&sample_wave, sr, &device).unwrap();
        let z_a2 = aud_reloaded.encode_waveform(&sample_wave, sr, &device).unwrap();
        assert!(cosine_similarity(&z_a1, &z_a2) > 0.9999);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn joint_multimodal_coalignment_improves_alignment_with_anchor_guard() {
        let device = Device::flex();
        device.seed(314);
        let dim = 32usize;

        let make_vis_frame = |r: u8, g: u8, b: u8| -> RgbImageFrame {
            let mut rgb = Vec::with_capacity(32 * 32 * 3);
            for y in 0..32 {
                for x in 0..32 {
                    let mod_v = if (x + y) % 4 == 0 { 1.0 } else { 0.6 };
                    rgb.push(((r as f32) * mod_v).clamp(0.0, 255.0) as u8);
                    rgb.push(((g as f32) * mod_v).clamp(0.0, 255.0) as u8);
                    rgb.push(((b as f32) * mod_v).clamp(0.0, 255.0) as u8);
                }
            }
            RgbImageFrame::new(32, 32, rgb).unwrap()
        };

        let items = [
            ("crimson apple fruit", (230u8, 30u8, 30u8), 220.0f32),
            ("emerald forest tree", (30, 220, 40), 440.0),
            ("deep ocean water", (30, 50, 235), 880.0),
            ("golden desert sun", (235, 210, 40), 1520.0),
        ];

        let mut coco_train = Vec::new();
        let mut esc_train = Vec::new();
        let mut esc_cats = Vec::new();
        let mut anchor_glosses = Vec::new();
        let sr = 16_000u32;

        for (idx, &(caption, (r, g, b), hz)) in items.iter().enumerate() {
            let frame = make_vis_frame(r, g, b);
            coco_train.push(CocoImageRecord {
                image_id: (idx + 1) as u64,
                image_path: PathBuf::from(format!("synth_{idx}.jpg")),
                chw: rgb_frame_to_chw(&frame),
                raw_96: l2_normalize(&extract_vision_descriptor_96(&frame)),
                captions: vec![caption.to_string()],
            });
            let wave: Vec<f32> = (0..16_000)
                .map(|i| 0.6 * (TAU * hz * (i as f32) / (sr as f32)).sin())
                .collect();
            esc_train.push(Esc50ClipRecord {
                filename: format!("clip_{idx}.wav"),
                fold: 1,
                target: idx,
                category: caption.to_string(),
                audio_path: PathBuf::from(format!("clip_{idx}.wav")),
                mel_40x64: waveform_to_log_mel_40x64(&wave, sr),
                raw_64: vec![0.0; PERCEPTUAL_AUDIO_FEAT_DIM],
            });
            esc_cats.push(caption.to_string());
            anchor_glosses.push(caption.to_string());
        }
        anchor_glosses.push("small wooden mountain cabin".to_string());
        anchor_glosses.push("quiet silver river stone".to_string());

        let def_init = DefinitionProjector::new(dim, &device);
        let vis_init = NeuralVisionEncoder::new(dim, &device);
        let aud_init = NeuralAudioEncoder::new(dim, &device);

        // 1. Normal co-alignment reduces loss and preserves anchors cleanly.
        let cfg = CoAlignConfig {
            epochs: 4,
            batch_size: 4,
            enc_lr: 3e-3,
            text_lr: 1.5e-4,
            lambda_anchor: 2.0,
            max_anchor_drift: 0.15,
            ..CoAlignConfig::default()
        };
        let (co_def, co_vis, co_aud, rep) = coalign_multimodal_encoders(
            def_init.clone(),
            vis_init.clone(),
            aud_init.clone(),
            &coco_train,
            &esc_train,
            &esc_cats,
            &anchor_glosses,
            &cfg,
            &device,
            |_| {},
        )
        .expect("co-alignment succeeds");

        assert!(!rep.rolled_back, "expected co-alignment not to roll back: {rep:?}");
        assert!(rep.final_anchor_cos.is_finite() && rep.final_anchor_cos >= 0.85);
        let first_l = rep.epoch_reports.first().unwrap().train_loss;
        let last_l = rep.epoch_reports.last().unwrap().train_loss;
        assert!(
            last_l < first_l,
            "expected co-alignment loss to drop: first={first_l}, last={last_l}"
        );
        let v_emb = co_vis.encode_rgb_frame(&make_vis_frame(230, 30, 30), &device).unwrap();
        let a_emb = co_aud.encode_mel_batch(&esc_train[0].mel_40x64, 1, &device).unwrap();
        let g_emb = encode_gloss_matrix_valid(&co_def, &anchor_glosses[..1], dim, &device).unwrap();
        assert!(v_emb.iter().all(|v| v.is_finite()));
        assert!(a_emb.iter().all(|v| v.is_finite()));
        assert!(g_emb[0].iter().all(|v| v.is_finite()));

        // 2. Impossible max_anchor_drift = -0.1 triggers atomic rollback to original weights.
        let strict_cfg = CoAlignConfig {
            epochs: 2,
            batch_size: 4,
            enc_lr: 2e-3,
            text_lr: 8e-4,
            lambda_anchor: 0.0,
            max_anchor_drift: -0.05,
            ..CoAlignConfig::default()
        };
        let (rb_def, rb_vis, rb_aud, rb_rep) = coalign_multimodal_encoders(
            def_init.clone(),
            vis_init.clone(),
            aud_init.clone(),
            &coco_train,
            &esc_train,
            &esc_cats,
            &anchor_glosses,
            &strict_cfg,
            &device,
            |_| {},
        )
        .expect("anchor-guarded rollback succeeds cleanly");
        assert!(rb_rep.rolled_back, "expected impossible anchor drift to roll back");

        let v0 = vis_init.encode_rgb_frame(&make_vis_frame(230, 30, 30), &device).unwrap();
        let v1 = rb_vis.encode_rgb_frame(&make_vis_frame(230, 30, 30), &device).unwrap();
        assert!(cosine_similarity(&v0, &v1) > 0.99999);
        let a0 = aud_init.encode_mel_batch(&esc_train[0].mel_40x64, 1, &device).unwrap();
        let a1 = rb_aud.encode_mel_batch(&esc_train[0].mel_40x64, 1, &device).unwrap();
        assert!(cosine_similarity(&a0, &a1) > 0.99999);
        let d0 = encode_gloss_matrix_valid(&def_init, &anchor_glosses[..1], dim, &device).unwrap();
        let d1 = encode_gloss_matrix_valid(&rb_def, &anchor_glosses[..1], dim, &device).unwrap();
        assert!(cosine_similarity(&d0[0], &d1[0]) > 0.99999);
    }

    #[test]
    fn rgb_u8_hwc_to_chw_matches_rgb_frame_to_chw() {
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for i in 0..(64 * 64) {
            rgb.push((i % 256) as u8);
            rgb.push(((i * 7) % 256) as u8);
            rgb.push(((i * 13) % 256) as u8);
        }
        let frame = RgbImageFrame::new(64, 64, rgb).expect("frame");
        let direct = rgb_frame_to_chw(&frame);
        let compact = rgb_u8_hwc_to_chw(&rgb_frame_to_u8_hwc(&frame));
        assert_eq!(direct.len(), compact.len());
        let max_diff = direct
            .iter()
            .zip(compact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 0.015, "u8 roundtrip drift too large: {max_diff}");
    }

    #[test]
    fn synthesize_negclip_caption_generates_distinct_swap_replace_and_add_negatives() {
        let pos = "a brown dog chases a white cat across the yard";
        let donor = "two cyclists ride blue bicycles down a mountain road";
        let mut rng = 42u64;
        let n_swap = synthesize_negclip_caption(pos, donor, 0, &mut rng);
        let n_repl = synthesize_negclip_caption(pos, donor, 1, &mut rng);
        let n_add_obj = synthesize_negclip_caption(pos, donor, 2, &mut rng);
        let n_add_att = synthesize_negclip_caption(pos, donor, 3, &mut rng);
        assert_ne!(n_swap, pos);
        assert_ne!(n_repl, pos);
        assert_ne!(n_add_obj, pos);
        assert_ne!(n_add_att, pos);
        assert!(n_add_obj.len() > pos.len());
        assert!(n_add_att.len() > pos.len());
    }

    #[test]
    fn speech_commands_split_excludes_test_and_val_from_train() {
        let tmp = std::env::temp_dir().join(format!("neuroaxis_sc_split_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let sc = tmp.join("speech_commands_v2");
        fs::create_dir_all(sc.join("yes")).expect("mkdir yes");
        fs::create_dir_all(sc.join("no")).expect("mkdir no");
        fs::create_dir_all(sc.join("_background_noise_")).expect("mkdir bg");

        let wave: Vec<f32> = (0..16_000)
            .map(|i| 0.3 * (TAU * 440.0 * (i as f32) / 16_000.0).sin())
            .collect();
        for cls in ["yes", "no"] {
            for f in ["train_a.wav", "val_a.wav", "test_a.wav"] {
                crate::write_wav_pcm16(&sc.join(cls).join(f), &wave, 16_000).expect("write wav");
            }
        }
        fs::write(sc.join("validation_list.txt"), "yes/val_a.wav\nno/val_a.wav\n").expect("val");
        fs::write(sc.join("testing_list.txt"), "yes/test_a.wav\nno/test_a.wav\n").expect("test");

        let ds = SpeechCommandsDataset::load(&tmp, 10, 10).expect("load sc");
        let _ = fs::remove_dir_all(&tmp);
        assert_eq!(ds.categories, vec!["no".to_string(), "yes".to_string()]);
        assert_eq!(ds.train.len(), 2);
        assert_eq!(ds.test.len(), 2);
        assert!(ds.train.iter().all(|r| r.rel_path.ends_with("train_a.wav")));
        assert!(ds.test.iter().all(|r| r.rel_path.ends_with("test_a.wav")));
    }

    #[test]
    fn bc_resnet_audio_encoder_forward_and_checkpoint_roundtrip() {
        let device = Device::flex();
        let dim = 64usize;
        let enc = NeuralAudioEncoder::new(dim, &device);
        let mel: Vec<f32> = (0..(2 * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES))
            .map(|i| ((i as f32) * 0.03).sin())
            .collect();
        let out = enc
            .encode_mel_batch(&mel, 2, &device)
            .expect("bc-resnet encode");
        assert_eq!(out.len(), 2 * dim);
        assert!(out.iter().all(|v| v.is_finite()));
        for row in out.chunks_exact(dim) {
            let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "expected unit norm, got {norm}");
        }

        let ckpt = std::env::temp_dir().join(format!(
            "neuroaxis_bc_resnet_test_{}.bpk",
            std::process::id()
        ));
        enc.save_checkpoint(&ckpt).expect("save bc-resnet");
        let reloaded = NeuralAudioEncoder::new(dim, &device)
            .load_checkpoint(&ckpt)
            .expect("load bc-resnet");
        let out2 = reloaded
            .encode_mel_batch(&mel, 2, &device)
            .expect("reloaded encode");
        let _ = fs::remove_file(&ckpt);
        let max_diff = out
            .iter()
            .zip(out2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "roundtrip mismatch: {max_diff}");
    }

    #[test]
    fn spatial_res_se_vision_encoder_forward_and_checkpoint_roundtrip() {
        let device = Device::flex();
        let dim = 64usize;
        let enc = NeuralVisionEncoder::new(dim, &device);
        let chw: Vec<f32> = (0..(2 * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE))
            .map(|i| ((i as f32) * 0.01).cos())
            .collect();
        let out = enc
            .encode_chw_batch(&chw, 2, &device)
            .expect("spatial res-se encode");
        assert_eq!(out.len(), 2 * dim);
        assert!(out.iter().all(|v| v.is_finite()));
        for row in out.chunks_exact(dim) {
            let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "expected unit norm, got {norm}");
        }

        let ckpt = std::env::temp_dir().join(format!(
            "neuroaxis_spatial_resse_vis_test_{}.bpk",
            std::process::id()
        ));
        enc.save_checkpoint(&ckpt).expect("save spatial res-se");
        let reloaded = NeuralVisionEncoder::new(dim, &device)
            .load_checkpoint(&ckpt)
            .expect("load spatial res-se");
        let out2 = reloaded
            .encode_chw_batch(&chw, 2, &device)
            .expect("reloaded vis encode");
        let _ = fs::remove_file(&ckpt);
        let max_diff = out
            .iter()
            .zip(out2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "vision roundtrip mismatch: {max_diff}");
    }

    #[test]
    fn spatial_temporal_predictor_order_sensitive_and_roundtrips_bpk() {
        let device = Device::flex();
        device.seed(51);
        let dim = 64usize;
        let p = SPATIAL_TEMPORAL_PATCHES;
        let c = SPATIAL_TEMPORAL_CHANNELS;
        let enc = SpatialTemporalPredictor::new(dim, &device);
        assert!(enc.param_count() > 1_000_000, "unexpected param count: {}", enc.param_count());

        let mk_frame = |tag: &[u8]| -> Vec<f32> {
            let seed = neuroaxis_core::stable_hash(tag);
            (0..(p * c))
                .map(|i| (((seed.wrapping_add(i as u64).wrapping_mul(6364136223846793005)) >> 48) as f32 / 65536.0) - 0.5)
                .collect()
        };
        let f0 = mk_frame(b"patch_t0");
        let f1 = mk_frame(b"patch_t1");
        let f2 = mk_frame(b"patch_t2");
        let f3 = mk_frame(b"patch_t3");
        let mut fwd = Vec::with_capacity(VIDEO_CLIP_FRAMES * p * c);
        for f in [&f0, &f1, &f2, &f3] {
            fwd.extend_from_slice(f);
        }
        let mut rev = Vec::with_capacity(VIDEO_CLIP_FRAMES * p * c);
        for f in [&f3, &f2, &f1, &f0] {
            rev.extend_from_slice(f);
        }
        let x_fwd = Tensor::<4>::from_data(TensorData::new(fwd, [1, VIDEO_CLIP_FRAMES, p, c]), &device);
        let x_rev = Tensor::<4>::from_data(TensorData::new(rev, [1, VIDEO_CLIP_FRAMES, p, c]), &device);

        let (pred_spat_fwd, pred_z_fwd) = enc.forward_spatial_clip(x_fwd.clone(), None);
        let (_, pred_z_rev) = enc.forward_spatial_clip(x_rev, None);
        assert_eq!(pred_spat_fwd.dims(), [1, p, c]);
        assert_eq!(pred_z_fwd.dims(), [1, dim]);
        let z_fwd = pred_z_fwd.into_data().try_to_vec::<f32>().expect("z_fwd");
        let z_rev = pred_z_rev.into_data().try_to_vec::<f32>().expect("z_rev");
        assert!(z_fwd.iter().all(|v| v.is_finite()));
        let cos_order = cosine_similarity(&z_fwd, &z_rev);
        assert!(
            cos_order < 0.999,
            "forward vs reversed spatial clips must produce distinct predictions, got cos={cos_order:.6}"
        );

        let ckpt = std::env::temp_dir().join(format!(
            "neuroaxis_spatial_temporal_test_{}.bpk",
            std::process::id()
        ));
        enc.save_checkpoint(&ckpt).expect("save spatial temporal");
        let reloaded = SpatialTemporalPredictor::new(dim, &device)
            .load_checkpoint(&ckpt)
            .expect("load spatial temporal");
        let (_, pred_z_fwd2) = reloaded.forward_spatial_clip(x_fwd, None);
        let z_fwd2 = pred_z_fwd2.into_data().try_to_vec::<f32>().expect("z_fwd2");
        let _ = fs::remove_file(&ckpt);
        let _ = fs::remove_file(ckpt.with_extension("meta.json"));
        let max_diff = z_fwd
            .iter()
            .zip(z_fwd2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-4, "spatial temporal roundtrip mismatch: {max_diff}");
    }

    #[test]
    fn v_jepa_future_prediction_decreases_loss() {
        let device = Device::flex().autodiff();
        device.seed(52);
        let dim = 32usize;
        let p = SPATIAL_TEMPORAL_PATCHES;
        let c = SPATIAL_TEMPORAL_CHANNELS;
        let mut enc = SpatialTemporalPredictor::new(dim, &device);
        let mut optim = AdamWConfig::new().init();

        let b = 2usize;
        let mut clip_data = Vec::with_capacity(b * VIDEO_CLIP_FRAMES * p * c);
        let mut act_data = Vec::with_capacity(b * TEMPORAL_VISION_ACTION_DIM);
        let mut target_data = Vec::with_capacity(b * p * c);
        for i in 0..b {
            for t in 0..VIDEO_CLIP_FRAMES {
                let shift = (t as f32) * 0.15 + (i as f32) * 0.25;
                for idx in 0..(p * c) {
                    clip_data.push(((idx as f32 * 0.01 + shift).sin()) * 0.4);
                }
            }
            let shift_next = (VIDEO_CLIP_FRAMES as f32) * 0.15 + (i as f32) * 0.25;
            for idx in 0..(p * c) {
                target_data.push(((idx as f32 * 0.01 + shift_next).sin()) * 0.4);
            }
            for a in 0..TEMPORAL_VISION_ACTION_DIM {
                act_data.push(if a == i % TEMPORAL_VISION_ACTION_DIM { 1.0 } else { 0.0 });
            }
        }

        let x_clips = Tensor::<4>::from_data(TensorData::new(clip_data, [b, VIDEO_CLIP_FRAMES, p, c]), &device);
        let x_acts = Tensor::<2>::from_data(TensorData::new(act_data, [b, TEMPORAL_VISION_ACTION_DIM]), &device);
        let y_next = Tensor::<3>::from_data(TensorData::new(target_data, [b, p, c]), &device);

        let mut first_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        for step in 0..10 {
            let (pred_spat, _) = enc.forward_spatial_clip(x_clips.clone(), Some(x_acts.clone()));
            let loss = (pred_spat - y_next.clone()).abs().mean();
            let lv = loss.clone().into_scalar::<f32>();
            if step == 0 {
                first_loss = lv;
            }
            last_loss = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &enc);
            enc = optim.step(3e-3, enc, grads);
        }
        assert!(last_loss.is_finite());
        assert!(
            last_loss < first_loss,
            "expected SpatialTemporalPredictor L1 loss drop: {first_loss:.4} -> {last_loss:.4}"
        );
    }

    fn write_test_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
        let data_bytes = (samples.len() * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(path, buf).expect("write test wav");
    }

    #[test]
    fn esc50_load_eval_only_dir_loads_only_fold5() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_esc50_eval_only_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let esc_dir = root.join("esc50");
        let audio_dir = esc_dir.join("audio");
        let meta_dir = esc_dir.join("meta");
        fs::create_dir_all(&audio_dir).expect("mkdir audio");
        fs::create_dir_all(&meta_dir).expect("mkdir meta");

        let wav = vec![100i16; 1600];
        let mut csv = String::from("filename,fold,target,category,esc10,src_file,take\n");
        for fold in 1..=5u8 {
            let fname = format!("{fold}-100-A-0.wav");
            if fold == 5 {
                write_test_wav(&audio_dir.join(&fname), 16_000, &wav);
            }
            csv.push_str(&format!("{fname},{fold},0,dog,True,100,A\n"));
        }
        fs::write(meta_dir.join("esc50.csv"), csv).expect("write csv");

        let ds = Esc50Dataset::load_eval_only_dir(&esc_dir).expect("load_eval_only_dir");
        assert!(ds.train.is_empty(), "eval-only loader must never populate train");
        assert_eq!(ds.test.len(), 1, "only fold 5 should be loaded");
        assert_eq!(ds.test[0].fold, 5);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn speech_commands_load_train_val_speaker_disjoint_fallback() {
        let root = std::env::temp_dir().join(format!(
            "neuroaxis_sc_train_val_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let sc_dir = root.join("speech_commands_v2");
        let cls_dir = sc_dir.join("yes");
        fs::create_dir_all(&cls_dir).expect("mkdir yes");

        let wav = vec![100i16; 1600];
        let mut val_speakers = Vec::new();
        let mut train_speakers = Vec::new();
        for i in 0..40usize {
            let spk = format!("spk{i:04}");
            let fname = format!("{spk}_nohash_0.wav");
            write_test_wav(&cls_dir.join(&fname), 16_000, &wav);
            if neuroaxis_core::stable_hash(spk.as_bytes()).is_multiple_of(10) {
                val_speakers.push(spk);
            } else {
                train_speakers.push(spk);
            }
        }
        assert!(!val_speakers.is_empty() && !train_speakers.is_empty());

        // Add a testing_list.txt entry that must always be excluded.
        let test_fname = "testspk_nohash_0.wav";
        write_test_wav(&cls_dir.join(test_fname), 16_000, &wav);
        fs::write(sc_dir.join("testing_list.txt"), format!("yes/{test_fname}\n"))
            .expect("write testing_list");
        // Reference a missing file in validation_list.txt to trigger speaker-disjoint fallback.
        fs::write(sc_dir.join("validation_list.txt"), "yes/missing_nohash_0.wav\n")
            .expect("write validation_list");

        let ds = SpeechCommandsDataset::load_train_val(&root, 100, 100).expect("load_train_val");
        assert!(!ds.train.is_empty());
        assert!(!ds.test.is_empty());

        let speaker_of = |rel: &str| -> String {
            let fname = rel.rsplit('/').next().unwrap_or(rel);
            fname.split("_nohash_").next().unwrap_or(fname).to_string()
        };
        let tr_spks: HashSet<String> = ds.train.iter().map(|r| speaker_of(&r.rel_path)).collect();
        let va_spks: HashSet<String> = ds.test.iter().map(|r| speaker_of(&r.rel_path)).collect();
        assert!(
            tr_spks.is_disjoint(&va_spks),
            "train and val speakers must be disjoint"
        );
        assert!(!tr_spks.contains("testspk") && !va_spks.contains("testspk"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn m84_fsd50k_ssl_decreases_loss_and_preserves_finite_outputs() {
        let device = Device::flex();
        device.seed(84);
        let init = NeuralAudioEncoder::new(64, &device);
        let mut mels = Vec::with_capacity(16);
        for c in 0..16 {
            let mut mel = vec![0.0f32; AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES];
            let freq = 0.25 + (c as f32) * 0.17;
            let band = (c * 2) % AUDIO_MEL_BANDS;
            for m in 0..AUDIO_MEL_BANDS {
                let b_w = (-(((m as f32) - (band as f32)).powi(2)) / 18.0).exp();
                for t in 0..AUDIO_TIME_FRAMES {
                    mel[m * AUDIO_TIME_FRAMES + t] =
                        b_w * ((t as f32) * freq).sin() + 0.05 * ((m + c) as f32).cos();
                }
            }
            mels.push(mel);
        }

        let mut losses = Vec::new();
        let trained =
            pretrain_audio_encoder_fsd50k_ssl(init, &mels, 3, 8, 2e-3, &device, |_, nce, sig, _| {
                losses.push((nce, sig));
            })
            .expect("SSL pretrain succeeds");
        assert_eq!(losses.len(), 3);
        let first_nce = losses[0].0;
        let last_nce = losses[2].0;
        assert!(first_nce.is_finite() && last_nce.is_finite());
        assert!(losses.iter().all(|(_, s)| s.is_finite()));
        assert!(
            last_nce < first_nce,
            "expected NT-Xent loss to decrease: first={first_nce:.4}, last={last_nce:.4}"
        );

        let eval_t = Tensor::<4>::from_data(
            TensorData::new(mels[0].clone(), [1, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES]),
            &device.clone().without_autodiff(),
        );
        let out = trained
            .forward(eval_t)
            .try_into_data()
            .expect("read forward")
            .try_to_vec::<f32>()
            .expect("vec f32");
        assert_eq!(out.len(), 64);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn m75_coalign_batch_schedule_enforces_same_dataset_vs_mixed_batches() {
        let primary_len = 64;
        let secondary_len = 64;
        let batch_size = 16;

        let mut rng_same = 75u64;
        let same_batches = build_coalign_batch_schedule(
            primary_len,
            secondary_len,
            batch_size,
            CoAlignBatching::SameDataset,
            &mut rng_same,
        );
        assert_eq!(same_batches.len(), 8);
        let mut seen_primary = false;
        let mut seen_secondary = false;
        for b in &same_batches {
            assert_eq!(b.len(), batch_size);
            let all_primary = b.iter().all(|&i| i < primary_len);
            let all_secondary = b.iter().all(|&i| i >= primary_len);
            assert!(
                all_primary || all_secondary,
                "SameDataset batch mixed datasets: {b:?}"
            );
            seen_primary |= all_primary;
            seen_secondary |= all_secondary;
        }
        assert!(seen_primary && seen_secondary);

        let mut rng_mixed = 75u64;
        let mixed_batches = build_coalign_batch_schedule(
            primary_len,
            secondary_len,
            batch_size,
            CoAlignBatching::Mixed,
            &mut rng_mixed,
        );
        assert_eq!(mixed_batches.len(), 8);
        let any_mixed = mixed_batches
            .iter()
            .any(|b| b.iter().any(|&i| i < primary_len) && b.iter().any(|&i| i >= primary_len));
        assert!(any_mixed, "Mixed schedule produced no mixed batches");
    }

    #[test]
    fn m75_docci_train_loader_enforces_train_only_and_coco_dhash_dedup() {
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_m75_docci_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        let docci_dir = tmp.join("permissive_vision/images/docci");
        let pd_dir = tmp.join("permissive_vision/images/pd12m");
        fs::create_dir_all(&docci_dir).expect("mkdir docci");
        fs::create_dir_all(&pd_dir).expect("mkdir pd12m");

        let make_img = |path: &Path, seed: u8| {
            let img = image::RgbImage::from_fn(32, 32, |x, y| {
                image::Rgb([
                    ((x as u8).wrapping_mul(seed.wrapping_add(3))) ^ y as u8,
                    (y as u8).wrapping_mul(seed.wrapping_add(7)),
                    seed.wrapping_add((x ^ y) as u8),
                ])
            });
            img.save(path).expect("save img");
        };

        let train_keep = docci_dir.join("train_00001.jpg");
        let train_dup = docci_dir.join("train_00002.jpg");
        let test_skip = docci_dir.join("test_00001.jpg");
        let pd_skip = pd_dir.join("a.jpg");
        make_img(&train_keep, 11);
        make_img(&train_dup, 97);
        make_img(&test_skip, 29);
        make_img(&pd_skip, 53);

        let dup_frame = RgbImageFrame::from_file(&train_dup).expect("load dup");
        let mut coco_hashes = HashSet::new();
        coco_hashes.insert(compute_rgb_dhash(&dup_frame));

        let manifest = [
            r#"{"image":"images/docci/train_00001.jpg","captions":["a red cup on a table"],"source":"docci"}"#,
            r#"{"image":"images/docci/train_00002.jpg","captions":["duplicate coco image"],"source":"docci"}"#,
            r#"{"image":"images/docci/test_00001.jpg","captions":["held out test split"],"source":"docci"}"#,
            r#"{"image":"images/pd12m/a.jpg","captions":["non docci image"],"source":"pd12m"}"#,
        ]
        .join("\n");
        fs::write(tmp.join("permissive_vision/manifest.jsonl"), manifest).expect("write manifest");

        let (records, dhash_excluded) =
            PermissiveVisionDataset::load_docci_train(&tmp, &coco_hashes).expect("load_docci_train");
        let _ = fs::remove_dir_all(&tmp);

        assert_eq!(dhash_excluded, 1);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].filename, "docci:images/docci/train_00001.jpg");
    }

    #[test]
    fn neural_encoders_loads_vision_bind_with_dual_tower_and_dispatches_spatial() {
        let dev = Device::flex();
        let dim = 64usize;
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_test_dual_vb_load_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("create temp dir");

        let dual = VisionDualTowerEncoder::new(dim, &dev);
        let vb = VisionBindModule::new(dim, &dev);
        dual.save_checkpoint(&tmp.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk")))
            .expect("save dual tower");
        vb.save_checkpoint(&tmp.join(format!("{VISION_BIND_CKPT_BASENAME}_{dim}d.bpk")))
            .expect("save vision_bind");

        let encs = NeuralPerceptualEncoders::load_from_checkpoint_dir(&tmp, dim, &dev);
        let _ = fs::remove_dir_all(&tmp);

        assert!(encs.has_vision(), "dual tower must satisfy has_vision()");
        assert!(encs.vision_dual_tower().is_some(), "dual tower must be loaded");
        assert!(
            encs.has_vision_bind(),
            "vision_bind must load when vision_dual is active (no silent bypass)"
        );

        let chw = vec![0.1f32; 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE];
        let (z, sp) = encs
            .encode_chw_batch_with_spatial(&chw, 1)
            .expect("spatial encode ok")
            .expect("spatial encode Some");
        assert_eq!(z.len(), dim);
        assert_eq!(sp.len(), CANVAS_CELLS * SPATIAL_FEAT_DIM);

        let frame = RgbImageFrame {
            width: 16,
            height: 16,
            rgb: vec![128u8; 16 * 16 * 3],
        };
        let emb = encs
            .encode_rgb_frame(&frame)
            .expect("encode_rgb_frame ok")
            .expect("encode_rgb_frame Some");
        assert_eq!(emb.len(), dim);
        assert!(emb.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn live_dual_stream_vision_and_audio_emit_plane1_slots_into_engine() {
        use crate::audio_dual_stream::{
            AudioGateDecision, AudioStreamGateConfig, DualStreamAudioOutput,
            EnvironmentalAudioEncoder,
        };
        use crate::fusion_hygiene::{FusionHygieneAdapter, FusionHygieneConfig, HostFusionHygieneCache};
        use crate::perceptual::VisionFileOrFramePipeline;

        let dev = Device::flex();
        dev.seed(7);
        let dim = 32usize;
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_test_live_slots_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");

        // 1. Dual-stream Vision emits 2 unit slots `[z_sem, z_spat]`.
        let dual = VisionDualTowerEncoder::new(dim, &dev);
        dual.save_checkpoint(&tmp.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk")))
            .expect("save dual tower");
        let audio_a = NeuralAudioEncoder::new(dim, &dev);
        audio_a
            .save_checkpoint(&tmp.join(format!("audio_encoder_{dim}d.bpk")))
            .expect("save audio A");
        let audio_b = EnvironmentalAudioEncoder::new(dim, &dev);
        let encs = NeuralPerceptualEncoders::load_from_checkpoint_dir(&tmp, dim, &dev)
            .with_audio_env(Some(audio_b), Some(AudioStreamGateConfig::default()));
        let _ = fs::remove_dir_all(&tmp);

        let vis_pipe = VisionFileOrFramePipeline::with_neural(encs.clone());
        let rgb = RgbImageFrame {
            width: 16,
            height: 16,
            rgb: vec![96u8; 16 * 16 * 3],
        };
        let vis_frame = vis_pipe.encode_rgb_frame(&rgb, dim).expect("encode rgb");
        assert_eq!(vis_frame.slots.len(), 2, "dual-tower vision must emit [z_sem, z_spat]");
        for s in &vis_frame.slots {
            assert_eq!(s.len(), dim);
            assert!(s.iter().all(|v| v.is_finite()));
            let n = neuroaxis_core::l2_norm(s);
            assert!((n - 1.0).abs() < 1e-3, "slot must be unit norm, got {n}");
        }

        // 2. Dual-stream Audio overlap gate emits 2 unit slots `[speech, env]`.
        let overlap_out = DualStreamAudioOutput {
            fused_embedding: neuroaxis_core::deterministic_unit_vec(1, dim),
            speech_embedding: Some(neuroaxis_core::deterministic_unit_vec(2, dim)),
            env_embedding: Some(neuroaxis_core::deterministic_unit_vec(3, dim)),
            gate: AudioGateDecision {
                speech_activity: 0.9,
                env_activity: 0.9,
                spectral_entropy: 0.5,
                speech_band_ratio: 0.5,
                syllabic_mod: 0.5,
                speech_active: true,
                env_active: true,
                speech_weight: 0.5,
                env_weight: 0.5,
            },
        };
        let aud_slots = overlap_out.plane1_slots();
        assert_eq!(aud_slots.len(), 2);

        // 3. Single-pass audio dual-stream waveform wrapper returns non-empty slots.
        let wave: Vec<f32> = (0..4000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let (a_emb, _, _, a_slots) = encs
            .encode_and_transcribe_waveform_with_slots(&wave, 16_000)
            .expect("audio slots ok")
            .expect("audio slots Some");
        assert_eq!(a_emb.len(), dim);
        assert!(!a_slots.is_empty(), "dual-stream audio must emit >= 1 Plane-1 slot");

        // 4. Feed multi-slot vision frame into CognitiveEngine with FusionHygiene enabled.
        let ws_cfg = crate::model::WorkspaceConfig {
            num_slots: 4,
            dim,
            ..Default::default()
        };
        let model = crate::model::WorkspaceModel::new(&ws_cfg, &dev);
        let mem = neuroaxis_memory::AssociativeMemory::new(dim);
        let fh_cfg = FusionHygieneConfig {
            dim,
            private_dim: 16,
            hidden_dim: 32,
            num_streams: 3,
            ..Default::default()
        };
        let fh_adapter = FusionHygieneAdapter::new(&fh_cfg, &dev);
        let fh_cache = HostFusionHygieneCache::from_module(&fh_adapter).expect("fh cache");
        let mut engine = crate::engine::CognitiveEngine::new(model, mem, ws_cfg, dev)
            .with_fusion_hygiene(fh_cache);
        let tel = engine
            .step(neuroaxis_core::SensoryInput::PerceptualFrame(vis_frame))
            .expect("engine step with multi-slot vision");
        assert!(tel.epistemic_dispersion.is_finite());
    }

    #[test]
    fn spatial_temporal_predictor_interpolates_non_8x8_grids_and_multicrop_caches_rois() {
        let dev = Device::flex();
        let dim = 32usize;

        // 1. SpatialTemporalPredictor handles 8x8, 16x16, and 14x24 grids.
        let stp = SpatialTemporalPredictor::new(dim, &dev);
        for (gh, gw) in [(8usize, 8usize), (16, 16), (14, 24)] {
            let p = gh * gw;
            let x = Tensor::<4>::zeros([1, VIDEO_CLIP_FRAMES, p, SPATIAL_TEMPORAL_CHANNELS], &dev);
            let (_, _, pred_sp, pred_z) = stp.forward_spatial_clip_grid(x, gh, gw, None);
            assert_eq!(pred_sp.dims(), [1, p, SPATIAL_TEMPORAL_CHANNELS]);
            assert_eq!(pred_z.dims(), [1, dim]);
        }

        // 2. NeuralPerceptualEncoders::encode_rgb_frame_multicrop emits aligned slot_boxes and caches ROIs.
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_test_multicrop_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        let dual = VisionDualTowerEncoder::new(dim, &dev);
        dual.save_checkpoint(&tmp.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk")))
            .expect("save dual tower");
        let vb = VisionBindModule::new(dim, &dev);
        vb.save_checkpoint(&tmp.join(format!("{VISION_BIND_CKPT_BASENAME}_{dim}d.bpk")))
            .expect("save vision_bind");
        let encs = NeuralPerceptualEncoders::load_from_checkpoint_dir(&tmp, dim, &dev);
        let _ = fs::remove_dir_all(&tmp);

        let frame = RgbImageFrame {
            width: 320,
            height: 240,
            rgb: vec![110u8; 320 * 240 * 3],
        };
        let rois = vec![
            PixelRect { x: 10, y: 20, w: 64, h: 64 },
            PixelRect { x: 180, y: 100, w: 80, h: 60 },
        ];
        let mc1 = encs
            .encode_rgb_frame_multicrop(&frame, &rois)
            .expect("mc1 ok")
            .expect("mc1 Some");
        assert_eq!(mc1.slots.len(), mc1.slot_boxes.len());
        assert_eq!(mc1.slots.len(), 2 + 2 + 1, "expected [z_sem, z_spat, roi0, roi1, fovea]");
        assert_eq!(mc1.cache_hits, 0);
        assert_eq!(mc1.cache_misses, 2);

        let mc2 = encs
            .encode_rgb_frame_multicrop(&frame, &rois)
            .expect("mc2 ok")
            .expect("mc2 Some");
        assert_eq!(mc2.cache_hits, 2);
        assert_eq!(mc2.cache_misses, 0);

        // 3. SensoryFrame::slot_boxes serde default backwards compatibility.
        let legacy_json = r#"{"modality":"vision","embedding":[1.0,0.0]}"#;
        let decoded: neuroaxis_core::SensoryFrame =
            serde_json::from_str(legacy_json).expect("legacy SensoryFrame deserialize");
        assert!(decoded.slot_boxes.is_empty());
    }

    #[test]
    fn m123_2_encode_chw_batch_with_spatial_hw_256_feeds_bind_slots_grid() {
        let dev = Device::flex();
        let dim = 64;
        let dual = crate::vision_dual_tower::VisionDualTowerEncoder::new(dim, &dev).valid();
        let vb = crate::vision_bind::VisionBindModule::new(dim, &dev).valid();
        let mut encs = NeuralPerceptualEncoders::empty(dim, dev.clone());
        encs.vision_dual = Some(Arc::new(dual));
        encs.vision_input_hw = (256, 256);
        let chw = vec![0.1f32; 3 * 256 * 256];
        let (z, tok, gh, gw) = encs
            .encode_chw_batch_with_spatial_hw(&chw, 1, 256, 256)
            .expect("encode_chw_batch_with_spatial_hw ok")
            .expect("Some");
        assert_eq!(gh, 16);
        assert_eq!(gw, 16);
        assert_eq!(z.len(), dim);
        assert_eq!(
            tok.len(),
            gh * gw * crate::vision_bind::SPATIAL_FEAT_DIM
        );
        let sp_t = Tensor::<3>::from_data(
            TensorData::new(tok, [1, gh * gw, crate::vision_bind::SPATIAL_FEAT_DIM]),
            &dev,
        );
        let bound = vb.binder.bind_slots_grid(sp_t, gh, gw);
        let anchor = bound
            .pooled_anchor
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("anchor vec");
        assert_eq!(anchor.len(), dim);
        assert!(anchor.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn m_speedup_esc50_stratified_loader_matches_full_fold5_selection() {
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_esc50_strat_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let meta_dir = tmp.join("meta");
        let audio_dir = tmp.join("audio");
        fs::create_dir_all(&meta_dir).expect("mkdir meta");
        fs::create_dir_all(&audio_dir).expect("mkdir audio");

        let write_sine_wav = |path: &Path, freq: f32| {
            let sr = 16_000u32;
            let n = 4_000u32;
            let mut bytes = Vec::with_capacity(44 + (n as usize) * 2);
            bytes.extend_from_slice(b"RIFF");
            bytes.extend_from_slice(&(36 + n * 2).to_le_bytes());
            bytes.extend_from_slice(b"WAVEfmt ");
            bytes.extend_from_slice(&16u32.to_le_bytes());
            bytes.extend_from_slice(&1u16.to_le_bytes());
            bytes.extend_from_slice(&1u16.to_le_bytes());
            bytes.extend_from_slice(&sr.to_le_bytes());
            bytes.extend_from_slice(&(sr * 2).to_le_bytes());
            bytes.extend_from_slice(&2u16.to_le_bytes());
            bytes.extend_from_slice(&16u16.to_le_bytes());
            bytes.extend_from_slice(b"data");
            bytes.extend_from_slice(&(n * 2).to_le_bytes());
            for i in 0..n {
                let t = i as f32 / sr as f32;
                let s = ((2.0 * std::f32::consts::PI * freq * t).sin() * 12000.0) as i16;
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            fs::write(path, bytes).expect("write wav");
        };

        let mut csv = String::from("filename,fold,target,category,esc10,src_file,take\n");
        let rows = [
            ("c2_a.wav", 5, 2, "cat", 600.0f32),
            ("c0_a.wav", 5, 0, "dog", 300.0),
            ("c1_a.wav", 5, 1, "rain", 450.0),
            ("c0_b.wav", 5, 0, "dog", 350.0),
            ("c2_b.wav", 5, 2, "cat", 650.0),
            ("c1_b.wav", 5, 1, "rain", 500.0),
            ("train_skip.wav", 1, 0, "dog", 200.0),
        ];
        for (name, fold, tgt, cat, freq) in rows {
            csv.push_str(&format!("{name},{fold},{tgt},{cat},0,1,A\n"));
            if fold == 5 {
                write_sine_wav(&audio_dir.join(name), freq);
            }
        }
        fs::write(meta_dir.join("esc50.csv"), csv).expect("write csv");

        let full = Esc50Dataset::load_eval_only_dir(&tmp).expect("full fold5");
        let strat = Esc50Dataset::load_eval_only_stratified_mels(&tmp, 4).expect("strat 4");
        assert_eq!(full.categories, strat.categories);
        assert_eq!(strat.test.len(), 4);
        // Round-robin over sorted targets 0,1,2 -> c0_a, c1_a, c2_a, c0_b
        let got_names: Vec<&str> = strat.test.iter().map(|r| r.filename.as_str()).collect();
        assert_eq!(got_names, vec!["c0_a.wav", "c1_a.wav", "c2_a.wav", "c0_b.wav"]);
        for rec in &strat.test {
            let full_rec = full
                .test
                .iter()
                .find(|r| r.filename == rec.filename)
                .expect("in full");
            assert_eq!(rec.target, full_rec.target);
            assert_eq!(rec.mel_40x64.len(), full_rec.mel_40x64.len());
            for (a, b) in rec.mel_40x64.iter().zip(full_rec.mel_40x64.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}
