//! Detached pixel-space Rectified-Flow `x`-prediction Imagination Renderer (`M66`, `D-004`, `D-062`).
//!
//! Strictly outside `JEPA-2`'s autodiff graph (frozen encoders run under `without_autodiff()`).
//! Grounded in:
//! - `R-009` (`D-JEPA`): swappable detached decoder recovering pixels from latent slots.
//! - `R-099` / `R-205` (Flow Matching / Rectified Flow): straight-line OT interpolation (`4–8` ODE steps).
//! - `R-157` (`JiT`): `x`-prediction target (`predict_x1`) for low-capacity stability.
//! - `R-206` (SD3): logit-normal timestep sampling concentrating training on mid-noise scales.
//! - `R-209` (`PixelFlow`): end-to-end VAE-free pixel-space flow matching.
//! - `R-208` (MeanFlow, counterpoint): noted as JVP-blocked in `burn`; not used here.
//! - `R-113` (`Orbia`): 3-axis revisit-persistence evaluation protocol.
//!
//! All rendered [`SensoryFrame`] outputs are tagged `is_imagination = true` (`M67`) so they can
//! never leak into `AssociativeMemory`, Hebbian synapses, Hopfield episodes, or Sleep replay.

use std::f32::consts::PI;
use std::path::Path;

use burn::nn::{
    GroupNorm, GroupNormConfig, Linear, LinearConfig, PaddingConfig2d,
    conv::{Conv2d, Conv2dConfig},
};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_core::{
    DecoderChannelKind, DecoderId, ModalityId, RoutedOutputPacket, SensoryFrame,
    cosine_similarity, l2_normalize,
};
use serde::{Deserialize, Serialize};

use crate::engine::CognitiveEngine;
use crate::model::WorkspaceError;
use crate::neural_encoders::VISION_INPUT_SIZE;
use crate::output_pipeline::RoutedDecoder;

/// Spatial map channels exposed by `NeuralVisionEncoder::forward_with_spatial_map` (`[B, 320, 8, 8]`).
pub const IMAGINATION_SPATIAL_CHANNELS: usize = 320;
/// Spatial map resolution (`8x8`) exposed by `NeuralVisionEncoder::forward_with_spatial_map`.
pub const IMAGINATION_SPATIAL_SIZE: usize = 8;
/// Default number of straight-line Rectified-Flow Euler ODE steps (`R-205`).
pub const DEFAULT_FLOW_STEPS: usize = 8;

/// Conditioning arm for `M66` controlled A/B comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImaginationCondArm {
    /// Arm A: Plane-1 `512d` latent vector only.
    Plane1Only,
    /// Arm B: Plane-1 `512d` + read-only Plane-2 `[320, 8, 8]` spatial tap fused at the `8x8` bottleneck.
    Plane1PlusSpatialTap,
}

impl ImaginationCondArm {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plane1Only => "arm_a_plane1_only",
            Self::Plane1PlusSpatialTap => "arm_b_plane1_plus_spatial_tap",
        }
    }

    pub fn checkpoint_filename(self, dim: usize) -> String {
        match self {
            Self::Plane1Only => format!("imagination_arm_a_{dim}d.bpk"),
            Self::Plane1PlusSpatialTap => format!("imagination_arm_b_{dim}d.bpk"),
        }
    }
}

/// Metrics for one renderer arm on one benchmark split (`M66` Step 0 + A/B gate).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M66BenchArmReport {
    pub arm_name: String,
    pub samples: usize,
    /// Cycle cosine: `cos(VisionEncoder(render(z)), z)`.
    pub cycle_cos: f32,
    /// Peak signal-to-noise ratio (dB) on `[0, 1]` CHW RGB.
    pub psnr_db: f32,
    /// Mean luminance-contrast-structure similarity index on `[0, 1]` CHW RGB.
    pub ssim: f32,
    /// Orbia-style revisit consistency cosine across repeated renders of the same pose/scene (`R-113`).
    pub orbia_revisit_cos: f32,
    /// Mean rendering latency per frame (milliseconds).
    pub ms_per_frame: f32,
    /// Trainable parameter count (`0` for trivial baselines).
    pub param_count: usize,
}

/// Full `M66` benchmark report comparing trivial baselines and trained arms.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M66BenchReport {
    pub vision_encoder_note: String,
    pub frozen_hashes_unchanged: bool,
    pub coco_val: Vec<M66BenchArmReport>,
    pub simworld2d: Vec<M66BenchArmReport>,
}

/// Computes PSNR (dB) between two `[0, 1]` CHW RGB images of equal length.
pub fn compute_psnr_db(a_chw: &[f32], b_chw: &[f32]) -> f32 {
    let n = a_chw.len().min(b_chw.len());
    if n == 0 {
        return 0.0;
    }
    let mse: f64 = a_chw[..n]
        .iter()
        .zip(b_chw[..n].iter())
        .map(|(&x, &y)| {
            let d = (x.clamp(0.0, 1.0) - y.clamp(0.0, 1.0)) as f64;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    if mse <= 1e-10 {
        return 99.0;
    }
    (-10.0 * mse.log10()) as f32
}

/// Computes global-patch-averaged SSIM across RGB channels for `[0, 1]` CHW images (`3 x H x W`).
/// Uses `8x8` non-overlapping spatial blocks (fast, deterministic, pure Rust).
pub fn compute_ssim(a_chw: &[f32], b_chw: &[f32], h: usize, w: usize) -> f32 {
    let plane = h.saturating_mul(w);
    if plane == 0 || a_chw.len() < 3 * plane || b_chw.len() < 3 * plane {
        return 0.0;
    }
    let c1 = (0.01_f64).powi(2);
    let c2 = (0.03_f64).powi(2);
    let block = 8usize.min(h).min(w).max(1);
    let mut sum = 0.0_f64;
    let mut count = 0usize;

    for ch in 0..3usize {
        let base = ch * plane;
        let mut y = 0usize;
        while y + block <= h {
            let mut x = 0usize;
            while x + block <= w {
                let mut mx = 0.0_f64;
                let mut my = 0.0_f64;
                let n = (block * block) as f64;
                for dy in 0..block {
                    let row = base + (y + dy) * w + x;
                    for dx in 0..block {
                        mx += a_chw[row + dx].clamp(0.0, 1.0) as f64;
                        my += b_chw[row + dx].clamp(0.0, 1.0) as f64;
                    }
                }
                mx /= n;
                my /= n;
                let mut vx = 0.0_f64;
                let mut vy = 0.0_f64;
                let mut cov = 0.0_f64;
                for dy in 0..block {
                    let row = base + (y + dy) * w + x;
                    for dx in 0..block {
                        let dx_v = a_chw[row + dx].clamp(0.0, 1.0) as f64 - mx;
                        let dy_v = b_chw[row + dx].clamp(0.0, 1.0) as f64 - my;
                        vx += dx_v * dx_v;
                        vy += dy_v * dy_v;
                        cov += dx_v * dy_v;
                    }
                }
                vx /= n;
                vy /= n;
                cov /= n;
                let num = (2.0 * mx * my + c1) * (2.0 * cov + c2);
                let den = (mx * mx + my * my + c1) * (vx + vy + c2);
                if den > 0.0 {
                    sum += num / den;
                    count += 1;
                }
                x += block;
            }
            y += block;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / (count as f64)) as f32
    }
}

/// Trivial baseline renderer #1: always emits the pixelwise mean image of the reference bank.
#[derive(Debug, Clone)]
pub struct TrivialMeanRenderer {
    pub mean_chw: Vec<f32>,
}

impl TrivialMeanRenderer {
    pub fn fit(frames_chw: &[Vec<f32>]) -> Self {
        let len = frames_chw.first().map(|v| v.len()).unwrap_or(0);
        if frames_chw.is_empty() || len == 0 {
            return Self {
                mean_chw: vec![0.5; 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE],
            };
        }
        let mut acc = vec![0.0_f64; len];
        for f in frames_chw {
            for (dst, &v) in acc.iter_mut().zip(f.iter()) {
                *dst += v.clamp(0.0, 1.0) as f64;
            }
        }
        let inv = 1.0 / (frames_chw.len() as f64);
        Self {
            mean_chw: acc.into_iter().map(|v| (v * inv) as f32).collect(),
        }
    }

    pub fn render(&self) -> &[f32] {
        &self.mean_chw
    }
}

/// Trivial baseline renderer #2: retrieves the nearest reference frame by `VisionEncoder` cosine.
#[derive(Debug, Clone)]
pub struct TrivialNearestNeighborRenderer {
    embs: Vec<Vec<f32>>,
    frames_chw: Vec<Vec<f32>>,
}

impl TrivialNearestNeighborRenderer {
    pub fn new(embs: Vec<Vec<f32>>, frames_chw: Vec<Vec<f32>>) -> Self {
        Self { embs, frames_chw }
    }

    /// Retrieves the closest frame in the bank, optionally excluding `exclude_idx` (leave-one-out).
    pub fn render(&self, query_z: &[f32], exclude_idx: Option<usize>) -> &[f32] {
        let mut best_idx = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        for (i, emb) in self.embs.iter().enumerate() {
            if exclude_idx == Some(i) {
                continue;
            }
            let s = cosine_similarity(query_z, emb);
            if s > best_sim {
                best_sim = s;
                best_idx = i;
            }
        }
        &self.frames_chw[best_idx]
    }
}

/// Nearest-neighbor 2× spatial upsampling in pure Burn ops (portable across Vulkan/ROCm/Metal/flex).
fn upsample2x_nearest(x: Tensor<4>) -> Tensor<4> {
    let [b, c, h, w] = x.dims();
    x.reshape([b, c, h, 1, w, 1])
        .repeat_dim(3, 2)
        .repeat_dim(5, 2)
        .reshape([b, c, h * 2, w * 2])
}

/// Sinusoidal timestep embedding `[B] -> [B, out_dim]` computed purely on GPU (no host sync).
fn sinusoidal_time_emb(t: &Tensor<1>, out_dim: usize, device: &Device) -> Tensor<2> {
    let [b] = t.dims();
    let half = (out_dim / 2).max(1);
    let cos_dim = out_dim - half;
    let freqs_sin: Vec<f32> = (0..half)
        .map(|i| (-(i as f32) * (10_000.0_f32.ln()) / (half as f32)).exp() * 2.0 * PI)
        .collect();
    let f_sin = Tensor::<2>::from_data(TensorData::new(freqs_sin, [1, half]), device);
    let ang_sin = t.clone().reshape([b, 1]) * f_sin;
    if cos_dim == half {
        Tensor::cat(vec![ang_sin.clone().sin(), ang_sin.cos()], 1)
    } else {
        let freqs_cos: Vec<f32> = (0..cos_dim)
            .map(|i| (-(i as f32) * (10_000.0_f32.ln()) / (half as f32)).exp() * 2.0 * PI)
            .collect();
        let f_cos = Tensor::<2>::from_data(TensorData::new(freqs_cos, [1, cos_dim]), device);
        let ang_cos = t.clone().reshape([b, 1]) * f_cos;
        Tensor::cat(vec![ang_sin.sin(), ang_cos.cos()], 1)
    }
}

/// Deterministic Box-Muller standard normal vector (for reproducible Euler flow sampling).
fn deterministic_randn(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u01 = || -> f32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        u.clamp(1e-6, 1.0 - 1e-6)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        out.push(r * theta.cos());
        if out.len() < len {
            out.push(r * theta.sin());
        }
    }
    out
}

/// Samples `b` timesteps `t in (0.001, 0.999)` from a logit-normal distribution (`R-206`, SD3).
pub fn sample_logit_normal_timesteps(b: usize, seed: u64) -> Vec<f32> {
    deterministic_randn(b, seed)
        .into_iter()
        .map(|g| (1.0 / (1.0 + (-g).exp())).clamp(0.001, 0.999))
        .collect()
}

/// FiLM-conditioned residual block (`GroupNorm -> SiLU -> Conv -> FiLM -> GroupNorm -> SiLU -> Conv`).
#[derive(Module, Debug)]
struct FilmResBlock {
    norm1: GroupNorm,
    conv1: Conv2d,
    film: Linear,
    norm2: GroupNorm,
    conv2: Conv2d,
    skip: Option<Conv2d>,
    out_ch: usize,
}

impl FilmResBlock {
    fn new(in_ch: usize, out_ch: usize, cond_dim: usize, device: &Device) -> Self {
        let g1 = 8usize.min(in_ch).max(1);
        let g2 = 8usize.min(out_ch).max(1);
        let skip = if in_ch != out_ch {
            Some(Conv2dConfig::new([in_ch, out_ch], [1, 1]).init(device))
        } else {
            None
        };
        Self {
            norm1: GroupNormConfig::new(g1, in_ch).init(device),
            conv1: Conv2dConfig::new([in_ch, out_ch], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            film: LinearConfig::new(cond_dim, out_ch * 2).init(device),
            norm2: GroupNormConfig::new(g2, out_ch).init(device),
            conv2: Conv2dConfig::new([out_ch, out_ch], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            skip,
            out_ch,
        }
    }

    fn forward(&self, x: Tensor<4>, cond: Tensor<2>) -> Tensor<4> {
        let [b, _, _, _] = x.dims();
        let h = activation::silu(self.norm1.forward(x.clone()));
        let h = self.conv1.forward(h);
        let ss = self.film.forward(cond);
        let scale = ss
            .clone()
            .slice([0..b, 0..self.out_ch])
            .reshape([b, self.out_ch, 1, 1]);
        let shift = ss
            .slice([0..b, self.out_ch..(self.out_ch * 2)])
            .reshape([b, self.out_ch, 1, 1]);
        let h = self.norm2.forward(h) * (scale + 1.0) + shift;
        let h = self.conv2.forward(activation::silu(h));
        let res = match &self.skip {
            Some(s) => s.forward(x),
            None => x,
        };
        res + h
    }
}

/// Compact `~10–14M`-parameter detached pixel-space Rectified-Flow `x`-prediction UNet (`M66`).
#[derive(Module, Debug)]
pub struct ImaginationRenderer {
    cond_fc1: Linear,
    cond_fc2: Linear,
    stem: Conv2d,
    // Encoder: 128 -> 64 -> 32 -> 16 -> 8
    enc1: FilmResBlock,
    down1: Conv2d,
    enc2: FilmResBlock,
    down2: Conv2d,
    enc3: FilmResBlock,
    down3: Conv2d,
    enc4: FilmResBlock,
    down4: Conv2d,
    // Bottleneck at 8x8 (optional Plane-2 `[320, 8, 8]` spatial tap projection for Arm B)
    spatial_proj: Option<Conv2d>,
    mid1: FilmResBlock,
    mid2: FilmResBlock,
    // Decoder: 8 -> 16 -> 32 -> 64 -> 128
    dec4: FilmResBlock,
    dec3: FilmResBlock,
    dec2: FilmResBlock,
    dec1: FilmResBlock,
    head_norm: GroupNorm,
    head: Conv2d,
    latent_dim: usize,
    cond_dim: usize,
    has_spatial_tap: bool,
}

impl ImaginationRenderer {
    /// Builds a new `ImaginationRenderer` for the given `latent_dim` (`512`) and conditioning arm.
    /// Channel widths `(64, 128, 192, 256)` yield `~11–12M` parameters (compact, fits `< 1 GiB` train VRAM).
    pub fn new(latent_dim: usize, arm: ImaginationCondArm, device: &Device) -> Self {
        let cond_dim = 256usize;
        let has_spatial_tap = matches!(arm, ImaginationCondArm::Plane1PlusSpatialTap);
        let spatial_proj = has_spatial_tap
            .then(|| Conv2dConfig::new([IMAGINATION_SPATIAL_CHANNELS, 320], [1, 1]).init(device));
        Self {
            cond_fc1: LinearConfig::new(latent_dim + cond_dim, cond_dim).init(device),
            cond_fc2: LinearConfig::new(cond_dim, cond_dim).init(device),
            stem: Conv2dConfig::new([3, 64], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            enc1: FilmResBlock::new(64, 64, cond_dim, device),
            down1: Conv2dConfig::new([64, 64], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            enc2: FilmResBlock::new(64, 128, cond_dim, device),
            down2: Conv2dConfig::new([128, 128], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            enc3: FilmResBlock::new(128, 192, cond_dim, device),
            down3: Conv2dConfig::new([192, 192], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            enc4: FilmResBlock::new(192, 320, cond_dim, device),
            down4: Conv2dConfig::new([320, 320], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            spatial_proj,
            mid1: FilmResBlock::new(320, 320, cond_dim, device),
            mid2: FilmResBlock::new(320, 320, cond_dim, device),
            dec4: FilmResBlock::new(320 + 320, 192, cond_dim, device),
            dec3: FilmResBlock::new(192 + 192, 128, cond_dim, device),
            dec2: FilmResBlock::new(128 + 128, 64, cond_dim, device),
            dec1: FilmResBlock::new(64 + 64, 64, cond_dim, device),
            head_norm: GroupNormConfig::new(8, 64).init(device),
            head: Conv2dConfig::new([64, 3], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            latent_dim,
            cond_dim,
            has_spatial_tap,
        }
    }

    pub fn arm(&self) -> ImaginationCondArm {
        if self.has_spatial_tap {
            ImaginationCondArm::Plane1PlusSpatialTap
        } else {
            ImaginationCondArm::Plane1Only
        }
    }

    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    /// Predicts straight-line Rectified-Flow velocity `v = x_1 - eps` (`[B, 3, H, W]`) from
    /// noisy `x_t = (1-t)*eps + t*x_1`, timestep `t in [0, 1]`, Plane-1 latent `z_512`, and
    /// optional Plane-2 `[B, 320, 8, 8]` tap (`R-205`).
    pub fn predict_velocity(
        &self,
        x_t: Tensor<4>,
        t: Tensor<1>,
        z_512: Tensor<2>,
        spatial_8x8: Option<Tensor<4>>,
    ) -> Tensor<4> {
        let device = x_t.device();
        let t_emb = sinusoidal_time_emb(&t, self.cond_dim, &device);
        let cond_in = Tensor::cat(vec![z_512, t_emb], 1);
        let cond = self.cond_fc2.forward(activation::silu(self.cond_fc1.forward(cond_in)));

        let h1 = self.enc1.forward(self.stem.forward(x_t), cond.clone()); // 128
        let h2 = self.enc2.forward(self.down1.forward(h1.clone()), cond.clone()); // 64
        let h3 = self.enc3.forward(self.down2.forward(h2.clone()), cond.clone()); // 32
        let h4 = self.enc4.forward(self.down3.forward(h3.clone()), cond.clone()); // 16
        let mut mid = self.down4.forward(h4.clone()); // 8
        if let (Some(proj), Some(sp)) = (&self.spatial_proj, spatial_8x8) {
            mid = mid + proj.forward(sp);
        }
        let mid = self.mid2.forward(self.mid1.forward(mid, cond.clone()), cond.clone());

        let u4 = Tensor::cat(vec![upsample2x_nearest(mid), h4], 1);
        let d4 = self.dec4.forward(u4, cond.clone());
        let u3 = Tensor::cat(vec![upsample2x_nearest(d4), h3], 1);
        let d3 = self.dec3.forward(u3, cond.clone());
        let u2 = Tensor::cat(vec![upsample2x_nearest(d3), h2], 1);
        let d2 = self.dec2.forward(u2, cond.clone());
        let u1 = Tensor::cat(vec![upsample2x_nearest(d2), h1], 1);
        let d1 = self.dec1.forward(u1, cond);
        self.head.forward(activation::silu(self.head_norm.forward(d1)))
    }

    /// Computes exact Rectified-Flow velocity-prediction MSE loss (`R-205`) on a clean batch `x1`
    /// in `[0, 1]` (`[B, 3, H, W]`) with uniform `t in [0, 1]` (eliminates skip-connection shortcut
    /// and `t = 0.0` out-of-distribution gap).
    pub fn rectified_flow_loss(
        &self,
        x1_01: Tensor<4>,
        z_512: Tensor<2>,
        spatial_8x8: Option<Tensor<4>>,
        _seed: u64,
    ) -> Tensor<1> {
        let device = x1_01.device();
        let [b, c, h, w] = x1_01.dims();
        let x1 = x1_01 * 2.0 - 1.0;
        let eps = Tensor::<4>::random(
            [b, c, h, w],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let t_1d = Tensor::<1>::random(
            [b],
            burn::tensor::Distribution::Uniform(0.0, 1.0),
            &device,
        );
        let t_4d = t_1d.clone().reshape([b, 1, 1, 1]);
        let x_t = eps.clone() * (t_4d.clone() * -1.0 + 1.0) + x1.clone() * t_4d;
        let v_target = x1 - eps;
        let v_pred = self.predict_velocity(x_t, t_1d, z_512, spatial_8x8);
        let diff = v_pred - v_target;
        (diff.clone() * diff).mean()
    }

    /// Generates a single `[0, 1]` CHW RGB image (`3 x size x size`) using straight-line Euler ODE steps (`R-205`).
    pub fn sample_euler(
        &self,
        z_512: &[f32],
        spatial_8x8: Option<&[f32]>,
        size: usize,
        steps: usize,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if z_512.len() != self.latent_dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {}-dim latent, got {}",
                self.latent_dim,
                z_512.len()
            )));
        }
        let n_steps = steps.max(1);
        let infer_dev = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_dev);
        let z_norm = l2_normalize(z_512);
        let z_t = Tensor::<2>::from_data(TensorData::new(z_norm, [1, self.latent_dim]), &infer_dev);
        let sp_t = match spatial_8x8 {
            Some(sp) if self.has_spatial_tap => {
                let expected = IMAGINATION_SPATIAL_CHANNELS
                    * IMAGINATION_SPATIAL_SIZE
                    * IMAGINATION_SPATIAL_SIZE;
                if sp.len() != expected {
                    return Err(WorkspaceError::InvalidConfig(format!(
                        "expected {expected} spatial tap floats, got {}",
                        sp.len()
                    )));
                }
                Some(Tensor::<4>::from_data(
                    TensorData::new(
                        sp.to_vec(),
                        [
                            1,
                            IMAGINATION_SPATIAL_CHANNELS,
                            IMAGINATION_SPATIAL_SIZE,
                            IMAGINATION_SPATIAL_SIZE,
                        ],
                    ),
                    &infer_dev,
                ))
            }
            _ => None,
        };

        let init = deterministic_randn(3 * size * size, seed);
        let mut x = Tensor::<4>::from_data(TensorData::new(init, [1, 3, size, size]), &infer_dev);
        let dt = 1.0_f32 / (n_steps as f32);
        for s in 0..n_steps {
            let t_val = (s as f32) * dt;
            let t_1d = Tensor::<1>::from_data(TensorData::new(vec![t_val], [1]), &infer_dev);
            let v_hat = valid.predict_velocity(x.clone(), t_1d, z_t.clone(), sp_t.clone());
            x = x + v_hat * dt;
        }
        let raw = x
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok(raw
            .into_iter()
            .map(|v| ((v + 1.0) * 0.5).clamp(0.0, 1.0))
            .collect())
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// [`RoutedDecoder`] wrapper exposing [`ImaginationRenderer`] through `DecoderRegistry`.
/// Every emitted [`SensoryFrame`] is explicitly tagged `is_imagination = true` (`M67`).
pub struct ImaginationRoutedDecoder {
    id: DecoderId,
    channel: DecoderChannelKind,
    renderer: ImaginationRenderer,
    device: Device,
    steps: usize,
    pub last_rendered_frame: Option<SensoryFrame>,
}

impl ImaginationRoutedDecoder {
    pub fn new(id: impl Into<String>, renderer: ImaginationRenderer, device: Device) -> Self {
        Self {
            id: DecoderId(id.into()),
            channel: DecoderChannelKind::Custom("vision_imagination".to_string()),
            renderer,
            device,
            steps: DEFAULT_FLOW_STEPS,
            last_rendered_frame: None,
        }
    }
}

impl RoutedDecoder for ImaginationRoutedDecoder {
    fn decoder_id(&self) -> &DecoderId {
        &self.id
    }

    fn channel_kind(&self) -> DecoderChannelKind {
        self.channel.clone()
    }

    fn on_routed(&mut self, packet: &RoutedOutputPacket, engine: &CognitiveEngine) {
        let z = engine.workspace_summary();
        if z.len() != self.renderer.latent_dim() {
            return;
        }
        if let Ok(chw) = self.renderer.sample_euler(
            z,
            None,
            VISION_INPUT_SIZE,
            self.steps,
            packet.thought.epoch,
            &self.device,
        ) {
            self.last_rendered_frame = Some(
                SensoryFrame {
                    modality: ModalityId::vision(),
                    embedding: l2_normalize(z),
                    raw_features: Some(chw),
                    text: None,
                    salience: 0.5,
                    source_summary: Some(format!("imagination_render_e{}", packet.thought.epoch)),
                    is_imagination: true,
                }
                .with_imagination(true),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::{AdamWConfig, GradientsParams};
    use neuroaxis_core::deterministic_unit_vec;

    #[test]
    fn psnr_and_ssim_sanity() {
        let h = 16usize;
        let w = 16usize;
        let n = 3 * h * w;
        let a: Vec<f32> = (0..n).map(|i| ((i % 32) as f32) / 31.0).collect();
        let b: Vec<f32> = a.iter().map(|v| 1.0 - v).collect();
        assert!(compute_psnr_db(&a, &a) >= 90.0);
        assert!((compute_ssim(&a, &a, h, w) - 1.0).abs() < 1e-4);
        assert!(compute_psnr_db(&a, &b) < 15.0);
        assert!(compute_ssim(&a, &b, h, w) < 0.2);
    }

    #[test]
    fn imagination_renderer_arm_a_and_arm_b_forward_and_sample_finite() {
        let device = Device::flex();
        device.seed(66);
        let dim = 64usize;
        let z = deterministic_unit_vec(123, dim);
        let arm_a = ImaginationRenderer::new(dim, ImaginationCondArm::Plane1Only, &device);
        let arm_b =
            ImaginationRenderer::new(dim, ImaginationCondArm::Plane1PlusSpatialTap, &device);
        assert!(arm_a.num_params() > 10_000_000 && arm_a.num_params() < 15_000_000,
            "Arm A params {} out of 10-15M range", arm_a.num_params());
        assert!(arm_b.num_params() > arm_a.num_params());

        let img_a = arm_a
            .sample_euler(&z, None, 32, 2, 1, &device)
            .expect("arm_a sample");
        assert_eq!(img_a.len(), 3 * 32 * 32);
        assert!(img_a.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        let sp = vec![0.1_f32; IMAGINATION_SPATIAL_CHANNELS * IMAGINATION_SPATIAL_SIZE * IMAGINATION_SPATIAL_SIZE];
        let img_b = arm_b
            .sample_euler(&z, Some(&sp), VISION_INPUT_SIZE, 1, 1, &device)
            .expect("arm_b sample");
        assert_eq!(img_b.len(), 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
        assert!(img_b.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn imagination_renderer_loss_decreases_on_synthetic_batch() {
        let dev = Device::flex().autodiff();
        dev.seed(7);
        let dim = 32usize;
        let mut model = ImaginationRenderer::new(dim, ImaginationCondArm::Plane1Only, &dev);
        let mut optim = AdamWConfig::new().init();
        let x1 = Tensor::<4>::from_data(TensorData::new(vec![0.8_f32; 3 * 32 * 32], [1, 3, 32, 32]), &dev);
        let z = Tensor::<2>::from_data(
            TensorData::new(deterministic_unit_vec(9, dim), [1, dim]),
            &dev,
        );
        let mut first = 0.0_f32;
        let mut last = 0.0_f32;
        for step in 0..8u64 {
            let loss = model.rectified_flow_loss(x1.clone(), z.clone(), None, 42 + step);
            let lv = loss.clone().into_scalar::<f32>();
            if step == 0 {
                first = lv;
            }
            last = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(2e-3, model, grads);
        }
        assert!(last.is_finite() && last < first, "expected loss drop: {first:.4} -> {last:.4}");
    }

    #[test]
    fn imagination_renderer_reconstructs_synthetic_target() {
        let dev = Device::flex().autodiff();
        dev.seed(123);
        let dim = 32usize;
        let sz = 32usize;
        let area = sz * sz;
        let mut target = vec![0.0_f32; 3 * area];
        for y in 0..sz {
            for x in 0..sz {
                let idx = y * sz + x;
                target[idx] = (x as f32) / ((sz - 1) as f32);
                target[area + idx] = (y as f32) / ((sz - 1) as f32);
                target[2 * area + idx] = 0.25;
            }
        }
        let mut model = ImaginationRenderer::new(dim, ImaginationCondArm::Plane1Only, &dev);
        let mut optim = AdamWConfig::new().init();
        let b = 4usize;
        let x1_batch: Vec<f32> = std::iter::repeat_n(target.iter().copied(), b)
            .flatten()
            .collect();
        let z_vec = deterministic_unit_vec(19, dim);
        let z_batch: Vec<f32> = std::iter::repeat_n(z_vec.iter().copied(), b)
            .flatten()
            .collect();
        let x1 = Tensor::<4>::from_data(TensorData::new(x1_batch, [b, 3, sz, sz]), &dev);
        let z = Tensor::<2>::from_data(TensorData::new(z_batch, [b, dim]), &dev);

        let mut first_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        for step in 0..50u64 {
            let loss = model.rectified_flow_loss(x1.clone(), z.clone(), None, step);
            let lv = loss.clone().into_scalar::<f32>();
            if step == 0 {
                first_loss = lv;
            }
            last_loss = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(1e-3, model, grads);
        }
        let recon = model
            .sample_euler(&z_vec, None, sz, 8, 777, &dev)
            .expect("euler sample");
        assert!(recon.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let psnr = compute_psnr_db(&recon, &target);
        let rmin = recon.iter().copied().fold(f32::INFINITY, f32::min);
        let rmax = recon.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let rmean = recon.iter().sum::<f32>() / (recon.len() as f32);
        assert!(
            psnr > 14.0,
            "expected synthetic reconstruction PSNR > 14.0 dB, got {psnr:.2} dB (loss {first_loss:.4} -> {last_loss:.4}, recon min={rmin:.3} max={rmax:.3} mean={rmean:.3})"
        );
    }
}
