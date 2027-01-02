//! Milestone 120 (`VISION-6`): Compact Vision Dual-Tower (Spatial `I-JEPA` + Semantic `SigLIP`)
//! with `M119` fusion hygiene (`RMSNorm` + learnable `α_k` gains + branch dropout + `z_shared`/`z_private`
//! decorrelation).
//!
//! Architecture (`~12.5M` params total, `<= 80 MiB` FP32):
//! - **Tower 1 (`ConvNeXtPicoTower`, `~6.0M` params):** 4-stage depthwise-separable ConvNeXt-Pico
//!   with Squeeze-and-Excitation + 2D Haar spatial pyramid (`[B, 3, 128, 128] -> [B, 320, 8, 8]`).
//! - **Tower 2 (`IJepaSpatialTower`, `~5.5M` params, `R-278`):** `16×16` patch stem (`64` tokens) +
//!   6-layer Pre-LN Transformer (`d=256, h=4, ff=1024`) + training-only `IJepaPredictor` trained on
//!   unlabeled `PD12M` CC0 images + `SimWorld2D` RGB frames via multi-block masked latent prediction.
//! - **Fusion Head (`DualTowerFusionHead`, `~1.0M` params, `M119`):** per-tower `RMSNorm` + learnable
//!   positive scalar gains `α_k`, branch dropout (`p=0.20`), `z_shared` (`512d`, unit-norm) and
//!   decorrelated `z_private` (`128d`) with reconstruction head.
//!
//! Stage 2 aligns `z_shared` to precomputed frozen text target embeddings
//! (`0.75 * ContextualTextEncoder + 0.25 * DefinitionProjector`) using numerically stable
//! **SigLIP pairwise sigmoid loss (`R-277`)** + NegCLIP hard negatives + `SIGReg` + `z_shared`/`z_private`
//! decorrelation, leaving `grounding_512d.bpk`, `contextual_text_512d.bpk`, and `audio_encoder_512d.bpk`
//! 100% frozen (`0.00 pp` audio/text regression).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::module::Param;
use burn::nn::{
    GroupNorm, GroupNormConfig, Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    PaddingConfig2d,
    conv::{Conv2d, Conv2dConfig},
};
use burn::optim::GradientsParams;
use burn::prelude::*;
use burn::tensor::{DType, Int, TensorData, activation};
use neuroaxis_core::cosine_similarity;
use neuroaxis_grounding::init_fp32_master_adamw;
use serde::{Deserialize, Serialize};

use crate::fusion_hygiene::{
    DEFAULT_ALPHA_MAX, DEFAULT_ALPHA_MIN, DEFAULT_PRIVATE_DIM, DEFAULT_RMS_EPS, alpha_from_raw,
    raw_from_alpha, rms_normalize_tensor,
};
use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::neural_encoders::{
    FlickrImageRecord, VISION_INPUT_SIZE, augment_vision_batch_hw, hwc_f32_to_chw_into,
    rgb_u8_hwc_to_chw_hw_into,
};
use crate::perceptual::{RgbImageFrame, resize_letterbox_area_rgb};
use crate::world_model::compute_correlated_sigreg_loss;

pub const VISION_DUAL_TOWER_CKPT_BASENAME: &str = "vision_dual_tower";
pub const DUAL_TOWER_SPATIAL_CHANNELS: usize = 320;
pub const DUAL_TOWER_SPATIAL_GRID: usize = 8;
pub const DUAL_TOWER_PATCH_TOKENS: usize = DUAL_TOWER_SPATIAL_GRID * DUAL_TOWER_SPATIAL_GRID; // 64
pub const IJEPA_D_MODEL: usize = 256;
pub const IJEPA_N_HEADS: usize = 4;
pub const IJEPA_N_LAYERS: usize = 6;
pub const IJEPA_D_FF: usize = 1024;
pub const IJEPA_PRED_D_MODEL: usize = 192;
pub const IJEPA_PRED_N_HEADS: usize = 4;
pub const IJEPA_PRED_N_LAYERS: usize = 2;
pub const IJEPA_PRED_D_FF: usize = 512;

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn rand_f32(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

fn shuffle_indices(indices: &mut [usize], rng: &mut u64) {
    for i in (1..indices.len()).rev() {
        let j = (next_u64(rng) as usize) % (i + 1);
        indices.swap(i, j);
    }
}

fn groups_for(ch: usize) -> usize {
    for g in [16usize, 8, 4, 2, 1] {
        if ch >= g * 8 && ch.is_multiple_of(g) {
            return g;
        }
    }
    1
}

/// Builds isotropic normalized `(x, y)` coordinates in `[-1, 1]` for a `grid_h x grid_w`
/// patch grid (longest side spans `[-1, 1]` so aspect ratio is preserved for 2D RoPE).
pub fn build_2d_grid_coords_xy(grid_h: usize, grid_w: usize) -> Vec<(f32, f32)> {
    let gh = grid_h.max(1);
    let gw = grid_w.max(1);
    let half_max = 0.5 * (gh.max(gw) as f32);
    let half_h = 0.5 * (gh as f32);
    let half_w = 0.5 * (gw as f32);
    let mut out = Vec::with_capacity(gh * gw);
    for gy in 0..gh {
        let cy = ((gy as f32 + 0.5) - half_h) / half_max;
        for gx in 0..gw {
            let cx = ((gx as f32 + 0.5) - half_w) / half_max;
            out.push((cx, cy));
        }
    }
    out
}

/// Builds parameter-free 2D RoPE `(cos, sin)` tensors of shape `[1, 1, seq, head_dim / 2]`
/// splitting rotary pairs evenly between isotropic `x` and `y` coordinates.
pub fn build_2d_rope_cos_sin(
    coords_xy: &[(f32, f32)],
    head_dim: usize,
    device: &Device,
) -> (Tensor<4>, Tensor<4>) {
    let seq = coords_xy.len();
    let half_dim = head_dim / 2;
    let x_pairs = half_dim / 2;
    let y_pairs = half_dim - x_pairs;
    let mut cos_flat = Vec::with_capacity(seq * half_dim);
    let mut sin_flat = Vec::with_capacity(seq * half_dim);
    let x_denom = x_pairs.saturating_sub(1).max(1) as f32;
    let y_denom = y_pairs.saturating_sub(1).max(1) as f32;
    for &(cx, cy) in coords_xy {
        for k in 0..x_pairs {
            let freq = std::f32::consts::PI * 8.0_f32.powf((k as f32) / x_denom);
            let theta = cx * freq;
            cos_flat.push(theta.cos());
            sin_flat.push(theta.sin());
        }
        for k in 0..y_pairs {
            let freq = std::f32::consts::PI * 8.0_f32.powf((k as f32) / y_denom);
            let theta = cy * freq;
            cos_flat.push(theta.cos());
            sin_flat.push(theta.sin());
        }
    }
    let cos_t = Tensor::<4>::from_data(TensorData::new(cos_flat, [1, 1, seq, half_dim]), device);
    let sin_t = Tensor::<4>::from_data(TensorData::new(sin_flat, [1, 1, seq, half_dim]), device);
    (cos_t, sin_t)
}

/// Applies norm-preserving split-half 2D RoPE to `q`/`k` of shape `[B, n_heads, seq, head_dim]`.
fn apply_2d_rope_4d(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let [b, h, s, d] = x.dims();
    let half = d / 2;
    let x0 = x.clone().slice([0..b, 0..h, 0..s, 0..half]);
    let x1 = x.slice([0..b, 0..h, 0..s, half..d]);
    let y0 = x0.clone() * cos.clone() - x1.clone() * sin.clone();
    let y1 = x0 * sin.clone() + x1 * cos.clone();
    Tensor::cat(vec![y0, y1], 3)
}

/// Builds parameter-free 2D sinusoidal embeddings `[1, seq, dim]` for arbitrary `(cx, cy)`
/// coordinates (used by `IJepaPredictor` to break symmetry among masked target tokens).
fn build_2d_sincos_for_coords(coords_xy: &[(f32, f32)], dim: usize, device: &Device) -> Tensor<3> {
    let seq = coords_xy.len();
    let half = dim / 2;
    let quarter = half / 2;
    let mut out = vec![0.0f32; seq * dim];
    for (idx, &(cx, cy)) in coords_xy.iter().enumerate() {
        let row = idx * dim;
        for i in 0..quarter {
            let freq = std::f32::consts::PI * 8.0_f32.powf((i as f32) / (quarter.max(1) as f32));
            let ax = cx * freq;
            let ay = cy * freq;
            out[row + i] = ax.sin();
            out[row + quarter + i] = ax.cos();
            out[row + half + i] = ay.sin();
            out[row + half + quarter + i] = ay.cos();
        }
    }
    Tensor::<3>::from_data(TensorData::new(out, [1, seq, dim]), device)
}

/// Deterministic 2D sinusoidal positional embedding for an `H×W` grid of width `d_model`.
pub fn build_2d_sincos_pos_emb(grid: usize, d_model: usize) -> Vec<f32> {
    let half = d_model / 2;
    let quarter = half / 2;
    let mut out = vec![0.0f32; grid * grid * d_model];
    for y in 0..grid {
        for x in 0..grid {
            let row = (y * grid + x) * d_model;
            for i in 0..quarter {
                let freq = 1.0f32 / 10_000.0f32.powf((i as f32) / (quarter.max(1) as f32));
                let ang_x = (x as f32) * freq;
                let ang_y = (y as f32) * freq;
                out[row + i] = ang_x.sin();
                out[row + quarter + i] = ang_x.cos();
                out[row + half + i] = ang_y.sin();
                out[row + half + quarter + i] = ang_y.cos();
            }
        }
    }
    out
}

/// Squeeze-and-Excitation channel gate with identity-at-init residual scaling.
#[derive(Module, Debug)]
struct DualSeBlock {
    fc1: Linear,
    fc2: Linear,
}

impl DualSeBlock {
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
        let delta = activation::tanh(self.fc2.forward(activation::gelu(self.fc1.forward(s))))
            .mul_scalar(0.20)
            .reshape([b, c, 1, 1]);
        x.clone() + x * delta
    }
}

/// Learnable `ConvNeXt V2` (`GRN` + `LayerScale`) extras (`M142-2c`).
#[derive(Module, Debug)]
struct ConvNeXtV2Extras {
    grn_gamma: Param<Tensor<4>>,
    grn_beta: Param<Tensor<4>>,
    layer_scale: Param<Tensor<4>>,
}

impl ConvNeXtV2Extras {
    fn new(channels: usize, mid: usize, device: &Device) -> Self {
        Self {
            grn_gamma: Param::from_tensor(Tensor::<4>::zeros([1, mid, 1, 1], device)),
            grn_beta: Param::from_tensor(Tensor::<4>::zeros([1, mid, 1, 1], device)),
            layer_scale: Param::from_tensor(Tensor::<4>::full([1, channels, 1, 1], 0.1, device)),
        }
    }
}

/// Depthwise-separable ConvNeXt block (`5×5` v1 default, or `7×7` + FP32 `GRN` + `LayerScale` v2).
#[derive(Module, Debug)]
struct ConvNeXtBlock {
    dw_conv: Conv2d,
    gn: GroupNorm,
    pw_expand: Conv2d,
    pw_proj: Conv2d,
    v2: Option<ConvNeXtV2Extras>,
}

impl ConvNeXtBlock {
    fn new_with_opts(
        channels: usize,
        kernel_size: usize,
        expand_ratio: usize,
        use_v2: bool,
        device: &Device,
    ) -> Self {
        let mid = channels * expand_ratio;
        let pad = kernel_size / 2;
        Self {
            dw_conv: Conv2dConfig::new([channels, channels], [kernel_size, kernel_size])
                .with_groups(channels)
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .init(device),
            gn: GroupNormConfig::new(groups_for(channels), channels).init(device),
            pw_expand: Conv2dConfig::new([channels, mid], [1, 1]).init(device),
            pw_proj: Conv2dConfig::new([mid, channels], [1, 1]).init(device),
            v2: if use_v2 {
                Some(ConvNeXtV2Extras::new(channels, mid, device))
            } else {
                None
            },
        }
    }

    #[allow(dead_code)]
    fn new(channels: usize, expand_ratio: usize, device: &Device) -> Self {
        Self::new_with_opts(channels, 5, expand_ratio, false, device)
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let h = self.gn.forward(self.dw_conv.forward(x.clone()));
        let h = activation::gelu(self.pw_expand.forward(h));
        let h = if let Some(ref v2) = self.v2 {
            let hf = h.clone().cast(DType::F32);
            let gx = (hf.clone() * hf.clone())
                .sum_dim(3)
                .sum_dim(2)
                .clamp_min(1e-12)
                .sqrt();
            let nx = gx.clone() / gx.mean_dim(1).add_scalar(1e-6);
            let g_out = v2.grn_gamma.val().cast(DType::F32) * (hf.clone() * nx)
                + v2.grn_beta.val().cast(DType::F32)
                + hf;
            self.pw_proj.forward(g_out.cast(x.dtype())) * v2.layer_scale.val().cast(x.dtype())
        } else {
            self.pw_proj.forward(h)
        };
        x + h
    }
}

/// Tower 1: Compact `ConvNeXt-Pico` semantic tower (`~5.8M` params) with SE + Haar spatial pyramid.
#[derive(Module, Debug)]
pub struct ConvNeXtPicoTower {
    #[module(skip)]
    repeats: [usize; 3],
    stem_conv: Conv2d,
    stem_gn: GroupNorm,
    s1_down: Conv2d,
    s1_gn: GroupNorm,
    s1_blocks: Vec<ConvNeXtBlock>,
    s2_down: Conv2d,
    s2_gn: GroupNorm,
    s2_blocks: Vec<ConvNeXtBlock>,
    s3_down: Conv2d,
    s3_gn: GroupNorm,
    s3_blocks: Vec<ConvNeXtBlock>,
    se3: DualSeBlock,
    fc_hidden: Linear,
    spatial_fc: Linear,
    proj: Linear,
    dim: usize,
}

/// Metadata-driven architecture configuration for [`VisionDualTowerEncoder`] (`M142-2b` / `M142-2c`).
///
/// Defaults match the `M120` `10.77M` checkpoint (`41.07 MiB` FP32) bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionDualTowerConfig {
    #[serde(default = "default_ijepa_d_model")]
    pub ijepa_d_model: usize,
    #[serde(default = "default_ijepa_n_heads")]
    pub ijepa_n_heads: usize,
    #[serde(default = "default_ijepa_n_layers")]
    pub ijepa_n_layers: usize,
    #[serde(default = "default_ijepa_d_ff")]
    pub ijepa_d_ff: usize,
    #[serde(default = "default_convnext_blocks")]
    pub convnext_blocks: [usize; 3],
    #[serde(default = "default_convnext_repeats")]
    pub convnext_repeats: [usize; 3],
    #[serde(default = "default_convnext_kernel")]
    pub convnext_kernel: usize,
    #[serde(default = "default_convnext_expand")]
    pub convnext_expand: usize,
    #[serde(default)]
    pub convnext_v2: bool,
}

fn default_ijepa_d_model() -> usize {
    IJEPA_D_MODEL
}
fn default_ijepa_n_heads() -> usize {
    IJEPA_N_HEADS
}
fn default_ijepa_n_layers() -> usize {
    IJEPA_N_LAYERS
}
fn default_ijepa_d_ff() -> usize {
    IJEPA_D_FF
}
fn default_convnext_blocks() -> [usize; 3] {
    [2, 3, 4]
}
fn default_convnext_repeats() -> [usize; 3] {
    [1, 1, 1]
}
fn default_convnext_kernel() -> usize {
    5
}
fn default_convnext_expand() -> usize {
    3
}

impl Default for VisionDualTowerConfig {
    fn default() -> Self {
        Self {
            ijepa_d_model: IJEPA_D_MODEL,
            ijepa_n_heads: IJEPA_N_HEADS,
            ijepa_n_layers: IJEPA_N_LAYERS,
            ijepa_d_ff: IJEPA_D_FF,
            convnext_blocks: [2, 3, 4],
            convnext_repeats: [1, 1, 1],
            convnext_kernel: 5,
            convnext_expand: 3,
            convnext_v2: false,
        }
    }
}

impl VisionDualTowerConfig {
    /// Scaled `M142-2b` Option A backbone (`19,418,546` params, `74.08 MiB` FP32).
    pub fn m142_19m() -> Self {
        Self {
            ijepa_d_model: 384,
            ijepa_n_heads: 6,
            ijepa_n_layers: 7,
            ijepa_d_ff: 1536,
            convnext_blocks: [3, 3, 5],
            convnext_repeats: [1, 1, 1],
            convnext_kernel: 5,
            convnext_expand: 3,
            convnext_v2: false,
        }
    }

    /// `M142-2c` `Looped ConvNeXt V2` Arm A (`~10.78M` params, `d=[2,2,3] x r=[1,2,4] = 18`
    /// effective `7×7` blocks + FP32 `GRN` + `LayerScale`).
    pub fn m142_looped_v2() -> Self {
        Self {
            ijepa_d_model: 256,
            ijepa_n_heads: 4,
            ijepa_n_layers: 6,
            ijepa_d_ff: 1024,
            convnext_blocks: [2, 2, 3],
            convnext_repeats: [1, 2, 4],
            convnext_kernel: 7,
            convnext_expand: 4,
            convnext_v2: true,
        }
    }
}

impl ConvNeXtPicoTower {
    pub fn new_with_opts(
        dim: usize,
        blocks: [usize; 3],
        repeats: [usize; 3],
        kernel_size: usize,
        expand_ratio: usize,
        use_v2: bool,
        device: &Device,
    ) -> Self {
        let c0 = 64usize;
        let c1 = 96usize;
        let c2 = 192usize;
        let c3 = DUAL_TOWER_SPATIAL_CHANNELS; // 320
        Self {
            repeats: [repeats[0].max(1), repeats[1].max(1), repeats[2].max(1)],
            stem_conv: Conv2dConfig::new([3, c0], [4, 4])
                .with_stride([4, 4])
                .init(device),
            stem_gn: GroupNormConfig::new(groups_for(c0), c0).init(device),
            s1_down: Conv2dConfig::new([c0, c1], [1, 1]).init(device),
            s1_gn: GroupNormConfig::new(groups_for(c1), c1).init(device),
            s1_blocks: (0..blocks[0])
                .map(|_| ConvNeXtBlock::new_with_opts(c1, kernel_size, expand_ratio, use_v2, device))
                .collect(),
            s2_down: Conv2dConfig::new([c1, c2], [2, 2])
                .with_stride([2, 2])
                .init(device),
            s2_gn: GroupNormConfig::new(groups_for(c2), c2).init(device),
            s2_blocks: (0..blocks[1])
                .map(|_| ConvNeXtBlock::new_with_opts(c2, kernel_size, expand_ratio, use_v2, device))
                .collect(),
            s3_down: Conv2dConfig::new([c2, c3], [2, 2])
                .with_stride([2, 2])
                .init(device),
            s3_gn: GroupNormConfig::new(groups_for(c3), c3).init(device),
            s3_blocks: (0..blocks[2])
                .map(|_| ConvNeXtBlock::new_with_opts(c3, kernel_size, expand_ratio, use_v2, device))
                .collect(),
            se3: DualSeBlock::new(c3, device),
            fc_hidden: LinearConfig::new(c3 * 2, dim).init(device),
            spatial_fc: LinearConfig::new(c3 * 2, dim).with_bias(false).init(device),
            proj: LinearConfig::new(dim, dim).init(device),
            dim,
        }
    }

    pub fn new_with_blocks(dim: usize, blocks: [usize; 3], device: &Device) -> Self {
        Self::new_with_opts(dim, blocks, [1, 1, 1], 5, 3, false, device)
    }

    pub fn new(dim: usize, device: &Device) -> Self {
        Self::new_with_blocks(dim, [2, 3, 4], device)
    }

    /// Adaptive-pass multi-scale pyramid tap (`M136-2` / `M142-2c`): loops stage 2 `r2` times
    /// and stage 3 `r3` times (`r1 = self.repeats[0]`).
    pub fn forward_pyramid_with_passes(
        &self,
        images: Tensor<4>,
        r2: usize,
        r3: usize,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        let r1 = self.repeats[0].max(1);
        let r2 = r2.max(1);
        let r3 = r3.max(1);
        let mut x = activation::gelu(self.stem_gn.forward(self.stem_conv.forward(images)));
        x = self.s1_gn.forward(self.s1_down.forward(x));
        for _ in 0..r1 {
            for blk in &self.s1_blocks {
                x = blk.forward(x);
            }
        }
        let s1 = x.clone();
        x = self.s2_gn.forward(self.s2_down.forward(x));
        for _ in 0..r2 {
            for blk in &self.s2_blocks {
                x = blk.forward(x);
            }
        }
        let s2 = x.clone();
        x = self.s3_gn.forward(self.s3_down.forward(x));
        for _ in 0..r3 {
            for blk in &self.s3_blocks {
                x = blk.forward(x);
            }
        }
        let feat = self.se3.forward(x);
        (s1, s2, feat)
    }

    /// Read-only multi-scale pyramid forward tap (`M136-2`): returns `(s1 [B, 96, H/4, W/4], s2 [B, 192, H/8, W/8], feat_s3 [B, 320, H/16, W/16])`.
    /// Zero weight or checkpoint layout mutation.
    pub fn forward_pyramid(&self, images: Tensor<4>) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        self.forward_pyramid_with_passes(images, self.repeats[1], self.repeats[2])
    }

    /// Adaptive-pass forward returning `(z_sem [B, dim], spatial_map [B, 320, H/16, W/16])`.
    pub fn forward_with_passes(
        &self,
        images: Tensor<4>,
        r2: usize,
        r3: usize,
    ) -> (Tensor<2>, Tensor<4>) {
        let (_s1, _s2, feat) = self.forward_pyramid_with_passes(images, r2, r3);
        let [b, c, hh, ww] = feat.dims();
        let avg = feat.clone().mean_dims(&[2, 3]).reshape([b, c]);
        let max = feat
            .clone()
            .reshape([b, c, hh * ww])
            .max_dim(2)
            .reshape([b, c]);
        let (horiz, vert) = if hh >= 2 && ww >= 2 {
            let hm = hh / 2;
            let wm = ww / 2;
            let left = feat
                .clone()
                .slice([0..b, 0..c, 0..hh, 0..wm])
                .mean_dims(&[2, 3])
                .reshape([b, c]);
            let right = feat
                .clone()
                .slice([0..b, 0..c, 0..hh, wm..ww])
                .mean_dims(&[2, 3])
                .reshape([b, c]);
            let top = feat
                .clone()
                .slice([0..b, 0..c, 0..hm, 0..ww])
                .mean_dims(&[2, 3])
                .reshape([b, c]);
            let bot = feat
                .clone()
                .slice([0..b, 0..c, hm..hh, 0..ww])
                .mean_dims(&[2, 3])
                .reshape([b, c]);
            ((left - right) * 0.5, (top - bot) * 0.5)
        } else {
            let z0 = Tensor::zeros([b, c], &feat.device());
            (z0.clone(), z0)
        };
        let pooled = Tensor::cat(vec![avg, max], 1);
        let spatial = Tensor::cat(vec![horiz, vert], 1);
        let hidden = activation::gelu(self.fc_hidden.forward(pooled))
            + activation::gelu(self.spatial_fc.forward(spatial)).mul_scalar(0.25);
        let z_sem = self.proj.forward(hidden);
        (z_sem, feat)
    }

    /// Returns `(z_sem [B, dim], spatial_map [B, 320, H/16, W/16])`.
    pub fn forward(&self, images: Tensor<4>) -> (Tensor<2>, Tensor<4>) {
        self.forward_with_passes(images, self.repeats[1], self.repeats[2])
    }
}

/// Pre-LN Multi-Head Self-Attention Transformer block used by `IJepaSpatialTower` & `IJepaPredictor`.
#[derive(Module, Debug)]
struct DualVitBlock {
    ln1: LayerNorm,
    qkv: Linear,
    out_proj: Linear,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl DualVitBlock {
    fn new(d_model: usize, n_heads: usize, d_ff: usize, device: &Device) -> Self {
        let head_dim = d_model / n_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        Self {
            ln1: LayerNormConfig::new(d_model).init(device),
            qkv: LinearConfig::new(d_model, d_model * 3).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            ln2: LayerNormConfig::new(d_model).init(device),
            fc1: LinearConfig::new(d_model, d_ff).init(device),
            fc2: LinearConfig::new(d_ff, d_model).init(device),
            n_heads,
            head_dim,
            scale,
        }
    }

    fn forward(&self, x: Tensor<3>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<3> {
        let [b, seq, d] = x.dims();
        let h = self.ln1.forward(x.clone());
        let qkv = self.qkv.forward(h);
        let q = apply_2d_rope_4d(
            qkv.clone()
                .slice([0..b, 0..seq, 0..d])
                .reshape([b, seq, self.n_heads, self.head_dim])
                .swap_dims(1, 2),
            cos,
            sin,
        );
        let k = apply_2d_rope_4d(
            qkv.clone()
                .slice([0..b, 0..seq, d..(2 * d)])
                .reshape([b, seq, self.n_heads, self.head_dim])
                .swap_dims(1, 2),
            cos,
            sin,
        );
        let v = qkv
            .slice([0..b, 0..seq, (2 * d)..(3 * d)])
            .reshape([b, seq, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let attn = activation::softmax(q.matmul(k.swap_dims(2, 3)) * self.scale, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, seq, d]);
        let x = x + self.out_proj.forward(ctx);
        let h2 = self.ln2.forward(x.clone());
        x + self.fc2.forward(activation::gelu(self.fc1.forward(h2)))
    }
}

/// Tower 2: Compact `I-JEPA` spatial SSL ViT tower (`~5.3M` params, `R-278`).
/// Uses parameter-free 2D RoPE so any `(H, W)` multiple of `16` works at arbitrary aspect ratios.
#[derive(Module, Debug)]
pub struct IJepaSpatialTower {
    patch_embed: Conv2d,
    blocks: Vec<DualVitBlock>,
    ln_final: LayerNorm,
    spatial_proj: Linear,
    fc_hidden: Linear,
    proj: Linear,
    d_model: usize,
    n_heads: usize,
    dim: usize,
}

impl IJepaSpatialTower {
    pub fn new_with_dims(
        dim: usize,
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        d_ff: usize,
        device: &Device,
    ) -> Self {
        Self {
            patch_embed: Conv2dConfig::new([3, d_model], [16, 16])
                .with_stride([16, 16])
                .init(device),
            blocks: (0..n_layers)
                .map(|_| DualVitBlock::new(d_model, n_heads, d_ff, device))
                .collect(),
            ln_final: LayerNormConfig::new(d_model).init(device),
            spatial_proj: LinearConfig::new(d_model, DUAL_TOWER_SPATIAL_CHANNELS).init(device),
            fc_hidden: LinearConfig::new(d_model * 2, dim).init(device),
            proj: LinearConfig::new(dim, dim).init(device),
            d_model,
            n_heads,
            dim,
        }
    }

    pub fn new(dim: usize, device: &Device) -> Self {
        Self::new_with_dims(
            dim,
            IJEPA_D_MODEL,
            IJEPA_N_HEADS,
            IJEPA_N_LAYERS,
            IJEPA_D_FF,
            device,
        )
    }

    /// Encodes all patches -> `(tokens [B, gh*gw, d_model], gh, gw)`.
    pub fn forward_tokens_with_grid(&self, images: Tensor<4>) -> (Tensor<3>, usize, usize) {
        let device = images.device();
        let feat = self.patch_embed.forward(images);
        let [b, _, gh, gw] = feat.dims();
        let mut x = feat
            .reshape([b, self.d_model, gh * gw])
            .swap_dims(1, 2);
        let coords = build_2d_grid_coords_xy(gh, gw);
        let head_dim = self.d_model / self.n_heads;
        let (cos, sin) = build_2d_rope_cos_sin(&coords, head_dim, &device);
        for blk in &self.blocks {
            x = blk.forward(x, &cos, &sin);
        }
        (self.ln_final.forward(x), gh, gw)
    }

    /// Encodes all patches -> `tokens [B, gh*gw, d_model]`.
    pub fn forward_tokens(&self, images: Tensor<4>) -> Tensor<3> {
        self.forward_tokens_with_grid(images).0
    }

    /// Encodes only the given visible context token indices `[N_ctx]` -> `[B, N_ctx, d_model]`.
    pub fn forward_context_tokens(&self, images: Tensor<4>, ctx_indices: &[usize]) -> Tensor<3> {
        let device = images.device();
        let feat = self.patch_embed.forward(images);
        let [b, _, gh, gw] = feat.dims();
        let patches = feat
            .reshape([b, self.d_model, gh * gw])
            .swap_dims(1, 2);
        let idx_i64: Vec<i64> = ctx_indices.iter().map(|&i| i as i64).collect();
        let idx_t =
            Tensor::<1, Int>::from_data(TensorData::new(idx_i64, [ctx_indices.len()]), &device);
        let mut x = patches.select(1, idx_t);
        let all_coords = build_2d_grid_coords_xy(gh, gw);
        let ctx_coords: Vec<(f32, f32)> = ctx_indices
            .iter()
            .map(|&i| all_coords.get(i).copied().unwrap_or((0.0, 0.0)))
            .collect();
        let head_dim = self.d_model / self.n_heads;
        let (cos, sin) = build_2d_rope_cos_sin(&ctx_coords, head_dim, &device);
        for blk in &self.blocks {
            x = blk.forward(x, &cos, &sin);
        }
        self.ln_final.forward(x)
    }

    /// Returns `(z_spat [B, dim], spatial_map [B, 320, gh, gw], raw_tokens [B, gh*gw, 256])`.
    pub fn forward_all(&self, images: Tensor<4>) -> (Tensor<2>, Tensor<4>, Tensor<3>) {
        let (tokens, gh, gw) = self.forward_tokens_with_grid(images);
        let [b, _, d] = tokens.dims();
        let avg = tokens.clone().mean_dim(1).reshape([b, d]);
        let max = tokens.clone().max_dim(1).reshape([b, d]);
        let pooled = Tensor::cat(vec![avg, max], 1);
        let hidden = activation::gelu(self.fc_hidden.forward(pooled));
        let z_spat = self.proj.forward(hidden);
        let sp = self
            .spatial_proj
            .forward(tokens.clone())
            .swap_dims(1, 2)
            .reshape([b, DUAL_TOWER_SPATIAL_CHANNELS, gh, gw]);
        (z_spat, sp, tokens)
    }
}

/// Training-only `I-JEPA` latent predictor (`R-278`, not stored in inference checkpoint).
#[derive(Module, Debug)]
pub struct IJepaPredictor {
    in_proj: Linear,
    mask_token: Param<Tensor<3>>,
    blocks: Vec<DualVitBlock>,
    ln_out: LayerNorm,
    out_proj: Linear,
}

impl IJepaPredictor {
    pub fn new(device: &Device) -> Self {
        Self {
            in_proj: LinearConfig::new(IJEPA_D_MODEL, IJEPA_PRED_D_MODEL).init(device),
            mask_token: Initializer::Normal {
                mean: 0.0,
                std: 0.02,
            }
            .init([1, 1, IJEPA_PRED_D_MODEL], device),
            blocks: (0..IJEPA_PRED_N_LAYERS)
                .map(|_| {
                    DualVitBlock::new(
                        IJEPA_PRED_D_MODEL,
                        IJEPA_PRED_N_HEADS,
                        IJEPA_PRED_D_FF,
                        device,
                    )
                })
                .collect(),
            ln_out: LayerNormConfig::new(IJEPA_PRED_D_MODEL).init(device),
            out_proj: LinearConfig::new(IJEPA_PRED_D_MODEL, IJEPA_D_MODEL).init(device),
        }
    }

    /// Given context tokens `[B, N_ctx, 256]`, predicts masked target patch tokens `[B, N_tgt, 256]`
    /// on an arbitrary `grid_h x grid_w` patch grid using 2D RoPE + parameter-free 2D sin-cos coords.
    pub fn predict_targets(
        &self,
        ctx_tokens: Tensor<3>,
        ctx_indices: &[usize],
        tgt_indices: &[usize],
        grid_h: usize,
        grid_w: usize,
    ) -> Tensor<3> {
        let [b, _, _] = ctx_tokens.dims();
        let n_ctx = ctx_indices.len();
        let n_tgt = tgt_indices.len();
        let device = ctx_tokens.device();
        let all_coords = build_2d_grid_coords_xy(grid_h, grid_w);
        let mut seq_coords = Vec::with_capacity(n_ctx + n_tgt);
        for &i in ctx_indices {
            seq_coords.push(all_coords.get(i).copied().unwrap_or((0.0, 0.0)));
        }
        for &i in tgt_indices {
            seq_coords.push(all_coords.get(i).copied().unwrap_or((0.0, 0.0)));
        }
        let ctx_pos = build_2d_sincos_for_coords(&seq_coords[..n_ctx], IJEPA_PRED_D_MODEL, &device);
        let tgt_pos = build_2d_sincos_for_coords(&seq_coords[n_ctx..], IJEPA_PRED_D_MODEL, &device);
        let ctx_in = self.in_proj.forward(ctx_tokens) + ctx_pos;
        let tgt_in = self.mask_token.val().repeat_dim(0, b).repeat_dim(1, n_tgt) + tgt_pos;
        let mut x = Tensor::cat(vec![ctx_in, tgt_in], 1);
        let head_dim = IJEPA_PRED_D_MODEL / IJEPA_PRED_N_HEADS;
        let (cos, sin) = build_2d_rope_cos_sin(&seq_coords, head_dim, &device);
        for blk in &self.blocks {
            x = blk.forward(x, &cos, &sin);
        }
        let tgt_h = x.slice([0..b, n_ctx..(n_ctx + n_tgt), 0..IJEPA_PRED_D_MODEL]);
        self.out_proj.forward(self.ln_out.forward(tgt_h))
    }
}

/// Read-only multi-scale feature pyramid tapped from frozen [`VisionDualTowerEncoder`] (`M136-2`).
#[derive(Debug, Clone)]
pub struct DorsalPyramidTap {
    pub s1_64: Tensor<4>,
    pub s2_32: Tensor<4>,
    pub spatial_16: Tensor<4>,
}

/// Output of a forward pass through [`VisionDualTowerEncoder`].
pub struct DualTowerForward {
    pub z_shared: Tensor<2>,
    pub z_shared_raw: Tensor<2>,
    pub z_private: Tensor<2>,
    pub private_recon: Tensor<2>,
    pub spatial_target: Tensor<2>,
    pub spatial_map: Tensor<4>,
}

/// `M119`-compatible fusion hygiene head combining semantic (`ConvNeXt-Pico`) and spatial
/// (`I-JEPA`) towers with per-tower `RMSNorm` + learnable `α_k` gains, branch dropout, and
/// decorrelated `z_shared` / `z_private` factorization.
#[derive(Module, Debug)]
pub struct DualTowerFusionHead {
    alpha_raw: Param<Tensor<1>>,
    shared_fc1: Linear,
    shared_fc2: Linear,
    private_enc: Linear,
    private_recon: Linear,
    dim: usize,
    private_dim: usize,
    eps: f32,
}

impl DualTowerFusionHead {
    pub fn new_with_spatial_dim(
        dim: usize,
        private_dim: usize,
        spatial_d_model: usize,
        device: &Device,
    ) -> Self {
        let init_raw = vec![raw_from_alpha(1.0), raw_from_alpha(0.5)];
        Self {
            alpha_raw: Param::from_tensor(Tensor::<1>::from_data(
                TensorData::new(init_raw, [2]),
                device,
            )),
            shared_fc1: LinearConfig::new(dim, dim).init(device),
            shared_fc2: LinearConfig::new(dim, dim).init(device),
            private_enc: LinearConfig::new(dim, private_dim).init(device),
            private_recon: LinearConfig::new(private_dim, spatial_d_model).init(device),
            dim,
            private_dim,
            eps: DEFAULT_RMS_EPS,
        }
    }

    pub fn new(dim: usize, private_dim: usize, device: &Device) -> Self {
        Self::new_with_spatial_dim(dim, private_dim, IJEPA_D_MODEL, device)
    }

    /// Returns the learned positive scalar gains `[alpha_sem, alpha_spat]`.
    pub fn alpha_gains(&self) -> Result<[f32; 2], WorkspaceError> {
        let v = self
            .alpha_raw
            .val()
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok([
            alpha_from_raw(v.first().copied().unwrap_or(0.0)),
            alpha_from_raw(v.get(1).copied().unwrap_or(0.0)),
        ])
    }

    fn alpha_positive_tensor(&self) -> Tensor<1> {
        activation::softplus(self.alpha_raw.val(), 1.0)
            .add_scalar(DEFAULT_ALPHA_MIN)
            .clamp(DEFAULT_ALPHA_MIN, DEFAULT_ALPHA_MAX)
    }

    /// Fuses `(z_sem, z_spat)` with optional branch dropout mask `[b, 1]` scaling (`m_sem`, `m_spat`).
    pub fn forward_with_masks(
        &self,
        z_sem: Tensor<2>,
        z_spat: Tensor<2>,
        mask_sem: Option<Tensor<2>>,
        mask_spat: Option<Tensor<2>>,
        spatial_target: Tensor<2>,
    ) -> DualTowerForward {
        let alpha = self.alpha_positive_tensor();
        let a_sem = alpha.clone().slice(0..1).unsqueeze::<2>();
        let a_spat = alpha.slice(1..2).unsqueeze::<2>();
        let sem_n = rms_normalize_tensor(z_sem, self.eps) * a_sem;
        let spat_n = rms_normalize_tensor(z_spat, self.eps) * a_spat;

        let sem_d = match mask_sem {
            Some(m) => sem_n * m,
            None => sem_n,
        };
        let spat_d = match mask_spat {
            Some(m) => spat_n.clone() * m,
            None => spat_n.clone(),
        };
        let fused = (sem_d + spat_d) * 0.5;
        let delta = self
            .shared_fc2
            .forward(activation::gelu(self.shared_fc1.forward(fused.clone())));
        let z_shared_raw = fused + delta.mul_scalar(0.25);
        let z_shared = l2_normalize_rows(z_shared_raw.clone(), self.dim);

        let z_private = self.private_enc.forward(spat_n);
        let private_recon = self.private_recon.forward(z_private.clone());
        let dummy_map = Tensor::zeros([1, 1, 1, 1], &z_shared.device());
        DualTowerForward {
            z_shared,
            z_shared_raw,
            z_private,
            private_recon,
            spatial_target,
            spatial_map: dummy_map,
        }
    }

    pub fn private_dim(&self) -> usize {
        self.private_dim
    }
}

/// Complete Compact Vision Dual-Tower encoder (`10.77M` legacy or `19.42M` `M142-2b`, `<= 80 MiB` FP32).
#[derive(Module, Debug)]
pub struct VisionDualTowerEncoder {
    #[module(skip)]
    pub arch_cfg: VisionDualTowerConfig,
    pub semantic: ConvNeXtPicoTower,
    pub spatial: IJepaSpatialTower,
    pub fusion: DualTowerFusionHead,
    dim: usize,
}

/// Flattened single-pass output `(z_shared, z_sem, z_spat, spatial_tokens)` from [`VisionDualTowerEncoder`].
pub type DualTowerStreamBatch = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

impl VisionDualTowerEncoder {
    pub fn new_with_config(dim: usize, cfg: VisionDualTowerConfig, device: &Device) -> Self {
        Self {
            arch_cfg: cfg,
            semantic: ConvNeXtPicoTower::new_with_opts(
                dim,
                cfg.convnext_blocks,
                cfg.convnext_repeats,
                cfg.convnext_kernel,
                cfg.convnext_expand,
                cfg.convnext_v2,
                device,
            ),
            spatial: IJepaSpatialTower::new_with_dims(
                dim,
                cfg.ijepa_d_model,
                cfg.ijepa_n_heads,
                cfg.ijepa_n_layers,
                cfg.ijepa_d_ff,
                device,
            ),
            fusion: DualTowerFusionHead::new_with_spatial_dim(
                dim,
                DEFAULT_PRIVATE_DIM,
                cfg.ijepa_d_model,
                device,
            ),
            dim,
        }
    }

    pub fn new(dim: usize, device: &Device) -> Self {
        Self::new_with_config(dim, VisionDualTowerConfig::default(), device)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Forward pass returning `z_shared`, `z_shared_raw`, `z_private`, `private_recon`, and fused `spatial_map [B, 320, 8, 8]`.
    pub fn forward_all_with_masks(
        &self,
        images: Tensor<4>,
        mask_sem: Option<Tensor<2>>,
        mask_spat: Option<Tensor<2>>,
    ) -> DualTowerForward {
        let (z_sem, map_sem) = self.semantic.forward(images.clone());
        let (z_spat, map_spat, tokens) = self.spatial.forward_all(images);
        let [b, _, d] = tokens.dims();
        let spatial_target = tokens.mean_dim(1).reshape([b, d]).detach();
        let mut out = self
            .fusion
            .forward_with_masks(z_sem, z_spat, mask_sem, mask_spat, spatial_target);
        out.spatial_map = map_sem + map_spat.mul_scalar(0.25);
        out
    }

    pub fn forward_all(&self, images: Tensor<4>) -> DualTowerForward {
        self.forward_all_with_masks(images, None, None)
    }

    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        self.forward_all(images).z_shared
    }

    /// Returns `(z_shared [B, dim], spatial_map [B, 320, 8, 8])` mirroring [`crate::neural_encoders::NeuralVisionEncoder`].
    pub fn forward_with_spatial_map(&self, images: Tensor<4>) -> (Tensor<2>, Tensor<4>) {
        let out = self.forward_all(images);
        (out.z_shared, out.spatial_map)
    }

    /// Adaptive-pass forward returning `(z_shared, spatial_map)` (`M142-2c`).
    pub fn forward_with_passes(&self, images: Tensor<4>, r2: usize, r3: usize) -> DualTowerForward {
        let (z_sem, map_sem) = self.semantic.forward_with_passes(images.clone(), r2, r3);
        let (z_spat, map_spat, tokens) = self.spatial.forward_all(images);
        let [b, _, d] = tokens.dims();
        let spatial_target = tokens.mean_dim(1).reshape([b, d]).detach();
        let mut out = self
            .fusion
            .forward_with_masks(z_sem, z_spat, None, None, spatial_target);
        out.spatial_map = map_sem + map_spat.mul_scalar(0.25);
        out
    }

    /// Adaptive-pass Dorsal pyramid tap (`M142-2c`).
    pub fn forward_dorsal_pyramid_with_passes(
        &self,
        images: Tensor<4>,
        r2: usize,
        r3: usize,
    ) -> DorsalPyramidTap {
        let (s1_64, s2_32, map_sem) = self.semantic.forward_pyramid_with_passes(images.clone(), r2, r3);
        let (_z_spat, map_spat, _tokens) = self.spatial.forward_all(images);
        let spatial_16 = map_sem + map_spat.mul_scalar(0.25);
        DorsalPyramidTap {
            s1_64,
            s2_32,
            spatial_16,
        }
    }

    /// Read-only multi-scale Dorsal pyramid tap (`M136-2`) for `DepthHead`, `Pose6DHead`, and
    /// `SlotPhysicsWorldModel` v3 over frozen `vision_dual_tower_512d.bpk` (`0` `.bpk` mutation).
    /// At `256x256` input: `s1_64 [B, 96, 64, 64]`, `s2_32 [B, 192, 32, 32]`, `spatial_16 [B, 320, 16, 16]`.
    pub fn forward_dorsal_pyramid(&self, images: Tensor<4>) -> DorsalPyramidTap {
        self.forward_dorsal_pyramid_with_passes(
            images,
            self.arch_cfg.convnext_repeats[1],
            self.arch_cfg.convnext_repeats[2],
        )
    }

    /// Returns `(spatial_tok [B, hh*ww, 320], grid_h, grid_w)` directly on GPU for arbitrary
    /// `(height, width)` divisible by 16 without CPU readback.
    pub fn encode_chw_hw_batch_spatial_tensor(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        height: usize,
        width: usize,
        infer_device: &Device,
    ) -> Result<(Tensor<3>, usize, usize), WorkspaceError> {
        if batch_n == 0 {
            return Ok((Tensor::<3>::zeros([0, 0, 0], infer_device), 0, 0));
        }
        let expected_len = batch_n * 3 * height * width;
        if flat_chw.len() != expected_len {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected_len} CHW floats for batch_n={batch_n} ({height}x{width}), got {}",
                flat_chw.len()
            )));
        }
        let t = Tensor::<4>::from_data(
            TensorData::new(flat_chw.to_vec(), [batch_n, 3, height, width]),
            infer_device,
        );
        let (_z, feat) = self.forward_with_spatial_map(t);
        let [b, c, hh, ww] = feat.dims();
        let tokens = feat.reshape([b, c, hh * ww]).swap_dims(1, 2);
        Ok((tokens, hh, ww))
    }

    /// Returns `(z_shared_flat, spatial_tok_flat, grid_h, grid_w)` for arbitrary `(height, width)`
    /// divisible by 16.
    pub fn encode_chw_hw_batch_with_spatial(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        height: usize,
        width: usize,
        infer_device: &Device,
    ) -> Result<(Vec<f32>, Vec<f32>, usize, usize), WorkspaceError> {
        if batch_n == 0 {
            return Ok((Vec::new(), Vec::new(), 0, 0));
        }
        let expected_len = batch_n * 3 * height * width;
        if flat_chw.len() != expected_len {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected_len} CHW floats for batch_n={batch_n} ({height}x{width}), got {}",
                flat_chw.len()
            )));
        }
        let t = Tensor::<4>::from_data(
            TensorData::new(flat_chw.to_vec(), [batch_n, 3, height, width]),
            infer_device,
        );
        let (z, feat) = self.forward_with_spatial_map(t);
        let [b, c, hh, ww] = feat.dims();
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
        Ok((z_vec, tok_vec, hh, ww))
    }

    pub fn encode_chw_batch_with_spatial(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        infer_device: &Device,
    ) -> Result<(Vec<f32>, Vec<f32>), WorkspaceError> {
        let (z, tok, _, _) = self.encode_chw_hw_batch_with_spatial(
            flat_chw,
            batch_n,
            VISION_INPUT_SIZE,
            VISION_INPUT_SIZE,
            infer_device,
        )?;
        Ok((z, tok))
    }

    /// Single-pass forward at arbitrary `(height, width)` divisible by 16 returning
    /// `(z_shared_flat, z_sem_flat, z_spat_flat, spatial_tok_flat)` for live multi-slot
    /// Plane-1 ingestion (`M119`) and batched multi-crop ROI encoding.
    pub fn forward_chw_hw_valid_with_streams(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        height: usize,
        width: usize,
        infer_device: &Device,
    ) -> Result<DualTowerStreamBatch, WorkspaceError> {
        if batch_n == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new()));
        }
        let expected_len = batch_n * 3 * height * width;
        if flat_chw.len() != expected_len {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected_len} CHW floats for batch_n={batch_n} ({height}x{width}), got {}",
                flat_chw.len()
            )));
        }
        let images = Tensor::<4>::from_data(
            TensorData::new(flat_chw.to_vec(), [batch_n, 3, height, width]),
            infer_device,
        );
        let (z_sem, map_sem) = self.semantic.forward(images.clone());
        let (z_spat, map_spat, tokens) = self.spatial.forward_all(images);
        let [b, _, d] = tokens.dims();
        let spatial_target = tokens.mean_dim(1).reshape([b, d]).detach();
        let out = self
            .fusion
            .forward_with_masks(z_sem.clone(), z_spat.clone(), None, None, spatial_target);
        let feat = map_sem + map_spat.mul_scalar(0.25);
        let [fb, fc, hh, ww] = feat.dims();
        let feat_tokens = feat.reshape([fb, fc, hh * ww]).swap_dims(1, 2);

        let to_vec_2d = |t: Tensor<2>| -> Result<Vec<f32>, WorkspaceError> {
            t.try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))
        };
        let z_shared_vec = to_vec_2d(out.z_shared)?;
        let z_sem_vec = to_vec_2d(z_sem)?;
        let z_spat_vec = to_vec_2d(z_spat)?;
        let tok_vec = feat_tokens
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok((z_shared_vec, z_sem_vec, z_spat_vec, tok_vec))
    }

    /// Single-pass forward returning `(z_shared_flat, z_sem_flat, z_spat_flat, spatial_tok_flat)`
    /// for live multi-slot Plane-1 ingestion (`M119`) without adding an extra GPU forward pass.
    pub fn forward_chw_valid_with_streams(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        infer_device: &Device,
    ) -> Result<DualTowerStreamBatch, WorkspaceError> {
        self.forward_chw_hw_valid_with_streams(
            flat_chw,
            batch_n,
            VISION_INPUT_SIZE,
            VISION_INPUT_SIZE,
            infer_device,
        )
    }

    pub fn forward_chw_hw_valid(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        height: usize,
        width: usize,
        infer_device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if batch_n == 0 {
            return Ok(Vec::new());
        }
        let expected_len = batch_n * 3 * height * width;
        if flat_chw.len() != expected_len {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected_len} CHW floats for batch_n={batch_n} ({height}x{width}), got {}",
                flat_chw.len()
            )));
        }
        let t = Tensor::<4>::from_data(
            TensorData::new(flat_chw.to_vec(), [batch_n, 3, height, width]),
            infer_device,
        );
        self.forward(t)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))
    }

    pub fn forward_chw_valid(
        &self,
        flat_chw: &[f32],
        batch_n: usize,
        infer_device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        self.forward_chw_hw_valid(
            flat_chw,
            batch_n,
            VISION_INPUT_SIZE,
            VISION_INPUT_SIZE,
            infer_device,
        )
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
        let chw = crate::neural_encoders::rgb_frame_to_chw(frame);
        self.encode_chw_batch(&chw, 1, device)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        let meta_path = VisionDualTowerMeta::meta_path_for(path);
        let model = match VisionDualTowerMeta::load(&meta_path) {
            Some(meta) if meta.arch_cfg != self.arch_cfg => {
                let device = self.fusion.alpha_raw.val().device();
                Self::new_with_config(self.dim, meta.arch_cfg, &device)
            }
            _ => self,
        };
        neuroaxis_grounding::load_module_checkpoint_cast(model, path).map_err(WorkspaceError::Store)
    }
}

/// Learnable SigLIP temperature & bias parameters (`R-277`).
#[derive(Module, Debug)]
struct SigLipHead {
    log_temp: Param<Tensor<1>>,
    bias: Param<Tensor<1>>,
}

impl SigLipHead {
    fn new(init_temp: f32, init_bias: f32, device: &Device) -> Self {
        Self {
            log_temp: Param::from_tensor(Tensor::<1>::from_data(
                TensorData::new(vec![init_temp.max(1.0).ln()], [1]),
                device,
            )),
            bias: Param::from_tensor(Tensor::<1>::from_data(
                TensorData::new(vec![init_bias], [1]),
                device,
            )),
        }
    }

    fn temp_bias(&self) -> (Tensor<1>, Tensor<1>) {
        let t = self.log_temp.val().exp().clamp(5.0, 50.0);
        (t, self.bias.val())
    }

    fn temp_bias_f32(&self) -> Result<(f32, f32), WorkspaceError> {
        let t = self
            .log_temp
            .val()
            .exp()
            .clamp(5.0, 50.0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let b = self
            .bias
            .val()
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok((
            t.first().copied().unwrap_or(10.0),
            b.first().copied().unwrap_or(-10.0),
        ))
    }
}

fn default_dual_input_size() -> [usize; 2] {
    [VISION_INPUT_SIZE, VISION_INPUT_SIZE]
}

/// Sidecar metadata written alongside `vision_dual_tower_512d.bpk`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionDualTowerMeta {
    pub dim: usize,
    pub param_count: usize,
    pub fp32_mib: f32,
    pub corpus: String,
    pub synthetic_distillable_captions: bool,
    pub ijepa_epochs: usize,
    pub siglip_epochs: usize,
    pub seed: u64,
    pub alpha_gains: [f32; 2],
    pub siglip_temp: f32,
    pub siglip_bias: f32,
    pub best_val_r1: f32,
    pub best_val_r10: f32,
    pub best_val_negclip_acc: f32,
    #[serde(default = "default_dual_input_size")]
    pub default_input_size: [usize; 2],
    #[serde(default)]
    pub arch_cfg: VisionDualTowerConfig,
    #[serde(default)]
    pub rgb_mean: Option<[f32; 3]>,
    #[serde(default)]
    pub rgb_std: Option<[f32; 3]>,
}

impl VisionDualTowerMeta {
    pub fn meta_path_for(ckpt_path: &Path) -> std::path::PathBuf {
        ckpt_path.with_extension("meta.json")
    }

    /// Returns metadata RGB `(mean, std)` when declared, defaulting to ImageNet constants
    /// so legacy `10.77M` Pass-12 checkpoints retain bit-exact normalization.
    pub fn rgb_norm_or_imagenet(&self) -> ([f32; 3], [f32; 3]) {
        match (self.rgb_mean, self.rgb_std) {
            (Some(m), Some(s)) => (m, s),
            _ => ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), WorkspaceError> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| WorkspaceError::Store(format!("serialize meta failed: {e}")))?;
        fs::write(path, json)
            .map_err(|e| WorkspaceError::Store(format!("write meta '{}' failed: {e}", path.display())))
    }

    pub fn load(path: &Path) -> Option<Self> {
        let raw = fs::read_to_string(path).ok()?;
        serde_json::from_str(&raw).ok()
    }
}

/// Numerically stable `softplus(u) = max(u, 0) + log(1 + exp(-|u|))` for BF16/F32 safety.
pub fn stable_softplus(u: Tensor<2>) -> Tensor<2> {
    let pos = activation::relu(u.clone());
    let neg_abs = u.abs().mul_scalar(-1.0);
    pos + neg_abs.exp().add_scalar(1.0).log()
}

/// Pairwise `SigLIP` sigmoid contrastive loss (`R-277`, `arXiv:2303.15343`).
///
/// Given unit-normalized `z_vis [B, D]` and `z_txt [B, D]` with scale `temp` and `bias`:
/// `logits = temp * (z_vis @ z_txt^T) + bias`,
/// labels `y_ij = +1` if `i == j` else `-1`,
/// loss = mean(`softplus(-y_ij * logits_ij)`), or sum-over-row-normalized equivalent.
pub fn compute_siglip_loss(
    z_vis: Tensor<2>,
    z_txt: Tensor<2>,
    temp: Tensor<1>,
    bias: Tensor<1>,
) -> Tensor<1> {
    let [b, _] = z_vis.dims();
    let device = z_vis.device();
    let z_vis_f = z_vis.cast(DType::F32);
    let z_txt_f = z_txt.cast(DType::F32);
    let t_f = temp.cast(DType::F32).unsqueeze::<2>();
    let b_f = bias.cast(DType::F32).unsqueeze::<2>();
    let logits = z_vis_f.matmul(z_txt_f.transpose()) * t_f + b_f; // [B, B]
    let eye = Tensor::<2>::eye(b, &device);
    let labels = eye * 2.0 - 1.0; // +1 on diagonal, -1 off diagonal
    // Sum over candidates per image (SigLIP scales cleanly with batch size), mean over batch.
    let per_pair = stable_softplus((logits * labels).mul_scalar(-1.0));
    per_pair.sum_dim(1).mean().reshape([1])
}

/// Off-diagonal cross-covariance decorrelation loss between `z_shared [B, D]` and `z_private [B, P]`.
pub fn compute_cross_decorrelation_loss(z_shared: Tensor<2>, z_private: Tensor<2>) -> Tensor<1> {
    let [b, d] = z_shared.dims();
    let [_, p] = z_private.dims();
    if b < 2 {
        return Tensor::<1>::zeros([1], &z_shared.device());
    }
    let zs = z_shared.cast(DType::F32);
    let zp = z_private.cast(DType::F32);
    let zs_c = zs.clone() - zs.mean_dim(0);
    let zp_c = zp.clone() - zp.mean_dim(0);
    let zs_n = zs_c.clone() / (zs_c.square().mean_dim(0).add_scalar(1e-5).sqrt());
    let zp_n = zp_c.clone() / (zp_c.square().mean_dim(0).add_scalar(1e-5).sqrt());
    let cov = zs_n.transpose().matmul(zp_n).div_scalar(b as f32); // [D, P]
    cov.square().mean().mul_scalar((d.min(p) as f32).sqrt()).reshape([1])
}

/// Samples disjoint `(context_indices, target_indices)` on the `8×8` patch grid for `I-JEPA` (`R-278`).
/// Samples non-overlapping context and target block indices on a `grid_h x grid_w` patch grid.
pub fn sample_ijepa_block_masks_hw(
    grid_h: usize,
    grid_w: usize,
    num_targets: usize,
    rng: &mut u64,
) -> (Vec<usize>, Vec<usize>) {
    let gh = grid_h.max(2);
    let gw = grid_w.max(2);
    let n = gh * gw;
    let mut is_target = vec![false; n];
    let max_bh = (gh / 3).clamp(2, 4).min(gh);
    let max_bw = (gw / 3).clamp(2, 4).min(gw);
    for _ in 0..num_targets.max(1) {
        let bh = 2 + ((next_u64(rng) as usize) % (max_bh - 1).max(1));
        let bw = 2 + ((next_u64(rng) as usize) % (max_bw - 1).max(1));
        let y0 = (next_u64(rng) as usize) % (gh - bh + 1);
        let x0 = (next_u64(rng) as usize) % (gw - bw + 1);
        for dy in 0..bh {
            for dx in 0..bw {
                is_target[(y0 + dy) * gw + (x0 + dx)] = true;
            }
        }
    }
    let mut ctx = Vec::with_capacity(n);
    let mut tgt = Vec::with_capacity(n);
    for (idx, &t) in is_target.iter().enumerate() {
        if t {
            tgt.push(idx);
        } else {
            ctx.push(idx);
        }
    }
    // Guarantee non-empty context and target sets.
    let min_ctx = 8usize.min(n.saturating_sub(1));
    if ctx.len() < min_ctx {
        let move_n = (min_ctx - ctx.len()).min(tgt.len().saturating_sub(1));
        for _ in 0..move_n {
            if let Some(i) = tgt.pop() {
                ctx.push(i);
            }
        }
    }
    if tgt.is_empty() {
        if let Some(i) = ctx.pop() {
            tgt.push(i);
        }
    }
    (ctx, tgt)
}

pub fn sample_ijepa_block_masks(
    grid: usize,
    num_targets: usize,
    rng: &mut u64,
) -> (Vec<usize>, Vec<usize>) {
    sample_ijepa_block_masks_hw(grid, grid, num_targets, rng)
}

/// Samples branch-dropout masks `(mask_sem, mask_spat)` of shape `[B, 1]` guaranteeing at least
/// one branch stays active per sample (`M119`).
fn sample_branch_dropout_masks(
    batch_size: usize,
    dropout_p: f32,
    rng: &mut u64,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let p_half = (dropout_p * 0.5).clamp(0.0, 0.45);
    let mut m_sem = vec![1.0f32; batch_size];
    let mut m_spat = vec![1.0f32; batch_size];
    for i in 0..batch_size {
        let r = rand_f32(rng);
        if r < p_half {
            m_sem[i] = 0.0;
            m_spat[i] = 2.0; // rescale surviving branch to preserve expected magnitude
        } else if r < p_half * 2.0 {
            m_sem[i] = 2.0;
            m_spat[i] = 0.0;
        }
    }
    (
        Tensor::<2>::from_data(TensorData::new(m_sem, [batch_size, 1]), device),
        Tensor::<2>::from_data(TensorData::new(m_spat, [batch_size, 1]), device),
    )
}

/// Generates procedural `SimWorld2D` RGB frames (`128×128` `u8` HWC) for `I-JEPA` spatial SSL.
pub fn generate_simworld_rgb_frames_u8(count: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = seed ^ 0x51a7_2026_1200u64;
    let sz = VISION_INPUT_SIZE;
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        let mut buf = vec![28u8; sz * sz * 3];
        let bg_r = 24 + ((next_u64(&mut rng) % 30) as u8);
        let bg_g = 28 + ((next_u64(&mut rng) % 30) as u8);
        let bg_b = 34 + ((next_u64(&mut rng) % 30) as u8);
        for px in buf.as_chunks_mut::<3>().0 {
            px[0] = bg_r;
            px[1] = bg_g;
            px[2] = bg_b;
        }
        // Subtle floor grid
        for y in (0..sz).step_by(16) {
            for x in 0..sz {
                let i = (y * sz + x) * 3;
                buf[i] = bg_r.saturating_add(14);
                buf[i + 1] = bg_g.saturating_add(14);
                buf[i + 2] = bg_b.saturating_add(14);
            }
        }
        for x in (0..sz).step_by(16) {
            for y in 0..sz {
                let i = (y * sz + x) * 3;
                buf[i] = bg_r.saturating_add(14);
                buf[i + 1] = bg_g.saturating_add(14);
                buf[i + 2] = bg_b.saturating_add(14);
            }
        }
        // 3..6 geometric objects (circles/rects)
        let n_obj = 3 + ((next_u64(&mut rng) as usize) % 4);
        for _ in 0..n_obj {
            let cx = 12 + ((next_u64(&mut rng) as usize) % (sz - 24));
            let cy = 12 + ((next_u64(&mut rng) as usize) % (sz - 24));
            let rad = 6 + ((next_u64(&mut rng) as usize) % 16);
            let cr = 60 + ((next_u64(&mut rng) % 195) as u8);
            let cg = 60 + ((next_u64(&mut rng) % 195) as u8);
            let cb = 60 + ((next_u64(&mut rng) % 195) as u8);
            let is_circle = (next_u64(&mut rng) & 1) == 0;
            let y0 = cy.saturating_sub(rad);
            let y1 = (cy + rad).min(sz);
            let x0 = cx.saturating_sub(rad);
            let x1 = (cx + rad).min(sz);
            for y in y0..y1 {
                for x in x0..x1 {
                    let inside = if is_circle {
                        let dy = y as isize - cy as isize;
                        let dx = x as isize - cx as isize;
                        (dx * dx + dy * dy) <= (rad * rad) as isize
                    } else {
                        true
                    };
                    if inside {
                        let i = (y * sz + x) * 3;
                        buf[i] = cr;
                        buf[i + 1] = cg;
                        buf[i + 2] = cb;
                    }
                }
            }
        }
        frames.push(buf);
    }
    frames
}

/// Configuration for Stage 1 (`I-JEPA` spatial SSL).
#[derive(Debug, Clone)]
pub struct IJepaTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub seed: u64,
    pub num_targets: usize,
    /// Primary training resolution `(height, width)` (multiples of `16`).
    pub input_hw: (usize, usize),
    /// Optional multi-scale schedule cycling batches across resolutions.
    pub multi_scale_hw: Vec<(usize, usize)>,
}

impl Default for IJepaTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 10,
            batch_size: 128,
            lr: 5e-4,
            weight_decay: 0.04,
            seed: 42,
            num_targets: 4,
            input_hw: (VISION_INPUT_SIZE, VISION_INPUT_SIZE),
            multi_scale_hw: Vec::new(),
        }
    }
}

/// Stage 1 epoch report (`I-JEPA` SSL).
#[derive(Debug, Clone)]
pub struct IJepaEpochReport {
    pub epoch: usize,
    pub loss: f32,
    pub smooth_l1: f32,
    pub cos_sim: f32,
    pub lr: f64,
    pub ema_m: f32,
    pub elapsed_secs: f64,
}

/// Computes `I-JEPA` masked prediction loss (smooth-L1 + cosine) between `pred [B, N, D]` and `target [B, N, D]`.
pub fn compute_ijepa_loss(pred: Tensor<3>, target: Tensor<3>) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let p = pred.cast(DType::F32);
    let t = target.cast(DType::F32).detach();
    let diff = (p.clone() - t.clone()).abs();
    let beta = 1.0f32;
    let smooth_l1 = (diff.clone().clamp_max(beta).square() * (0.5 / beta)
        + activation::relu(diff.sub_scalar(beta)))
    .mean()
    .reshape([1]);
    let p_norm = p.clone() / (p.square().sum_dim(2).add_scalar(1e-6).sqrt());
    let t_norm = t.clone() / (t.square().sum_dim(2).add_scalar(1e-6).sqrt());
    let cos_sim = (p_norm * t_norm).sum_dim(2).mean().reshape([1]);
    let cos_loss = cos_sim.clone().mul_scalar(-1.0).add_scalar(1.0);
    let total = smooth_l1.clone() + cos_loss * 0.5;
    (total, smooth_l1, cos_sim)
}

/// Training bundle combining [`IJepaSpatialTower`] and [`IJepaPredictor`] so a single
/// `GradientsParams::from_grads(grads, &bundle)` updates both cleanly in Burn 0.23.
#[derive(Module, Debug)]
struct IJepaTrainBundle {
    online: IJepaSpatialTower,
    predictor: IJepaPredictor,
}

/// Training bundle combining [`VisionDualTowerEncoder`] and [`SigLipHead`] so a single
/// `GradientsParams::from_grads(grads, &bundle)` updates both cleanly in Burn 0.23.
#[derive(Module, Debug)]
struct SigLipTrainBundle {
    encoder: VisionDualTowerEncoder,
    siglip: SigLipHead,
}

/// Blends a single `Param<Tensor<D>>` in-place via `target = m * target + (1 - m) * online`.
fn ema_blend_param<const D: usize>(
    target: &mut Param<Tensor<D>>,
    online: &Param<Tensor<D>>,
    m: f32,
) {
    let device = target.val().device();
    let online_t = online.val().inner().to_device(&device);
    *target = target.clone().map(|t| t * m + online_t.clone() * (1.0 - m));
}

fn ema_blend_linear(target: &mut Linear, online: &Linear, m: f32) {
    ema_blend_param(&mut target.weight, &online.weight, m);
    if let (Some(tb), Some(ob)) = (target.bias.as_mut(), online.bias.as_ref()) {
        ema_blend_param(tb, ob, m);
    }
}

fn ema_blend_layernorm(target: &mut LayerNorm, online: &LayerNorm, m: f32) {
    ema_blend_param(&mut target.gamma, &online.gamma, m);
    if let (Some(tb), Some(ob)) = (target.beta.as_mut(), online.beta.as_ref()) {
        ema_blend_param(tb, ob, m);
    }
}

fn ema_blend_conv2d(target: &mut Conv2d, online: &Conv2d, m: f32) {
    ema_blend_param(&mut target.weight, &online.weight, m);
    if let (Some(tb), Some(ob)) = (target.bias.as_mut(), online.bias.as_ref()) {
        ema_blend_param(tb, ob, m);
    }
}

fn ema_blend_groupnorm(target: &mut GroupNorm, online: &GroupNorm, m: f32) {
    if let (Some(tg), Some(og)) = (target.gamma.as_mut(), online.gamma.as_ref()) {
        ema_blend_param(tg, og, m);
    }
    if let (Some(tb), Some(ob)) = (target.beta.as_mut(), online.beta.as_ref()) {
        ema_blend_param(tb, ob, m);
    }
}

fn ema_blend_se(target: &mut DualSeBlock, online: &DualSeBlock, m: f32) {
    ema_blend_linear(&mut target.fc1, &online.fc1, m);
    ema_blend_linear(&mut target.fc2, &online.fc2, m);
}

fn ema_blend_convnext_block(target: &mut ConvNeXtBlock, online: &ConvNeXtBlock, m: f32) {
    ema_blend_conv2d(&mut target.dw_conv, &online.dw_conv, m);
    ema_blend_groupnorm(&mut target.gn, &online.gn, m);
    ema_blend_conv2d(&mut target.pw_expand, &online.pw_expand, m);
    ema_blend_conv2d(&mut target.pw_proj, &online.pw_proj, m);
}

/// Linear WiSE-FT weight-space merge: `theta(alpha) = alpha * base + (1 - alpha) * ft`.
/// Valid for `VisionDualTowerEncoder` because it has zero BatchNorm (`GroupNorm`/`LayerNorm`/`RMSNorm` only).
pub fn merge_vision_dual_tower(
    base: &VisionDualTowerEncoder,
    ft: &VisionDualTowerEncoder,
    alpha: f32,
) -> VisionDualTowerEncoder {
    let m = alpha.clamp(0.0, 1.0);
    let mut out = base.clone();

    // Semantic ConvNeXt-Pico tower
    ema_blend_conv2d(&mut out.semantic.stem_conv, &ft.semantic.stem_conv, m);
    ema_blend_groupnorm(&mut out.semantic.stem_gn, &ft.semantic.stem_gn, m);
    ema_blend_conv2d(&mut out.semantic.s1_down, &ft.semantic.s1_down, m);
    ema_blend_groupnorm(&mut out.semantic.s1_gn, &ft.semantic.s1_gn, m);
    for (tb, ob) in out.semantic.s1_blocks.iter_mut().zip(ft.semantic.s1_blocks.iter()) {
        ema_blend_convnext_block(tb, ob, m);
    }
    ema_blend_conv2d(&mut out.semantic.s2_down, &ft.semantic.s2_down, m);
    ema_blend_groupnorm(&mut out.semantic.s2_gn, &ft.semantic.s2_gn, m);
    for (tb, ob) in out.semantic.s2_blocks.iter_mut().zip(ft.semantic.s2_blocks.iter()) {
        ema_blend_convnext_block(tb, ob, m);
    }
    ema_blend_conv2d(&mut out.semantic.s3_down, &ft.semantic.s3_down, m);
    ema_blend_groupnorm(&mut out.semantic.s3_gn, &ft.semantic.s3_gn, m);
    for (tb, ob) in out.semantic.s3_blocks.iter_mut().zip(ft.semantic.s3_blocks.iter()) {
        ema_blend_convnext_block(tb, ob, m);
    }
    ema_blend_se(&mut out.semantic.se3, &ft.semantic.se3, m);
    ema_blend_linear(&mut out.semantic.fc_hidden, &ft.semantic.fc_hidden, m);
    ema_blend_linear(&mut out.semantic.spatial_fc, &ft.semantic.spatial_fc, m);
    ema_blend_linear(&mut out.semantic.proj, &ft.semantic.proj, m);

    // Spatial I-JEPA ViT tower
    ema_update_ijepa_tower(&mut out.spatial, &ft.spatial, m);
    ema_blend_linear(&mut out.spatial.spatial_proj, &ft.spatial.spatial_proj, m);
    ema_blend_linear(&mut out.spatial.fc_hidden, &ft.spatial.fc_hidden, m);
    ema_blend_linear(&mut out.spatial.proj, &ft.spatial.proj, m);

    // Fusion head
    ema_blend_param(&mut out.fusion.alpha_raw, &ft.fusion.alpha_raw, m);
    ema_blend_linear(&mut out.fusion.shared_fc1, &ft.fusion.shared_fc1, m);
    ema_blend_linear(&mut out.fusion.shared_fc2, &ft.fusion.shared_fc2, m);
    ema_blend_linear(&mut out.fusion.private_enc, &ft.fusion.private_enc, m);
    ema_blend_linear(&mut out.fusion.private_recon, &ft.fusion.private_recon, m);
    out
}

/// Backend-agnostic zero-CPU-sync GPU EMA update on the `I-JEPA` target encoder.
pub fn ema_update_ijepa_tower(
    target: &mut IJepaSpatialTower,
    online: &IJepaSpatialTower,
    m: f32,
) {
    ema_blend_param(&mut target.patch_embed.weight, &online.patch_embed.weight, m);
    if let (Some(tb), Some(ob)) = (target.patch_embed.bias.as_mut(), online.patch_embed.bias.as_ref()) {
        ema_blend_param(tb, ob, m);
    }
    for (tb, ob) in target.blocks.iter_mut().zip(online.blocks.iter()) {
        ema_blend_layernorm(&mut tb.ln1, &ob.ln1, m);
        ema_blend_linear(&mut tb.qkv, &ob.qkv, m);
        ema_blend_linear(&mut tb.out_proj, &ob.out_proj, m);
        ema_blend_layernorm(&mut tb.ln2, &ob.ln2, m);
        ema_blend_linear(&mut tb.fc1, &ob.fc1, m);
        ema_blend_linear(&mut tb.fc2, &ob.fc2, m);
    }
    ema_blend_layernorm(&mut target.ln_final, &online.ln_final, m);
}

/// Stage 1 trainer: trains [`IJepaSpatialTower`] via multi-block masked latent prediction vs EMA target (`R-278`).
/// Stage 1 trainer: `I-JEPA` spatial SSL with optional native-resolution `image_paths`
/// for multi-scale training (falls back to `images_u8[idx]` when path is absent/unreadable).
pub fn train_ijepa_spatial_ssl_with_paths(
    online_tower: IJepaSpatialTower,
    images_u8: &[Vec<u8>],
    image_paths: Option<&[Option<PathBuf>]>,
    cfg: &IJepaTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&IJepaEpochReport),
) -> Result<(IJepaSpatialTower, Vec<IJepaEpochReport>), WorkspaceError> {
    if images_u8.len() < 2 || cfg.epochs == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "train_ijepa_spatial_ssl requires >=2 images and epochs > 0".to_string(),
        ));
    }
    let train_device = device.clone().autodiff();
    let infer_device = device.clone().without_autodiff();
    let mut bundle = IJepaTrainBundle {
        online: online_tower.valid().to_device(&train_device).train(),
        predictor: IJepaPredictor::new(&train_device).train(),
    };
    let mut target = bundle.online.clone().valid().to_device(&infer_device);
    let mut opt = init_fp32_master_adamw(
        cfg.weight_decay as f32,
        Some(GradientClippingConfig::Norm(1.0)),
    );

    let mut order: Vec<usize> = (0..images_u8.len()).collect();
    let mut rng = cfg.seed ^ 0x1e9a_2026_1201u64;
    let scales: Vec<(usize, usize)> = if cfg.multi_scale_hw.is_empty() {
        vec![cfg.input_hw]
    } else {
        cfg.multi_scale_hw.clone()
    };
    let mut scale_cursor = 0usize;
    let mut reports = Vec::with_capacity(cfg.epochs);

    for epoch in 0..cfg.epochs {
        let t0 = Instant::now();
        let prog = if cfg.epochs <= 1 {
            1.0
        } else {
            (epoch as f64) / ((cfg.epochs - 1) as f64)
        };
        let lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()));
        let ema_m = (0.996 + 0.004 * (prog as f32)).clamp(0.99, 0.9999);
        shuffle_indices(&mut order, &mut rng);

        let mut loss_sum = 0.0f32;
        let mut l1_sum = 0.0f32;
        let mut cos_sum = 0.0f32;
        let mut steps = 0usize;

        for batch in order.chunks(cfg.batch_size.max(2)) {
            if batch.len() < 2 {
                continue;
            }
            let (cur_h, cur_w) = scales[scale_cursor % scales.len()];
            scale_cursor = scale_cursor.wrapping_add(1);
            let grid_h = (cur_h / 16).max(1);
            let grid_w = (cur_w / 16).max(1);
            let img_stride = 3 * cur_h * cur_w;
            let b = batch.len();
            let mut img_flat = Vec::with_capacity(b * img_stride);
            for &idx in batch {
                let loaded_native = if cur_h != VISION_INPUT_SIZE || cur_w != VISION_INPUT_SIZE {
                    image_paths
                        .and_then(|ps| ps.get(idx))
                        .and_then(|op| op.as_ref())
                        .and_then(|p| RgbImageFrame::from_file(p).ok())
                        .map(|frame| {
                            let (hwc, _) = resize_letterbox_area_rgb(&frame, cur_w, cur_h);
                            hwc_f32_to_chw_into(&hwc, cur_w, cur_h, &mut img_flat);
                        })
                        .is_some()
                } else {
                    false
                };
                if !loaded_native {
                    rgb_u8_hwc_to_chw_hw_into(&images_u8[idx], cur_h, cur_w, &mut img_flat);
                }
            }
            augment_vision_batch_hw(&mut img_flat, b, cur_h, cur_w, &mut rng);
            let imgs_t = Tensor::<4>::from_data(
                TensorData::new(img_flat, [b, 3, cur_h, cur_w]),
                &train_device,
            );
            let imgs_infer = imgs_t.clone().inner().to_device(&infer_device);
            let (ctx_idx, tgt_idx) =
                sample_ijepa_block_masks_hw(grid_h, grid_w, cfg.num_targets, &mut rng);

            let tgt_all = target.forward_tokens(imgs_infer);
            let tgt_idx_t = Tensor::<1, Int>::from_data(
                TensorData::new(tgt_idx.iter().map(|&i| i as i64).collect(), [tgt_idx.len()]),
                &infer_device,
            );
            let tgt_sel = tgt_all.select(1, tgt_idx_t).to_device(&train_device);
            let ctx_toks = bundle.online.forward_context_tokens(imgs_t, &ctx_idx);
            let pred_toks =
                bundle
                    .predictor
                    .predict_targets(ctx_toks, &ctx_idx, &tgt_idx, grid_h, grid_w);
            let (loss, l1, cos) = compute_ijepa_loss(pred_toks, tgt_sel);

            let packed = Tensor::cat(vec![loss.clone().detach(), l1.detach(), cos.detach()], 0)
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            loss_sum += packed.first().copied().unwrap_or(0.0);
            l1_sum += packed.get(1).copied().unwrap_or(0.0);
            cos_sum += packed.get(2).copied().unwrap_or(0.0);
            steps += 1;

            let grads = loss.backward();
            let gp = GradientsParams::from_grads(grads, &bundle);
            bundle = opt.step(lr, bundle, gp);

            // Zero-CPU-sync GPU EMA update on target tower.
            let online_v = bundle.online.clone().valid().to_device(&infer_device);
            ema_update_ijepa_tower(&mut target, &online_v, ema_m);
        }
        let denom = steps.max(1) as f32;
        let rep = IJepaEpochReport {
            epoch: epoch + 1,
            loss: loss_sum / denom,
            smooth_l1: l1_sum / denom,
            cos_sim: cos_sum / denom,
            lr,
            ema_m,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };
        on_epoch(&rep);
        reports.push(rep);
    }

    Ok((bundle.online.valid().to_device(&infer_device), reports))
}

pub fn train_ijepa_spatial_ssl(
    online_tower: IJepaSpatialTower,
    images_u8: &[Vec<u8>],
    cfg: &IJepaTrainConfig,
    device: &Device,
    on_epoch: impl FnMut(&IJepaEpochReport),
) -> Result<(IJepaSpatialTower, Vec<IJepaEpochReport>), WorkspaceError> {
    train_ijepa_spatial_ssl_with_paths(online_tower, images_u8, None, cfg, device, on_epoch)
}

/// Precomputed Stage-2 training sample with frozen `0.75 * ContextualText + 0.25 * Grounding` embeddings.
#[derive(Debug, Clone)]
pub struct DualTowerSigLipSample {
    pub rgb_u8: Vec<u8>,
    pub pos_embs: Vec<Vec<f32>>,
    pub neg_embs: Vec<Vec<f32>>,
    /// Optional path to native full-resolution image for multi-scale letterboxed loading.
    pub image_path: Option<PathBuf>,
}

/// Configuration for Stage 2 (`SigLIP` + NegCLIP + `M119` fusion hygiene).
#[derive(Debug, Clone)]
pub struct DualTowerSigLipConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub branch_dropout_p: f32,
    pub lambda_hard_neg: f32,
    pub lambda_direct: f32,
    pub lambda_decorr: f32,
    pub lambda_private_recon: f32,
    pub lambda_sigreg: f32,
    pub target_rho: f32,
    pub sigreg_slices: usize,
    pub init_temp: f32,
    pub init_bias: f32,
    pub seed: u64,
    /// Primary training/eval resolution `(height, width)` (multiples of `16`).
    pub input_hw: (usize, usize),
    /// Optional multi-scale schedule cycling batches across resolutions.
    pub multi_scale_hw: Vec<(usize, usize)>,
}

impl Default for DualTowerSigLipConfig {
    fn default() -> Self {
        Self {
            epochs: 24,
            batch_size: 128,
            lr: 4e-4,
            weight_decay: 0.02,
            branch_dropout_p: 0.20,
            lambda_hard_neg: 0.35,
            lambda_direct: 0.25,
            lambda_decorr: 2.0,
            lambda_private_recon: 0.10,
            lambda_sigreg: 0.04,
            target_rho: 0.72,
            sigreg_slices: 16,
            init_temp: 10.0,
            init_bias: -10.0,
            seed: 42,
            input_hw: (VISION_INPUT_SIZE, VISION_INPUT_SIZE),
            multi_scale_hw: Vec::new(),
        }
    }
}

/// Stage 2 epoch report.
#[derive(Debug, Clone)]
pub struct DualTowerEpochReport {
    pub epoch: usize,
    pub train_loss: f32,
    pub siglip_loss: f32,
    pub hard_neg_loss: f32,
    pub decorr_loss: f32,
    pub val_r1: f32,
    pub val_r10: f32,
    pub val_negclip_acc: f32,
    pub val_cos: f32,
    pub temp: f32,
    pub bias: f32,
    pub lr: f64,
    pub elapsed_secs: f64,
}

fn append_sample_chw_hw(sample: &DualTowerSigLipSample, cur_h: usize, cur_w: usize, out: &mut Vec<f32>) {
    if cur_h != VISION_INPUT_SIZE || cur_w != VISION_INPUT_SIZE {
        if let Some(ref path) = sample.image_path {
            if let Ok(frame) = RgbImageFrame::from_file(path) {
                let (hwc, _) = resize_letterbox_area_rgb(&frame, cur_w, cur_h);
                hwc_f32_to_chw_into(&hwc, cur_w, cur_h, out);
                return;
            }
        }
    }
    rgb_u8_hwc_to_chw_hw_into(&sample.rgb_u8, cur_h, cur_w, out);
}

/// Evaluates `R@1`, `R@10`, `NegCLIP 2-way accuracy`, and mean positive cosine at `input_hw`.
pub fn evaluate_dual_tower_val_hw(
    model: &VisionDualTowerEncoder,
    val_samples: &[DualTowerSigLipSample],
    input_hw: (usize, usize),
    device: &Device,
) -> Result<(f32, f32, f32, f32), WorkspaceError> {
    if val_samples.is_empty() {
        return Ok((0.0, 0.0, 0.0, 0.0));
    }
    let infer_device = device.clone().without_autodiff();
    let valid = model.clone().valid().to_device(&infer_device);
    let dim = valid.dim();
    let (h, w) = input_hw;
    let img_stride = 3 * h * w;
    let mut vis_embs = Vec::with_capacity(val_samples.len());
    let mut pos_embs = Vec::with_capacity(val_samples.len());
    let mut neg_embs = Vec::with_capacity(val_samples.len());
    for chunk in val_samples.chunks(64) {
        let mut flat = Vec::with_capacity(chunk.len() * img_stride);
        for s in chunk {
            append_sample_chw_hw(s, h, w, &mut flat);
            pos_embs.push(s.pos_embs.first().cloned().unwrap_or_else(|| vec![0.0; dim]));
            neg_embs.push(s.neg_embs.first().cloned());
        }
        let z = valid.forward_chw_hw_valid(&flat, chunk.len(), h, w, &infer_device)?;
        for row in z.chunks_exact(dim) {
            vis_embs.push(row.to_vec());
        }
    }
    let n = vis_embs.len();
    let mut h1 = 0usize;
    let mut h10 = 0usize;
    let mut neg_ok = 0usize;
    let mut neg_tot = 0usize;
    let mut cos_sum = 0.0f32;
    for i in 0..n {
        let tgt = cosine_similarity(&vis_embs[i], &pos_embs[i]);
        cos_sum += tgt;
        let higher = pos_embs
            .iter()
            .filter(|pe| cosine_similarity(&vis_embs[i], pe) > tgt + 1e-6)
            .count();
        if higher == 0 {
            h1 += 1;
        }
        if higher < 10 {
            h10 += 1;
        }
        if let Some(ref ne) = neg_embs[i] {
            neg_tot += 1;
            if tgt > cosine_similarity(&vis_embs[i], ne) {
                neg_ok += 1;
            }
        }
    }
    let nf = n as f32;
    let neg_acc = if neg_tot > 0 {
        neg_ok as f32 / neg_tot as f32
    } else {
        0.0
    };
    Ok((h1 as f32 / nf, h10 as f32 / nf, neg_acc, cos_sum / nf))
}

/// Evaluates `R@1`, `R@10`, `NegCLIP 2-way accuracy`, and mean positive cosine on a held-out val slice.
pub fn evaluate_dual_tower_val(
    model: &VisionDualTowerEncoder,
    val_samples: &[DualTowerSigLipSample],
    device: &Device,
) -> Result<(f32, f32, f32, f32), WorkspaceError> {
    evaluate_dual_tower_val_hw(model, val_samples, (VISION_INPUT_SIZE, VISION_INPUT_SIZE), device)
}

/// Output tuple of [`train_dual_tower_siglip`].
pub type DualTowerTrainOutput = (VisionDualTowerEncoder, Vec<DualTowerEpochReport>, (f32, f32));

/// Stage 2 trainer: aligns [`VisionDualTowerEncoder`] to frozen text target embeddings with
/// `SigLIP` pairwise sigmoid loss (`R-277`), NegCLIP hard negatives, `SIGReg`, and `M119` fusion hygiene.
/// If `save_best_path` is `Some(path)`, writes the best checkpoint on every new high score.
pub fn train_dual_tower_siglip(
    model: VisionDualTowerEncoder,
    train_samples: &[DualTowerSigLipSample],
    val_samples: &[DualTowerSigLipSample],
    cfg: &DualTowerSigLipConfig,
    device: &Device,
    save_best_path: Option<&Path>,
    mut on_epoch: impl FnMut(&DualTowerEpochReport),
) -> Result<DualTowerTrainOutput, WorkspaceError> {
    if train_samples.len() < 2 || val_samples.is_empty() || cfg.epochs == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "train_dual_tower_siglip requires >=2 train samples, >=1 val sample, and epochs > 0"
                .to_string(),
        ));
    }
    let dim = model.dim();
    let train_device = device.clone().autodiff();
    let infer_device = device.clone().without_autodiff();
    let mut bundle = SigLipTrainBundle {
        encoder: model.valid().to_device(&train_device).train(),
        siglip: SigLipHead::new(cfg.init_temp, cfg.init_bias, &train_device).train(),
    };
    let mut opt = init_fp32_master_adamw(
        cfg.weight_decay as f32,
        Some(GradientClippingConfig::Norm(1.0)),
    );

    let mut order: Vec<usize> = (0..train_samples.len()).collect();
    let mut rng = cfg.seed ^ 0x5191_1900_2026u64;
    let mut step_counter = 0u64;
    let scales: Vec<(usize, usize)> = if cfg.multi_scale_hw.is_empty() {
        vec![cfg.input_hw]
    } else {
        cfg.multi_scale_hw.clone()
    };
    let mut scale_cursor = 0usize;
    let scale_target = (dim as f32).sqrt();
    let mut best_score = -1.0f32;
    let mut best_model: Option<VisionDualTowerEncoder> = None;
    let mut best_tb = (cfg.init_temp, cfg.init_bias);
    let mut reports = Vec::with_capacity(cfg.epochs);

    for epoch in 0..cfg.epochs {
        let t0 = Instant::now();
        let lr = if cfg.epochs > 4 && epoch < 2 {
            cfg.lr * ((epoch + 1) as f64 / 2.0)
        } else {
            let decay = cfg.epochs.saturating_sub(2).max(1);
            let prog = if decay <= 1 {
                1.0
            } else {
                (epoch.saturating_sub(2) as f64) / ((decay - 1) as f64)
            };
            cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()))
        };
        shuffle_indices(&mut order, &mut rng);

        let mut loss_sum = 0.0f32;
        let mut sig_sum = 0.0f32;
        let mut hn_sum = 0.0f32;
        let mut dec_sum = 0.0f32;
        let mut steps = 0usize;

        for batch in order.chunks(cfg.batch_size.max(2)) {
            if batch.len() < 2 {
                continue;
            }
            let (cur_h, cur_w) = scales[scale_cursor % scales.len()];
            scale_cursor = scale_cursor.wrapping_add(1);
            let img_stride = 3 * cur_h * cur_w;
            let b = batch.len();
            let mut img_flat = Vec::with_capacity(b * img_stride);
            let mut pos_flat = Vec::with_capacity(b * dim);
            let mut neg_flat = Vec::with_capacity(b * dim);
            for &idx in batch {
                let s = &train_samples[idx];
                append_sample_chw_hw(s, cur_h, cur_w, &mut img_flat);
                let pi = (next_u64(&mut rng) as usize) % s.pos_embs.len().max(1);
                pos_flat.extend_from_slice(s.pos_embs.get(pi).map(Vec::as_slice).unwrap_or(&vec![0.0; dim]));
                if !s.neg_embs.is_empty() {
                    let n_per_pos = s.neg_embs.len() / s.pos_embs.len().max(1);
                    let ni = if n_per_pos >= 1 && s.neg_embs.len() == s.pos_embs.len() * n_per_pos {
                        pi * n_per_pos + ((next_u64(&mut rng) as usize) % n_per_pos)
                    } else {
                        (next_u64(&mut rng) as usize) % s.neg_embs.len()
                    };
                    neg_flat.extend_from_slice(&s.neg_embs[ni]);
                } else {
                    let other = &train_samples[(idx + 1) % train_samples.len()];
                    neg_flat.extend_from_slice(other.pos_embs.first().map(Vec::as_slice).unwrap_or(&vec![0.0; dim]));
                }
            }
            augment_vision_batch_hw(&mut img_flat, b, cur_h, cur_w, &mut rng);
            let imgs_t = Tensor::<4>::from_data(
                TensorData::new(img_flat, [b, 3, cur_h, cur_w]),
                &train_device,
            );
            let pos_t = Tensor::<2>::from_data(TensorData::new(pos_flat, [b, dim]), &train_device);
            let neg_t = Tensor::<2>::from_data(TensorData::new(neg_flat, [b, dim]), &train_device);
            let (m_sem, m_spat) =
                sample_branch_dropout_masks(b, cfg.branch_dropout_p, &mut rng, &train_device);

            let fwd = bundle
                .encoder
                .forward_all_with_masks(imgs_t, Some(m_sem), Some(m_spat));
            let (temp, bias) = bundle.siglip.temp_bias();
            let loss_siglip =
                compute_siglip_loss(fwd.z_shared.clone(), pos_t.clone(), temp.clone(), bias);

            // Explicit pairwise hard-negative SigLIP margin loss targeting SugarCrepe swaps
            // (fixed scale 10.0 so growing global temp doesn't over-penalize/collapse val_cos).
            let sim_pos = (fwd.z_shared.clone() * pos_t.clone()).sum_dim(1).cast(DType::F32);
            let sim_neg = (fwd.z_shared.clone() * neg_t).sum_dim(1).cast(DType::F32);
            let margin_logits = (sim_pos.clone() - sim_neg - 0.04) * 10.0;
            let loss_hn = stable_softplus(margin_logits.mul_scalar(-1.0)).mean().reshape([1]);

            let loss_direct = sim_pos.mul_scalar(-1.0).add_scalar(1.0).mean().reshape([1]);
            let loss_decorr =
                compute_cross_decorrelation_loss(fwd.z_shared.clone(), fwd.z_private.clone());
            let loss_recon = (fwd.private_recon.cast(DType::F32) - fwd.spatial_target.cast(DType::F32))
                .square()
                .mean()
                .reshape([1]);
            let loss_sigreg = compute_correlated_sigreg_loss(
                fwd.z_shared_raw,
                pos_t.mul_scalar(scale_target),
                cfg.target_rho,
                cfg.sigreg_slices,
                12000u64.wrapping_add(step_counter.wrapping_mul(131)),
            );

            let total = loss_siglip.clone()
                + loss_hn.clone() * cfg.lambda_hard_neg
                + loss_direct * cfg.lambda_direct
                + loss_decorr.clone() * cfg.lambda_decorr
                + loss_recon * cfg.lambda_private_recon
                + loss_sigreg * cfg.lambda_sigreg;

            let packed = Tensor::cat(
                vec![
                    total.clone().detach(),
                    loss_siglip.detach(),
                    loss_hn.detach(),
                    loss_decorr.detach(),
                ],
                0,
            )
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            loss_sum += packed.first().copied().unwrap_or(0.0);
            sig_sum += packed.get(1).copied().unwrap_or(0.0);
            hn_sum += packed.get(2).copied().unwrap_or(0.0);
            dec_sum += packed.get(3).copied().unwrap_or(0.0);
            steps += 1;
            step_counter += 1;

            let grads = total.backward();
            let gp = GradientsParams::from_grads(grads, &bundle);
            bundle = opt.step(lr, bundle, gp);
        }

        let (vr1, vr10, vneg, vcos) =
            evaluate_dual_tower_val_hw(&bundle.encoder, val_samples, cfg.input_hw, device)?;
        let (cur_t, cur_b) = bundle.siglip.temp_bias_f32()?;
        let score = vr10 + 0.5 * vr1 + 0.5 * vneg;
        if score >= best_score {
            best_score = score;
            best_model = Some(bundle.encoder.clone());
            best_tb = (cur_t, cur_b);
            if let Some(path) = save_best_path {
                let valid = bundle.encoder.clone().valid().to_device(&infer_device);
                if let Err(err) = valid.save_checkpoint(path) {
                    eprintln!("[vision_dual_tower] warning: failed saving best checkpoint '{}': {err}", path.display());
                }
            }
        }
        let denom = steps.max(1) as f32;
        let rep = DualTowerEpochReport {
            epoch: epoch + 1,
            train_loss: loss_sum / denom,
            siglip_loss: sig_sum / denom,
            hard_neg_loss: hn_sum / denom,
            decorr_loss: dec_sum / denom,
            val_r1: vr1,
            val_r10: vr10,
            val_negclip_acc: vneg,
            val_cos: vcos,
            temp: cur_t,
            bias: cur_b,
            lr,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };
        on_epoch(&rep);
        reports.push(rep);
    }

    let final_model = best_model.unwrap_or(bundle.encoder);
    Ok((final_model.valid().to_device(&infer_device), reports, best_tb))
}

/// Extracts unlabeled `u8` RGB buffers from a slice of [`FlickrImageRecord`].
pub fn collect_unlabeled_rgb_u8(records: &[FlickrImageRecord]) -> Vec<Vec<u8>> {
    records.iter().map(|r| r.rgb_u8.clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cpu_device() -> Device {
        Device::flex()
    }

    #[test]
    fn m120_dual_tower_param_budget_and_spatial_map_shape() {
        let dev = cpu_device();
        let enc = VisionDualTowerEncoder::new(neuroaxis_core::DEFAULT_CONCEPT_DIM, &dev);
        let params = enc.param_count();
        let fp32_mib = (params as f64 * 4.0) / (1024.0 * 1024.0);
        println!("M120 VisionDualTowerEncoder params={params} ({fp32_mib:.2} MiB FP32)");
        assert!(
            (10_000_000..=20_000_000).contains(&params),
            "expected 10M <= params <= 20M, got {params}"
        );
        assert!(fp32_mib <= 80.0, "expected <= 80 MiB FP32, got {fp32_mib:.2}");

        let imgs = Tensor::<4>::zeros([2, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE], &dev);
        let fwd = enc.forward_all(imgs);
        assert_eq!(fwd.z_shared.dims(), [2, neuroaxis_core::DEFAULT_CONCEPT_DIM]);
        assert_eq!(fwd.z_private.dims(), [2, DEFAULT_PRIVATE_DIM]);
        assert_eq!(
            fwd.spatial_map.dims(),
            [2, DUAL_TOWER_SPATIAL_CHANNELS, DUAL_TOWER_SPATIAL_GRID, DUAL_TOWER_SPATIAL_GRID]
        );
        let norms = fwd
            .z_shared
            .square()
            .sum_dim(1)
            .sqrt()
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        for n in norms {
            assert!((n - 1.0).abs() < 1e-3, "expected unit norm, got {n}");
        }
    }

    #[test]
    fn m120_siglip_loss_is_finite_and_prefers_aligned_pairs() {
        let dev = cpu_device();
        let mut aligned_v = vec![0.0f32; 4 * 8];
        let mut aligned_t = vec![0.0f32; 4 * 8];
        let mut shuffled_t = vec![0.0f32; 4 * 8];
        for i in 0..4 {
            aligned_v[i * 8 + i] = 1.0;
            aligned_t[i * 8 + i] = 1.0;
            shuffled_t[i * 8 + ((i + 1) % 4)] = 1.0;
        }
        let zv = Tensor::<2>::from_data(TensorData::new(aligned_v, [4, 8]), &dev);
        let zt_good = Tensor::<2>::from_data(TensorData::new(aligned_t, [4, 8]), &dev);
        let zt_bad = Tensor::<2>::from_data(TensorData::new(shuffled_t, [4, 8]), &dev);
        let temp = Tensor::<1>::from_data(TensorData::new(vec![10.0f32], [1]), &dev);
        let bias = Tensor::<1>::from_data(TensorData::new(vec![-2.0f32], [1]), &dev);

        let l_good = compute_siglip_loss(zv.clone(), zt_good, temp.clone(), bias.clone())
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let l_bad = compute_siglip_loss(zv, zt_bad, temp, bias)
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(l_good.is_finite() && l_bad.is_finite());
        assert!(l_good < l_bad, "expected aligned loss {l_good} < shuffled loss {l_bad}");
    }

    #[test]
    fn m120_ijepa_block_mask_and_ssl_step_reduces_loss() {
        let mut rng = 42u64;
        let (ctx, tgt) = sample_ijepa_block_masks(DUAL_TOWER_SPATIAL_GRID, 4, &mut rng);
        assert!(!ctx.is_empty() && !tgt.is_empty());
        assert_eq!(ctx.len() + tgt.len(), DUAL_TOWER_PATCH_TOKENS);
        for c in &ctx {
            assert!(!tgt.contains(c), "context and target indices must be disjoint");
        }

        let dev = cpu_device();
        let pred = Tensor::<3>::from_data(TensorData::new(vec![0.5f32; 2 * 4 * 8], [2, 4, 8]), &dev);
        let tgt_t = Tensor::<3>::from_data(TensorData::new(vec![0.5f32; 2 * 4 * 8], [2, 4, 8]), &dev);
        let (loss_same, l1_same, cos_same) = compute_ijepa_loss(pred.clone(), tgt_t);
        let bad_t = Tensor::<3>::from_data(TensorData::new(vec![-0.5f32; 2 * 4 * 8], [2, 4, 8]), &dev);
        let (loss_opp, _, _) = compute_ijepa_loss(pred, bad_t);
        let ls = loss_same.try_into_data().unwrap().convert::<f32>().try_to_vec::<f32>().unwrap()[0];
        let lo = loss_opp.try_into_data().unwrap().convert::<f32>().try_to_vec::<f32>().unwrap()[0];
        let l1s = l1_same.try_into_data().unwrap().convert::<f32>().try_to_vec::<f32>().unwrap()[0];
        let cs = cos_same.try_into_data().unwrap().convert::<f32>().try_to_vec::<f32>().unwrap()[0];
        assert!(ls < lo && l1s < 1e-4 && (cs - 1.0).abs() < 1e-3);
    }

    #[test]
    fn m120_fusion_hygiene_branch_dropout_and_decorrelation() {
        let dev = cpu_device();
        let head = DualTowerFusionHead::new(64, 16, &dev);
        let alphas = head.alpha_gains().unwrap();
        assert!((alphas[0] - 1.0).abs() < 1e-2);
        assert!((alphas[1] - 0.5).abs() < 1e-2);

        let mut rng = 7u64;
        let (m_sem, m_spat) = sample_branch_dropout_masks(32, 0.20, &mut rng, &dev);
        let ms = m_sem.try_into_data().unwrap().convert::<f32>().try_to_vec::<f32>().unwrap();
        let mp = m_spat.try_into_data().unwrap().convert::<f32>().try_to_vec::<f32>().unwrap();
        for (a, b) in ms.iter().zip(mp.iter()) {
            assert!(*a > 0.0 || *b > 0.0, "at least one branch must remain active");
            assert!((a + b - 2.0).abs() < 1e-5, "expected energy-preserving mask sum 2.0");
        }

        let zs = Tensor::<2>::random([16, 32], burn::tensor::Distribution::Normal(0.0, 1.0), &dev);
        let zp = Tensor::<2>::random([16, 16], burn::tensor::Distribution::Normal(0.0, 1.0), &dev);
        let d_loss = compute_cross_decorrelation_loss(zs, zp)
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(d_loss.is_finite() && d_loss >= 0.0);
    }

    #[test]
    fn merge_vision_dual_tower_interpolates_cleanly() {
        let dev = Device::flex();
        let dim = 64usize;
        let base = VisionDualTowerEncoder::new(dim, &dev);
        let ft = VisionDualTowerEncoder::new(dim, &dev);
        let x = Tensor::<4>::zeros([1, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE], &dev);
        let m1 = merge_vision_dual_tower(&base, &ft, 1.0);
        let m0 = merge_vision_dual_tower(&base, &ft, 0.0);
        let m5 = merge_vision_dual_tower(&base, &ft, 0.5);
        let z_base = base.forward(x.clone()).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let z_m1 = m1.forward(x.clone()).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let z_ft = ft.forward(x.clone()).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let z_m0 = m0.forward(x.clone()).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let z_m5 = m5.forward(x).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        for (a, b) in z_base.iter().zip(z_m1.iter()) {
            assert!((a - b).abs() < 1e-4, "alpha=1.0 mismatch: {a} vs {b}");
        }
        for (a, b) in z_ft.iter().zip(z_m0.iter()) {
            assert!((a - b).abs() < 1e-4, "alpha=0.0 mismatch: {a} vs {b}");
        }
        assert!(z_m5.iter().all(|v| v.is_finite()), "alpha=0.5 must be finite");
    }

    #[test]
    fn m120_arm_b_swap_encoder_zero_retrain_alignment() {
        use crate::encoder_alignment::{AlignedEncoderBridge, AnchorPair};
        use neuroaxis_core::{cosine_similarity, l2_normalize};

        let src_dim = 1152usize; // DINOv2-S (384d) + SigLIP 2 (768d)
        let hub_dim = neuroaxis_core::DEFAULT_CONCEPT_DIM;
        let mut rng = 0x120b_2026u64;
        let mut anchors = Vec::with_capacity(64);
        for i in 0..64usize {
            let mut tgt = vec![0.0f32; hub_dim];
            for (j, slot) in tgt.iter_mut().enumerate() {
                *slot = (rand_f32(&mut rng) - 0.5) * 2.0 + if j == (i % hub_dim) { 1.5 } else { 0.0 };
            }
            let tgt = l2_normalize(&tgt);
            let mut src = vec![0.0f32; src_dim];
            for (j, slot) in src.iter_mut().enumerate() {
                let phase = ((j * 13 + 7) as f32) * 0.017;
                *slot = tgt[j % hub_dim] * phase.cos() + tgt[(j * 5 + 3) % hub_dim] * 0.25;
            }
            anchors.push(AnchorPair {
                source_vec: l2_normalize(&src),
                target_hub_vec: tgt,
                concept_id: None,
            });
        }
        let bridge = AlignedEncoderBridge::fit_procrustes(
            neuroaxis_core::ModalityId::vision(),
            neuroaxis_core::ModalityId::vision(),
            &anchors,
            false,
            None,
        )
        .expect("bridge fit must succeed");
        let cos_sum: f32 = anchors
            .iter()
            .map(|a| {
                let p = bridge.project(&a.source_vec).expect("project must succeed");
                cosine_similarity(&p, &a.target_hub_vec)
            })
            .sum();
        let mean_cos = cos_sum / (anchors.len() as f32);
        assert!(
            mean_cos >= 0.90,
            "expected Arm B zero-retrain alignment fit_cos >= 0.90, got {mean_cos:.4}"
        );
    }

    #[test]
    fn m120_rope_dual_tower_handles_multiscale_and_non_square_inputs() {
        let dev = cpu_device();
        let dim = 64usize;
        let enc = VisionDualTowerEncoder::new(dim, &dev);
        for (h, w) in [(128usize, 128usize), (256, 256), (224, 384)] {
            let gh = h / 16;
            let gw = w / 16;
            let imgs = Tensor::<4>::zeros([1, 3, h, w], &dev);
            let fwd = enc.forward_all(imgs);
            assert_eq!(fwd.z_shared.dims(), [1, dim]);
            assert_eq!(fwd.spatial_map.dims(), [1, DUAL_TOWER_SPATIAL_CHANNELS, gh, gw]);
            let z = fwd
                .z_shared
                .try_into_data()
                .unwrap()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(z.iter().all(|v| v.is_finite()), "non-finite output at {h}x{w}");
        }
        // Verify I-JEPA predictor runs at non-square 14x24 grid (224x384).
        let (gh, gw) = (14usize, 24usize);
        let mut rng = 123u64;
        let (ctx_idx, tgt_idx) = sample_ijepa_block_masks_hw(gh, gw, 4, &mut rng);
        assert_eq!(ctx_idx.len() + tgt_idx.len(), gh * gw);
        let imgs = Tensor::<4>::zeros([1, 3, 224, 384], &dev);
        let ctx_toks = enc.spatial.forward_context_tokens(imgs, &ctx_idx);
        let pred = IJepaPredictor::new(&dev);
        let pred_tgt = pred.predict_targets(ctx_toks, &ctx_idx, &tgt_idx, gh, gw);
        assert_eq!(pred_tgt.dims(), [1, tgt_idx.len(), IJEPA_D_MODEL]);
    }

    #[test]
    fn m142_2b_vision_dual_tower_19m_config_param_budget_and_meta_roundtrip() {
        let dev = cpu_device();
        let cfg = VisionDualTowerConfig::m142_19m();
        let enc = VisionDualTowerEncoder::new_with_config(512, cfg, &dev);
        let params = enc.param_count();
        let fp32_mib = (params as f32 * 4.0) / (1024.0 * 1024.0);
        assert_eq!(
            params, 19_418_546,
            "19m Rust param count must match PyTorch trainer exactly"
        );
        assert!((10_000_000..=20_000_000).contains(&params) && fp32_mib <= 80.0);

        let img = Tensor::<4>::ones([1, 3, 256, 256], &dev).mul_scalar(0.25);
        let fwd = enc.forward_all(img.clone());
        assert_eq!(fwd.z_shared.dims(), [1, 512]);
        let pyr = enc.forward_dorsal_pyramid(img.clone());
        assert_eq!(pyr.s1_64.dims(), [1, 96, 64, 64]);
        assert_eq!(pyr.s2_32.dims(), [1, 192, 32, 32]);
        assert_eq!(pyr.spatial_16.dims(), [1, 320, 16, 16]);
        let z_ref = fwd
            .z_shared
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(z_ref.iter().all(|v| v.is_finite()) && z_ref.iter().any(|v| v.abs() > 1e-6));

        let tmp = std::env::temp_dir().join(format!(
            "m142_2b_dual_19m_{}_{}.bpk",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let meta_p = VisionDualTowerMeta::meta_path_for(&tmp);
        enc.save_checkpoint(&tmp).expect("save 19m checkpoint");
        let meta = VisionDualTowerMeta {
            dim: 512,
            param_count: params,
            fp32_mib,
            corpus: "test".to_string(),
            synthetic_distillable_captions: true,
            ijepa_epochs: 0,
            siglip_epochs: 0,
            seed: 42,
            alpha_gains: enc.fusion.alpha_gains().unwrap(),
            siglip_temp: 10.0,
            siglip_bias: -10.0,
            best_val_r1: 0.0,
            best_val_r10: 0.0,
            best_val_negclip_acc: 0.0,
            default_input_size: [256, 256],
            arch_cfg: cfg,
            rgb_mean: None,
            rgb_std: None,
        };
        meta.save(&meta_p).expect("save 19m meta");

        // Reload through default (legacy-shaped) encoder; must auto-rebuild from meta.arch_cfg.
        let reloaded = VisionDualTowerEncoder::new(512, &dev)
            .load_checkpoint(&tmp)
            .expect("auto-rebuild reload 19m checkpoint");
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(&meta_p);
        assert_eq!(reloaded.arch_cfg, cfg);
        let z_got = reloaded
            .forward(img)
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        let max_diff = z_ref
            .iter()
            .zip(z_got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-5, "roundtrip max_diff={max_diff}");

        // Legacy JSON omitting arch_cfg must default to legacy architecture.
        let legacy_json = r#"{"dim":512,"param_count":10765618,"fp32_mib":41.07,"corpus":"permissive","synthetic_distillable_captions":true,"ijepa_epochs":10,"siglip_epochs":24,"seed":42,"alpha_gains":[1.0,0.5],"siglip_temp":10.0,"siglip_bias":-10.0,"best_val_r1":0.1,"best_val_r10":0.5,"best_val_negclip_acc":0.8}"#;
        let parsed: VisionDualTowerMeta =
            serde_json::from_str(legacy_json).expect("legacy meta deserialize");
        assert_eq!(parsed.arch_cfg, VisionDualTowerConfig::default());
        assert_eq!(parsed.rgb_mean, None);
    }

    #[test]
    fn m142_2c_looped_convnext_v2_param_budget_passes_and_meta_roundtrip() {
        let dev = cpu_device();
        let cfg = VisionDualTowerConfig::m142_looped_v2();
        let enc = VisionDualTowerEncoder::new_with_config(512, cfg, &dev);
        let params = enc.param_count();
        let fp32_mib = (params as f32 * 4.0) / (1024.0 * 1024.0);
        assert!(
            (10_000_000..=15_000_000).contains(&params) && fp32_mib <= 60.0,
            "looped_v2 footprint out of budget: {params} params ({fp32_mib:.2} MiB)"
        );

        let mut img_v = vec![0.0_f32; 3 * 256 * 256];
        for c in 0..3usize {
            for y in 0..256usize {
                for x in 0..256usize {
                    img_v[c * 65_536 + y * 256 + x] =
                        ((y as f32) * 0.07 + (x as f32) * 0.05 + (c as f32) * 1.1).sin() * 0.5;
                }
            }
        }
        let img = Tensor::<4>::from_data(TensorData::new(img_v, [1, 3, 256, 256]), &dev);
        let mut s3_vecs = Vec::new();
        for r3 in [1usize, 2, 4] {
            let pyr = enc.forward_dorsal_pyramid_with_passes(img.clone(), 2, r3);
            assert_eq!(pyr.s1_64.dims(), [1, 96, 64, 64]);
            assert_eq!(pyr.s2_32.dims(), [1, 192, 32, 32]);
            assert_eq!(pyr.spatial_16.dims(), [1, 320, 16, 16]);
            let v = pyr
                .spatial_16
                .try_into_data()
                .unwrap()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(v.iter().all(|x| x.is_finite()));
            s3_vecs.push(v);
        }
        let max_diff_slice = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max)
        };
        assert!(max_diff_slice(&s3_vecs[0], &s3_vecs[1]) > 1e-5, "r3=1 vs r3=2 identical");
        assert!(max_diff_slice(&s3_vecs[1], &s3_vecs[2]) > 1e-5, "r3=2 vs r3=4 identical");

        let z_ref = enc
            .forward(img.clone())
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(z_ref.iter().all(|v| v.is_finite()));

        let tmp = std::env::temp_dir().join(format!(
            "m142_2c_looped_v2_{}_{}.bpk",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let meta_p = VisionDualTowerMeta::meta_path_for(&tmp);
        enc.save_checkpoint(&tmp).expect("save looped_v2 ckpt");
        let meta = VisionDualTowerMeta {
            dim: 512,
            param_count: params,
            fp32_mib,
            corpus: "test".to_string(),
            synthetic_distillable_captions: true,
            ijepa_epochs: 0,
            siglip_epochs: 0,
            seed: 42,
            alpha_gains: enc.fusion.alpha_gains().unwrap(),
            siglip_temp: 10.0,
            siglip_bias: -10.0,
            best_val_r1: 0.0,
            best_val_r10: 0.0,
            best_val_negclip_acc: 0.0,
            default_input_size: [256, 256],
            arch_cfg: cfg,
            rgb_mean: Some([0.481, 0.458, 0.408]),
            rgb_std: Some([0.268, 0.261, 0.276]),
        };
        meta.save(&meta_p).expect("save looped_v2 meta");

        let reloaded = VisionDualTowerEncoder::new(512, &dev)
            .load_checkpoint(&tmp)
            .expect("auto-rebuild reload looped_v2 ckpt");
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(&meta_p);
        assert_eq!(reloaded.arch_cfg, cfg);
        let z_got = reloaded
            .forward(img)
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(max_diff_slice(&z_ref, &z_got) <= 1e-5, "looped_v2 roundtrip mismatch");

        let legacy_json = r#"{"dim":512,"param_count":10765618,"fp32_mib":41.07,"corpus":"permissive","synthetic_distillable_captions":true,"ijepa_epochs":10,"siglip_epochs":24,"seed":42,"alpha_gains":[1.0,0.5],"siglip_temp":10.0,"siglip_bias":-10.0,"best_val_r1":0.1,"best_val_r10":0.5,"best_val_negclip_acc":0.8}"#;
        let parsed: VisionDualTowerMeta =
            serde_json::from_str(legacy_json).expect("legacy meta deserialize");
        assert!(!parsed.arch_cfg.convnext_v2);
        assert_eq!(parsed.arch_cfg.convnext_repeats, [1, 1, 1]);
        assert_eq!(parsed.rgb_mean, None);
    }

    #[test]
    fn m146_2_v5b_vision_dual_tower_v2_loads_and_outputs_unit_512d() {
        let ckpt = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/checkpoints/vision_dual_tower_v2_512d.bpk");
        if !ckpt.is_file() {
            return;
        }
        let dev = cpu_device();
        let cfg = VisionDualTowerConfig::m142_looped_v2();
        let enc = VisionDualTowerEncoder::new_with_config(512, cfg, &dev)
            .load_checkpoint(&ckpt)
            .expect("load M146-2 v5b vision_dual_tower_v2_512d.bpk");

        let mut img_v = vec![0.0_f32; 3 * 256 * 256];
        for c in 0..3usize {
            for y in 0..256usize {
                for x in 0..256usize {
                    img_v[c * 65_536 + y * 256 + x] =
                        ((y as f32) * 0.05 + (x as f32) * 0.03 + (c as f32) * 0.9).sin() * 0.5;
                }
            }
        }
        let img = Tensor::<4>::from_data(TensorData::new(img_v, [1, 3, 256, 256]), &dev);
        let z = enc
            .forward(img.clone())
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(z.len(), 512);
        assert!(z.iter().all(|v| v.is_finite()), "non-finite z_hub output");
        let norm: f32 = z.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-3,
            "expected unit-norm 512d embedding, got {norm}"
        );

        let pyr = enc.forward_dorsal_pyramid_with_passes(img, 2, 4);
        assert_eq!(pyr.spatial_16.dims(), [1, 320, 16, 16]);
        let sp = pyr
            .spatial_16
            .try_into_data()
            .unwrap()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(sp.iter().all(|v| v.is_finite()), "non-finite spatial_16 map");
    }
}
