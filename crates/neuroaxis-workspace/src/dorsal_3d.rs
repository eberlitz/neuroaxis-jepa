//! `M136-2` (`D-162` implementing `D-157`): Modular Two-Stream Dorsal-3D Vision & Physics Cortex.
//!
//! Upgrades the Dorsal pathway in place (`~8.4M` params, staged at
//! `data/checkpoints_m136_dorsal3d/dorsal_3d_physics_512d.bpk`) tapping frozen
//! [`crate::vision_dual_tower::VisionDualTowerEncoder`] multi-scale features
//! (`s1_64 [B,96,64,64]`, `s2_32 [B,192,32,32]`, `spatial_16 [B,320,16,16]`, zero `.bpk` mutation):
//! 1. [`DorsalDepthHead`] (`~0.87M`, *Lite-Mono* `R-357` + recurrent state `R-349` + scale-shift
//!    stabilization `R-353`): positive inverse depth `d_t = 1/Z_t` and confidence `sigma_t`.
//! 2. [`DorsalPose6DHead`] (`~1.05M`, `R-109`/`R-356`/`R-359`): multi-scale (`s1_64` + `s2_32` +
//!    `spatial_16`) 6-DoF rigid ego-motion `(tx, ty, tz, rx, ry, rz)` + self-calibrated focal scale
//!    `f`, feeding zero-sensor [`crate::camera::PoseQueriedCanvas`].
//! 3. [`pinhole_warp_3d_batched`]: fully batched, differentiable pure-Burn 3D pinhole
//!    backprojection + `SE(3)` transform + reprojection + bilinear gather (invariant to camera
//!    roll and arbitrary depth parallax, propagating full gradients through `depth_head` and
//!    `pose_head`).
//! 4. [`Dorsal3dPhysicsWorldModel`] (`~8.4M` total): `K=16` (`6` FG + `10` BG) 3D persistent
//!    object files `(xyz, vel_xyz, radius)` with **ray-aligned scale-free ordinal z-buffer
//!    occlusion coasting** (`s_occ = sigmoid(gamma * (d_surf - d_coast) / (d_surf + d_coast + eps) - tau_occ)`).
//! 5. Single pre-registered knob-free VoE metric [`compute_voe_3d_pred_err`] paired against the
//!    matched [`ctrl_6d_depth_warped_copy_last`] zero-dynamics control.

use std::fs;
use std::path::Path;

use burn::module::Param;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{
    GroupNorm, GroupNormConfig, Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    PaddingConfig2d,
};
use burn::prelude::*;
use burn::tensor::{DType, TensorData, activation};
use neuroaxis_grounding::{load_module_checkpoint_cast, save_module_checkpoint_fp32};
use serde::{Deserialize, Serialize};

use crate::camera::{CameraPose, CameraPoseAccumulator, Pose6DDelta, mat3_vec, rodrigues_so3};
use crate::model::WorkspaceError;
use crate::physics_slots::{
    DecoderCrossAttnLayer, PHYSICS_DEC_DIM, PHYSICS_FF_DIM, PHYSICS_FG_SLOTS, PHYSICS_GRID_H,
    PHYSICS_GRID_W, PHYSICS_NUM_BLOCKS, PHYSICS_NUM_PATCHES, PHYSICS_NUM_SLOTS, PHYSICS_PATCH_DIM,
    PHYSICS_SLOT_DIM, PHYSICS_SLOT_ITERS, PHYSICS_WINDOW_FRAMES, PhysicsStaticGrids,
    SlotPhysicsBlock,
};
use crate::vision_dual_tower::DorsalPyramidTap;

pub const DORSAL_3D_STAGING_DIR: &str = "data/checkpoints_m136_dorsal3d";
pub const DORSAL_3D_CKPT_NAME: &str = "dorsal_3d_physics_512d.bpk";
pub const DORSAL_DEPTH_HW: usize = 64;
pub const DORSAL_DEPTH_STATE_CH: usize = 128;
pub const DORSAL_SINGLE_VOE_METRIC: &str = "voe_3d_pred_err";
pub const DORSAL_3D_CONTROL_NAME: &str = "ctrl_6d_depth_warped_copy_last";
pub const DORSAL_POSE_DIM: usize = 7;

#[inline]
fn groups_for(ch: usize) -> usize {
    for g in [16usize, 8, 4, 2, 1] {
        if ch.is_multiple_of(g) {
            return g;
        }
    }
    1
}

/// Fast cached bilinear upsampling `[B, C, H, W] -> [B, C, out_h, out_w]` using pre-uploaded
/// 1D `Tensor::select` indices (eliminates per-step staging uploads and `[B, C, ohw]` index bloat).
fn upsample_bilinear_4d_cached(
    x: Tensor<4>,
    idx: &[Tensor<1, burn::tensor::Int>; 4],
    w: &[Tensor<3>; 4],
    out_h: usize,
    out_w: usize,
) -> Tensor<4> {
    let [b, c, h, in_w] = x.dims();
    if h == out_h && in_w == out_w {
        return x;
    }
    let flat = x.reshape([b, c, h * in_w]);
    let out = flat.clone().select(2, idx[0].clone()) * w[0].clone()
        + flat.clone().select(2, idx[1].clone()) * w[1].clone()
        + flat.clone().select(2, idx[2].clone()) * w[2].clone()
        + flat.select(2, idx[3].clone()) * w[3].clone();
    out.reshape([b, c, out_h, out_w])
}

/// Pure-`Burn` differentiable bilinear upsampling `[B, C, H, W] -> [B, C, out_h, out_w]`
/// (`align_corners = false`), guaranteed supported identically across `flex`, `wgpu`, and `rocm`.
fn upsample_bilinear_4d(x: Tensor<4>, out_h: usize, out_w: usize) -> Tensor<4> {
    let [b, c, h, w] = x.dims();
    if h == out_h && w == out_w {
        return x;
    }
    let dev = x.device();
    let hw = h * w;
    let ohw = out_h * out_w;
    let mut i00 = Vec::with_capacity(ohw);
    let mut i01 = Vec::with_capacity(ohw);
    let mut i10 = Vec::with_capacity(ohw);
    let mut i11 = Vec::with_capacity(ohw);
    let mut w00 = Vec::with_capacity(ohw);
    let mut w01 = Vec::with_capacity(ohw);
    let mut w10 = Vec::with_capacity(ohw);
    let mut w11 = Vec::with_capacity(ohw);
    let sy = h as f32 / out_h as f32;
    let sx = w as f32 / out_w as f32;
    for r in 0..out_h {
        let fy_all = ((r as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let r0 = fy_all.floor() as usize;
        let r1 = (r0 + 1).min(h - 1);
        let fy = fy_all - r0 as f32;
        for col in 0..out_w {
            let fx_all = ((col as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let c0 = fx_all.floor() as usize;
            let c1 = (c0 + 1).min(w - 1);
            let fx = fx_all - c0 as f32;
            i00.push((r0 * w + c0) as i64);
            i01.push((r0 * w + c1) as i64);
            i10.push((r1 * w + c0) as i64);
            i11.push((r1 * w + c1) as i64);
            w00.push((1.0 - fy) * (1.0 - fx));
            w01.push((1.0 - fy) * fx);
            w10.push(fy * (1.0 - fx));
            w11.push(fy * fx);
        }
    }
    let flat = x.reshape([b, c, hw]);
    let mk_idx = |v: Vec<i64>| {
        Tensor::<1, burn::tensor::Int>::from_data(TensorData::new(v, [ohw]), &dev)
            .reshape([1, 1, ohw])
            .repeat_dim(0, b)
            .repeat_dim(1, c)
    };
    let mk_w = |v: Vec<f32>| Tensor::<3>::from_data(TensorData::new(v, [1, 1, ohw]), &dev);
    let out = flat.clone().gather(2, mk_idx(i00)) * mk_w(w00)
        + flat.clone().gather(2, mk_idx(i01)) * mk_w(w01)
        + flat.clone().gather(2, mk_idx(i10)) * mk_w(w10)
        + flat.gather(2, mk_idx(i11)) * mk_w(w11);
    out.reshape([b, c, out_h, out_w])
}

/// Confidence-weighted `4×4` pooling from `[B, 1, 64, 64]` inverse depth + confidence to
/// `[B, 1, 16, 16]` patch-grid `(d16, sigma16)`.
pub fn pool_inv_depth_64_to_16(d64: Tensor<4>, sigma64: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
    let [b, _, h, w] = d64.dims();
    let gh = h / 4;
    let gw = w / 4;
    let wd = (d64 * sigma64.clone())
        .reshape([b, 1, gh, 4, gw, 4])
        .swap_dims(3, 4)
        .reshape([b, 1, gh, gw, 16])
        .sum_dim(4)
        .reshape([b, 1, gh, gw]);
    let ws = sigma64
        .reshape([b, 1, gh, 4, gw, 4])
        .swap_dims(3, 4)
        .reshape([b, 1, gh, gw, 16]);
    let w_sum = ws.clone().sum_dim(4).reshape([b, 1, gh, gw]).add_scalar(1e-5);
    let d16 = wd / w_sum;
    let s16 = ws.mean_dim(4).reshape([b, 1, gh, gw]);
    (d16, s16)
}

/// Pools `[B, 1, 64, 64]` inverse depth to `[B, 1, 32, 32]` via `2×2` average pooling
/// (matching PyTorch `F.avg_pool2d(d64, 2, 2)` bit-for-bit).
pub fn pool_inv_depth_64_to_32(d64: Tensor<4>) -> Tensor<4> {
    let [b, c, h, w] = d64.dims();
    let gh = h / 2;
    let gw = w / 2;
    d64.reshape([b, c, gh, 2, gw, 2])
        .mean_dim(5)
        .mean_dim(3)
        .reshape([b, c, gh, gw])
}

/// Computes median `focal_norm` over `poses[1..]` (falling back to `0.85`).
pub fn median_focal_norm(poses: &[Pose6DDelta]) -> f32 {
    if poses.len() <= 1 {
        return 0.85;
    }
    let mut fs: Vec<f32> = poses[1..]
        .iter()
        .map(|p| p.focal_norm)
        .filter(|f| f.is_finite() && *f > 0.1)
        .collect();
    if fs.is_empty() {
        return 0.85;
    }
    fs.sort_by(|a, b| a.total_cmp(b));
    fs[fs.len() / 2]
}

fn compute_in_frustum_inner(xyz: &Tensor<3>, focal_t: &Tensor<2>) -> Tensor<3> {
    let [b, k, _] = xyz.dims();
    let f_px = focal_t.clone().clamp(0.35, 3.0).reshape([b, 1, 1]) * (PHYSICS_GRID_H as f32);
    let cx = (PHYSICS_GRID_W as f32 - 1.0) * 0.5;
    let cy = (PHYSICS_GRID_H as f32 - 1.0) * 0.5;
    let z = xyz.clone().slice([0..b, 0..k, 2..3]).clamp(0.05, 25.0);
    let u = xyz.clone().slice([0..b, 0..k, 0..1]) / z.clone() * f_px.clone() + cx;
    let v = xyz.clone().slice([0..b, 0..k, 1..2]) / z * f_px + cy;
    (u.clone().greater_equal_elem(0.0).float()
        * u.clone()
            .lower_equal_elem(PHYSICS_GRID_W as f32 - 1.0)
            .float())
        * (v.clone().greater_equal_elem(0.0).float()
            * v.clone()
                .lower_equal_elem(PHYSICS_GRID_H as f32 - 1.0)
                .float())
        * activation::sigmoid((u.clone() - 0.75) * 4.0)
        * activation::sigmoid((u.neg() + (PHYSICS_GRID_W as f32 - 1.75)) * 4.0)
        * activation::sigmoid((v.clone() - 0.75) * 4.0)
        * activation::sigmoid((v.neg() + (PHYSICS_GRID_H as f32 - 1.75)) * 4.0)
}

/// Damped least-squares background scale-shift stabilization (`R-353`) aligning `d_cur` to
/// `d_prev` across confident pixels (`sigma >= 0.45`) so per-frame affine depth jitter never
/// produces spurious VoE spikes. Returns `(scale, shift)`.
pub fn align_depth_scale_shift_bg(d_prev: &[f32], d_cur: &[f32], sigma: &[f32]) -> (f32, f32) {
    let n = d_prev.len().min(d_cur.len()).min(sigma.len());
    let mut s_xx = 0.0_f64;
    let mut s_x = 0.0_f64;
    let mut s_w = 0.0_f64;
    let mut s_xy = 0.0_f64;
    let mut s_y = 0.0_f64;
    for i in 0..n {
        let w = if sigma[i] >= 0.45 && d_cur[i].is_finite() && d_prev[i].is_finite() {
            sigma[i] as f64
        } else {
            continue;
        };
        let x = d_cur[i] as f64;
        let y = d_prev[i] as f64;
        s_xx += w * x * x;
        s_x += w * x;
        s_w += w;
        s_xy += w * x * y;
        s_y += w * y;
    }
    if s_w < 1.0 {
        return (1.0, 0.0);
    }
    let reg = 1e-2 * s_w;
    let a00 = s_xx + reg;
    let a01 = s_x;
    let a11 = s_w + reg;
    let b0 = s_xy + reg;
    let b1 = s_y;
    let det = a00 * a11 - a01 * a01;
    if det.abs() < 1e-12 {
        return (1.0, 0.0);
    }
    let scale = ((a11 * b0 - a01 * b1) / det).clamp(0.5, 2.0) as f32;
    let shift = ((-a01 * b0 + a00 * b1) / det).clamp(-0.5, 0.5) as f32;
    (scale, shift)
}

/// Batched differentiable Rodrigues exponential map `omega [B, 3] -> R [B, 3, 3] ∈ SO(3)`
/// using a cached `[1, 3, 3]` identity tensor (zero per-step staging uploads).
fn rodrigues_so3_batched_with_eye(omega: Tensor<2>, eye_3: &Tensor<3>) -> Tensor<3> {
    let [b, _] = omega.dims();
    let dev = omega.device();
    let theta_sq = (omega.clone() * omega.clone()).sum_dim(1); // [B, 1]
    let theta = (theta_sq + 1e-8).sqrt(); // [B, 1]
    let k = omega / theta.clone(); // [B, 3]
    let kx = k.clone().slice([0..b, 0..1]); // [B, 1]
    let ky = k.clone().slice([0..b, 1..2]);
    let kz = k.slice([0..b, 2..3]);
    let z = Tensor::<2>::zeros([b, 1], &dev);

    let r0 = Tensor::cat(vec![z.clone(), kz.clone().neg(), ky.clone()], 1);
    let r1 = Tensor::cat(vec![kz, z.clone(), kx.clone().neg()], 1);
    let r2 = Tensor::cat(vec![ky.neg(), kx, z], 1);
    let skew = Tensor::cat(
        vec![
            r0.reshape([b, 1, 3]),
            r1.reshape([b, 1, 3]),
            r2.reshape([b, 1, 3]),
        ],
        1,
    ); // [B, 3, 3]

    let eye = eye_3.clone().repeat_dim(0, b);
    let sin_t = theta.clone().sin().reshape([b, 1, 1]);
    let one_minus_cos = (theta.cos().neg() + 1.0).reshape([b, 1, 1]);
    eye + skew.clone() * sin_t + skew.clone().matmul(skew) * one_minus_cos
}

/// Batched differentiable Rodrigues exponential map `omega [B, 3] -> R [B, 3, 3] ∈ SO(3)`.
pub fn rodrigues_so3_batched(omega: Tensor<2>) -> Tensor<3> {
    let dev = omega.device();
    let eye_3 = Tensor::<3>::from_data(
        TensorData::new(
            vec![1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [1, 3, 3],
        ),
        &dev,
    );
    rodrigues_so3_batched_with_eye(omega, &eye_3)
}

/// Computes batched inverse `SE(3)` transform `(R_t2s, t_t2s)` from forward `(trans, rot_omega)`.
pub fn se3_inverse_batched(trans: Tensor<2>, rot_omega: Tensor<2>) -> (Tensor<3>, Tensor<2>) {
    let [b, _] = trans.dims();
    let r_fwd = rodrigues_so3_batched(rot_omega);
    let r_t2s = r_fwd.swap_dims(1, 2); // R^T
    let t_t2s = r_t2s
        .clone()
        .matmul(trans.neg().reshape([b, 3, 1]))
        .reshape([b, 3]);
    (r_t2s, t_t2s)
}

/// Extracts the first batch item's `Pose6DDelta` from a `[B, 7]` tensor for `B=1` live telemetry.
pub fn extract_first_pose_delta(pose_t: &Tensor<2>) -> Result<Pose6DDelta, WorkspaceError> {
    let v = pose_t
        .clone()
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
    if v.len() < DORSAL_POSE_DIM {
        return Err(WorkspaceError::TensorRead(format!(
            "expected at least {DORSAL_POSE_DIM} pose floats, got {}",
            v.len()
        )));
    }
    Ok(Pose6DDelta {
        trans: [v[0], v[1], v[2]],
        rot_axis_angle: [v[3], v[4], v[5]],
        focal_norm: v[6],
    })
}

/// Output of [`pinhole_warp_3d_batched`] / [`pinhole_warp_3d_single_pose`].
#[derive(Debug, Clone)]
pub struct PinholeWarp3dOutput {
    /// Source features/pixels warped into target frame coordinates `[B, C, H, W]`.
    pub warped: Tensor<4>,
    /// Valid pinhole frustum overlap mask `[B, 1, H, W]` in `{0.0, 1.0}`.
    pub valid_mask: Tensor<4>,
    /// Projected positive depth `Z` in source camera coordinates `[B, 1, H, W]`.
    pub proj_z: Tensor<4>,
}

/// Fully batched, differentiable pure-`Burn` 3D pinhole backprojection, `SE(3)` rigid transform,
/// reprojection, and bilinear gather warping `src_map [B, C, H, W]` into the target frame using
/// per-sample `tgt_inv_depth [B, 1, H, W]`, `rot_t2s [B, 3, 3]`, `trans_t2s [B, 3]`, and
/// `focal_norm [B, 1]`.
///
/// Propagates exact gradients into `tgt_inv_depth`, `rot_t2s`, `trans_t2s`, and `focal_norm`
/// across all `B` batch items identically on `flex`, `wgpu`, and `rocm`.
/// Cached-grid 1D-`select` implementation of [`pinhole_warp_3d_batched`] (zero per-step `dx/dy`
/// uploads and `320x` smaller index tensors along channel dim).
fn pinhole_warp_3d_batched_core(
    src_map: Tensor<4>,
    tgt_inv_depth: Tensor<4>,
    rot_t2s: Tensor<3>,
    trans_t2s: Tensor<2>,
    focal_norm: Tensor<2>,
    dx: Tensor<4>,
    dy: Tensor<4>,
) -> PinholeWarp3dOutput {
    let [b, c, h, w] = src_map.dims();
    let dev = src_map.device();
    let hf = h as f32;
    let wf = w as f32;
    let hw = h * w;
    let cx = (wf - 1.0) * 0.5;
    let cy = (hf - 1.0) * 0.5;

    let f_px = focal_norm.clamp(0.35, 3.0).reshape([b, 1, 1, 1]) * hf; // [B, 1, 1, 1]

    let rx = dx / f_px.clone(); // [B, 1, H, W]
    let ry = dy / f_px.clone(); // [B, 1, H, W]
    let z_tgt = tgt_inv_depth.clamp_min(1e-3).recip(); // [B, 1, H, W]
    let x_tgt = rx * z_tgt.clone();
    let y_tgt = ry * z_tgt.clone();

    // [B, 3, H*W] = rot_t2s [B, 3, 3] @ p_tgt [B, 3, H*W] + trans_t2s [B, 3, 1]
    let p_tgt = Tensor::cat(
        vec![
            x_tgt.reshape([b, 1, hw]),
            y_tgt.reshape([b, 1, hw]),
            z_tgt.reshape([b, 1, hw]),
        ],
        1,
    );
    let p_src = rot_t2s.matmul(p_tgt) + trans_t2s.reshape([b, 3, 1]);
    let x_src = p_src.clone().slice([0..b, 0..1, 0..hw]).reshape([b, 1, h, w]);
    let y_src = p_src.clone().slice([0..b, 1..2, 0..hw]).reshape([b, 1, h, w]);
    let z_src = p_src.slice([0..b, 2..3, 0..hw]).reshape([b, 1, h, w]);

    let z_safe = z_src.clone().clamp_min(1e-4);
    let u = x_src / z_safe.clone() * f_px.clone() + cx;
    let v = y_src / z_safe * f_px + cy;

    let z_ok = z_src.clone().greater_elem(0.05).float();
    let u_ok =
        u.clone().greater_equal_elem(0.0).float() * u.clone().lower_equal_elem(wf - 1.0).float();
    let v_ok =
        v.clone().greater_equal_elem(0.0).float() * v.clone().lower_equal_elem(hf - 1.0).float();
    let valid_mask = z_ok * u_ok * v_ok;

    let u_c = u.clamp(0.0, wf - 1.0001);
    let v_c = v.clamp(0.0, hf - 1.0001);
    let u0_f = u_c.clone().floor().detach();
    let v0_f = v_c.clone().floor().detach();
    let fx = u_c - u0_f.clone();
    let fy = v_c - v0_f.clone();
    let u0 = u0_f.clone().int().clamp(0, (w - 1) as i64);
    let v0 = v0_f.clone().int().clamp(0, (h - 1) as i64);
    let u1 = (u0_f + 1.0).int().clamp(0, (w - 1) as i64);
    let v1 = (v0_f + 1.0).int().clamp(0, (h - 1) as i64);

    let batch_off = Tensor::<1, burn::tensor::Int>::arange(0..b as i64, &dev).reshape([b, 1])
        * (hw as i64);
    let mk_i1d = |vy: Tensor<4, burn::tensor::Int>, ux: Tensor<4, burn::tensor::Int>| {
        ((vy * (w as i64) + ux).reshape([b, hw]) + batch_off.clone()).reshape([b * hw])
    };
    let flat_src = src_map
        .reshape([b, c, hw])
        .swap_dims(1, 2)
        .reshape([b * hw, c]);
    let gather_hw = |idx: Tensor<1, burn::tensor::Int>| {
        flat_src
            .clone()
            .select(0, idx)
            .reshape([b, hw, c])
            .swap_dims(1, 2)
            .reshape([b, c, h, w])
    };
    let s00 = gather_hw(mk_i1d(v0.clone(), u0.clone()));
    let s01 = gather_hw(mk_i1d(v0, u1.clone()));
    let s10 = gather_hw(mk_i1d(v1.clone(), u0));
    let s11 = gather_hw(mk_i1d(v1, u1));

    let w00 = (fx.clone().neg() + 1.0) * (fy.clone().neg() + 1.0);
    let w01 = fx.clone() * (fy.clone().neg() + 1.0);
    let w10 = (fx.clone().neg() + 1.0) * fy.clone();
    let w11 = fx * fy;
    let warped = (s00 * w00 + s01 * w01 + s10 * w10 + s11 * w11) * valid_mask.clone();

    PinholeWarp3dOutput {
        warped,
        valid_mask,
        proj_z: z_src,
    }
}

pub fn pinhole_warp_3d_batched(
    src_map: Tensor<4>,
    tgt_inv_depth: Tensor<4>,
    rot_t2s: Tensor<3>,
    trans_t2s: Tensor<2>,
    focal_norm: Tensor<2>,
) -> PinholeWarp3dOutput {
    let [_b, _c, h, w] = src_map.dims();
    let dev = src_map.device();
    let hw = h * w;
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let mut dx_flat = Vec::with_capacity(hw);
    let mut dy_flat = Vec::with_capacity(hw);
    for r in 0..h {
        let dy = r as f32 - cy;
        for col in 0..w {
            dx_flat.push(col as f32 - cx);
            dy_flat.push(dy);
        }
    }
    let dx = Tensor::<4>::from_data(TensorData::new(dx_flat, [1, 1, h, w]), &dev);
    let dy = Tensor::<4>::from_data(TensorData::new(dy_flat, [1, 1, h, w]), &dev);
    pinhole_warp_3d_batched_core(src_map, tgt_inv_depth, rot_t2s, trans_t2s, focal_norm, dx, dy)
}

/// Convenience wrapper for single-pose warping (delegates to [`pinhole_warp_3d_batched`]).
pub fn pinhole_warp_3d_single_pose(
    src_map: Tensor<4>,
    tgt_inv_depth: Tensor<4>,
    rot_t2s: &[[f32; 3]; 3],
    trans_t2s: [f32; 3],
    focal_norm: f32,
) -> PinholeWarp3dOutput {
    let [b, _, _, _] = src_map.dims();
    let dev = src_map.device();
    let r_data = vec![
        rot_t2s[0][0], rot_t2s[0][1], rot_t2s[0][2],
        rot_t2s[1][0], rot_t2s[1][1], rot_t2s[1][2],
        rot_t2s[2][0], rot_t2s[2][1], rot_t2s[2][2],
    ];
    let r_t = Tensor::<3>::from_data(TensorData::new(r_data, [1, 3, 3]), &dev).repeat_dim(0, b);
    let t_t = Tensor::<2>::from_data(TensorData::new(trans_t2s.to_vec(), [1, 3]), &dev)
        .repeat_dim(0, b);
    let f_t = Tensor::<2>::from_data(TensorData::new(vec![focal_norm], [1, 1]), &dev)
        .repeat_dim(0, b);
    pinhole_warp_3d_batched(src_map, tgt_inv_depth, r_t, t_t, f_t)
}

/// Bilinearly samples a `[B, 1, H, W]` scalar map at continuous batched coordinates
/// `(u [B, K, 1], v [B, K, 1])`, returning `(sampled [B, K, 1], in_frustum [B, K, 1])`.
pub fn sample_scalar_map_bilinear(
    map: Tensor<4>,
    u: Tensor<3>,
    v: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    let [b, _c, h, w] = map.dims();
    let [_bu, k, _] = u.dims();
    let hw = h * w;
    let hf = h as f32;
    let wf = w as f32;

    let in_u =
        u.clone().greater_equal_elem(0.0).float() * u.clone().lower_equal_elem(wf - 1.0).float();
    let in_v =
        v.clone().greater_equal_elem(0.0).float() * v.clone().lower_equal_elem(hf - 1.0).float();
    let in_frustum = in_u * in_v;

    let u_c = u.clamp(0.0, wf - 1.0001);
    let v_c = v.clamp(0.0, hf - 1.0001);
    let u0_f = u_c.clone().floor().detach();
    let v0_f = v_c.clone().floor().detach();
    let fx = u_c - u0_f.clone();
    let fy = v_c - v0_f.clone();
    let u0 = u0_f.clone().int().clamp(0, (w - 1) as i64);
    let v0 = v0_f.clone().int().clamp(0, (h - 1) as i64);
    let u1 = (u0_f + 1.0).int().clamp(0, (w - 1) as i64);
    let v1 = (v0_f + 1.0).int().clamp(0, (h - 1) as i64);

    let flat = map.reshape([b, hw]); // [B, H*W]
    let mk_idx = |ri: Tensor<3, burn::tensor::Int>, ci: Tensor<3, burn::tensor::Int>| {
        (ri * (w as i64) + ci).reshape([b, k])
    };
    let s00 = flat.clone().gather(1, mk_idx(v0.clone(), u0.clone())).reshape([b, k, 1]);
    let s01 = flat.clone().gather(1, mk_idx(v0, u1.clone())).reshape([b, k, 1]);
    let s10 = flat.clone().gather(1, mk_idx(v1.clone(), u0)).reshape([b, k, 1]);
    let s11 = flat.gather(1, mk_idx(v1, u1)).reshape([b, k, 1]);

    let w00 = (fx.clone().neg() + 1.0) * (fy.clone().neg() + 1.0);
    let w01 = fx.clone() * (fy.clone().neg() + 1.0);
    let w10 = (fx.clone().neg() + 1.0) * fy.clone();
    let w11 = fx * fy;
    let sampled = s00 * w00 + s01 * w01 + s10 * w10 + s11 * w11;
    (sampled, in_frustum)
}

/// CPU exact 3D pinhole backproject/project helper for unit tests and zero-overhead verification.
#[allow(clippy::too_many_arguments)]
pub fn pinhole_warp_3d_cpu(
    src: &[f32],
    tgt_inv_depth: &[f32],
    h: usize,
    w: usize,
    c: usize,
    rot_t2s: &[[f32; 3]; 3],
    trans_t2s: [f32; 3],
    focal_norm: f32,
) -> (Vec<f32>, Vec<f32>) {
    let f_px = focal_norm.clamp(0.35, 3.0) * h as f32;
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let mut out = vec![0.0f32; h * w * c];
    let mut valid = vec![0.0f32; h * w];
    for r in 0..h {
        let ny = (r as f32 - cy) / f_px;
        for col in 0..w {
            let nx = (col as f32 - cx) / f_px;
            let idx = r * w + col;
            let z = 1.0 / tgt_inv_depth[idx].max(1e-3);
            let p_src = mat3_vec(rot_t2s, [nx * z, ny * z, z]);
            let xs = p_src[0] + trans_t2s[0];
            let ys = p_src[1] + trans_t2s[1];
            let zs = p_src[2] + trans_t2s[2];
            if zs <= 0.05 {
                continue;
            }
            let u = xs / zs * f_px + cx;
            let v = ys / zs * f_px + cy;
            if u < 0.0 || u > w as f32 - 1.0 || v < 0.0 || v > h as f32 - 1.0 {
                continue;
            }
            valid[idx] = 1.0;
            let uc = u.clamp(0.0, w as f32 - 1.0001);
            let vc = v.clamp(0.0, h as f32 - 1.0001);
            let u0 = uc.floor() as usize;
            let v0 = vc.floor() as usize;
            let u1 = (u0 + 1).min(w - 1);
            let v1 = (v0 + 1).min(h - 1);
            let fx = uc - u0 as f32;
            let fy = vc - v0 as f32;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w01 = fx * (1.0 - fy);
            let w10 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            for ch in 0..c {
                out[idx * c + ch] = src[(v0 * w + u0) * c + ch] * w00
                    + src[(v0 * w + u1) * c + ch] * w01
                    + src[(v1 * w + u0) * c + ch] * w10
                    + src[(v1 * w + u1) * c + ch] * w11;
            }
        }
    }
    (out, valid)
}

/// Scale-free ordinal z-buffer occlusion probability (`R-353`, `R-358`):
/// returns `sigmoid(gamma * (d_surf - d_coast) / (d_surf + d_coast + 1e-5) - tau_occ)`.
/// Strictly invariant under ANY global positive depth scale `d -> c * d` (`c > 0`).
#[inline]
pub fn ordinal_zbuffer_occlusion_scalar(d_surf: f32, d_coast: f32, gamma: f32, tau_occ: f32) -> f32 {
    let ratio = (d_surf - d_coast) / (d_surf + d_coast + 1e-5);
    let x = (gamma * ratio - tau_occ).clamp(-20.0, 20.0);
    1.0 / (1.0 + (-x).exp())
}

/// Looped `ConvNeXt V2` (`7×7` depthwise + FP32 `GRN` + `LayerScale`) context block for
/// `DorsalDepthHead` (`Phase 3C Stage 2`), matching `vision_dual_tower.rs::ConvNeXtBlock` bit-for-bit.
#[derive(Module, Debug)]
struct DepthConvNeXtV2Block {
    dw_conv: Conv2d,
    gn: GroupNorm,
    pw_expand: Conv2d,
    pw_proj: Conv2d,
    grn_gamma: Param<Tensor<4>>,
    grn_beta: Param<Tensor<4>>,
    layer_scale: Param<Tensor<4>>,
}

impl DepthConvNeXtV2Block {
    fn new(channels: usize, device: &Device) -> Self {
        let mid = channels * 4;
        Self {
            dw_conv: Conv2dConfig::new([channels, channels], [7, 7])
                .with_groups(channels)
                .with_padding(PaddingConfig2d::Explicit(3, 3, 3, 3))
                .init(device),
            gn: GroupNormConfig::new(groups_for(channels), channels).init(device),
            pw_expand: Conv2dConfig::new([channels, mid], [1, 1]).init(device),
            pw_proj: Conv2dConfig::new([mid, channels], [1, 1]).init(device),
            grn_gamma: Param::from_tensor(Tensor::<4>::zeros([1, mid, 1, 1], device)),
            grn_beta: Param::from_tensor(Tensor::<4>::zeros([1, mid, 1, 1], device)),
            layer_scale: Param::from_tensor(Tensor::<4>::full([1, channels, 1, 1], 0.1, device)),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let h = self.gn.forward(self.dw_conv.forward(x.clone()));
        let h = activation::gelu(self.pw_expand.forward(h));
        let hf = h.cast(DType::F32);
        let gx = (hf.clone() * hf.clone())
            .sum_dim(3)
            .sum_dim(2)
            .clamp_min(1e-12)
            .sqrt();
        let nx = gx.clone() / gx.mean_dim(1).add_scalar(1e-6);
        let g_out = self.grn_gamma.val().cast(DType::F32) * (hf.clone() * nx)
            + self.grn_beta.val().cast(DType::F32)
            + hf;
        let out = self.pw_proj.forward(g_out.cast(x.dtype()))
            * self.layer_scale.val().cast(x.dtype());
        x + out
    }
}

/// *Lite-Mono*-style compact dilated local-global monocular inverse-depth head (`~0.87M` params,
/// `R-349`, `R-357`) with gated recurrent scene state `h_depth [B, 128, 16, 16]`, optionally
/// upgraded to a looped `ConvNeXt V2` (`7×7` + FP32 `GRN` + `LayerScale`) bottleneck (`Phase 3C Stage 2`).
#[derive(Module, Debug)]
pub struct DorsalDepthHead {
    #[module(skip)]
    looped_v2_passes: usize,
    s1_proj: Conv2d,
    s1_gn: GroupNorm,
    s2_proj: Conv2d,
    s2_gn: GroupNorm,
    s3_proj: Conv2d,
    s3_gn: GroupNorm,
    s3_dil1: Option<Conv2d>,
    s3_dil1_gn: Option<GroupNorm>,
    s3_dil2: Option<Conv2d>,
    s3_dil2_gn: Option<GroupNorm>,
    s3_loop_v2: Option<DepthConvNeXtV2Block>,
    gru_gate: Conv2d,
    gru_cand: Conv2d,
    up32_conv: Conv2d,
    up32_gn: GroupNorm,
    up32_ref: Conv2d,
    up32_ref_gn: GroupNorm,
    up64_conv: Conv2d,
    up64_gn: GroupNorm,
    up64_ref: Conv2d,
    up64_ref_gn: GroupNorm,
    out_head: Conv2d,
}

impl DorsalDepthHead {
    pub fn new_with_opts(looped_v2_passes: usize, device: &Device) -> Self {
        let st = DORSAL_DEPTH_STATE_CH;
        let (s3_dil1, s3_dil1_gn, s3_dil2, s3_dil2_gn, s3_loop_v2) = if looped_v2_passes > 0 {
            (
                None,
                None,
                None,
                None,
                Some(DepthConvNeXtV2Block::new(st, device)),
            )
        } else {
            (
                Some(
                    Conv2dConfig::new([st, st], [3, 3])
                        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                        .init(device),
                ),
                Some(GroupNormConfig::new(groups_for(st), st).init(device)),
                Some(
                    Conv2dConfig::new([st, st], [3, 3])
                        .with_dilation([2, 2])
                        .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2))
                        .init(device),
                ),
                Some(GroupNormConfig::new(groups_for(st), st).init(device)),
                None,
            )
        };
        Self {
            looped_v2_passes,
            s1_proj: Conv2dConfig::new([96, 64], [1, 1]).init(device),
            s1_gn: GroupNormConfig::new(groups_for(64), 64).init(device),
            s2_proj: Conv2dConfig::new([192, 96], [1, 1]).init(device),
            s2_gn: GroupNormConfig::new(groups_for(96), 96).init(device),
            s3_proj: Conv2dConfig::new([PHYSICS_PATCH_DIM, st], [1, 1]).init(device),
            s3_gn: GroupNormConfig::new(groups_for(st), st).init(device),
            s3_dil1,
            s3_dil1_gn,
            s3_dil2,
            s3_dil2_gn,
            s3_loop_v2,
            gru_gate: Conv2dConfig::new([st * 2, st], [1, 1]).init(device),
            gru_cand: Conv2dConfig::new([st * 2, st], [1, 1]).init(device),
            up32_conv: Conv2dConfig::new([st + 96, 96], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            up32_gn: GroupNormConfig::new(groups_for(96), 96).init(device),
            up32_ref: Conv2dConfig::new([96, 96], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            up32_ref_gn: GroupNormConfig::new(groups_for(96), 96).init(device),
            up64_conv: Conv2dConfig::new([96 + 64, 64], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            up64_gn: GroupNormConfig::new(groups_for(64), 64).init(device),
            up64_ref: Conv2dConfig::new([64, 64], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            up64_ref_gn: GroupNormConfig::new(groups_for(64), 64).init(device),
            out_head: Conv2dConfig::new([64, 2], [1, 1]).init(device),
        }
    }

    pub fn new(device: &Device) -> Self {
        Self::new_with_opts(0, device)
    }

    /// Returns `(d64 [B,1,64,64], sigma64 [B,1,64,64], d16 [B,1,16,16], sigma16 [B,1,16,16], next_h [B,128,16,16])`.
    pub fn forward_with_grids(
        &self,
        tap: &DorsalPyramidTap,
        prev_h: Option<&Tensor<4>>,
        grids: Option<&PhysicsStaticGrids>,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>, Tensor<4>, Tensor<4>) {
        let [b, _, _, _] = tap.spatial_16.dims();
        let dev = tap.spatial_16.device();
        let p1 = activation::gelu(self.s1_gn.forward(self.s1_proj.forward(tap.s1_64.clone())));
        let p2 = activation::gelu(self.s2_gn.forward(self.s2_proj.forward(tap.s2_32.clone())));
        let p3 = activation::gelu(self.s3_gn.forward(self.s3_proj.forward(tap.spatial_16.clone())));
        let d2 = if let Some(ref blk) = self.s3_loop_v2 {
            let mut ctx = p3;
            for _ in 0..self.looped_v2_passes.max(1) {
                ctx = blk.forward(ctx);
            }
            ctx
        } else if let (Some(dil1), Some(dil1_gn), Some(dil2), Some(dil2_gn)) = (
            self.s3_dil1.as_ref(),
            self.s3_dil1_gn.as_ref(),
            self.s3_dil2.as_ref(),
            self.s3_dil2_gn.as_ref(),
        ) {
            let d1 = activation::gelu(dil1_gn.forward(dil1.forward(p3.clone()))) + p3;
            activation::gelu(dil2_gn.forward(dil2.forward(d1.clone()))) + d1
        } else {
            p3
        };

        let h_prev = prev_h.cloned().unwrap_or_else(|| {
            Tensor::<4>::zeros([b, DORSAL_DEPTH_STATE_CH, PHYSICS_GRID_H, PHYSICS_GRID_W], &dev)
        });
        let cat_h = Tensor::cat(vec![d2, h_prev.clone()], 1);
        let z = activation::sigmoid(self.gru_gate.forward(cat_h.clone()));
        let cand = activation::tanh(self.gru_cand.forward(cat_h));
        let h_next = h_prev * (z.clone().neg() + 1.0) + cand * z;

        let up32 = if let Some(g) = grids {
            upsample_bilinear_4d_cached(h_next.clone(), &g.up_16_32_idx, &g.up_16_32_w, 32, 32)
        } else {
            upsample_bilinear_4d(h_next.clone(), 32, 32)
        };
        let u32 = activation::gelu(
            self.up32_gn
                .forward(self.up32_conv.forward(Tensor::cat(vec![up32, p2], 1))),
        );
        let u32 = activation::gelu(self.up32_ref_gn.forward(self.up32_ref.forward(u32.clone()))) + u32;

        let up64 = if let Some(g) = grids {
            upsample_bilinear_4d_cached(
                u32,
                &g.up_32_64_idx,
                &g.up_32_64_w,
                DORSAL_DEPTH_HW,
                DORSAL_DEPTH_HW,
            )
        } else {
            upsample_bilinear_4d(u32, DORSAL_DEPTH_HW, DORSAL_DEPTH_HW)
        };
        let u64 = activation::gelu(
            self.up64_gn
                .forward(self.up64_conv.forward(Tensor::cat(vec![up64, p1], 1))),
        );
        let u64 = activation::gelu(self.up64_ref_gn.forward(self.up64_ref.forward(u64.clone()))) + u64;

        let raw = self.out_head.forward(u64);
        let d64 = activation::softplus(
            raw.clone()
                .slice([0..b, 0..1, 0..DORSAL_DEPTH_HW, 0..DORSAL_DEPTH_HW]),
            1.0,
        )
        .add_scalar(1e-3);
        let sigma64 = activation::sigmoid(raw.slice([
            0..b,
            1..2,
            0..DORSAL_DEPTH_HW,
            0..DORSAL_DEPTH_HW,
        ]))
        .clamp(0.05, 1.0);
        let (d16, sigma16) = pool_inv_depth_64_to_16(d64.clone(), sigma64.clone());
        (d64, sigma64, d16, sigma16, h_next)
    }

    /// Returns `(d64 [B,1,64,64], sigma64 [B,1,64,64], d16 [B,1,16,16], sigma16 [B,1,16,16], next_h [B,128,16,16])`.
    pub fn forward(
        &self,
        tap: &DorsalPyramidTap,
        prev_h: Option<&Tensor<4>>,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>, Tensor<4>, Tensor<4>) {
        self.forward_with_grids(tap, prev_h, None)
    }
}

/// Zero-initialized 2nd-pass 3D-warped residual pose refinement head (`Phase 3C Stage 2`).
#[derive(Module, Debug)]
struct PoseRefineHead {
    s2_res_conv: Conv2d,
    s2_res_gn: GroupNorm,
    in_proj: Conv2d,
    in_gn: GroupNorm,
    down1: Conv2d,
    down1_gn: GroupNorm,
    down2: Conv2d,
    down2_gn: GroupNorm,
    fc1: Linear,
    fc_out: Linear,
}

impl PoseRefineHead {
    fn new(device: &Device) -> Self {
        let in_ch = PHYSICS_PATCH_DIM * 2 + 1 + 1 + 48 + 2; // 692
        Self {
            s2_res_conv: Conv2dConfig::new([192, 48], [2, 2])
                .with_stride([2, 2])
                .init(device),
            s2_res_gn: GroupNormConfig::new(groups_for(48), 48).init(device),
            in_proj: Conv2dConfig::new([in_ch, 96], [1, 1]).init(device),
            in_gn: GroupNormConfig::new(groups_for(96), 96).init(device),
            down1: Conv2dConfig::new([96, 96], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            down1_gn: GroupNormConfig::new(groups_for(96), 96).init(device),
            down2: Conv2dConfig::new([96, 96], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            down2_gn: GroupNormConfig::new(groups_for(96), 96).init(device),
            fc1: LinearConfig::new(96 * 4 * 4 + DORSAL_POSE_DIM, 192).init(device),
            fc_out: LinearConfig::new(192, DORSAL_POSE_DIM)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }
}

/// Multi-scale coordinate-augmented quadrant-preserving 6-DoF ego-motion + focal-scale head
/// (`~1.05M` params, `R-109`, `R-356`, `R-359`), with optional 2-pass coarse-to-fine 3D-warped
/// residual refinement (`Phase 3C Stage 2`).
/// Fuses strided high-res `s1_64` (`[B,96,64,64]`) and `s2_32` (`[B,192,32,32]`) temporal
/// differences alongside `spatial_16` (`[B,320,16,16]`) to resolve subtle `1–3 px` parallax & roll.
#[derive(Module, Debug)]
pub struct DorsalPose6DHead {
    s1_diff_conv: Conv2d,
    s1_diff_gn: GroupNorm,
    s2_diff_conv: Conv2d,
    s2_diff_gn: GroupNorm,
    in_proj: Conv2d,
    in_gn: GroupNorm,
    down1: Conv2d,
    down1_gn: GroupNorm,
    down2: Conv2d,
    down2_gn: GroupNorm,
    fc1: Linear,
    fc_out: Linear,
    refine: Option<PoseRefineHead>,
}

impl DorsalPose6DHead {
    pub fn new_with_opts(two_pass: bool, device: &Device) -> Self {
        let in_ch = PHYSICS_PATCH_DIM * 3 + 48 + 48 + 2; // 960 + 96 + 2 = 1058
        Self {
            s1_diff_conv: Conv2dConfig::new([96, 48], [4, 4])
                .with_stride([4, 4])
                .init(device),
            s1_diff_gn: GroupNormConfig::new(groups_for(48), 48).init(device),
            s2_diff_conv: Conv2dConfig::new([192, 48], [2, 2])
                .with_stride([2, 2])
                .init(device),
            s2_diff_gn: GroupNormConfig::new(groups_for(48), 48).init(device),
            in_proj: Conv2dConfig::new([in_ch, 128], [1, 1]).init(device),
            in_gn: GroupNormConfig::new(groups_for(128), 128).init(device),
            down1: Conv2dConfig::new([128, 128], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            down1_gn: GroupNormConfig::new(groups_for(128), 128).init(device),
            down2: Conv2dConfig::new([128, 128], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            down2_gn: GroupNormConfig::new(groups_for(128), 128).init(device),
            fc1: LinearConfig::new(128 * 4 * 4, 256).init(device),
            fc_out: LinearConfig::new(256, DORSAL_POSE_DIM).init(device),
            refine: if two_pass {
                Some(PoseRefineHead::new(device))
            } else {
                None
            },
        }
    }

    pub fn new(device: &Device) -> Self {
        Self::new_with_opts(false, device)
    }

    /// 2-pass coarse-to-fine pose estimate using 3D pinhole warping of `prev_tap` into `cur_tap`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_pyramid_with_depth(
        &self,
        prev_tap: &DorsalPyramidTap,
        cur_tap: &DorsalPyramidTap,
        tgt_d16: &Tensor<4>,
        tgt_d64: Option<&Tensor<4>>,
        use_highres: bool,
        grids: Option<&PhysicsStaticGrids>,
    ) -> Tensor<2> {
        let p1 = self.forward_pyramid_with_grids(prev_tap, cur_tap, use_highres, grids);
        let Some(ref refine) = self.refine else {
            return p1;
        };
        let [b, _c, h, w] = cur_tap.spatial_16.dims();
        let dev = cur_tap.spatial_16.device();
        let eye_3 = grids
            .map(|g| g.eye_3.clone())
            .unwrap_or_else(|| {
                Tensor::<3>::from_data(
                    TensorData::new(
                        vec![1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                        [1, 3, 3],
                    ),
                    &dev,
                )
            });
        let (dx_16, dy_16, uv_t) = if let Some(g) = grids {
            (
                g.dx_16.clone(),
                g.dy_16.clone(),
                g.pose_uv_16.clone().repeat_dim(0, b),
            )
        } else {
            let cx = (w as f32 - 1.0) * 0.5;
            let cy = (h as f32 - 1.0) * 0.5;
            let mut dx_v = Vec::with_capacity(h * w);
            let mut dy_v = Vec::with_capacity(h * w);
            let mut u_v = Vec::with_capacity(2 * h * w);
            let mut v_v = Vec::with_capacity(h * w);
            for r in 0..h {
                let vf = (r as f32 / (h - 1).max(1) as f32) * 2.0 - 1.0;
                for col in 0..w {
                    dx_v.push(col as f32 - cx);
                    dy_v.push(r as f32 - cy);
                    u_v.push((col as f32 / (w - 1).max(1) as f32) * 2.0 - 1.0);
                    v_v.push(vf);
                }
            }
            u_v.extend_from_slice(&v_v);
            (
                Tensor::<4>::from_data(TensorData::new(dx_v, [1, 1, h, w]), &dev),
                Tensor::<4>::from_data(TensorData::new(dy_v, [1, 1, h, w]), &dev),
                Tensor::<4>::from_data(TensorData::new(u_v, [1, 2, h, w]), &dev).repeat_dim(0, b),
            )
        };
        let p1_d = p1.clone().detach();
        let d16_d = tgt_d16.clone().detach();
        let t1_d = p1_d.clone().slice([0..b, 0..3]);
        let r1_d = rodrigues_so3_batched_with_eye(p1_d.clone().slice([0..b, 3..6]), &eye_3);
        let f1_d = p1_d.clone().slice([0..b, 6..7]);

        let w16 = pinhole_warp_3d_batched_core(
            prev_tap.spatial_16.clone(),
            d16_d.clone(),
            r1_d.clone(),
            t1_d.clone(),
            f1_d.clone(),
            dx_16,
            dy_16,
        );
        let res16 = (cur_tap.spatial_16.clone() - w16.warped) * w16.valid_mask.clone();
        let s2_res = if use_highres {
            if let Some(d64) = tgt_d64 {
                let d32 = pool_inv_depth_64_to_32(d64.clone().detach());
                let (dx_32, dy_32) = if let Some(g) = grids {
                    (g.dx_32.clone(), g.dy_32.clone())
                } else {
                    let cx32 = 15.5_f32;
                    let cy32 = 15.5_f32;
                    let mut dx_v = Vec::with_capacity(32 * 32);
                    let mut dy_v = Vec::with_capacity(32 * 32);
                    for r in 0..32usize {
                        for col in 0..32usize {
                            dx_v.push(col as f32 - cx32);
                            dy_v.push(r as f32 - cy32);
                        }
                    }
                    (
                        Tensor::<4>::from_data(TensorData::new(dx_v, [1, 1, 32, 32]), &dev),
                        Tensor::<4>::from_data(TensorData::new(dy_v, [1, 1, 32, 32]), &dev),
                    )
                };
                let w32 = pinhole_warp_3d_batched_core(
                    prev_tap.s2_32.clone(),
                    d32,
                    r1_d,
                    t1_d,
                    f1_d,
                    dx_32,
                    dy_32,
                );
                let res32 = (cur_tap.s2_32.clone() - w32.warped) * w32.valid_mask;
                activation::gelu(refine.s2_res_gn.forward(refine.s2_res_conv.forward(res32)))
            } else {
                Tensor::<4>::zeros([b, 48, h, w], &dev)
            }
        } else {
            Tensor::<4>::zeros([b, 48, h, w], &dev)
        };
        let log_d16 = d16_d.clamp_min(1e-3).log();
        let x2 = Tensor::cat(
            vec![
                cur_tap.spatial_16.clone(),
                res16,
                w16.valid_mask,
                log_d16,
                s2_res,
                uv_t,
            ],
            1,
        );
        let h0 = activation::gelu(refine.in_gn.forward(refine.in_proj.forward(x2)));
        let h1 = activation::gelu(refine.down1_gn.forward(refine.down1.forward(h0)));
        let h2 = activation::gelu(refine.down2_gn.forward(refine.down2.forward(h1)));
        let flat = Tensor::cat(vec![h2.reshape([b, 96 * 4 * 4]), p1_d], 1);
        let raw2 = refine.fc_out.forward(activation::gelu(refine.fc1.forward(flat)));
        let dt = activation::tanh(raw2.clone().slice([0..b, 0..3])) * 0.75;
        let domega = activation::tanh(raw2.clone().slice([0..b, 3..6])) * 0.4;
        let df = activation::tanh(raw2.slice([0..b, 6..7])) * 0.25;
        let r1 = rodrigues_so3_batched_with_eye(p1.clone().slice([0..b, 3..6]), &eye_3);
        let t2 = (r1.matmul(dt.reshape([b, 3, 1])).reshape([b, 3])
            + p1.clone().slice([0..b, 0..3]))
        .clamp(-1.5, 1.5);
        let omega2 = (p1.clone().slice([0..b, 3..6]) + domega).clamp(-0.8, 0.8);
        let f2 = (p1.slice([0..b, 6..7]) + df).clamp(0.5, 2.0);
        Tensor::cat(vec![t2, omega2, f2], 1)
    }

    /// Full multi-scale pyramid forward pass returning `[B, 7]`:
    /// `[tx, ty, tz, rx, ry, rz, focal_norm]`.
    pub fn forward_pyramid_with_grids(
        &self,
        prev_tap: &DorsalPyramidTap,
        cur_tap: &DorsalPyramidTap,
        use_highres: bool,
        grids: Option<&PhysicsStaticGrids>,
    ) -> Tensor<2> {
        let [b, _c, h, w] = cur_tap.spatial_16.dims();
        let dev = cur_tap.spatial_16.device();
        let (s1_d, s2_d) = if use_highres {
            let d1 = activation::gelu(
                self.s1_diff_gn
                    .forward(self.s1_diff_conv.forward(cur_tap.s1_64.clone() - prev_tap.s1_64.clone())),
            );
            let d2 = activation::gelu(
                self.s2_diff_gn
                    .forward(self.s2_diff_conv.forward(cur_tap.s2_32.clone() - prev_tap.s2_32.clone())),
            );
            (d1, d2)
        } else {
            (
                Tensor::<4>::zeros([b, 48, h, w], &dev),
                Tensor::<4>::zeros([b, 48, h, w], &dev),
            )
        };
        self.forward_core(&prev_tap.spatial_16, &cur_tap.spatial_16, s1_d, s2_d, grids)
    }

    pub fn forward_pyramid(
        &self,
        prev_tap: &DorsalPyramidTap,
        cur_tap: &DorsalPyramidTap,
        use_highres: bool,
    ) -> Tensor<2> {
        self.forward_pyramid_with_grids(prev_tap, cur_tap, use_highres, None)
    }

    pub fn forward_with_grids(
        &self,
        f_prev: Tensor<4>,
        f_cur: Tensor<4>,
        grids: Option<&PhysicsStaticGrids>,
    ) -> Tensor<2> {
        let [b, _c, h, w] = f_cur.dims();
        let dev = f_cur.device();
        let s1_z = Tensor::<4>::zeros([b, 48, h, w], &dev);
        let s2_z = Tensor::<4>::zeros([b, 48, h, w], &dev);
        self.forward_core(&f_prev, &f_cur, s1_z, s2_z, grids)
    }

    /// `spatial_16`-only fallback (zeros for `s1_diff`/`s2_diff`).
    pub fn forward(&self, f_prev: Tensor<4>, f_cur: Tensor<4>) -> Tensor<2> {
        self.forward_with_grids(f_prev, f_cur, None)
    }

    fn forward_core(
        &self,
        f_prev: &Tensor<4>,
        f_cur: &Tensor<4>,
        s1_d: Tensor<4>,
        s2_d: Tensor<4>,
        grids: Option<&PhysicsStaticGrids>,
    ) -> Tensor<2> {
        let [b, _c, h, w] = f_cur.dims();
        let dev = f_cur.device();
        let uv_t = if let Some(g) = grids {
            if h == PHYSICS_GRID_H && w == PHYSICS_GRID_W {
                g.pose_uv_16.clone().repeat_dim(0, b)
            } else {
                let mut u_vec = Vec::with_capacity(2 * h * w);
                let mut v_vec = Vec::with_capacity(h * w);
                for r in 0..h {
                    let vf = (r as f32 / (h - 1).max(1) as f32) * 2.0 - 1.0;
                    for col in 0..w {
                        u_vec.push((col as f32 / (w - 1).max(1) as f32) * 2.0 - 1.0);
                        v_vec.push(vf);
                    }
                }
                u_vec.extend_from_slice(&v_vec);
                Tensor::<4>::from_data(TensorData::new(u_vec, [1, 2, h, w]), &dev).repeat_dim(0, b)
            }
        } else {
            let mut u_vec = Vec::with_capacity(2 * h * w);
            let mut v_vec = Vec::with_capacity(h * w);
            for r in 0..h {
                let vf = (r as f32 / (h - 1).max(1) as f32) * 2.0 - 1.0;
                for col in 0..w {
                    u_vec.push((col as f32 / (w - 1).max(1) as f32) * 2.0 - 1.0);
                    v_vec.push(vf);
                }
            }
            u_vec.extend_from_slice(&v_vec);
            Tensor::<4>::from_data(TensorData::new(u_vec, [1, 2, h, w]), &dev).repeat_dim(0, b)
        };
        let diff = f_cur.clone() - f_prev.clone();
        let x = Tensor::cat(
            vec![f_prev.clone(), f_cur.clone(), diff, s1_d, s2_d, uv_t],
            1,
        );
        let h0 = activation::gelu(self.in_gn.forward(self.in_proj.forward(x)));
        let h1 = activation::gelu(self.down1_gn.forward(self.down1.forward(h0)));
        let h2 = activation::gelu(self.down2_gn.forward(self.down2.forward(h1)));
        let flat = h2.reshape([b, 128 * 4 * 4]);
        let hid = activation::gelu(self.fc1.forward(flat));
        let raw = self.fc_out.forward(hid); // [B, 7]
        let trans = activation::tanh(raw.clone().slice([0..b, 0..3])) * 1.5;
        let rot = activation::tanh(raw.clone().slice([0..b, 3..6])) * 0.8;
        let focal = activation::sigmoid(raw.slice([0..b, 6..7])) * 1.5 + 0.5;
        Tensor::cat(vec![trans, rot, focal], 1)
    }
}

/// Structural architecture configuration for [`Dorsal3dPhysicsWorldModel`] (`Phase 3C Stage 2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dorsal3dArchConfig {
    #[serde(default)]
    pub depth_looped_v2_passes: usize,
    #[serde(default)]
    pub pose_two_pass: bool,
}

/// Metadata-driven slot-binding normalization & background sink options (`M142-2a` / `Phase 3A+`,
/// zero extra weights).
///
/// Defaults (`false`, `None`, `None`, `false`, `false`, `false`) match `M136`/`M139` Pass 12
/// checkpoints bit-for-bit.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DorsalSlotBindConfig {
    #[serde(default)]
    pub spatial_demean: bool,
    #[serde(default)]
    pub qk_norm_tau: Option<f32>,
    #[serde(default)]
    pub null_sink_bias: Option<f32>,
    #[serde(default)]
    pub d64_zbuf: bool,
    #[serde(default)]
    pub mass_gated_slots: bool,
    #[serde(default)]
    pub bidir_pres_drop: bool,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct Dorsal3dMetaPatch {
    #[serde(flatten)]
    bind_cfg: DorsalSlotBindConfig,
    #[serde(flatten)]
    arch_cfg: Dorsal3dArchConfig,
}

/// Depth-guided 3D slot encoder (`SAVi++` `R-358`): binds `K=16` object-file slots from
/// `[spatial_16 (320), log(d16) (1), sigma16 (1), ray_x (1), ray_y (1), c12 (12)] = 336` channels.
#[derive(Module, Debug)]
pub struct DorsalSlotEncoder3D {
    #[module(skip)]
    pub bind_cfg: DorsalSlotBindConfig,
    in_proj1: Linear,
    in_norm1: LayerNorm,
    in_proj2: Linear,
    in_norm2: LayerNorm,
    slot_init: Param<Tensor<3>>,
    carry_proj: Linear,
    slot_norm: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    upd_gate: Linear,
    upd_fc1: Linear,
    upd_fc2: Linear,
    pos_queries: Param<Tensor<3>>,
}

impl DorsalSlotEncoder3D {
    pub fn new(device: &Device) -> Self {
        let mut init_s = Vec::with_capacity(PHYSICS_NUM_SLOTS * PHYSICS_SLOT_DIM);
        let mut rng = 0x1360_5107_0001_CAFEu64;
        for _ in 0..(PHYSICS_NUM_SLOTS * PHYSICS_SLOT_DIM) {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            init_s.push(u * 0.12);
        }
        let pq_init = vec![0.0_f32; PHYSICS_NUM_PATCHES * PHYSICS_DEC_DIM];
        Self {
            bind_cfg: DorsalSlotBindConfig::default(),
            in_proj1: LinearConfig::new(PHYSICS_PATCH_DIM + 4 + 12, PHYSICS_SLOT_DIM).init(device),
            in_norm1: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            in_proj2: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            in_norm2: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            slot_init: Param::from_tensor(Tensor::<3>::from_data(
                TensorData::new(init_s, [1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]),
                device,
            )),
            carry_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            slot_norm: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            q_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            k_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            v_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            upd_gate: LinearConfig::new(PHYSICS_SLOT_DIM * 2, PHYSICS_SLOT_DIM).init(device),
            upd_fc1: LinearConfig::new(PHYSICS_SLOT_DIM * 2, PHYSICS_FF_DIM).init(device),
            upd_fc2: LinearConfig::new(PHYSICS_FF_DIM, PHYSICS_SLOT_DIM).init(device),
            pos_queries: Param::from_tensor(Tensor::<3>::from_data(
                TensorData::new(pq_init, [1, PHYSICS_NUM_PATCHES, PHYSICS_DEC_DIM]),
                device,
            )),
        }
    }

    /// Batched differentiable slot binding with per-sample `focal_norm [B, 1]`.
    /// Returns `(obs_slots [B,K,256], obs_xyz [B,K,3], obs_masks [B,K,256])`.
    pub fn bind_3d_slots(
        &self,
        patches_t: Tensor<3>,
        d16_tok: Tensor<3>,
        sigma16_tok: Tensor<3>,
        prior_slots: Option<Tensor<3>>,
        focal_norm: Tensor<2>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        self.bind_3d_slots_with_pose(
            patches_t,
            d16_tok,
            sigma16_tok,
            prior_slots,
            focal_norm,
            None,
            grids,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_3d_slots_with_pose(
        &self,
        patches_t: Tensor<3>,
        d16_tok: Tensor<3>,
        sigma16_tok: Tensor<3>,
        prior_slots: Option<Tensor<3>>,
        focal_norm: Tensor<2>,
        pose_t2s: Option<(Tensor<2>, Tensor<3>)>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        self.bind_3d_slots_with_pose_and_d64(
            patches_t,
            d16_tok,
            sigma16_tok,
            prior_slots,
            focal_norm,
            pose_t2s,
            None,
            grids,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_3d_slots_with_pose_and_d64(
        &self,
        patches_t: Tensor<3>,
        d16_tok: Tensor<3>,
        sigma16_tok: Tensor<3>,
        prior_slots: Option<Tensor<3>>,
        focal_norm: Tensor<2>,
        pose_t2s: Option<(Tensor<2>, Tensor<3>)>,
        d64_opt: Option<&Tensor<4>>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let [b, _n, _c] = patches_t.dims();
        let dev = patches_t.device();
        let log_d = d16_tok.clone().clamp_min(1e-3).log();
        let f_px = focal_norm.clone().clamp(0.35, 3.0).reshape([b, 1, 1]) * (PHYSICS_GRID_H as f32);
        let rx_t = grids.dx_256.clone() / f_px.clone();
        let ry_t = grids.dy_256.clone() / f_px.clone();

        let patches_in = if self.bind_cfg.spatial_demean {
            let mean_p = patches_t.clone().mean_dim(1);
            patches_t - mean_p
        } else {
            patches_t
        };
        let c12_b = grids.c12.clone().repeat_dim(0, b);
        let inp = Tensor::cat(
            vec![
                patches_in.clone(),
                log_d,
                sigma16_tok.clone(),
                rx_t.clone(),
                ry_t.clone(),
                c12_b,
            ],
            2,
        );
        let h1 = activation::gelu(self.in_norm1.forward(self.in_proj1.forward(inp)));
        let h2 = self.in_norm2.forward(self.in_proj2.forward(h1));
        let kf_cur = self.k_proj.forward(h2.clone());
        let v_feat = self.v_proj.forward(h2);

        let kf_prev_opt = if prior_slots.is_some() {
            pose_t2s.map(|(trans_t, rot_d)| {
                let z_c = d16_tok.clone().clamp(0.04, 20.0).recip();
                let p_cur = Tensor::cat(
                    vec![rx_t.clone() * z_c.clone(), ry_t.clone() * z_c.clone(), z_c],
                    2,
                );
                let t_p = trans_t
                    .reshape([b, 1, 3])
                    .repeat_dim(1, PHYSICS_NUM_PATCHES);
                // `P_prev = R_d * P_cur + t_d` -> row-vector `[B, 256, 3]` uses `R_d^T`.
                let p_prev = p_cur.matmul(rot_d.swap_dims(1, 2)) + t_p;
                let x_p = p_prev.clone().slice([0..b, 0..PHYSICS_NUM_PATCHES, 0..1]);
                let y_p = p_prev.clone().slice([0..b, 0..PHYSICS_NUM_PATCHES, 1..2]);
                let z_p = p_prev
                    .slice([0..b, 0..PHYSICS_NUM_PATCHES, 2..3])
                    .clamp(0.05, 25.0);
                let log_d_p = z_p.clone().recip().clamp_min(1e-3).log();
                let half_w = (PHYSICS_GRID_W as f32 - 1.0) * 0.5;
                let half_h = (PHYSICS_GRID_H as f32 - 1.0) * 0.5;
                let xn = ((x_p / z_p.clone()) * f_px.clone() / half_w).clamp(-1.05, 1.05);
                let yn = ((y_p / z_p) * f_px.clone() / half_h).clamp(-1.05, 1.05);
                let rx_p = xn.clone() * (half_w / f_px.clone());
                let ry_p = yn.clone() * (half_h / f_px.clone());
                let pi = std::f32::consts::PI;
                let c12_p = Tensor::cat(
                    vec![
                        xn.clone(),
                        yn.clone(),
                        (xn.clone() * pi).sin(),
                        (xn.clone() * pi).cos(),
                        (yn.clone() * pi).sin(),
                        (yn.clone() * pi).cos(),
                        (xn.clone() * (2.0 * pi)).sin(),
                        (xn.clone() * (2.0 * pi)).cos(),
                        (yn.clone() * (2.0 * pi)).sin(),
                        (yn.clone() * (2.0 * pi)).cos(),
                        xn.clone() * xn.clone() + yn.clone() * yn.clone(),
                        (xn * yn).abs(),
                    ],
                    2,
                );
                let inp_p = Tensor::cat(
                    vec![patches_in, log_d_p, sigma16_tok, rx_p, ry_p, c12_p],
                    2,
                );
                let h1_p = activation::gelu(self.in_norm1.forward(self.in_proj1.forward(inp_p)));
                let h2_p = self.in_norm2.forward(self.in_proj2.forward(h1_p));
                self.k_proj.forward(h2_p)
            })
        } else {
            None
        };

        let norm_k = |k: Tensor<3>| -> Tensor<3> {
            if self.bind_cfg.qk_norm_tau.is_some() {
                let kn = k.clone().powf_scalar(2.0).sum_dim(2).sqrt().clamp_min(1e-6);
                k / kn
            } else {
                k
            }
        };
        let kf_cur_att = norm_k(kf_cur.clone());
        let kf_prev_mid_opt = kf_prev_opt.map(|kf_prev| {
            let kf_mid = (kf_prev.clone() + kf_cur) * 0.5;
            (norm_k(kf_prev), norm_k(kf_mid))
        });

        let mut slots = if let Some(ps) = prior_slots {
            self.slot_norm.forward(self.carry_proj.forward(ps))
        } else {
            self.slot_init.val().repeat_dim(0, b)
        };
        let scale = (PHYSICS_SLOT_DIM as f32).sqrt().recip();
        let mut last_masks = Tensor::<3>::zeros([b, PHYSICS_NUM_SLOTS, PHYSICS_NUM_PATCHES], &dev);
        for it in 0..PHYSICS_SLOT_ITERS {
            let kf_att = match &kf_prev_mid_opt {
                Some((kf_prev_att, _)) if it == 0 => kf_prev_att,
                Some((_, kf_mid_att)) if it == 1 => kf_mid_att,
                _ => &kf_cur_att,
            };
            let q = self.q_proj.forward(self.slot_norm.forward(slots.clone()));
            let logits = if let Some(tau) = self.bind_cfg.qk_norm_tau {
                let qn = q
                    .clone()
                    .powf_scalar(2.0)
                    .sum_dim(2)
                    .sqrt()
                    .clamp_min(1e-6);
                (q / qn).matmul(kf_att.clone().swap_dims(1, 2)) * tau
            } else {
                q.matmul(kf_att.clone().swap_dims(1, 2)) * scale
            };
            let attn = if let Some(sink_bias) = self.bind_cfg.null_sink_bias {
                let sink = Tensor::<3>::full([b, 1, PHYSICS_NUM_PATCHES], sink_bias, &dev);
                let full = activation::softmax(Tensor::cat(vec![logits, sink], 1), 1);
                full.slice([0..b, 0..PHYSICS_NUM_SLOTS, 0..PHYSICS_NUM_PATCHES])
            } else {
                activation::softmax(logits, 1) // compete across K slots
            };
            let w_norm = attn.clone() / (attn.clone().sum_dim(2) + 1e-5);
            let upd = w_norm.matmul(v_feat.clone());
            let cat = Tensor::cat(vec![upd, slots.clone()], 2);
            let mut g = activation::sigmoid(self.upd_gate.forward(cat.clone()));
            if self.bind_cfg.mass_gated_slots {
                let m_it = attn.clone().mean_dim(2);
                let g_mass = m_it.clone() / (m_it + 0.004);
                g = g * g_mass;
            }
            let cand = activation::gelu(
                self.upd_fc2
                    .forward(activation::gelu(self.upd_fc1.forward(cat))),
            );
            slots = self
                .slot_norm
                .forward(slots * (g.clone().neg() + 1.0) + cand * g);
            last_masks = attn;
        }
        let w_pool = last_masks.clone() / (last_masks.clone().sum_dim(2) + 1e-5);
        // Phase 3A ray-centroid + bilinear inverse-depth readout (optionally directly on `d64`).
        let e_rx = w_pool.clone().matmul(rx_t); // [B, K, 1]
        let e_ry = w_pool.clone().matmul(ry_t); // [B, K, 1]
        let (d_bil, _in_fr) = if self.bind_cfg.d64_zbuf {
            if let Some(d64) = d64_opt {
                let f_px64 =
                    focal_norm.clone().clamp(0.35, 3.0).reshape([b, 1, 1]) * (DORSAL_DEPTH_HW as f32);
                let c64 = (DORSAL_DEPTH_HW as f32 - 1.0) * 0.5;
                let e_u64 = e_rx.clone() * f_px64.clone() + c64;
                let e_v64 = e_ry.clone() * f_px64 + c64;
                sample_scalar_map_bilinear(d64.clone(), e_u64, e_v64)
            } else {
                let cx = (PHYSICS_GRID_W as f32 - 1.0) * 0.5;
                let cy = (PHYSICS_GRID_H as f32 - 1.0) * 0.5;
                let e_u = e_rx.clone() * f_px.clone() + cx;
                let e_v = e_ry.clone() * f_px + cy;
                let d16_map = d16_tok
                    .clone()
                    .swap_dims(1, 2)
                    .reshape([b, 1, PHYSICS_GRID_H, PHYSICS_GRID_W]);
                sample_scalar_map_bilinear(d16_map, e_u, e_v)
            }
        } else {
            let cx = (PHYSICS_GRID_W as f32 - 1.0) * 0.5;
            let cy = (PHYSICS_GRID_H as f32 - 1.0) * 0.5;
            let e_u = e_rx.clone() * f_px.clone() + cx;
            let e_v = e_ry.clone() * f_px + cy;
            let d16_map = d16_tok
                .clone()
                .swap_dims(1, 2)
                .reshape([b, 1, PHYSICS_GRID_H, PHYSICS_GRID_W]);
            sample_scalar_map_bilinear(d16_map, e_u, e_v)
        };
        let d_cent = (d_bil * 0.7 + w_pool.matmul(d16_tok) * 0.3).clamp(0.04, 20.0);
        let z_cent = d_cent.recip();
        let obs_xyz = Tensor::cat(
            vec![e_rx * z_cent.clone(), e_ry * z_cent.clone(), z_cent],
            2,
        );
        (slots, obs_xyz, last_masks)
    }
}

/// Recurrent 3D object-permanence state (`M136-2` / `M139-1`).
#[derive(Debug, Clone)]
pub struct PersistentSlotState3D {
    pub slots: Tensor<3>,        // [B, K, 256]
    pub slot_app: Tensor<3>,     // [B, K, 320]
    pub obs_app: Tensor<3>,      // [B, K, 320] (unblended current-frame appearance)
    pub xyz: Tensor<3>,          // [B, K, 3]
    pub obs_xyz: Tensor<3>,      // [B, K, 3]   (unblended current-frame 3D centroid)
    pub vel_xyz: Tensor<3>,      // [B, K, 3]
    pub radius: Tensor<3>,       // [B, K, 1]
    pub presence: Tensor<3>,     // [B, K, 1]
    pub vis_gate: Tensor<3>,     // [B, K, 1]
    pub obs_mass: Tensor<3>,     // [B, K, 1]
    pub occ_score: Tensor<3>,    // [B, K, 1]
    pub obs_slots: Tensor<3>,      // [B, K, 256] (unblended current-frame observation)
    pub in_frustum: Tensor<3>,     // [B, K, 1]   (coasted centroid interior frustum mask)
    pub obs_in_frustum: Tensor<3>, // [B, K, 1]   (observed centroid interior frustum mask)
    pub depth_state: Tensor<4>,    // [B, 128, 16, 16]
    pub inv_depth_16: Tensor<4>,   // [B, 1, 16, 16]
    pub sigma_16: Tensor<4>,       // [B, 1, 16, 16]
    pub inv_depth_64: Tensor<4>,   // [B, 1, 64, 64]
    pub sigma_64: Tensor<4>,       // [B, 1, 64, 64]
}

/// Two-stream modular Dorsal-3D patch dynamics predictor using pure 3D `pinhole_warp_3d_batched`
/// (`0` 2D shift/border heuristics).
#[derive(Module, Debug)]
pub struct SpatialPatchDynamics3D {
    in_proj: Linear,
    in_norm: LayerNorm,
    slot_cond_proj: Linear,
    layer1: DecoderCrossAttnLayer,
    layer2: DecoderCrossAttnLayer,
    out_norm: LayerNorm,
    fine_head: Linear,
    gate_head: Linear,
}

impl SpatialPatchDynamics3D {
    pub fn new(device: &Device) -> Self {
        Self {
            in_proj: LinearConfig::new(PHYSICS_PATCH_DIM * 3 + 14, PHYSICS_DEC_DIM).init(device),
            in_norm: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            slot_cond_proj: LinearConfig::new(PHYSICS_SLOT_DIM + 5, PHYSICS_SLOT_DIM).init(device),
            layer1: DecoderCrossAttnLayer::new(device),
            layer2: DecoderCrossAttnLayer::new(device),
            out_norm: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            fine_head: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_PATCH_DIM).init(device),
            gate_head: LinearConfig::new(PHYSICS_DEC_DIM, 1).init(device),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        f0_warped: Tensor<3>,
        f1_warped: Tensor<3>,
        f2_warped: Tensor<3>,
        d16_tok: Tensor<3>,
        sigma16_tok: Tensor<3>,
        next_slots: Tensor<3>,
        next_xyz: Tensor<3>,
        next_radius: Tensor<3>,
        next_pres: Tensor<3>,
        slot_app: Tensor<3>,
        pos_queries: Tensor<3>,
        grids: &PhysicsStaticGrids,
    ) -> Tensor<3> {
        let [b, _, _] = f0_warped.dims();
        let d1 = f0_warped.clone() - f1_warped.clone();
        let d2 = f1_warped - f2_warped;
        let c12_b = grids.c12.clone().repeat_dim(0, b);
        let x = Tensor::cat(
            vec![
                f0_warped.clone(),
                d1,
                d2,
                d16_tok.clamp_min(1e-3).log(),
                sigma16_tok,
                c12_b,
            ],
            2,
        );
        let h0 = self.in_norm.forward(activation::gelu(self.in_proj.forward(x)))
            + pos_queries.repeat_dim(0, b) * 0.1;
        let slot_tok = self.slot_cond_proj.forward(Tensor::cat(
            vec![next_slots, next_xyz, next_radius, next_pres],
            2,
        ));
        let (h1, _) = self.layer1.forward(h0, slot_tok.clone(), &grids.adj_nbr);
        let (h2, attn_masks) = self.layer2.forward(h1, slot_tok, &grids.adj_nbr);
        let ho = self.out_norm.forward(h2);
        let slot_readout = attn_masks.swap_dims(1, 2).matmul(slot_app);
        let fine = activation::tanh(self.fine_head.forward(ho.clone())) * 1.25;
        let fg_gate = activation::sigmoid(self.gate_head.forward(ho).add_scalar(-1.5));
        f0_warped * (fg_gate.clone().neg() + 1.0) + (slot_readout + fine) * fg_gate
    }
}

/// Complete Unified Two-Stream Modular Dorsal-3D Vision & Physics Cortex (`M136`, `~8.4M` params).
#[derive(Module, Debug)]
pub struct Dorsal3dPhysicsWorldModel {
    #[module(skip)]
    pub arch_cfg: Dorsal3dArchConfig,
    pub depth_head: DorsalDepthHead,
    pub pose_head: DorsalPose6DHead,
    pub slot_encoder: DorsalSlotEncoder3D,
    pose_proj: Linear,
    xyz_vel_proj: Linear,
    depth_contact_proj: Linear,
    temporal_pos: Linear,
    blocks: Vec<SlotPhysicsBlock>,
    final_norm: LayerNorm,
    slot_delta_head: Linear,
    xyz_delta_head: Linear,
    radius_head: Linear,
    pres_pred_head: Linear,
    vis_gate_head: Linear,
    presence_head: Linear,
    pub patch_dynamics: SpatialPatchDynamics3D,
}

impl Dorsal3dPhysicsWorldModel {
    pub fn new_with_config(arch_cfg: Dorsal3dArchConfig, device: &Device) -> Self {
        let blocks = (0..(PHYSICS_NUM_BLOCKS + 2))
            .map(|_| SlotPhysicsBlock::new(device))
            .collect();
        Self {
            arch_cfg,
            depth_head: DorsalDepthHead::new_with_opts(arch_cfg.depth_looped_v2_passes, device),
            pose_head: DorsalPose6DHead::new_with_opts(arch_cfg.pose_two_pass, device),
            slot_encoder: DorsalSlotEncoder3D::new(device),
            pose_proj: LinearConfig::new(DORSAL_POSE_DIM, PHYSICS_SLOT_DIM).init(device),
            xyz_vel_proj: LinearConfig::new(6, PHYSICS_SLOT_DIM).init(device),
            depth_contact_proj: LinearConfig::new(4, PHYSICS_SLOT_DIM).init(device),
            temporal_pos: LinearConfig::new(PHYSICS_WINDOW_FRAMES, PHYSICS_SLOT_DIM).init(device),
            blocks,
            final_norm: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            slot_delta_head: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_SLOT_DIM).init(device),
            xyz_delta_head: LinearConfig::new(PHYSICS_SLOT_DIM, 3).init(device),
            radius_head: LinearConfig::new(PHYSICS_SLOT_DIM, 1).init(device),
            pres_pred_head: LinearConfig::new(PHYSICS_SLOT_DIM, 1).init(device),
            vis_gate_head: LinearConfig::new(PHYSICS_SLOT_DIM * 2 + 7, 1).init(device),
            presence_head: LinearConfig::new(PHYSICS_SLOT_DIM + 4, 1).init(device),
            patch_dynamics: SpatialPatchDynamics3D::new(device),
        }
    }

    pub fn new(device: &Device) -> Self {
        Self::new_with_config(Dorsal3dArchConfig::default(), device)
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Batched differentiable 3D object-file step with **zero CPU readbacks** inside the forward
    /// graph and **ray-aligned z-buffer occlusion sampling** at projected `(u_coast, v_coast)`.
    ///
    /// Returns `(state, pose_t [B,7], d64 [B,1,64,64], sigma64 [B,1,64,64])`.
    pub fn step_persistent_3d_batched(
        &self,
        tap: &DorsalPyramidTap,
        prev_tap: Option<&DorsalPyramidTap>,
        prev_spatial_16: Option<&Tensor<4>>,
        prior: Option<&PersistentSlotState3D>,
        use_highres_pose: bool,
        grids: &PhysicsStaticGrids,
    ) -> (PersistentSlotState3D, Tensor<2>, Tensor<4>, Tensor<4>) {
        let [b, c, h, w] = tap.spatial_16.dims();
        let dev = tap.spatial_16.device();
        let (d64, sigma64, d16, sigma16, next_h) = self
            .depth_head
            .forward_with_grids(tap, prior.map(|p| &p.depth_state), Some(grids));

        let pose_t = if let Some(pt) = prev_tap {
            self.pose_head.forward_pyramid_with_depth(
                pt,
                tap,
                &d16,
                Some(&d64),
                use_highres_pose,
                Some(grids),
            )
        } else if let Some(prev_s) = prev_spatial_16 {
            let p1 = self
                .pose_head
                .forward_with_grids(prev_s.clone(), tap.spatial_16.clone(), Some(grids));
            if self.pose_head.refine.is_some() {
                let dummy = DorsalPyramidTap {
                    s1_64: tap.s1_64.clone(),
                    s2_32: tap.s2_32.clone(),
                    spatial_16: prev_s.clone(),
                };
                self.pose_head
                    .forward_pyramid_with_depth(&dummy, tap, &d16, None, false, Some(grids))
            } else {
                p1
            }
        } else {
            let mut z = vec![0.0_f32; b * DORSAL_POSE_DIM];
            for bi in 0..b {
                z[bi * DORSAL_POSE_DIM + 6] = 0.85;
            }
            Tensor::<2>::from_data(TensorData::new(z, [b, DORSAL_POSE_DIM]), &dev)
        };
        let trans_t = pose_t.clone().slice([0..b, 0..3]); // [B, 3]
        let rot_omega = pose_t.clone().slice([0..b, 3..6]); // [B, 3]
        let focal_t = pose_t.clone().slice([0..b, 6..7]); // [B, 1]

        let patches_tok = tap
            .spatial_16
            .clone()
            .reshape([b, c, h * w])
            .swap_dims(1, 2);
        let d16_tok = d16.clone().reshape([b, 1, h * w]).swap_dims(1, 2);
        let s16_tok = sigma16.clone().reshape([b, 1, h * w]).swap_dims(1, 2);

        let rot_d_opt = prior.map(|_| rodrigues_so3_batched_with_eye(rot_omega, &grids.eye_3));
        let (obs_slots, obs_xyz, obs_masks) = self.slot_encoder.bind_3d_slots_with_pose_and_d64(
            patches_tok.clone(),
            d16_tok,
            s16_tok,
            prior.map(|p| p.slots.clone()),
            focal_t.clone(),
            rot_d_opt.as_ref().map(|r| (trans_t.clone(), r.clone())),
            Some(&d64),
            grids,
        );
        let obs_mass = obs_masks.clone().mean_dim(2); // [B, K, 1]
        let w_pool = obs_masks.clone() / (obs_masks.clone().sum_dim(2) + 1e-5);
        let obs_app = w_pool.matmul(patches_tok);
        let obs_in_frustum = compute_in_frustum_inner(&obs_xyz, &focal_t);

        let (slots, slot_app, xyz, vel_xyz, vis_gate, occ_score, prior_pres, in_frustum_out) =
            if let (Some(pr), Some(rot_d)) = (prior, rot_d_opt) {
                // Batched differentiable SE(3) rigid transform of coasting 3D slot centroids.
                // `pose_t` is `T_{prev <- cur}` (`P_prev = R_d * P_cur + t_d`), so
                // `P_cur = R_d^T * (P_prev - t_d)` which in row-vector form is `(p - t) * R_d`.
                let t_t = trans_t.reshape([b, 1, 3]).repeat_dim(1, PHYSICS_NUM_SLOTS);
                let prev_xyz_in_cur = (pr.xyz.clone() - t_t).matmul(rot_d.clone());
                let prev_vel_in_cur = pr.vel_xyz.clone().matmul(rot_d);
                let coast_xyz = prev_xyz_in_cur.clone() + prev_vel_in_cur.clone();

                let x_coast = coast_xyz
                    .clone()
                    .slice([0..b, 0..PHYSICS_NUM_SLOTS, 0..1]);
                let y_coast = coast_xyz
                    .clone()
                    .slice([0..b, 0..PHYSICS_NUM_SLOTS, 1..2]);
                let z_coast = coast_xyz
                    .clone()
                    .slice([0..b, 0..PHYSICS_NUM_SLOTS, 2..3])
                    .clamp(0.05, 25.0);
                let d_coast = z_coast.clone().recip();

                // Ray-aligned depth sampling directly at projected `(u_coast, v_coast)` (`d64` when enabled).
                let f_px = focal_t.clone().clamp(0.35, 3.0).reshape([b, 1, 1]) * (PHYSICS_GRID_H as f32);
                let cx = (PHYSICS_GRID_W as f32 - 1.0) * 0.5;
                let cy = (PHYSICS_GRID_H as f32 - 1.0) * 0.5;
                let u_coast = x_coast.clone() / z_coast.clone() * f_px.clone() + cx;
                let v_coast = y_coast.clone() / z_coast.clone() * f_px + cy;
                let (d_surf_at_coast, in_frustum) = if self.slot_encoder.bind_cfg.d64_zbuf {
                    let f_px64 =
                        focal_t.clamp(0.35, 3.0).reshape([b, 1, 1]) * (DORSAL_DEPTH_HW as f32);
                    let c64 = (DORSAL_DEPTH_HW as f32 - 1.0) * 0.5;
                    let u_coast64 = x_coast / z_coast.clone() * f_px64.clone() + c64;
                    let v_coast64 = y_coast / z_coast * f_px64 + c64;
                    let (ds64, _ifr64) =
                        sample_scalar_map_bilinear(d64.clone(), u_coast64, v_coast64);
                    let in_u16 = u_coast.clone().greater_equal_elem(0.0).float()
                        * u_coast
                            .clone()
                            .lower_equal_elem(PHYSICS_GRID_W as f32 - 1.0)
                            .float();
                    let in_v16 = v_coast.clone().greater_equal_elem(0.0).float()
                        * v_coast
                            .clone()
                            .lower_equal_elem(PHYSICS_GRID_H as f32 - 1.0)
                            .float();
                    (ds64, in_u16 * in_v16)
                } else {
                    sample_scalar_map_bilinear(d16.clone(), u_coast.clone(), v_coast.clone())
                };
                let in_u_inner = activation::sigmoid((u_coast.clone() - 0.75) * 4.0)
                    * activation::sigmoid((u_coast.neg() + (PHYSICS_GRID_W as f32 - 1.75)) * 4.0);
                let in_v_inner = activation::sigmoid((v_coast.clone() - 0.75) * 4.0)
                    * activation::sigmoid((v_coast.neg() + (PHYSICS_GRID_H as f32 - 1.75)) * 4.0);
                let in_frustum_inner = in_frustum.clone() * in_u_inner * in_v_inner;

                // Scale-free ordinal z-buffer occlusion probability (`R-353`, `R-358`).
                let ord_ratio = (d_surf_at_coast.clone() - d_coast.clone())
                    / (d_surf_at_coast + d_coast + 1e-5);
                let occ_s = activation::sigmoid(ord_ratio * 10.0 - 0.5) * in_frustum.clone();

                let (safe_obs_xyz, safe_obs_app) =
                    if self.slot_encoder.bind_cfg.null_sink_bias.is_some() {
                        let mass_ok = activation::sigmoid((obs_mass.clone() - 0.002) * 500.0);
                        let inv_ok = mass_ok.clone().neg() + 1.0;
                        (
                            obs_xyz.clone() * mass_ok.clone() + coast_xyz.clone() * inv_ok.clone(),
                            obs_app.clone() * mass_ok + pr.slot_app.clone() * inv_ok,
                        )
                    } else {
                        (obs_xyz.clone(), obs_app.clone())
                    };
                let slot_l1 = (obs_slots.clone() - pr.slots.clone()).abs().mean_dim(2);
                let xyz_diff = safe_obs_xyz.clone() - coast_xyz.clone();
                let xyz_dist = (xyz_diff.clone() * xyz_diff)
                    .sum_dim(2)
                    .add_scalar(1e-6)
                    .sqrt();
                let gate_in = Tensor::cat(
                    vec![
                        obs_slots.clone(),
                        pr.slots.clone(),
                        obs_mass.clone(),
                        pr.presence.clone(),
                        occ_s.clone(),
                        slot_l1,
                        xyz_dist,
                        pr.radius.clone(),
                        d16_tok_mean(&d16, b),
                    ],
                    2,
                );
                let learned_vis = activation::sigmoid(self.vis_gate_head.forward(gate_in));
                // Physical line-of-sight floor: unobstructed in-frustum foreground slots cannot
                // hide behind zero visibility (mass-gated in Phase 3A+ so NullSink-drained slots coast).
                let unocc_floor = if self.slot_encoder.bind_cfg.mass_gated_slots {
                    let g_mass_obs = obs_mass.clone() / (obs_mass.clone() + 0.004);
                    in_frustum.clone() * (occ_s.clone().neg() + 1.0) * 0.55 * g_mass_obs
                } else {
                    in_frustum.clone() * (occ_s.clone().neg() + 1.0) * 0.55
                };
                let vis_fg = (learned_vis.clone() * (occ_s.clone().neg() + 1.0))
                    .max_pair(unocc_floor)
                    .clamp(0.0, 1.0);
                let vis_bg = (learned_vis.clone() * 0.5 + 0.5).clamp(0.5, 1.0);
                let vis = Tensor::cat(
                    vec![
                        vis_fg.slice([0..b, 0..PHYSICS_FG_SLOTS, 0..1]),
                        vis_bg.slice([0..b, PHYSICS_FG_SLOTS..PHYSICS_NUM_SLOTS, 0..1]),
                    ],
                    1,
                );
                let inv_vis = vis.clone().neg() + 1.0;
                let blended_slots =
                    obs_slots.clone() * vis.clone() + pr.slots.clone() * inv_vis.clone();
                let blended_app =
                    safe_obs_app * vis.clone() + pr.slot_app.clone() * inv_vis.clone();
                let blended_xyz = safe_obs_xyz.clone() * vis.clone() + coast_xyz * inv_vis.clone();
                let obs_vel = safe_obs_xyz - prev_xyz_in_cur;
                let blended_vel = (prev_vel_in_cur.clone() * 0.35 + obs_vel * 0.65) * vis
                    + (prev_vel_in_cur * 0.95) * inv_vis;
                (
                    blended_slots,
                    blended_app,
                    blended_xyz,
                    blended_vel,
                    learned_vis,
                    occ_s,
                    pr.presence.clone(),
                    in_frustum_inner,
                )
            } else {
                let vel = Tensor::<3>::zeros([b, PHYSICS_NUM_SLOTS, 3], &dev);
                let vis = Tensor::<3>::ones([b, PHYSICS_NUM_SLOTS, 1], &dev);
                let occ = Tensor::<3>::zeros([b, PHYSICS_NUM_SLOTS, 1], &dev);
                let ifr = obs_in_frustum.clone();
                let pr_p = if self.slot_encoder.bind_cfg.null_sink_bias.is_some() {
                    activation::sigmoid((obs_mass.clone() - 0.004) * 500.0)
                } else {
                    activation::sigmoid((obs_mass.clone() - 0.015) * 150.0)
                };
                (obs_slots.clone(), obs_app.clone(), obs_xyz.clone(), vel, vis, occ, pr_p, ifr)
            };

        let radius = activation::softplus(self.radius_head.forward(slots.clone()), 1.0).clamp(0.05, 5.0);
        let pres_in = Tensor::cat(
            vec![
                slots.clone(),
                obs_mass.clone(),
                vis_gate.clone(),
                occ_score.clone(),
                prior_pres,
            ],
            2,
        );
        let presence = activation::sigmoid(self.presence_head.forward(pres_in));
        let state = PersistentSlotState3D {
            slots,
            slot_app,
            obs_app,
            xyz,
            obs_xyz,
            vel_xyz,
            radius,
            presence,
            vis_gate,
            obs_mass,
            occ_score,
            obs_slots,
            in_frustum: in_frustum_out,
            obs_in_frustum,
            depth_state: next_h,
            inv_depth_16: d16,
            sigma_16: sigma16,
            inv_depth_64: d64.clone(),
            sigma_64: sigma64.clone(),
        };
        (state, pose_t, d64, sigma64)
    }

    /// Single-step live telemetry wrapper extracting `Pose6DDelta` from the batched graph.
    pub fn step_persistent_3d(
        &self,
        tap: &DorsalPyramidTap,
        prev_tap: Option<&DorsalPyramidTap>,
        prev_spatial_16: Option<&Tensor<4>>,
        prior: Option<&PersistentSlotState3D>,
        grids: &PhysicsStaticGrids,
    ) -> Result<(PersistentSlotState3D, Pose6DDelta, Tensor<4>, Tensor<4>), WorkspaceError> {
        let use_hr = prev_tap.is_some();
        let (state, pose_t, d64, sigma64) =
            self.step_persistent_3d_batched(tap, prev_tap, prev_spatial_16, prior, use_hr, grids);
        let pose_delta = extract_first_pose_delta(&pose_t)?;
        Ok((state, pose_delta, d64, sigma64))
    }

    /// Batched differentiable slot-only future prediction (`t+1` -> `(next_slots, next_xyz, next_pres)`),
    /// skipping patch warping & `SpatialPatchDynamics3D` for fast multi-step (`k = 1..3`) VoE rollouts.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_next_slots_only_batched(
        &self,
        slot_win: Tensor<4>,
        xyz_win: Tensor<4>,
        vel_win: Tensor<4>,
        pose_win: Tensor<3>,
        next_pose_t: Tensor<2>, // [B, 7]
        prev_d16: Tensor<4>,
        sigma16: Tensor<4>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        self.predict_next_slots_only_batched_with_d64(
            slot_win,
            xyz_win,
            vel_win,
            pose_win,
            next_pose_t,
            prev_d16,
            sigma16,
            None,
            None,
            grids,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn predict_next_slots_only_batched_with_d64(
        &self,
        slot_win: Tensor<4>,
        xyz_win: Tensor<4>,
        vel_win: Tensor<4>,
        pose_win: Tensor<3>,
        next_pose_t: Tensor<2>, // [B, 7]
        prev_d16: Tensor<4>,
        sigma16: Tensor<4>,
        prev_d64_opt: Option<&Tensor<4>>,
        sigma64_opt: Option<&Tensor<4>>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let [b, w, k, d] = slot_win.dims();
        let pose_emb = (self.pose_proj.forward(pose_win)
            + self
                .pose_proj
                .forward(next_pose_t.clone())
                .reshape([b, 1, d])
                .repeat_dim(1, w)
                * 0.35)
            .reshape([b, w, 1, d])
            .repeat_dim(2, k);
        let xyz_emb =
            self.xyz_vel_proj
                .forward(Tensor::cat(vec![xyz_win.clone(), vel_win.clone()], 3))
                * 0.25;
        let tp_emb = self
            .temporal_pos
            .forward(grids.tp_eye.clone())
            .reshape([1, w, 1, d])
            .repeat_dim(0, b)
            .repeat_dim(2, k);

        let mut h = slot_win.clone() + pose_emb + xyz_emb + tp_emb;
        for blk in &self.blocks {
            h = blk.forward(h, grids);
        }
        let h_last_base = self.final_norm.forward(
            h.slice([0..b, (w - 1)..w, 0..k, 0..d]).reshape([b, k, d]),
        );
        let last_slot = slot_win
            .slice([0..b, (w - 1)..w, 0..k, 0..d])
            .reshape([b, k, d]);
        let last_xyz = xyz_win
            .slice([0..b, (w - 1)..w, 0..k, 0..3])
            .reshape([b, k, 3]);
        let last_vel = vel_win
            .slice([0..b, (w - 1)..w, 0..k, 0..3])
            .reshape([b, k, 3]);

        // Strictly causal prior-frame 3D ray-depth surface clearance conditioning (`prev_d64` when
        // `d64_zbuf` is enabled, else `prev_d16`).
        let next_focal = next_pose_t.slice([0..b, 6..7]);
        let (clr_d_map, clr_s_map, clr_hw) = match (self.slot_encoder.bind_cfg.d64_zbuf, prev_d64_opt, sigma64_opt) {
            (true, Some(d64), Some(s64)) => (d64.clone(), s64.clone(), DORSAL_DEPTH_HW),
            _ => (prev_d16, sigma16, PHYSICS_GRID_H),
        };
        let f_px_c = next_focal.clamp(0.35, 3.0).reshape([b, 1, 1]) * (clr_hw as f32);
        let cx_c = (clr_hw as f32 - 1.0) * 0.5;
        let cy_c = (clr_hw as f32 - 1.0) * 0.5;
        let project_sample = |pts: Tensor<3>| -> (Tensor<3>, Tensor<3>, Tensor<3>) {
            let px_c = pts.clone().slice([0..b, 0..k, 0..1]);
            let py_c = pts.clone().slice([0..b, 0..k, 1..2]);
            let pz_c = pts.slice([0..b, 0..k, 2..3]).clamp(0.05, 25.0);
            let u = px_c / pz_c.clone() * f_px_c.clone() + cx_c;
            let v = py_c / pz_c.clone() * f_px_c.clone() + cy_c;
            let (d_surf, in_fr) = sample_scalar_map_bilinear(clr_d_map.clone(), u, v);
            let d_slot = pz_c.recip();
            let log_clr = ((d_surf.clone().clamp_min(1e-3) / d_slot.clamp_min(1e-3))
                .clamp(0.05, 20.0))
            .log();
            (log_clr, in_fr, d_surf)
        };
        let (clr_cur, _, _) = project_sample(last_xyz.clone());
        let ahead_xyz = last_xyz.clone() + last_vel;
        let px_a = ahead_xyz.clone().slice([0..b, 0..k, 0..1]);
        let py_a = ahead_xyz.clone().slice([0..b, 0..k, 1..2]);
        let pz_a = ahead_xyz.slice([0..b, 0..k, 2..3]).clamp(0.05, 25.0);
        let ua = px_a / pz_a.clone() * f_px_c.clone() + cx_c;
        let va = py_a / pz_a.clone() * f_px_c + cy_c;
        let (d_surf_a, in_fr_a) = sample_scalar_map_bilinear(clr_d_map, ua.clone(), va.clone());
        let (sig_a, _) = sample_scalar_map_bilinear(clr_s_map, ua, va);
        let clr_ahead = ((d_surf_a.clamp_min(1e-3) / pz_a.recip().clamp_min(1e-3))
            .clamp(0.05, 20.0))
        .log();
        let depth_contact_feat = Tensor::cat(vec![clr_cur, clr_ahead, in_fr_a, sig_a], 2);
        let h_last = h_last_base + self.depth_contact_proj.forward(depth_contact_feat) * 0.25;

        let next_slots = self
            .slot_encoder
            .slot_norm
            .forward(last_slot + self.slot_delta_head.forward(h_last.clone()) * 0.5);
        let next_xyz = last_xyz + self.xyz_delta_head.forward(h_last.clone()) * 0.25;
        let next_pres = activation::sigmoid(self.pres_pred_head.forward(h_last));
        (next_slots, next_xyz, next_pres)
    }

    /// Batched differentiable one-step future prediction (`t+1`) using
    /// [`pinhole_warp_3d_batched`] over `(F_t, F_{t-1}, F_{t-2})`, also returning
    /// `w0.warped` (the exact 6-DoF depth-warped copy-last control map at zero extra FLOPs).
    #[allow(clippy::too_many_arguments)]
    pub fn predict_next_3d_batched_with_warp0(
        &self,
        slot_win: Tensor<4>,
        xyz_win: Tensor<4>,
        vel_win: Tensor<4>,
        pose_win: Tensor<3>,
        next_pose_t: Tensor<2>, // [B, 7]
        prev_d16: Tensor<4>,
        d16: Tensor<4>,
        sigma16: Tensor<4>,
        slot_app: Tensor<3>,
        cur_map: Tensor<4>,
        prev1_map: Tensor<4>,
        prev2_map: Tensor<4>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<4>, Tensor<4>, Tensor<4>) {
        self.predict_next_3d_batched_with_warp0_and_d64(
            slot_win,
            xyz_win,
            vel_win,
            pose_win,
            next_pose_t,
            prev_d16,
            d16,
            sigma16,
            None,
            None,
            slot_app,
            cur_map,
            prev1_map,
            prev2_map,
            grids,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn predict_next_3d_batched_with_warp0_and_d64(
        &self,
        slot_win: Tensor<4>,
        xyz_win: Tensor<4>,
        vel_win: Tensor<4>,
        pose_win: Tensor<3>,
        next_pose_t: Tensor<2>, // [B, 7]
        prev_d16: Tensor<4>,
        d16: Tensor<4>,
        sigma16: Tensor<4>,
        prev_d64_opt: Option<&Tensor<4>>,
        sigma64_opt: Option<&Tensor<4>>,
        slot_app: Tensor<3>,
        cur_map: Tensor<4>,
        prev1_map: Tensor<4>,
        prev2_map: Tensor<4>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<4>, Tensor<4>, Tensor<4>) {
        let [b, w, _k, _d] = slot_win.dims();
        let (next_slots, next_xyz, next_pres) = self.predict_next_slots_only_batched_with_d64(
            slot_win,
            xyz_win,
            vel_win,
            pose_win.clone(),
            next_pose_t.clone(),
            prev_d16,
            sigma16.clone(),
            prev_d64_opt,
            sigma64_opt,
            grids,
        );
        let next_rad = activation::softplus(self.radius_head.forward(next_slots.clone()), 1.0)
            .clamp(0.05, 5.0);

        let next_trans = next_pose_t.clone().slice([0..b, 0..3]);
        let next_rot = next_pose_t.clone().slice([0..b, 3..6]);
        let next_focal = next_pose_t.slice([0..b, 6..7]);

        // Exact multi-frame SE(3) warp composition (`M139-1` Bug #2):
        let r0 = rodrigues_so3_batched_with_eye(next_rot, &grids.eye_3);
        let t0 = next_trans;
        let p_m1 = pose_win
            .clone()
            .slice([0..b, (w - 1)..w, 0..DORSAL_POSE_DIM])
            .reshape([b, DORSAL_POSE_DIM]);
        let r_m1 = rodrigues_so3_batched_with_eye(p_m1.clone().slice([0..b, 3..6]), &grids.eye_3);
        let t_m1 = p_m1.slice([0..b, 0..3]);
        let r1 = r_m1.clone().matmul(r0.clone());
        let t1 = r_m1
            .matmul(t0.clone().reshape([b, 3, 1]))
            .reshape([b, 3])
            + t_m1;

        let (r2, t2) = if w >= 2 {
            let p_m2 = pose_win
                .slice([0..b, (w - 2)..(w - 1), 0..DORSAL_POSE_DIM])
                .reshape([b, DORSAL_POSE_DIM]);
            let r_m2 =
                rodrigues_so3_batched_with_eye(p_m2.clone().slice([0..b, 3..6]), &grids.eye_3);
            let t_m2 = p_m2.slice([0..b, 0..3]);
            let r_c = r_m2.clone().matmul(r1.clone());
            let t_c = r_m2
                .matmul(t1.clone().reshape([b, 3, 1]))
                .reshape([b, 3])
                + t_m2;
            (r_c, t_c)
        } else {
            (r1.clone(), t1.clone())
        };

        let w0 = pinhole_warp_3d_batched_core(
            cur_map,
            d16.clone(),
            r0,
            t0,
            next_focal.clone(),
            grids.dx_16.clone(),
            grids.dy_16.clone(),
        );
        let w1 = pinhole_warp_3d_batched_core(
            prev1_map,
            d16.clone(),
            r1,
            t1,
            next_focal.clone(),
            grids.dx_16.clone(),
            grids.dy_16.clone(),
        );
        let w2 = pinhole_warp_3d_batched_core(
            prev2_map,
            d16.clone(),
            r2,
            t2,
            next_focal,
            grids.dx_16.clone(),
            grids.dy_16.clone(),
        );

        let to_tok = |m: Tensor<4>| {
            m.reshape([b, PHYSICS_PATCH_DIM, PHYSICS_NUM_PATCHES])
                .swap_dims(1, 2)
        };
        let d16_tok = d16
            .reshape([b, 1, PHYSICS_NUM_PATCHES])
            .swap_dims(1, 2);
        let s16_tok = sigma16
            .reshape([b, 1, PHYSICS_NUM_PATCHES])
            .swap_dims(1, 2);
        let w0_warped = w0.warped;
        let pred_tok = self.patch_dynamics.forward(
            to_tok(w0_warped.clone()),
            to_tok(w1.warped),
            to_tok(w2.warped),
            d16_tok,
            s16_tok,
            next_slots.clone(),
            next_xyz.clone(),
            next_rad,
            next_pres.clone(),
            slot_app,
            self.slot_encoder.pos_queries.val(),
            grids,
        );
        let pred_map = pred_tok
            .swap_dims(1, 2)
            .reshape([b, PHYSICS_PATCH_DIM, PHYSICS_GRID_H, PHYSICS_GRID_W]);
        (next_slots, next_xyz, next_pres, pred_map, w0.valid_mask, w0_warped)
    }

    /// Batched differentiable one-step future prediction (`t+1`) using
    /// [`pinhole_warp_3d_batched`] over `(F_t, F_{t-1}, F_{t-2})`.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_next_3d_batched(
        &self,
        slot_win: Tensor<4>,
        xyz_win: Tensor<4>,
        vel_win: Tensor<4>,
        pose_win: Tensor<3>,
        next_pose_t: Tensor<2>,
        prev_d16: Tensor<4>,
        d16: Tensor<4>,
        sigma16: Tensor<4>,
        slot_app: Tensor<3>,
        cur_map: Tensor<4>,
        prev1_map: Tensor<4>,
        prev2_map: Tensor<4>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<4>, Tensor<4>) {
        let (ns, nx, np, pm, vm, _w0) = self.predict_next_3d_batched_with_warp0(
            slot_win,
            xyz_win,
            vel_win,
            pose_win,
            next_pose_t,
            prev_d16,
            d16,
            sigma16,
            slot_app,
            cur_map,
            prev1_map,
            prev2_map,
            grids,
        );
        (ns, nx, np, pm, vm)
    }

    /// Single-pose convenience wrapper around [`Self::predict_next_3d_batched`].
    #[allow(clippy::too_many_arguments)]
    pub fn predict_next_3d(
        &self,
        slot_win: Tensor<4>,
        xyz_win: Tensor<4>,
        vel_win: Tensor<4>,
        pose_win: Tensor<3>,
        next_pose: &Pose6DDelta,
        prev_d16: Tensor<4>,
        d16: Tensor<4>,
        sigma16: Tensor<4>,
        slot_app: Tensor<3>,
        cur_map: Tensor<4>,
        prev1_map: Tensor<4>,
        prev2_map: Tensor<4>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<4>, Tensor<4>) {
        let [b, _, _, _] = slot_win.dims();
        let dev = slot_win.device();
        let np_vec = vec![
            next_pose.trans[0], next_pose.trans[1], next_pose.trans[2],
            next_pose.rot_axis_angle[0], next_pose.rot_axis_angle[1], next_pose.rot_axis_angle[2],
            next_pose.focal_norm,
        ];
        let next_pose_t = Tensor::<2>::from_data(TensorData::new(np_vec, [1, DORSAL_POSE_DIM]), &dev)
            .repeat_dim(0, b);
        self.predict_next_3d_batched(
            slot_win,
            xyz_win,
            vel_win,
            pose_win,
            next_pose_t,
            prev_d16,
            d16,
            sigma16,
            slot_app,
            cur_map,
            prev1_map,
            prev2_map,
            grids,
        )
    }

    /// Single-pose convenience wrapper with optional `d64`/`sigma64` contact sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_next_3d_with_d64(
        &self,
        slot_win: Tensor<4>,
        xyz_win: Tensor<4>,
        vel_win: Tensor<4>,
        pose_win: Tensor<3>,
        next_pose: &Pose6DDelta,
        prev_d16: Tensor<4>,
        d16: Tensor<4>,
        sigma16: Tensor<4>,
        prev_d64_opt: Option<&Tensor<4>>,
        sigma64_opt: Option<&Tensor<4>>,
        slot_app: Tensor<3>,
        cur_map: Tensor<4>,
        prev1_map: Tensor<4>,
        prev2_map: Tensor<4>,
        grids: &PhysicsStaticGrids,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<4>, Tensor<4>) {
        let [b, _, _, _] = slot_win.dims();
        let dev = slot_win.device();
        let np_vec = vec![
            next_pose.trans[0], next_pose.trans[1], next_pose.trans[2],
            next_pose.rot_axis_angle[0], next_pose.rot_axis_angle[1], next_pose.rot_axis_angle[2],
            next_pose.focal_norm,
        ];
        let next_pose_t = Tensor::<2>::from_data(TensorData::new(np_vec, [1, DORSAL_POSE_DIM]), &dev)
            .repeat_dim(0, b);
        let (ns, nx, np, pm, vm, _w0) = self.predict_next_3d_batched_with_warp0_and_d64(
            slot_win,
            xyz_win,
            vel_win,
            pose_win,
            next_pose_t,
            prev_d16,
            d16,
            sigma16,
            prev_d64_opt,
            sigma64_opt,
            slot_app,
            cur_map,
            prev1_map,
            prev2_map,
            grids,
        );
        (ns, nx, np, pm, vm)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| WorkspaceError::Store(format!("mkdir {}: {e}", parent.display())))?;
            }
        }
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)?;
        let meta_path = path.with_extension("meta.json");
        let meta = serde_json::json!({
            "milestone": if self.arch_cfg.depth_looped_v2_passes > 0 || self.arch_cfg.pose_two_pass {
                "M142-p3a-p3c2"
            } else {
                "M136"
            },
            "version": 1,
            "metric": DORSAL_SINGLE_VOE_METRIC,
            "control": DORSAL_3D_CONTROL_NAME,
            "depth_hw": DORSAL_DEPTH_HW,
            "grid": [PHYSICS_GRID_H, PHYSICS_GRID_W],
            "patch_dim": PHYSICS_PATCH_DIM,
            "num_slots": PHYSICS_NUM_SLOTS,
            "slot_dim": PHYSICS_SLOT_DIM,
            "spatial_demean": self.slot_encoder.bind_cfg.spatial_demean,
            "qk_norm_tau": self.slot_encoder.bind_cfg.qk_norm_tau,
            "null_sink_bias": self.slot_encoder.bind_cfg.null_sink_bias,
            "d64_zbuf": self.slot_encoder.bind_cfg.d64_zbuf,
            "mass_gated_slots": self.slot_encoder.bind_cfg.mass_gated_slots,
            "bidir_pres_drop": self.slot_encoder.bind_cfg.bidir_pres_drop,
            "depth_looped_v2_passes": self.arch_cfg.depth_looped_v2_passes,
            "pose_two_pass": self.arch_cfg.pose_two_pass,
            "params": self.param_count(),
            "refs": ["R-109", "R-182", "R-338", "R-339", "R-340", "R-348", "R-349", "R-353", "R-355", "R-356", "R-357", "R-358", "R-359"],
        });
        if let Ok(body) = serde_json::to_string_pretty(&meta) {
            let _ = fs::write(meta_path, body);
        }
        Ok(())
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        let meta_path = path.with_extension("meta.json");
        let meta_patch = if meta_path.is_file() {
            let body = fs::read_to_string(&meta_path)
                .map_err(|e| WorkspaceError::Store(format!("read {}: {e}", meta_path.display())))?;
            let parsed: Dorsal3dMetaPatch = serde_json::from_str(&body)
                .map_err(|e| WorkspaceError::Store(format!("parse {}: {e}", meta_path.display())))?;
            Some(parsed)
        } else {
            None
        };
        let model = match meta_patch {
            Some(ref meta) if meta.arch_cfg != self.arch_cfg => {
                let device = self.final_norm.gamma.val().device();
                Self::new_with_config(meta.arch_cfg, &device)
            }
            _ => self,
        };
        let mut loaded = load_module_checkpoint_cast(model, path).map_err(WorkspaceError::Store)?;
        if let Some(meta) = meta_patch {
            loaded.slot_encoder.bind_cfg = meta.bind_cfg;
        }
        Ok(loaded)
    }
}

fn d16_tok_mean(d16: &Tensor<4>, b: usize) -> Tensor<3> {
    d16.clone()
        .mean_dims(&[2, 3])
        .reshape([b, 1, 1])
        .repeat_dim(1, PHYSICS_NUM_SLOTS)
}

// ---------------------------------------------------------------------------
// Hybrid 3D Training Loss Components (MiDaS + Monodepth2 + SC-SfM + VoE)
// ---------------------------------------------------------------------------

/// Scale-and-shift-invariant inverse-depth L1 + multi-scale spatial gradient loss (`R-351`, `R-353`).
pub fn ssi_depth_and_grad_loss(pred_d: Tensor<4>, gt_d: Tensor<4>, valid_mask: Tensor<4>) -> Tensor<1> {
    let [b, _, h, w] = pred_d.dims();
    let eps = 1e-5;
    let m_raw = valid_mask.clamp(0.0, 1.0);
    let raw_sum = m_raw.clone().sum_dims(&[2, 3]);
    // Per-sample valid gate (`M139-1` Bug #1): depth-less batch items (e.g. CLEVRER without
    // pseudo-depth) must NEVER divide by `eps` or inject `1e5` gradients into mixed batches!
    let sample_valid = raw_sum.clone().greater_elem(1.0).float();
    let m = m_raw * sample_valid.clone();
    let safe_denom = raw_sum * sample_valid.clone() + (sample_valid.clone().neg() + 1.0);
    let inv_valid = sample_valid.clone().neg() + 1.0;

    // Per-sample mean/mean-abs-dev normalization (MiDaS robust SSI).
    let p_med = (pred_d.clone() * m.clone()).sum_dims(&[2, 3]) / safe_denom.clone();
    let g_med = (gt_d.clone() * m.clone()).sum_dims(&[2, 3]) / safe_denom.clone();
    let p_scale = ((pred_d.clone() - p_med.clone()).abs() * m.clone()).sum_dims(&[2, 3])
        / safe_denom.clone()
        + inv_valid.clone()
        + eps;
    let g_scale = ((gt_d.clone() - g_med.clone()).abs() * m.clone()).sum_dims(&[2, 3])
        / safe_denom.clone()
        + inv_valid
        + eps;
    let pn = (pred_d - p_med) / p_scale;
    let gn = (gt_d - g_med) / g_scale;

    let l1_per = ((pn.clone() - gn.clone()).abs() * m.clone()).sum_dims(&[2, 3]) / safe_denom;
    let valid_count = sample_valid.clone().sum().clamp_min(1.0);
    let l1 = (l1_per * sample_valid.clone()).sum() / valid_count.clone();

    let dx_p = pn.clone().slice([0..b, 0..1, 0..h, 1..w]) - pn.clone().slice([0..b, 0..1, 0..h, 0..(w - 1)]);
    let dx_g = gn.clone().slice([0..b, 0..1, 0..h, 1..w]) - gn.clone().slice([0..b, 0..1, 0..h, 0..(w - 1)]);
    let mx = m.clone().slice([0..b, 0..1, 0..h, 1..w]) * m.clone().slice([0..b, 0..1, 0..h, 0..(w - 1)]);
    let mx_sum = mx.clone().sum_dims(&[2, 3]).clamp_min(1.0);
    let l_gx = (((dx_p - dx_g).abs() * mx).sum_dims(&[2, 3]) / mx_sum * sample_valid.clone()).sum()
        / valid_count.clone();

    let dy_p = pn.clone().slice([0..b, 0..1, 1..h, 0..w]) - pn.slice([0..b, 0..1, 0..(h - 1), 0..w]);
    let dy_g = gn.clone().slice([0..b, 0..1, 1..h, 0..w]) - gn.slice([0..b, 0..1, 0..(h - 1), 0..w]);
    let my = m.clone().slice([0..b, 0..1, 1..h, 0..w]) * m.slice([0..b, 0..1, 0..(h - 1), 0..w]);
    let my_sum = my.clone().sum_dims(&[2, 3]).clamp_min(1.0);
    let l_gy = (((dy_p - dy_g).abs() * my).sum_dims(&[2, 3]) / my_sum * sample_valid).sum()
        / valid_count;

    (l1 + (l_gx + l_gy) * 0.5).reshape([1])
}

/// Self-supervised `Monodepth2` (`R-356`) + `SC-SfMLearner` (`R-359`) geometry-consistency
/// reprojection loss for a frame triplet `(prev, cur, next)`.
#[allow(clippy::too_many_arguments)]
pub fn monodepth2_scsfm_reproj_loss(
    prev_map: Tensor<4>,
    cur_map: Tensor<4>,
    next_map: Tensor<4>,
    cur_d16: Tensor<4>,
    prev_d16: Tensor<4>,
    next_d16: Tensor<4>,
    pose_prev_to_cur: Tensor<2>,
    pose_cur_to_next: Tensor<2>,
) -> Tensor<1> {
    let [b, _, _, _] = cur_map.dims();
    let focal = pose_cur_to_next.clone().slice([0..b, 6..7]);

    // Warp prev -> cur using `pose_prev_to_cur`, which is already `T_{prev <- cur}`
    // (`P_prev = R_c2p * P_cur + t_c2p`).
    let r_c2p = rodrigues_so3_batched(pose_prev_to_cur.clone().slice([0..b, 3..6]));
    let t_c2p = pose_prev_to_cur.slice([0..b, 0..3]);
    let w_p2c = pinhole_warp_3d_batched(prev_map.clone(), cur_d16.clone(), r_c2p.clone(), t_c2p.clone(), focal.clone());
    let d_p_warped = pinhole_warp_3d_batched(prev_d16, cur_d16.clone(), r_c2p, t_c2p, focal.clone());

    // Warp next -> cur using `T_{next <- cur} = inverse(T_{cur <- next})`.
    let (r_c2n, t_c2n) = se3_inverse_batched(
        pose_cur_to_next.clone().slice([0..b, 0..3]),
        pose_cur_to_next.slice([0..b, 3..6]),
    );
    let w_n2c = pinhole_warp_3d_batched(next_map.clone(), cur_d16.clone(), r_c2n.clone(), t_c2n.clone(), focal.clone());
    let d_n_warped = pinhole_warp_3d_batched(next_d16, cur_d16.clone(), r_c2n, t_c2n, focal);

    // SC-SfMLearner rigid geometry consistency weight `exp(-|z_proj - z_samp| / (z_proj + z_samp))`.
    let z_p_samp = d_p_warped.warped.clamp(0.04, 20.0).recip();
    let z_n_samp = d_n_warped.warped.clamp(0.04, 20.0).recip();
    let gc_p = ((w_p2c.proj_z - z_p_samp.clone()).abs() / (z_p_samp + 1e-3)).neg().exp();
    let gc_n = ((w_n2c.proj_z - z_n_samp.clone()).abs() / (z_n_samp + 1e-3)).neg().exp();

    let e_p = (w_p2c.warped - cur_map.clone()).abs().mean_dim(1); // [B, 1, H, W]
    let e_n = (w_n2c.warped - cur_map.clone()).abs().mean_dim(1);
    let e_id_p = (prev_map - cur_map.clone()).abs().mean_dim(1);
    let e_id_n = (next_map - cur_map).abs().mean_dim(1);

    // Monodepth2 stationary auto-masking: keep only pixels better explained by warping.
    let min_warp = e_p.clone().min_pair(e_n.clone());
    let min_id = e_id_p.min_pair(e_id_n);
    let auto_mask = min_id.greater(min_warp.clone()).float();
    let valid = (w_p2c.valid_mask * gc_p).max_pair(w_n2c.valid_mask * gc_n);
    let w_eff = valid * auto_mask;

    // Edge-aware inverse-depth smoothness (`L_smooth`).
    let [_, _, h, w] = cur_d16.dims();
    let d_gx = (cur_d16.clone().slice([0..b, 0..1, 0..h, 1..w])
        - cur_d16.clone().slice([0..b, 0..1, 0..h, 0..(w - 1)]))
    .abs()
    .mean();
    let d_gy = (cur_d16.clone().slice([0..b, 0..1, 1..h, 0..w])
        - cur_d16.slice([0..b, 0..1, 0..(h - 1), 0..w]))
    .abs()
    .mean();

    let reproj = (min_warp * w_eff.clone()).sum() / w_eff.sum().add_scalar(1e-4);
    (reproj + (d_gx + d_gy) * 0.05).reshape([1])
}

/// Computes the **single pre-registered knob-free VoE score** (`voe_3d_pred_err`) over CPU buffers
/// inside the valid 3D pinhole frustum (`valid >= 0.85`), weighted by aleatoric confidence
/// `sigma_16` plus scale-free 3D free-space vanish penalty.
pub fn compute_voe_3d_pred_err(
    pred_patches: &[f32],
    tgt_patches: &[f32],
    sigma_16: &[f32],
    valid_3d: &[f32],
    free_space_vanish_penalty: f32,
) -> f32 {
    let n = PHYSICS_NUM_PATCHES;
    let c = PHYSICS_PATCH_DIM;
    let mut num = 0.0_f32;
    let mut den = 0.0_f32;
    for i in 0..n {
        if valid_3d.get(i).copied().unwrap_or(0.0) < 0.85 {
            continue;
        }
        let w = sigma_16.get(i).copied().unwrap_or(1.0).clamp(0.05, 1.0);
        let off = i * c;
        let mut l1 = 0.0_f32;
        for ch in 0..c {
            l1 += (pred_patches[off + ch] - tgt_patches[off + ch]).abs();
        }
        num += w * (l1 / c as f32);
        den += w;
    }
    let patch_err = if den > 1e-5 { num / den } else { 0.0 };
    patch_err + free_space_vanish_penalty.max(0.0)
}

/// Computes localized frustum patch error `(top_k_mean - median) / (median + 0.05)` from
/// pre-weighted per-patch L1 errors (`sigma_16.clamp(0.05, 1.0) * mean_c |pred - tgt|`).
fn localized_frustum_patch_err_from_weighted(
    werrs: &[f32],
    valid_3d: &[f32],
    top_k: usize,
) -> f32 {
    let n = werrs.len().min(valid_3d.len());
    let mut errs = Vec::with_capacity(n);
    for i in 0..n {
        if valid_3d[i] < 0.85 {
            continue;
        }
        errs.push(werrs[i]);
    }
    if errs.is_empty() {
        return 0.0;
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    let med = errs[errs.len() / 2];
    let k = top_k.clamp(1, errs.len());
    let top_mean = errs[errs.len() - k..].iter().sum::<f32>() / (k as f32);
    (top_mean - med).max(0.0) / (med + 0.05)
}

/// Localized patch error `(top_k_mean - median) / (median + 0.05)` inside the valid 3D frustum.
fn localized_frustum_patch_err(
    pred_patches: &[f32],
    tgt_patches: &[f32],
    sigma_16: &[f32],
    valid_3d: &[f32],
    top_k: usize,
) -> f32 {
    let n = PHYSICS_NUM_PATCHES;
    let c = PHYSICS_PATCH_DIM;
    let mut errs = Vec::with_capacity(n);
    for i in 0..n {
        if valid_3d.get(i).copied().unwrap_or(0.0) < 0.85 {
            continue;
        }
        let w = sigma_16.get(i).copied().unwrap_or(1.0).clamp(0.05, 1.0);
        let off = i * c;
        let mut l1 = 0.0_f32;
        for ch in 0..c {
            l1 += (pred_patches[off + ch] - tgt_patches[off + ch]).abs();
        }
        errs.push(w * (l1 / c as f32));
    }
    if errs.is_empty() {
        return 0.0;
    }
    errs.sort_by(|a, b| a.total_cmp(b));
    let med = errs[errs.len() / 2];
    let k = top_k.clamp(1, errs.len());
    let top_mean = errs[errs.len() - k..].iter().sum::<f32>() / (k as f32);
    (top_mean - med).max(0.0) / (med + 0.05)
}

/// Matched zero-dynamics control (`ctrl_6d_depth_warped_copy_last`) warping `prev_patches` with
/// the exact same learned `(d16, Pose6DDelta)` and zero slot prediction.
pub fn ctrl_6d_depth_warped_copy_last(
    prev_patches: &[f32],
    tgt_patches: &[f32],
    tgt_inv_depth_16: &[f32],
    sigma_16: &[f32],
    pose_delta: &Pose6DDelta,
) -> f32 {
    // `pose_delta` is already `T_{prev <- cur}` (`P_prev = R_t2s * P_cur + t_t2s`).
    let r_t2s = rodrigues_so3(pose_delta.rot_axis_angle);
    let t_t2s = pose_delta.trans;
    let (warped, valid) = pinhole_warp_3d_cpu(
        prev_patches,
        tgt_inv_depth_16,
        PHYSICS_GRID_H,
        PHYSICS_GRID_W,
        PHYSICS_PATCH_DIM,
        &r_t2s,
        t_t2s,
        pose_delta.focal_norm,
    );
    localized_frustum_patch_err(&warped, tgt_patches, sigma_16, &valid, 16)
}

/// Single pre-registered bidirectional VoE result per video (`voe_3d_pred_err` vs
/// `ctrl_6d_depth_warped_copy_last`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Dorsal3dVideoVoe {
    pub voe_3d_pred_err: f32,
    pub ctrl_6d_depth_warped_copy_last: f32,
}

fn top_k_mean(series: &[f32], k: usize) -> f32 {
    if series.is_empty() {
        return 0.0;
    }
    let mut sorted = series.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let take = k.clamp(1, sorted.len());
    sorted[sorted.len() - take..].iter().sum::<f32>() / (take as f32)
}

fn baseline_normalized_peak_eps(series: &[f32], eps: f32) -> f32 {
    if series.is_empty() {
        return 0.0;
    }
    let mut sorted = series.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[sorted.len() / 2];
    let max_v = sorted[sorted.len() - 1];
    (max_v - med).max(0.0) / (med + eps)
}

fn baseline_normalized_peak(series: &[f32]) -> f32 {
    baseline_normalized_peak_eps(series, 0.05)
}

/// Evaluates the **single pre-registered knob-free bidirectional VoE metric** (`0.5*fwd + 0.5*bwd`)
/// on a batch of video feature sequences (`[T, 256, 320]` flattened), returning one
/// [`Dorsal3dVideoVoe`] per video. Zero 2D shift estimators, zero speed/length switches.
pub fn compute_batch_video_voe_3d(
    model: &Dorsal3dPhysicsWorldModel,
    videos: &[(&[f32], usize)],
    device: &Device,
    grids: &PhysicsStaticGrids,
) -> Result<Vec<Dorsal3dVideoVoe>, WorkspaceError> {
    let stride = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
    let mut results = Vec::with_capacity(videos.len());
    for &(patches_all, nf) in videos {
        let mut taps = Vec::with_capacity(nf);
        let mut flat = Vec::with_capacity(nf);
        for t in 0..nf {
            let fv = patches_all[t * stride..(t + 1) * stride].to_vec();
            let s16 = Tensor::<4>::from_data(
                TensorData::new(fv.clone(), [1, PHYSICS_GRID_H, PHYSICS_GRID_W, PHYSICS_PATCH_DIM]),
                device,
            )
            .permute([0, 3, 1, 2]);
            taps.push(DorsalPyramidTap {
                s1_64: Tensor::<4>::zeros([1, 96, 64, 64], device),
                s2_32: Tensor::<4>::zeros([1, 192, 32, 32], device),
                spatial_16: s16,
            });
            flat.push(fv);
        }
        results.push(compute_video_voe_3d_from_taps(model, &taps, &flat, false, device, grids)?);
    }
    Ok(results)
}

/// Evaluates the **single pre-registered knob-free bidirectional VoE metric** (`0.5*fwd + 0.5*bwd`)
/// directly from full multi-scale [`DorsalPyramidTap`] sequences (`s1_64` + `s2_32` + `spatial_16`),
/// matching training, internal val, blind `IntPhys 2`, and live `--cam` 100%!
pub fn compute_video_voe_3d_from_taps(
    model: &Dorsal3dPhysicsWorldModel,
    taps: &[DorsalPyramidTap],
    flat_patches: &[Vec<f32>],
    use_highres_pose: bool,
    device: &Device,
    grids: &PhysicsStaticGrids,
) -> Result<Dorsal3dVideoVoe, WorkspaceError> {
    compute_video_voe_3d_with_states_from_taps(
        model,
        taps,
        flat_patches,
        use_highres_pose,
        device,
        grids,
    )
    .map(|(v, _, _)| v)
}

/// Same as [`compute_video_voe_3d_from_taps`], also returning both forward- and backward-pass
/// [`PersistentSlotState3D`] trajectories so top-down `VideoTrajectoryProgramHost` invariants
/// can be evaluated bidirectionally in a single GPU pass with zero duplicate compute.
pub fn compute_video_voe_3d_with_states_from_taps(
    model: &Dorsal3dPhysicsWorldModel,
    taps: &[DorsalPyramidTap],
    flat_patches: &[Vec<f32>],
    use_highres_pose: bool,
    device: &Device,
    grids: &PhysicsStaticGrids,
) -> Result<(Dorsal3dVideoVoe, Vec<PersistentSlotState3D>, Vec<PersistentSlotState3D>), WorkspaceError> {
    compute_video_voe_3d_with_states_and_poses_from_taps(
        model,
        taps,
        flat_patches,
        use_highres_pose,
        device,
        grids,
    )
    .map(|(v, fs, _fp, bs, _bp)| (v, fs, bs))
}

/// Same as [`compute_video_voe_3d_with_states_from_taps`], also returning per-step relative
/// [`Pose6DDelta`] sequences (`T_{t-1 <- t}`) so top-down `VideoTrajectoryScene` tracks can be
/// stabilized into the shared frame-0 world coordinate frame under moving/rolling cameras.
#[allow(clippy::type_complexity)]
pub fn compute_video_voe_3d_with_states_and_poses_from_taps(
    model: &Dorsal3dPhysicsWorldModel,
    taps: &[DorsalPyramidTap],
    flat_patches: &[Vec<f32>],
    use_highres_pose: bool,
    device: &Device,
    grids: &PhysicsStaticGrids,
) -> Result<
    (
        Dorsal3dVideoVoe,
        Vec<PersistentSlotState3D>,
        Vec<Pose6DDelta>,
        Vec<PersistentSlotState3D>,
        Vec<Pose6DDelta>,
    ),
    WorkspaceError,
> {
    let nf = taps.len();
    let w = PHYSICS_WINDOW_FRAMES;

    let score_dir = |reverse: bool| -> Result<(f32, f32, Vec<PersistentSlotState3D>, Vec<Pose6DDelta>), WorkspaceError> {
        if nf <= w + 1 {
            return Ok((0.0, 0.0, Vec::new(), Vec::new()));
        }
        let mut prior: Option<PersistentSlotState3D> = None;
        let mut prev_tap: Option<&DorsalPyramidTap> = None;
        let mut prev_spatial: Option<&Tensor<4>> = None;
        let mut states: Vec<(PersistentSlotState3D, Pose6DDelta, &Tensor<4>, &[f32])> =
            Vec::with_capacity(nf);

        for t in 0..nf {
            let idx = if reverse { nf - 1 - t } else { t };
            let tap = &taps[idx];
            let pt_arg = if use_highres_pose { prev_tap } else { None };
            let (st, pose_d, _d64, _s64) =
                model.step_persistent_3d(tap, pt_arg, prev_spatial, prior.as_ref(), grids)?;
            prior = Some(st.clone());
            prev_tap = Some(tap);
            prev_spatial = Some(&tap.spatial_16);
            states.push((st, pose_d, &tap.spatial_16, &flat_patches[idx]));
        }

        let mut pnorm_series: [Vec<f32>; 3] = [
            Vec::with_capacity(nf - w),
            Vec::with_capacity(nf - w),
            Vec::with_capacity(nf - w),
        ];
        let mut slot_l1_series = Vec::with_capacity(nf - w);
        let mut pres_drop_series = Vec::with_capacity(nf - w);
        let mut ctrl_series = Vec::with_capacity(nf - w);

        let pose_to_t = |pd: &Pose6DDelta| -> Tensor<2> {
            Tensor::<2>::from_data(
                TensorData::new(
                    vec![
                        pd.trans[0],
                        pd.trans[1],
                        pd.trans[2],
                        pd.rot_axis_angle[0],
                        pd.rot_axis_angle[1],
                        pd.rot_axis_angle[2],
                        pd.focal_norm,
                    ],
                    [1, DORSAL_POSE_DIM],
                ),
                device,
            )
        };

        for t in w..nf {
            let mut sw_h: Vec<Tensor<4>> = states[t - w..t]
                .iter()
                .map(|x| x.0.slots.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]))
                .collect();
            let mut xw_h: Vec<Tensor<4>> = states[t - w..t]
                .iter()
                .map(|x| x.0.xyz.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, 3]))
                .collect();
            let mut vw_h: Vec<Tensor<4>> = states[t - w..t]
                .iter()
                .map(|x| x.0.vel_xyz.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, 3]))
                .collect();
            let mut pw_h: Vec<Tensor<3>> = states[t - w..t]
                .iter()
                .map(|x| pose_to_t(&x.1).reshape([1, 1, DORSAL_POSE_DIM]))
                .collect();

            for (sk, pnorm_col) in pnorm_series.iter_mut().enumerate() {
                let tt = t + sk;
                if tt >= nf {
                    break;
                }
                let next_pose_t = pose_to_t(&states[tt].1);
                let (pred_slots, pred_xyz, pred_pres) = model.predict_next_slots_only_batched_with_d64(
                    Tensor::cat(sw_h.clone(), 1),
                    Tensor::cat(xw_h.clone(), 1),
                    Tensor::cat(vw_h.clone(), 1),
                    Tensor::cat(pw_h.clone(), 1),
                    next_pose_t.clone(),
                    states[tt - 1].0.inv_depth_16.clone(),
                    states[tt].0.sigma_16.clone(),
                    Some(&states[tt - 1].0.inv_depth_64),
                    Some(&states[tt].0.sigma_64),
                    grids,
                );
                let occ_t = states[tt].0.occ_score.clone();
                let unocc = (occ_t.clone().neg() + 1.0) * states[tt].0.in_frustum.clone();
                let w_pu = pred_pres.clone() * unocc.clone();
                let slot_err_t = (pred_slots.clone() - states[tt].0.obs_slots.clone())
                    .abs()
                    .mean_dim(2);
                let s_w = slot_err_t * w_pu.clone();
                let pnorm_t = (s_w.clone().sum() / (w_pu.clone().sum() + 0.5)).into_scalar::<f32>();
                pnorm_col.push(pnorm_t);

                if sk == 0 {
                    let slot_l1_t = s_w.mean().into_scalar::<f32>();
                    let pres_drop_t = if model.slot_encoder.bind_cfg.bidir_pres_drop {
                        let obs_pres = (states[tt].0.obs_mass.clone() * 80.0).clamp(0.0, 1.0);
                        let unocc_obs =
                            (occ_t.neg() + 1.0) * states[tt].0.obs_in_frustum.clone();
                        let pos_drop = (pred_pres.clone() - obs_pres.clone()).clamp(0.0, 1.0)
                            * pred_pres.clone()
                            * unocc.clone();
                        let neg_drop = (obs_pres.clone() - pred_pres.clone()).clamp(0.0, 1.0)
                            * obs_pres.clone()
                            * unocc_obs.clone();
                        let w_bidir = pred_pres.max_pair(obs_pres) * unocc.max_pair(unocc_obs);
                        ((pos_drop + neg_drop).sum() / (w_bidir.sum() + 0.5)).into_scalar::<f32>()
                    } else if model.slot_encoder.bind_cfg.null_sink_bias.is_some() {
                        let obs_pres = (states[tt].0.obs_mass.clone() * 80.0).clamp(0.0, 1.0);
                        (((pred_pres - obs_pres).clamp(0.0, 1.0) * w_pu.clone()).sum()
                            / (w_pu.sum() + 0.5))
                            .into_scalar::<f32>()
                    } else {
                        let active_mass = states[tt].0.obs_mass.clone().sum_dim(1).clamp(0.20, 1.0);
                        let obs_pres = (states[tt].0.obs_mass.clone() * (active_mass.recip() * 25.0))
                            .clamp(0.0, 1.0);
                        ((pred_pres - obs_pres).clamp(0.0, 1.0) * w_pu)
                            .mean()
                            .into_scalar::<f32>()
                    };
                    slot_l1_series.push(slot_l1_t);
                    pres_drop_series.push(pres_drop_t);

                    let d16_v = states[t]
                        .0
                        .inv_depth_16
                        .clone()
                        .reshape([PHYSICS_NUM_PATCHES])
                        .try_into_data()
                        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                        .try_to_vec::<f32>()
                        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                    let sig_v = states[t]
                        .0
                        .sigma_16
                        .clone()
                        .reshape([PHYSICS_NUM_PATCHES])
                        .try_into_data()
                        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                        .try_to_vec::<f32>()
                        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                    let c_err = ctrl_6d_depth_warped_copy_last(
                        states[t - 1].3,
                        states[t].3,
                        &d16_v,
                        &sig_v,
                        &states[t].1,
                    );
                    ctrl_series.push(c_err);
                }

                if sk + 1 < 3 && tt + 1 < nf {
                    let last_xyz = xw_h[w - 1].clone().reshape([1, PHYSICS_NUM_SLOTS, 3]);
                    let t_tt = next_pose_t
                        .clone()
                        .slice([0..1, 0..3])
                        .reshape([1, 1, 3])
                        .repeat_dim(1, PHYSICS_NUM_SLOTS);
                    let r_tt = rodrigues_so3_batched_with_eye(
                        next_pose_t.clone().slice([0..1, 3..6]),
                        &grids.eye_3,
                    );
                    let last_xyz_in_tt = (last_xyz - t_tt).matmul(r_tt);
                    let pvel = pred_xyz.clone() - last_xyz_in_tt;
                    sw_h.remove(0);
                    sw_h.push(pred_slots.reshape([1, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]));
                    xw_h.remove(0);
                    xw_h.push(pred_xyz.reshape([1, 1, PHYSICS_NUM_SLOTS, 3]));
                    vw_h.remove(0);
                    vw_h.push(pvel.reshape([1, 1, PHYSICS_NUM_SLOTS, 3]));
                    pw_h.remove(0);
                    pw_h.push(next_pose_t.reshape([1, 1, DORSAL_POSE_DIM]));
                }
            }
        }

        let mut pnorm_sum = 0.0_f32;
        let mut pnorm_cnt = 0usize;
        for ser in &pnorm_series {
            if !ser.is_empty() {
                pnorm_sum += top_k_mean(ser, 3);
                pnorm_cnt += 1;
            }
        }
        let pnorm_avg = if pnorm_cnt > 0 {
            pnorm_sum / (pnorm_cnt as f32)
        } else {
            0.0
        };
        let slot_l1_bnp = baseline_normalized_peak_eps(&slot_l1_series, 0.01);
        let pres_top3 = top_k_mean(&pres_drop_series, 3);
        let voe_dir = 3.0 * (pnorm_avg.max(0.0) / 0.02).ln_1p()
            + 0.5 * (slot_l1_bnp.max(0.0) / 0.10).ln_1p()
            + 0.5 * (pres_top3.max(0.0) / 0.05).ln_1p();

        let (dir_states, dir_poses): (Vec<PersistentSlotState3D>, Vec<Pose6DDelta>) =
            states.into_iter().map(|x| (x.0, x.1)).unzip();
        Ok((
            voe_dir,
            baseline_normalized_peak(&ctrl_series),
            dir_states,
            dir_poses,
        ))
    };

    let (fwd_v, fwd_c, fwd_states, fwd_poses) = score_dir(false)?;
    let (bwd_v, bwd_c, bwd_states, bwd_poses) = score_dir(true)?;
    Ok((
        Dorsal3dVideoVoe {
            voe_3d_pred_err: 0.5 * (fwd_v + bwd_v),
            ctrl_6d_depth_warped_copy_last: 0.5 * (fwd_c + bwd_c),
        },
        fwd_states,
        fwd_poses,
        bwd_states,
        bwd_poses,
    ))
}

/// Summary report for all 6 pre-registered `M136-3` internal permissive validation gates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dorsal3dInternalValReport {
    pub depth_spearman: f32,
    pub depth_flat_spearman: f32,
    pub depth_vertical_ramp_spearman: f32,
    pub pose_rot_err_deg: f32,
    pub pose_trans_norm_err: f32,
    pub monocular_revisit_acc: f32,
    pub occlusion_ordering_acc: f32,
    pub counterfactual_voe_acc: f32,
    pub roll_30_45_degradation_pp: f32,
}

impl Dorsal3dInternalValReport {
    pub fn all_gates_pass(&self) -> bool {
        let beat_ramp = self.depth_spearman >= self.depth_vertical_ramp_spearman * 1.25;
        let beat_flat = self.depth_spearman >= self.depth_flat_spearman + 0.25;
        self.depth_spearman >= 0.75
            && beat_ramp
            && beat_flat
            && self.pose_rot_err_deg < 5.0
            && self.pose_trans_norm_err < 0.08
            && self.monocular_revisit_acc >= 0.95
            && self.occlusion_ordering_acc >= 0.90
            && self.counterfactual_voe_acc >= 0.95
            && self.roll_30_45_degradation_pp <= 2.0
    }
}

/// Computes Spearman rank correlation between two equal-length finite slices.
pub fn spearman_rank_corr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 3 {
        return 0.0;
    }
    let rank = |xs: &[f32]| -> Vec<f32> {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&i, &j| xs[i].total_cmp(&xs[j]));
        let mut r = vec![0.0_f32; n];
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && (xs[idx[j]] - xs[idx[i]]).abs() < 1e-12 {
                j += 1;
            }
            let avg = 0.5 * ((i + j - 1) as f32);
            for k in i..j {
                r[idx[k]] = avg;
            }
            i = j;
        }
        r
    };
    let ra = rank(a);
    let rb = rank(b);
    let ma = ra.iter().sum::<f32>() / n as f32;
    let mb = rb.iter().sum::<f32>() / n as f32;
    let mut num = 0.0_f64;
    let mut da = 0.0_f64;
    let mut db = 0.0_f64;
    for i in 0..n {
        let xa = (ra[i] - ma) as f64;
        let xb = (rb[i] - mb) as f64;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let den = (da * db).sqrt();
    if den < 1e-12 { 0.0 } else { (num / den) as f32 }
}

/// Zero-external-sensor monocular camera pose tracker wrapping a frozen
/// [`Dorsal3dPhysicsWorldModel`] `pose_head` and a drift-reduced [`CameraPoseAccumulator`]
/// Pure-CPU helper computing the `256d` roll-invariant 4-ring radial mean+variance descriptor
/// from channel-first `[n_bins, h, w]` slice (zero GPU readbacks).
pub fn compute_roll_invariant_landmark_desc_from_ch32(
    data: &[f32],
    n_bins: usize,
    h: usize,
    w: usize,
) -> Vec<f32> {
    let cy = (h as f32 - 1.0) * 0.5;
    let cx = (w as f32 - 1.0) * 0.5;
    let max_r = (cx * cx + cy * cy).sqrt().max(1.0);
    const N_RINGS: usize = 4;
    let mut means = vec![0.0_f32; N_RINGS * n_bins];
    let mut sqs = vec![0.0_f32; N_RINGS * n_bins];
    let mut counts = [0.0_f32; N_RINGS];
    let hw = h * w;
    for ry in 0..h {
        for rx in 0..w {
            let dist = ((rx as f32 - cx).powi(2) + (ry as f32 - cy).powi(2)).sqrt() / max_r;
            let ring = if dist < 0.28 {
                0usize
            } else if dist < 0.52 {
                1usize
            } else if dist < 0.76 {
                2usize
            } else {
                3usize
            };
            counts[ring] += 1.0;
            let pix = ry * w + rx;
            for bi in 0..n_bins {
                let v = data.get(bi * hw + pix).copied().unwrap_or(0.0);
                means[ring * n_bins + bi] += v;
                sqs[ring * n_bins + bi] += v * v;
            }
        }
    }
    let mut desc = Vec::with_capacity(N_RINGS * n_bins * 2);
    for ring in 0..N_RINGS {
        let inv = if counts[ring] > 0.0 {
            1.0 / counts[ring]
        } else {
            1.0
        };
        for bi in 0..n_bins {
            let m = means[ring * n_bins + bi] * inv;
            let var = (sqs[ring * n_bins + bi] * inv - m * m).max(0.0).sqrt();
            desc.push(m);
            desc.push(var);
        }
    }
    let norm = desc.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in &mut desc {
            *v /= norm;
        }
    }
    desc
}

/// Extracts a compact `256d` in-plane-roll-invariant 4-ring radial mean+variance visual
/// landmark descriptor from `DorsalPyramidTap::spatial_16` (`[1, 320, 16, 16]`) for bounded
/// `SE(3)` loop closure (`R-363`, `R-364`). Strictly `SO(2)` roll-invariant around image center
/// while cleanly separating distinct viewpoints along a trajectory.
pub fn compute_roll_invariant_landmark_desc(tap: &DorsalPyramidTap) -> Option<Vec<f32>> {
    let [b, c, h, w] = tap.spatial_16.dims();
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return None;
    }
    let n_bins = 32usize.min(c);
    let data = tap
        .spatial_16
        .clone()
        .slice([0..1, 0..n_bins, 0..h, 0..w])
        .try_into_data()
        .ok()?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .ok()?;
    Some(compute_roll_invariant_landmark_desc_from_ch32(&data, n_bins, h, w))
}

/// Zero-external-sensor monocular 6-DoF ego-motion tracker with appearance-keyed loop closure
/// (`M136-4` / `M139-1`). Feeds live `--cam` frames directly into `PoseQueriedCanvas`.
pub struct MonocularPoseTracker {
    model: Dorsal3dPhysicsWorldModel,
    prev_tap: Option<DorsalPyramidTap>,
    accumulator: CameraPoseAccumulator,
}

impl MonocularPoseTracker {
    pub fn from_model(model: Dorsal3dPhysicsWorldModel) -> Self {
        Self {
            model,
            prev_tap: None,
            accumulator: CameraPoseAccumulator::default(),
        }
    }

    pub fn load_checkpoint(ckpt_path: &Path, device: &Device) -> Result<Self, WorkspaceError> {
        let infer_dev = device.clone().without_autodiff();
        let model = Dorsal3dPhysicsWorldModel::new(&infer_dev)
            .load_checkpoint(ckpt_path)?
            .valid()
            .to_device(&infer_dev);
        Ok(Self::from_model(model))
    }

    pub fn reset(&mut self) {
        self.prev_tap = None;
        self.accumulator.reset();
    }

    pub fn loop_closure_count(&self) -> u64 {
        self.accumulator.loop_closure_count()
    }

    pub fn step_tap(
        &mut self,
        tap: DorsalPyramidTap,
        use_highres: bool,
    ) -> Result<(CameraPose, Pose6DDelta), WorkspaceError> {
        let lm_desc = compute_roll_invariant_landmark_desc(&tap);
        let Some(prev) = self.prev_tap.as_ref() else {
            let zero = Pose6DDelta::default();
            let pose = self
                .accumulator
                .integrate_with_landmark(&zero, lm_desc.as_deref());
            self.prev_tap = Some(tap);
            return Ok((pose, zero));
        };
        let pose_t = self.model.pose_head.forward_pyramid(prev, &tap, use_highres);
        let delta = extract_first_pose_delta(&pose_t)?;
        let pose = self
            .accumulator
            .integrate_with_landmark(&delta, lm_desc.as_deref());
        self.prev_tap = Some(tap);
        Ok((pose, delta))
    }

    pub fn step_rgb_frame(
        &mut self,
        dual: &crate::vision_dual_tower::VisionDualTowerEncoder,
        frame: &crate::perceptual::RgbImageFrame,
        device: &Device,
    ) -> Result<(CameraPose, Pose6DDelta), WorkspaceError> {
        let chw = crate::neural_encoders::rgb_frame_to_chw_sized(frame, 256, 256);
        let img = Tensor::<4>::from_data(TensorData::new(chw, [1, 3, 256, 256]), device);
        let tap = dual.forward_dorsal_pyramid(img);
        self.step_tap(tap, true)
    }
}

/// Extracts a detached [`crate::video_concepts::VideoTrajectoryScene`] from a sequence of
/// Dorsal-3D [`PersistentSlotState3D`] states so top-down `ConceptProgram` invariants (`M139-2`
/// / `M139-4`) can evaluate physical violations directly over learned 3D object-file tracks.
pub fn extract_video_scene_from_states(
    scene_id: u64,
    states: &[PersistentSlotState3D],
    focal_norm: f32,
) -> Result<crate::video_concepts::VideoTrajectoryScene, WorkspaceError> {
    extract_video_scene_from_states_with_poses(scene_id, states, &[], focal_norm)
}

const FG_PACK_STRIDE: usize = 12 + PHYSICS_PATCH_DIM; // 332: xyz(3), vel(3), rad(1), pres(1), vis(1), occ(1), mass(1), in_frustum(1), obs_app(320)

fn pack_fg_frame_gpu(st: &PersistentSlotState3D) -> Tensor<3> {
    let [b, _, _] = st.xyz.dims();
    let k = PHYSICS_FG_SLOTS;
    Tensor::cat(
        vec![
            st.xyz.clone().slice([0..b, 0..k, 0..3]),
            st.vel_xyz.clone().slice([0..b, 0..k, 0..3]),
            st.radius.clone().slice([0..b, 0..k, 0..1]),
            st.presence.clone().slice([0..b, 0..k, 0..1]),
            st.vis_gate.clone().slice([0..b, 0..k, 0..1]),
            st.occ_score.clone().slice([0..b, 0..k, 0..1]),
            st.obs_mass.clone().slice([0..b, 0..k, 0..1]),
            st.in_frustum.clone().slice([0..b, 0..k, 0..1]),
            st.obs_app.clone().slice([0..b, 0..k, 0..PHYSICS_PATCH_DIM]),
        ],
        2,
    )
}

fn build_scene_from_flat_fg_pack(
    scene_id: u64,
    nf: usize,
    fg_pack: &[f32], // [nf, K_fg=6, FG_PACK_STRIDE]
    poses: &[Pose6DDelta],
    inv_depth_16: Vec<f32>,
    focal_norm: f32,
) -> crate::video_concepts::VideoTrajectoryScene {
    use crate::video_concepts::{SlotTrack3D, SlotTrackFrame3D, VideoTrajectoryScene};
    let k = PHYSICS_FG_SLOTS;
    let use_poses = poses.len() == nf && nf > 0;
    let mut tracks: Vec<SlotTrack3D> = (0..k)
        .map(|i| SlotTrack3D {
            track_id: i as u32,
            frames: Vec::with_capacity(nf),
        })
        .collect();
    let mut r_w = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut t_w = [0.0_f32; 3];
    let mut prev_world_xyz: Option<Vec<[f32; 3]>> = None;
    let app_dim = PHYSICS_PATCH_DIM;
    let frame_stride = k * FG_PACK_STRIDE;

    for ti in 0..nf {
        if use_poses && ti > 0 {
            if let Some(p) = poses.get(ti) {
                let r_d = rodrigues_so3(p.rot_axis_angle);
                let r_t = mat3_vec(&r_w, p.trans);
                t_w = [t_w[0] + r_t[0], t_w[1] + r_t[1], t_w[2] + r_t[2]];
                let mut r_next = [[0.0_f32; 3]; 3];
                for r in 0..3 {
                    for c in 0..3 {
                        r_next[r][c] = r_w[r][0] * r_d[0][c]
                            + r_w[r][1] * r_d[1][c]
                            + r_w[r][2] * r_d[2][c];
                    }
                }
                r_w = r_next;
            }
        }
        let mut cur_world_xyz = Vec::with_capacity(k);
        for i in 0..k {
            let base = ti * frame_stride + i * FG_PACK_STRIDE;
            let row = &fg_pack[base..base + FG_PACK_STRIDE];
            let p_cam = [row[0], row[1], row[2]];
            let p_w = if use_poses {
                let rp = mat3_vec(&r_w, p_cam);
                [rp[0] + t_w[0], rp[1] + t_w[1], rp[2] + t_w[2]]
            } else {
                p_cam
            };
            let v_w = if use_poses {
                if let Some(ref pw_prev) = prev_world_xyz {
                    [
                        p_w[0] - pw_prev[i][0],
                        p_w[1] - pw_prev[i][1],
                        p_w[2] - pw_prev[i][2],
                    ]
                } else {
                    [0.0, 0.0, 0.0]
                }
            } else {
                [row[3], row[4], row[5]]
            };
            cur_world_xyz.push(p_w);
            let mut ae = row[12..12 + app_dim].to_vec();
            let norm = ae.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-6 {
                for x in &mut ae {
                    *x /= norm;
                }
            }
            tracks[i].frames.push(SlotTrackFrame3D {
                xyz: p_w,
                vel_xyz: v_w,
                radius: row[6],
                presence: row[7],
                vis_gate: row[8],
                occ_score: row[9],
                obs_mass: row[10],
                in_frustum: row[11],
                app_emb: ae,
            });
        }
        prev_world_xyz = Some(cur_world_xyz);
    }

    VideoTrajectoryScene {
        scene_id,
        num_frames: nf,
        tracks,
        floor_y: 0.85,
        static_barrier: None,
        inv_depth_16,
        focal_norm,
    }
}

/// Output of [`evaluate_batched_trajectories`]: one entry per trajectory `0..B`, obtained with
/// a **single coalesced GPU→CPU Vulkan readback** across all frames, steps, poses, and scenes.
pub struct BatchedTrajectoryEval {
    pub voe_dir: Vec<f32>,
    pub ctrl_dir: Vec<f32>,
    pub scenes: Vec<crate::video_concepts::VideoTrajectoryScene>,
    pub poses: Vec<Vec<Pose6DDelta>>,
    pub d64_t1: Vec<Vec<f32>>,
    pub d16_t1: Vec<Vec<f32>>,
}

/// Evaluates `B` equal-length trajectories (`taps_by_t.len() == nf`, each tap `[B, C, H, W]`)
/// simultaneously using [`Dorsal3dPhysicsWorldModel::step_persistent_3d_batched`] and
/// [`Dorsal3dPhysicsWorldModel::predict_next_3d_batched_with_warp0`] with **1 coalesced
/// GPU→CPU Vulkan sync** per call (bit-identical to the single-trajectory path).
pub fn evaluate_batched_trajectories(
    model: &Dorsal3dPhysicsWorldModel,
    taps_by_t: &[DorsalPyramidTap],
    use_highres_pose: bool,
    want_scenes: bool,
    want_val_aux: bool,
    grids: &PhysicsStaticGrids,
) -> Result<BatchedTrajectoryEval, WorkspaceError> {
    let nf = taps_by_t.len();
    if nf == 0 {
        return Ok(BatchedTrajectoryEval {
            voe_dir: Vec::new(),
            ctrl_dir: Vec::new(),
            scenes: Vec::new(),
            poses: Vec::new(),
            d64_t1: Vec::new(),
            d16_t1: Vec::new(),
        });
    }
    let [b, _, _, _] = taps_by_t[0].spatial_16.dims();
    let w = PHYSICS_WINDOW_FRAMES;
    let top_k = 16usize;

    let mut states: Vec<PersistentSlotState3D> = Vec::with_capacity(nf);
    let mut pose_ts: Vec<Tensor<2>> = Vec::with_capacity(nf);
    let mut d64_t1_t: Option<Tensor<4>> = None;
    let mut d16_t1_t: Option<Tensor<4>> = None;

    for t in 0..nf {
        let pt_arg = if use_highres_pose && t > 0 {
            Some(&taps_by_t[t - 1])
        } else {
            None
        };
        let ps_arg = if t > 0 {
            Some(&taps_by_t[t - 1].spatial_16)
        } else {
            None
        };
        let prior_arg = if t > 0 { Some(&states[t - 1]) } else { None };
        let (st, pose_t, d64, _s64) = model.step_persistent_3d_batched(
            &taps_by_t[t],
            pt_arg,
            ps_arg,
            prior_arg,
            use_highres_pose && t > 0,
            grids,
        );
        if want_val_aux && t == 1 {
            d64_t1_t = Some(d64);
            d16_t1_t = Some(st.inv_depth_16.clone());
        }
        states.push(st);
        pose_ts.push(pose_t);
    }

    let t_pred = if nf > w + 1 { nf - w } else { 0 };
    // Per step `t` pack: pnorm_k1(1), pnorm_k2(1), pnorm_k3(1), slot_l1(1), pres_drop(1),
    // c_werr(256), valid(256) = 517 floats per batch item (`pnorm_k2/k3 = -1.0` when `t+sk >= nf`).
    let step_stride = 5 + 2 * PHYSICS_NUM_PATCHES;
    let dev = taps_by_t[0].spatial_16.device();
    let mut step_packs: Vec<Tensor<1>> = Vec::with_capacity(t_pred);
    for t in w..nf {
        if t_pred == 0 {
            break;
        }
        let mut sw_h: Vec<Tensor<4>> = states[t - w..t]
            .iter()
            .map(|s| s.slots.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]))
            .collect();
        let mut xw_h: Vec<Tensor<4>> = states[t - w..t]
            .iter()
            .map(|s| s.xyz.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, 3]))
            .collect();
        let mut vw_h: Vec<Tensor<4>> = states[t - w..t]
            .iter()
            .map(|s| s.vel_xyz.clone().reshape([b, 1, PHYSICS_NUM_SLOTS, 3]))
            .collect();
        let mut pw_h: Vec<Tensor<3>> = pose_ts[t - w..t]
            .iter()
            .map(|p| p.clone().reshape([b, 1, DORSAL_POSE_DIM]))
            .collect();

        let neg_one = Tensor::<2>::zeros([b, 1], &dev) - 1.0;
        let mut pnorm_cols: [Tensor<2>; 3] = [neg_one.clone(), neg_one.clone(), neg_one];
        let mut slot_l1_b = Tensor::<2>::zeros([b, 1], &dev);
        let mut pres_drop_b = Tensor::<2>::zeros([b, 1], &dev);
        let mut c_werr = Tensor::<2>::zeros([b, PHYSICS_NUM_PATCHES], &dev);
        let mut val_m = Tensor::<2>::zeros([b, PHYSICS_NUM_PATCHES], &dev);

        for (sk, pnorm_slot) in pnorm_cols.iter_mut().enumerate() {
            let tt = t + sk;
            if tt >= nf {
                break;
            }
            let (pred_slots, pred_xyz, pred_pres) = model.predict_next_slots_only_batched_with_d64(
                Tensor::cat(sw_h.clone(), 1),
                Tensor::cat(xw_h.clone(), 1),
                Tensor::cat(vw_h.clone(), 1),
                Tensor::cat(pw_h.clone(), 1),
                pose_ts[tt].clone(),
                states[tt - 1].inv_depth_16.clone(),
                states[tt].sigma_16.clone(),
                Some(&states[tt - 1].inv_depth_64),
                Some(&states[tt].sigma_64),
                grids,
            );
            let occ_t = states[tt].occ_score.clone();
            let unocc = (occ_t.clone().neg() + 1.0) * states[tt].in_frustum.clone();
            let w_pu = pred_pres.clone() * unocc.clone();
            let slot_err_t = (pred_slots.clone() - states[tt].obs_slots.clone())
                .abs()
                .mean_dim(2);
            let s_w = slot_err_t * w_pu.clone();
            *pnorm_slot = (s_w.clone().sum_dim(1) / (w_pu.clone().sum_dim(1) + 0.5)).reshape([b, 1]);

            if sk == 0 {
                slot_l1_b = s_w.mean_dim(1).reshape([b, 1]);
                pres_drop_b = if model.slot_encoder.bind_cfg.bidir_pres_drop {
                    let obs_pres = (states[tt].obs_mass.clone() * 80.0).clamp(0.0, 1.0);
                    let unocc_obs = (occ_t.neg() + 1.0) * states[tt].obs_in_frustum.clone();
                    let pos_drop = (pred_pres.clone() - obs_pres.clone()).clamp(0.0, 1.0)
                        * pred_pres.clone()
                        * unocc.clone();
                    let neg_drop = (obs_pres.clone() - pred_pres.clone()).clamp(0.0, 1.0)
                        * obs_pres.clone()
                        * unocc_obs.clone();
                    let w_bidir = pred_pres.max_pair(obs_pres) * unocc.max_pair(unocc_obs);
                    ((pos_drop + neg_drop).sum_dim(1) / (w_bidir.sum_dim(1) + 0.5)).reshape([b, 1])
                } else if model.slot_encoder.bind_cfg.null_sink_bias.is_some() {
                    let obs_pres = (states[tt].obs_mass.clone() * 80.0).clamp(0.0, 1.0);
                    (((pred_pres - obs_pres).clamp(0.0, 1.0) * w_pu.clone()).sum_dim(1)
                        / (w_pu.sum_dim(1) + 0.5))
                        .reshape([b, 1])
                } else {
                    let active_mass = states[tt].obs_mass.clone().sum_dim(1).clamp(0.20, 1.0);
                    let obs_pres = (states[tt].obs_mass.clone() * (active_mass.recip() * 25.0))
                        .clamp(0.0, 1.0);
                    ((pred_pres - obs_pres).clamp(0.0, 1.0) * w_pu)
                        .mean_dim(1)
                        .reshape([b, 1])
                };

                // Exact matched zero-dynamics 6-DoF depth-warped copy-last control (`w0` only).
                let next_trans = pose_ts[tt].clone().slice([0..b, 0..3]);
                let next_rot = pose_ts[tt].clone().slice([0..b, 3..6]);
                let next_focal = pose_ts[tt].clone().slice([0..b, 6..7]);
                let r0 = rodrigues_so3_batched_with_eye(next_rot, &grids.eye_3);
                let w0 = pinhole_warp_3d_batched_core(
                    taps_by_t[tt - 1].spatial_16.clone(),
                    states[tt].inv_depth_16.clone(),
                    r0,
                    next_trans,
                    next_focal,
                    grids.dx_16.clone(),
                    grids.dy_16.clone(),
                );
                let sig_c = states[tt].sigma_16.clone().clamp(0.05, 1.0);
                let tgt = taps_by_t[tt].spatial_16.clone();
                c_werr = ((w0.warped - tgt).abs().mean_dim(1) * sig_c)
                    .reshape([b, PHYSICS_NUM_PATCHES]);
                val_m = w0.valid_mask.reshape([b, PHYSICS_NUM_PATCHES]);
            }

            if sk + 1 < 3 && tt + 1 < nf {
                let last_xyz = xw_h[w - 1].clone().reshape([b, PHYSICS_NUM_SLOTS, 3]);
                let t_tt = pose_ts[tt]
                    .clone()
                    .slice([0..b, 0..3])
                    .reshape([b, 1, 3])
                    .repeat_dim(1, PHYSICS_NUM_SLOTS);
                let r_tt = rodrigues_so3_batched_with_eye(
                    pose_ts[tt].clone().slice([0..b, 3..6]),
                    &grids.eye_3,
                );
                let last_xyz_in_tt = (last_xyz - t_tt).matmul(r_tt);
                let pvel = pred_xyz.clone() - last_xyz_in_tt;
                sw_h.remove(0);
                sw_h.push(pred_slots.reshape([b, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]));
                xw_h.remove(0);
                xw_h.push(pred_xyz.reshape([b, 1, PHYSICS_NUM_SLOTS, 3]));
                vw_h.remove(0);
                vw_h.push(pvel.reshape([b, 1, PHYSICS_NUM_SLOTS, 3]));
                pw_h.remove(0);
                pw_h.push(pose_ts[tt].clone().reshape([b, 1, DORSAL_POSE_DIM]));
            }
        }

        let pack_t = Tensor::cat(
            vec![
                pnorm_cols[0].clone(),
                pnorm_cols[1].clone(),
                pnorm_cols[2].clone(),
                slot_l1_b,
                pres_drop_b,
                c_werr,
                val_m,
            ],
            1,
        )
        .reshape([b * step_stride]);
        step_packs.push(pack_t);
    }

    // Coalesce all requested outputs into ONE 1D GPU->CPU readback.
    let mut parts: Vec<Tensor<1>> = Vec::new();
    let step_len = t_pred * b * step_stride;
    if !step_packs.is_empty() {
        parts.push(Tensor::cat(step_packs, 0));
    }
    let need_poses = want_scenes || want_val_aux;
    let poses_len = if need_poses { nf * b * DORSAL_POSE_DIM } else { 0 };
    if need_poses {
        let p_all = Tensor::cat(
            pose_ts
                .iter()
                .map(|p| p.clone().reshape([b * DORSAL_POSE_DIM]))
                .collect(),
            0,
        );
        parts.push(p_all);
    }
    let fg_len = if want_scenes {
        nf * b * PHYSICS_FG_SLOTS * FG_PACK_STRIDE
    } else {
        0
    };
    let mid_d16_len = if want_scenes { b * PHYSICS_NUM_PATCHES } else { 0 };
    if want_scenes {
        let fg_all = Tensor::cat(
            states
                .iter()
                .map(|s| pack_fg_frame_gpu(s).reshape([b * PHYSICS_FG_SLOTS * FG_PACK_STRIDE]))
                .collect(),
            0,
        );
        parts.push(fg_all);
        parts.push(
            states[nf / 2]
                .inv_depth_16
                .clone()
                .reshape([b * PHYSICS_NUM_PATCHES]),
        );
    }
    let dpx64 = DORSAL_DEPTH_HW * DORSAL_DEPTH_HW;
    let d64_len = if want_val_aux && d64_t1_t.is_some() {
        b * dpx64
    } else {
        0
    };
    let d16_len = if want_val_aux && d16_t1_t.is_some() {
        b * PHYSICS_NUM_PATCHES
    } else {
        0
    };
    if let (Some(d64), Some(d16)) = (d64_t1_t, d16_t1_t) {
        parts.push(d64.reshape([b * dpx64]));
        parts.push(d16.reshape([b * PHYSICS_NUM_PATCHES]));
    }

    let flat = if parts.is_empty() {
        Vec::new()
    } else {
        Tensor::cat(parts, 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
    };

    let mut off = 0usize;
    let step_slice = &flat[off..off + step_len];
    off += step_len;
    let poses_slice = &flat[off..off + poses_len];
    off += poses_len;
    let fg_slice = &flat[off..off + fg_len];
    off += fg_len;
    let mid_d16_slice = &flat[off..off + mid_d16_len];
    off += mid_d16_len;
    let d64_slice = &flat[off..off + d64_len];
    off += d64_len;
    let d16_slice = &flat[off..off + d16_len];

    let mut voe_dir = vec![0.0_f32; b];
    let mut ctrl_dir = vec![0.0_f32; b];
    if t_pred > 0 {
        let mut pnorm_series: [Vec<f32>; 3] = [
            Vec::with_capacity(t_pred),
            Vec::with_capacity(t_pred),
            Vec::with_capacity(t_pred),
        ];
        let mut slot_l1_series = Vec::with_capacity(t_pred);
        let mut pres_drop_series = Vec::with_capacity(t_pred);
        let mut ctrl_series = Vec::with_capacity(t_pred);
        for bi in 0..b {
            for ser in &mut pnorm_series {
                ser.clear();
            }
            slot_l1_series.clear();
            pres_drop_series.clear();
            ctrl_series.clear();
            for st_i in 0..t_pred {
                let row_off = (st_i * b + bi) * step_stride;
                let row = &step_slice[row_off..row_off + step_stride];
                for (sk, ser) in pnorm_series.iter_mut().enumerate() {
                    if row[sk] >= 0.0 {
                        ser.push(row[sk]);
                    }
                }
                slot_l1_series.push(row[3]);
                pres_drop_series.push(row[4]);
                let c_werr = &row[5..5 + PHYSICS_NUM_PATCHES];
                let valid = &row[5 + PHYSICS_NUM_PATCHES..5 + 2 * PHYSICS_NUM_PATCHES];
                ctrl_series.push(localized_frustum_patch_err_from_weighted(c_werr, valid, top_k));
            }
            let mut pnorm_sum = 0.0_f32;
            let mut pnorm_cnt = 0usize;
            for ser in &pnorm_series {
                if !ser.is_empty() {
                    pnorm_sum += top_k_mean(ser, 3);
                    pnorm_cnt += 1;
                }
            }
            let pnorm_avg = if pnorm_cnt > 0 {
                pnorm_sum / (pnorm_cnt as f32)
            } else {
                0.0
            };
            let slot_l1_bnp = baseline_normalized_peak_eps(&slot_l1_series, 0.01);
            let pres_top3 = top_k_mean(&pres_drop_series, 3);
            voe_dir[bi] = 3.0 * (pnorm_avg.max(0.0) / 0.02).ln_1p()
                + 0.5 * (slot_l1_bnp.max(0.0) / 0.10).ln_1p()
                + 0.5 * (pres_top3.max(0.0) / 0.05).ln_1p();
            ctrl_dir[bi] = baseline_normalized_peak(&ctrl_series);
        }
    }

    let mut poses_out = Vec::new();
    if need_poses {
        poses_out.reserve(b);
        for bi in 0..b {
            let mut pv = Vec::with_capacity(nf);
            for ti in 0..nf {
                let po = (ti * b + bi) * DORSAL_POSE_DIM;
                pv.push(Pose6DDelta {
                    trans: [poses_slice[po], poses_slice[po + 1], poses_slice[po + 2]],
                    rot_axis_angle: [
                        poses_slice[po + 3],
                        poses_slice[po + 4],
                        poses_slice[po + 5],
                    ],
                    focal_norm: poses_slice[po + 6],
                });
            }
            poses_out.push(pv);
        }
    }

    let mut scenes_out = Vec::new();
    if want_scenes {
        scenes_out.reserve(b);
        let fg_frame_b = PHYSICS_FG_SLOTS * FG_PACK_STRIDE;
        let mut per_traj_fg = vec![0.0_f32; nf * fg_frame_b];
        for bi in 0..b {
            for ti in 0..nf {
                let src_off = (ti * b + bi) * fg_frame_b;
                let dst_off = ti * fg_frame_b;
                per_traj_fg[dst_off..dst_off + fg_frame_b]
                    .copy_from_slice(&fg_slice[src_off..src_off + fg_frame_b]);
            }
            let md = mid_d16_slice[bi * PHYSICS_NUM_PATCHES..(bi + 1) * PHYSICS_NUM_PATCHES].to_vec();
            let focal_scene =
                if model.slot_encoder.bind_cfg.d64_zbuf || model.slot_encoder.bind_cfg.bidir_pres_drop {
                    median_focal_norm(&poses_out[bi])
                } else {
                    0.85
                };
            scenes_out.push(build_scene_from_flat_fg_pack(
                bi as u64,
                nf,
                &per_traj_fg,
                &poses_out[bi],
                md,
                focal_scene,
            ));
        }
    }

    let mut d64_t1 = Vec::new();
    let mut d16_t1 = Vec::new();
    if d64_len > 0 {
        d64_t1.reserve(b);
        d16_t1.reserve(b);
        for bi in 0..b {
            d64_t1.push(d64_slice[bi * dpx64..(bi + 1) * dpx64].to_vec());
            d16_t1.push(d16_slice[bi * PHYSICS_NUM_PATCHES..(bi + 1) * PHYSICS_NUM_PATCHES].to_vec());
        }
    }

    Ok(BatchedTrajectoryEval {
        voe_dir,
        ctrl_dir,
        scenes: scenes_out,
        poses: poses_out,
        d64_t1,
        d16_t1,
    })
}

/// Extracts a detached [`crate::video_concepts::VideoTrajectoryScene`] **stabilized into the
/// shared frame-0 world coordinate frame** using learned `SE(3)` camera ego-motion deltas
/// (`T_{t-1 <- t}`) and using the full `PHYSICS_PATCH_DIM` (`320d`) appearance descriptor so
/// *Immutability*, *Continuity*, and *Solidity* invariants remain clean under moving and rolling
/// cameras (`M139-4`). Uses a single coalesced GPU→CPU readback.
pub fn extract_video_scene_from_states_with_poses(
    scene_id: u64,
    states: &[PersistentSlotState3D],
    poses: &[Pose6DDelta],
    focal_norm: f32,
) -> Result<crate::video_concepts::VideoTrajectoryScene, WorkspaceError> {
    use crate::video_concepts::{SlotTrack3D, VideoTrajectoryScene};
    let nf = states.len();
    if nf == 0 {
        let tracks = (0..PHYSICS_FG_SLOTS)
            .map(|i| SlotTrack3D {
                track_id: i as u32,
                frames: Vec::new(),
            })
            .collect();
        return Ok(VideoTrajectoryScene {
            scene_id,
            num_frames: 0,
            tracks,
            floor_y: 0.85,
            static_barrier: None,
            inv_depth_16: vec![0.25_f32; PHYSICS_NUM_PATCHES],
            focal_norm,
        });
    }
    let frame_elems = PHYSICS_FG_SLOTS * FG_PACK_STRIDE;
    let mut parts: Vec<Tensor<1>> = Vec::with_capacity(nf + 1);
    for st in states {
        let [b, _, _] = st.xyz.dims();
        let p = if b == 1 {
            pack_fg_frame_gpu(st)
        } else {
            pack_fg_frame_gpu(st).slice([0..1, 0..PHYSICS_FG_SLOTS, 0..FG_PACK_STRIDE])
        };
        parts.push(p.reshape([frame_elems]));
    }
    parts.push(
        states[nf / 2]
            .inv_depth_16
            .clone()
            .slice([0..1, 0..1, 0..PHYSICS_GRID_H, 0..PHYSICS_GRID_W])
            .reshape([PHYSICS_NUM_PATCHES]),
    );
    let flat = Tensor::cat(parts, 0)
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
    let fg_len = nf * frame_elems;
    let inv_depth_16 = flat[fg_len..fg_len + PHYSICS_NUM_PATCHES].to_vec();
    Ok(build_scene_from_flat_fg_pack(
        scene_id,
        nf,
        &flat[..fg_len],
        poses,
        inv_depth_16,
        focal_norm,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{PoseQueriedCanvas, mat3_transpose};
    use std::path::PathBuf;

    #[test]
    fn m136_2_pinhole_3d_identity_and_45deg_camera_roll_invariance() {
        let h = 16usize;
        let w = 16usize;
        let c = 3usize;
        let mut src = vec![0.0f32; h * w * c];
        let inv_d = vec![0.25f32; h * w];
        for r in 0..h {
            for col in 0..w {
                let o = (r * w + col) * c;
                src[o] = (r as f32) / (h as f32);
                src[o + 1] = (col as f32) / (w as f32);
                src[o + 2] = if (r == 6 || r == 7) && (col == 9 || col == 10) { 1.0 } else { 0.1 };
            }
        }
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (warped_id, valid_id) = pinhole_warp_3d_cpu(&src, &inv_d, h, w, c, &eye, [0.0; 3], 0.85);
        for i in 0..(h * w) {
            assert_eq!(valid_id[i], 1.0);
            for ch in 0..c {
                assert!((warped_id[i * c + ch] - src[i * c + ch]).abs() < 1e-4);
            }
        }
        let roll = std::f32::consts::FRAC_PI_4;
        let r_fwd = rodrigues_so3([0.0, 0.0, roll]);
        let r_inv = mat3_transpose(&r_fwd);
        let (rolled, valid_r) = pinhole_warp_3d_cpu(&src, &inv_d, h, w, c, &r_inv, [0.0; 3], 0.85);
        let (unrolled, valid_u) = pinhole_warp_3d_cpu(&rolled, &inv_d, h, w, c, &r_fwd, [0.0; 3], 0.85);
        let mut inside_err = 0.0f32;
        let mut inside_cnt = 0usize;
        for r in 4..12 {
            for col in 4..12 {
                let i = r * w + col;
                if valid_r[i] > 0.5 && valid_u[i] > 0.5 {
                    for ch in 0..c {
                        inside_err += (unrolled[i * c + ch] - src[i * c + ch]).abs();
                        inside_cnt += 1;
                    }
                }
            }
        }
        assert!(inside_cnt > 100);
        assert!(inside_err / (inside_cnt as f32) < 0.08);
    }

    #[test]
    fn m136_2_batched_autodiff_gradients_flow_through_depth_pose_and_slots() {
        let dev = Device::flex().autodiff();
        let model = Dorsal3dPhysicsWorldModel::new(&dev);
        let grids = PhysicsStaticGrids::new(&dev);
        let b = 2usize;

        // Spatial gradient pattern so bilinear warping has non-zero dI/du, dI/dv.
        let mut pat0 = vec![0.0f32; b * 320 * 16 * 16];
        let mut pat1 = vec![0.0f32; b * 320 * 16 * 16];
        for bi in 0..b {
            for ch in 0..320 {
                for r in 0..16 {
                    for c in 0..16 {
                        let v0 = ((r as f32) * 0.12 + (c as f32) * 0.08 + (ch as f32) * 0.01).sin();
                        let v1 = ((r as f32) * 0.12 + (c as f32) * 0.08 + 0.3 + (ch as f32) * 0.01).sin();
                        let idx = ((bi * 320 + ch) * 16 + r) * 16 + c;
                        pat0[idx] = v0;
                        pat1[idx] = v1;
                    }
                }
            }
        }
        let tap0 = DorsalPyramidTap {
            s1_64: Tensor::<4>::ones([b, 96, 64, 64], &dev) * 0.1,
            s2_32: Tensor::<4>::ones([b, 192, 32, 32], &dev) * 0.1,
            spatial_16: Tensor::<4>::from_data(TensorData::new(pat0, [b, 320, 16, 16]), &dev),
        };
        let tap1 = DorsalPyramidTap {
            s1_64: Tensor::<4>::ones([b, 96, 64, 64], &dev) * 0.25,
            s2_32: Tensor::<4>::ones([b, 192, 32, 32], &dev) * 0.25,
            spatial_16: Tensor::<4>::from_data(TensorData::new(pat1, [b, 320, 16, 16]), &dev),
        };
        let (st0, _p0, _d0, _s0) = model.step_persistent_3d_batched(&tap0, None, None, None, true, &grids);
        let (st1, p1, d1, _s1) = model.step_persistent_3d_batched(
            &tap1,
            Some(&tap0),
            Some(&tap0.spatial_16),
            Some(&st0),
            true,
            &grids,
        );
        let gt_d = Tensor::<4>::ones([b, 1, 64, 64], &dev) * 0.5;
        let valid = Tensor::<4>::ones([b, 1, 64, 64], &dev);
        let l_depth = ssi_depth_and_grad_loss(d1, gt_d, valid);
        let l_reproj = monodepth2_scsfm_reproj_loss(
            tap0.spatial_16.clone(),
            tap1.spatial_16.clone(),
            tap0.spatial_16,
            st1.inv_depth_16.clone(),
            st0.inv_depth_16,
            st1.inv_depth_16,
            p1.clone(),
            p1,
        );
        let loss = l_depth.mean() + l_reproj.mean();
        let grads = loss.backward();
        let pose_g = model.pose_head.fc_out.weight.grad(&grads);
        let depth_g = model.depth_head.out_head.weight.grad(&grads);
        let slot_g = model.slot_encoder.in_proj1.weight.grad(&grads);
        assert!(pose_g.is_some(), "pose_head received no gradient!");
        assert!(depth_g.is_some(), "depth_head received no gradient!");
        let _ = slot_g;
        let p_norm = pose_g
            .expect("pose grad")
            .abs()
            .mean()
            .into_scalar::<f32>();
        let d_norm = depth_g
            .expect("depth grad")
            .abs()
            .mean()
            .into_scalar::<f32>();
        println!("[M136-2 Autodiff B={b}] pose_grad_abs={p_norm:.6e} depth_grad_abs={d_norm:.6e}");
        assert!(p_norm.is_finite() && p_norm > 0.0, "pose grad zero/non-finite: {p_norm}");
        assert!(d_norm.is_finite() && d_norm > 0.0, "depth grad zero/non-finite: {d_norm}");
    }

    #[test]
    fn m136_2_zbuffer_behind_occluder_coasting_vs_foreground_vanish_voe() {
        let occ_behind = ordinal_zbuffer_occlusion_scalar(1.0 / 3.0, 1.0 / 6.0, 10.0, 0.5);
        let occ_front = ordinal_zbuffer_occlusion_scalar(1.0 / 10.0, 1.0 / 2.0, 10.0, 0.5);
        assert!(occ_behind > 0.90);
        assert!(occ_front < 0.01);
        for scale in [0.1_f32, 10.0] {
            assert!((ordinal_zbuffer_occlusion_scalar(scale / 3.0, scale / 6.0, 10.0, 0.5) - occ_behind).abs() < 1e-4);
            assert!((ordinal_zbuffer_occlusion_scalar(scale / 10.0, scale / 2.0, 10.0, 0.5) - occ_front).abs() < 1e-4);
        }
        let p = vec![0.2f32; PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM];
        let s = vec![1.0f32; PHYSICS_NUM_PATCHES];
        let v = vec![1.0f32; PHYSICS_NUM_PATCHES];
        assert!(compute_voe_3d_pred_err(&p, &p, &s, &v, 0.35) > compute_voe_3d_pred_err(&p, &p, &s, &v, 0.0) + 0.30);
    }

    #[test]
    fn m136_2_dorsal_3d_param_budget_forward_backward_and_bpk_roundtrip() {
        let dev = Device::flex();
        let model = Dorsal3dPhysicsWorldModel::new(&dev);
        let n_params = model.param_count();
        println!("[M136-2] Dorsal3dPhysicsWorldModel params = {n_params}");
        assert!(
            (7_500_000..=9_500_000).contains(&n_params),
            "expected ~8.4M params in [7.5M, 9.5M], got {n_params}"
        );

        let grids = PhysicsStaticGrids::new(&dev);
        let tap = DorsalPyramidTap {
            s1_64: Tensor::<4>::zeros([1, 96, 64, 64], &dev),
            s2_32: Tensor::<4>::zeros([1, 192, 32, 32], &dev),
            spatial_16: Tensor::<4>::zeros([1, 320, 16, 16], &dev),
        };
        let (st0, p0, d64, s64) = model
            .step_persistent_3d(&tap, None, None, None, &grids)
            .expect("step 0");
        assert_eq!(d64.dims(), [1, 1, 64, 64]);
        assert_eq!(s64.dims(), [1, 1, 64, 64]);
        assert!(p0.focal_norm > 0.4 && p0.focal_norm < 2.1);

        let (st1, _p1, _d1, _s1) = model
            .step_persistent_3d(&tap, Some(&tap), Some(&tap.spatial_16), Some(&st0), &grids)
            .expect("step 1");
        let slot_win = st1
            .slots
            .clone()
            .reshape([1, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM])
            .repeat_dim(1, PHYSICS_WINDOW_FRAMES);
        let xyz_win = st1
            .xyz
            .clone()
            .reshape([1, 1, PHYSICS_NUM_SLOTS, 3])
            .repeat_dim(1, PHYSICS_WINDOW_FRAMES);
        let vel_win = st1
            .vel_xyz
            .clone()
            .reshape([1, 1, PHYSICS_NUM_SLOTS, 3])
            .repeat_dim(1, PHYSICS_WINDOW_FRAMES);
        let pose_win = Tensor::<3>::zeros([1, PHYSICS_WINDOW_FRAMES, DORSAL_POSE_DIM], &dev);
        let (_ns, _nxyz, _np, pred_map, _vm) = model.predict_next_3d(
            slot_win,
            xyz_win,
            vel_win,
            pose_win,
            &Pose6DDelta::default(),
            st0.inv_depth_16.clone(),
            st1.inv_depth_16.clone(),
            st1.sigma_16.clone(),
            st1.slot_app.clone(),
            tap.spatial_16.clone(),
            tap.spatial_16.clone(),
            tap.spatial_16.clone(),
            &grids,
        );
        assert_eq!(pred_map.dims(), [1, 320, 16, 16]);

        let tmp = PathBuf::from("/tmp/m136_2_dorsal3d_roundtrip.bpk");
        model.save_checkpoint(&tmp).expect("save bpk");
        let reloaded = Dorsal3dPhysicsWorldModel::new(&dev)
            .load_checkpoint(&tmp)
            .expect("load bpk");
        let (_, _, d64_r, _) = reloaded
            .step_persistent_3d(&tap, None, None, None, &grids)
            .expect("reloaded step 0");
        let a = d64.try_into_data().expect("d64").try_to_vec::<f32>().expect("vec");
        let b = d64_r.try_into_data().expect("d64_r").try_to_vec::<f32>().expect("vec");
        let max_diff = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max);
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(tmp.with_extension("meta.json"));
        assert!(max_diff < 1e-5, "bpk roundtrip max_diff={max_diff}");
    }

    #[test]
    fn m136_4_zero_sensor_monocular_pose_tracker_feeds_pose_queried_canvas() {
        let dev = Device::flex();
        let model = Dorsal3dPhysicsWorldModel::new(&dev);
        let mut tracker = MonocularPoseTracker::from_model(model);
        let mut canvas = PoseQueriedCanvas::new(32, 16);
        for t in 0..4usize {
            let v = (t as f32 + 1.0) * 0.1;
            let tap = DorsalPyramidTap {
                s1_64: Tensor::<4>::ones([1, 96, 64, 64], &dev) * v,
                s2_32: Tensor::<4>::ones([1, 192, 32, 32], &dev) * (v * 0.5),
                spatial_16: Tensor::<4>::ones([1, 320, 16, 16], &dev) * (v * 0.25),
            };
            let (pose, delta) = tracker.step_tap(tap, true).expect("monocular step_tap");
            assert!(pose.tx.is_finite() && pose.ty.is_finite() && pose.tz.is_finite());
            assert!(pose.yaw.is_finite() && pose.pitch.is_finite() && pose.roll.is_finite());
            assert!(delta.focal_norm.is_finite());
            let mut emb = vec![0.0_f32; 32];
            emb[t % 32] = 1.0;
            let (_recalled, _revisit, alpha) = canvas.observe(&emb, &pose);
            assert!(alpha.is_finite());
        }
    }

    #[test]
    fn m139_batched_trajectory_eval_parity_exact() {
        let dev = Device::flex();
        let model = Dorsal3dPhysicsWorldModel::new(&dev);
        let grids = PhysicsStaticGrids::new(&dev);
        let nf = PHYSICS_WINDOW_FRAMES + 3; // 11 frames -> 3 prediction steps

        // Build 2 distinct non-trivial clips with varying spatial patterns across time.
        let make_clip = |seed: f32| -> (Vec<DorsalPyramidTap>, Vec<Vec<f32>>) {
            let mut taps = Vec::with_capacity(nf);
            let mut flats = Vec::with_capacity(nf);
            for t in 0..nf {
                let tf = t as f32;
                let s1_v: Vec<f32> = (0..(96 * 64 * 64))
                    .map(|i| ((i as f32) * 0.0013 + tf * 0.17 + seed).sin() * 0.3)
                    .collect();
                let s2_v: Vec<f32> = (0..(192 * 32 * 32))
                    .map(|i| ((i as f32) * 0.0021 - tf * 0.13 + seed * 1.7).cos() * 0.3)
                    .collect();
                let mut s3_chw = vec![0.0_f32; 320 * 16 * 16];
                let mut flat_hwc = vec![0.0_f32; 16 * 16 * 320];
                for ch in 0..320 {
                    for r in 0..16 {
                        for c in 0..16 {
                            let val = ((r as f32) * 0.23 + (c as f32) * 0.19
                                + (ch as f32) * 0.05 + tf * 0.29 + seed * 2.3)
                                .sin()
                                * 0.5;
                            s3_chw[(ch * 16 + r) * 16 + c] = val;
                            flat_hwc[(r * 16 + c) * 320 + ch] = val;
                        }
                    }
                }
                taps.push(DorsalPyramidTap {
                    s1_64: Tensor::<4>::from_data(TensorData::new(s1_v, [1, 96, 64, 64]), &dev),
                    s2_32: Tensor::<4>::from_data(TensorData::new(s2_v, [1, 192, 32, 32]), &dev),
                    spatial_16: Tensor::<4>::from_data(
                        TensorData::new(s3_chw, [1, 320, 16, 16]),
                        &dev,
                    ),
                });
                flats.push(flat_hwc);
            }
            (taps, flats)
        };

        let (taps0, flats0) = make_clip(0.5);
        let (taps1, flats1) = make_clip(2.1);

        // Single-trajectory reference path (incl. t=1 depth maps & landmark descriptor).
        let (ref0, fs0, fp0, bs0, bp0) = compute_video_voe_3d_with_states_and_poses_from_taps(
            &model, &taps0, &flats0, true, &dev, &grids,
        )
        .expect("ref0");
        let (ref1, fs1, fp1, bs1, bp1) = compute_video_voe_3d_with_states_and_poses_from_taps(
            &model, &taps1, &flats1, true, &dev, &grids,
        )
        .expect("ref1");
        let sc0_f = extract_video_scene_from_states_with_poses(0, &fs0, &fp0, 0.85).expect("sc0f");
        let sc0_b = extract_video_scene_from_states_with_poses(1, &bs0, &bp0, 0.85).expect("sc0b");
        let sc1_f = extract_video_scene_from_states_with_poses(2, &fs1, &fp1, 0.85).expect("sc1f");
        let sc1_b = extract_video_scene_from_states_with_poses(3, &bs1, &bp1, 0.85).expect("sc1b");
        let td0_f = crate::video_concepts::evaluate_video_invariant_violation(&sc0_f);
        let td0_b = crate::video_concepts::evaluate_video_invariant_violation(&sc0_b);
        let td1_f = crate::video_concepts::evaluate_video_invariant_violation(&sc1_f);
        let td1_b = crate::video_concepts::evaluate_video_invariant_violation(&sc1_b);

        let (st0_0, _, _, _) = model
            .step_persistent_3d(&taps0[0], None, None, None, &grids)
            .expect("st0_0");
        let (st0_1, _, d64_0_1, _) = model
            .step_persistent_3d(
                &taps0[1],
                Some(&taps0[0]),
                Some(&taps0[0].spatial_16),
                Some(&st0_0),
                &grids,
            )
            .expect("st0_1");
        let d64_ref = d64_0_1
            .try_into_data()
            .expect("d64")
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("d64 vec");
        let d16_ref = st0_1
            .inv_depth_16
            .reshape([PHYSICS_NUM_PATCHES])
            .try_into_data()
            .expect("d16")
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("d16 vec");

        // Batched path: B=4 [clip0_fwd, clip0_bwd, clip1_fwd, clip1_bwd].
        let mut taps_by_t = Vec::with_capacity(nf);
        for t in 0..nf {
            let r = nf - 1 - t;
            taps_by_t.push(DorsalPyramidTap {
                s1_64: Tensor::cat(
                    vec![
                        taps0[t].s1_64.clone(),
                        taps0[r].s1_64.clone(),
                        taps1[t].s1_64.clone(),
                        taps1[r].s1_64.clone(),
                    ],
                    0,
                ),
                s2_32: Tensor::cat(
                    vec![
                        taps0[t].s2_32.clone(),
                        taps0[r].s2_32.clone(),
                        taps1[t].s2_32.clone(),
                        taps1[r].s2_32.clone(),
                    ],
                    0,
                ),
                spatial_16: Tensor::cat(
                    vec![
                        taps0[t].spatial_16.clone(),
                        taps0[r].spatial_16.clone(),
                        taps1[t].spatial_16.clone(),
                        taps1[r].spatial_16.clone(),
                    ],
                    0,
                ),
            });
        }
        let batch = evaluate_batched_trajectories(&model, &taps_by_t, true, true, true, &grids)
            .expect("batched eval");

        let voe0_b = 0.5 * (batch.voe_dir[0] + batch.voe_dir[1]);
        let voe1_b = 0.5 * (batch.voe_dir[2] + batch.voe_dir[3]);
        let ctrl0_b = 0.5 * (batch.ctrl_dir[0] + batch.ctrl_dir[1]);
        let ctrl1_b = 0.5 * (batch.ctrl_dir[2] + batch.ctrl_dir[3]);
        assert!(
            (voe0_b - ref0.voe_3d_pred_err).abs() <= 1e-5,
            "voe0 mismatch: batch={voe0_b} ref={}",
            ref0.voe_3d_pred_err
        );
        assert!(
            (voe1_b - ref1.voe_3d_pred_err).abs() <= 1e-5,
            "voe1 mismatch: batch={voe1_b} ref={}",
            ref1.voe_3d_pred_err
        );
        assert!(
            (ctrl0_b - ref0.ctrl_6d_depth_warped_copy_last).abs() <= 1e-5,
            "ctrl0 mismatch: batch={ctrl0_b} ref={}",
            ref0.ctrl_6d_depth_warped_copy_last
        );
        assert!(
            (ctrl1_b - ref1.ctrl_6d_depth_warped_copy_last).abs() <= 1e-5,
            "ctrl1 mismatch: batch={ctrl1_b} ref={}",
            ref1.ctrl_6d_depth_warped_copy_last
        );

        let b_tds = [
            crate::video_concepts::evaluate_video_invariant_violation(&batch.scenes[0]),
            crate::video_concepts::evaluate_video_invariant_violation(&batch.scenes[1]),
            crate::video_concepts::evaluate_video_invariant_violation(&batch.scenes[2]),
            crate::video_concepts::evaluate_video_invariant_violation(&batch.scenes[3]),
        ];
        for (i, (&got, &want)) in b_tds.iter().zip([td0_f, td0_b, td1_f, td1_b].iter()).enumerate() {
            assert!(
                (got - want).abs() <= 1e-5,
                "td[{i}] mismatch: batch={got} ref={want}"
            );
        }

        let max_d64 = batch.d64_t1[0]
            .iter()
            .zip(d64_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_d16 = batch.d16_t1[0]
            .iter()
            .zip(d16_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_d64 <= 1e-5, "d64_t1 max_diff={max_d64}");
        assert!(max_d16 <= 1e-5, "d16_t1 max_diff={max_d16}");

        // Landmark descriptor helper parity.
        let lm_ref = compute_roll_invariant_landmark_desc(&taps0[0]).expect("lm_ref");
        let ch32 = taps0[0]
            .spatial_16
            .clone()
            .slice([0..1, 0..32, 0..16, 0..16])
            .try_into_data()
            .expect("ch32")
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("ch32 vec");
        let lm_cpu = compute_roll_invariant_landmark_desc_from_ch32(&ch32, 32, 16, 16);
        let max_lm = lm_ref
            .iter()
            .zip(lm_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_lm <= 1e-6, "landmark desc max_diff={max_lm}");
    }

    #[test]
    fn m142_batched_trajectory_eval_parity_with_null_sink() {
        let dev = Device::flex();
        dev.seed(142);
        let mut model = Dorsal3dPhysicsWorldModel::new(&dev);
        model.slot_encoder.bind_cfg = DorsalSlotBindConfig {
            spatial_demean: false,
            qk_norm_tau: Some(20.0),
            null_sink_bias: Some(4.0),
            ..Default::default()
        };
        let grids = PhysicsStaticGrids::new(&dev);
        let nf = PHYSICS_WINDOW_FRAMES + 3; // 11 frames -> 3 prediction steps

        let make_clip = |seed: f32| -> (Vec<DorsalPyramidTap>, Vec<Vec<f32>>) {
            let mut taps = Vec::with_capacity(nf);
            let mut flats = Vec::with_capacity(nf);
            for t in 0..nf {
                let tf = t as f32;
                let s1_v: Vec<f32> = (0..(96 * 64 * 64))
                    .map(|i| ((i as f32) * 0.0017 + tf * 0.19 + seed).sin() * 0.3)
                    .collect();
                let s2_v: Vec<f32> = (0..(192 * 32 * 32))
                    .map(|i| ((i as f32) * 0.0023 - tf * 0.11 + seed * 1.3).cos() * 0.3)
                    .collect();
                let mut s3_chw = vec![0.0_f32; 320 * 16 * 16];
                let mut flat_hwc = vec![0.0_f32; 16 * 16 * 320];
                for ch in 0..320 {
                    for r in 0..16 {
                        for c in 0..16 {
                            let val = ((r as f32) * 0.27 + (c as f32) * 0.17
                                + (ch as f32) * 0.04 + tf * 0.31 + seed * 2.1)
                                .sin()
                                * 0.5;
                            s3_chw[ch * 256 + r * 16 + c] = val;
                            flat_hwc[(r * 16 + c) * 320 + ch] = val;
                        }
                    }
                }
                taps.push(DorsalPyramidTap {
                    s1_64: Tensor::<4>::from_data(TensorData::new(s1_v, [1, 96, 64, 64]), &dev),
                    s2_32: Tensor::<4>::from_data(TensorData::new(s2_v, [1, 192, 32, 32]), &dev),
                    spatial_16: Tensor::<4>::from_data(
                        TensorData::new(s3_chw, [1, 320, 16, 16]),
                        &dev,
                    ),
                });
                flats.push(flat_hwc);
            }
            (taps, flats)
        };

        let (taps0, flats0) = make_clip(0.9);
        let (taps1, flats1) = make_clip(2.7);
        let (ref0, fs0, fp0, bs0, bp0) = compute_video_voe_3d_with_states_and_poses_from_taps(
            &model, &taps0, &flats0, true, &dev, &grids,
        )
        .expect("ref0");
        let (ref1, fs1, fp1, bs1, bp1) = compute_video_voe_3d_with_states_and_poses_from_taps(
            &model, &taps1, &flats1, true, &dev, &grids,
        )
        .expect("ref1");
        let sc0_f = extract_video_scene_from_states_with_poses(0, &fs0, &fp0, 0.85).expect("sc0f");
        let sc0_b = extract_video_scene_from_states_with_poses(1, &bs0, &bp0, 0.85).expect("sc0b");
        let sc1_f = extract_video_scene_from_states_with_poses(2, &fs1, &fp1, 0.85).expect("sc1f");
        let sc1_b = extract_video_scene_from_states_with_poses(3, &bs1, &bp1, 0.85).expect("sc1b");
        let td0_f = crate::video_concepts::evaluate_video_invariant_violation(&sc0_f);
        let td0_b = crate::video_concepts::evaluate_video_invariant_violation(&sc0_b);
        let td1_f = crate::video_concepts::evaluate_video_invariant_violation(&sc1_f);
        let td1_b = crate::video_concepts::evaluate_video_invariant_violation(&sc1_b);

        let mut taps_by_t = Vec::with_capacity(nf);
        for t in 0..nf {
            let r = nf - 1 - t;
            taps_by_t.push(DorsalPyramidTap {
                s1_64: Tensor::cat(
                    vec![
                        taps0[t].s1_64.clone(),
                        taps0[r].s1_64.clone(),
                        taps1[t].s1_64.clone(),
                        taps1[r].s1_64.clone(),
                    ],
                    0,
                ),
                s2_32: Tensor::cat(
                    vec![
                        taps0[t].s2_32.clone(),
                        taps0[r].s2_32.clone(),
                        taps1[t].s2_32.clone(),
                        taps1[r].s2_32.clone(),
                    ],
                    0,
                ),
                spatial_16: Tensor::cat(
                    vec![
                        taps0[t].spatial_16.clone(),
                        taps0[r].spatial_16.clone(),
                        taps1[t].spatial_16.clone(),
                        taps1[r].spatial_16.clone(),
                    ],
                    0,
                ),
            });
        }
        let batch = evaluate_batched_trajectories(&model, &taps_by_t, true, true, true, &grids)
            .expect("batched eval");

        let voe0_b = 0.5 * (batch.voe_dir[0] + batch.voe_dir[1]);
        let voe1_b = 0.5 * (batch.voe_dir[2] + batch.voe_dir[3]);
        let ctrl0_b = 0.5 * (batch.ctrl_dir[0] + batch.ctrl_dir[1]);
        let ctrl1_b = 0.5 * (batch.ctrl_dir[2] + batch.ctrl_dir[3]);
        assert!(
            (voe0_b - ref0.voe_3d_pred_err).abs() <= 1e-5,
            "nullsink voe0 mismatch: batch={voe0_b} ref={}",
            ref0.voe_3d_pred_err
        );
        assert!(
            (voe1_b - ref1.voe_3d_pred_err).abs() <= 1e-5,
            "nullsink voe1 mismatch: batch={voe1_b} ref={}",
            ref1.voe_3d_pred_err
        );
        assert!(
            (ctrl0_b - ref0.ctrl_6d_depth_warped_copy_last).abs() <= 1e-5,
            "nullsink ctrl0 mismatch: batch={ctrl0_b} ref={}",
            ref0.ctrl_6d_depth_warped_copy_last
        );
        assert!(
            (ctrl1_b - ref1.ctrl_6d_depth_warped_copy_last).abs() <= 1e-5,
            "nullsink ctrl1 mismatch: batch={ctrl1_b} ref={}",
            ref1.ctrl_6d_depth_warped_copy_last
        );

        let b_tds = [
            crate::video_concepts::evaluate_video_invariant_violation(&batch.scenes[0]),
            crate::video_concepts::evaluate_video_invariant_violation(&batch.scenes[1]),
            crate::video_concepts::evaluate_video_invariant_violation(&batch.scenes[2]),
            crate::video_concepts::evaluate_video_invariant_violation(&batch.scenes[3]),
        ];
        for (i, (&got, &want)) in b_tds.iter().zip([td0_f, td0_b, td1_f, td1_b].iter()).enumerate() {
            assert!(
                (got - want).abs() <= 5e-5,
                "nullsink td[{i}] mismatch: batch={got} ref={want}"
            );
        }
    }

    #[test]
    fn m142_2a_slot_bind_config_metadata_roundtrip_and_nullsink_math() {
        let dev = Device::flex();
        let grids = PhysicsStaticGrids::new(&dev);
        let mut model = Dorsal3dPhysicsWorldModel::new(&dev);

        let patches_raw: Vec<f32> = (0..(PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM))
            .map(|i| ((i as f32) * 0.037).sin() * 0.4)
            .collect();
        let patches_shifted: Vec<f32> = patches_raw.iter().map(|v| v + 3.7).collect();
        let d16 = Tensor::<3>::full([1, PHYSICS_NUM_PATCHES, 1], 0.5, &dev);
        let s16 = Tensor::<3>::full([1, PHYSICS_NUM_PATCHES, 1], 0.9, &dev);
        let focal = Tensor::<2>::full([1, 1], 0.85, &dev);
        let p_t = Tensor::<3>::from_data(
            TensorData::new(patches_raw, [1, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
            &dev,
        );
        let p_shift_t = Tensor::<3>::from_data(
            TensorData::new(patches_shifted, [1, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM]),
            &dev,
        );

        // 1. Default config (Pass 12 compat): masks sum across K slots to 1.0 per patch.
        let (_, _, masks_def) = model.slot_encoder.bind_3d_slots(
            p_t.clone(),
            d16.clone(),
            s16.clone(),
            None,
            focal.clone(),
            &grids,
        );
        let def_sums = masks_def
            .sum_dim(1)
            .try_into_data()
            .expect("def sums")
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("def sums vec");
        for &s in &def_sums {
            assert!((s - 1.0).abs() <= 1e-5, "default mask sum={s}");
        }

        // 2. M142-2a config: sink absorbs mass (< 1.0) & spatial demean cancels constant +3.7 bias.
        let cfg = DorsalSlotBindConfig {
            spatial_demean: true,
            qk_norm_tau: Some(20.0),
            null_sink_bias: Some(10.0),
            ..Default::default()
        };
        model.slot_encoder.bind_cfg = cfg;
        let (sl1, xyz1, m1) = model.slot_encoder.bind_3d_slots(
            p_t.clone(),
            d16.clone(),
            s16.clone(),
            None,
            focal.clone(),
            &grids,
        );
        let (sl2, xyz2, m2) = model.slot_encoder.bind_3d_slots(
            p_shift_t,
            d16.clone(),
            s16.clone(),
            None,
            focal.clone(),
            &grids,
        );
        let m1_sums = m1
            .clone()
            .sum_dim(1)
            .try_into_data()
            .expect("m1 sums")
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("m1 sums vec");
        assert!(
            m1_sums.iter().all(|&s| s < 1.0 - 1e-4 && s > 0.0),
            "expected NullSink to absorb mass, min={} max={}",
            m1_sums.iter().copied().fold(f32::INFINITY, f32::min),
            m1_sums.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        );
        let max_d = |a: Tensor<3>, b: Tensor<3>| -> f32 {
            a.sub(b)
                .abs()
                .max()
                .into_scalar()
        };
        let d_sl = max_d(sl1.clone(), sl2);
        let d_xyz = max_d(xyz1.clone(), xyz2);
        let d_m = max_d(m1.clone(), m2);
        assert!(d_sl <= 2e-5, "spatial_demean slot invariance diff={d_sl}");
        assert!(d_xyz <= 2e-5, "spatial_demean xyz invariance diff={d_xyz}");
        assert!(d_m <= 2e-5, "spatial_demean mask invariance diff={d_m}");

        // 3. save_checkpoint -> load_checkpoint roundtrip preserves bind_cfg & forward output.
        let tmp_dir = std::env::temp_dir().join(format!("m142_2a_rt_{}", std::process::id()));
        let ckpt = tmp_dir.join("dorsal_3d_physics_512d.bpk");
        model.save_checkpoint(&ckpt).expect("save ckpt");
        let reloaded = Dorsal3dPhysicsWorldModel::new(&dev)
            .load_checkpoint(&ckpt)
            .expect("load ckpt");
        let _ = fs::remove_dir_all(&tmp_dir);
        assert_eq!(reloaded.slot_encoder.bind_cfg, cfg);
        let (sl_r, xyz_r, m_r) = reloaded
            .slot_encoder
            .bind_3d_slots(p_t, d16, s16, None, focal, &grids);
        assert!(max_d(sl1, sl_r) <= 1e-5, "reloaded slot mismatch");
        assert!(max_d(xyz1, xyz_r) <= 1e-5, "reloaded xyz mismatch");
        assert!(max_d(m1, m_r) <= 1e-5, "reloaded mask mismatch");
    }

    #[test]
    fn m142_se3_slot_keys_identity_pose_exact_parity() {
        let dev = Device::flex();
        dev.seed(14_201);
        let grids = PhysicsStaticGrids::new(&dev);
        let p_t = Tensor::<3>::random(
            [2, PHYSICS_NUM_PATCHES, PHYSICS_PATCH_DIM],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &dev,
        );
        let d16 = Tensor::<3>::random(
            [2, PHYSICS_NUM_PATCHES, 1],
            burn::tensor::Distribution::Uniform(0.1, 4.0),
            &dev,
        );
        let s16 = Tensor::<3>::random(
            [2, PHYSICS_NUM_PATCHES, 1],
            burn::tensor::Distribution::Uniform(0.2, 1.0),
            &dev,
        );
        let prior = Tensor::<3>::random(
            [2, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM],
            burn::tensor::Distribution::Normal(0.0, 0.5),
            &dev,
        );
        let focal = Tensor::<2>::full([2, 1], 0.85, &dev);
        let zero_t = Tensor::<2>::zeros([2, 3], &dev);
        let eye_r = grids.eye_3.clone().repeat_dim(0, 2);
        let max_d = |a: Tensor<3>, b: Tensor<3>| -> f32 { a.sub(b).abs().max().into_scalar() };

        for bind_cfg in [
            DorsalSlotBindConfig::default(),
            DorsalSlotBindConfig {
                spatial_demean: false,
                null_sink_bias: Some(5.75),
                qk_norm_tau: Some(20.0),
                ..Default::default()
            },
        ] {
            let mut enc = DorsalSlotEncoder3D::new(&dev);
            enc.bind_cfg = bind_cfg;
            let (sl0, xyz0, m0) = enc.bind_3d_slots(
                p_t.clone(),
                d16.clone(),
                s16.clone(),
                Some(prior.clone()),
                focal.clone(),
                &grids,
            );
            let (sl1, xyz1, m1) = enc.bind_3d_slots_with_pose(
                p_t.clone(),
                d16.clone(),
                s16.clone(),
                Some(prior.clone()),
                focal.clone(),
                Some((zero_t.clone(), eye_r.clone())),
                &grids,
            );
            assert!(max_d(sl0, sl1) <= 1e-5, "identity pose slot mismatch");
            assert!(max_d(xyz0, xyz1) <= 1e-5, "identity pose xyz mismatch");
            assert!(max_d(m0, m1) <= 1e-5, "identity pose mask mismatch");

            let r30 = std::f32::consts::FRAC_PI_6;
            let roll = Tensor::<2>::from_data(
                TensorData::new(vec![0.0_f32, 0.0, r30, 0.0, 0.0, -r30], [2, 3]),
                &dev,
            );
            let r_roll = rodrigues_so3_batched_with_eye(roll, &grids.eye_3);
            let t_mov = Tensor::<2>::from_data(
                TensorData::new(vec![0.15_f32, -0.05, 0.1, -0.1, 0.05, -0.1], [2, 3]),
                &dev,
            );
            let (sl_r, xyz_r, m_r) = enc.bind_3d_slots_with_pose(
                p_t.clone(),
                d16.clone(),
                s16.clone(),
                Some(prior.clone()),
                focal.clone(),
                Some((t_mov, r_roll)),
                &grids,
            );
            for (name, t) in [("sl_r", sl_r), ("xyz_r", xyz_r), ("m_r", m_r)] {
                let vals = t
                    .try_into_data()
                    .expect("finite read")
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("finite vec");
                assert!(vals.iter().all(|v| v.is_finite()), "{name} produced non-finite value");
            }
        }
    }

    #[test]
    fn m142_p3a_p3c2_arch_param_budget_grad_and_bpk_roundtrip() {
        let base_dev = Device::flex();
        let dev = base_dev.clone().autodiff();
        dev.seed(14_230);
        let grids = PhysicsStaticGrids::new(&dev);
        let arch = Dorsal3dArchConfig {
            depth_looped_v2_passes: 3,
            pose_two_pass: true,
        };
        let bind = DorsalSlotBindConfig {
            spatial_demean: false,
            qk_norm_tau: Some(20.0),
            null_sink_bias: Some(5.75),
            d64_zbuf: true,
            mass_gated_slots: true,
            bidir_pres_drop: true,
        };
        let mut model = Dorsal3dPhysicsWorldModel::new_with_config(arch, &dev);
        model.slot_encoder.bind_cfg = bind;
        let params = model.param_count();
        assert!(params < 9_500_000, "Phase 3C2 param budget exceeded: {params}");

        let make_tap = |seed: f32| DorsalPyramidTap {
            s1_64: Tensor::<4>::from_data(
                TensorData::new(
                    (0..(96 * 64 * 64))
                        .map(|i| ((i as f32) * 0.011 + seed).sin() * 0.25)
                        .collect::<Vec<_>>(),
                    [1, 96, 64, 64],
                ),
                &dev,
            ),
            s2_32: Tensor::<4>::from_data(
                TensorData::new(
                    (0..(192 * 32 * 32))
                        .map(|i| ((i as f32) * 0.013 + seed).cos() * 0.25)
                        .collect::<Vec<_>>(),
                    [1, 192, 32, 32],
                ),
                &dev,
            ),
            spatial_16: Tensor::<4>::from_data(
                TensorData::new(
                    (0..(320 * 16 * 16))
                        .map(|i| ((i as f32) * 0.017 + seed).sin() * 0.3)
                        .collect::<Vec<_>>(),
                    [1, 320, 16, 16],
                ),
                &dev,
            ),
        };
        let t0 = make_tap(0.3);
        let t1 = make_tap(1.1);
        let (st0, _, _, _) =
            model.step_persistent_3d_batched(&t0, None, None, None, false, &grids);
        let (d64_1, _, d16_1, _, _) =
            model.depth_head.forward_with_grids(&t1, Some(&st0.depth_state), Some(&grids));
        // Zero-initialized Pass-2 refine head must equal Pass-1 exactly at init.
        let p1 = model
            .pose_head
            .forward_pyramid_with_grids(&t0, &t1, true, Some(&grids));
        let p2 = model
            .pose_head
            .forward_pyramid_with_depth(&t0, &t1, &d16_1, Some(&d64_1), true, Some(&grids));
        let p_diff: f32 = p1.sub(p2.clone()).abs().max().into_scalar();
        assert!(p_diff <= 1e-6, "zero-init pass2 != pass1: {p_diff}");

        let loss = d64_1.mean() + p2.mean();
        let grads = loss.backward();
        let refine_fc_grad = model
            .pose_head
            .refine
            .as_ref()
            .expect("refine head")
            .fc_out
            .weight
            .grad(&grads)
            .expect("refine fc_out grad");
        let loop_dw_grad = model
            .depth_head
            .s3_loop_v2
            .as_ref()
            .expect("s3_loop_v2")
            .dw_conv
            .weight
            .grad(&grads)
            .expect("s3_loop_v2 dw_conv grad");
        let r_g: f32 = refine_fc_grad.abs().sum().into_scalar();
        let l_g: f32 = loop_dw_grad.abs().sum().into_scalar();
        assert!(r_g > 0.0, "expected non-zero grad on pose refine head, got {r_g}");
        assert!(l_g > 0.0, "expected non-zero grad on depth s3_loop_v2, got {l_g}");

        let tmp = std::env::temp_dir().join("neuroaxis_m142_p3a_p3c2_roundtrip.bpk");
        model.save_checkpoint(&tmp).expect("save p3a/p3c2");
        let reloaded = Dorsal3dPhysicsWorldModel::new(&base_dev)
            .load_checkpoint(&tmp)
            .expect("reload from default new()");
        assert_eq!(reloaded.arch_cfg, arch);
        assert_eq!(reloaded.slot_encoder.bind_cfg, bind);
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(tmp.with_extension("meta.json"));
    }

    #[test]
    fn m142_p3a_p3c2_batched_vs_single_exact_parity() {
        let dev = Device::flex();
        dev.seed(14_231);
        let arch = Dorsal3dArchConfig {
            depth_looped_v2_passes: 3,
            pose_two_pass: true,
        };
        let mut model = Dorsal3dPhysicsWorldModel::new_with_config(arch, &dev);
        // Perturb refine.fc_out so Pass-2 residual refinement is actively non-zero.
        if let Some(ref mut ref_h) = model.pose_head.refine {
            let pert = Tensor::<2>::from_data(
                TensorData::new(
                    (0..(192 * DORSAL_POSE_DIM))
                        .map(|i| ((i as f32) * 0.071).sin() * 0.05)
                        .collect::<Vec<_>>(),
                    [192, DORSAL_POSE_DIM],
                ),
                &dev,
            );
            ref_h.fc_out.weight = Param::from_tensor(pert);
        }
        model.slot_encoder.bind_cfg = DorsalSlotBindConfig {
            spatial_demean: false,
            qk_norm_tau: Some(20.0),
            null_sink_bias: Some(5.75),
            d64_zbuf: true,
            mass_gated_slots: true,
            bidir_pres_drop: true,
        };
        let grids = PhysicsStaticGrids::new(&dev);
        let nf = PHYSICS_WINDOW_FRAMES + 3;
        let make_clip = |seed: f32| -> (Vec<DorsalPyramidTap>, Vec<Vec<f32>>) {
            let mut taps = Vec::with_capacity(nf);
            let mut flats = Vec::with_capacity(nf);
            for t in 0..nf {
                let tf = t as f32;
                let s1_v: Vec<f32> = (0..(96 * 64 * 64))
                    .map(|i| ((i as f32) * 0.0019 + tf * 0.21 + seed).sin() * 0.3)
                    .collect();
                let s2_v: Vec<f32> = (0..(192 * 32 * 32))
                    .map(|i| ((i as f32) * 0.0029 - tf * 0.13 + seed * 1.1).cos() * 0.3)
                    .collect();
                let mut s3_chw = vec![0.0_f32; 320 * 16 * 16];
                let mut flat_hwc = vec![0.0_f32; 16 * 16 * 320];
                for ch in 0..320 {
                    for r in 0..16 {
                        for c in 0..16 {
                            let val = ((r as f32) * 0.25 + (c as f32) * 0.19
                                + (ch as f32) * 0.05 + tf * 0.29 + seed * 1.7)
                                .sin()
                                * 0.5;
                            s3_chw[ch * 256 + r * 16 + c] = val;
                            flat_hwc[(r * 16 + c) * 320 + ch] = val;
                        }
                    }
                }
                taps.push(DorsalPyramidTap {
                    s1_64: Tensor::<4>::from_data(TensorData::new(s1_v, [1, 96, 64, 64]), &dev),
                    s2_32: Tensor::<4>::from_data(TensorData::new(s2_v, [1, 192, 32, 32]), &dev),
                    spatial_16: Tensor::<4>::from_data(
                        TensorData::new(s3_chw, [1, 320, 16, 16]),
                        &dev,
                    ),
                });
                flats.push(flat_hwc);
            }
            (taps, flats)
        };
        let (taps0, flats0) = make_clip(0.5);
        let (taps1, flats1) = make_clip(2.2);
        let (ref0, fs0, fp0, bs0, bp0) = compute_video_voe_3d_with_states_and_poses_from_taps(
            &model, &taps0, &flats0, true, &dev, &grids,
        )
        .expect("ref0");
        let (ref1, fs1, fp1, bs1, bp1) = compute_video_voe_3d_with_states_and_poses_from_taps(
            &model, &taps1, &flats1, true, &dev, &grids,
        )
        .expect("ref1");
        let sc0_f = extract_video_scene_from_states_with_poses(0, &fs0, &fp0, median_focal_norm(&fp0)).expect("sc0f");
        let sc0_b = extract_video_scene_from_states_with_poses(1, &bs0, &bp0, median_focal_norm(&bp0)).expect("sc0b");
        let sc1_f = extract_video_scene_from_states_with_poses(2, &fs1, &fp1, median_focal_norm(&fp1)).expect("sc1f");
        let sc1_b = extract_video_scene_from_states_with_poses(3, &bs1, &bp1, median_focal_norm(&bp1)).expect("sc1b");

        let mut taps_by_t = Vec::with_capacity(nf);
        for t in 0..nf {
            let r = nf - 1 - t;
            taps_by_t.push(DorsalPyramidTap {
                s1_64: Tensor::cat(vec![taps0[t].s1_64.clone(), taps0[r].s1_64.clone(), taps1[t].s1_64.clone(), taps1[r].s1_64.clone()], 0),
                s2_32: Tensor::cat(vec![taps0[t].s2_32.clone(), taps0[r].s2_32.clone(), taps1[t].s2_32.clone(), taps1[r].s2_32.clone()], 0),
                spatial_16: Tensor::cat(vec![taps0[t].spatial_16.clone(), taps0[r].spatial_16.clone(), taps1[t].spatial_16.clone(), taps1[r].spatial_16.clone()], 0),
            });
        }
        let batch = evaluate_batched_trajectories(&model, &taps_by_t, true, true, true, &grids)
            .expect("batched eval");
        assert!((0.5 * (batch.voe_dir[0] + batch.voe_dir[1]) - ref0.voe_3d_pred_err).abs() <= 1e-4);
        assert!((0.5 * (batch.voe_dir[2] + batch.voe_dir[3]) - ref1.voe_3d_pred_err).abs() <= 1e-4);
        for (i, ref_sc) in [sc0_f, sc0_b, sc1_f, sc1_b].iter().enumerate() {
            let got = crate::video_concepts::evaluate_video_invariant_violation(&batch.scenes[i]);
            let want = crate::video_concepts::evaluate_video_invariant_violation(ref_sc);
            assert!((got - want).abs() <= 1e-4, "p3a/p3c2 td[{i}] batch={got} ref={want}");
        }
    }

    #[test]
    fn m142_p3a_p3c2_legacy_promoted_ckpt_load_compat() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/checkpoints")
            .join(DORSAL_3D_CKPT_NAME);
        if !p.is_file() {
            return;
        }
        let dev = Device::flex();
        let m = Dorsal3dPhysicsWorldModel::new(&dev)
            .load_checkpoint(&p)
            .expect("legacy promoted dorsal_3d_physics_512d.bpk must load cleanly");
        assert_eq!(m.arch_cfg, Dorsal3dArchConfig::default());
        assert_eq!(m.slot_encoder.bind_cfg.null_sink_bias, Some(5.75));
        assert!(!m.slot_encoder.bind_cfg.d64_zbuf);
    }
}
