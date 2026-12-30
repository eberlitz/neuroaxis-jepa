//! Compact pure-Rust `M36D` v1 binary shard reader & `SE(3)` relative-pose helpers (`M136-3`).

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::ImageFormat;
use serde::{Deserialize, Serialize};

use crate::camera::mat3_mul;
use crate::model::WorkspaceError;

pub const M36D_MAGIC: &[u8; 4] = b"M36D";
pub const M36D_VERSION: u16 = 1;
pub const M36D_FLAG_HAS_DEPTH_GT: u16 = 1 << 0;
pub const M36D_FLAG_HAS_POSE_GT: u16 = 1 << 1;
/// Set when `inv_depth` comes from a permissive relative-depth teacher (e.g. `Apache-2.0`
/// `Depth-Anything-V2-Small`): train with scale-and-shift-invariant loss ONLY, never metric `log_l1`.
pub const M36D_FLAG_SYNTH_DISTILLABLE_DEPTH: u16 = 1 << 2;

#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        let e32 = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | e32 | (mant << 13))
    }
}

#[derive(Debug, Clone)]
pub struct LoadedM36dFrame {
    pub rgb_u8: Vec<u8>,
    pub rgb_hw: usize,
    pub inv_depth: Option<Vec<f32>>,
    pub depth_hw: usize,
    /// `[R_c2w_row_major (9), pos_c2w (3), focal_norm (1)]`.
    pub pose_gt: Option<[f32; 13]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M36dHeaderMeta {
    pub flags: u16,
    pub num_frames: u16,
    pub rgb_hw: u16,
    pub depth_hw: u16,
    pub source_kind: u16,
    pub parallax_score: f32,
    pub occlusion_score: f32,
}

#[derive(Debug, Clone)]
pub struct LoadedM36dClip {
    pub meta: M36dHeaderMeta,
    pub frames: Vec<LoadedM36dFrame>,
}

impl LoadedM36dClip {
    pub fn load_file(path: &Path) -> Result<Self, WorkspaceError> {
        let bytes = fs::read(path)
            .map_err(|e| WorkspaceError::Store(format!("read M36D {}: {e}", path.display())))?;
        Self::decode_bytes_opts(&bytes, true)
    }

    /// Loads only RGB frames from an `.m36d` shard, skipping unused `f16` depth & pose decoding.
    pub fn load_file_rgb_only(path: &Path) -> Result<Self, WorkspaceError> {
        let bytes = fs::read(path)
            .map_err(|e| WorkspaceError::Store(format!("read M36D {}: {e}", path.display())))?;
        Self::decode_bytes_opts(&bytes, false)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, WorkspaceError> {
        Self::decode_bytes_opts(bytes, true)
    }

    fn decode_bytes_opts(bytes: &[u8], load_aux: bool) -> Result<Self, WorkspaceError> {
        if bytes.len() < 32 || &bytes[0..4] != M36D_MAGIC {
            return Err(WorkspaceError::Store("invalid M36D magic/header".to_string()));
        }
        let u16_at = |o: usize| -> Result<u16, WorkspaceError> {
            let s: [u8; 2] = bytes[o..o + 2]
                .try_into()
                .map_err(|_| WorkspaceError::Store("truncated M36D u16".to_string()))?;
            Ok(u16::from_le_bytes(s))
        };
        let f32_at = |o: usize| -> Result<f32, WorkspaceError> {
            let s: [u8; 4] = bytes[o..o + 4]
                .try_into()
                .map_err(|_| WorkspaceError::Store("truncated M36D f32".to_string()))?;
            Ok(f32::from_le_bytes(s))
        };
        let ver = u16_at(4)?;
        if ver != M36D_VERSION {
            return Err(WorkspaceError::Store(format!("unsupported M36D version {ver}")));
        }
        let flags = u16_at(6)?;
        let num_frames = u16_at(8)?;
        let rgb_hw = u16_at(10)?;
        let depth_hw = u16_at(12)?;
        let source_kind = u16_at(14)?;
        let parallax_score = f32_at(16)?;
        let occlusion_score = f32_at(20)?;
        let has_depth = (flags & M36D_FLAG_HAS_DEPTH_GT) != 0;
        let has_pose = (flags & M36D_FLAG_HAS_POSE_GT) != 0;
        let dpx = (depth_hw as usize) * (depth_hw as usize);

        let mut pos = 32usize;
        let mut frames = Vec::with_capacity(num_frames as usize);
        for _ in 0..num_frames {
            if pos + 4 > bytes.len() {
                return Err(WorkspaceError::Store("truncated M36D jpeg len".to_string()));
            }
            let jlen = u32::from_le_bytes(
                bytes[pos..pos + 4]
                    .try_into()
                    .map_err(|_| WorkspaceError::Store("truncated jpeg len".to_string()))?,
            ) as usize;
            pos += 4;
            if pos + jlen > bytes.len() {
                return Err(WorkspaceError::Store("truncated M36D jpeg payload".to_string()));
            }
            let img = image::load_from_memory_with_format(
                &bytes[pos..pos + jlen],
                ImageFormat::Jpeg,
            )
            .map_err(|e| WorkspaceError::Store(format!("M36D JPEG decode: {e}")))?
            .into_rgb8();
            pos += jlen;
            let inv_depth = if has_depth {
                if pos + dpx * 2 > bytes.len() {
                    return Err(WorkspaceError::Store("truncated M36D depth".to_string()));
                }
                let out_d = if load_aux {
                    let mut dv = Vec::with_capacity(dpx);
                    for i in 0..dpx {
                        let h = u16::from_le_bytes([bytes[pos + i * 2], bytes[pos + i * 2 + 1]]);
                        let val = f16_bits_to_f32(h);
                        dv.push(if val.is_finite() { val.clamp(1e-3, 20.0) } else { 0.1 });
                    }
                    Some(dv)
                } else {
                    None
                };
                pos += dpx * 2;
                out_d
            } else {
                None
            };
            let pose_gt = if has_pose {
                if pos + 52 > bytes.len() {
                    return Err(WorkspaceError::Store("truncated M36D pose".to_string()));
                }
                let out_p = if load_aux {
                    let mut p = [0.0f32; 13];
                    for (i, slot) in p.iter_mut().enumerate() {
                        let o = pos + i * 4;
                        let v = f32::from_le_bytes([
                            bytes[o],
                            bytes[o + 1],
                            bytes[o + 2],
                            bytes[o + 3],
                        ]);
                        *slot = if v.is_finite() { v } else { 0.0 };
                    }
                    Some(p)
                } else {
                    None
                };
                pos += 52;
                out_p
            } else {
                None
            };
            frames.push(LoadedM36dFrame {
                rgb_u8: img.into_raw(),
                rgb_hw: rgb_hw as usize,
                inv_depth,
                depth_hw: depth_hw as usize,
                pose_gt,
            });
        }
        let _ = Cursor::new(Vec::<u8>::new());
        Ok(Self {
            meta: M36dHeaderMeta {
                flags,
                num_frames,
                rgb_hw,
                depth_hw,
                source_kind,
                parallax_score,
                occlusion_score,
            },
            frames,
        })
    }
}

/// Lists all `.m36d` shard files deterministically sorted under `dir`.
pub fn list_m36d_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) == Some("m36d") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Converts raw `rgb_u8` (`H×W×3` interleaved) to CHW `f32` normalized by caller `(mean, std)`.
pub fn rgb_u8_to_chw_norm_with(
    rgb: &[u8],
    hw: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let inv = 1.0_f32 / 255.0;
    let mut lut_r = [0.0_f32; 256];
    let mut lut_g = [0.0_f32; 256];
    let mut lut_b = [0.0_f32; 256];
    for v in 0..256usize {
        let vf = v as f32 * inv;
        lut_r[v] = (vf - mean[0]) / std[0];
        lut_g[v] = (vf - mean[1]) / std[1];
        lut_b[v] = (vf - mean[2]) / std[2];
    }
    let plane = hw * hw;
    let mut out = vec![0.0_f32; 3 * plane];
    let (r_dst, gb_dst) = out.split_at_mut(plane);
    let (g_dst, b_dst) = gb_dst.split_at_mut(plane);
    for (i, px) in rgb.as_chunks::<3>().0.iter().take(plane).enumerate() {
        r_dst[i] = lut_r[px[0] as usize];
        g_dst[i] = lut_g[px[1] as usize];
        b_dst[i] = lut_b[px[2] as usize];
    }
    out
}

/// Converts raw `rgb_u8` (`H×W×3` interleaved) to ImageNet-normalized CHW `f32`.
pub fn rgb_u8_to_chw_norm(rgb: &[u8], hw: usize) -> Vec<f32> {
    rgb_u8_to_chw_norm_with(rgb, hw, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
}

/// Bilinearly rotates an interleaved `H×W×3` RGB frame by `angle_rad` around center,
/// reflecting out-of-bounds coordinates back into the image so rotated corners contain zero
/// artificial black triangles.
pub fn rotate_rgb_u8_bilinear(rgb: &[u8], hw: usize, angle_rad: f32) -> Vec<u8> {
    let mut out = vec![0u8; hw * hw * 3];
    let c = (hw as f32 - 1.0) * 0.5;
    let max_coord = (hw as f32 - 1.0).max(0.0);
    let reflect = |mut v: f32| -> f32 {
        if max_coord <= 0.0 {
            return 0.0;
        }
        let period = 2.0 * max_coord;
        v = v.rem_euclid(period);
        if v > max_coord { period - v } else { v }
    };
    let (sa, ca) = angle_rad.sin_cos();
    for r in 0..hw {
        let dy = r as f32 - c;
        for col in 0..hw {
            let dx = col as f32 - c;
            let sx = reflect(ca * dx + sa * dy + c);
            let sy = reflect(-sa * dx + ca * dy + c);
            let dst = (r * hw + col) * 3;
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(hw - 1);
            let y1 = (y0 + 1).min(hw - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w01 = fx * (1.0 - fy);
            let w10 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            for ch in 0..3 {
                let v = rgb[(y0 * hw + x0) * 3 + ch] as f32 * w00
                    + rgb[(y0 * hw + x1) * 3 + ch] as f32 * w01
                    + rgb[(y1 * hw + x0) * 3 + ch] as f32 * w10
                    + rgb[(y1 * hw + x1) * 3 + ch] as f32 * w11;
                out[dst + ch] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Bilinearly rotates a single-channel `H×W` float map (e.g. inverse depth) by `angle_rad`,
/// reflecting out-of-bounds pixels smoothly while keeping `valid_mask = 0.0` for reflected pixels.
pub fn rotate_f32_bilinear_with_mask(src: &[f32], hw: usize, angle_rad: f32) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.1_f32; hw * hw];
    let mut mask = vec![0.0_f32; hw * hw];
    let c = (hw as f32 - 1.0) * 0.5;
    let max_coord = (hw as f32 - 1.0).max(0.0);
    let reflect = |mut v: f32| -> f32 {
        if max_coord <= 0.0 {
            return 0.0;
        }
        let period = 2.0 * max_coord;
        v = v.rem_euclid(period);
        if v > max_coord { period - v } else { v }
    };
    let (sa, ca) = angle_rad.sin_cos();
    for r in 0..hw {
        let dy = r as f32 - c;
        for col in 0..hw {
            let dx = col as f32 - c;
            let raw_sx = ca * dx + sa * dy + c;
            let raw_sy = -sa * dx + ca * dy + c;
            let in_bounds = raw_sx >= 0.0 && raw_sx <= max_coord && raw_sy >= 0.0 && raw_sy <= max_coord;
            let sx = reflect(raw_sx);
            let sy = reflect(raw_sy);
            let dst = r * hw + col;
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(hw - 1);
            let y1 = (y0 + 1).min(hw - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w01 = fx * (1.0 - fy);
            let w10 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            out[dst] = src[y0 * hw + x0] * w00
                + src[y0 * hw + x1] * w01
                + src[y1 * hw + x0] * w10
                + src[y1 * hw + x1] * w11;
            mask[dst] = if in_bounds { 1.0 } else { 0.0 };
        }
    }
    (out, mask)
}

/// Converts consecutive `pose_gt` (`[R_c2w (9), p_c2w (3), focal_norm (1)]`) into the exact
/// relative `t-1 -> t` camera transform `(tx, ty, tz, rx, ry, rz, focal_norm)` in camera
/// coordinates matching [`crate::dorsal_3d::pinhole_warp_3d_batched`]:
/// `P_src = R_rel * P_tgt + t_rel` where `R_rel = R_prev^T * R_cur`,
/// `t_rel = R_prev^T * (p_cur - p_prev)`.
pub fn relative_pose_t2s_from_c2w(prev: &[f32; 13], cur: &[f32; 13]) -> [f32; 7] {
    let rp = [
        [prev[0], prev[1], prev[2]],
        [prev[3], prev[4], prev[5]],
        [prev[6], prev[7], prev[8]],
    ];
    let rc = [
        [cur[0], cur[1], cur[2]],
        [cur[3], cur[4], cur[5]],
        [cur[6], cur[7], cur[8]],
    ];
    let rp_t = [
        [rp[0][0], rp[1][0], rp[2][0]],
        [rp[0][1], rp[1][1], rp[2][1]],
        [rp[0][2], rp[1][2], rp[2][2]],
    ];
    let r_rel = mat3_mul(&rp_t, &rc);
    let dp = [cur[9] - prev[9], cur[10] - prev[10], cur[11] - prev[11]];
    let tx = rp_t[0][0] * dp[0] + rp_t[0][1] * dp[1] + rp_t[0][2] * dp[2];
    let ty = rp_t[1][0] * dp[0] + rp_t[1][1] * dp[1] + rp_t[1][2] * dp[2];
    let tz = rp_t[2][0] * dp[0] + rp_t[2][1] * dp[1] + rp_t[2][2] * dp[2];

    // Log map SO(3) -> axis-angle omega.
    let trace = r_rel[0][0] + r_rel[1][1] + r_rel[2][2];
    let cos_t = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = cos_t.acos();
    let (rx, ry, rz) = if theta < 1e-5 {
        (
            0.5 * (r_rel[2][1] - r_rel[1][2]),
            0.5 * (r_rel[0][2] - r_rel[2][0]),
            0.5 * (r_rel[1][0] - r_rel[0][1]),
        )
    } else {
        let s = theta / (2.0 * theta.sin().max(1e-6));
        (
            s * (r_rel[2][1] - r_rel[1][2]),
            s * (r_rel[0][2] - r_rel[2][0]),
            s * (r_rel[1][0] - r_rel[0][1]),
        )
    };
    let focal = cur[12].clamp(0.35, 2.5);
    [
        tx.clamp(-2.0, 2.0),
        ty.clamp(-2.0, 2.0),
        tz.clamp(-2.0, 2.0),
        rx.clamp(-1.5, 1.5),
        ry.clamp(-1.5, 1.5),
        rz.clamp(-1.5, 1.5),
        focal,
    ]
}

/// Conjugates a relative `SE(3)` pose delta `(tx, ty, tz, rx, ry, rz, focal_norm)` by the
/// in-plane camera roll applied by [`rotate_rgb_u8_bilinear`] (`(x', y') = R_z(roll_rad) * (x, y)`),
/// keeping pose GT exact under continuous `±45°` roll augmentation (`M139-1`).
pub fn rotate_relative_pose_inplane(pose: [f32; 7], roll_rad: f32) -> [f32; 7] {
    if roll_rad.abs() <= 1e-6 {
        return pose;
    }
    let (sa, ca) = roll_rad.sin_cos();
    [
        ca * pose[0] - sa * pose[1],
        sa * pose[0] + ca * pose[1],
        pose[2],
        ca * pose[3] - sa * pose[4],
        sa * pose[3] + ca * pose[4],
        pose[5],
        pose[6],
    ]
}

/// Computes angular error in degrees between two SO(3) rotation vectors `a` and `b`.
pub fn rotation_vec_error_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{mat3_vec, rodrigues_so3};

    #[test]
    fn m136_3_relative_pose_sign_convention_roundtrip() {
        let r_prev = rodrigues_so3([0.05, -0.10, 0.25]);
        let r_delta = rodrigues_so3([-0.03, 0.08, -0.15]);
        let r_cur = mat3_mul(&r_prev, &r_delta);
        let p_prev = [1.0_f32, 0.5, -0.2];
        let p_cur = [1.2_f32, 0.4, 0.1];
        let prev = [
            r_prev[0][0], r_prev[0][1], r_prev[0][2],
            r_prev[1][0], r_prev[1][1], r_prev[1][2],
            r_prev[2][0], r_prev[2][1], r_prev[2][2],
            p_prev[0], p_prev[1], p_prev[2], 0.85,
        ];
        let cur = [
            r_cur[0][0], r_cur[0][1], r_cur[0][2],
            r_cur[1][0], r_cur[1][1], r_cur[1][2],
            r_cur[2][0], r_cur[2][1], r_cur[2][2],
            p_cur[0], p_cur[1], p_cur[2], 0.85,
        ];
        let rel = relative_pose_t2s_from_c2w(&prev, &cur);
        let err_deg = rotation_vec_error_deg([rel[3], rel[4], rel[5]], [-0.03, 0.08, -0.15]);
        assert!(err_deg < 0.05, "expected <0.05 deg, got {err_deg}");
    }

    #[test]
    fn m139_1_roll_covariant_pose_conjugation_exact() {
        let rel = [0.12_f32, -0.07, 0.25, 0.04, -0.09, 0.02, 0.90];
        let roll = 0.65_f32;
        let rz = rodrigues_so3([0.0, 0.0, roll]);
        let rel_rot = rotate_relative_pose_inplane(rel, roll);
        let p_cur = [0.3_f32, -0.2, 2.5];
        let p_cur_rot = mat3_vec(&rz, p_cur);
        let r_rel = rodrigues_so3([rel[3], rel[4], rel[5]]);
        let p_prev = mat3_vec(&r_rel, p_cur);
        let p_prev = [p_prev[0] + rel[0], p_prev[1] + rel[1], p_prev[2] + rel[2]];
        let p_prev_expected = mat3_vec(&rz, p_prev);
        let r_rel_rot = rodrigues_so3([rel_rot[3], rel_rot[4], rel_rot[5]]);
        let p_prev_got = mat3_vec(&r_rel_rot, p_cur_rot);
        let p_prev_got = [
            p_prev_got[0] + rel_rot[0],
            p_prev_got[1] + rel_rot[1],
            p_prev_got[2] + rel_rot[2],
        ];
        for k in 0..3 {
            assert!(
                (p_prev_got[k] - p_prev_expected[k]).abs() < 1e-4,
                "axis {k}: got {} expected {}",
                p_prev_got[k],
                p_prev_expected[k]
            );
        }
    }
}
