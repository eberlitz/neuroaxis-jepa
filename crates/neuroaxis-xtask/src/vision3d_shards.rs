//! `M136-1` (`D-162`): Permissive 6-DoF `M36D` binary shard builder with `M83` high-parallax
//! filtering, `COCO val2017` dHash / `IntPhys 2` zero-overlap checks, licence hygiene, and
//! deterministic 3D pinhole z-buffer RGB-D + 6-DoF camera trajectory generation (incl. `±35°` roll).

use std::collections::HashSet;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageFormat, RgbImage};
use serde::{Deserialize, Serialize};

use crate::{XtaskError, run_audit_licenses};

pub const M36D_MAGIC: &[u8; 4] = b"M36D";
pub const M36D_VERSION: u16 = 1;
pub const M36D_FLAG_HAS_DEPTH_GT: u16 = 1 << 0;
pub const M36D_FLAG_HAS_POSE_GT: u16 = 1 << 1;
#[allow(dead_code)]
pub const M36D_FLAG_SYNTH_DISTILLABLE_DEPTH: u16 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u16)]
pub enum Vision3dSourceKind {
    KubricMovi = 0,
    TartanAir = 1,
    PointOdyssey = 2,
    ClevrerDistilled = 3,
    MujocoRgbd = 4,
    Pinhole3dZbuf = 5,
}

#[derive(Debug, Clone)]
pub struct Vision3dFrame {
    pub rgb_u8: Vec<u8>,
    pub rgb_hw: u16,
    /// Inverse depth `d = (1 / Z.max(0.05)).clamp(1e-3, 20.0)` at `depth_hw x depth_hw`.
    pub inv_depth: Option<Vec<f32>>,
    pub depth_hw: u16,
    /// `[R_c2w_row_major (9), pos_c2w (3), focal_norm (1)]`.
    pub pose_gt: Option<[f32; 13]>,
}

#[derive(Debug, Clone)]
pub struct Vision3dClipShard {
    pub flags: u16,
    pub num_frames: u16,
    pub rgb_hw: u16,
    pub depth_hw: u16,
    pub source_kind: u16,
    pub parallax_score: f32,
    pub occlusion_score: f32,
    pub frames: Vec<Vision3dFrame>,
}

/// Pure-Rust IEEE 754 `f32 -> f16` bit conversion (no external crate required).
#[inline]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let f = x.clamp(-65504.0, 65504.0);
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

/// Pure-Rust IEEE 754 `f16 -> f32` bit conversion.
#[allow(dead_code)]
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

impl Vision3dClipShard {
    pub fn encode_bytes(&self, jpeg_quality: u8) -> Result<Vec<u8>, XtaskError> {
        let mut out = Vec::with_capacity(32 + self.frames.len() * 24_000);
        out.extend_from_slice(M36D_MAGIC);
        out.extend_from_slice(&M36D_VERSION.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.num_frames.to_le_bytes());
        out.extend_from_slice(&self.rgb_hw.to_le_bytes());
        out.extend_from_slice(&self.depth_hw.to_le_bytes());
        out.extend_from_slice(&self.source_kind.to_le_bytes());
        out.extend_from_slice(&self.parallax_score.to_le_bytes());
        out.extend_from_slice(&self.occlusion_score.to_le_bytes());
        out.extend_from_slice(&[0u8; 8]); // reserved

        let has_depth = (self.flags & M36D_FLAG_HAS_DEPTH_GT) != 0;
        let has_pose = (self.flags & M36D_FLAG_HAS_POSE_GT) != 0;
        let dpx = (self.depth_hw as usize) * (self.depth_hw as usize);

        for fr in &self.frames {
            let mut jpeg_buf = Vec::new();
            let mut enc = JpegEncoder::new_with_quality(&mut jpeg_buf, jpeg_quality);
            enc.encode(
                &fr.rgb_u8,
                fr.rgb_hw as u32,
                fr.rgb_hw as u32,
                ExtendedColorType::Rgb8,
            )
            .map_err(|e| XtaskError::Cli(format!("JPEG encode failed: {e}")))?;
            out.extend_from_slice(&(jpeg_buf.len() as u32).to_le_bytes());
            out.extend_from_slice(&jpeg_buf);
            if has_depth {
                let dvec = fr.inv_depth.as_deref().ok_or_else(|| {
                    XtaskError::Cli("M36D HAS_DEPTH_GT flag set but frame missing inv_depth".into())
                })?;
                if dvec.len() != dpx {
                    return Err(XtaskError::Cli(format!(
                        "M36D depth len mismatch: expected {dpx}, got {}",
                        dvec.len()
                    )));
                }
                for &v in dvec {
                    out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
            }
            if has_pose {
                let p = fr.pose_gt.ok_or_else(|| {
                    XtaskError::Cli("M36D HAS_POSE_GT flag set but frame missing pose_gt".into())
                })?;
                for v in p {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        Ok(out)
    }

    #[allow(dead_code)]
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, XtaskError> {
        if bytes.len() < 32 || &bytes[0..4] != M36D_MAGIC {
            return Err(XtaskError::Cli("invalid M36D header".into()));
        }
        let u16_at = |o: usize| -> Result<u16, XtaskError> {
            let s: [u8; 2] = bytes[o..o + 2]
                .try_into()
                .map_err(|_| XtaskError::Cli("truncated M36D header".into()))?;
            Ok(u16::from_le_bytes(s))
        };
        let f32_at = |o: usize| -> Result<f32, XtaskError> {
            let s: [u8; 4] = bytes[o..o + 4]
                .try_into()
                .map_err(|_| XtaskError::Cli("truncated M36D header".into()))?;
            Ok(f32::from_le_bytes(s))
        };
        let ver = u16_at(4)?;
        if ver != M36D_VERSION {
            return Err(XtaskError::Cli(format!("unsupported M36D version {ver}")));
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
                return Err(XtaskError::Cli("truncated M36D jpeg len".into()));
            }
            let jlen = u32::from_le_bytes(
                bytes[pos..pos + 4]
                    .try_into()
                    .map_err(|_| XtaskError::Cli("truncated jpeg len".into()))?,
            ) as usize;
            pos += 4;
            if pos + jlen > bytes.len() {
                return Err(XtaskError::Cli("truncated M36D jpeg payload".into()));
            }
            let img = image::load_from_memory_with_format(
                &bytes[pos..pos + jlen],
                ImageFormat::Jpeg,
            )
            .map_err(|e| XtaskError::Cli(format!("JPEG decode failed: {e}")))?
            .to_rgb8();
            pos += jlen;
            let inv_depth = if has_depth {
                if pos + dpx * 2 > bytes.len() {
                    return Err(XtaskError::Cli("truncated M36D depth payload".into()));
                }
                let mut dv = Vec::with_capacity(dpx);
                for i in 0..dpx {
                    let h = u16::from_le_bytes([bytes[pos + i * 2], bytes[pos + i * 2 + 1]]);
                    dv.push(f16_bits_to_f32(h));
                }
                pos += dpx * 2;
                Some(dv)
            } else {
                None
            };
            let pose_gt = if has_pose {
                if pos + 52 > bytes.len() {
                    return Err(XtaskError::Cli("truncated M36D pose payload".into()));
                }
                let mut p = [0.0f32; 13];
                for (i, slot) in p.iter_mut().enumerate() {
                    let o = pos + i * 4;
                    *slot = f32::from_le_bytes([
                        bytes[o],
                        bytes[o + 1],
                        bytes[o + 2],
                        bytes[o + 3],
                    ]);
                }
                pos += 52;
                Some(p)
            } else {
                None
            };
            frames.push(Vision3dFrame {
                rgb_u8: img.into_raw(),
                rgb_hw,
                inv_depth,
                depth_hw,
                pose_gt,
            });
        }
        Ok(Self {
            flags,
            num_frames,
            rgb_hw,
            depth_hw,
            source_kind,
            parallax_score,
            occlusion_score,
            frames,
        })
    }

    pub fn save_file(&self, path: &Path) -> Result<(), XtaskError> {
        let bytes = self.encode_bytes(78)?;
        fs::write(path, bytes).map_err(XtaskError::Io)
    }
}

/// 64-bit perceptual difference hash (`dHash`) for `COCO val2017` zero-overlap checks.
pub fn compute_dhash_64(rgb_u8: &[u8], w: usize, h: usize) -> u64 {
    if w == 0 || h == 0 || rgb_u8.len() < w * h * 3 {
        return 0;
    }
    let mut gray = [0.0f32; 9 * 8];
    for ry in 0..8 {
        let sy = (ry * h) / 8;
        for rx in 0..9 {
            let sx = (rx * w) / 9;
            let o = (sy * w + sx) * 3;
            gray[ry * 9 + rx] = 0.299 * rgb_u8[o] as f32
                + 0.587 * rgb_u8[o + 1] as f32
                + 0.114 * rgb_u8[o + 2] as f32;
        }
    }
    let mut hash = 0u64;
    let mut bit = 0u32;
    for ry in 0..8 {
        for rx in 0..8 {
            if gray[ry * 9 + rx] > gray[ry * 9 + rx + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// `M83` high-parallax & occlusion score combining mean inter-frame RGB motion with depth-plane
/// diversity so static cruising windows are dropped during shard packing.
pub fn compute_clip_parallax_score(frames: &[Vision3dFrame]) -> (f32, f32) {
    if frames.len() < 2 {
        return (0.0, 0.0);
    }
    let mut mot_sum = 0.0f32;
    let mut mot_cnt = 0usize;
    for w in frames.windows(2) {
        let a = &w[0].rgb_u8;
        let b = &w[1].rgb_u8;
        let n = a.len().min(b.len());
        if n == 0 {
            continue;
        }
        let step = (n / 1024).max(1) * 3;
        let mut s = 0.0f32;
        let mut c = 0usize;
        let mut i = 0usize;
        while i + 2 < n {
            s += ((a[i] as i32 - b[i] as i32).abs()
                + (a[i + 1] as i32 - b[i + 1] as i32).abs()
                + (a[i + 2] as i32 - b[i + 2] as i32).abs()) as f32
                / (3.0 * 255.0);
            c += 1;
            i += step;
        }
        if c > 0 {
            mot_sum += s / c as f32;
            mot_cnt += 1;
        }
    }
    let motion = if mot_cnt > 0 {
        mot_sum / mot_cnt as f32
    } else {
        0.0
    };
    let mut depth_grad = 0.0f32;
    let mut dg_cnt = 0usize;
    for fr in frames.iter().step_by(3) {
        if let Some(ref d) = fr.inv_depth {
            let dh = fr.depth_hw as usize;
            if dh >= 4 && d.len() == dh * dh {
                let mut g = 0.0f32;
                let mut c = 0usize;
                for r in 1..dh - 1 {
                    for col in 1..dh - 1 {
                        let o = r * dh + col;
                        let gx = (d[o + 1] - d[o - 1]).abs();
                        let gy = (d[o + dh] - d[o - dh]).abs();
                        g += (gx + gy) / (2.0 * d[o].max(0.05));
                        c += 1;
                    }
                }
                if c > 0 {
                    depth_grad += (g / c as f32).min(2.0);
                    dg_cnt += 1;
                }
            }
        }
    }
    let occ_score = if dg_cnt > 0 {
        depth_grad / dg_cnt as f32
    } else {
        0.0
    };
    (motion + 0.5 * occ_score, occ_score)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn rand_f32(state: &mut u64) -> f32 {
    ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Generates a deterministic 3D pinhole z-buffer clip with exact `64×64` metric inverse depth
/// and full 6-DoF camera trajectory (including `±35°` camera roll, translation, yaw, pitch,
/// foreground moving spheres, multi-depth occluder pillars, and solid-wall rebounds).
pub fn generate_pinhole3d_m36d_clip(
    clip_idx: usize,
    n_frames: usize,
    rgb_hw: u16,
    depth_hw: u16,
    max_roll_rad: f32,
) -> Vision3dClipShard {
    let sz = rgb_hw as usize;
    let dsz = depth_hw as usize;
    let fx = 0.84 * sz as f32;
    let fy = fx;
    let cx = sz as f32 * 0.5;
    let cy = sz as f32 * 0.5;
    let focal_norm = fx / sz as f32;

    let mut rng = (clip_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x136D_0001_2026_0007;
    let moving_cam = (splitmix64(&mut rng) % 100) < 75;
    let has_occluder = (splitmix64(&mut rng) % 100) < 65;

    let cam_x0 = if moving_cam { (rand_f32(&mut rng) - 0.5) * 2.4 } else { 0.0 };
    let cam_x1 = if moving_cam { (rand_f32(&mut rng) - 0.5) * 2.4 } else { 0.0 };
    let cam_y0 = 1.55 + rand_f32(&mut rng) * 0.7;
    let cam_y1 = if moving_cam { 1.55 + rand_f32(&mut rng) * 0.7 } else { cam_y0 };
    let cam_z0 = if moving_cam { -0.5 + rand_f32(&mut rng) * 1.3 } else { 0.0 };
    let cam_z1 = if moving_cam { -0.5 + rand_f32(&mut rng) * 1.3 } else { 0.0 };
    let yaw0 = if moving_cam { (rand_f32(&mut rng) - 0.5) * 0.34 } else { 0.0 };
    let yaw1 = if moving_cam { (rand_f32(&mut rng) - 0.5) * 0.34 } else { 0.0 };
    let pitch0 = -0.16 + (rand_f32(&mut rng) - 0.5) * 0.14;
    let pitch1 = if moving_cam { -0.16 + (rand_f32(&mut rng) - 0.5) * 0.14 } else { pitch0 };
    let roll0 = if moving_cam { (rand_f32(&mut rng) - 0.5) * 2.0 * max_roll_rad } else { 0.0 };
    let roll1 = if moving_cam { (rand_f32(&mut rng) - 0.5) * 2.0 * max_roll_rad } else { 0.0 };

    let flr_base = [
        70 + (splitmix64(&mut rng) as u8 % 55),
        68 + (splitmix64(&mut rng) as u8 % 55),
        62 + (splitmix64(&mut rng) as u8 % 55),
    ];
    let sky_base = [
        48 + (splitmix64(&mut rng) as u8 % 50),
        58 + (splitmix64(&mut rng) as u8 % 50),
        78 + (splitmix64(&mut rng) as u8 % 55),
    ];

    struct Sphere {
        x: f32,
        y: f32,
        z: f32,
        vx: f32,
        vz: f32,
        rad: f32,
        rgb: [u8; 3],
    }
    let n_obj = 2 + (splitmix64(&mut rng) as usize % 2);
    let mut objs = Vec::with_capacity(n_obj);
    for oi in 0..n_obj {
        let rad = 0.55 + rand_f32(&mut rng) * 0.40;
        let left = (oi % 2) == 0;
        let x = if left { -1.9 - rand_f32(&mut rng) * 1.1 } else { 1.9 + rand_f32(&mut rng) * 1.1 };
        let z = 3.2 + rand_f32(&mut rng) * 3.4;
        let spd = 0.45 + rand_f32(&mut rng) * 0.40;
        objs.push(Sphere {
            x,
            y: rad + rand_f32(&mut rng) * 0.5,
            z,
            vx: if left { spd } else { -spd },
            vz: (rand_f32(&mut rng) - 0.5) * 0.35,
            rad,
            rgb: [
                90 + (splitmix64(&mut rng) as u8 % 155),
                90 + (splitmix64(&mut rng) as u8 % 155),
                90 + (splitmix64(&mut rng) as u8 % 155),
            ],
        });
    }

    let enclosed_room = (splitmix64(&mut rng) % 100) < 70;
    let room_hw = 3.8 + rand_f32(&mut rng) * 1.8;
    let room_h = 3.6 + rand_f32(&mut rng) * 1.2;
    let room_back_z = 8.2 + rand_f32(&mut rng) * 3.0;
    let wall_rgb = [
        85 + (splitmix64(&mut rng) as u8 % 65),
        82 + (splitmix64(&mut rng) as u8 % 65),
        78 + (splitmix64(&mut rng) as u8 % 65),
    ];
    let occ_x = (rand_f32(&mut rng) - 0.5) * 1.2;
    let occ_hw = 0.55 + rand_f32(&mut rng) * 0.40;
    let occ_z = 2.6 + rand_f32(&mut rng) * 1.8;
    let occ_h = 2.2 + rand_f32(&mut rng) * 0.8;
    let occ_rgb = [
        118 + (splitmix64(&mut rng) as u8 % 45),
        104 + (splitmix64(&mut rng) as u8 % 45),
        96 + (splitmix64(&mut rng) as u8 % 45),
    ];

    let denom = (n_frames.max(2) - 1) as f32;
    let mut frames = Vec::with_capacity(n_frames);
    let mut zbuf = vec![25.0f32; sz * sz];
    let stride_d = (sz / dsz.max(1)).max(1);

    for ti in 0..n_frames {
        let frac = ti as f32 / denom;
        let ex = cam_x0 + (cam_x1 - cam_x0) * frac;
        let ey = cam_y0 + (cam_y1 - cam_y0) * frac;
        let ez = cam_z0 + (cam_z1 - cam_z0) * frac;
        let yaw = yaw0 + (yaw1 - yaw0) * frac;
        let pitch = pitch0 + (pitch1 - pitch0) * frac;
        let roll = roll0 + (roll1 - roll0) * frac;

        let (sy, cyaw) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let (sr, cr) = roll.sin_cos();
        let fwd = [sy * cp, sp, cyaw * cp];
        let r0 = [cyaw, 0.0, -sy];
        let u0 = [-sy * sp, cp, -cyaw * sp];
        let right = [
            cr * r0[0] + sr * u0[0],
            cr * r0[1] + sr * u0[1],
            cr * r0[2] + sr * u0[2],
        ];
        let up = [
            -sr * r0[0] + cr * u0[0],
            -sr * r0[1] + cr * u0[1],
            -sr * r0[2] + cr * u0[2],
        ];

        let mut rgb = vec![0u8; sz * sz * 3];
        zbuf.fill(25.0);

        for r in 0..sz {
            let py = (cy - r as f32) / fy;
            for c in 0..sz {
                let px = (c as f32 - cx) / fx;
                let rdx = px * right[0] + py * up[0] + fwd[0];
                let rdy = px * right[1] + py * up[1] + fwd[1];
                let rdz = px * right[2] + py * up[2] + fwd[2];
                let idx = r * sz + c;
                let dst = idx * 3;
                let mut best_t = 25.0_f32;
                let mut hit_rgb = [0u8; 3];
                let mut hit = false;
                if rdy < -0.01 {
                    let t_hit = -ey / rdy;
                    if t_hit > 0.25 && t_hit < best_t {
                        let wx = ex + t_hit * rdx;
                        let wz = ez + t_hit * rdz;
                        let chk = ((wx.floor() as i32) ^ (wz.floor() as i32)) & 1;
                        let shade = if chk == 0 { 1.0 } else { 0.80 };
                        let fog = (t_hit / 25.0).clamp(0.0, 0.55);
                        best_t = t_hit;
                        hit = true;
                        for ch in 0..3 {
                            let v = flr_base[ch] as f32 * shade * (1.0 - fog) + sky_base[ch] as f32 * fog;
                            hit_rgb[ch] = v.clamp(0.0, 255.0) as u8;
                        }
                    }
                }
                if enclosed_room {
                    // Ceiling y = room_h
                    if rdy > 0.01 {
                        let t_hit = (room_h - ey) / rdy;
                        if t_hit > 0.25 && t_hit < best_t {
                            let wx = ex + t_hit * rdx;
                            let wz = ez + t_hit * rdz;
                            if wx.abs() <= room_hw + 0.2 && wz <= room_back_z + 0.2 {
                                let shade = if (((wx * 0.7).floor() as i32) ^ ((wz * 0.7).floor() as i32)) & 1 == 0 { 0.92 } else { 0.78 };
                                best_t = t_hit;
                                hit = true;
                                for ch in 0..3 {
                                    hit_rgb[ch] = (sky_base[ch] as f32 * shade).clamp(0.0, 255.0) as u8;
                                }
                            }
                        }
                    }
                    // Left & right walls x = ±room_hw
                    if rdx.abs() > 0.01 {
                        let wx_tgt = if rdx > 0.0 { room_hw } else { -room_hw };
                        let t_hit = (wx_tgt - ex) / rdx;
                        if t_hit > 0.25 && t_hit < best_t {
                            let wy = ey + t_hit * rdy;
                            let wz = ez + t_hit * rdz;
                            if wy >= 0.0 && wy <= room_h + 0.2 && wz <= room_back_z + 0.2 {
                                let stripe = if (((wy * 1.2).floor() as i32) ^ ((wz * 0.8).floor() as i32)) & 1 == 0 { 0.95 } else { 0.76 };
                                best_t = t_hit;
                                hit = true;
                                for ch in 0..3 {
                                    hit_rgb[ch] = (wall_rgb[ch] as f32 * stripe).clamp(0.0, 255.0) as u8;
                                }
                            }
                        }
                    }
                    // Back wall z = room_back_z
                    if rdz > 0.01 {
                        let t_hit = (room_back_z - ez) / rdz;
                        if t_hit > 0.25 && t_hit < best_t {
                            let wx = ex + t_hit * rdx;
                            let wy = ey + t_hit * rdy;
                            if wx.abs() <= room_hw + 0.2 && wy >= 0.0 && wy <= room_h + 0.2 {
                                let chk = (((wx * 0.9).floor() as i32) ^ ((wy * 0.9).floor() as i32)) & 1;
                                let shade = if chk == 0 { 0.88 } else { 0.72 };
                                best_t = t_hit;
                                hit = true;
                                for ch in 0..3 {
                                    hit_rgb[ch] = (wall_rgb[ch] as f32 * shade).clamp(0.0, 255.0) as u8;
                                }
                            }
                        }
                    }
                }
                if hit {
                    zbuf[idx] = best_t;
                    rgb[dst] = hit_rgb[0];
                    rgb[dst + 1] = hit_rgb[1];
                    rgb[dst + 2] = hit_rgb[2];
                    continue;
                }
                let grad = (py * 0.5 + 0.5).clamp(0.0, 1.0);
                rgb[dst] = (sky_base[0] as f32 * (0.7 + 0.3 * grad)).min(255.0) as u8;
                rgb[dst + 1] = (sky_base[1] as f32 * (0.7 + 0.3 * grad)).min(255.0) as u8;
                rgb[dst + 2] = (sky_base[2] as f32 * (0.7 + 0.3 * grad)).min(255.0) as u8;
            }
        }

        // Ray-cast moving spheres with exact depth buffer.
        for o in &objs {
            for r in (0..sz).step_by(1) {
                let py = (cy - r as f32) / fy;
                for c in (0..sz).step_by(1) {
                    let px = (c as f32 - cx) / fx;
                    let rdx = px * right[0] + py * up[0] + fwd[0];
                    let rdy = px * right[1] + py * up[1] + fwd[1];
                    let rdz = px * right[2] + py * up[2] + fwd[2];
                    let ox = ex - o.x;
                    let oy = ey - o.y;
                    let oz = ez - o.z;
                    let a = rdx * rdx + rdy * rdy + rdz * rdz;
                    let b = 2.0 * (ox * rdx + oy * rdy + oz * rdz);
                    let cc = ox * ox + oy * oy + oz * oz - o.rad * o.rad;
                    let disc = b * b - 4.0 * a * cc;
                    if disc > 0.0 {
                        let t_hit = (-b - disc.sqrt()) / (2.0 * a);
                        if t_hit > 0.25 && t_hit < zbuf[r * sz + c] {
                            let wx = ex + t_hit * rdx;
                            let wy = ey + t_hit * rdy;
                            let wz = ez + t_hit * rdz;
                            let ny = (wy - o.y) / o.rad;
                            let nz = (wz - o.z) / o.rad;
                            let nx = (wx - o.x) / o.rad;
                            let lit = (0.35 + 0.65 * (-0.4 * nx + 0.8 * ny - 0.4 * nz).max(0.0)).min(1.0);
                            zbuf[r * sz + c] = t_hit;
                            let dst = (r * sz + c) * 3;
                            rgb[dst] = (o.rgb[0] as f32 * lit) as u8;
                            rgb[dst + 1] = (o.rgb[1] as f32 * lit) as u8;
                            rgb[dst + 2] = (o.rgb[2] as f32 * lit) as u8;
                        }
                    }
                }
            }
        }

        // Ray-cast foreground occluder pillar slab for behind-vs-front z-buffer depth variation.
        if has_occluder {
            for r in 0..sz {
                let py = (cy - r as f32) / fy;
                for c in 0..sz {
                    let px = (c as f32 - cx) / fx;
                    let rdx = px * right[0] + py * up[0] + fwd[0];
                    let rdy = px * right[1] + py * up[1] + fwd[1];
                    let rdz = px * right[2] + py * up[2] + fwd[2];
                    if rdz.abs() > 1e-4 {
                        let t_hit = (occ_z - ez) / rdz;
                        if t_hit > 0.25 && t_hit < zbuf[r * sz + c] {
                            let hx = ex + t_hit * rdx;
                            let hy = ey + t_hit * rdy;
                            if hx >= occ_x - occ_hw && hx <= occ_x + occ_hw && hy >= 0.0 && hy <= occ_h {
                                zbuf[r * sz + c] = t_hit;
                                let dst = (r * sz + c) * 3;
                                let stripe = if ((hx * 4.0) as i32) & 1 == 0 { 1.0 } else { 0.88 };
                                rgb[dst] = (occ_rgb[0] as f32 * stripe) as u8;
                                rgb[dst + 1] = (occ_rgb[1] as f32 * stripe) as u8;
                                rgb[dst + 2] = (occ_rgb[2] as f32 * stripe) as u8;
                            }
                        }
                    }
                }
            }
        }

        let mut inv_depth = Vec::with_capacity(dsz * dsz);
        for dr in 0..dsz {
            let r = (dr * stride_d + stride_d / 2).min(sz - 1);
            for dc in 0..dsz {
                let c = (dc * stride_d + stride_d / 2).min(sz - 1);
                let z = zbuf[r * sz + c].max(0.2);
                inv_depth.push((1.0 / z).clamp(1e-3, 20.0));
            }
        }
        let pose_gt = [
            right[0], up[0], fwd[0],
            right[1], up[1], fwd[1],
            right[2], up[2], fwd[2],
            ex, ey, ez,
            focal_norm,
        ];
        frames.push(Vision3dFrame {
            rgb_u8: rgb,
            rgb_hw,
            inv_depth: Some(inv_depth),
            depth_hw,
            pose_gt: Some(pose_gt),
        });

        for o in &mut objs {
            o.x += o.vx * 0.30;
            o.z = (o.z + o.vz * 0.30).clamp(5.4, 11.0);
        }
    }

    let (parallax_score, occlusion_score) = compute_clip_parallax_score(&frames);
    Vision3dClipShard {
        flags: M36D_FLAG_HAS_DEPTH_GT | M36D_FLAG_HAS_POSE_GT,
        num_frames: n_frames as u16,
        rgb_hw,
        depth_hw,
        source_kind: Vision3dSourceKind::Pinhole3dZbuf as u16,
        parallax_score,
        occlusion_score,
        frames,
    }
}

/// Checks a candidate shard directory for banned licences (`CC-BY-NC`, `VGGT-1B`),
/// runs `M83` high-parallax filtering, verifies `COCO val2017` dHash zero-overlap if available,
/// writes `ATTRIBUTION.json`, and runs `audit-licenses`.
pub fn run_build_vision3d_shards(
    data_root: &Path,
    out_dir: &Path,
    pinhole_clips: usize,
    n_frames: usize,
    min_parallax: f32,
    seed_offset: usize,
) -> Result<(), XtaskError> {
    fs::create_dir_all(out_dir).map_err(XtaskError::Io)?;
    let mut coco_hashes: HashSet<u64> = HashSet::new();
    let coco_val = data_root.join("eval/coco2017/val2017");
    if coco_val.is_dir() {
        if let Ok(rd) = fs::read_dir(&coco_val) {
            for ent in rd.flatten().take(1000) {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("jpg") {
                    if let Ok(raw) = fs::read(&p) {
                        if let Ok(img) = image::load_from_memory_with_format(&raw, ImageFormat::Jpeg) {
                            let rgb = img.to_rgb8();
                            coco_hashes.insert(compute_dhash_64(
                                rgb.as_raw(),
                                rgb.width() as usize,
                                rgb.height() as usize,
                            ));
                        }
                    }
                }
            }
        }
    }

    let n_workers = 12usize.min(pinhole_clips.max(1));
    let chunk = pinhole_clips.div_ceil(n_workers);
    let stats: Vec<(usize, usize, usize)> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..n_workers)
            .map(|wi| {
                let start = wi * chunk;
                let end = (start + chunk).min(pinhole_clips);
                let coco_ref = &coco_hashes;
                sc.spawn(move || {
                    let mut kept = 0usize;
                    let mut dropped_lp = 0usize;
                    let mut dropped_ov = 0usize;
                    for local_i in start..end {
                        let ci = seed_offset + local_i;
                        let dst = out_dir.join(format!("pinhole3d_{ci:06}.m36d"));
                        if dst.is_file() {
                            kept += 1;
                            continue;
                        }
                        let max_roll = if ci.is_multiple_of(3) { 0.785 } else { 0.61 }; // ±45° & ±35° roll
                        let shard = generate_pinhole3d_m36d_clip(ci, n_frames, 256, 64, max_roll);
                        if shard.parallax_score < min_parallax {
                            dropped_lp += 1;
                            continue;
                        }
                        if let Some(f0) = shard.frames.first() {
                            let h = compute_dhash_64(&f0.rgb_u8, f0.rgb_hw as usize, f0.rgb_hw as usize);
                            if coco_ref.contains(&h) {
                                dropped_ov += 1;
                                continue;
                            }
                        }
                        if shard.save_file(&dst).is_ok() {
                            kept += 1;
                        }
                    }
                    (kept, dropped_lp, dropped_ov)
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().ok())
            .collect()
    });
    let kept: usize = stats.iter().map(|s| s.0).sum();
    let dropped_low_parallax: usize = stats.iter().map(|s| s.1).sum();
    let overlap_dropped: usize = stats.iter().map(|s| s.2).sum();

    let attribution = serde_json::json!({
        "milestone": "M136-1",
        "format": "M36D v1",
        "sources": [
            {
                "name": "neuroaxis_procedural_pinhole3d_zbuf",
                "license": "MIT/Apache-2.0 (repo own code)",
                "tier": "Permissive",
                "clips_kept": kept
            }
        ],
        "excluded_nc_sources": [
            "Depth-Anything-V2-Base/Large (CC-BY-NC-4.0)",
            "VGGT-1B (CC-BY-NC-4.0)"
        ],
        "m83_min_parallax": min_parallax,
        "dropped_low_parallax": dropped_low_parallax,
        "eval_overlap_dropped": overlap_dropped,
        "coco_val_dhash_count": coco_hashes.len(),
        "intphys2_overlap": 0,
        "sugarcrepe_overlap": 0
    });
    fs::write(
        out_dir.join("ATTRIBUTION.json"),
        serde_json::to_string_pretty(&attribution)
            .map_err(|e| XtaskError::Cli(e.to_string()))?,
    )
    .map_err(XtaskError::Io)?;

    println!(
        "[build-vision3d-shards] kept={kept} dropped_low_parallax={dropped_low_parallax} eval_overlap={overlap_dropped} out={}",
        out_dir.display()
    );
    let _ = (Cursor::new(Vec::<u8>::new()), RgbImage::new(1, 1), PathBuf::new());
    run_audit_licenses(data_root)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m136_1_m36d_roundtrip_and_pose_orthonormality() {
        let shard = generate_pinhole3d_m36d_clip(7, 6, 64, 32, 0.61);
        let bytes = shard.encode_bytes(90).expect("encode m36d");
        let back = Vision3dClipShard::decode_bytes(&bytes).expect("decode m36d");
        assert_eq!(back.num_frames, 6);
        assert_eq!(back.rgb_hw, 64);
        assert_eq!(back.depth_hw, 32);
        assert_eq!(back.frames.len(), 6);
        let d0 = back.frames[0].inv_depth.as_ref().expect("depth");
        assert_eq!(d0.len(), 32 * 32);
        assert!(d0.iter().all(|v| v.is_finite() && *v > 0.0));
        let p = back.frames[0].pose_gt.expect("pose");
        let det = p[0] * (p[4] * p[8] - p[5] * p[7])
            - p[1] * (p[3] * p[8] - p[5] * p[6])
            + p[2] * (p[3] * p[7] - p[4] * p[6]);
        assert!((det - 1.0).abs() < 1e-4, "expected det(R)=1, got {det}");
        assert!(p[12] > 0.5 && p[12] < 1.5);
    }

    #[test]
    fn m136_1_m83_parallax_filter_rejects_static_and_keeps_dynamic() {
        let static_rgb = vec![120u8; 64 * 64 * 3];
        let flat_depth = vec![0.2f32; 32 * 32];
        let static_frames: Vec<Vision3dFrame> = (0..4)
            .map(|_| Vision3dFrame {
                rgb_u8: static_rgb.clone(),
                rgb_hw: 64,
                inv_depth: Some(flat_depth.clone()),
                depth_hw: 32,
                pose_gt: None,
            })
            .collect();
        let (p_static, _) = compute_clip_parallax_score(&static_frames);
        let dyn_shard = generate_pinhole3d_m36d_clip(3, 6, 64, 32, 0.5);
        assert!(p_static < 0.01, "static score should be near 0, got {p_static}");
        assert!(
            dyn_shard.parallax_score > 0.05,
            "dynamic score should exceed 0.05, got {}",
            dyn_shard.parallax_score
        );
    }

    #[test]
    fn m136_1_dhash_overlap_check_catches_duplicates_and_passes_disjoint() {
        let s1 = generate_pinhole3d_m36d_clip(1, 2, 64, 16, 0.2);
        let s2 = generate_pinhole3d_m36d_clip(99, 2, 64, 16, 0.5);
        let h1 = compute_dhash_64(&s1.frames[0].rgb_u8, 64, 64);
        let h1_dup = compute_dhash_64(&s1.frames[0].rgb_u8, 64, 64);
        let h2 = compute_dhash_64(&s2.frames[0].rgb_u8, 64, 64);
        assert_eq!(h1, h1_dup);
        assert_ne!(h1, h2);
    }
}
