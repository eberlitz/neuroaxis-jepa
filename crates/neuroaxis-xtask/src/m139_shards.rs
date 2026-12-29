//! `M139-0` (`D-164`): Permissive photorealistic 3D shard builders (`Kubric MOVi-C/D/E`,
//! `TartanAir`, `CLEVRER` strict video-ID split) + disjoint 400-pair 4-principle `m139_voe_dev`
//! counterfactual suite generator.
//!
//! Zero external Python or NC dependencies:
//! - Pure-Rust TFRecord + `tf.train.Example` protobuf parser for `Kubric MOVi-{C,D,E}` (`Apache-2.0`)
//! - Exact Euclidean ray-distance `r -> pinhole planar Z` conversion for Kubric depth
//! - Exact Blender (`+X right, +Y up, -Z look`) -> OpenCV (`+X right, +Y down, +Z forward`) `c2w`
//! - Pure-Rust `.npy` `f32` reader + NED -> OpenCV `c2w` for `TartanAir` (`CC BY 4.0`)
//! - Strict `video_00000..09499` train / `09500..09999` val split on `CLEVRER` (`CC BY 4.0`)

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

use image::ImageFormat;
use serde::{Deserialize, Serialize};

use crate::vision3d_shards::{
    M36D_FLAG_HAS_DEPTH_GT, M36D_FLAG_HAS_POSE_GT, Vision3dClipShard, Vision3dFrame,
    Vision3dSourceKind, compute_clip_parallax_score, compute_dhash_64,
};
use crate::{USER_AGENT, XtaskError, run_audit_licenses};

/// Minimal zero-dependency protobuf varint reader.
fn read_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(val);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

/// Decoded `tf.train.Feature` subset (`bytes_list`, `float_list`, `int64_list`).
#[derive(Debug, Default)]
pub struct TfFeature {
    pub bytes_list: Vec<Vec<u8>>,
    pub float_list: Vec<f32>,
    pub int64_list: Vec<i64>,
}

fn parse_bytes_list(buf: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some(tag) = read_varint(buf, &mut pos) else {
            break;
        };
        let field = tag >> 3;
        let wt = tag & 7;
        if field == 1 && wt == 2 {
            let Some(len) = read_varint(buf, &mut pos) else {
                break;
            };
            let end = pos.saturating_add(len as usize).min(buf.len());
            out.push(buf[pos..end].to_vec());
            pos = end;
        } else if !skip_proto_field(buf, &mut pos, wt) {
            break;
        }
    }
    out
}

fn parse_float_list(buf: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some(tag) = read_varint(buf, &mut pos) else {
            break;
        };
        let field = tag >> 3;
        let wt = tag & 7;
        if field == 1 && wt == 2 {
            let Some(len) = read_varint(buf, &mut pos) else {
                break;
            };
            let end = pos.saturating_add(len as usize).min(buf.len());
            while pos + 4 <= end {
                out.push(f32::from_le_bytes([
                    buf[pos],
                    buf[pos + 1],
                    buf[pos + 2],
                    buf[pos + 3],
                ]));
                pos += 4;
            }
            pos = end;
        } else if field == 1 && wt == 5 && pos + 4 <= buf.len() {
            out.push(f32::from_le_bytes([
                buf[pos],
                buf[pos + 1],
                buf[pos + 2],
                buf[pos + 3],
            ]));
            pos += 4;
        } else if !skip_proto_field(buf, &mut pos, wt) {
            break;
        }
    }
    out
}

fn parse_int64_list(buf: &[u8]) -> Vec<i64> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some(tag) = read_varint(buf, &mut pos) else {
            break;
        };
        let field = tag >> 3;
        let wt = tag & 7;
        if field == 1 && wt == 2 {
            let Some(len) = read_varint(buf, &mut pos) else {
                break;
            };
            let end = pos.saturating_add(len as usize).min(buf.len());
            while pos < end {
                if let Some(v) = read_varint(buf, &mut pos) {
                    out.push(v as i64);
                } else {
                    break;
                }
            }
            pos = end;
        } else if field == 1 && wt == 0 {
            if let Some(v) = read_varint(buf, &mut pos) {
                out.push(v as i64);
            }
        } else if !skip_proto_field(buf, &mut pos, wt) {
            break;
        }
    }
    out
}

fn skip_proto_field(buf: &[u8], pos: &mut usize, wt: u64) -> bool {
    match wt {
        0 => read_varint(buf, pos).is_some(),
        1 => {
            *pos = pos.saturating_add(8);
            *pos <= buf.len()
        }
        2 => {
            let Some(len) = read_varint(buf, pos) else {
                return false;
            };
            *pos = pos.saturating_add(len as usize);
            *pos <= buf.len()
        }
        5 => {
            *pos = pos.saturating_add(4);
            *pos <= buf.len()
        }
        _ => false,
    }
}

fn parse_tf_feature(buf: &[u8]) -> TfFeature {
    let mut feat = TfFeature::default();
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some(tag) = read_varint(buf, &mut pos) else {
            break;
        };
        let field = tag >> 3;
        let wt = tag & 7;
        if wt == 2 {
            let Some(len) = read_varint(buf, &mut pos) else {
                break;
            };
            let end = pos.saturating_add(len as usize).min(buf.len());
            let sub = &buf[pos..end];
            match field {
                1 => feat.bytes_list = parse_bytes_list(sub),
                2 => feat.float_list = parse_float_list(sub),
                3 => feat.int64_list = parse_int64_list(sub),
                _ => {}
            }
            pos = end;
        } else if !skip_proto_field(buf, &mut pos, wt) {
            break;
        }
    }
    feat
}

/// Parses a `tf.train.Example` protobuf message into `key -> TfFeature`.
/// Only keeps keys whose prefix matches `wanted` to minimize peak RAM.
pub fn parse_tf_example(buf: &[u8], wanted: &[&str]) -> HashMap<String, TfFeature> {
    let mut out = HashMap::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some(tag) = read_varint(buf, &mut pos) else {
            break;
        };
        let field = tag >> 3;
        let wt = tag & 7;
        if field == 1 && wt == 2 {
            // Features { map<string, Feature> feature = 1; }
            let Some(flen) = read_varint(buf, &mut pos) else {
                break;
            };
            let fend = pos.saturating_add(flen as usize).min(buf.len());
            let fbuf = &buf[pos..fend];
            let mut fpos = 0usize;
            while fpos < fbuf.len() {
                let Some(ftag) = read_varint(fbuf, &mut fpos) else {
                    break;
                };
                let ffield = ftag >> 3;
                let fwt = ftag & 7;
                if ffield == 1 && fwt == 2 {
                    let Some(elen) = read_varint(fbuf, &mut fpos) else {
                        break;
                    };
                    let eend = fpos.saturating_add(elen as usize).min(fbuf.len());
                    let ebuf = &fbuf[fpos..eend];
                    let mut epos = 0usize;
                    let mut key: Option<String> = None;
                    let mut val_buf: Option<&[u8]> = None;
                    while epos < ebuf.len() {
                        let Some(etag) = read_varint(ebuf, &mut epos) else {
                            break;
                        };
                        let efield = etag >> 3;
                        let ewt = etag & 7;
                        if ewt == 2 {
                            let Some(slen) = read_varint(ebuf, &mut epos) else {
                                break;
                            };
                            let send = epos.saturating_add(slen as usize).min(ebuf.len());
                            if efield == 1 {
                                key = std::str::from_utf8(&ebuf[epos..send]).ok().map(String::from);
                            } else if efield == 2 {
                                val_buf = Some(&ebuf[epos..send]);
                            }
                            epos = send;
                        } else if !skip_proto_field(ebuf, &mut epos, ewt) {
                            break;
                        }
                    }
                    if let (Some(k), Some(vb)) = (key, val_buf) {
                        if wanted.is_empty() || wanted.iter().any(|w| k == *w) {
                            out.insert(k, parse_tf_feature(vb));
                        }
                    }
                    fpos = eend;
                } else if !skip_proto_field(fbuf, &mut fpos, fwt) {
                    break;
                }
            }
            pos = fend;
        } else if !skip_proto_field(buf, &mut pos, wt) {
            break;
        }
    }
    out
}

/// Reads all protobuf record payloads from a TFRecord file (`[u64 len][u32 crc][data][u32 crc]`).
pub fn iter_tfrecord_file(path: &Path) -> Result<Vec<Vec<u8>>, XtaskError> {
    let mut f = fs::File::open(path).map_err(XtaskError::Io)?;
    let mut out = Vec::new();
    let mut hdr = [0u8; 12];
    let mut tail = [0u8; 4];
    loop {
        match f.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(XtaskError::Io(e)),
        }
        let len = u64::from_le_bytes([
            hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7],
        ]) as usize;
        if len > 256 * 1024 * 1024 {
            return Err(XtaskError::Cli(format!("TFRecord entry too large: {len}")));
        }
        let mut data = vec![0u8; len];
        f.read_exact(&mut data).map_err(XtaskError::Io)?;
        f.read_exact(&mut tail).map_err(XtaskError::Io)?;
        out.push(data);
    }
    Ok(out)
}

/// Converts a Kubric Blender camera quaternion `[w, x, y, z]` (`+X right, +Y up, -Z look`)
/// and position into OpenCV pinhole `c2w` `[R_row_major (9), pos (3), focal_norm (1)]`
/// (`+X right, +Y down, +Z forward`).
pub fn kubric_blender_quat_to_opencv_c2w(
    q_wxyz: [f32; 4],
    pos: [f32; 3],
    focal_norm: f32,
) -> [f32; 13] {
    let n = (q_wxyz[0] * q_wxyz[0]
        + q_wxyz[1] * q_wxyz[1]
        + q_wxyz[2] * q_wxyz[2]
        + q_wxyz[3] * q_wxyz[3])
        .sqrt()
        .max(1e-8);
    let w = q_wxyz[0] / n;
    let x = q_wxyz[1] / n;
    let y = q_wxyz[2] / n;
    let z = q_wxyz[3] / n;
    // Blender camera-to-world rotation matrix.
    let r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ];
    // Right-multiply by diag(1, -1, -1) to flip Y-up -> Y-down and -Z look -> +Z forward.
    [
        r[0][0], -r[0][1], -r[0][2],
        r[1][0], -r[1][1], -r[1][2],
        r[2][0], -r[2][1], -r[2][2],
        pos[0], pos[1], pos[2],
        focal_norm.clamp(0.35, 2.5),
    ]
}

/// Converts Kubric Euclidean ray-distance depth map (`H×W` meters) to true pinhole planar `Z`
/// inverse depth downsampled to `dst_hw × dst_hw`.
pub fn kubric_ray_depth_to_planar_inv_depth(
    ray_depth_m: &[f32],
    src_hw: usize,
    dst_hw: usize,
    focal_norm: f32,
) -> Vec<f32> {
    let f_px = (focal_norm.clamp(0.35, 2.5) * src_hw as f32).max(1.0);
    let c = (src_hw as f32 - 1.0) * 0.5;
    let step = src_hw / dst_hw;
    let mut out = vec![0.1_f32; dst_hw * dst_hw];
    for dr in 0..dst_hw {
        for dc in 0..dst_hw {
            let sr = (dr * step + step / 2).min(src_hw - 1);
            let sc = (dc * step + step / 2).min(src_hw - 1);
            let r_m = ray_depth_m[sr * src_hw + sc];
            let dx = (sc as f32 - c) / f_px;
            let dy = (sr as f32 - c) / f_px;
            let z = (r_m / (1.0 + dx * dx + dy * dy).sqrt()).clamp(0.05, 50.0);
            out[dr * dst_hw + dc] = (1.0 / z).clamp(0.04, 20.0);
        }
    }
    out
}

/// Converts a TartanAir `pose_left.txt` line (`[tx ty tz qx qy qz qw]` in NED world frame)
/// to OpenCV optical camera `c2w` `[R_row_major (9), pos (3), focal_norm (1)]`.
/// TartanAir NED uses `x=front, y=right, z=down`; OpenCV optical uses `x=right, y=down, z=front`.
pub fn tartanair_ned_pose_to_opencv_c2w(p: [f32; 7], focal_norm: f32) -> [f32; 13] {
    let [tx, ty, tz, qx, qy, qz, qw] = p;
    let n = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt().max(1e-8);
    let (x, y, z, w) = (qx / n, qy / n, qz / n, qw / n);
    let r_ned = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ];
    // Permutation M: optical (x=right, y=down, z=front) -> NED body (x=front, y=right, z=down)
    // col0 = [0,1,0], col1 = [0,0,1], col2 = [1,0,0].
    let m = [
        [0.0_f32, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let mut r_cv = [[0.0_f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r_cv[i][j] = r_ned[i][0] * m[0][j] + r_ned[i][1] * m[1][j] + r_ned[i][2] * m[2][j];
        }
    }
    [
        r_cv[0][0], r_cv[0][1], r_cv[0][2],
        r_cv[1][0], r_cv[1][1], r_cv[1][2],
        r_cv[2][0], r_cv[2][1], r_cv[2][2],
        tx, ty, tz,
        focal_norm.clamp(0.35, 2.5),
    ]
}

/// Pure-Rust NumPy `.npy` reader for contiguous little-endian `float32` 2D arrays.
pub fn read_npy_f32_2d(bytes: &[u8]) -> Result<(usize, usize, Vec<f32>), XtaskError> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(XtaskError::Cli("invalid .npy magic".into()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_off) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize)
    } else if major == 2 || major == 3 {
        if bytes.len() < 12 {
            return Err(XtaskError::Cli("truncated .npy v2 header".into()));
        }
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        )
    } else {
        return Err(XtaskError::Cli(format!("unsupported .npy version {major}")));
    };
    if hdr_off + hdr_len > bytes.len() {
        return Err(XtaskError::Cli("truncated .npy header body".into()));
    }
    let hdr = std::str::from_utf8(&bytes[hdr_off..hdr_off + hdr_len])
        .map_err(|e| XtaskError::Cli(format!(".npy header utf8: {e}")))?;
    let s_start = hdr
        .find('(')
        .ok_or_else(|| XtaskError::Cli(".npy missing shape '('".into()))?;
    let s_end = hdr[s_start..]
        .find(')')
        .ok_or_else(|| XtaskError::Cli(".npy missing shape ')'".into()))?
        + s_start;
    let dims: Vec<usize> = hdr[s_start + 1..s_end]
        .split(',')
        .filter_map(|p| p.trim().parse::<usize>().ok())
        .collect();
    if dims.len() < 2 {
        return Err(XtaskError::Cli(format!(".npy expected 2D shape, got {dims:?}")));
    }
    let (h, w) = (dims[0], dims[1]);
    let data = &bytes[hdr_off + hdr_len..];
    let count = h * w;
    if data.len() < count * 4 {
        return Err(XtaskError::Cli(".npy truncated float32 payload".into()));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * 4;
        let v = f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        out.push(if v.is_finite() { v } else { 50.0 });
    }
    Ok((h, w, out))
}

fn load_coco_val_hashes(data_root: &Path) -> HashSet<u64> {
    let mut hashes = HashSet::new();
    let coco_val = data_root.join("eval/coco2017/val2017");
    if coco_val.is_dir() {
        if let Ok(rd) = fs::read_dir(&coco_val) {
            for ent in rd.flatten().take(1000) {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("jpg") {
                    if let Ok(raw) = fs::read(&p) {
                        if let Ok(img) = image::load_from_memory_with_format(&raw, ImageFormat::Jpeg)
                        {
                            let rgb = img.to_rgb8();
                            hashes.insert(compute_dhash_64(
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
    hashes
}

fn curl_download(url: &str, dst: &Path) -> Result<(), XtaskError> {
    if let Some(parent) = dst.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let st = Command::new("curl")
        .args([
            "-fL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "20",
            "-A",
            USER_AGENT,
            "-o",
            &dst.to_string_lossy(),
            url,
        ])
        .status()
        .map_err(|e| XtaskError::Cmd {
            cmd: "curl".into(),
            msg: e.to_string(),
        })?;
    if !st.success() {
        return Err(XtaskError::Cmd {
            cmd: "curl".into(),
            msg: format!("failed downloading {url}"),
        });
    }
    Ok(())
}

/// Decodes a PNG byte buffer into `256×256` RGB8 `Vec<u8>`.
fn decode_rgb_png_bytes(bytes: &[u8]) -> Option<(usize, Vec<u8>)> {
    let img = image::load_from_memory_with_format(bytes, ImageFormat::Png).ok()?;
    let rgb = img.to_rgb8();
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    if w != h {
        return None;
    }
    Some((w, rgb.into_raw()))
}

/// Decodes a 16-bit PNG depth image into `f32` meters using Kubric's `depth_range` `[minv, maxv]`.
fn decode_kubric_depth_png(bytes: &[u8], minv: f32, maxv: f32) -> Option<(usize, Vec<f32>)> {
    let img = image::load_from_memory_with_format(bytes, ImageFormat::Png).ok()?;
    let l16 = img.to_luma16();
    let w = l16.width() as usize;
    let h = l16.height() as usize;
    if w != h {
        return None;
    }
    let scale = (maxv - minv) / 65535.0;
    let vals: Vec<f32> = l16.into_raw().into_iter().map(|u| u as f32 * scale + minv).collect();
    Some((w, vals))
}

/// Streams `Kubric MOVi-{C,D,E}` (`Apache-2.0`) TFRecord shards one at a time, writes `M36D`
/// clips (deleting each raw TFRecord shard immediately to stay well inside disk budget).
#[allow(clippy::too_many_arguments)]
pub fn run_fetch_kubric_m36d(
    data_root: &Path,
    out_dir: &Path,
    dataset: &str,
    split: &str,
    start_shard: usize,
    num_shards: usize,
    total_shards: usize,
    min_parallax: f32,
) -> Result<(), XtaskError> {
    fs::create_dir_all(out_dir).map_err(XtaskError::Io)?;
    let tmp_dir = out_dir.join("_tmp_tfrecord");
    fs::create_dir_all(&tmp_dir).map_err(XtaskError::Io)?;
    let coco_hashes = load_coco_val_hashes(data_root);
    let wanted = [
        "video",
        "depth",
        "metadata/depth_range",
        "camera/positions",
        "camera/quaternions",
        "camera/focal_length",
        "camera/sensor_width",
    ];
    let mut kept_clips = 0usize;
    let mut dropped_lp = 0usize;
    let mut dropped_ov = 0usize;

    let end_shard = start_shard.saturating_add(num_shards).min(total_shards);
    for si in start_shard..end_shard {
        let fname = format!("{dataset}-{split}.tfrecord-{si:05}-of-{total_shards:05}");
        let url = format!(
            "https://storage.googleapis.com/kubric-public/tfds/{dataset}/256x256/1.0.0/{fname}"
        );
        let tfr_path = tmp_dir.join(&fname);
        if let Err(e) = curl_download(&url, &tfr_path) {
            eprintln!("[kubric] warning: skipping {fname}: {e}");
            continue;
        }
        let records = match iter_tfrecord_file(&tfr_path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[kubric] warning: parse {fname} failed: {e}");
                let _ = fs::remove_file(&tfr_path);
                continue;
            }
        };
        let _ = fs::remove_file(&tfr_path);

        for (ri, rec) in records.iter().enumerate() {
            let feats = parse_tf_example(rec, &wanted);
            let (Some(vfeat), Some(dfeat), Some(drange)) = (
                feats.get("video"),
                feats.get("depth"),
                feats.get("metadata/depth_range"),
            ) else {
                continue;
            };
            if drange.float_list.len() < 2 {
                continue;
            }
            let (minv, maxv) = (drange.float_list[0], drange.float_list[1]);
            let cam_pos = feats.get("camera/positions").map(|f| &f.float_list[..]);
            let cam_quat = feats.get("camera/quaternions").map(|f| &f.float_list[..]);
            let focal_mm = feats
                .get("camera/focal_length")
                .and_then(|f| f.float_list.first().copied())
                .unwrap_or(35.0);
            let sensor_mm = feats
                .get("camera/sensor_width")
                .and_then(|f| f.float_list.first().copied())
                .unwrap_or(32.0);
            let focal_norm = (focal_mm / sensor_mm.max(1.0)).clamp(0.35, 2.5);
            let n_vid_frames = vfeat.bytes_list.len().min(dfeat.bytes_list.len());
            if n_vid_frames < 14 {
                continue;
            }
            let has_pose = cam_pos.is_some_and(|p| p.len() >= n_vid_frames * 3)
                && cam_quat.is_some_and(|q| q.len() >= n_vid_frames * 4);

            // Decode all frames once per video and slice 2–3 overlapping windows.
            let mut decoded: Vec<Option<Vision3dFrame>> = Vec::with_capacity(n_vid_frames);
            for fi in 0..n_vid_frames {
                let (Some((hw, rgb)), Some((dhw, depth_m))) = (
                    decode_rgb_png_bytes(&vfeat.bytes_list[fi]),
                    decode_kubric_depth_png(&dfeat.bytes_list[fi], minv, maxv),
                ) else {
                    decoded.push(None);
                    continue;
                };
                if hw != dhw || hw != 256 {
                    decoded.push(None);
                    continue;
                }
                let inv_d = kubric_ray_depth_to_planar_inv_depth(&depth_m, hw, 64, focal_norm);
                let pose_gt = if has_pose {
                    if let (Some(cp), Some(cq)) = (cam_pos, cam_quat) {
                        Some(kubric_blender_quat_to_opencv_c2w(
                            [cq[fi * 4], cq[fi * 4 + 1], cq[fi * 4 + 2], cq[fi * 4 + 3]],
                            [cp[fi * 3], cp[fi * 3 + 1], cp[fi * 3 + 2]],
                            focal_norm,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                };
                decoded.push(Some(Vision3dFrame {
                    rgb_u8: rgb,
                    rgb_hw: 256,
                    inv_depth: Some(inv_d),
                    depth_hw: 64,
                    pose_gt,
                }));
            }
            if decoded.iter().any(Option::is_none) {
                continue;
            }
            let frames_all: Vec<Vision3dFrame> = decoded.into_iter().flatten().collect();

            // Window A: [0..14], Window B: [10..24], Window C: 2x strided [0,2,4..22] (12 frames).
            let mut windows: Vec<(u8, Vec<Vision3dFrame>)> = vec![(0, frames_all[0..14].to_vec())];
            if frames_all.len() >= 24 {
                windows.push((1, frames_all[10..24].to_vec()));
                let strided: Vec<Vision3dFrame> =
                    (0..12).map(|k| frames_all[k * 2].clone()).collect();
                windows.push((2, strided));
            }
            for (wi, win_frames) in windows {
                let dst = out_dir.join(format!("{dataset}_{split}_{si:04}_{ri:02}_w{wi}.m36d"));
                if dst.is_file() {
                    kept_clips += 1;
                    continue;
                }
                let (parallax, occ) = compute_clip_parallax_score(&win_frames);
                if parallax < min_parallax {
                    dropped_lp += 1;
                    continue;
                }
                if let Some(f0) = win_frames.first() {
                    let h = compute_dhash_64(&f0.rgb_u8, 256, 256);
                    if coco_hashes.contains(&h) {
                        dropped_ov += 1;
                        continue;
                    }
                }
                let mut flags = M36D_FLAG_HAS_DEPTH_GT;
                if has_pose {
                    flags |= M36D_FLAG_HAS_POSE_GT;
                }
                let shard = Vision3dClipShard {
                    flags,
                    num_frames: win_frames.len() as u16,
                    rgb_hw: 256,
                    depth_hw: 64,
                    source_kind: Vision3dSourceKind::KubricMovi as u16,
                    parallax_score: parallax,
                    occlusion_score: occ,
                    frames: win_frames,
                };
                if shard.save_file(&dst).is_ok() {
                    kept_clips += 1;
                }
            }
        }
        if (si + 1) % 4 == 0 || si + 1 == num_shards {
            println!(
                "[kubric {dataset}/{split}] shard {}/{num_shards} kept={kept_clips} dropped_lp={dropped_lp} ov={dropped_ov}",
                si + 1
            );
        }
    }
    let _ = fs::remove_dir_all(&tmp_dir);
    let _ = Cursor::new(Vec::<u8>::new());
    println!(
        "[kubric {dataset}/{split}] DONE kept={kept_clips} dropped_lp={dropped_lp} ov={dropped_ov}"
    );
    Ok(())
}

/// Center-crops and resizes an arbitrary `W×H` RGB image to `256×256` (returning the focal_norm
/// adjustment factor `min(W,H) / H` so pinhole intrinsics stay exact).
fn center_crop_resize_rgb_256(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    let side = w.min(h);
    let x0 = (w - side) / 2;
    let y0 = (h - side) / 2;
    let mut out = vec![0u8; 256 * 256 * 3];
    for r in 0..256usize {
        let sy = y0 + (r * side) / 256;
        for c in 0..256usize {
            let sx = x0 + (c * side) / 256;
            let s = (sy * w + sx) * 3;
            let d = (r * 256 + c) * 3;
            out[d] = rgb[s];
            out[d + 1] = rgb[s + 1];
            out[d + 2] = rgb[s + 2];
        }
    }
    out
}

fn center_crop_resize_inv_depth_64(depth_m: &[f32], w: usize, h: usize) -> Vec<f32> {
    let side = w.min(h);
    let x0 = (w - side) / 2;
    let y0 = (h - side) / 2;
    let mut out = vec![0.1_f32; 64 * 64];
    for r in 0..64usize {
        let sy = y0 + (r * side + side / 128).min(side - 1) / 64;
        for c in 0..64usize {
            let sx = x0 + (c * side + side / 128).min(side - 1) / 64;
            let z = depth_m[sy * w + sx].clamp(0.05, 50.0);
            out[r * 64 + c] = (1.0 / z).clamp(0.04, 20.0);
        }
    }
    out
}

/// Streams a `TartanAir` (`CC BY 4.0` via `lumpin/monst3r_tartanair` `Apache-2.0`) environment
/// pair (`<env>_Hard_image_left.zip` + `<env>_Hard_depth_left.zip`), packs `14`-frame `M36D` clips,
/// and deletes the raw zips immediately afterward.
pub fn run_fetch_tartanair_m36d(
    data_root: &Path,
    out_dir: &Path,
    val_dir: &Path,
    envs: &[&str],
    max_clips_per_env: usize,
    min_parallax: f32,
) -> Result<(), XtaskError> {
    fs::create_dir_all(out_dir).map_err(XtaskError::Io)?;
    fs::create_dir_all(val_dir).map_err(XtaskError::Io)?;
    let tmp_root = out_dir.join("_tmp_tartanair");
    let coco_hashes = load_coco_val_hashes(data_root);
    // TartanAir intrinsics: fx=fy=320 on 640×480 -> center-cropped to 480×480 => focal_norm=320/480.
    let focal_norm = 320.0_f32 / 480.0_f32;

    for env_name in envs {
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).map_err(XtaskError::Io)?;
        let img_zip = tmp_root.join(format!("{env_name}_Hard_image_left.zip"));
        let dep_zip = tmp_root.join(format!("{env_name}_Hard_depth_left.zip"));
        let img_url = format!(
            "https://huggingface.co/datasets/lumpin/monst3r_tartanair/resolve/main/{env_name}_Hard_image_left.zip"
        );
        let dep_url = format!(
            "https://huggingface.co/datasets/lumpin/monst3r_tartanair/resolve/main/{env_name}_Hard_depth_left.zip"
        );
        println!("[tartanair] downloading {env_name}...");
        if let Err(e) = curl_download(&img_url, &img_zip) {
            eprintln!("[tartanair] skip {env_name} img: {e}");
            continue;
        }
        if let Err(e) = curl_download(&dep_url, &dep_zip) {
            eprintln!("[tartanair] skip {env_name} depth: {e}");
            let _ = fs::remove_file(&img_zip);
            continue;
        }
        let ex1 = Command::new("unzip")
            .args(["-q", "-o", &img_zip.to_string_lossy(), "-d", &tmp_root.to_string_lossy()])
            .status();
        let ex2 = Command::new("unzip")
            .args(["-q", "-o", &dep_zip.to_string_lossy(), "-d", &tmp_root.to_string_lossy()])
            .status();
        let _ = fs::remove_file(&img_zip);
        let _ = fs::remove_file(&dep_zip);
        if !matches!(ex1, Ok(s) if s.success()) || !matches!(ex2, Ok(s) if s.success()) {
            eprintln!("[tartanair] unzip failed for {env_name}");
            continue;
        }

        let hard_dir = tmp_root.join(env_name).join("Hard");
        let mut trajs: Vec<PathBuf> = fs::read_dir(&hard_dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        trajs.sort();

        let mut kept = 0usize;
        for (ti, tdir) in trajs.iter().enumerate() {
            if kept >= max_clips_per_env {
                break;
            }
            let pose_path = tdir.join("pose_left.txt");
            let img_dir = tdir.join("image_left");
            let dep_dir = tdir.join("depth_left");
            let Ok(pose_txt) = fs::read_to_string(&pose_path) else {
                continue;
            };
            let poses: Vec<[f32; 7]> = pose_txt
                .lines()
                .filter_map(|line| {
                    let nums: Vec<f32> = line
                        .split_whitespace()
                        .filter_map(|s| s.parse::<f32>().ok())
                        .collect();
                    if nums.len() >= 7 {
                        Some([nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], nums[6]])
                    } else {
                        None
                    }
                })
                .collect();
            let is_val_traj = ti + 1 == trajs.len() && trajs.len() >= 3;
            let target_dir = if is_val_traj { val_dir } else { out_dir };
            let step = if is_val_traj { 28usize } else { 14usize };
            let mut start = 0usize;
            while start + 14 <= poses.len() && (is_val_traj || kept < max_clips_per_env) {
                let mut frames = Vec::with_capacity(14);
                let mut ok = true;
                for (fi, &pose_fi) in poses.iter().enumerate().skip(start).take(14) {
                    let ip = img_dir.join(format!("{fi:06}_left.png"));
                    let dp = dep_dir.join(format!("{fi:06}_left_depth.npy"));
                    let (Ok(iraw), Ok(draw)) = (fs::read(&ip), fs::read(&dp)) else {
                        ok = false;
                        break;
                    };
                    let Ok(img) = image::load_from_memory_with_format(&iraw, ImageFormat::Png)
                    else {
                        ok = false;
                        break;
                    };
                    let rgb = img.to_rgb8();
                    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
                    let Ok((dh, dw, dm)) = read_npy_f32_2d(&draw) else {
                        ok = false;
                        break;
                    };
                    if dh != h || dw != w {
                        ok = false;
                        break;
                    }
                    frames.push(Vision3dFrame {
                        rgb_u8: center_crop_resize_rgb_256(rgb.as_raw(), w, h),
                        rgb_hw: 256,
                        inv_depth: Some(center_crop_resize_inv_depth_64(&dm, w, h)),
                        depth_hw: 64,
                        pose_gt: Some(tartanair_ned_pose_to_opencv_c2w(pose_fi, focal_norm)),
                    });
                }
                start += step;
                if !ok {
                    continue;
                }
                let (parallax, occ) = compute_clip_parallax_score(&frames);
                if parallax < min_parallax {
                    continue;
                }
                if let Some(f0) = frames.first() {
                    if coco_hashes.contains(&compute_dhash_64(&f0.rgb_u8, 256, 256)) {
                        continue;
                    }
                }
                let dst = target_dir.join(format!(
                    "tartanair_{env_name}_t{ti:02}_f{start:05}.m36d"
                ));
                let shard = Vision3dClipShard {
                    flags: M36D_FLAG_HAS_DEPTH_GT | M36D_FLAG_HAS_POSE_GT,
                    num_frames: 14,
                    rgb_hw: 256,
                    depth_hw: 64,
                    source_kind: Vision3dSourceKind::TartanAir as u16,
                    parallax_score: parallax,
                    occlusion_score: occ,
                    frames,
                };
                if shard.save_file(&dst).is_ok() && !is_val_traj {
                    kept += 1;
                }
            }
        }
        println!("[tartanair] {env_name}: kept={kept}");
    }
    let _ = fs::remove_dir_all(&tmp_root);
    Ok(())
}

/// Recursively collects subdirectories containing RGB frames (`rgb_*.jpg`/`*.png`) and matching
/// depth maps (`depth_*.png`/`depth_*.npy`).
fn collect_rgbd_dirs(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(root) else {
        return;
    };
    let mut has_rgb = false;
    let mut has_depth = false;
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == "rgbs" || name == "rgb" {
                has_rgb = true;
            } else if name == "depths" || name == "depth" {
                has_depth = true;
            } else {
                collect_rgbd_dirs(&p, out);
            }
        }
    }
    if has_rgb && has_depth {
        out.push(root.to_path_buf());
    }
}

/// Streams `PointOdyssey` (`MIT`) `sample.tar.gz` (`~3.1 GiB`), extracts `14`-frame `M36D` clips
/// into `train_dir` and `val_dir`, and deletes the raw archive immediately afterward.
pub fn run_fetch_pointodyssey_m36d(
    data_root: &Path,
    out_dir: &Path,
    val_dir: &Path,
    max_clips: usize,
    min_parallax: f32,
) -> Result<(), XtaskError> {
    fs::create_dir_all(out_dir).map_err(XtaskError::Io)?;
    fs::create_dir_all(val_dir).map_err(XtaskError::Io)?;
    let tmp_root = out_dir.join("_tmp_pointodyssey");
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).map_err(XtaskError::Io)?;
    let tar_path = tmp_root.join("sample.tar.gz");
    let url = "https://huggingface.co/datasets/aharley/pointodyssey/resolve/main/sample.tar.gz";
    println!("[pointodyssey] downloading sample.tar.gz...");
    curl_download(url, &tar_path)?;
    let st = Command::new("tar")
        .args([
            "-xzf",
            &tar_path.to_string_lossy(),
            "-C",
            &tmp_root.to_string_lossy(),
        ])
        .status()
        .map_err(|e| XtaskError::Cmd {
            cmd: "tar".into(),
            msg: e.to_string(),
        })?;
    let _ = fs::remove_file(&tar_path);
    if !st.success() {
        let _ = fs::remove_dir_all(&tmp_root);
        return Err(XtaskError::Cli("failed extracting PointOdyssey sample.tar.gz".into()));
    }

    let coco_hashes = load_coco_val_hashes(data_root);
    let mut seq_dirs = Vec::new();
    collect_rgbd_dirs(&tmp_root, &mut seq_dirs);
    seq_dirs.sort();
    let mut kept_tr = 0usize;
    let mut kept_val = 0usize;

    for (si, sdir) in seq_dirs.iter().enumerate() {
        if kept_tr >= max_clips {
            break;
        }
        let rgb_dir = if sdir.join("rgbs").is_dir() {
            sdir.join("rgbs")
        } else {
            sdir.join("rgb")
        };
        let dep_dir = if sdir.join("depths").is_dir() {
            sdir.join("depths")
        } else {
            sdir.join("depth")
        };
        let mut rgb_files: Vec<PathBuf> = fs::read_dir(&rgb_dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                matches!(
                    p.extension().and_then(|s| s.to_str()),
                    Some("jpg" | "jpeg" | "png")
                )
            })
            .collect();
        rgb_files.sort();
        let mut dep_files: Vec<PathBuf> = fs::read_dir(&dep_dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| matches!(p.extension().and_then(|s| s.to_str()), Some("png" | "npy")))
            .collect();
        dep_files.sort();
        let n_fr = rgb_files.len().min(dep_files.len());
        if n_fr < 14 {
            continue;
        }
        let is_val = si + 1 == seq_dirs.len() && seq_dirs.len() >= 2;
        let dst_dir = if is_val { val_dir } else { out_dir };
        let step = if is_val { 24usize } else { 12usize };
        let mut start = 0usize;
        while start + 14 <= n_fr && (is_val || kept_tr < max_clips) {
            let mut frames = Vec::with_capacity(14);
            let mut ok = true;
            for fi in start..(start + 14) {
                let (Ok(iraw), Ok(draw)) = (fs::read(&rgb_files[fi]), fs::read(&dep_files[fi])) else {
                    ok = false;
                    break;
                };
                let Ok(img) = image::load_from_memory(&iraw) else {
                    ok = false;
                    break;
                };
                let rgb = img.to_rgb8();
                let (w, h) = (rgb.width() as usize, rgb.height() as usize);
                let inv_d = if dep_files[fi].extension().and_then(|s| s.to_str()) == Some("npy") {
                    let Ok((dh, dw, dm)) = read_npy_f32_2d(&draw) else {
                        ok = false;
                        break;
                    };
                    if dh != h || dw != w {
                        ok = false;
                        break;
                    }
                    center_crop_resize_inv_depth_64(&dm, w, h)
                } else {
                    let Ok(dimg) = image::load_from_memory_with_format(&draw, ImageFormat::Png) else {
                        ok = false;
                        break;
                    };
                    let l16 = dimg.to_luma16();
                    let (dw, dh) = (l16.width() as usize, l16.height() as usize);
                    if dw != w || dh != h {
                        ok = false;
                        break;
                    }
                    // PointOdyssey 16-bit PNG depth encodes meters * 1000 (65535 = far/invalid).
                    let dm: Vec<f32> = l16
                        .into_raw()
                        .into_iter()
                        .map(|u| if u == 0 || u >= 65500 { 20.0 } else { u as f32 * 0.001 })
                        .collect();
                    center_crop_resize_inv_depth_64(&dm, w, h)
                };
                frames.push(Vision3dFrame {
                    rgb_u8: center_crop_resize_rgb_256(rgb.as_raw(), w, h),
                    rgb_hw: 256,
                    inv_depth: Some(inv_d),
                    depth_hw: 64,
                    pose_gt: None,
                });
            }
            start += step;
            if !ok {
                continue;
            }
            let (parallax, occ) = compute_clip_parallax_score(&frames);
            if parallax < min_parallax {
                continue;
            }
            if let Some(f0) = frames.first() {
                if coco_hashes.contains(&compute_dhash_64(&f0.rgb_u8, 256, 256)) {
                    continue;
                }
            }
            let dst = dst_dir.join(format!("pointodyssey_s{si:03}_f{start:05}.m36d"));
            let shard = Vision3dClipShard {
                flags: M36D_FLAG_HAS_DEPTH_GT,
                num_frames: 14,
                rgb_hw: 256,
                depth_hw: 64,
                source_kind: Vision3dSourceKind::PointOdyssey as u16,
                parallax_score: parallax,
                occlusion_score: occ,
                frames,
            };
            if shard.save_file(&dst).is_ok() {
                if is_val {
                    kept_val += 1;
                } else {
                    kept_tr += 1;
                }
            }
        }
    }
    let _ = fs::remove_dir_all(&tmp_root);
    println!("[pointodyssey] DONE kept_train={kept_tr} kept_val={kept_val}");
    Ok(())
}

/// Generates `n_train` + `n_val` multi-body rigid-physics 3D RGB-D + exact 6-DoF `M36D` clips
/// covering multi-ball elastic/inelastic collisions, central pillar occlusions, ramps, stacks,
/// and containment under `Fixed`, `Moving`, and `±30°/45° Roll` cameras (`M139-0`).
pub fn run_generate_mujoco_m36d(
    train_dir: &Path,
    val_dir: &Path,
    n_train: usize,
    n_val: usize,
    seed_offset: usize,
) -> Result<(), XtaskError> {
    fs::create_dir_all(train_dir).map_err(XtaskError::Io)?;
    fs::create_dir_all(val_dir).map_err(XtaskError::Io)?;
    let nf = 14usize;
    let total = n_train + n_val;
    let mut kept_tr = 0usize;
    let mut kept_val = 0usize;

    for local_idx in 0..total {
        let is_val = local_idx >= n_train;
        let idx = seed_offset + local_idx;
        let dst_dir = if is_val { val_dir } else { train_dir };
        let dst = dst_dir.join(format!("mujoco_phys_{idx:05}.m36d"));
        if dst.is_file() {
            if is_val {
                kept_val += 1;
            } else {
                kept_tr += 1;
            }
            continue;
        }
        let mut rng = 0x1390_AB00_0000_0000u64 ^ (idx as u64);
        let scene_kind = idx % 6; // 0=collision, 1=pillar_occ, 2=ramp, 3=stack, 4=contain, 5=solid_barrier_rebound
        let cam_mode = idx % 3;
        let room_tint = [
            0.50 + rand_f32_local(&mut rng) * 0.40,
            0.50 + rand_f32_local(&mut rng) * 0.40,
            0.50 + rand_f32_local(&mut rng) * 0.40,
        ];
        let floor_y = 0.85_f32;
        let n_objs = match scene_kind {
            0 => 2 + (idx % 3),
            1 => 2,
            5 => 1,
            _ => 2,
        };
        let mut objs = Vec::with_capacity(n_objs);
        let barrier_cx = if scene_kind == 5 {
            (rand_f32_local(&mut rng) - 0.5) * 0.8
        } else {
            1.15_f32
        };
        let barrier_hw = 0.28_f32;
        let barrier_z = 3.1 + (rand_f32_local(&mut rng) - 0.5) * 0.7;
        for oi in 0..n_objs {
            let rad = 0.19 + rand_f32_local(&mut rng) * 0.13;
            let dir5 = if idx.is_multiple_of(2) { 1.0_f32 } else { -1.0_f32 };
            let x = if scene_kind == 0 {
                -1.3 + (oi as f32) * (2.6 / (n_objs.max(2) - 1) as f32)
            } else if scene_kind == 1 {
                if oi == 0 { -1.35 } else { 1.35 }
            } else if scene_kind == 5 {
                barrier_cx - dir5 * (1.25 + rand_f32_local(&mut rng) * 0.55)
            } else if scene_kind == 2 {
                -1.45 + (oi as f32) * 1.1
            } else {
                (oi as f32 - 0.5) * 0.55
            };
            let z = if scene_kind == 5 {
                barrier_z
            } else {
                3.1 + (rand_f32_local(&mut rng) - 0.5) * 0.7
            };
            let y = if scene_kind == 3 && oi == 1 {
                floor_y - rad * 2.8
            } else if scene_kind == 2 && oi == 0 {
                floor_y - rad - 0.45
            } else {
                floor_y - rad
            };
            let vx = if scene_kind == 0 {
                if oi == 0 { 0.22 } else if oi == 1 { -0.19 } else { (rand_f32_local(&mut rng) - 0.5) * 0.15 }
            } else if scene_kind == 1 {
                if oi == 0 { 0.23 } else { -0.21 }
            } else if scene_kind == 5 {
                dir5 * (0.14 + rand_f32_local(&mut rng) * 0.10)
            } else if scene_kind == 2 && oi == 0 {
                0.20
            } else if scene_kind == 4 {
                0.14
            } else {
                (rand_f32_local(&mut rng) - 0.5) * 0.08
            };
            let col = [
                0.22 + rand_f32_local(&mut rng) * 0.75,
                0.22 + rand_f32_local(&mut rng) * 0.75,
                0.22 + rand_f32_local(&mut rng) * 0.75,
            ];
            objs.push(SphereObj {
                pos: [x, y, z],
                vel: [vx, 0.0, if scene_kind == 5 { 0.0 } else { (rand_f32_local(&mut rng) - 0.5) * 0.04 }],
                rad,
                col,
            });
        }
        let pillar = match scene_kind {
            1 => Some((0.0_f32, 2.55, 0.34, 0.16)),
            2 => Some((1.15_f32, 3.1, 0.22, 0.45)),
            5 => Some((barrier_cx, barrier_z, barrier_hw, 0.30)),
            _ => None,
        };
        let roll_base = if cam_mode == 2 {
            ((if idx.is_multiple_of(2) { 30.0_f32 } else { -35.0_f32 })
                + (rand_f32_local(&mut rng) - 0.5) * 20.0)
                .to_radians()
        } else {
            0.0
        };
        let mut frames = Vec::with_capacity(nf);
        for t in 0..nf {
            let ft = t as f32;
            let (cam_pos, yaw, pitch, roll) = match cam_mode {
                0 => ([0.0_f32, 0.0, 0.0], 0.0, 0.0, 0.0),
                1 => (
                    [0.06 * ft - 0.39, -0.02 * (ft * 0.35).sin(), 0.03 * ft],
                    -0.015 * ft + 0.09,
                    0.01 * (ft * 0.25).cos(),
                    0.0,
                ),
                _ => (
                    [0.05 * ft - 0.32, 0.015 * (ft * 0.3).sin(), 0.025 * ft],
                    -0.012 * ft + 0.08,
                    0.0,
                    roll_base + 0.015 * ft,
                ),
            };
            let rot = so3_from_ypr(yaw, pitch, roll);
            frames.push(render_voe_room_frame(256, 64, cam_pos, rot, 0.85, &objs, pillar, room_tint));

            // Advance rigid-body dynamics with gravity, floor bounce, barrier, and pairwise impacts.
            for (oi, obj) in objs.iter_mut().enumerate() {
                if scene_kind == 2 && oi == 0 && obj.pos[1] + obj.rad < floor_y {
                    obj.vel[1] += 0.045;
                }
                obj.pos[0] += obj.vel[0];
                obj.pos[1] += obj.vel[1];
                obj.pos[2] += obj.vel[2];
                if obj.pos[1] + obj.rad > floor_y {
                    obj.pos[1] = floor_y - obj.rad;
                    obj.vel[1] = -obj.vel[1].abs() * 0.45;
                }
                if let Some((pcx, _pcz, hw_p, _hd_p)) = pillar {
                    if (scene_kind == 2 || scene_kind == 5)
                        && (obj.pos[0] - pcx).abs() < hw_p + obj.rad
                    {
                        obj.vel[0] = -obj.vel[0] * (if scene_kind == 5 { 0.95 } else { 0.85 });
                        // Push sphere cleanly outside solid barrier face.
                        let sign = if obj.pos[0] >= pcx { 1.0 } else { -1.0 };
                        obj.pos[0] = pcx + sign * (hw_p + obj.rad + 0.01);
                    }
                }
            }
            for i in 0..objs.len() {
                for j in (i + 1)..objs.len() {
                    let dx = objs[j].pos[0] - objs[i].pos[0];
                    let dy = objs[j].pos[1] - objs[i].pos[1];
                    let dz = objs[j].pos[2] - objs[i].pos[2];
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    let md = objs[i].rad + objs[j].rad;
                    if d < md && d > 1e-4 {
                        let nx = dx / d;
                        let ny = dy / d;
                        let nz = dz / d;
                        let vn = (objs[j].vel[0] - objs[i].vel[0]) * nx
                            + (objs[j].vel[1] - objs[i].vel[1]) * ny
                            + (objs[j].vel[2] - objs[i].vel[2]) * nz;
                        if vn < 0.0 {
                            objs[i].vel[0] += vn * nx;
                            objs[i].vel[1] += vn * ny;
                            objs[i].vel[2] += vn * nz;
                            objs[j].vel[0] -= vn * nx;
                            objs[j].vel[1] -= vn * ny;
                            objs[j].vel[2] -= vn * nz;
                        }
                    }
                }
            }
        }
        let (parallax, occ) = compute_clip_parallax_score(&frames);
        let shard = Vision3dClipShard {
            flags: M36D_FLAG_HAS_DEPTH_GT | M36D_FLAG_HAS_POSE_GT,
            num_frames: nf as u16,
            rgb_hw: 256,
            depth_hw: 64,
            source_kind: Vision3dSourceKind::MujocoRgbd as u16,
            parallax_score: parallax,
            occlusion_score: occ,
            frames,
        };
        if shard.save_file(&dst).is_ok() {
            if is_val {
                kept_val += 1;
            } else {
                kept_tr += 1;
            }
        }
        if (local_idx + 1) % 500 == 0 || local_idx + 1 == total {
            println!("[mujoco-m36d] {}/{total} train={kept_tr} val={kept_val}", local_idx + 1);
        }
    }
    println!("[mujoco-m36d] DONE train={kept_tr} val={kept_val}");
    Ok(())
}

/// Extracts `CLEVRER` (`CC BY 4.0`) MP4 clips from `data/train/clevrer_m122/video_train.zip`
/// with a strict video-ID split (`00000..09499` train, `09500..09999` val).
pub fn run_extract_clevrer_m36d(
    data_root: &Path,
    train_dir: &Path,
    val_dir: &Path,
    max_train_videos: usize,
    max_val_videos: usize,
    min_parallax: f32,
    second_window: bool,
) -> Result<(), XtaskError> {
    fs::create_dir_all(train_dir).map_err(XtaskError::Io)?;
    fs::create_dir_all(val_dir).map_err(XtaskError::Io)?;
    let zip_path = data_root.join("train/clevrer_m122/video_train.zip");
    if !zip_path.is_file() {
        return Err(XtaskError::Cli(format!(
            "missing CLEVRER archive: {}",
            zip_path.display()
        )));
    }
    let tmp_dir = train_dir.join("_tmp_clevrer");
    fs::create_dir_all(&tmp_dir).map_err(XtaskError::Io)?;
    let coco_hashes = load_coco_val_hashes(data_root);

    let extract_video = |vid_id: usize, dst_dir: &Path, fps: u32, tag: &str| -> Result<bool, ()> {
        let out_m36d = dst_dir.join(format!("clevrer_{vid_id:05}_{tag}.m36d"));
        if out_m36d.is_file() {
            return Ok(true);
        }
        let zip_entry = format!("video_{vid_id:05}.mp4");
        let inner = format!("train_videos/{zip_entry}");
        // Try both `video_train/...` and root archive paths cleanly.
        let mut mp4_path = tmp_dir.join(&zip_entry);
        let st = Command::new("unzip")
            .args([
                "-j",
                "-q",
                "-o",
                &zip_path.to_string_lossy(),
                &format!("*{zip_entry}"),
                "-d",
                &tmp_dir.to_string_lossy(),
            ])
            .status()
            .map_err(|_| ())?;
        if !st.success() || !mp4_path.is_file() {
            let alt = tmp_dir.join(&inner);
            if alt.is_file() {
                mp4_path = alt;
            } else {
                return Err(());
            }
        }
        let ff_out = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-i",
                &mp4_path.to_string_lossy(),
                "-vf",
                &format!("fps={fps},scale=256:256:flags=area"),
                "-frames:v",
                "14",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ])
            .output()
            .map_err(|_| ())?;
        let _ = fs::remove_file(&mp4_path);
        if !ff_out.status.success() {
            return Err(());
        }
        let frame_bytes = 256 * 256 * 3;
        let n_fr = ff_out.stdout.len() / frame_bytes;
        if n_fr < 12 {
            return Err(());
        }
        let frames: Vec<Vision3dFrame> = (0..n_fr.min(14))
            .map(|i| Vision3dFrame {
                rgb_u8: ff_out.stdout[i * frame_bytes..(i + 1) * frame_bytes].to_vec(),
                rgb_hw: 256,
                inv_depth: None,
                depth_hw: 64,
                pose_gt: None,
            })
            .collect();
        let (parallax, occ) = compute_clip_parallax_score(&frames);
        if parallax < min_parallax {
            return Ok(false);
        }
        if let Some(f0) = frames.first() {
            if coco_hashes.contains(&compute_dhash_64(&f0.rgb_u8, 256, 256)) {
                return Ok(false);
            }
        }
        let shard = Vision3dClipShard {
            flags: 0,
            num_frames: frames.len() as u16,
            rgb_hw: 256,
            depth_hw: 64,
            source_kind: Vision3dSourceKind::ClevrerDistilled as u16,
            parallax_score: parallax,
            occlusion_score: occ,
            frames,
        };
        shard.save_file(&out_m36d).map_err(|_| ())?;
        Ok(true)
    };

    let n_tr = max_train_videos.min(9500);
    let n_val = max_val_videos.min(500);
    let mut kept_tr = 0usize;
    let mut kept_val = 0usize;

    // Extract in batched zip invocations for high throughput.
    let batch_sz = 250usize;
    for base in (0..n_tr).step_by(batch_sz) {
        let end = (base + batch_sz).min(n_tr);
        let mut cmd = Command::new("unzip");
        cmd.args(["-j", "-q", "-o", &zip_path.to_string_lossy()]);
        for vid in base..end {
            cmd.arg(format!("*video_{vid:05}.mp4"));
        }
        cmd.args(["-d", &tmp_dir.to_string_lossy()]);
        let _ = cmd.status();
        for vid in base..end {
            let mp4 = tmp_dir.join(format!("video_{vid:05}.mp4"));
            if !mp4.is_file() {
                continue;
            }
            let specs: &[(u32, &str, &str)] = if second_window {
                &[(3u32, "0", "f3"), (5u32, "0", "f5"), (3u32, "1.6", "w1")]
            } else {
                &[(3u32, "0", "f3"), (5u32, "0", "f5")]
            };
            for &(fps, ss, tag) in specs {
                let out_m36d = train_dir.join(format!("clevrer_{vid:05}_{tag}.m36d"));
                if out_m36d.is_file() {
                    kept_tr += 1;
                    continue;
                }
                let mut ff_cmd = Command::new("ffmpeg");
                ff_cmd.args(["-v", "error"]);
                if ss != "0" {
                    ff_cmd.args(["-ss", ss]);
                }
                if let Ok(ff_out) = ff_cmd
                    .args([
                        "-i",
                        &mp4.to_string_lossy(),
                        "-vf",
                        &format!("fps={fps},scale=256:256:flags=area"),
                        "-frames:v",
                        "14",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "pipe:1",
                    ])
                    .output()
                {
                    let fb = 256 * 256 * 3;
                    let nf = ff_out.stdout.len() / fb;
                    if ff_out.status.success() && nf >= 12 {
                        let frames: Vec<Vision3dFrame> = (0..nf.min(14))
                            .map(|i| Vision3dFrame {
                                rgb_u8: ff_out.stdout[i * fb..(i + 1) * fb].to_vec(),
                                rgb_hw: 256,
                                inv_depth: None,
                                depth_hw: 64,
                                pose_gt: None,
                            })
                            .collect();
                        let (parallax, occ) = compute_clip_parallax_score(&frames);
                        if parallax >= min_parallax {
                            let shard = Vision3dClipShard {
                                flags: 0,
                                num_frames: frames.len() as u16,
                                rgb_hw: 256,
                                depth_hw: 64,
                                source_kind: Vision3dSourceKind::ClevrerDistilled as u16,
                                parallax_score: parallax,
                                occlusion_score: occ,
                                frames,
                            };
                            if shard.save_file(&out_m36d).is_ok() {
                                kept_tr += 1;
                            }
                        }
                    }
                }
            }
            let _ = fs::remove_file(&mp4);
        }
        if end.is_multiple_of(1000) || end == n_tr {
            println!("[clevrer train] {end}/{n_tr} videos processed, kept_clips={kept_tr}");
        }
    }

    for vid in 9500..(9500 + n_val) {
        if let Ok(true) = extract_video(vid, val_dir, 3, "f3") {
            kept_val += 1;
        }
    }
    let _ = fs::remove_dir_all(&tmp_dir);
    println!("[clevrer] DONE kept_train={kept_tr} kept_val={kept_val}");
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoeDevPairEntry {
    pub pair_id: String,
    pub principle: String,
    pub camera_regime: String,
    pub possible_file: String,
    pub impossible_file: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoeDevManifest {
    pub suite: String,
    pub total_pairs: usize,
    pub pairs: Vec<VoeDevPairEntry>,
}

fn rand_f32_local(s: &mut u64) -> f32 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

#[derive(Clone)]
struct SphereObj {
    pos: [f32; 3],
    vel: [f32; 3],
    rad: f32,
    col: [f32; 3],
}

/// Renders one clean 3D enclosed-room pinhole z-buffer frame with floor, back/side walls,
/// optional vertical occluder pillar, and moving spheres (supporting exact matched-state
/// physical counterfactual pairs with ZERO cross-video texture seams).
#[allow(clippy::too_many_arguments)]
fn render_voe_room_frame(
    hw: usize,
    depth_hw: usize,
    cam_pos: [f32; 3],
    cam_rot: [[f32; 3]; 3],
    focal_norm: f32,
    objs: &[SphereObj],
    pillar: Option<(f32, f32, f32, f32)>, // (cx, cz, half_w, half_d)
    room_tint: [f32; 3],
) -> Vision3dFrame {
    let f_px = focal_norm * hw as f32;
    let cx = (hw as f32 - 1.0) * 0.5;
    let cy = (hw as f32 - 1.0) * 0.5;
    let mut rgb = vec![0u8; hw * hw * 3];
    let mut depth = vec![15.0_f32; hw * hw];
    let room_hw = 3.2_f32;
    let back_z = 5.2_f32;
    let floor_y = 0.85_f32; // Y-down optical frame

    for r in 0..hw {
        let dy = (r as f32 - cy) / f_px;
        for c in 0..hw {
            let dx = (c as f32 - cx) / f_px;
            let dl = (dx * dx + dy * dy + 1.0).sqrt();
            let dir_cam = [dx / dl, dy / dl, 1.0 / dl];
            let dir = [
                cam_rot[0][0] * dir_cam[0] + cam_rot[0][1] * dir_cam[1] + cam_rot[0][2] * dir_cam[2],
                cam_rot[1][0] * dir_cam[0] + cam_rot[1][1] * dir_cam[1] + cam_rot[1][2] * dir_cam[2],
                cam_rot[2][0] * dir_cam[0] + cam_rot[2][1] * dir_cam[1] + cam_rot[2][2] * dir_cam[2],
            ];
            let mut t_best = 18.0_f32;
            let mut col = [room_tint[0] * 0.85, room_tint[1] * 0.88, room_tint[2] * 0.92];

            // Floor plane y = floor_y
            if dir[1] > 1e-4 {
                let t = (floor_y - cam_pos[1]) / dir[1];
                if t > 0.1 && t < t_best {
                    let hx = cam_pos[0] + dir[0] * t;
                    let hz = cam_pos[2] + dir[2] * t;
                    let chk = (((hx * 2.0).floor() as i32 + (hz * 2.0).floor() as i32) & 1) as f32;
                    t_best = t;
                    let s = 0.55 + 0.25 * chk;
                    col = [room_tint[0] * s, room_tint[1] * s * 0.96, room_tint[2] * s * 0.90];
                }
            }
            // Back wall z = back_z
            if dir[2] > 1e-4 {
                let t = (back_z - cam_pos[2]) / dir[2];
                if t > 0.1 && t < t_best {
                    let hx = cam_pos[0] + dir[0] * t;
                    let hy = cam_pos[1] + dir[1] * t;
                    let band = ((((hx * 1.5).sin() * (hy * 1.5).cos()) * 0.5 + 0.5) * 0.16) + 0.72;
                    t_best = t;
                    col = [room_tint[0] * band, room_tint[1] * band, room_tint[2] * band];
                }
            }
            // Side walls x = ±room_hw
            for sx in [-room_hw, room_hw] {
                if dir[0].abs() > 1e-4 {
                    let t = (sx - cam_pos[0]) / dir[0];
                    if t > 0.1 && t < t_best {
                        let hz = cam_pos[2] + dir[2] * t;
                        let hy = cam_pos[1] + dir[1] * t;
                        let band = 0.65 + 0.15 * ((hz * 2.0 + hy).sin() * 0.5 + 0.5);
                        t_best = t;
                        col = [room_tint[0] * band * 0.9, room_tint[1] * band * 0.92, room_tint[2] * band];
                    }
                }
            }
            // Optional vertical occluder pillar (AABB slab).
            if let Some((pcx, pcz, hw_p, hd_p)) = pillar {
                let mut tmin = 0.1_f32;
                let mut tmax = t_best;
                let slabs = [
                    (cam_pos[0], dir[0], pcx - hw_p, pcx + hw_p),
                    (cam_pos[1], dir[1], -1.2, floor_y),
                    (cam_pos[2], dir[2], pcz - hd_p, pcz + hd_p),
                ];
                let mut hit = true;
                for (o, d, b0, b1) in slabs {
                    if d.abs() < 1e-5 {
                        if o < b0 || o > b1 {
                            hit = false;
                            break;
                        }
                    } else {
                        let mut t0 = (b0 - o) / d;
                        let mut t1 = (b1 - o) / d;
                        if t0 > t1 {
                            std::mem::swap(&mut t0, &mut t1);
                        }
                        tmin = tmin.max(t0);
                        tmax = tmax.min(t1);
                        if tmin > tmax {
                            hit = false;
                            break;
                        }
                    }
                }
                if hit && tmin < t_best {
                    t_best = tmin;
                    let hy = cam_pos[1] + dir[1] * tmin;
                    let grain = 0.72 + 0.18 * (hy * 8.0).sin().abs();
                    col = [0.24 * grain, 0.28 * grain, 0.34 * grain];
                }
            }
            // Spheres.
            for obj in objs {
                let oc = [
                    cam_pos[0] - obj.pos[0],
                    cam_pos[1] - obj.pos[1],
                    cam_pos[2] - obj.pos[2],
                ];
                let b = oc[0] * dir[0] + oc[1] * dir[1] + oc[2] * dir[2];
                let c_val = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - obj.rad * obj.rad;
                let disc = b * b - c_val;
                if disc > 0.0 {
                    let t = -b - disc.sqrt();
                    if t > 0.1 && t < t_best {
                        t_best = t;
                        let hp = [
                            cam_pos[0] + dir[0] * t - obj.pos[0],
                            cam_pos[1] + dir[1] * t - obj.pos[1],
                            cam_pos[2] + dir[2] * t - obj.pos[2],
                        ];
                        let inv_r = 1.0 / obj.rad.max(1e-4);
                        let nx = hp[0] * inv_r;
                        let ny = hp[1] * inv_r;
                        let nz = hp[2] * inv_r;
                        let ndl = (nx * -0.45 + ny * -0.75 + nz * -0.48).max(0.18);
                        col = [
                            (obj.col[0] * (0.28 + 0.92 * ndl)).clamp(0.0, 1.0),
                            (obj.col[1] * (0.28 + 0.92 * ndl)).clamp(0.0, 1.0),
                            (obj.col[2] * (0.28 + 0.92 * ndl)).clamp(0.0, 1.0),
                        ];
                    }
                }
            }
            let z_planar = (t_best * dir_cam[2]).clamp(0.05, 50.0);
            depth[r * hw + c] = z_planar;
            let o = (r * hw + c) * 3;
            rgb[o] = (col[0].clamp(0.0, 1.0) * 255.0) as u8;
            rgb[o + 1] = (col[1].clamp(0.0, 1.0) * 255.0) as u8;
            rgb[o + 2] = (col[2].clamp(0.0, 1.0) * 255.0) as u8;
        }
    }
    let step = hw / depth_hw;
    let mut inv_depth = vec![0.1_f32; depth_hw * depth_hw];
    for dr in 0..depth_hw {
        for dc in 0..depth_hw {
            let sr = (dr * step + step / 2).min(hw - 1);
            let sc = (dc * step + step / 2).min(hw - 1);
            inv_depth[dr * depth_hw + dc] = (1.0 / depth[sr * hw + sc]).clamp(0.04, 20.0);
        }
    }
    let pose_gt = [
        cam_rot[0][0], cam_rot[0][1], cam_rot[0][2],
        cam_rot[1][0], cam_rot[1][1], cam_rot[1][2],
        cam_rot[2][0], cam_rot[2][1], cam_rot[2][2],
        cam_pos[0], cam_pos[1], cam_pos[2],
        focal_norm,
    ];
    Vision3dFrame {
        rgb_u8: rgb,
        rgb_hw: hw as u16,
        inv_depth: Some(inv_depth),
        depth_hw: depth_hw as u16,
        pose_gt: Some(pose_gt),
    }
}

fn so3_from_ypr(yaw: f32, pitch: f32, roll: f32) -> [[f32; 3]; 3] {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sr, cr) = roll.sin_cos();
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]];
    let rz = [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]];
    let mul = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| {
        let mut c = [[0.0_f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        c
    };
    mul(mul(ry, rx), rz)
}

/// Generates the disjoint 400-pair permissive 4-principle 3D VoE Dev Suite (`m139_voe_dev`).
///
/// Uses `nf = 20` frames (`w = 8` clean warmup frames `0..8`, physical event strictly at
/// `t = 10..12`, and `8` post-event observation frames `12..20`).
pub fn run_build_voe_dev_suite(
    data_root: &Path,
    out_dir: &Path,
    pairs_per_principle: usize,
) -> Result<(), XtaskError> {
    fs::create_dir_all(out_dir).map_err(XtaskError::Io)?;
    let principles = ["permanence", "immutability", "continuity", "solidity"];
    let total_pairs = pairs_per_principle * principles.len();
    let mut pairs = Vec::with_capacity(total_pairs);
    let nf = 20usize;

    for (pi, &principle) in principles.iter().enumerate() {
        for idx in 0..pairs_per_principle {
            let mut rng = 0x139D_E000_0000_0000u64 ^ ((pi as u64) << 20) ^ (idx as u64);
            let cam_mode = idx % 3; // 0=Fixed, 1=Moving, 2=Roll30_45
            let camera_regime = match cam_mode {
                0 => "Fixed",
                1 => "Moving",
                _ => "Roll30_45",
            };
            let room_tint = [
                0.55 + rand_f32_local(&mut rng) * 0.35,
                0.55 + rand_f32_local(&mut rng) * 0.35,
                0.55 + rand_f32_local(&mut rng) * 0.35,
            ];
            let dir_sign = if idx % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let rad = 0.24 + rand_f32_local(&mut rng) * 0.14;
            let obj_col = [
                0.25 + rand_f32_local(&mut rng) * 0.72,
                0.25 + rand_f32_local(&mut rng) * 0.72,
                0.25 + rand_f32_local(&mut rng) * 0.72,
            ];
            let alt_col = [1.0 - obj_col[0], (obj_col[1] + 0.45) % 1.0, 1.0 - obj_col[2]];
            let z_obj = 3.0 + rand_f32_local(&mut rng) * 0.9;
            // Start far enough that the ball reaches the occluder/barrier strictly AFTER the
            // w=8 warmup window (at t = 10..11) and has 8 full post-event frames (12..20).
            let x0_mag = 1.95_f32;
            let x0 = -dir_sign * x0_mag;
            let barrier_hw = 0.28_f32;
            let vx = if principle == "solidity" {
                dir_sign * ((x0_mag - (barrier_hw + rad)) / 10.5)
            } else {
                dir_sign * ((x0_mag - 0.15) / 10.5)
            };
            let y0 = 0.85 - rad;

            let pillar = match principle {
                // Transverse solid barrier at the exact same Z plane as the moving sphere.
                "solidity" => Some((0.0_f32, z_obj, barrier_hw, 0.32)),
                // Foreground occluder pillar strictly in front of the sphere's path.
                _ => Some((0.0_f32, z_obj - 0.55, 0.34, 0.16)),
            };
            let mut frames_pl = Vec::with_capacity(nf);
            let mut frames_im = Vec::with_capacity(nf);
            let mut obj_pl = SphereObj {
                pos: [x0, y0, z_obj],
                vel: [vx, 0.0, 0.0],
                rad,
                col: obj_col,
            };
            let mut obj_im = obj_pl.clone();
            let roll_base = if cam_mode == 2 {
                let mag = if idx % 4 == 0 { 30.0_f32 } else { 45.0_f32 };
                (if idx % 6 < 3 { mag } else { -mag }).to_radians()
            } else {
                0.0
            };

            for t in 0..nf {
                let ft = t as f32;
                let (cam_pos, yaw, pitch, roll) = match cam_mode {
                    0 => ([0.0_f32, 0.0, 0.0], 0.0, 0.0, 0.0),
                    1 => (
                        [0.042 * ft - 0.40, -0.015 * (ft * 0.25).sin(), 0.02 * ft],
                        -0.010 * ft + 0.09,
                        0.0,
                        0.0,
                    ),
                    _ => (
                        [0.036 * ft - 0.34, 0.0, 0.018 * ft],
                        -0.008 * ft + 0.08,
                        0.0,
                        roll_base + 0.009 * ft,
                    ),
                };
                let rot = so3_from_ypr(yaw, pitch, roll);

                let vis_pl = vec![obj_pl.clone()];
                let vis_im = if principle == "permanence" && t >= 12 {
                    Vec::new()
                } else {
                    vec![obj_im.clone()]
                };
                frames_pl.push(render_voe_room_frame(256, 64, cam_pos, rot, 0.85, &vis_pl, pillar, room_tint));
                frames_im.push(render_voe_room_frame(256, 64, cam_pos, rot, 0.85, &vis_im, pillar, room_tint));

                // Physics step.
                if principle == "solidity" {
                    // Plausible: bounces elastically off solid barrier face at t ~ 10..11.
                    let next_x = obj_pl.pos[0] + obj_pl.vel[0];
                    if next_x.abs() < barrier_hw + obj_pl.rad
                        && obj_pl.pos[0].abs() >= barrier_hw + obj_pl.rad
                    {
                        obj_pl.vel[0] = -obj_pl.vel[0];
                        obj_pl.pos[0] += obj_pl.vel[0];
                    } else {
                        obj_pl.pos[0] = next_x;
                    }
                    // Impossible: penetrates straight through the solid barrier!
                    obj_im.pos[0] += obj_im.vel[0];
                } else {
                    obj_pl.pos[0] += obj_pl.vel[0];
                    if principle == "immutability" && t == 11 {
                        obj_im.col = alt_col;
                        obj_im.rad = (rad * 1.45).clamp(0.18, 0.52);
                        obj_im.pos[1] = 0.85 - obj_im.rad;
                    }
                    if principle == "continuity" && t == 11 {
                        obj_im.pos[0] += dir_sign * 1.15;
                    } else {
                        obj_im.pos[0] += obj_im.vel[0];
                    }
                }
            }

            let pair_id = format!("{principle}_{idx:03}");
            let pl_name = format!("{pair_id}_pos.m36d");
            let im_name = format!("{pair_id}_imp.m36d");
            let (p_pl, o_pl) = compute_clip_parallax_score(&frames_pl);
            let (p_im, o_im) = compute_clip_parallax_score(&frames_im);
            Vision3dClipShard {
                flags: M36D_FLAG_HAS_DEPTH_GT | M36D_FLAG_HAS_POSE_GT,
                num_frames: nf as u16,
                rgb_hw: 256,
                depth_hw: 64,
                source_kind: Vision3dSourceKind::Pinhole3dZbuf as u16,
                parallax_score: p_pl,
                occlusion_score: o_pl,
                frames: frames_pl,
            }
            .save_file(&out_dir.join(&pl_name))?;
            Vision3dClipShard {
                flags: M36D_FLAG_HAS_DEPTH_GT | M36D_FLAG_HAS_POSE_GT,
                num_frames: nf as u16,
                rgb_hw: 256,
                depth_hw: 64,
                source_kind: Vision3dSourceKind::Pinhole3dZbuf as u16,
                parallax_score: p_im,
                occlusion_score: o_im,
                frames: frames_im,
            }
            .save_file(&out_dir.join(&im_name))?;
            pairs.push(VoeDevPairEntry {
                pair_id,
                principle: principle.to_string(),
                camera_regime: camera_regime.to_string(),
                possible_file: pl_name,
                impossible_file: im_name,
            });
        }
    }

    let manifest = VoeDevManifest {
        suite: "m139_voe_dev_v1".to_string(),
        total_pairs: pairs.len(),
        pairs,
    };
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).map_err(|e| XtaskError::Cli(e.to_string()))?,
    )
    .map_err(XtaskError::Io)?;
    println!(
        "[build-voe-dev] wrote {} pairs to {}",
        manifest.total_pairs,
        out_dir.display()
    );
    run_audit_licenses(data_root)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m139_0_kubric_ray_depth_and_blender_to_opencv_pose() {
        // Ray depth at corner of image must shrink to smaller planar Z!
        let hw = 16usize;
        let ray = vec![4.0_f32; hw * hw];
        let inv_d = kubric_ray_depth_to_planar_inv_depth(&ray, hw, hw, 0.85);
        let center_d = inv_d[(hw / 2) * hw + (hw / 2)];
        let corner_d = inv_d[0];
        assert!(corner_d > center_d, "corner inv_depth {corner_d} must exceed center {center_d}");

        // Identity Blender quaternion [1,0,0,0] flips Y and Z -> diag(1,-1,-1), det == +1!
        let c2w = kubric_blender_quat_to_opencv_c2w([1.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0], 1.0);
        let det = c2w[0] * (c2w[4] * c2w[8] - c2w[5] * c2w[7])
            - c2w[1] * (c2w[3] * c2w[8] - c2w[5] * c2w[6])
            + c2w[2] * (c2w[3] * c2w[7] - c2w[4] * c2w[6]);
        assert!((det - 1.0).abs() < 1e-4, "det={det}");
        assert!((c2w[4] + 1.0).abs() < 1e-4 && (c2w[8] + 1.0).abs() < 1e-4);
    }

    #[test]
    fn m139_0_tartanair_ned_to_opencv_det_is_one() {
        let c2w = tartanair_ned_pose_to_opencv_c2w([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], 0.667);
        let det = c2w[0] * (c2w[4] * c2w[8] - c2w[5] * c2w[7])
            - c2w[1] * (c2w[3] * c2w[8] - c2w[5] * c2w[6])
            + c2w[2] * (c2w[3] * c2w[7] - c2w[4] * c2w[6]);
        assert!((det - 1.0).abs() < 1e-4, "det={det}");
    }
}
