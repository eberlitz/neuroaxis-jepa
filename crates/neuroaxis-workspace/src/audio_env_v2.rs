//! M146-3 v2: Sequence-preserving `AudioEnvEncoderV2` (`GroupNorm` `10×16` overlapping stem,
//! 4L `SwiGLU` Transformer `d=384, h=6`, decoupled shift-invariant salience pooling vs
//! chronological early/late temporal order heads) + residual `AudioTextProjV2` (`384→512`).
//!
//! Verified on Colab A100 (`0` ESC-50 Freesound-ID overlap, `0` CC-BY-NC):
//! - Zero-shot `ESC-50 Fold 5` (10-tmpl `col_znorm`): **`46.00%`** (`3.4×` baseline `13.5%`)
//! - Temporal order probe (`A⊕B` vs `B⊕A`): **`95.65%`** (peak **`96.7%`**)
//! - `SpeechCommands v2` (`11,005` eval): **`95.52%`** (final **`95.6%`**)

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::conv::{Conv1d, Conv1dConfig, Conv2d, Conv2dConfig};
use burn::nn::{
    GroupNorm, GroupNormConfig, Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    PaddingConfig1d, PaddingConfig2d,
};
use burn::prelude::*;
use burn::tensor::{DType, Tensor, TensorData, activation};

use crate::WorkspaceError;
use crate::neural_encoders::{AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES};

/// Magic header for canonical little-endian FP32 archives exported by M146-3 v2 Python scripts.
pub const NRFP32V1_MAGIC: &[u8; 8] = b"NRFP32V1";

/// Model dimensions matching `scripts/train_m146_3_audio_v2_pytorch.py`.
pub const AUDIO_V2_D_MODEL: usize = 384;
pub const AUDIO_V2_N_HEADS: usize = 6;
pub const AUDIO_V2_N_LAYERS: usize = 4;
pub const AUDIO_V2_D_FF: usize = 1152;
pub const AUDIO_V2_OUT_DIM: usize = 512;
pub const AUDIO_V2_FREQ_BINS: usize = 10;
pub const AUDIO_V2_TIME_STEPS: usize = 16;

fn l2_normalize_rows(x: Tensor<2>) -> Tensor<2> {
    let norm = x
        .clone()
        .cast(DType::F32)
        .square()
        .sum_dim(1)
        .clamp_min(1e-12)
        .sqrt()
        .cast(x.dtype());
    x / norm
}

/// Parsed `NRFP32V1` tensor map: `name -> (shape, little-endian f32 data)`.
pub type TensorMap = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Loads all tensors from an `NRFP32V1` archive (`u32` dims).
pub fn read_nrfp32v1(path: &Path) -> Result<TensorMap, WorkspaceError> {
    let mut r = BufReader::new(File::open(path).map_err(|e| WorkspaceError::Store(e.to_string()))?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)
        .map_err(|e| WorkspaceError::Store(format!("read NRFP32V1 magic: {e}")))?;
    if &magic != NRFP32V1_MAGIC {
        return Err(WorkspaceError::Store("invalid NRFP32V1 magic header".into()));
    }
    let mut u32_buf = [0u8; 4];
    r.read_exact(&mut u32_buf)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let n_tensors = u32::from_le_bytes(u32_buf) as usize;
    let mut map = HashMap::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        r.read_exact(&mut u32_buf)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let name_len = u32::from_le_bytes(u32_buf) as usize;
        let mut nb = vec![0u8; name_len];
        r.read_exact(&mut nb)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let name = String::from_utf8(nb)
            .map_err(|e| WorkspaceError::Store(format!("invalid tensor utf8: {e}")))?;
        r.read_exact(&mut u32_buf)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let ndim = u32::from_le_bytes(u32_buf) as usize;
        let mut shape = Vec::with_capacity(ndim);
        let mut numel = 1usize;
        for _ in 0..ndim {
            r.read_exact(&mut u32_buf)
                .map_err(|e| WorkspaceError::Store(e.to_string()))?;
            let d = u32::from_le_bytes(u32_buf) as usize;
            shape.push(d);
            numel = numel
                .checked_mul(d)
                .ok_or_else(|| WorkspaceError::Store(format!("shape overflow for {name}")))?;
        }
        let mut raw = vec![0u8; numel * 4];
        r.read_exact(&mut raw)
            .map_err(|e| WorkspaceError::Store(format!("read {name}: {e}")))?;
        let data: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        map.insert(name, (shape, data));
    }
    Ok(map)
}

fn take_tensor<const D: usize>(
    map: &mut TensorMap,
    name: &str,
    expected: [usize; D],
    device: &Device,
) -> Result<Tensor<D>, WorkspaceError> {
    let (shape, data) = map
        .remove(name)
        .ok_or_else(|| WorkspaceError::Store(format!("missing tensor '{name}'")))?;
    if shape.as_slice() != expected.as_slice() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "tensor '{name}' shape {shape:?} != {expected:?}"
        )));
    }
    Ok(Tensor::<D>::from_data(TensorData::new(data, expected), device))
}

fn load_linear_w(
    map: &mut TensorMap,
    lin: &mut Linear,
    name: &str,
    out_d: usize,
    in_d: usize,
    device: &Device,
) -> Result<(), WorkspaceError> {
    let (shape, data) = map
        .remove(name)
        .ok_or_else(|| WorkspaceError::Store(format!("missing tensor '{name}'")))?;
    if shape != [out_d, in_d] {
        return Err(WorkspaceError::InvalidConfig(format!(
            "tensor '{name}' shape {shape:?} != [{out_d}, {in_d}]"
        )));
    }
    let mut tr = vec![0.0f32; in_d * out_d];
    for o in 0..out_d {
        for i in 0..in_d {
            tr[i * out_d + o] = data[o * in_d + i];
        }
    }
    lin.weight = Param::from_tensor(Tensor::<2>::from_data(
        TensorData::new(tr, [in_d, out_d]),
        device,
    ));
    Ok(())
}

fn load_linear_wb(
    map: &mut TensorMap,
    lin: &mut Linear,
    prefix: &str,
    out_d: usize,
    in_d: usize,
    device: &Device,
) -> Result<(), WorkspaceError> {
    load_linear_w(map, lin, &format!("{prefix}.weight"), out_d, in_d, device)?;
    lin.bias = Some(Param::from_tensor(take_tensor::<1>(
        map,
        &format!("{prefix}.bias"),
        [out_d],
        device,
    )?));
    Ok(())
}

fn load_ln(
    map: &mut TensorMap,
    ln: &mut LayerNorm,
    prefix: &str,
    d: usize,
    device: &Device,
) -> Result<(), WorkspaceError> {
    ln.gamma = Param::from_tensor(take_tensor::<1>(
        map,
        &format!("{prefix}.weight"),
        [d],
        device,
    )?);
    ln.beta = Some(Param::from_tensor(take_tensor::<1>(
        map,
        &format!("{prefix}.bias"),
        [d],
        device,
    )?));
    Ok(())
}

fn load_gn(
    map: &mut TensorMap,
    gn: &mut GroupNorm,
    prefix: &str,
    c: usize,
    device: &Device,
) -> Result<(), WorkspaceError> {
    gn.gamma = Some(Param::from_tensor(take_tensor::<1>(
        map,
        &format!("{prefix}.weight"),
        [c],
        device,
    )?));
    gn.beta = Some(Param::from_tensor(take_tensor::<1>(
        map,
        &format!("{prefix}.bias"),
        [c],
        device,
    )?));
    Ok(())
}

#[derive(Module, Debug)]
struct AudioSwiGlu {
    w12: Linear,
    w3: Linear,
}

impl AudioSwiGlu {
    fn new(d: usize, ff: usize, device: &Device) -> Self {
        Self {
            w12: LinearConfig::new(d, ff * 2).with_bias(false).init(device),
            w3: LinearConfig::new(ff, d).with_bias(false).init(device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, n, _] = x.dims();
        let h = self.w12.forward(x);
        let mid = h.dims()[2] / 2;
        let a = h.clone().slice([0..b, 0..n, 0..mid]);
        let g = h.slice([0..b, 0..n, mid..(mid * 2)]);
        self.w3.forward(activation::silu(a) * g)
    }
}

#[derive(Module, Debug)]
struct AudioBlockV2 {
    ln1: LayerNorm,
    qkv: Linear,
    o_proj: Linear,
    ln2: LayerNorm,
    mlp: AudioSwiGlu,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl AudioBlockV2 {
    fn new(d: usize, n_heads: usize, ff: usize, device: &Device) -> Self {
        let head_dim = d / n_heads;
        Self {
            ln1: LayerNormConfig::new(d).init(device),
            qkv: LinearConfig::new(d, d * 3).with_bias(false).init(device),
            o_proj: LinearConfig::new(d, d).with_bias(false).init(device),
            ln2: LayerNormConfig::new(d).init(device),
            mlp: AudioSwiGlu::new(d, ff, device),
            n_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, n, d] = x.dims();
        let qkv = self
            .qkv
            .forward(self.ln1.forward(x.clone()))
            .reshape([b, n, 3, self.n_heads, self.head_dim])
            .permute([2, 0, 3, 1, 4]);
        let q = qkv.clone().slice([0..1, 0..b, 0..self.n_heads, 0..n, 0..self.head_dim]).reshape([b, self.n_heads, n, self.head_dim]);
        let k = qkv.clone().slice([1..2, 0..b, 0..self.n_heads, 0..n, 0..self.head_dim]).reshape([b, self.n_heads, n, self.head_dim]);
        let v = qkv.slice([2..3, 0..b, 0..self.n_heads, 0..n, 0..self.head_dim]).reshape([b, self.n_heads, n, self.head_dim]);
        let attn = activation::softmax(q.matmul(k.swap_dims(2, 3)) * self.scale, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, n, d]);
        let x = x + self.o_proj.forward(ctx);
        x.clone() + self.mlp.forward(self.ln2.forward(x))
    }
}

/// Sequence-preserving `M146-3 v2` environmental audio tower.
#[derive(Module, Debug)]
pub struct AudioEnvEncoderV2 {
    stem_c1: Conv2d,
    stem_gn1: GroupNorm,
    stem_c2: Conv2d,
    stem_gn2: GroupNorm,
    stem_c3: Conv2d,
    stem_gn3: GroupNorm,
    freq_emb: Param<Tensor<4>>,
    time_emb: Param<Tensor<4>>,
    blocks: Vec<AudioBlockV2>,
    ln_out: LayerNorm,
    sal_gate: Linear,
    event_fc1: Linear,
    event_ln: LayerNorm,
    event_fc2: Linear,
    temp_conv: Conv1d,
    half_gate: Linear,
    early_proj: Linear,
    late_proj: Linear,
    sc_head: Linear,
    d_model: usize,
    out_dim: usize,
}

impl AudioEnvEncoderV2 {
    pub fn new(device: &Device) -> Self {
        let d = AUDIO_V2_D_MODEL;
        let out = AUDIO_V2_OUT_DIM;
        let blocks = (0..AUDIO_V2_N_LAYERS)
            .map(|_| AudioBlockV2::new(d, AUDIO_V2_N_HEADS, AUDIO_V2_D_FF, device))
            .collect();
        let init = Initializer::Normal { mean: 0.0, std: 0.02 };
        Self {
            stem_c1: Conv2dConfig::new([1, 64], [3, 3])
                .with_stride([1, 1])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(device),
            stem_gn1: GroupNormConfig::new(8, 64).init(device),
            stem_c2: Conv2dConfig::new([64, 192], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(device),
            stem_gn2: GroupNormConfig::new(16, 192).init(device),
            stem_c3: Conv2dConfig::new([192, d], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(device),
            stem_gn3: GroupNormConfig::new(16, d).init(device),
            freq_emb: init.init([1, AUDIO_V2_FREQ_BINS, 1, d], device),
            time_emb: init.init([1, 1, AUDIO_V2_TIME_STEPS, d], device),
            blocks,
            ln_out: LayerNormConfig::new(d).init(device),
            sal_gate: LinearConfig::new(d, 2).init(device),
            event_fc1: LinearConfig::new(d * 3, out).init(device),
            event_ln: LayerNormConfig::new(out).init(device),
            event_fc2: LinearConfig::new(out, out).init(device),
            temp_conv: Conv1dConfig::new(d, d, 3)
                .with_padding(PaddingConfig1d::Explicit(1, 1))
                .init(device),
            half_gate: LinearConfig::new(d, 1).init(device),
            early_proj: LinearConfig::new(d, out).with_bias(false).init(device),
            late_proj: LinearConfig::new(d, out).with_bias(false).init(device),
            sc_head: LinearConfig::new(d * 3, 35).init(device),
            d_model: d,
            out_dim: out,
        }
    }

    /// Returns `(z_hub, z_early, z_late)` each `[B, 512]` L2-normalized.
    pub fn forward_hub_and_order(&self, mel_b1ft: Tensor<4>) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let x = activation::gelu(self.stem_gn1.forward(self.stem_c1.forward(mel_b1ft)));
        let x = activation::gelu(self.stem_gn2.forward(self.stem_c2.forward(x)));
        let x = activation::gelu(self.stem_gn3.forward(self.stem_c3.forward(x)));
        let [b, d, f, t] = x.dims();
        let x = x.permute([0, 2, 3, 1]) + self.freq_emb.val() + self.time_emb.val();
        let mut toks = x.reshape([b, f * t, d]);
        for blk in &self.blocks {
            toks = blk.forward(toks);
        }
        let toks = self.ln_out.forward(toks); // [B, 160, D]

        // 1. Shift-invariant salience attention pooling (2 heads + max)
        let w = activation::softmax(self.sal_gate.forward(toks.clone()), 1); // [B, 160, 2]
        let w0 = w.clone().slice([0..b, 0..(f * t), 0..1]).swap_dims(1, 2);
        let w1 = w.slice([0..b, 0..(f * t), 1..2]).swap_dims(1, 2);
        let sal0 = w0.matmul(toks.clone()).reshape([b, d]);
        let sal1 = w1.matmul(toks.clone()).reshape([b, d]);
        let mx = toks.clone().max_dim(1).reshape([b, d]);
        let feat_ev = Tensor::cat(vec![sal0, sal1, mx], 1); // [B, 3*D]
        let h_ev = activation::gelu(self.event_ln.forward(self.event_fc1.forward(feat_ev)));
        let z_hub = l2_normalize_rows(self.event_fc2.forward(h_ev));

        // 2. Chronological early/late temporal pooling
        let seq = toks.reshape([b, f, t, d]).mean_dim(1).reshape([b, t, d]);
        let conv = activation::gelu(self.temp_conv.forward(seq.clone().swap_dims(1, 2))).swap_dims(1, 2);
        let seq = seq + conv;
        let half = t / 2;
        let s_e = seq.clone().slice([0..b, 0..half, 0..d]);
        let s_l = seq.slice([0..b, half..t, 0..d]);
        let we = activation::softmax(self.half_gate.forward(s_e.clone()), 1);
        let wl = activation::softmax(self.half_gate.forward(s_l.clone()), 1);
        let he = (s_e * we).sum_dim(1).reshape([b, d]);
        let hl = (s_l * wl).sum_dim(1).reshape([b, d]);
        let z_early = l2_normalize_rows(self.early_proj.forward(he));
        let z_late = l2_normalize_rows(self.late_proj.forward(hl));
        (z_hub, z_early, z_late)
    }

    pub fn forward_mel_valid(
        &self,
        flat_mel: &[f32],
        batch_n: usize,
        infer_device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if batch_n == 0 {
            return Ok(Vec::new());
        }
        let expected = batch_n * AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
        if flat_mel.len() != expected {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected} mel floats for batch_n={batch_n}, got {}",
                flat_mel.len()
            )));
        }
        let x = Tensor::<4>::from_data(
            TensorData::new(
                flat_mel.to_vec(),
                [batch_n, 1, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES],
            ),
            infer_device,
        );
        self.forward_hub_and_order(x)
            .0
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))
    }

    /// Imports `audio.*` tensors from an `NRFP32V1` archive (ignoring `txt_proj.*` / `fsd_head.*`).
    pub fn import_nrfp32(mut self, path: &Path, device: &Device) -> Result<Self, WorkspaceError> {
        let mut map = read_nrfp32v1(path)?;
        let d = self.d_model;
        let out = self.out_dim;
        self.stem_c1.weight = Param::from_tensor(take_tensor::<4>(&mut map, "audio.conv_stem.0.weight", [64, 1, 3, 3], device)?);
        load_gn(&mut map, &mut self.stem_gn1, "audio.conv_stem.1", 64, device)?;
        self.stem_c2.weight = Param::from_tensor(take_tensor::<4>(&mut map, "audio.conv_stem.3.weight", [192, 64, 3, 3], device)?);
        load_gn(&mut map, &mut self.stem_gn2, "audio.conv_stem.4", 192, device)?;
        self.stem_c3.weight = Param::from_tensor(take_tensor::<4>(&mut map, "audio.conv_stem.6.weight", [d, 192, 3, 3], device)?);
        load_gn(&mut map, &mut self.stem_gn3, "audio.conv_stem.7", d, device)?;
        self.freq_emb = Param::from_tensor(take_tensor::<4>(&mut map, "audio.freq_emb", [1, AUDIO_V2_FREQ_BINS, 1, d], device)?);
        self.time_emb = Param::from_tensor(take_tensor::<4>(&mut map, "audio.time_emb", [1, 1, AUDIO_V2_TIME_STEPS, d], device)?);
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            load_ln(&mut map, &mut blk.ln1, &format!("audio.blocks.{i}.ln1"), d, device)?;
            load_linear_w(&mut map, &mut blk.qkv, &format!("audio.blocks.{i}.qkv.weight"), d * 3, d, device)?;
            load_linear_w(&mut map, &mut blk.o_proj, &format!("audio.blocks.{i}.o_proj.weight"), d, d, device)?;
            load_ln(&mut map, &mut blk.ln2, &format!("audio.blocks.{i}.ln2"), d, device)?;
            load_linear_w(&mut map, &mut blk.mlp.w12, &format!("audio.blocks.{i}.mlp.w12.weight"), AUDIO_V2_D_FF * 2, d, device)?;
            load_linear_w(&mut map, &mut blk.mlp.w3, &format!("audio.blocks.{i}.mlp.w3.weight"), d, AUDIO_V2_D_FF, device)?;
        }
        load_ln(&mut map, &mut self.ln_out, "audio.ln_out", d, device)?;
        load_linear_wb(&mut map, &mut self.sal_gate, "audio.sal_gate", 2, d, device)?;
        load_linear_wb(&mut map, &mut self.event_fc1, "audio.event_proj.0", out, d * 3, device)?;
        load_ln(&mut map, &mut self.event_ln, "audio.event_proj.1", out, device)?;
        load_linear_wb(&mut map, &mut self.event_fc2, "audio.event_proj.3", out, out, device)?;
        self.temp_conv.weight = Param::from_tensor(take_tensor::<3>(&mut map, "audio.temp_conv.0.weight", [d, d, 3], device)?);
        self.temp_conv.bias = Some(Param::from_tensor(take_tensor::<1>(&mut map, "audio.temp_conv.0.bias", [d], device)?));
        load_linear_wb(&mut map, &mut self.half_gate, "audio.half_gate", 1, d, device)?;
        load_linear_w(&mut map, &mut self.early_proj, "audio.early_proj.weight", out, d, device)?;
        load_linear_w(&mut map, &mut self.late_proj, "audio.late_proj.weight", out, d, device)?;
        load_linear_wb(&mut map, &mut self.sc_head, "audio.sc_head.1", 35, d * 3, device)?;
        Ok(self)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct ParityDump {
        mels_4x40x64: Vec<Vec<Vec<f32>>>,
        z_hub_4x512: Vec<Vec<f32>>,
        z_early_4x512: Vec<Vec<f32>>,
        z_late_4x512: Vec<Vec<f32>>,
    }

    #[test]
    fn m146_3_v2_matches_python_parity_dump() {
        let nrfp = Path::new("/tmp/m146_3_final/audio_env_encoder_v2_512d.nrfp32");
        let dump_p = Path::new("/tmp/m146_3_final/m146_3_parity_dump.json");
        if !nrfp.is_file() || !dump_p.is_file() {
            return;
        }
        let dev = Device::default();
        let enc = AudioEnvEncoderV2::new(&dev).import_nrfp32(nrfp, &dev).expect("import");
        let dump: ParityDump =
            serde_json::from_str(&std::fs::read_to_string(dump_p).unwrap()).unwrap();
        let mut flat = Vec::with_capacity(4 * 40 * 64);
        for clip in &dump.mels_4x40x64 {
            for row in clip {
                flat.extend_from_slice(row);
            }
        }
        let x = Tensor::<4>::from_data(TensorData::new(flat, [4, 1, 40, 64]), &dev);
        let (zh, ze, zl) = enc.forward_hub_and_order(x);
        for (name, t, expected) in [
            ("z_hub", zh, &dump.z_hub_4x512),
            ("z_early", ze, &dump.z_early_4x512),
            ("z_late", zl, &dump.z_late_4x512),
        ] {
            let got: Vec<f32> = t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
            let mut max_diff = 0.0f32;
            for (r, exp_row) in expected.iter().enumerate() {
                for (c, &ev) in exp_row.iter().enumerate() {
                    let gv = got[r * 512 + c];
                    let d = (gv - ev).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                }
            }
            println!("[parity] {name} max_abs_diff={max_diff:.6}");
            assert!(max_diff < 1e-3, "{name} max_abs_diff={max_diff} >= 1e-3");
        }
        // Persist canonical .bpk + .meta.json when staged
        let bpk_out = Path::new("/home/eberlitz/projects/neuroaxis/data/checkpoints/audio_env_encoder_v2_512d.bpk");
        if !bpk_out.is_file() {
            enc.save_checkpoint(bpk_out).expect("save bpk");
            let meta_src = Path::new("/tmp/m146_3_final/audio_env_encoder_v2_512d.meta.json");
            let meta_dst = Path::new("/home/eberlitz/projects/neuroaxis/data/checkpoints/audio_env_encoder_v2_512d.meta.json");
            if meta_src.is_file() {
                std::fs::copy(meta_src, meta_dst).expect("copy meta");
            }
        }
    }
}
