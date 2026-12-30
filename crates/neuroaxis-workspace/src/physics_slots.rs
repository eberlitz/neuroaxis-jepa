//! Shared grid constants, cached static GPU grids (`PhysicsStaticGrids`),
//! [`DecoderCrossAttnLayer`], and [`SlotPhysicsBlock`] used by the unified
//! Two-Stream Dorsal-3D Vision & Physics Cortex ([`crate::dorsal_3d`]).
//!
//! `M136-2` (`D-162` implementing `D-157`) physically purged all legacy 2D camera
//! shift estimators, ground-parallax aligners, border multipliers, speed switches,
//! and multi-arm VoE menus from this module (zero legacy 2D fallback flags).

use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};

pub const PHYSICS_GRID_H: usize = 16;
pub const PHYSICS_GRID_W: usize = 16;
pub const PHYSICS_NUM_PATCHES: usize = PHYSICS_GRID_H * PHYSICS_GRID_W; // 256
pub const PHYSICS_PATCH_DIM: usize = 320;
pub const PHYSICS_NUM_SLOTS: usize = 16;
pub const PHYSICS_FG_SLOTS: usize = 6;
pub const PHYSICS_SLOT_DIM: usize = 256;
pub const PHYSICS_DEC_DIM: usize = 256;
pub const PHYSICS_COORD_DIM: usize = 12;
pub const PHYSICS_WINDOW_FRAMES: usize = 8;
pub const PHYSICS_CLIP_FRAMES: usize = 14;
pub const PHYSICS_ROLLOUT_HORIZON: usize = 4;
pub const PHYSICS_NUM_BLOCKS: usize = 3;
pub const PHYSICS_NUM_HEADS: usize = 8; // 256 / 8 = 32 per head
pub const PHYSICS_HEAD_DIM: usize = PHYSICS_SLOT_DIM / PHYSICS_NUM_HEADS;
pub const PHYSICS_FF_DIM: usize = 512;
pub const PHYSICS_SLOT_ITERS: usize = 3;

/// Builds normalized 12-channel spatial coordinate grid `[256, 12]` for `16×16` patches.
fn build_coord_grid_12() -> Vec<f32> {
    let mut out = Vec::with_capacity(PHYSICS_NUM_PATCHES * PHYSICS_COORD_DIM);
    for r in 0..PHYSICS_GRID_H {
        let y = (r as f32 / (PHYSICS_GRID_H - 1).max(1) as f32) * 2.0 - 1.0;
        for c in 0..PHYSICS_GRID_W {
            let x = (c as f32 / (PHYSICS_GRID_W - 1).max(1) as f32) * 2.0 - 1.0;
            out.push(x);
            out.push(y);
            out.push((x * std::f32::consts::PI).sin());
            out.push((x * std::f32::consts::PI).cos());
            out.push((y * std::f32::consts::PI).sin());
            out.push((y * std::f32::consts::PI).cos());
            out.push((x * 2.0 * std::f32::consts::PI).sin());
            out.push((x * 2.0 * std::f32::consts::PI).cos());
            out.push((y * 2.0 * std::f32::consts::PI).sin());
            out.push((y * 2.0 * std::f32::consts::PI).cos());
            out.push(x * x + y * y);
            out.push((x * y).abs());
        }
    }
    out
}

fn build_xy_coords_2() -> Vec<f32> {
    let mut out = Vec::with_capacity(PHYSICS_NUM_PATCHES * 2);
    for r in 0..PHYSICS_GRID_H {
        let y = (r as f32 / (PHYSICS_GRID_H - 1).max(1) as f32) * 2.0 - 1.0;
        for c in 0..PHYSICS_GRID_W {
            let x = (c as f32 / (PHYSICS_GRID_W - 1).max(1) as f32) * 2.0 - 1.0;
            out.push(x);
            out.push(y);
        }
    }
    out
}

fn build_neighbor_adj_256() -> Vec<f32> {
    let n = PHYSICS_NUM_PATCHES;
    let mut adj = vec![0.0_f32; n * n];
    for r in 0..PHYSICS_GRID_H as isize {
        for c in 0..PHYSICS_GRID_W as isize {
            let row = (r as usize) * PHYSICS_GRID_W + (c as usize);
            let mut deg = 0.0_f32;
            for (dr, dc) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let nr = r + dr;
                let nc = c + dc;
                if nr >= 0
                    && nr < PHYSICS_GRID_H as isize
                    && nc >= 0
                    && nc < PHYSICS_GRID_W as isize
                {
                    deg += 1.0;
                    let col = (nr as usize) * PHYSICS_GRID_W + (nc as usize);
                    adj[row * n + col] = 1.0;
                }
            }
            if deg > 0.0 {
                let inv = 1.0 / deg;
                for col in 0..n {
                    adj[row * n + col] *= inv;
                }
            }
        }
    }
    adj
}

/// Constant coordinate, identity, causal mask, temporal position, and 4-neighbor adjacency
/// tensors cached once per device (zero 2D camera shift matrices).
#[derive(Debug)]
pub struct PhysicsStaticGrids {
    pub c12: Tensor<3>,         // [1, 256, 12]
    pub xy_grid: Tensor<3>,     // [1, 256, 2]
    pub eye_k: Tensor<3>,       // [1, K, K]
    pub causal_mask: Tensor<4>, // [1, 1, W, W]
    pub tp_eye: Tensor<2>,      // [W, W]
    pub adj_nbr: Tensor<3>,     // [1, 256, 256]
    pub up_16_32_idx: [Tensor<1, burn::tensor::Int>; 4],
    pub up_16_32_w: [Tensor<3>; 4],
    pub up_32_64_idx: [Tensor<1, burn::tensor::Int>; 4],
    pub up_32_64_w: [Tensor<3>; 4],
    pub dx_16: Tensor<4>,      // [1, 1, 16, 16]
    pub dy_16: Tensor<4>,      // [1, 1, 16, 16]
    pub dx_32: Tensor<4>,      // [1, 1, 32, 32]
    pub dy_32: Tensor<4>,      // [1, 1, 32, 32]
    pub dx_256: Tensor<3>,     // [1, 256, 1]
    pub dy_256: Tensor<3>,     // [1, 256, 1]
    pub pose_uv_16: Tensor<4>, // [1, 2, 16, 16]
    pub eye_3: Tensor<3>,      // [1, 3, 3]
}

fn build_bilinear_upsample_grid(
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    device: &Device,
) -> ([Tensor<1, burn::tensor::Int>; 4], [Tensor<3>; 4]) {
    let ohw = out_h * out_w;
    let mut i00 = Vec::with_capacity(ohw);
    let mut i01 = Vec::with_capacity(ohw);
    let mut i10 = Vec::with_capacity(ohw);
    let mut i11 = Vec::with_capacity(ohw);
    let mut w00 = Vec::with_capacity(ohw);
    let mut w01 = Vec::with_capacity(ohw);
    let mut w10 = Vec::with_capacity(ohw);
    let mut w11 = Vec::with_capacity(ohw);
    let sy = in_h as f32 / out_h as f32;
    let sx = in_w as f32 / out_w as f32;
    for r in 0..out_h {
        let fy_all = ((r as f32 + 0.5) * sy - 0.5).clamp(0.0, (in_h - 1) as f32);
        let r0 = fy_all.floor() as usize;
        let r1 = (r0 + 1).min(in_h - 1);
        let fy = fy_all - r0 as f32;
        for col in 0..out_w {
            let fx_all = ((col as f32 + 0.5) * sx - 0.5).clamp(0.0, (in_w - 1) as f32);
            let c0 = fx_all.floor() as usize;
            let c1 = (c0 + 1).min(in_w - 1);
            let fx = fx_all - c0 as f32;
            i00.push((r0 * in_w + c0) as i64);
            i01.push((r0 * in_w + c1) as i64);
            i10.push((r1 * in_w + c0) as i64);
            i11.push((r1 * in_w + c1) as i64);
            w00.push((1.0 - fy) * (1.0 - fx));
            w01.push((1.0 - fy) * fx);
            w10.push(fy * (1.0 - fx));
            w11.push(fy * fx);
        }
    }
    let mk_i = |v: Vec<i64>| {
        Tensor::<1, burn::tensor::Int>::from_data(TensorData::new(v, [ohw]), device)
    };
    let mk_w = |v: Vec<f32>| Tensor::<3>::from_data(TensorData::new(v, [1, 1, ohw]), device);
    (
        [mk_i(i00), mk_i(i01), mk_i(i10), mk_i(i11)],
        [mk_w(w00), mk_w(w01), mk_w(w10), mk_w(w11)],
    )
}

impl PhysicsStaticGrids {
    pub fn new(device: &Device) -> Self {
        let mut eye_k = vec![0.0_f32; PHYSICS_NUM_SLOTS * PHYSICS_NUM_SLOTS];
        for i in 0..PHYSICS_NUM_SLOTS {
            eye_k[i * PHYSICS_NUM_SLOTS + i] = 1.0;
        }
        let w = PHYSICS_WINDOW_FRAMES;
        let mut causal = vec![0.0_f32; w * w];
        for i in 0..w {
            for j in (i + 1)..w {
                causal[i * w + j] = -1e4;
            }
        }
        let mut tp = vec![0.0_f32; w * w];
        for i in 0..w {
            tp[i * w + i] = 1.0;
        }
        let (up_16_32_idx, up_16_32_w) = build_bilinear_upsample_grid(16, 16, 32, 32, device);
        let (up_32_64_idx, up_32_64_w) = build_bilinear_upsample_grid(32, 32, 64, 64, device);
        let cx = (PHYSICS_GRID_W as f32 - 1.0) * 0.5;
        let cy = (PHYSICS_GRID_H as f32 - 1.0) * 0.5;
        let mut dx_flat = Vec::with_capacity(PHYSICS_NUM_PATCHES);
        let mut dy_flat = Vec::with_capacity(PHYSICS_NUM_PATCHES);
        let mut pose_uv = Vec::with_capacity(2 * PHYSICS_NUM_PATCHES);
        let mut pose_v = Vec::with_capacity(PHYSICS_NUM_PATCHES);
        for r in 0..PHYSICS_GRID_H {
            let dy = r as f32 - cy;
            let vf = (r as f32 / (PHYSICS_GRID_H - 1).max(1) as f32) * 2.0 - 1.0;
            for col in 0..PHYSICS_GRID_W {
                let uf = (col as f32 / (PHYSICS_GRID_W - 1).max(1) as f32) * 2.0 - 1.0;
                dx_flat.push(col as f32 - cx);
                dy_flat.push(dy);
                pose_uv.push(uf);
                pose_v.push(vf);
            }
        }
        pose_uv.extend_from_slice(&pose_v);
        let dx_16 = Tensor::<4>::from_data(
            TensorData::new(dx_flat.clone(), [1, 1, PHYSICS_GRID_H, PHYSICS_GRID_W]),
            device,
        );
        let dy_16 = Tensor::<4>::from_data(
            TensorData::new(dy_flat.clone(), [1, 1, PHYSICS_GRID_H, PHYSICS_GRID_W]),
            device,
        );
        let dx_256 = Tensor::<3>::from_data(
            TensorData::new(dx_flat, [1, PHYSICS_NUM_PATCHES, 1]),
            device,
        );
        let dy_256 = Tensor::<3>::from_data(
            TensorData::new(dy_flat, [1, PHYSICS_NUM_PATCHES, 1]),
            device,
        );
        let cx32 = 15.5_f32;
        let cy32 = 15.5_f32;
        let mut dx32_flat = Vec::with_capacity(32 * 32);
        let mut dy32_flat = Vec::with_capacity(32 * 32);
        for r in 0..32usize {
            let dy = r as f32 - cy32;
            for col in 0..32usize {
                dx32_flat.push(col as f32 - cx32);
                dy32_flat.push(dy);
            }
        }
        let dx_32 = Tensor::<4>::from_data(TensorData::new(dx32_flat, [1, 1, 32, 32]), device);
        let dy_32 = Tensor::<4>::from_data(TensorData::new(dy32_flat, [1, 1, 32, 32]), device);
        let pose_uv_16 = Tensor::<4>::from_data(
            TensorData::new(pose_uv, [1, 2, PHYSICS_GRID_H, PHYSICS_GRID_W]),
            device,
        );
        let eye_3 = Tensor::<3>::from_data(
            TensorData::new(
                vec![1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                [1, 3, 3],
            ),
            device,
        );
        Self {
            c12: Tensor::<3>::from_data(
                TensorData::new(
                    build_coord_grid_12(),
                    [1, PHYSICS_NUM_PATCHES, PHYSICS_COORD_DIM],
                ),
                device,
            ),
            xy_grid: Tensor::<3>::from_data(
                TensorData::new(build_xy_coords_2(), [1, PHYSICS_NUM_PATCHES, 2]),
                device,
            ),
            eye_k: Tensor::<3>::from_data(
                TensorData::new(eye_k, [1, PHYSICS_NUM_SLOTS, PHYSICS_NUM_SLOTS]),
                device,
            ),
            causal_mask: Tensor::<4>::from_data(TensorData::new(causal, [1, 1, w, w]), device),
            tp_eye: Tensor::<2>::from_data(TensorData::new(tp, [w, w]), device),
            adj_nbr: Tensor::<3>::from_data(
                TensorData::new(
                    build_neighbor_adj_256(),
                    [1, PHYSICS_NUM_PATCHES, PHYSICS_NUM_PATCHES],
                ),
                device,
            ),
            up_16_32_idx,
            up_16_32_w,
            up_32_64_idx,
            up_32_64_w,
            dx_16,
            dy_16,
            dx_32,
            dy_32,
            dx_256,
            dy_256,
            pose_uv_16,
            eye_3,
        }
    }
}

/// Multi-head cross-attention patch decoder layer with 4-neighbor spatial mixing.
#[derive(Module, Debug)]
pub struct DecoderCrossAttnLayer {
    norm_q: LayerNorm,
    norm_kv: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    norm_nbr: LayerNorm,
    nbr_mix: Linear,
    norm_ff: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}

impl DecoderCrossAttnLayer {
    pub fn new(device: &Device) -> Self {
        Self {
            norm_q: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            norm_kv: LayerNormConfig::new(PHYSICS_SLOT_DIM).init(device),
            q_proj: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_DEC_DIM).init(device),
            k_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_DEC_DIM).init(device),
            v_proj: LinearConfig::new(PHYSICS_SLOT_DIM, PHYSICS_DEC_DIM).init(device),
            out_proj: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_DEC_DIM).init(device),
            norm_nbr: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            nbr_mix: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_DEC_DIM).init(device),
            norm_ff: LayerNormConfig::new(PHYSICS_DEC_DIM).init(device),
            ff1: LinearConfig::new(PHYSICS_DEC_DIM, PHYSICS_FF_DIM).init(device),
            ff2: LinearConfig::new(PHYSICS_FF_DIM, PHYSICS_DEC_DIM).init(device),
        }
    }

    /// Cross-attends 256 spatial patch queries against `K=16` slot tokens.
    /// Returns `(updated_h, mean_masks [B, K, 256])`.
    pub(crate) fn forward(
        &self,
        h: Tensor<3>,
        slot_tokens: Tensor<3>,
        adj_nbr: &Tensor<3>,
    ) -> (Tensor<3>, Tensor<3>) {
        let [b, n, d] = h.dims();
        let [_bs, k, _ds] = slot_tokens.dims();
        let nh = PHYSICS_NUM_HEADS;
        let hd = PHYSICS_HEAD_DIM;

        let qn = self.norm_q.forward(h.clone());
        let kvn = self.norm_kv.forward(slot_tokens);
        let q = self
            .q_proj
            .forward(qn)
            .reshape([b, n, nh, hd])
            .swap_dims(1, 2);
        let kk = self
            .k_proj
            .forward(kvn.clone())
            .reshape([b, k, nh, hd])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(kvn)
            .reshape([b, k, nh, hd])
            .swap_dims(1, 2);

        let scale = (hd as f32).sqrt().recip();
        let logits = q.matmul(kk.swap_dims(2, 3)) * scale;
        let attn = activation::softmax(logits, 3);
        let mean_masks = attn
            .clone()
            .mean_dim(1)
            .reshape([b, n, k])
            .swap_dims(1, 2);

        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, n, d]);
        let h = h + self.out_proj.forward(ctx);

        let nbr = adj_nbr
            .clone()
            .repeat_dim(0, b)
            .matmul(self.norm_nbr.forward(h.clone()));
        let h = h + self.nbr_mix.forward(nbr);

        let hf = self.norm_ff.forward(h.clone());
        let h = h + self.ff2.forward(activation::gelu(self.ff1.forward(hf)));
        (h, mean_masks)
    }
}

/// Factorized spatiotemporal slot interaction block (`spatial` across `K` slots + causal
/// `temporal` across `W` frames + SwiGLU-style FFN).
#[derive(Module, Debug)]
pub struct SlotPhysicsBlock {
    norm_s: LayerNorm,
    s_q: Linear,
    s_k: Linear,
    s_v: Linear,
    s_o: Linear,
    norm_t: LayerNorm,
    t_q: Linear,
    t_k: Linear,
    t_v: Linear,
    t_o: Linear,
    norm_f: LayerNorm,
    f1: Linear,
    f2: Linear,
}

impl SlotPhysicsBlock {
    pub fn new(device: &Device) -> Self {
        let d = PHYSICS_SLOT_DIM;
        Self {
            norm_s: LayerNormConfig::new(d).init(device),
            s_q: LinearConfig::new(d, d).init(device),
            s_k: LinearConfig::new(d, d).init(device),
            s_v: LinearConfig::new(d, d).init(device),
            s_o: LinearConfig::new(d, d).init(device),
            norm_t: LayerNormConfig::new(d).init(device),
            t_q: LinearConfig::new(d, d).init(device),
            t_k: LinearConfig::new(d, d).init(device),
            t_v: LinearConfig::new(d, d).init(device),
            t_o: LinearConfig::new(d, d).init(device),
            norm_f: LayerNormConfig::new(d).init(device),
            f1: LinearConfig::new(d, PHYSICS_FF_DIM).init(device),
            f2: LinearConfig::new(PHYSICS_FF_DIM, d).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<4>, grids: &PhysicsStaticGrids) -> Tensor<4> {
        let [b, w, k, d] = x.dims();
        let nh = PHYSICS_NUM_HEADS;
        let hd = PHYSICS_HEAD_DIM;
        let scale = (hd as f32).sqrt().recip();

        // Spatial attention across K slots per frame.
        let xs = self.norm_s.forward(x.clone()).reshape([b * w, k, d]);
        let sq = self.s_q.forward(xs.clone()).reshape([b * w, k, nh, hd]).swap_dims(1, 2);
        let sk = self.s_k.forward(xs.clone()).reshape([b * w, k, nh, hd]).swap_dims(1, 2);
        let sv = self.s_v.forward(xs).reshape([b * w, k, nh, hd]).swap_dims(1, 2);
        let sa = activation::softmax(sq.matmul(sk.swap_dims(2, 3)) * scale, 3);
        let so = self
            .s_o
            .forward(sa.matmul(sv).swap_dims(1, 2).reshape([b * w, k, d]))
            .reshape([b, w, k, d]);
        let x = x + so;

        // Causal temporal attention across W frames per slot.
        let xt = self
            .norm_t
            .forward(x.clone())
            .swap_dims(1, 2)
            .reshape([b * k, w, d]);
        let tq = self.t_q.forward(xt.clone()).reshape([b * k, w, nh, hd]).swap_dims(1, 2);
        let tk = self.t_k.forward(xt.clone()).reshape([b * k, w, nh, hd]).swap_dims(1, 2);
        let tv = self.t_v.forward(xt).reshape([b * k, w, nh, hd]).swap_dims(1, 2);
        let mask = grids.causal_mask.clone().repeat_dim(0, b * k);
        let ta = activation::softmax(tq.matmul(tk.swap_dims(2, 3)) * scale + mask, 3);
        let to = self
            .t_o
            .forward(ta.matmul(tv).swap_dims(1, 2).reshape([b * k, w, d]))
            .reshape([b, k, w, d])
            .swap_dims(1, 2);
        let x = x + to;

        // Per-slot feed-forward.
        let xf = self.norm_f.forward(x.clone());
        x + self.f2.forward(activation::gelu(self.f1.forward(xf)))
    }
}

