//! Pure-Rust online ensemble neural world model (`K=2` 2-layer MLPs), TD Value Critic with
//! EMA target network, episodic replay buffer, and warm-started receding-horizon CEM planner
//! (inspired by `TD-MPC2`, `PETS`, and `LeWorldModel` — zero external ML deps, zero panics).

use neuroaxis_core::AffectSnapshot;
use neuroaxis_workspace::HostProgressHeadCache;

use crate::cognitive_bridge::StateToJepaBridge;

/// Normalization scale for single-step state deltas `z_{t+1} - z_t` so small-step dynamics
/// (`point_mass`) have `O(1)` regression targets for the `tanh` MLP.
pub const DELTA_SCALE: f32 = 0.25;

/// Caller-owned LayerNorm activation cache for exact analytic backward passes through [`Mlp2`].
#[derive(Debug, Clone)]
pub struct MlpLnCache {
    pub z1_hat: Vec<f32>,
    pub inv_std1: f32,
    pub z2_hat: Vec<f32>,
    pub inv_std2: f32,
}

impl MlpLnCache {
    pub fn new(hidden: usize) -> Self {
        Self {
            z1_hat: vec![0.0; hidden],
            inv_std1: 1.0,
            z2_hat: vec![0.0; hidden],
            inv_std2: 1.0,
        }
    }
}

/// Dampened LayerNorm floor variance (`0.25`): preserves input scale `||a||` and linear-regime
/// `tanh` gradients at small pre-activation variance while capping variance to `O(1)` under
/// long-horizon off-policy TD bootstrapping. Exact analytic Jacobian holds for any `LN_EPS > 0`.
const LN_EPS: f32 = 0.25_f32;

#[inline]
fn apply_layernorm_tanh_inplace(h_buf: &mut [f32], z_hat_out: Option<&mut [f32]>) -> f32 {
    let n = h_buf.len();
    let inv_n = 1.0 / (n.max(1) as f32);
    let mut mean = 0.0_f32;
    for &v in h_buf.iter() {
        mean += v;
    }
    mean *= inv_n;
    let mut var = 0.0_f32;
    for &v in h_buf.iter() {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var * inv_n + LN_EPS).sqrt();
    if let Some(zh) = z_hat_out {
        for r in 0..n {
            let norm = (h_buf[r] - mean) * inv_std;
            zh[r] = norm;
            h_buf[r] = norm.tanh();
        }
    } else {
        for v in h_buf.iter_mut() {
            let norm = (*v - mean) * inv_std;
            *v = norm.tanh();
        }
    }
    inv_std
}

#[inline]
fn layernorm_tanh_bwd_inplace(d_h: &mut [f32], h_act: &[f32], z_hat: &[f32], inv_std: f32) {
    let n = d_h.len();
    let inv_n = 1.0 / (n.max(1) as f32);
    let mut sum_g = 0.0_f32;
    let mut sum_g_zhat = 0.0_f32;
    for r in 0..n {
        let g = d_h[r] * (1.0 - h_act[r] * h_act[r]);
        d_h[r] = g;
        sum_g += g;
        sum_g_zhat += g * z_hat[r];
    }
    let m1 = sum_g * inv_n;
    let m2 = sum_g_zhat * inv_n;
    for r in 0..n {
        d_h[r] = inv_std * (d_h[r] - m1 - z_hat[r] * m2);
    }
}

/// Fast pure-Rust 2-layer MLP (`in_dim -> hidden -> hidden -> out_dim`) with `tanh` hidden
/// activations (optional parameter-free LayerNorm before `tanh`) and built-in Adam optimizer.
#[derive(Debug, Clone)]
pub struct Mlp2 {
    pub in_dim: usize,
    pub hidden: usize,
    pub out_dim: usize,
    pub use_layernorm: bool,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: Vec<f32>,
    v_b1: Vec<f32>,
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
    m_b2: Vec<f32>,
    v_b2: Vec<f32>,
    m_w3: Vec<f32>,
    v_w3: Vec<f32>,
    m_b3: Vec<f32>,
    v_b3: Vec<f32>,
    g_w1: Vec<f32>,
    g_b1: Vec<f32>,
    g_w2: Vec<f32>,
    g_b2: Vec<f32>,
    g_w3: Vec<f32>,
    g_b3: Vec<f32>,
    adam_step: u64,
}

impl Mlp2 {
    pub fn new(in_dim: usize, hidden: usize, out_dim: usize, out_scale: f32, seed: u64) -> Self {
        Self::new_with_layernorm(in_dim, hidden, out_dim, out_scale, seed, false)
    }

    pub fn new_layernorm(
        in_dim: usize,
        hidden: usize,
        out_dim: usize,
        out_scale: f32,
        seed: u64,
    ) -> Self {
        Self::new_with_layernorm(in_dim, hidden, out_dim, out_scale, seed, true)
    }

    fn new_with_layernorm(
        in_dim: usize,
        hidden: usize,
        out_dim: usize,
        out_scale: f32,
        seed: u64,
        use_layernorm: bool,
    ) -> Self {
        let i = in_dim.max(1);
        let h = hidden.max(8);
        let o = out_dim.max(1);
        let mut rng = seed ^ 0xD1B5_4A32_D192_ED03;

        let init_mat = |rows: usize, cols: usize, scale: f32, st: &mut u64| -> Vec<f32> {
            let mut out = Vec::with_capacity(rows * cols);
            for _ in 0..(rows * cols) {
                let u = lcg_uniform_signed(st);
                out.push(u * scale);
            }
            out
        };

        let s1 = (2.0 / ((i + h) as f32)).sqrt();
        let s2 = (2.0 / ((h + h) as f32)).sqrt();
        let s3 = (1.0 / ((h + o) as f32)).sqrt() * out_scale;

        let w1 = init_mat(h, i, s1, &mut rng);
        let b1 = vec![0.0; h];
        let w2 = init_mat(h, h, s2, &mut rng);
        let b2 = vec![0.0; h];
        let w3 = init_mat(o, h, s3, &mut rng);
        let b3 = vec![0.0; o];

        Self {
            in_dim: i,
            hidden: h,
            out_dim: o,
            use_layernorm,
            m_w1: vec![0.0; h * i],
            v_w1: vec![0.0; h * i],
            m_b1: vec![0.0; h],
            v_b1: vec![0.0; h],
            m_w2: vec![0.0; h * h],
            v_w2: vec![0.0; h * h],
            m_b2: vec![0.0; h],
            v_b2: vec![0.0; h],
            m_w3: vec![0.0; o * h],
            v_w3: vec![0.0; o * h],
            m_b3: vec![0.0; o],
            v_b3: vec![0.0; o],
            g_w1: vec![0.0; h * i],
            g_b1: vec![0.0; h],
            g_w2: vec![0.0; h * h],
            g_b2: vec![0.0; h],
            g_w3: vec![0.0; o * h],
            g_b3: vec![0.0; o],
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            adam_step: 0,
        }
    }

    /// Zero-allocation forward pass writing into caller-provided `h1`, `h2`, `out` buffers.
    pub fn forward_into(&self, x: &[f32], h1: &mut [f32], h2: &mut [f32], out: &mut [f32]) {
        self.forward_into_opt_ln(x, h1, h2, out, None);
    }

    /// Zero-allocation forward pass that also populates `ln_cache` for exact LayerNorm backprop.
    pub fn forward_into_ln(
        &self,
        x: &[f32],
        h1: &mut [f32],
        h2: &mut [f32],
        out: &mut [f32],
        ln_cache: &mut MlpLnCache,
    ) {
        self.forward_into_opt_ln(x, h1, h2, out, Some(ln_cache));
    }

    fn forward_into_opt_ln(
        &self,
        x: &[f32],
        h1: &mut [f32],
        h2: &mut [f32],
        out: &mut [f32],
        mut ln_cache: Option<&mut MlpLnCache>,
    ) {
        let i = self.in_dim;
        let h = self.hidden;
        let o = self.out_dim;

        if self.use_layernorm {
            for r in 0..h {
                let mut sum = self.b1[r];
                let row = &self.w1[r * i..(r + 1) * i];
                for (c, &w) in row.iter().enumerate().take(i) {
                    sum += w * x.get(c).copied().unwrap_or(0.0);
                }
                h1[r] = sum;
            }
            if let Some(cache) = ln_cache.as_deref_mut() {
                cache.inv_std1 =
                    apply_layernorm_tanh_inplace(&mut h1[..h], Some(&mut cache.z1_hat[..h]));
            } else {
                let _ = apply_layernorm_tanh_inplace(&mut h1[..h], None);
            }

            for r in 0..h {
                let mut sum = self.b2[r];
                let row = &self.w2[r * h..(r + 1) * h];
                for c in 0..h {
                    sum += row[c] * h1[c];
                }
                h2[r] = sum;
            }
            if let Some(cache) = ln_cache {
                cache.inv_std2 =
                    apply_layernorm_tanh_inplace(&mut h2[..h], Some(&mut cache.z2_hat[..h]));
            } else {
                let _ = apply_layernorm_tanh_inplace(&mut h2[..h], None);
            }
        } else {
            for r in 0..h {
                let mut sum = self.b1[r];
                let row = &self.w1[r * i..(r + 1) * i];
                for (c, &w) in row.iter().enumerate().take(i) {
                    sum += w * x.get(c).copied().unwrap_or(0.0);
                }
                h1[r] = sum.tanh();
            }
            for r in 0..h {
                let mut sum = self.b2[r];
                let row = &self.w2[r * h..(r + 1) * h];
                for c in 0..h {
                    sum += row[c] * h1[c];
                }
                h2[r] = sum.tanh();
            }
        }

        for r in 0..o {
            let mut sum = self.b3[r];
            let row = &self.w3[r * h..(r + 1) * h];
            for c in 0..h {
                sum += row[c] * h2[c];
            }
            out[r] = if sum.is_finite() { sum } else { 0.0 };
        }
    }

    pub fn zero_grads(&mut self) {
        self.g_w1.fill(0.0);
        self.g_b1.fill(0.0);
        self.g_w2.fill(0.0);
        self.g_b2.fill(0.0);
        self.g_w3.fill(0.0);
        self.g_b3.fill(0.0);
    }

    /// Zero-allocation gradient accumulation using caller-owned `d_h1` and `d_h2` scratch buffers.
    pub fn backward_accum(
        &mut self,
        x: &[f32],
        h1: &[f32],
        h2: &[f32],
        d_out: &[f32],
        d_h1: &mut [f32],
        d_h2: &mut [f32],
    ) {
        self.backward_accum_opt_ln(x, h1, h2, d_out, d_h1, d_h2, None);
    }

    /// Zero-allocation gradient accumulation with exact LayerNorm Jacobian when `use_layernorm` is enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_accum_ln(
        &mut self,
        x: &[f32],
        h1: &[f32],
        h2: &[f32],
        d_out: &[f32],
        d_h1: &mut [f32],
        d_h2: &mut [f32],
        ln_cache: &MlpLnCache,
    ) {
        self.backward_accum_opt_ln(x, h1, h2, d_out, d_h1, d_h2, Some(ln_cache));
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_accum_opt_ln(
        &mut self,
        x: &[f32],
        h1: &[f32],
        h2: &[f32],
        d_out: &[f32],
        d_h1: &mut [f32],
        d_h2: &mut [f32],
        ln_cache: Option<&MlpLnCache>,
    ) {
        let i = self.in_dim;
        let h = self.hidden;
        let o = self.out_dim;

        d_h2[..h].fill(0.0);
        for r in 0..o {
            let go = d_out.get(r).copied().unwrap_or(0.0);
            if !go.is_finite() {
                continue;
            }
            self.g_b3[r] += go;
            let w_row = &self.w3[r * h..(r + 1) * h];
            let g_row = &mut self.g_w3[r * h..(r + 1) * h];
            for c in 0..h {
                g_row[c] += go * h2[c];
                d_h2[c] += go * w_row[c];
            }
        }

        if let (true, Some(cache)) = (self.use_layernorm, ln_cache) {
            // Convert d_h2 -> d_pre2 in-place via exact LayerNorm + tanh Jacobian (zero alloc)
            layernorm_tanh_bwd_inplace(
                &mut d_h2[..h],
                &h2[..h],
                &cache.z2_hat[..h],
                cache.inv_std2,
            );
            d_h1[..h].fill(0.0);
            for r in 0..h {
                let dz2 = d_h2[r];
                self.g_b2[r] += dz2;
                let w_row = &self.w2[r * h..(r + 1) * h];
                let g_row = &mut self.g_w2[r * h..(r + 1) * h];
                for c in 0..h {
                    g_row[c] += dz2 * h1[c];
                    d_h1[c] += dz2 * w_row[c];
                }
            }
            layernorm_tanh_bwd_inplace(
                &mut d_h1[..h],
                &h1[..h],
                &cache.z1_hat[..h],
                cache.inv_std1,
            );
            for r in 0..h {
                let dz1 = d_h1[r];
                self.g_b1[r] += dz1;
                let g_row = &mut self.g_w1[r * i..(r + 1) * i];
                for (c, dst) in g_row.iter_mut().enumerate().take(i) {
                    *dst += dz1 * x.get(c).copied().unwrap_or(0.0);
                }
            }
            return;
        }

        d_h1[..h].fill(0.0);
        for r in 0..h {
            let dz2 = d_h2[r] * (1.0 - h2[r] * h2[r]);
            self.g_b2[r] += dz2;
            let w_row = &self.w2[r * h..(r + 1) * h];
            let g_row = &mut self.g_w2[r * h..(r + 1) * h];
            for c in 0..h {
                g_row[c] += dz2 * h1[c];
                d_h1[c] += dz2 * w_row[c];
            }
        }

        for r in 0..h {
            let dz1 = d_h1[r] * (1.0 - h1[r] * h1[r]);
            self.g_b1[r] += dz1;
            let g_row = &mut self.g_w1[r * i..(r + 1) * i];
            for (c, dst) in g_row.iter_mut().enumerate().take(i) {
                *dst += dz1 * x.get(c).copied().unwrap_or(0.0);
            }
        }
    }

    /// Zero-allocation gradient accumulation that also writes exact input gradients into `d_x`.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_accum_with_dx(
        &mut self,
        x: &[f32],
        h1: &[f32],
        h2: &[f32],
        d_out: &[f32],
        d_h1: &mut [f32],
        d_h2: &mut [f32],
        d_x: &mut [f32],
    ) {
        let i = self.in_dim;
        let h = self.hidden;
        self.backward_accum(x, h1, h2, d_out, d_h1, d_h2);
        d_x[..i].fill(0.0);
        for r in 0..h {
            let dz1 = d_h1[r] * (1.0 - h1[r] * h1[r]);
            let w_row = &self.w1[r * i..(r + 1) * i];
            for c in 0..i {
                d_x[c] += dz1 * w_row[c];
            }
        }
    }

    /// Read-only exact input gradient `dL/dx` without mutating internal weight gradient buffers.
    pub fn input_grad(
        &self,
        h1: &[f32],
        h2: &[f32],
        d_out: &[f32],
        d_h1: &mut [f32],
        d_h2: &mut [f32],
        d_x: &mut [f32],
    ) {
        self.input_grad_opt_ln(h1, h2, d_out, d_h1, d_h2, d_x, None);
    }

    /// Read-only exact input gradient `dL/dx` with exact LayerNorm Jacobian when `use_layernorm` is enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn input_grad_ln(
        &self,
        h1: &[f32],
        h2: &[f32],
        d_out: &[f32],
        d_h1: &mut [f32],
        d_h2: &mut [f32],
        d_x: &mut [f32],
        ln_cache: &MlpLnCache,
    ) {
        self.input_grad_opt_ln(h1, h2, d_out, d_h1, d_h2, d_x, Some(ln_cache));
    }

    #[allow(clippy::too_many_arguments)]
    fn input_grad_opt_ln(
        &self,
        h1: &[f32],
        h2: &[f32],
        d_out: &[f32],
        d_h1: &mut [f32],
        d_h2: &mut [f32],
        d_x: &mut [f32],
        ln_cache: Option<&MlpLnCache>,
    ) {
        let i = self.in_dim;
        let h = self.hidden;
        let o = self.out_dim;

        d_h2[..h].fill(0.0);
        for r in 0..o {
            let go = d_out.get(r).copied().unwrap_or(0.0);
            if !go.is_finite() {
                continue;
            }
            let w_row = &self.w3[r * h..(r + 1) * h];
            for c in 0..h {
                d_h2[c] += go * w_row[c];
            }
        }

        if let (true, Some(cache)) = (self.use_layernorm, ln_cache) {
            layernorm_tanh_bwd_inplace(
                &mut d_h2[..h],
                &h2[..h],
                &cache.z2_hat[..h],
                cache.inv_std2,
            );
            d_h1[..h].fill(0.0);
            for r in 0..h {
                let dz2 = d_h2[r];
                let w_row = &self.w2[r * h..(r + 1) * h];
                for c in 0..h {
                    d_h1[c] += dz2 * w_row[c];
                }
            }
            layernorm_tanh_bwd_inplace(
                &mut d_h1[..h],
                &h1[..h],
                &cache.z1_hat[..h],
                cache.inv_std1,
            );
            d_x[..i].fill(0.0);
            for r in 0..h {
                let dz1 = d_h1[r];
                let w_row = &self.w1[r * i..(r + 1) * i];
                for c in 0..i {
                    d_x[c] += dz1 * w_row[c];
                }
            }
            return;
        }

        d_h1[..h].fill(0.0);
        for r in 0..h {
            let dz2 = d_h2[r] * (1.0 - h2[r] * h2[r]);
            let w_row = &self.w2[r * h..(r + 1) * h];
            for c in 0..h {
                d_h1[c] += dz2 * w_row[c];
            }
        }

        d_x[..i].fill(0.0);
        for r in 0..h {
            let dz1 = d_h1[r] * (1.0 - h1[r] * h1[r]);
            let w_row = &self.w1[r * i..(r + 1) * i];
            for c in 0..i {
                d_x[c] += dz1 * w_row[c];
            }
        }
    }

    pub fn adam_step(&mut self, lr: f32, weight_decay: f32) {
        self.adam_step = self.adam_step.saturating_add(1);
        let t = self.adam_step as i32;
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1e-8_f32;
        let bc1 = 1.0 - b1.powi(t.min(2000));
        let bc2 = 1.0 - b2.powi(t.min(2000));
        let step_size = lr * bc2.sqrt() / bc1.max(1e-6);

        adam_update_slice(
            &mut self.w1,
            &self.g_w1,
            &mut self.m_w1,
            &mut self.v_w1,
            step_size,
            b1,
            b2,
            eps,
            weight_decay,
        );
        adam_update_slice(
            &mut self.b1,
            &self.g_b1,
            &mut self.m_b1,
            &mut self.v_b1,
            step_size,
            b1,
            b2,
            eps,
            0.0,
        );
        adam_update_slice(
            &mut self.w2,
            &self.g_w2,
            &mut self.m_w2,
            &mut self.v_w2,
            step_size,
            b1,
            b2,
            eps,
            weight_decay,
        );
        adam_update_slice(
            &mut self.b2,
            &self.g_b2,
            &mut self.m_b2,
            &mut self.v_b2,
            step_size,
            b1,
            b2,
            eps,
            0.0,
        );
        adam_update_slice(
            &mut self.w3,
            &self.g_w3,
            &mut self.m_w3,
            &mut self.v_w3,
            step_size,
            b1,
            b2,
            eps,
            weight_decay,
        );
        adam_update_slice(
            &mut self.b3,
            &self.g_b3,
            &mut self.m_b3,
            &mut self.v_b3,
            step_size,
            b1,
            b2,
            eps,
            0.0,
        );
    }

    /// Exponential moving average update `self = (1 - tau) * self + tau * source`.
    pub fn ema_update_from(&mut self, source: &Mlp2, tau: f32) {
        let keep = 1.0 - tau;
        for (dst, &src) in self.w1.iter_mut().zip(source.w1.iter()) {
            *dst = keep * *dst + tau * src;
        }
        for (dst, &src) in self.b1.iter_mut().zip(source.b1.iter()) {
            *dst = keep * *dst + tau * src;
        }
        for (dst, &src) in self.w2.iter_mut().zip(source.w2.iter()) {
            *dst = keep * *dst + tau * src;
        }
        for (dst, &src) in self.b2.iter_mut().zip(source.b2.iter()) {
            *dst = keep * *dst + tau * src;
        }
        for (dst, &src) in self.w3.iter_mut().zip(source.w3.iter()) {
            *dst = keep * *dst + tau * src;
        }
        for (dst, &src) in self.b3.iter_mut().zip(source.b3.iter()) {
            *dst = keep * *dst + tau * src;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn adam_update_slice(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    step_size: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    weight_decay: f32,
) {
    for idx in 0..params.len() {
        let raw_g = grads[idx];
        let g = if raw_g.is_finite() {
            raw_g.clamp(-2.0, 2.0)
        } else {
            0.0
        };
        m[idx] = b1 * m[idx] + (1.0 - b1) * g;
        v[idx] = b2 * v[idx] + (1.0 - b2) * g * g;
        let upd = step_size * m[idx] / (v[idx].sqrt() + eps);
        let decayed = params[idx] * (1.0 - weight_decay);
        let next = decayed - upd;
        params[idx] = if next.is_finite() {
            next.clamp(-6.0, 6.0)
        } else {
            0.0
        };
    }
}

/// One real environment transition stored in the episodic replay buffer.
#[derive(Debug, Clone)]
pub struct Transition {
    pub state: Vec<f32>,
    pub action: Vec<f32>,
    pub next_state: Vec<f32>,
    /// Official DMControl reward normalized to `[0, 1]` (per control step).
    pub reward_norm: f32,
    /// Monotonic episode identifier so n-step TD returns never cross episode boundaries.
    pub episode_id: u64,
}

/// Online ensemble world model (`K=2` dynamics+reward MLPs) + zero-bias TD Value Critic + CEM planner.
#[derive(Debug, Clone)]
pub struct OnlineWorldModel {
    pub state_dim: usize,
    pub action_dim: usize,
    pub hidden: usize,
    pub gamma: f32,
    /// Optional slice `(lo, hi)` of `state` containing the observed `to_target` goal-error vector.
    /// Used strictly on the world model's own imagined `z_next` predictions during CEM planning
    /// (zero simulator access; exact `DINO-WM` / `LeWorldModel` latent goal-cost principle).
    pub goal_err_slice: Option<(usize, usize)>,
    dynamics: [Mlp2; 2],
    critic: Mlp2,
    critic_target: Mlp2,
    q_critics: [Mlp2; 2],
    q_targets: [Mlp2; 2],
    actor: Mlp2,
    replay: Vec<Transition>,
    high_reward_indices: Vec<usize>,
    elite_demos: Vec<(Vec<f32>, Vec<f32>)>,
    elite_demos_head: usize,
    running_mean_reward: f32,
    replay_cap: usize,
    replay_head: usize,
    cem_prev_mean: Vec<f32>,
    cem_prev_horizon: usize,
    pub grad_steps: u64,
}

impl OnlineWorldModel {
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        goal_err_slice: Option<(usize, usize)>,
        seed: u64,
    ) -> Self {
        let s = state_dim.max(1);
        let a = action_dim.max(1);
        let hidden = if s >= 16 {
            96
        } else if s <= 10 {
            48
        } else {
            64
        };
        let dyn_in = s + a;
        let dyn_out = s + 1; // [scaled_delta_state(s), reward_logit(1)]

        let use_ln = goal_err_slice.is_none() && s >= 12;
        let mk_critic = |in_d: usize, out_d: usize, scale: f32, sd: u64| -> Mlp2 {
            if use_ln {
                Mlp2::new_layernorm(in_d, hidden, out_d, scale, sd)
            } else {
                Mlp2::new(in_d, hidden, out_d, scale, sd)
            }
        };

        // Keep dynamics & actor scale-preserving (parameter-free LN distorts small-norm ||z||=0
        // states), while applying LayerNorm to the TD-bootstrapped V/Q critics (RLPD / TD-MPC2).
        let d0 = Mlp2::new(dyn_in, hidden, dyn_out, 0.35, seed ^ 0x1111_2222);
        let d1 = Mlp2::new(dyn_in, hidden, dyn_out, 0.35, seed ^ 0x3333_4444);
        // Zero-centered tiny output weights so V_init(z) / Q_init(z,a) ~= 0.0 (no positive init bias)
        let critic = mk_critic(s, 1, 0.05, seed ^ 0x5555_6666);
        let critic_target = critic.clone();
        let q0 = mk_critic(dyn_in, 1, 0.05, seed ^ 0x7777_8888);
        let q1 = mk_critic(dyn_in, 1, 0.05, seed ^ 0x9999_AAAA);
        let q_targets = [q0.clone(), q1.clone()];
        let actor = Mlp2::new(s, hidden, a, 0.15, seed ^ 0xBBBB_CCCC);

        Self {
            state_dim: s,
            action_dim: a,
            hidden,
            gamma: 0.97,
            goal_err_slice,
            dynamics: [d0, d1],
            critic,
            critic_target,
            q_critics: [q0, q1],
            q_targets,
            actor,
            replay: Vec::with_capacity(2048),
            high_reward_indices: Vec::with_capacity(1024),
            elite_demos: Vec::with_capacity(512),
            elite_demos_head: 0,
            running_mean_reward: 0.05,
            replay_cap: 25_000,
            replay_head: 0,
            cem_prev_mean: Vec::new(),
            cem_prev_horizon: 0,
            grad_steps: 0,
        }
    }

    pub fn replay_len(&self) -> usize {
        self.replay.len()
    }

    pub fn reset_planner_warm_start(&mut self) {
        self.cem_prev_mean.clear();
        self.cem_prev_horizon = 0;
    }

    pub fn push_transition(&mut self, tr: Transition) {
        let is_high = tr.reward_norm >= 0.08;
        self.running_mean_reward = 0.995 * self.running_mean_reward + 0.005 * tr.reward_norm;
        if self.replay.len() < self.replay_cap {
            let idx = self.replay.len();
            self.replay.push(tr);
            if is_high {
                self.high_reward_indices.push(idx);
            }
        } else {
            let idx = self.replay_head;
            self.replay[idx] = tr;
            self.replay_head = (self.replay_head + 1) % self.replay_cap;
            if is_high {
                if self.high_reward_indices.len() < self.replay_cap {
                    self.high_reward_indices.push(idx);
                }
            } else if idx == 0 {
                // Periodic clean rebuild on ring wrap so indices stay strictly valid.
                self.high_reward_indices = self
                    .replay
                    .iter()
                    .enumerate()
                    .filter_map(|(i, t)| (t.reward_norm >= 0.08).then_some(i))
                    .collect();
            }
        }
    }

    /// Evaluates the EMA target critic `V_target(z)` bounded cleanly in `[0, 35]`.
    fn eval_target_value(&self, z: &[f32], h1: &mut [f32], h2: &mut [f32], out: &mut [f32]) -> f32 {
        self.critic_target.forward_into(z, h1, h2, out);
        out[0].clamp(0.0, 35.0)
    }

    /// Evaluates the learned actor proposal network `pi(z) = tanh(actor(z))` into `out_a`.
    pub fn eval_actor(&self, z: &[f32], h1: &mut [f32], h2: &mut [f32], out_a: &mut [f32]) {
        self.actor.forward_into(z, h1, h2, out_a);
        for v in out_a.iter_mut().take(self.action_dim) {
            *v = if v.is_finite() { v.tanh() } else { 0.0 };
        }
    }

    /// Evaluates clipped double-Q target `min(Q_t1(z, a), Q_t2(z, a))` in `[0, 35]`.
    #[allow(clippy::too_many_arguments)]
    fn eval_target_min_q(
        &self,
        z: &[f32],
        act: &[f32],
        x_buf: &mut [f32],
        h1: &mut [f32],
        h2: &mut [f32],
        out: &mut [f32],
    ) -> f32 {
        let s = self.state_dim;
        let a = self.action_dim;
        for (k, dst) in x_buf.iter_mut().enumerate().take(s) {
            *dst = z.get(k).copied().unwrap_or(0.0);
        }
        for k in 0..a {
            x_buf[s + k] = act.get(k).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
        }
        self.q_targets[0].forward_into(x_buf, h1, h2, out);
        let q0 = out[0];
        self.q_targets[1].forward_into(x_buf, h1, h2, out);
        let q1 = out[0];
        q0.min(q1).clamp(0.0, 35.0)
    }

    /// Computes an episode-safe `n_steps`-step discounted return starting at `start_idx`,
    /// returning `(discounted_reward_sum, bootstrap_gamma_pow, last_step_idx)`.
    fn n_step_return_and_boot_idx(&self, start_idx: usize, n_steps: usize) -> (f32, f32, usize) {
        let len = self.replay.len();
        let full = len >= self.replay_cap;
        let ep_id = self.replay[start_idx].episode_id;
        let mut ret = 0.0_f32;
        let mut disc = 1.0_f32;
        let mut last_idx = start_idx;
        for k in 0..n_steps.max(1) {
            let cur_idx = if !full {
                let idx = start_idx + k;
                if idx >= len {
                    break;
                }
                idx
            } else {
                let idx = (start_idx + k) % self.replay_cap;
                if k > 0 && idx == self.replay_head {
                    break;
                }
                idx
            };
            if self.replay[cur_idx].episode_id != ep_id {
                break;
            }
            ret += disc * self.replay[cur_idx].reward_norm;
            disc *= self.gamma;
            last_idx = cur_idx;
        }
        (ret, disc, last_idx)
    }

    /// Computes smooth latent goal-reaching proximity from the predicted `goal_err_slice`.
    #[inline]
    fn goal_proximity_bonus(&self, z: &[f32]) -> f32 {
        let Some((lo, hi)) = self.goal_err_slice else {
            return 0.0;
        };
        let Some(slice) = z.get(lo..hi) else {
            return 0.0;
        };
        let norm = slice.iter().map(|v| v * v).sum::<f32>().sqrt();
        0.80 * (-1.5 * norm).exp()
    }

    /// Performs one mini-batch online update of both ensemble dynamics+reward models and the TD critic.
    pub fn train_batch(&mut self, batch_size: usize, rng: &mut u64) -> f32 {
        let n = self.replay.len();
        if n < 16 {
            return 0.0;
        }
        let bs = batch_size.min(n).max(1);
        let inv_bs = 1.0 / (bs as f32);
        let s = self.state_dim;
        let a = self.action_dim;
        let h = self.hidden;
        let dyn_out = s + 1;

        let mut x_dyn = vec![0.0_f32; s + a];
        let mut h1 = vec![0.0_f32; h];
        let mut h2 = vec![0.0_f32; h];
        let mut out_d = vec![0.0_f32; dyn_out];
        let mut d_out_d = vec![0.0_f32; dyn_out];
        let mut d_h1 = vec![0.0_f32; h];
        let mut d_h2 = vec![0.0_f32; h];

        let mut c_h1 = vec![0.0_f32; h];
        let mut c_h2 = vec![0.0_f32; h];
        let mut c_out = vec![0.0_f32; 1];
        let mut t_h1 = vec![0.0_f32; h];
        let mut t_h2 = vec![0.0_f32; h];
        let mut t_out = vec![0.0_f32; 1];

        let mut q_h1 = vec![0.0_f32; h];
        let mut q_h2 = vec![0.0_f32; h];
        let mut q_out = vec![0.0_f32; 1];
        let mut x_q_next = vec![0.0_f32; s + a];
        let mut x_q_pi = vec![0.0_f32; s + a];
        let mut pi_h1 = vec![0.0_f32; h];
        let mut pi_h2 = vec![0.0_f32; h];
        let mut pi_act = vec![0.0_f32; a];
        let mut pi_next_act = vec![0.0_f32; a];
        let mut d_x_q = vec![0.0_f32; s + a];
        let mut d_actor_out = vec![0.0_f32; a];
        let mut ln_dyn = MlpLnCache::new(h);
        let mut ln_critic = MlpLnCache::new(h);
        let mut ln_q = MlpLnCache::new(h);
        let mut ln_actor = MlpLnCache::new(h);

        let use_actor_critic = self.goal_err_slice.is_none() && self.state_dim >= 12;
        self.dynamics[0].zero_grads();
        self.dynamics[1].zero_grads();
        self.critic.zero_grads();
        if use_actor_critic {
            self.q_critics[0].zero_grads();
            self.q_critics[1].zero_grads();
        }
        let update_actor = use_actor_critic && self.grad_steps.is_multiple_of(2);
        if update_actor {
            self.actor.zero_grads();
        }

        let mut loss_sum = 0.0_f32;
        let inv_delta = 1.0 / DELTA_SCALE;
        let bc_reward_thr = (self.running_mean_reward * 1.25).max(0.08);

        for _ in 0..bs {
            // Keep exact original replay sampling for low-DoF tasks so RNG & trajectories
            // stay 100% deterministic; for high-DoF locomotion, draw 35% from upright/high-reward
            // transitions so early floor-lying frames do not drown out balance dynamics.
            let idx = if use_actor_critic {
                let u_sample = lcg_uniform01(rng);
                if !self.high_reward_indices.is_empty() && u_sample < 0.35 {
                    let h_pos = (lcg_next(rng) as usize) % self.high_reward_indices.len();
                    self.high_reward_indices[h_pos].min(n - 1)
                } else if n > 1500 && u_sample < 0.60 {
                    let recent_offset = (lcg_next(rng) as usize) % 1500;
                    if self.replay.len() < self.replay_cap {
                        n - 1 - recent_offset
                    } else {
                        (self.replay_head + self.replay_cap - 1 - recent_offset) % self.replay_cap
                    }
                } else {
                    (lcg_next(rng) as usize) % n
                }
            } else if n > 1500 && lcg_uniform01(rng) < 0.30 {
                let recent_offset = (lcg_next(rng) as usize) % 1500;
                if self.replay.len() < self.replay_cap {
                    n - 1 - recent_offset
                } else {
                    (self.replay_head + self.replay_cap - 1 - recent_offset) % self.replay_cap
                }
            } else {
                (lcg_next(rng) as usize) % n
            };
            let tr = &self.replay[idx];

            for (k, dst) in x_dyn.iter_mut().enumerate().take(s) {
                *dst = tr.state.get(k).copied().unwrap_or(0.0);
            }
            for k in 0..a {
                x_dyn[s + k] = tr.action.get(k).copied().unwrap_or(0.0);
            }

            // Update both ensemble dynamics+reward models
            for dyn_model in &mut self.dynamics {
                dyn_model.forward_into_ln(&x_dyn, &mut h1, &mut h2, &mut out_d, &mut ln_dyn);
                for k in 0..s {
                    let raw_dz = tr.next_state.get(k).copied().unwrap_or(0.0)
                        - tr.state.get(k).copied().unwrap_or(0.0);
                    let target_scaled = (raw_dz * inv_delta).clamp(-8.0, 8.0);
                    let err = out_d[k] - target_scaled;
                    loss_sum += err * err;
                    d_out_d[k] = 2.0 * err * inv_bs;
                }
                let r_hat = sigmoid(out_d[s]);
                let r_err = r_hat - tr.reward_norm;
                loss_sum += r_err * r_err;
                d_out_d[s] = 2.0 * r_err * inv_bs;

                dyn_model.backward_accum_ln(
                    &x_dyn,
                    &h1,
                    &h2,
                    &d_out_d,
                    &mut d_h1,
                    &mut d_h2,
                    &ln_dyn,
                );
            }

            // TD critic update: 5-step episode-safe return for high-DoF locomotion (`use_actor_critic`),
            // exact 1-step TD preserved for low-DoF tasks (`point_mass`, `reacher`, `cartpole`).
            let (td_ret, td_disc, boot_state) = if use_actor_critic {
                let (r_n, g_n, last_idx) = self.n_step_return_and_boot_idx(idx, 5);
                (r_n, g_n, &self.replay[last_idx].next_state)
            } else {
                let prox_bonus = self.goal_proximity_bonus(&tr.next_state);
                (tr.reward_norm + prox_bonus, self.gamma, &tr.next_state)
            };
            let next_v = self.eval_target_value(boot_state, &mut t_h1, &mut t_h2, &mut t_out);
            let td_target = (td_ret + td_disc * next_v).clamp(0.0, 35.0);

            self.critic
                .forward_into_ln(&tr.state, &mut c_h1, &mut c_h2, &mut c_out, &mut ln_critic);
            let v_pred = c_out[0];
            let v_err = (v_pred - td_target).clamp(-5.0, 5.0);
            let d_critic = [2.0 * v_err * inv_bs];
            self.critic.backward_accum_ln(
                &tr.state,
                &c_h1,
                &c_h2,
                &d_critic,
                &mut d_h1,
                &mut d_h2,
                &ln_critic,
            );

            // Twin Q-critic update with clipped actor-target smoothing & 5-step TD return
            if use_actor_critic {
                self.eval_actor(boot_state, &mut pi_h1, &mut pi_h2, &mut pi_next_act);
                for slot in &mut pi_next_act {
                    *slot = (*slot + 0.05 * lcg_uniform_signed(rng)).clamp(-1.0, 1.0);
                }
                let next_q = self.eval_target_min_q(
                    boot_state,
                    &pi_next_act,
                    &mut x_q_next,
                    &mut t_h1,
                    &mut t_h2,
                    &mut t_out,
                );
                let q_td_target = (td_ret + td_disc * next_q).clamp(0.0, 35.0);
                for qc in &mut self.q_critics {
                    qc.forward_into_ln(&x_dyn, &mut q_h1, &mut q_h2, &mut q_out, &mut ln_q);
                    let q_err = (q_out[0] - q_td_target).clamp(-5.0, 5.0);
                    let d_q = [2.0 * q_err * inv_bs];
                    qc.backward_accum_ln(&x_dyn, &q_h1, &q_h2, &d_q, &mut d_h1, &mut d_h2, &ln_q);
                }
            }

            // Delayed deterministic policy gradient + relative-reward behavior-cloning anchor
            if update_actor {
                self.actor.forward_into_ln(
                    &tr.state,
                    &mut pi_h1,
                    &mut pi_h2,
                    &mut pi_act,
                    &mut ln_actor,
                );
                for slot in &mut pi_act {
                    *slot = if slot.is_finite() { slot.tanh() } else { 0.0 };
                }
                for (k, dst) in x_q_pi.iter_mut().enumerate().take(s) {
                    *dst = tr.state.get(k).copied().unwrap_or(0.0);
                }
                x_q_pi[s..(s + a)].copy_from_slice(&pi_act);
                self.q_critics[0].forward_into_ln(
                    &x_q_pi,
                    &mut q_h1,
                    &mut q_h2,
                    &mut q_out,
                    &mut ln_q,
                );
                let d_neg_q = [-inv_bs];
                self.q_critics[0].input_grad_ln(
                    &q_h1,
                    &q_h2,
                    &d_neg_q,
                    &mut d_h1,
                    &mut d_h2,
                    &mut d_x_q,
                    &ln_q,
                );
                let bc_w = if tr.reward_norm > bc_reward_thr {
                    0.20 * inv_bs
                } else {
                    0.0
                };
                for k in 0..a {
                    let tanh_deriv = (1.0 - pi_act[k] * pi_act[k]).max(0.0);
                    let bc_grad = if bc_w > 0.0 {
                        bc_w * (pi_act[k] - tr.action.get(k).copied().unwrap_or(0.0))
                    } else {
                        0.0
                    };
                    d_actor_out[k] = ((d_x_q[s + k] + bc_grad) * tanh_deriv).clamp(-2.0, 2.0);
                }
                self.actor.backward_accum_ln(
                    &tr.state,
                    &pi_h1,
                    &pi_h2,
                    &d_actor_out,
                    &mut d_h1,
                    &mut d_h2,
                    &ln_actor,
                );
            }
        }

        let lr_dyn = 3e-3_f32;
        let lr_critic = 2.5e-3_f32;
        self.dynamics[0].adam_step(lr_dyn, 1e-5);
        self.dynamics[1].adam_step(lr_dyn, 1e-5);
        self.critic.adam_step(lr_critic, 1e-5);
        self.critic_target.ema_update_from(&self.critic, 0.02);
        if use_actor_critic {
            self.q_critics[0].adam_step(lr_critic, 1e-5);
            self.q_critics[1].adam_step(lr_critic, 1e-5);
            self.q_targets[0].ema_update_from(&self.q_critics[0], 0.02);
            self.q_targets[1].ema_update_from(&self.q_critics[1], 0.02);
        }
        if update_actor {
            // ExIt / TD-MPC2 CEM-to-Actor policy distillation from recorded elite actions
            if !self.elite_demos.is_empty() {
                let e_len = self.elite_demos.len();
                let e_bs = 16usize.min(e_len);
                let dist_scale = 0.35 / (e_bs as f32);
                for _ in 0..e_bs {
                    let e_idx = (lcg_next(rng) as usize) % e_len;
                    let (ref z_e, ref a_e) = self.elite_demos[e_idx];
                    self.actor.forward_into_ln(
                        z_e,
                        &mut pi_h1,
                        &mut pi_h2,
                        &mut pi_act,
                        &mut ln_actor,
                    );
                    for k in 0..a {
                        let a_pi = if pi_act[k].is_finite() {
                            pi_act[k].tanh()
                        } else {
                            0.0
                        };
                        let tgt = a_e.get(k).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                        let tanh_deriv = (1.0 - a_pi * a_pi).max(0.0);
                        d_actor_out[k] = (dist_scale * (a_pi - tgt) * tanh_deriv).clamp(-2.0, 2.0);
                    }
                    self.actor.backward_accum_ln(
                        z_e,
                        &pi_h1,
                        &pi_h2,
                        &d_actor_out,
                        &mut d_h1,
                        &mut d_h2,
                        &ln_actor,
                    );
                }
            }
            self.actor.adam_step(1.5e-3, 1e-5);
        }
        self.grad_steps = self.grad_steps.saturating_add(1);

        (loss_sum / ((bs * 2 * (s + 1)) as f32)).sqrt()
    }

    /// Receding-horizon Cross-Entropy Method (CEM) planner with PETS TS1 ensemble sampling,
    /// TD-MPC2-style warm-starting + terminal critic bootstrapping, and latent goal-error cost.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_cem_action(
        &mut self,
        z0: &[f32],
        horizon: usize,
        pop_size: usize,
        elites: usize,
        iters: usize,
        explore_bonus: f32,
        rng: &mut u64,
    ) -> Vec<f32> {
        self.plan_cem_action_coupled(
            z0,
            horizon,
            pop_size,
            elites,
            iters,
            explore_bonus,
            None,
            None,
            rng,
        )
    }

    /// Receding-horizon CEM planner directly coupled to `CognitiveEngine`'s JEPA asymmetric
    /// quasimetric `progress_head` (via [`StateToJepaBridge`]) and causally isolated
    /// [`AffectSnapshot`] (pain/overload avoidance + boredom-modulated epistemic exploration).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_cem_action_coupled(
        &mut self,
        z0: &[f32],
        horizon: usize,
        pop_size: usize,
        elites: usize,
        iters: usize,
        explore_bonus: f32,
        jepa_coupling: Option<(&StateToJepaBridge, &HostProgressHeadCache, f32)>,
        affect: Option<&AffectSnapshot>,
        rng: &mut u64,
    ) -> Vec<f32> {
        let h_steps = horizon.max(2);
        let pop = pop_size.max(8);
        let n_elites = elites.clamp(2, pop);
        let n_iters = iters.max(1);
        let a = self.action_dim;
        let s = self.state_dim;
        let seq_len = h_steps * a;

        let eff_explore_bonus = if let Some(aff) = affect {
            (explore_bonus + 0.04 * aff.boredom.clamp(0.0, 1.0)).max(0.0)
        } else {
            explore_bonus.max(0.0)
        };
        let pain_effort_penalty = if let Some(aff) = affect {
            if aff.overload_pain > 0.45 {
                0.015 * aff.overload_pain.clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let preproj_goal_coords = jepa_coupling
            .filter(|(b, _, w)| b.has_goal() && *w > 0.0)
            .and_then(|(b, pc, _)| b.goal_coords(pc));

        let mut mean = vec![0.0_f32; seq_len];
        if self.cem_prev_horizon == h_steps && self.cem_prev_mean.len() == seq_len {
            mean[..seq_len - a].copy_from_slice(&self.cem_prev_mean[a..]);
        }
        let mut std = vec![0.65_f32; seq_len];

        let mut candidates = vec![0.0_f32; pop * seq_len];
        let mut scores = vec![0.0_f32; pop];
        let mut order: Vec<usize> = (0..pop).collect();

        let mut z_cur = vec![0.0_f32; s];
        let mut x_in = vec![0.0_f32; s + a];
        let mut h1 = vec![0.0_f32; self.hidden];
        let mut h2 = vec![0.0_f32; self.hidden];
        let mut out_d = vec![0.0_f32; s + 1];
        let mut out_d_alt = vec![0.0_f32; s + 1];
        let mut v_out = vec![0.0_f32; 1];
        let mut pi_act = vec![0.0_f32; a];
        let mut q_x_buf = vec![0.0_f32; s + a];
        let use_actor_prior =
            self.goal_err_slice.is_none() && self.state_dim >= 12 && self.grad_steps >= 20;
        let n_pi = if use_actor_prior {
            (pop / 3).max(4).min(pop.saturating_sub(2))
        } else {
            0
        };

        for iter in 0..n_iters {
            for p in 0..pop {
                let base = p * seq_len;
                if iter == 0 && p < n_pi {
                    // Seed policy-guided trajectories closed-loop through learned dynamics (TD-MPC2)
                    let model_idx = p & 1;
                    for (k, dst) in z_cur.iter_mut().enumerate().take(s) {
                        *dst = z0.get(k).copied().unwrap_or(0.0);
                    }
                    let noise_s = if p == 0 {
                        0.0
                    } else if p < (n_pi / 2).max(1) {
                        0.08
                    } else {
                        0.20
                    };
                    for t in 0..h_steps {
                        self.eval_actor(&z_cur, &mut h1, &mut h2, &mut pi_act);
                        let act_base = base + t * a;
                        for k in 0..a {
                            let val = pi_act[k] + noise_s * lcg_normal(rng);
                            candidates[act_base + k] = val.clamp(-1.0, 1.0);
                        }
                        x_in[..s].copy_from_slice(&z_cur[..s]);
                        x_in[s..(s + a)].copy_from_slice(&candidates[act_base..(act_base + a)]);
                        self.dynamics[model_idx].forward_into(&x_in, &mut h1, &mut h2, &mut out_d);
                        for k in 0..s {
                            let dz = (out_d[k] * DELTA_SCALE).clamp(-2.5, 2.5);
                            z_cur[k] = (z_cur[k] + dz).clamp(-5.0, 5.0);
                        }
                    }
                } else {
                    for j in 0..seq_len {
                        let val = if p == n_pi {
                            mean[j]
                        } else {
                            let z = lcg_normal(rng);
                            mean[j] + std[j] * z
                        };
                        candidates[base + j] = val.clamp(-1.0, 1.0);
                    }
                }
            }

            for (p, score_slot) in scores.iter_mut().enumerate().take(pop) {
                let base = p * seq_len;
                let model_idx = p & 1;
                for (k, dst) in z_cur.iter_mut().enumerate().take(s) {
                    *dst = z0.get(k).copied().unwrap_or(0.0);
                }
                let mut total = 0.0_f32;
                let mut disc = 1.0_f32;

                for t in 0..h_steps {
                    x_in[..s].copy_from_slice(&z_cur[..s]);
                    let act_base = base + t * a;
                    let act_slice = &candidates[act_base..(act_base + a)];
                    x_in[s..(s + a)].copy_from_slice(act_slice);

                    self.dynamics[model_idx].forward_into(&x_in, &mut h1, &mut h2, &mut out_d);

                    let r_hat = sigmoid(out_d[s]);
                    let mut disp_bonus = 0.0_f32;
                    if t == 0 && eff_explore_bonus > 0.0 {
                        self.dynamics[1 - model_idx]
                            .forward_into(&x_in, &mut h1, &mut h2, &mut out_d_alt);
                        let mut sq = 0.0_f32;
                        for k in 0..s {
                            let d = (out_d[k] - out_d_alt[k]) * DELTA_SCALE;
                            sq += d * d;
                        }
                        disp_bonus = eff_explore_bonus * (sq / (s as f32)).sqrt().clamp(0.0, 1.5);
                    }

                    for k in 0..s {
                        let dz = (out_d[k] * DELTA_SCALE).clamp(-2.5, 2.5);
                        z_cur[k] = (z_cur[k] + dz).clamp(-5.0, 5.0);
                    }

                    let goal_bonus = self.goal_proximity_bonus(&z_cur);
                    let effort_cost = if pain_effort_penalty > 0.0 {
                        let a_sq: f32 = act_slice.iter().map(|v| v * v).sum::<f32>() / (a as f32);
                        pain_effort_penalty * a_sq
                    } else {
                        0.0
                    };
                    total += disc * (r_hat + goal_bonus + disp_bonus - effort_cost);
                    disc *= self.gamma;
                }

                if self.goal_err_slice.is_some() {
                    // Pure goal-conditioned latent MPC (DINO-WM / LeWorldModel principle):
                    // generalizes zero-shot to unseen randomized targets without critic angle memorization.
                    total += disc * 3.0 * self.goal_proximity_bonus(&z_cur);
                } else {
                    let v_term = self.eval_target_value(&z_cur, &mut h1, &mut h2, &mut v_out);
                    let term_val = if use_actor_prior {
                        self.eval_actor(&z_cur, &mut h1, &mut h2, &mut pi_act);
                        let q_term = self.eval_target_min_q(
                            &z_cur,
                            &pi_act,
                            &mut q_x_buf,
                            &mut h1,
                            &mut h2,
                            &mut v_out,
                        );
                        0.5 * v_term + 0.5 * q_term
                    } else {
                        v_term
                    };
                    total += disc * term_val;
                }
                if iter + 1 == n_iters {
                    if let (Some((bridge, progress_cache, weight)), Some(ref gc)) =
                        (jepa_coupling, &preproj_goal_coords)
                    {
                        total += disc
                            * weight
                            * bridge.quasimetric_goal_bonus_preprojected(&z_cur, progress_cache, gc);
                    }
                }
                *score_slot = if total.is_finite() { total } else { -1e6 };
            }

            order.sort_by(|&i, &j| {
                scores[j]
                    .partial_cmp(&scores[i])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let inv_e = 1.0 / (n_elites as f32);
            for j in 0..seq_len {
                let mut m_sum = 0.0_f32;
                for &idx in order.iter().take(n_elites) {
                    m_sum += candidates[idx * seq_len + j];
                }
                let new_m = m_sum * inv_e;
                let mut v_sum = 0.0_f32;
                for &idx in order.iter().take(n_elites) {
                    let d = candidates[idx * seq_len + j] - new_m;
                    v_sum += d * d;
                }
                let new_std = (v_sum * inv_e).sqrt().clamp(0.08, 0.80);
                mean[j] = 0.25 * mean[j] + 0.75 * new_m;
                std[j] = 0.25 * std[j] + 0.75 * new_std;
            }
        }

        self.cem_prev_mean = mean.clone();
        self.cem_prev_horizon = h_steps;
        let out_action: Vec<f32> = mean[..a].iter().map(|&v| v.clamp(-1.0, 1.0)).collect();
        if self.goal_err_slice.is_none() && self.state_dim >= 12 {
            let best_s = scores[order[0]];
            let mean_s = scores.iter().copied().sum::<f32>() / (pop as f32);
            if best_s.is_finite() && mean_s.is_finite() && best_s > mean_s + 0.02 {
                const ELITE_CAP: usize = 4096;
                let z_rec: Vec<f32> = (0..s).map(|k| z0.get(k).copied().unwrap_or(0.0)).collect();
                let a_rec = out_action.clone();
                if self.elite_demos.len() < ELITE_CAP {
                    self.elite_demos.push((z_rec, a_rec));
                } else {
                    self.elite_demos[self.elite_demos_head] = (z_rec, a_rec);
                    self.elite_demos_head = (self.elite_demos_head + 1) % ELITE_CAP;
                }
            }
        }
        out_action
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.5;
    }
    let c = x.clamp(-16.0, 16.0);
    1.0 / (1.0 + (-c).exp())
}

#[inline]
pub fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

#[inline]
pub fn lcg_uniform01(state: &mut u64) -> f32 {
    ((lcg_next(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

#[inline]
pub fn lcg_uniform_signed(state: &mut u64) -> f32 {
    lcg_uniform01(state) * 2.0 - 1.0
}

#[inline]
fn lcg_normal(state: &mut u64) -> f32 {
    let sum = lcg_uniform01(state)
        + lcg_uniform01(state)
        + lcg_uniform01(state)
        + lcg_uniform01(state)
        + lcg_uniform01(state)
        + lcg_uniform01(state);
    (sum - 3.0) * std::f32::consts::SQRT_2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_world_model_learns_nonlinear_dynamics_and_plans_positive_reward() {
        let mut wm = OnlineWorldModel::new(2, 1, None, 7);
        let mut rng = 12345_u64;

        for step in 0..300u64 {
            let z0 = lcg_uniform_signed(&mut rng);
            let a = lcg_uniform_signed(&mut rng);
            let nz0 = (z0 + 0.15 * a).clamp(-1.0, 1.0);
            let nz1 = nz0.sin();
            let r = (-(nz0 - 0.8).powi(2) * 3.0).exp();
            wm.push_transition(Transition {
                state: vec![z0, z0.sin()],
                action: vec![a],
                next_state: vec![nz0, nz1],
                reward_norm: r,
                episode_id: step,
            });
        }

        let first_loss = wm.train_batch(32, &mut rng);
        let mut last_loss = first_loss;
        for _ in 0..120 {
            last_loss = wm.train_batch(32, &mut rng);
        }
        assert!(last_loss.is_finite());
        assert!(
            last_loss < first_loss * 0.5,
            "expected world-model loss drop: {first_loss} -> {last_loss}"
        );

        let act = wm.plan_cem_action(&[0.0, 0.0], 8, 32, 6, 3, 0.0, &mut rng);
        assert!(
            act[0] > 0.25,
            "expected CEM to steer right (+a) toward z0=+0.8 reward peak, got {:?}",
            act
        );
    }

    #[test]
    fn mlp2_input_grad_matches_finite_differences() {
        let net = Mlp2::new(6, 16, 1, 0.5, 99);
        let x = [0.25_f32, -0.4, 0.7, -0.1, 0.55, -0.8];
        let mut h1 = vec![0.0; 16];
        let mut h2 = vec![0.0; 16];
        let mut out = vec![0.0; 1];
        net.forward_into(&x, &mut h1, &mut h2, &mut out);

        let mut d_h1 = vec![0.0; 16];
        let mut d_h2 = vec![0.0; 16];
        let mut d_x = vec![0.0; 6];
        net.input_grad(&h1, &h2, &[1.0], &mut d_h1, &mut d_h2, &mut d_x);

        let eps = 1e-3_f32;
        for j in 0..6 {
            let mut xp = x;
            let mut xm = x;
            xp[j] += eps;
            xm[j] -= eps;
            let mut out_p = vec![0.0; 1];
            let mut out_m = vec![0.0; 1];
            net.forward_into(&xp, &mut h1, &mut h2, &mut out_p);
            net.forward_into(&xm, &mut h1, &mut h2, &mut out_m);
            let fd = (out_p[0] - out_m[0]) / (2.0 * eps);
            assert!(
                (d_x[j] - fd).abs() < 1e-3,
                "dim {j}: analytic={} vs fd={}",
                d_x[j],
                fd
            );
        }
    }

    #[test]
    fn mlp2_layernorm_input_grad_matches_finite_differences() {
        let net = Mlp2::new_layernorm(6, 16, 1, 0.5, 101);
        let x = [0.25_f32, -0.4, 0.7, -0.1, 0.55, -0.8];
        let mut h1 = vec![0.0; 16];
        let mut h2 = vec![0.0; 16];
        let mut out = vec![0.0; 1];
        let mut ln = MlpLnCache::new(16);
        net.forward_into_ln(&x, &mut h1, &mut h2, &mut out, &mut ln);

        let mut d_h1 = vec![0.0; 16];
        let mut d_h2 = vec![0.0; 16];
        let mut d_x = vec![0.0; 6];
        net.input_grad_ln(&h1, &h2, &[1.0], &mut d_h1, &mut d_h2, &mut d_x, &ln);

        let eps = 1e-3_f32;
        for j in 0..6 {
            let mut xp = x;
            let mut xm = x;
            xp[j] += eps;
            xm[j] -= eps;
            let mut out_p = vec![0.0; 1];
            let mut out_m = vec![0.0; 1];
            net.forward_into(&xp, &mut h1, &mut h2, &mut out_p);
            net.forward_into(&xm, &mut h1, &mut h2, &mut out_m);
            let fd = (out_p[0] - out_m[0]) / (2.0 * eps);
            assert!(
                (d_x[j] - fd).abs() < 1e-3,
                "LN dim {j}: analytic={} vs fd={}",
                d_x[j],
                fd
            );
        }
    }

    #[test]
    fn twin_q_actor_cem_learns_6dof_continuous_control() {
        let mut wm = OnlineWorldModel::new(16, 6, None, 42);
        let mut rng = 777_u64;
        for step in 0..600u64 {
            let z: Vec<f32> = (0..16).map(|_| lcg_uniform_signed(&mut rng) * 0.5).collect();
            let a: Vec<f32> = (0..6).map(|_| lcg_uniform_signed(&mut rng)).collect();
            let mut nz = z.clone();
            let mut align = 0.0_f32;
            for k in 0..6 {
                nz[k] = (z[k] + 0.12 * a[k]).clamp(-1.0, 1.0);
                // Reward peak when a[k] has sign matching target +0.6 on even, -0.6 on odd
                let tgt = if k % 2 == 0 { 0.6 } else { -0.6 };
                align += (-(nz[k] - tgt).powi(2) * 2.0).exp();
            }
            let r = (align / 6.0).clamp(0.0, 1.0);
            wm.push_transition(Transition {
                state: z,
                action: a,
                next_state: nz,
                reward_norm: r,
                episode_id: step,
            });
        }
        for _ in 0..160 {
            let loss = wm.train_batch(32, &mut rng);
            assert!(loss.is_finite());
        }
        let z0 = vec![0.0_f32; 16];
        let act = wm.plan_cem_action(&z0, 6, 48, 8, 3, 0.0, &mut rng);
        assert_eq!(act.len(), 6);
        // Check actor + CEM steers in the right direction on at least 5 of 6 joints
        let correct_signs = act
            .iter()
            .enumerate()
            .filter(|&(k, &v)| if k % 2 == 0 { v > 0.1 } else { v < -0.1 })
            .count();
        assert!(
            correct_signs >= 5,
            "expected >= 5/6 joints steered correctly, got act={act:?}"
        );
    }
}
