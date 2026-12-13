//! Pure-Rust online ensemble neural world model (`K=2` 2-layer MLPs), TD Value Critic with
//! EMA target network, episodic replay buffer, and warm-started receding-horizon CEM planner
//! (inspired by `TD-MPC2`, `PETS`, and `LeWorldModel` — zero external ML deps, zero panics).

use noema_core::AffectSnapshot;
use noema_workspace::HostProgressHeadCache;

use crate::cognitive_bridge::StateToJepaBridge;

/// Normalization scale for single-step state deltas `z_{t+1} - z_t` so small-step dynamics
/// (`point_mass`) have `O(1)` regression targets for the `tanh` MLP.
pub const DELTA_SCALE: f32 = 0.25;

/// Fast pure-Rust 2-layer MLP (`in_dim -> hidden -> hidden -> out_dim`) with `tanh` hidden
/// activations and built-in Adam optimizer.
#[derive(Debug, Clone)]
pub struct Mlp2 {
    pub in_dim: usize,
    pub hidden: usize,
    pub out_dim: usize,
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
        let i = self.in_dim;
        let h = self.hidden;
        let o = self.out_dim;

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
    replay: Vec<Transition>,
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
        let hidden = if s <= 10 { 48 } else { 64 };
        let dyn_in = s + a;
        let dyn_out = s + 1; // [scaled_delta_state(s), reward_logit(1)]

        let d0 = Mlp2::new(dyn_in, hidden, dyn_out, 0.35, seed ^ 0x1111_2222);
        let d1 = Mlp2::new(dyn_in, hidden, dyn_out, 0.35, seed ^ 0x3333_4444);
        // Zero-centered tiny output weights so V_init(z) ~= 0.0 (no artificial positive init bias)
        let critic = Mlp2::new(s, hidden, 1, 0.05, seed ^ 0x5555_6666);
        let critic_target = critic.clone();

        Self {
            state_dim: s,
            action_dim: a,
            hidden,
            gamma: 0.97,
            goal_err_slice,
            dynamics: [d0, d1],
            critic,
            critic_target,
            replay: Vec::with_capacity(2048),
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
        if self.replay.len() < self.replay_cap {
            self.replay.push(tr);
        } else {
            self.replay[self.replay_head] = tr;
            self.replay_head = (self.replay_head + 1) % self.replay_cap;
        }
    }

    /// Evaluates the EMA target critic `V_target(z)` bounded cleanly in `[0, 35]`.
    fn eval_target_value(&self, z: &[f32], h1: &mut [f32], h2: &mut [f32], out: &mut [f32]) -> f32 {
        self.critic_target.forward_into(z, h1, h2, out);
        out[0].clamp(0.0, 35.0)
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

        self.dynamics[0].zero_grads();
        self.dynamics[1].zero_grads();
        self.critic.zero_grads();

        let mut loss_sum = 0.0_f32;
        let inv_delta = 1.0 / DELTA_SCALE;

        for _ in 0..bs {
            // Bias 30% of samples toward most recent 1,500 transitions for faster online adaptation
            let idx = if n > 1500 && lcg_uniform01(rng) < 0.30 {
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
                dyn_model.forward_into(&x_dyn, &mut h1, &mut h2, &mut out_d);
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

                dyn_model.backward_accum(&x_dyn, &h1, &h2, &d_out_d, &mut d_h1, &mut d_h2);
            }

            // 1-step TD critic update with EMA target (starts at 0.0 -> zero init bias)
            let next_v = self.eval_target_value(&tr.next_state, &mut t_h1, &mut t_h2, &mut t_out);
            let prox_bonus = self.goal_proximity_bonus(&tr.next_state);
            let step_signal = tr.reward_norm + prox_bonus;
            let td_target = (step_signal + self.gamma * next_v).clamp(0.0, 35.0);

            self.critic
                .forward_into(&tr.state, &mut c_h1, &mut c_h2, &mut c_out);
            let v_pred = c_out[0];
            let v_err = (v_pred - td_target).clamp(-5.0, 5.0);
            let d_critic = [2.0 * v_err * inv_bs];
            self.critic
                .backward_accum(&tr.state, &c_h1, &c_h2, &d_critic, &mut d_h1, &mut d_h2);
        }

        let lr_dyn = 3e-3_f32;
        let lr_critic = 2.5e-3_f32;
        self.dynamics[0].adam_step(lr_dyn, 1e-5);
        self.dynamics[1].adam_step(lr_dyn, 1e-5);
        self.critic.adam_step(lr_critic, 1e-5);
        self.critic_target.ema_update_from(&self.critic, 0.02);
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
            if aff.overload_pain > 0.30 || aff.pain > 0.65 {
                0.04 * (aff.pain.clamp(0.0, 1.0) + aff.overload_pain.clamp(0.0, 1.0))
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

        for iter in 0..n_iters {
            for p in 0..pop {
                let base = p * seq_len;
                for j in 0..seq_len {
                    let val = if p == 0 {
                        mean[j]
                    } else {
                        let z = lcg_normal(rng);
                        mean[j] + std[j] * z
                    };
                    candidates[base + j] = val.clamp(-1.0, 1.0);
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
                    total += disc * v_term;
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
        mean[..a].iter().map(|&v| v.clamp(-1.0, 1.0)).collect()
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

        for _ in 0..300 {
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
}
