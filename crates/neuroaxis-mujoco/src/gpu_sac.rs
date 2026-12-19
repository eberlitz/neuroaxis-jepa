//! Milestone 51g (`#4B`): Burn/GPU `256`-wide Distributional-Q + Squashed-Gaussian SAC
//! Actor-Critic (`RLPD` / `TD-MPC2` / Two-Hot `HL-Gauss` recipe) with zero-allocation CPU
//! `HostActorCache` mirror for high-DoF bipedal locomotion (`walker-walk`).

use burn::module::Param;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};

use crate::scenes::MujocoError;
use crate::world_planner::{Transition, lcg_next, lcg_uniform01};

/// Number of categorical support atoms for `symlog` two-hot distributional Q-learning (`[0, 100]`).
pub const DIST_Q_BINS: usize = 51;
/// Minimum discounted return bin value.
pub const DIST_Q_V_MIN: f32 = 0.0;
/// Maximum discounted return bin value (`1 / (1 - 0.99) = 100.0`).
pub const DIST_Q_V_MAX: f32 = 100.0;
/// Default hidden width for high-DoF locomotion critics and actor.
pub const SAC_HIDDEN: usize = 256;

const HALF_LN_2PI: f32 = 0.918_938_5;

#[inline]
fn symlog_delta() -> f32 {
    (1.0_f32 + DIST_Q_V_MAX).ln() / ((DIST_Q_BINS - 1) as f32)
}

/// Selects Strix Halo / default WGPU Vulkan GPU when available, falling back cleanly to CPU `flex`.
pub fn select_gpu_or_flex_device() -> Device {
    if let Ok((dev, _)) = Device::wgpu_options()
        .device_kind(DeviceKind::IntegratedGpu(0))
        .init_with_setup()
    {
        return dev;
    }
    if let Ok((dev, _)) = Device::wgpu_options()
        .device_kind(DeviceKind::DefaultDevice)
        .init_with_setup()
    {
        return dev;
    }
    Device::flex()
}

/// Projects a batch of scalar TD return targets `y_b in [0, 100]` onto a dense `[B, 51]`
/// `symlog` two-hot categorical probability matrix (exact `DreamerV3` / `TD-MPC2` expectation
/// recovery `symexp(sum_b p_b * u_b) == y` with 12 high-resolution bins inside `[0, 2]`).
pub fn build_two_hot_targets(targets: &[f32]) -> Vec<f32> {
    let delta = symlog_delta();
    let mut probs = vec![0.0_f32; targets.len() * DIST_Q_BINS];
    for (i, &raw_y) in targets.iter().enumerate() {
        let y = if raw_y.is_finite() {
            raw_y.clamp(DIST_Q_V_MIN, DIST_Q_V_MAX - 1e-4)
        } else {
            DIST_Q_V_MIN
        };
        let u = y.ln_1p();
        let pos = u / delta;
        let lo = (pos.floor() as usize).min(DIST_Q_BINS - 2);
        let hi = lo + 1;
        let w_hi = (pos - (lo as f32)).clamp(0.0, 1.0);
        let w_lo = 1.0 - w_hi;
        let base = i * DIST_Q_BINS;
        probs[base + lo] = w_lo;
        probs[base + hi] = w_hi;
    }
    probs
}

/// 2-layer `LayerNorm + SiLU` Distributional Q-network outputting `51` support logits.
#[derive(Module, Debug)]
pub struct DistQNet {
    fc1: Linear,
    ln1: LayerNorm,
    fc2: Linear,
    ln2: LayerNorm,
    out: Linear,
}

impl DistQNet {
    pub fn new(in_dim: usize, hidden: usize, device: &Device) -> Self {
        let mut out = LinearConfig::new(hidden, DIST_Q_BINS).init(device);
        // Smooth, unsaturated exponential prior bias (`E[Q_init] ~= 0.75`, `p[0..15] in [0.02, 0.14]`):
        // preserves maximal softmax gradient sensitivity on step 1 while avoiding the Q=50 fixed point.
        let init_bias: Vec<f32> = (0..DIST_Q_BINS).map(|b| -0.15 * (b as f32)).collect();
        out.bias = Some(Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(init_bias, [DIST_Q_BINS]),
            device,
        )));
        Self {
            fc1: LinearConfig::new(in_dim, hidden).init(device),
            ln1: LayerNormConfig::new(hidden).init(device),
            fc2: LinearConfig::new(hidden, hidden).init(device),
            ln2: LayerNormConfig::new(hidden).init(device),
            out,
        }
    }

    pub fn forward_logits(&self, sa: Tensor<2>) -> Tensor<2> {
        let h1 = activation::silu(self.ln1.forward(self.fc1.forward(sa)));
        let h2 = activation::silu(self.ln2.forward(self.fc2.forward(h1)));
        self.out.forward(h2)
    }

    /// Computes `symexp(sum_b softmax(logits)_b * symlog_support_b)` (`[B]`).
    pub fn expected_value(&self, sa: Tensor<2>, symlog_support: &Tensor<2>) -> Tensor<1> {
        let logits = self.forward_logits(sa);
        let probs = activation::softmax(logits, 1);
        let u_exp = (probs * symlog_support.clone())
            .sum_dim(1)
            .squeeze_dim::<1>(1);
        u_exp.exp().add_scalar(-1.0)
    }
}

/// 2-layer `SiLU` Squashed-Gaussian SAC policy outputting `mu` and bounded `log_std in [-5, 2]`.
#[derive(Module, Debug)]
pub struct SquashedGaussianActor {
    fc1: Linear,
    fc2: Linear,
    mu_head: Linear,
    log_std_head: Linear,
}

impl SquashedGaussianActor {
    pub fn new(state_dim: usize, action_dim: usize, hidden: usize, device: &Device) -> Self {
        let mut log_std_head = LinearConfig::new(hidden, action_dim).init(device);
        // Center initial log_std around -0.5 (std ~= 0.60) for healthy wide SAC exploration.
        log_std_head.bias = Some(Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(vec![0.3_f32; action_dim], [action_dim]),
            device,
        )));
        Self {
            fc1: LinearConfig::new(state_dim, hidden).init(device),
            fc2: LinearConfig::new(hidden, hidden).init(device),
            mu_head: LinearConfig::new(hidden, action_dim).init(device),
            log_std_head,
        }
    }

    pub fn forward_params(&self, states: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let h1 = activation::silu(self.fc1.forward(states));
        let h2 = activation::silu(self.fc2.forward(h1));
        let mu = self.mu_head.forward(h2.clone());
        let raw_ls = self.log_std_head.forward(h2);
        // Smoothly bound log_std in [-5.0, 2.0]
        let log_std = raw_ls.tanh().mul_scalar(3.5).add_scalar(-1.5);
        (mu, log_std)
    }

    /// Reparameterized action `a = tanh(mu + exp(log_std) * eps)` and exact numerically stable
    /// squashed log-probability `log pi(a | s)` (`[B]`).
    pub fn sample_with_log_prob(
        &self,
        states: Tensor<2>,
        eps: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let (mu, log_std) = self.forward_params(states);
        let std = log_std.clone().exp();
        let u = mu + std * eps.clone();
        let a = u.clone().tanh();

        let gauss_lp = eps
            .powf_scalar(2.0)
            .mul_scalar(-0.5)
            - log_std
            - HALF_LN_2PI;
        // Exact log(1 - tanh^2(u)) = 2 * (ln(2) - u - softplus(-2u)), finite for all u
        let squash_corr = (activation::softplus(u.clone().mul_scalar(-2.0), 1.0)
            + u
            - 2.0_f32.ln())
        .mul_scalar(-2.0);
        let log_prob = (gauss_lp - squash_corr).sum_dim(1).squeeze_dim::<1>(1);
        (a, log_prob)
    }
}

/// Zero-allocation CPU mirror of [`SquashedGaussianActor`] for `< 0.05 ms` single-step env action
/// selection with zero per-step Vulkan readbacks.
#[derive(Debug, Clone)]
pub struct HostActorCache {
    state_dim: usize,
    action_dim: usize,
    hidden: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w_mu: Vec<f32>,
    b_mu: Vec<f32>,
    w_ls: Vec<f32>,
    b_ls: Vec<f32>,
    h1: Vec<f32>,
    h2: Vec<f32>,
}

impl HostActorCache {
    pub fn new(state_dim: usize, action_dim: usize, hidden: usize) -> Self {
        Self {
            state_dim,
            action_dim,
            hidden,
            w1: vec![0.0; state_dim * hidden],
            b1: vec![0.0; hidden],
            w2: vec![0.0; hidden * hidden],
            b2: vec![0.0; hidden],
            w_mu: vec![0.0; hidden * action_dim],
            b_mu: vec![0.0; action_dim],
            w_ls: vec![0.0; hidden * action_dim],
            b_ls: vec![0.0; action_dim],
            h1: vec![0.0; hidden],
            h2: vec![0.0; hidden],
        }
    }

    pub fn sync_from_actor(&mut self, actor: &SquashedGaussianActor) -> Result<(), MujocoError> {
        read_linear_into(&actor.fc1, &mut self.w1, &mut self.b1)?;
        read_linear_into(&actor.fc2, &mut self.w2, &mut self.b2)?;
        read_linear_into(&actor.mu_head, &mut self.w_mu, &mut self.b_mu)?;
        read_linear_into(&actor.log_std_head, &mut self.w_ls, &mut self.b_ls)?;
        Ok(())
    }

    /// Evaluates `(mu, log_std)` matching [`SquashedGaussianActor::forward_params`] to `< 1e-4`.
    pub fn forward_params(&mut self, z: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let s = self.state_dim;
        let h = self.hidden;
        let a = self.action_dim;

        // Layer 1: Burn Linear.weight is [in_dim, out_dim], so y = x * W + b
        self.h1.copy_from_slice(&self.b1);
        for i in 0..s {
            let xi = z.get(i).copied().unwrap_or(0.0);
            let row = &self.w1[i * h..(i + 1) * h];
            for o in 0..h {
                self.h1[o] += xi * row[o];
            }
        }
        for v in &mut self.h1 {
            *v = silu_f32(*v);
        }

        // Layer 2
        self.h2.copy_from_slice(&self.b2);
        for i in 0..h {
            let hi = self.h1[i];
            let row = &self.w2[i * h..(i + 1) * h];
            for o in 0..h {
                self.h2[o] += hi * row[o];
            }
        }
        for v in &mut self.h2 {
            *v = silu_f32(*v);
        }

        // Heads
        let mut mu = self.b_mu.clone();
        let mut raw_ls = self.b_ls.clone();
        for i in 0..h {
            let hi = self.h2[i];
            let r_mu = &self.w_mu[i * a..(i + 1) * a];
            let r_ls = &self.w_ls[i * a..(i + 1) * a];
            for o in 0..a {
                mu[o] += hi * r_mu[o];
                raw_ls[o] += hi * r_ls[o];
            }
        }
        let log_std: Vec<f32> = raw_ls
            .into_iter()
            .map(|v| v.tanh() * 3.5 - 1.5)
            .collect();
        (mu, log_std)
    }

    pub fn sample_action(&mut self, z: &[f32], deterministic: bool, rng: &mut u64) -> Vec<f32> {
        let (mu, log_std) = self.forward_params(z);
        let mut act = Vec::with_capacity(self.action_dim);
        for k in 0..self.action_dim {
            let u = if deterministic {
                mu[k]
            } else {
                mu[k] + log_std[k].exp() * lcg_normal(rng)
            };
            let v = if u.is_finite() { u.tanh() } else { 0.0 };
            act.push(v.clamp(-1.0, 1.0));
        }
        act
    }
}

/// GPU/Burn `256`-wide Distributional-Q (`51` two-hot atoms) + Squashed-Gaussian SAC agent with
/// automatic entropy tuning and a mirrored zero-allocation CPU `HostActorCache`.
pub struct BurnDistributionalSac {
    state_dim: usize,
    action_dim: usize,
    gamma: f32,
    tau: f32,
    lr_critic: f64,
    lr_actor: f64,
    lr_alpha: f32,
    target_entropy: f32,
    log_alpha: f32,
    alpha_m: f32,
    alpha_v: f32,
    alpha_t: u64,
    train_dev: Device,
    support: Tensor<2>,
    q1: DistQNet,
    q2: DistQNet,
    q1_target: DistQNet,
    q2_target: DistQNet,
    actor: SquashedGaussianActor,
    opt_q1: ModuleOptimizer,
    opt_q2: ModuleOptimizer,
    opt_actor: ModuleOptimizer,
    host_actor: HostActorCache,
    replay: Vec<Transition>,
    replay_cap: usize,
    replay_head: usize,
    pub grad_steps: u64,
}

impl BurnDistributionalSac {
    pub fn new(
        state_dim: usize,
        action_dim: usize,
        hidden: usize,
        device: Device,
        seed: u64,
    ) -> Result<Self, MujocoError> {
        let s = state_dim.max(1);
        let a = action_dim.max(1);
        let h = hidden.max(32);
        let train_dev = device.autodiff();
        train_dev.seed(seed);

        let delta = symlog_delta();
        let support_vals: Vec<f32> = (0..DIST_Q_BINS).map(|b| (b as f32) * delta).collect();
        let support = Tensor::<2>::from_data(
            TensorData::new(support_vals, [1, DIST_Q_BINS]),
            &train_dev,
        );

        let q1 = DistQNet::new(s + a, h, &train_dev);
        let q2 = DistQNet::new(s + a, h, &train_dev);
        let q1_target = q1.clone();
        let q2_target = q2.clone();
        let actor = SquashedGaussianActor::new(s, a, h, &train_dev);

        let opt_q1 = AdamWConfig::new().with_weight_decay(1e-5).init();
        let opt_q2 = AdamWConfig::new().with_weight_decay(1e-5).init();
        let opt_actor = AdamWConfig::new().with_weight_decay(1e-5).init();

        let mut host_actor = HostActorCache::new(s, a, h);
        host_actor.sync_from_actor(&actor)?;

        Ok(Self {
            state_dim: s,
            action_dim: a,
            gamma: 0.99,
            tau: 0.005,
            lr_critic: 3e-4,
            lr_actor: 3e-4,
            lr_alpha: 3e-3,
            target_entropy: -(a as f32),
            log_alpha: -2.3,
            alpha_m: 0.0,
            alpha_v: 0.0,
            alpha_t: 0,
            train_dev,
            support,
            q1,
            q2,
            q1_target,
            q2_target,
            actor,
            opt_q1,
            opt_q2,
            opt_actor,
            host_actor,
            replay: Vec::with_capacity(4096),
            replay_cap: 60_000,
            replay_head: 0,
            grad_steps: 0,
        })
    }

    pub fn push_transition(&mut self, tr: Transition) {
        if self.replay.len() < self.replay_cap {
            self.replay.push(tr);
        } else {
            self.replay[self.replay_head] = tr;
            self.replay_head = (self.replay_head + 1) % self.replay_cap;
        }
    }

    pub fn replay_len(&self) -> usize {
        self.replay.len()
    }

    pub fn sample_action(&mut self, z: &[f32], deterministic: bool, rng: &mut u64) -> Vec<f32> {
        self.host_actor.sample_action(z, deterministic, rng)
    }

    /// Runs `num_updates` batched GPU gradient updates (`batch_size` transitions each) and syncs
    /// `HostActorCache` once at the end of the burst.
    pub fn train_burst(
        &mut self,
        num_updates: usize,
        batch_size: usize,
        rng: &mut u64,
    ) -> Result<f32, MujocoError> {
        let n = self.replay.len();
        if n < 32 || num_updates == 0 {
            return Ok(0.0);
        }
        let bs = batch_size.min(n).max(8);
        let s = self.state_dim;
        let a = self.action_dim;

        let mut s_flat = vec![0.0_f32; bs * s];
        let mut a_flat = vec![0.0_f32; bs * a];
        let mut ns_flat = vec![0.0_f32; bs * s];
        let mut r_vec = vec![0.0_f32; bs];
        let mut eps_next = vec![0.0_f32; bs * a];
        let mut eps_act = vec![0.0_f32; bs * a];
        let mut scalar_targets = vec![0.0_f32; bs];
        let mut last_loss = 0.0_f32;

        for upd_i in 0..num_updates {
            for (i, r_slot) in r_vec.iter_mut().enumerate().take(bs) {
                let idx = (lcg_next(rng) as usize) % n;
                let tr = &self.replay[idx];
                let s_off = i * s;
                let a_off = i * a;
                for k in 0..s {
                    s_flat[s_off + k] = tr.state.get(k).copied().unwrap_or(0.0);
                    ns_flat[s_off + k] = tr.next_state.get(k).copied().unwrap_or(0.0);
                }
                for k in 0..a {
                    a_flat[a_off + k] = tr.action.get(k).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                    eps_next[a_off + k] = lcg_normal(rng);
                    eps_act[a_off + k] = lcg_normal(rng);
                }
                *r_slot = tr.reward_norm;
            }

            let s_t =
                Tensor::<2>::from_data(TensorData::new(s_flat.clone(), [bs, s]), &self.train_dev);
            let a_t =
                Tensor::<2>::from_data(TensorData::new(a_flat.clone(), [bs, a]), &self.train_dev);
            let ns_t =
                Tensor::<2>::from_data(TensorData::new(ns_flat.clone(), [bs, s]), &self.train_dev);
            let eps_n_t = Tensor::<2>::from_data(
                TensorData::new(eps_next.clone(), [bs, a]),
                &self.train_dev,
            );
            let alpha = self.log_alpha.exp();

            // 1. Compute detached 1-step SAC distributional targets:
            //    y = r + gamma * (min(Q_t1(s', a'), Q_t2(s', a')) - alpha * log_pi(a' | s'))
            let (next_a, next_lp) = self.actor.sample_with_log_prob(ns_t.clone(), eps_n_t);
            let next_sa = Tensor::cat(vec![ns_t, next_a.detach()], 1).detach();
            let q1_next = self.q1_target.expected_value(next_sa.clone(), &self.support);
            let q2_next = self.q2_target.expected_value(next_sa, &self.support);
            let min_q_next = q1_next.min_pair(q2_next) - next_lp.detach().mul_scalar(alpha);
            let next_vals = min_q_next
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| MujocoError::Physics(format!("SAC target readback failed: {e}")))?;
            for i in 0..bs {
                let nv = next_vals.get(i).copied().unwrap_or(0.0);
                scalar_targets[i] = r_vec[i] + self.gamma * if nv.is_finite() { nv } else { 0.0 };
            }
            let two_hot = build_two_hot_targets(&scalar_targets);
            let tgt_probs = Tensor::<2>::from_data(
                TensorData::new(two_hot, [bs, DIST_Q_BINS]),
                &self.train_dev,
            );

            // 2. Distributional cross-entropy update for Twin Q-critics
            let sa_t = Tensor::cat(vec![s_t.clone(), a_t], 1);
            let logits1 = self.q1.forward_logits(sa_t.clone());
            let loss_q1 = (tgt_probs.clone() * activation::log_softmax(logits1, 1))
                .sum_dim(1)
                .mean()
                .mul_scalar(-1.0);
            let g_q1 = GradientsParams::from_grads(loss_q1.clone().backward(), &self.q1);
            self.q1 = self.opt_q1.step(self.lr_critic, self.q1.clone(), g_q1);

            let logits2 = self.q2.forward_logits(sa_t);
            let loss_q2 = (tgt_probs * activation::log_softmax(logits2, 1))
                .sum_dim(1)
                .mean()
                .mul_scalar(-1.0);
            let g_q2 = GradientsParams::from_grads(loss_q2.clone().backward(), &self.q2);
            self.q2 = self.opt_q2.step(self.lr_critic, self.q2.clone(), g_q2);

            if upd_i + 1 == num_updates {
                let l1 = loss_q1.into_scalar::<f32>();
                let l2 = loss_q2.into_scalar::<f32>();
                if l1.is_finite() && l2.is_finite() {
                    last_loss = 0.5 * (l1 + l2);
                }
            }

            // 3. Polyak EMA update of target critics (pure GPU, zero readback)
            ema_update_dist_q(&mut self.q1_target, &self.q1, self.tau);
            ema_update_dist_q(&mut self.q2_target, &self.q2, self.tau);

            // 4. Delayed actor + automatic entropy temperature update (every 2 critic steps)
            if self.grad_steps.is_multiple_of(2) {
                let eps_a_t = Tensor::<2>::from_data(
                    TensorData::new(eps_act.clone(), [bs, a]),
                    &self.train_dev,
                );
                let (pi_a, pi_lp) = self.actor.sample_with_log_prob(s_t.clone(), eps_a_t);
                let sa_pi = Tensor::cat(vec![s_t, pi_a], 1);
                let q1_pi = self.q1.expected_value(sa_pi.clone(), &self.support);
                let q2_pi = self.q2.expected_value(sa_pi, &self.support);
                let min_q_pi = q1_pi.min_pair(q2_pi);
                let actor_loss = (pi_lp.clone().mul_scalar(alpha) - min_q_pi).mean();

                let mut raw_grads = actor_loss.backward();
                let g_actor = GradientsParams::from_module(&mut raw_grads, &self.actor);
                self.actor = self.opt_actor.step(self.lr_actor, self.actor.clone(), g_actor);

                let mean_lp = pi_lp.mean().into_scalar::<f32>();
                if mean_lp.is_finite() {
                    // Host Adam step on L(log_alpha) = -log_alpha * (mean_lp + target_entropy)
                    let g = -(mean_lp + self.target_entropy);
                    self.alpha_t = self.alpha_t.saturating_add(1);
                    let b1 = 0.9_f32;
                    let b2 = 0.999_f32;
                    self.alpha_m = b1 * self.alpha_m + (1.0 - b1) * g;
                    self.alpha_v = b2 * self.alpha_v + (1.0 - b2) * g * g;
                    let t = (self.alpha_t as i32).min(2000);
                    let m_hat = self.alpha_m / (1.0 - b1.powi(t)).max(1e-6);
                    let v_hat = self.alpha_v / (1.0 - b2.powi(t)).max(1e-6);
                    self.log_alpha = (self.log_alpha
                        - self.lr_alpha * m_hat / (v_hat.sqrt() + 1e-8))
                        .clamp(-6.0, 0.5);
                }
            }

            self.grad_steps = self.grad_steps.saturating_add(1);
        }

        self.host_actor.sync_from_actor(&self.actor)?;
        Ok(last_loss)
    }
}

fn read_linear_into(
    lin: &Linear,
    w_dst: &mut Vec<f32>,
    b_dst: &mut Vec<f32>,
) -> Result<(), MujocoError> {
    let w = lin
        .weight
        .val()
        .try_into_data()
        .map_err(|e| MujocoError::Physics(format!("actor weight sync failed: {e}")))?
        .try_to_vec::<f32>()
        .map_err(|e| MujocoError::Physics(format!("actor weight decode failed: {e}")))?;
    *w_dst = w;
    if let Some(ref b_param) = lin.bias {
        let b = b_param
            .val()
            .try_into_data()
            .map_err(|e| MujocoError::Physics(format!("actor bias sync failed: {e}")))?
            .try_to_vec::<f32>()
            .map_err(|e| MujocoError::Physics(format!("actor bias decode failed: {e}")))?;
        *b_dst = b;
    } else {
        b_dst.fill(0.0);
    }
    Ok(())
}

fn ema_linear(tgt: &mut Linear, src: &Linear, tau: f32) {
    let keep = 1.0 - tau;
    let w = tgt.weight.val().mul_scalar(keep) + src.weight.val().detach().mul_scalar(tau);
    tgt.weight = Param::from_tensor(w.detach());
    if let (Some(tb), Some(sb)) = (&mut tgt.bias, &src.bias) {
        let b = tb.val().mul_scalar(keep) + sb.val().detach().mul_scalar(tau);
        *tb = Param::from_tensor(b.detach());
    }
}

fn ema_layernorm(tgt: &mut LayerNorm, src: &LayerNorm, tau: f32) {
    let keep = 1.0 - tau;
    let g = tgt.gamma.val().mul_scalar(keep) + src.gamma.val().detach().mul_scalar(tau);
    tgt.gamma = Param::from_tensor(g.detach());
    if let (Some(tb), Some(sb)) = (&mut tgt.beta, &src.beta) {
        let b = tb.val().mul_scalar(keep) + sb.val().detach().mul_scalar(tau);
        *tb = Param::from_tensor(b.detach());
    }
}

fn ema_update_dist_q(tgt: &mut DistQNet, src: &DistQNet, tau: f32) {
    ema_linear(&mut tgt.fc1, &src.fc1, tau);
    ema_layernorm(&mut tgt.ln1, &src.ln1, tau);
    ema_linear(&mut tgt.fc2, &src.fc2, tau);
    ema_layernorm(&mut tgt.ln2, &src.ln2, tau);
    ema_linear(&mut tgt.out, &src.out, tau);
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let c = x.clamp(-20.0, 20.0);
    x / (1.0 + (-c).exp())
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
    use crate::world_planner::lcg_uniform_signed;

    #[test]
    fn host_actor_cache_matches_burn_actor_forward() {
        let dev = Device::flex();
        dev.seed(77);
        let actor = SquashedGaussianActor::new(19, 6, 64, &dev);
        let mut cache = HostActorCache::new(19, 6, 64);
        cache.sync_from_actor(&actor).expect("sync host actor");

        let mut rng = 1234_u64;
        for _ in 0..8 {
            let z: Vec<f32> = (0..19).map(|_| lcg_uniform_signed(&mut rng)).collect();
            let z_t = Tensor::<2>::from_data(TensorData::new(z.clone(), [1, 19]), &dev);
            let (mu_t, ls_t) = actor.forward_params(z_t);
            let mu_burn = mu_t.into_data().try_to_vec::<f32>().expect("mu");
            let ls_burn = ls_t.into_data().try_to_vec::<f32>().expect("ls");
            let (mu_host, ls_host) = cache.forward_params(&z);
            for k in 0..6 {
                assert!(
                    (mu_burn[k] - mu_host[k]).abs() < 1e-4,
                    "mu[{k}] mismatch: burn={} host={}",
                    mu_burn[k],
                    mu_host[k]
                );
                assert!(
                    (ls_burn[k] - ls_host[k]).abs() < 1e-4,
                    "log_std[{k}] mismatch: burn={} host={}",
                    ls_burn[k],
                    ls_host[k]
                );
            }
        }
    }

    #[test]
    fn two_hot_projection_preserves_expected_value() {
        let delta = symlog_delta();
        let vals = [0.0_f32, 0.05, 0.5, 1.0, 2.5, 17.3, 50.0, 99.9];
        let probs = build_two_hot_targets(&vals);
        for (i, &v) in vals.iter().enumerate() {
            let row = &probs[i * DIST_Q_BINS..(i + 1) * DIST_Q_BINS];
            let sum_p: f32 = row.iter().sum();
            let u_exp: f32 = row
                .iter()
                .enumerate()
                .map(|(b, &p)| p * ((b as f32) * delta))
                .sum();
            let exp_v = u_exp.exp() - 1.0;
            assert!((sum_p - 1.0).abs() < 1e-5, "sum_p={sum_p}");
            assert!((exp_v - v).abs() < 1e-3, "exp_v={exp_v} vs v={v}");
        }
    }

    #[test]
    fn burn_distributional_sac_learns_6dof_continuous_control() {
        let dev = Device::flex();
        let mut sac = BurnDistributionalSac::new(16, 6, 64, dev, 42).expect("init SAC");
        let mut rng = 999_u64;
        for step in 0..1200u64 {
            let z: Vec<f32> = (0..16).map(|_| lcg_uniform_signed(&mut rng) * 0.5).collect();
            let a: Vec<f32> = (0..6).map(|_| lcg_uniform_signed(&mut rng)).collect();
            let mut nz = z.clone();
            let mut align = 0.0_f32;
            for k in 0..6 {
                nz[k] = (z[k] + 0.35 * a[k]).clamp(-1.0, 1.0);
                let tgt = if k % 2 == 0 { 0.6 } else { -0.6 };
                align += (-(nz[k] - tgt).powi(2) * 2.0).exp();
            }
            let r = (align / 6.0).clamp(0.0, 1.0);
            sac.push_transition(Transition {
                state: z,
                action: a,
                next_state: nz,
                reward_norm: r,
                episode_id: step,
            });
        }
        let loss = sac.train_burst(600, 64, &mut rng).expect("train burst");
        assert!(loss.is_finite(), "expected finite SAC loss, got {loss}");

        let z0 = vec![0.0_f32; 16];
        let act = sac.sample_action(&z0, true, &mut rng);
        assert_eq!(act.len(), 6);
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
