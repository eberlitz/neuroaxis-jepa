//! Recurrent multi-timescale Global Workspace neural network and JEPA latent predictor in `burn`.

use std::path::Path;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::loss::{MseLoss, Reduction};
use burn::nn::{
    Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig,
};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData, activation};
use neuroaxis_core::{
    ACTION_COND_DIM, MAX_CORE_V3_ENTITIES, MAX_SENSORY_ENTITIES, NUM_FUTURE_BRANCHES, PROGRESS_DIM,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Continuous within-mode Engression noise width (`z_t = (k_t, xi_t)`, `M146-4`, `R-390`/`R-392`).
pub const CHANCE_NOISE_DIM: usize = 16;
/// Compact hidden width for the 1-NFE encoder-free Mixture-Engression Chance Coda (`~0.20M` params).
pub const CHANCE_HIDDEN_DIM: usize = 128;

/// Applies zero-parameter **continuous physical-time RoPE** ($\theta_m \cdot \Delta\tau$ in seconds,
/// `ORIGIN-0` `R-387`) across the feature dimension of `[B, S, D]`. `dt_secs == 0.0` is the exact
/// identity; distinct horizons/frame rates share one continuous phase-rotation operator.
pub fn apply_physical_time_rope(x: Tensor<3>, dt_secs: f32) -> Tensor<3> {
    let dt = if dt_secs.is_finite() {
        dt_secs.clamp(0.0, 1.0e4)
    } else {
        0.0
    };
    if dt <= 1.0e-7 {
        return x;
    }
    let [b, s, d] = x.dims();
    let half = d / 2;
    if half == 0 {
        return x;
    }
    let device = x.device();
    let dtype = x.dtype();
    let mut cos_v = Vec::with_capacity(half);
    let mut sin_v = Vec::with_capacity(half);
    for m in 0..half {
        let theta = 1.0f32 / 10_000.0f32.powf((2 * m) as f32 / d.max(1) as f32);
        let angle = dt * theta;
        cos_v.push(angle.cos());
        sin_v.push(angle.sin());
    }
    let cos_t = Tensor::<3>::from_data(TensorData::new(cos_v, [1, 1, half]), &device).cast(dtype);
    let sin_t = Tensor::<3>::from_data(TensorData::new(sin_v, [1, 1, half]), &device).cast(dtype);
    let x1 = x.clone().slice([0..b, 0..s, 0..half]);
    let x2 = x.clone().slice([0..b, 0..s, half..(half * 2)]);
    let y1 = x1.clone() * cos_t.clone() - x2.clone() * sin_t.clone();
    let y2 = x2 * cos_t + x1 * sin_t;
    if half * 2 == d {
        Tensor::cat(vec![y1, y2], 2)
    } else {
        let tail = x.slice([0..b, 0..s, (half * 2)..d]);
        Tensor::cat(vec![y1, y2, tail], 2)
    }
}

/// Computes orthogonal `epistemic_ignorance` in `[0, 2]` from Modern-Hopfield `CSLS` top-1
/// similarity and fast prediction-error EMA (`M146-4`, `R-329`/`R-366`).
#[inline]
pub fn compute_epistemic_ignorance(csls_top1_sim: f32, error_ema: f32) -> f32 {
    let sim_gap = (1.0 - csls_top1_sim.clamp(-1.0, 1.0)) * 0.5;
    let err = error_ema.clamp(0.0, 2.0);
    (0.65 * sim_gap + 0.35 * err).clamp(0.0, 2.0)
}

/// Errors raised during `neuroaxis-workspace` tensor execution, checkpointing, or training.
#[derive(Debug, Error)]
pub enum WorkspaceError {
    #[error("tensor data read error: {0}")]
    TensorRead(String),
    #[error("invalid training configuration: {0}")]
    InvalidConfig(String),
    #[error("checkpoint store error: {0}")]
    Store(String),
    #[error("memory error: {0}")]
    Memory(#[from] neuroaxis_memory::MemoryError),
}

/// Normalizes each row of a `[batch, dim]` matrix to unit L2 norm.
pub fn l2_normalize_rows(x: Tensor<2>, dim: usize) -> Tensor<2> {
    let norm = x
        .clone()
        .square()
        .sum_dim(1)
        .clamp_min(1e-8)
        .sqrt()
        .repeat_dim(1, dim);
    x / norm
}

/// Computes asymmetric quasimetric cost-to-go $d(u \to v) = \|\mathrm{ReLU}(f_v - f_u)\|_2$
/// (`Intrinsic-Energy JEPA` `2602.12245`) from progression coordinates `[B, PROGRESS_DIM]`.
pub fn quasimetric_from_coords(fu: Tensor<2>, fv: Tensor<2>) -> Tensor<1> {
    let [b, _] = fu.dims();
    activation::relu(fv - fu)
        .square()
        .sum_dim(1)
        .add_scalar(1e-8)
        .sqrt()
        .reshape([b])
}

/// Zero-stall CPU mirror of [`WorkspaceModel`]'s trained asymmetric `progress_head` linear layer
/// for sub-millisecond directed cost-to-go evaluation during hierarchical $H > 1$ planning (`M25a`).
#[derive(Debug, Clone)]
pub struct HostProgressHeadCache {
    in_dim: usize,
    out_dim: usize,
    weight_row_major: Vec<f32>,
    bias: Vec<f32>,
}

impl HostProgressHeadCache {
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Projects a single `dim`-dimensional latent state into `PROGRESS_DIM` progression coordinates,
    /// matching [`WorkspaceModel::project_progress_coords`] within `< 1e-4`.
    pub fn project(&self, latent: &[f32]) -> Vec<f32> {
        let mut norm_sq = 0.0f32;
        for &v in latent.iter().take(self.in_dim) {
            if v.is_finite() {
                norm_sq += v * v;
            }
        }
        let inv_norm = 1.0 / (norm_sq + 1e-8).sqrt();
        let mut out = vec![0.0f32; self.out_dim];
        for (j, dst) in out.iter_mut().enumerate() {
            let row_start = j * self.in_dim;
            let mut acc = self.bias.get(j).copied().unwrap_or(0.0);
            for i in 0..self.in_dim {
                let x = latent
                    .get(i)
                    .copied()
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0)
                    * inv_norm;
                acc += x * self.weight_row_major[row_start + i];
            }
            *dst = if acc.is_finite() { acc } else { 0.0 };
        }
        out
    }

    /// Computes asymmetric quasimetric cost-to-go $d(u \to v) = \|\mathrm{ReLU}(f_v - f_u)\|_2$
    /// from pre-projected host coordinates.
    pub fn quasimetric_from_host_coords(fu: &[f32], fv: &[f32]) -> f32 {
        let sum_sq: f32 = fu
            .iter()
            .zip(fv.iter())
            .map(|(&a, &b)| {
                let diff = (b - a).max(0.0);
                diff * diff
            })
            .sum();
        (sum_sq + 1e-8).sqrt()
    }

    /// Computes asymmetric quasimetric cost-to-go $d(u \to v)$ directly from two latent vectors.
    pub fn quasimetric_distance(&self, u: &[f32], v: &[f32]) -> f32 {
        let fu = self.project(u);
        let fv = self.project(v);
        Self::quasimetric_from_host_coords(&fu, &fv)
    }
}

/// Architectural capacity profile for [`WorkspaceModel`] (`M55`).
///
/// - `Compact`: `8` slots, `attn_dim = 128`, `4` heads (`4.7M` params @ `512d`, 100% compatible
///   with existing Core v2 `workspace_jepa_512d.bpk` checkpoints and CPU/edge runs).
/// - `CoreV3`: `16` slots, `attn_dim = 512`, `8` heads, `Prelude -> Shared Recurrent Core × T
///   (with input re-injection) -> Coda` (`3` shared pre-norm Transformer blocks, `~14.45M` params
///   @ `512d`, delivering `~40–56M`-equivalent test-time compute at `T = 4..6`, `R-089`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WorkspaceProfile {
    #[default]
    Compact,
    CoreV3,
}

/// Configuration for the recurrent multi-slot Global Workspace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceConfig {
    pub num_slots: usize,
    pub dim: usize,
    pub memory_decay: f32,
    #[serde(default)]
    pub profile: WorkspaceProfile,
}

impl Default for WorkspaceConfig {
    fn default() -> Self {
        Self {
            num_slots: 8,
            dim: 64,
            memory_decay: 0.05,
            profile: WorkspaceProfile::Compact,
        }
    }
}

impl WorkspaceConfig {
    /// Standard Core v2 / Compact profile (`8` slots, `4.7M` @ `512d`).
    pub fn compact(dim: usize) -> Self {
        Self {
            num_slots: 8,
            dim,
            memory_decay: 0.05,
            profile: WorkspaceProfile::Compact,
        }
    }

    /// Milestone 55 `JEPA-2 Core v3` recurrent-depth profile (`16` slots, `~14.45M` @ `512d`).
    pub fn core_v3(dim: usize) -> Self {
        Self {
            num_slots: 16,
            dim,
            memory_decay: 0.05,
            profile: WorkspaceProfile::CoreV3,
        }
    }
}

/// One pre-norm Multi-Head Self-Attention + GELU FFN Transformer block operating over the
/// `K = 16` working-memory slots inside [`CoreV3RecurrentCore`] (`M55`, `R-089`).
#[derive(Module, Debug)]
pub struct RecurrentSlotBlock {
    norm1: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    norm2: LayerNorm,
    ffn_up: Linear,
    ffn_down: Linear,
    num_heads: usize,
    dim: usize,
}

impl RecurrentSlotBlock {
    pub fn new(dim: usize, num_heads: usize, device: &Device) -> Self {
        let heads = num_heads.max(1);
        let ffn_dim = (dim * 4).max(64);
        Self {
            norm1: LayerNormConfig::new(dim).init(device),
            q_proj: LinearConfig::new(dim, dim).init(device),
            k_proj: LinearConfig::new(dim, dim).init(device),
            v_proj: LinearConfig::new(dim, dim).init(device),
            o_proj: LinearConfig::new(dim, dim).init(device),
            norm2: LayerNormConfig::new(dim).init(device),
            ffn_up: LinearConfig::new(dim, ffn_dim).init(device),
            ffn_down: LinearConfig::new(ffn_dim, dim).init(device),
            num_heads: heads,
            dim,
        }
    }

    /// Runs one pre-norm slot self-attention + FFN residual step on `[B, K, D]`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, k, d] = x.dims();
        let h_cnt = self.num_heads.max(1).min(d);
        let h_dim = (d / h_cnt).max(1);
        let eff_d = h_cnt * h_dim;

        let x_n1 = self.norm1.forward(x.clone().reshape([b * k, d]));
        let q = self
            .q_proj
            .forward(x_n1.clone())
            .slice([0..(b * k), 0..eff_d])
            .reshape([b, k, h_cnt, h_dim])
            .swap_dims(1, 2);
        let k_t = self
            .k_proj
            .forward(x_n1.clone())
            .slice([0..(b * k), 0..eff_d])
            .reshape([b, k, h_cnt, h_dim])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(x_n1)
            .slice([0..(b * k), 0..eff_d])
            .reshape([b, k, h_cnt, h_dim])
            .swap_dims(1, 2);

        let scores = q
            .matmul(k_t.swap_dims(2, 3))
            .div_scalar((h_dim as f32).sqrt());
        let attn = activation::softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b * k, eff_d]);
        let ctx_full = if eff_d == d {
            ctx
        } else {
            let pad = Tensor::<2>::zeros([b * k, d - eff_d], &x.device());
            Tensor::cat(vec![ctx, pad], 1)
        };
        let attn_out = self.o_proj.forward(ctx_full).reshape([b, k, d]);
        let after_attn = x + attn_out.mul_scalar(0.15);

        let x_n2 = self.norm2.forward(after_attn.clone().reshape([b * k, d]));
        let ffn_h = activation::gelu(self.ffn_up.forward(x_n2));
        let ffn_out = self.ffn_down.forward(ffn_h).reshape([b, k, d]);
        after_attn + ffn_out.mul_scalar(0.15)
    }
}

/// Shared recurrent-depth Transformer core (`Prelude -> Core × T (input re-injection) -> Coda`)
/// modeled after Geiping et al. `Huginn` (`M55`, `R-089`).
#[derive(Module, Debug)]
pub struct CoreV3RecurrentCore {
    inject_proj: Linear,
    inject_norm: LayerNorm,
    blocks: Vec<RecurrentSlotBlock>,
    coda_norm: LayerNorm,
    dim: usize,
}

impl CoreV3RecurrentCore {
    pub fn new(dim: usize, num_heads: usize, num_blocks: usize, device: &Device) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks.max(1));
        for _ in 0..num_blocks.max(1) {
            blocks.push(RecurrentSlotBlock::new(dim, num_heads, device));
        }
        Self {
            inject_proj: LinearConfig::new(dim * 2, dim).init(device),
            inject_norm: LayerNormConfig::new(dim).init(device),
            blocks,
            coda_norm: LayerNormConfig::new(dim).init(device),
            dim,
        }
    }

    /// Executes one recurrent thinking iteration with identity-anchored `prelude_slots`
    /// input re-injection (`R-089`), preserving slot diversity across deep thinking loops.
    pub fn forward_one_step(&self, state: Tensor<3>, prelude_slots: &Tensor<3>) -> Tensor<3> {
        let [b, k, d] = state.dims();
        let cat = Tensor::cat(vec![state.clone(), prelude_slots.clone()], 2);
        let inj = self
            .inject_proj
            .forward(cat.reshape([b * k, d * 2]))
            .reshape([b, k, d]);
        let mixed = state.mul_scalar(0.65)
            + prelude_slots.clone().mul_scalar(0.35)
            + inj.mul_scalar(0.15);
        let mut h = self
            .inject_norm
            .forward(mixed.reshape([b * k, d]))
            .reshape([b, k, d]);
        for blk in &self.blocks {
            h = blk.forward(h);
        }
        h
    }

    /// Applies smooth residual Coda normalization anchored around `prelude_slots`.
    pub fn apply_coda_norm(&self, state: Tensor<3>, prelude_slots: &Tensor<3>) -> Tensor<3> {
        let [b, k, d] = state.dims();
        let refined = prelude_slots.clone() + (state - prelude_slots.clone()).mul_scalar(0.5);
        self.coda_norm
            .forward(refined.reshape([b * k, d]))
            .reshape([b, k, d])
    }

    /// Runs `think_steps` (`T in 1..=12`) recurrent iterations with input re-injection and
    /// optional truncated BPTT (`truncate_grad_last_k > 0` detaches earlier iterations).
    pub fn forward_recurrent(
        &self,
        prelude_slots: Tensor<3>,
        think_steps: usize,
        truncate_grad_last_k: usize,
    ) -> Tensor<3> {
        let t_steps = think_steps.clamp(1, 12);
        let mut h = prelude_slots.clone();
        for step in 0..t_steps {
            if truncate_grad_last_k > 0 && step + truncate_grad_last_k < t_steps {
                h = h.detach();
            }
            h = self.forward_one_step(h, &prelude_slots);
        }
        self.apply_coda_norm(h, &prelude_slots)
    }
}

/// Outputs emitted by one batched step of [`WorkspaceModel::forward_step_batched_entities`].
pub struct WorkspaceStepOutput {
    pub next_slots: Tensor<3>,
    pub pred_next_slots: Tensor<3>,
    pub pred_next: Tensor<2>,
    pub pred_raw: Tensor<2>,
    pub pred_branches: Tensor<3>,
    pub pred_branches_raw: Tensor<3>,
    /// Per-branch per-slot residual next-state predictions `[B, NB, K_slots, D]` (`M146-4`).
    pub pred_branch_slots: Tensor<4>,
    /// Discrete fork regime prior $\pi_\theta(k_t \mid \tilde{S}_t^{\text{exog}})$ `[B, NB]` (`R-392`).
    pub branch_pi: Tensor<2>,
    /// Orthogonal aleatoric uncertainty (`H(pi_theta)/ln(K) + pi_theta-weighted branch spread`, `[B]`).
    pub aleatoric_spread: Tensor<1>,
    pub epistemic_dispersion: Tensor<1>,
    pub context_state: Tensor<2>,
    pub context_raw: Tensor<2>,
    pub progress_coords: Tensor<2>,
}

/// Core v3 multi-timescale Global Workspace with:
/// - Controllable `0..k/2` Afterstate `action_cond` + Exogenous `k/2..k` Chance partition (`R-389`),
/// - Continuous physical-time RoPE ($\theta_m \Delta\tau$, `R-387`; legacy additive `dt_proj` deleted),
/// - 1-NFE encoder-free Mixture-Engression Chance Coda $z_t = (k_t \in \{0..3\}, \xi_t \in \mathbb{R}^{16})$
///   (`~0.20M` params, `0` inverse encoder $q_\phi$, `R-388`/`R-390`/`R-392`),
/// - Asymmetric quasimetric progression head & persistent slow context readout head.
#[derive(Module, Debug)]
pub struct WorkspaceModel {
    slot_embed: Embedding,
    entity_pos_embed: Embedding,
    cross_q: Linear,
    cross_k: Linear,
    cross_v: Linear,
    self_q: Linear,
    self_k: Linear,
    self_v: Linear,
    self_out: Linear,
    self_norm: LayerNorm,
    slot_pred_proj: Linear,
    pub(crate) action_proj: Linear,
    gate_proj: Linear,
    cand_proj: Linear,
    slot_norm: LayerNorm,
    /// Discrete fork regime prior $\pi_\theta(k_t \mid \tilde{S}_t^{\text{exog}})$ (`R-392`).
    prior_head_h: Linear,
    prior_head_out: Linear,
    /// Discrete mode embedding `k_t` + rank-16 FiLM continuous noise $\xi_t$ (`R-390`).
    branch_embed: Embedding,
    noise_film: Linear,
    /// Shared per-slot residual transition MLP (`[B, NB, K_slots, D]`).
    slot_delta_in: Linear,
    slot_delta_out: Linear,
    context_hidden: Linear,
    context_out: Linear,
    pub(crate) progress_head: Linear,
    core_v3: Option<CoreV3RecurrentCore>,
    num_slots: usize,
    dim: usize,
    num_branches: usize,
    action_dim: usize,
    attn_dim: usize,
    num_heads: usize,
    progress_dim: usize,
    max_entities: usize,
    #[module(skip)]
    profile: WorkspaceProfile,
}

impl WorkspaceModel {
    /// Initializes a fresh workspace model on `device` (`Compact` Core v2 or `CoreV3` M55).
    pub fn new(config: &WorkspaceConfig, device: &Device) -> Self {
        let is_v3 = config.profile == WorkspaceProfile::CoreV3;
        let num_slots = if is_v3 {
            config.num_slots.max(16)
        } else {
            config.num_slots.max(1)
        };
        let max_entities = if is_v3 {
            MAX_CORE_V3_ENTITIES
        } else {
            MAX_SENSORY_ENTITIES.max(1)
        };
        let in_dim = config.dim * 4;
        let num_branches = NUM_FUTURE_BRANCHES.max(1);
        let action_dim = ACTION_COND_DIM.max(1);
        let progress_dim = PROGRESS_DIM.max(1);
        let num_heads = if is_v3 { 8usize } else { 4usize };
        let attn_dim = if is_v3 {
            ((config.dim / num_heads).max(1)) * num_heads
        } else {
            (((config.dim / 4).clamp(16, 128) / num_heads) * num_heads).max(num_heads)
        };
        let core_v3 = if is_v3 {
            Some(CoreV3RecurrentCore::new(config.dim, num_heads, 2, device))
        } else {
            None
        };
        Self {
            slot_embed: EmbeddingConfig::new(num_slots, config.dim).init(device),
            entity_pos_embed: EmbeddingConfig::new(max_entities, config.dim).init(device),
            cross_q: LinearConfig::new(config.dim, attn_dim).init(device),
            cross_k: LinearConfig::new(config.dim, attn_dim).init(device),
            cross_v: LinearConfig::new(config.dim, config.dim).init(device),
            self_q: LinearConfig::new(config.dim, attn_dim).init(device),
            self_k: LinearConfig::new(config.dim, attn_dim).init(device),
            self_v: LinearConfig::new(config.dim, attn_dim).init(device),
            self_out: LinearConfig::new(attn_dim, config.dim).init(device),
            self_norm: LayerNormConfig::new(config.dim).init(device),
            slot_pred_proj: LinearConfig::new(config.dim, config.dim).init(device),
            action_proj: LinearConfig::new(action_dim, config.dim)
                .with_bias(false)
                .init(device),
            gate_proj: LinearConfig::new(in_dim, config.dim).init(device),
            cand_proj: LinearConfig::new(in_dim, config.dim).init(device),
            slot_norm: LayerNormConfig::new(config.dim).init(device),
            prior_head_h: LinearConfig::new(config.dim, CHANCE_HIDDEN_DIM).init(device),
            prior_head_out: LinearConfig::new(CHANCE_HIDDEN_DIM, num_branches).init(device),
            branch_embed: EmbeddingConfig::new(num_branches, CHANCE_HIDDEN_DIM).init(device),
            noise_film: LinearConfig::new(CHANCE_NOISE_DIM, CHANCE_HIDDEN_DIM * 2).init(device),
            slot_delta_in: LinearConfig::new(config.dim, CHANCE_HIDDEN_DIM).init(device),
            slot_delta_out: LinearConfig::new(CHANCE_HIDDEN_DIM, config.dim).init(device),
            context_hidden: LinearConfig::new(config.dim, config.dim).init(device),
            context_out: LinearConfig::new(config.dim, config.dim).init(device),
            progress_head: LinearConfig::new(config.dim, progress_dim).init(device),
            core_v3,
            num_slots,
            dim: config.dim,
            num_branches,
            action_dim,
            attn_dim,
            num_heads,
            progress_dim,
            max_entities,
            profile: config.profile,
        }
    }

    /// Total trainable parameter count across all active layers (`~4.7M` Compact, `~14.45M` CoreV3 @ `512d`).
    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    /// Active architectural capacity profile (`Compact` vs `CoreV3`).
    pub fn profile(&self) -> WorkspaceProfile {
        self.profile
    }

    /// Maximum ordered entity tokens accepted per step (`8` Compact, `16` CoreV3).
    pub fn max_entities(&self) -> usize {
        self.max_entities
    }

    /// Embedding dimension per slot.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of parallel working-memory slots.
    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    /// Number of parallel latent future branches predicted per epoch.
    pub fn num_branches(&self) -> usize {
        self.num_branches
    }

    /// Optional action/skill conditioning input width (`ACTION_COND_DIM`).
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Asymmetric progression coordinate width (`PROGRESS_DIM`).
    pub fn progress_dim(&self) -> usize {
        self.progress_dim
    }

    /// Projects `[B, dim]` latent states into `[B, PROGRESS_DIM]` asymmetric progression coordinates.
    pub fn progress_coords(&self, state: Tensor<2>) -> Tensor<2> {
        self.progress_head.forward(state)
    }

    /// Computes L2-normalized mean readout of the controllable / fast slot partition (`0..k/2`,
    /// `M59` causal-geometric slot factorization — zero checkpoint schema change).
    pub fn controllable_slot_summary(slots: &Tensor<3>) -> Tensor<2> {
        let [b, k, d] = slots.dims();
        let ctrl_end = (k / 2).max(1).min(k);
        let pooled = slots
            .clone()
            .slice([0..b, 0..ctrl_end, 0..d])
            .mean_dim(1)
            .reshape([b, d]);
        l2_normalize_rows(pooled, d)
    }

    /// Computes L2-normalized mean readout of the exogenous / slow context slot partition
    /// (`k/2..k`, `M59` causal-geometric slot factorization — preserves external cues such as
    /// traffic lights, speech, and hazards).
    pub fn exogenous_slot_summary(slots: &Tensor<3>) -> Tensor<2> {
        let [b, k, d] = slots.dims();
        let exo_start = (k / 2).min(k.saturating_sub(1));
        let pooled = slots
            .clone()
            .slice([0..b, exo_start..k, 0..d])
            .mean_dim(1)
            .reshape([b, d]);
        l2_normalize_rows(pooled, d)
    }

    /// Computes asymmetric quasimetric cost-to-go $d(u \to v) = \|\mathrm{ReLU}(f(v) - f(u))\|_2$.
    pub fn quasimetric_distance(&self, u: Tensor<2>, v: Tensor<2>) -> Tensor<1> {
        quasimetric_from_coords(self.progress_coords(u), self.progress_coords(v))
    }

    /// Extracts the trained `progress_head` linear weights once onto CPU for zero-stall
    /// asymmetric quasimetric planning (`M25a`).
    pub fn host_progress_cache(&self) -> Result<HostProgressHeadCache, WorkspaceError> {
        let in_dim = self.dim;
        let out_dim = self.progress_dim.max(1);
        let dev = self.progress_head.weight.val().device();
        let w_flat = self.progress_head.weight.val().reshape([in_dim * out_dim]);
        let b_flat = self
            .progress_head
            .bias
            .as_ref()
            .map(|p| p.val().reshape([out_dim]))
            .unwrap_or_else(|| Tensor::<1>::zeros([out_dim], &dev));
        let packed = Tensor::cat(vec![w_flat, b_flat], 0);
        let vals = packed
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(format!("{e:?}")))?;
        if vals.len() < in_dim * out_dim + out_dim {
            return Err(WorkspaceError::TensorRead(
                "truncated progress_head weight readback".to_string(),
            ));
        }
        // Transpose Burn's [in_dim, out_dim] into row-major [out_dim, in_dim] for fast dot products.
        let mut weight_row_major = vec![0.0f32; out_dim * in_dim];
        for i in 0..in_dim {
            for j in 0..out_dim {
                weight_row_major[j * in_dim + i] = vals[i * out_dim + j];
            }
        }
        let bias = vals[in_dim * out_dim..in_dim * out_dim + out_dim].to_vec();
        Ok(HostProgressHeadCache {
            in_dim,
            out_dim,
            weight_row_major,
            bias,
        })
    }

    /// Evaluates the 1-NFE encoder-free Mixture-Engression Chance Coda (`M146-4`, `R-388`–`R-393`).
    /// Returns `(pred_next, pred_raw, pred_branches, pred_branches_raw, pred_branch_slots, branch_pi, aleatoric_spread, epistemic_dispersion)`.
    #[allow(clippy::type_complexity)]
    pub fn predict_mixture_chance(
        &self,
        slots: &Tensor<3>,
        dt_secs: f32,
        noise_opt: Option<&Tensor<3>>,
    ) -> (
        Tensor<2>,
        Tensor<2>,
        Tensor<3>,
        Tensor<3>,
        Tensor<4>,
        Tensor<2>,
        Tensor<1>,
        Tensor<1>,
    ) {
        let [b, k_slots, d] = slots.dims();
        let nb = self.num_branches.max(1);
        let h = CHANCE_HIDDEN_DIM;
        let device = slots.device();

        let exo_sum = Self::exogenous_slot_summary(slots);
        let p_hid = activation::gelu(self.prior_head_h.forward(exo_sum));
        let branch_pi = activation::softmax(self.prior_head_out.forward(p_hid), 1);

        let slots_t = apply_physical_time_rope(slots.clone(), dt_secs);
        let h_base = self
            .slot_delta_in
            .forward(slots_t.reshape([b * k_slots, d]))
            .reshape([b, 1, k_slots, h]);

        let b_ids = Tensor::<1, Int>::arange(0..(nb as i64), &device).unsqueeze_dim::<2>(0);
        let b_emb = self.branch_embed.forward(b_ids).reshape([1, nb, 1, h]);

        let xi = match noise_opt {
            Some(n) => n.clone(),
            None => Tensor::<3>::zeros([b, nb, CHANCE_NOISE_DIM], &device),
        };
        let film = self
            .noise_film
            .forward(xi.reshape([b * nb, CHANCE_NOISE_DIM]))
            .reshape([b, nb, 2 * h]);
        let gamma = activation::tanh(film.clone().slice([0..b, 0..nb, 0..h]))
            .mul_scalar(0.5)
            .reshape([b, nb, 1, h]);
        let beta = activation::tanh(film.slice([0..b, 0..nb, h..(2 * h)]))
            .mul_scalar(0.5)
            .reshape([b, nb, 1, h]);

        let h_mod = activation::gelu((h_base + b_emb) * gamma.add_scalar(1.0) + beta);
        let delta = self
            .slot_delta_out
            .forward(h_mod.reshape([b * nb * k_slots, h]))
            .reshape([b, nb, k_slots, d]);
        let pred_branch_slots_raw = slots.clone().unsqueeze_dim::<4>(1) + delta.mul_scalar(0.5);
        let pred_branch_slots = l2_normalize_rows(
            pred_branch_slots_raw.clone().reshape([b * nb * k_slots, d]),
            d,
        )
        .reshape([b, nb, k_slots, d]);

        let pred_branches_raw = pred_branch_slots_raw.mean_dim(2).reshape([b, nb, d]);
        let pred_branches = l2_normalize_rows(
            pred_branch_slots
                .clone()
                .mean_dim(2)
                .reshape([b * nb, d]),
            d,
        )
        .reshape([b, nb, d]);

        let pi_w = branch_pi.clone().unsqueeze_dim::<3>(2);
        let pred_raw = (pred_branches_raw.clone() * pi_w.clone())
            .sum_dim(1)
            .reshape([b, d]);
        let pred_next = l2_normalize_rows(
            (pred_branches.clone() * pi_w).sum_dim(1).reshape([b, d]),
            d,
        );

        let aleatoric_spread = if nb > 1 {
            let log_pi = branch_pi.clone().clamp_min(1e-7).log();
            let entropy = (branch_pi.clone() * log_pi)
                .sum_dim(1)
                .reshape([b])
                .mul_scalar(-1.0 / (nb as f32).ln().max(1e-6));
            let gram = pred_branches
                .clone()
                .matmul(pred_branches.clone().swap_dims(1, 2));
            let pi_outer = branch_pi
                .clone()
                .unsqueeze_dim::<3>(2)
                .matmul(branch_pi.clone().unsqueeze_dim::<3>(1));
            let eye_b = Tensor::<2>::eye(nb, &device).unsqueeze_dim::<3>(0);
            let off_mask = eye_b.mul_scalar(-1.0).add_scalar(1.0);
            let pi_dist = (pi_outer * gram.mul_scalar(-1.0).add_scalar(1.0) * off_mask)
                .sum_dims(&[1, 2])
                .reshape([b]);
            (entropy * 0.55 + pi_dist * 0.45).clamp(0.0, 1.0)
        } else {
            Tensor::<1>::zeros([b], &device)
        };
        let epistemic_dispersion = aleatoric_spread.clone();

        (
            pred_next,
            pred_raw,
            pred_branches,
            pred_branches_raw,
            pred_branch_slots,
            branch_pi,
            aleatoric_spread,
            epistemic_dispersion,
        )
    }

    /// Evaluates `M` arbitrary `(branch_idx, noise)` chance particles in **one batched matmul**
    /// (`[B, M, K_slots, D]`) for exact Variogram Energy Score (`M146-4`) and batched CVaR CEM (`M144`).
    pub fn sample_chance_particles(
        &self,
        slots: &Tensor<3>,
        dt_secs: f32,
        branch_idxs: &Tensor<2, Int>,
        noises: &Tensor<3>,
    ) -> Tensor<4> {
        let [b, k_slots, d] = slots.dims();
        let [_bn, m, _nd] = noises.dims();
        let h = CHANCE_HIDDEN_DIM;

        let slots_t = apply_physical_time_rope(slots.clone(), dt_secs);
        let h_base = self
            .slot_delta_in
            .forward(slots_t.reshape([b * k_slots, d]))
            .reshape([b, 1, k_slots, h]);
        let b_emb = self
            .branch_embed
            .forward(branch_idxs.clone())
            .reshape([b, m, 1, h]);
        let film = self
            .noise_film
            .forward(noises.clone().reshape([b * m, CHANCE_NOISE_DIM]))
            .reshape([b, m, 2 * h]);
        let gamma = activation::tanh(film.clone().slice([0..b, 0..m, 0..h]))
            .mul_scalar(0.5)
            .reshape([b, m, 1, h]);
        let beta = activation::tanh(film.slice([0..b, 0..m, h..(2 * h)]))
            .mul_scalar(0.5)
            .reshape([b, m, 1, h]);

        let h_mod = activation::gelu((h_base + b_emb) * gamma.add_scalar(1.0) + beta);
        let delta = self
            .slot_delta_out
            .forward(h_mod.reshape([b * m * k_slots, h]))
            .reshape([b, m, k_slots, d]);
        let raw = slots.clone().unsqueeze_dim::<4>(1) + delta.mul_scalar(0.5);
        l2_normalize_rows(raw.reshape([b * m * k_slots, d]), d).reshape([b, m, k_slots, d])
    }

    /// Predicts $K$-branch future latents and aleatoric/epistemic spread at continuous physical horizon `dt_secs`.
    pub fn predict_branches_at_horizon(
        &self,
        slots: &Tensor<3>,
        dt_secs: Option<f32>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<3>, Tensor<3>, Tensor<1>) {
        let (pn, pr, pb, pbr, _pbs, _pi, _alea, disp) =
            self.predict_mixture_chance(slots, dt_secs.unwrap_or(1.0), None);
        (pn, pr, pb, pbr, disp)
    }

    /// Advances a batch of Global Workspaces with ordered/role-tagged sensory entities
    /// `[B, M <= max_entities, D]`, running `think_steps = 1` (standard single-pass step).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_batched_entities(
        &self,
        slots: Tensor<3>,
        sensory_entities: Tensor<3>,
        entity_mask: Option<Tensor<2>>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
        dt_secs: Option<f32>,
        slot_keep_bias_delta: Option<Tensor<3>>,
    ) -> WorkspaceStepOutput {
        self.forward_step_batched_entities_with_think_steps(
            slots,
            sensory_entities,
            entity_mask,
            memory,
            action_cond,
            dt_secs,
            slot_keep_bias_delta,
            1,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prelude(
        &self,
        slots: Tensor<3>,
        sensory_entities: Tensor<3>,
        entity_mask: Option<Tensor<2>>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
        slot_keep_bias_delta: Option<Tensor<3>>,
    ) -> Tensor<3> {
        let [b, k, d] = slots.dims();
        let [_, m_raw, _] = sensory_entities.dims();
        let m = m_raw.clamp(1, self.max_entities.max(1));
        let sensory_entities = if m_raw > m {
            sensory_entities.slice([0..b, 0..m, 0..d])
        } else {
            sensory_entities
        };
        let device = slots.device();

        let mut bias_vals = Vec::with_capacity(k);
        if k <= 1 {
            bias_vals.push(0.0f32);
        } else {
            for idx in 0..k {
                let frac = idx as f32 / ((k - 1) as f32);
                bias_vals.push(-0.4 + 2.4 * frac);
            }
        }
        let keep_bias = Tensor::<3>::from_data(TensorData::new(bias_vals, [1, k, 1]), &device);
        let effective_keep_bias = match slot_keep_bias_delta {
            Some(delta) => keep_bias + delta,
            None => keep_bias,
        };

        let slot_ids = Tensor::<1, Int>::arange(0..(k as i64), &device).unsqueeze_dim::<2>(0);
        let slot_emb = self.slot_embed.forward(slot_ids).repeat_dim(0, b); // [B, K, D]

        // Exact-zero entity presence gate keeps `Idle` (`[B, 1, D] == 0`) strictly bias-free.
        let ent_sq = sensory_entities.clone().square().sum_dim(2); // [B, M, 1]
        let mut ent_active = ent_sq.mul_scalar(1e4).clamp(0.0, 1.0);
        if let Some(mask) = entity_mask {
            let mask_clamped = mask
                .slice([0..b, 0..m])
                .unsqueeze_dim::<3>(2)
                .clamp(0.0, 1.0);
            ent_active = ent_active * mask_clamped;
        }
        let any_active = ent_active
            .clone()
            .max_dim(1)
            .reshape([b, 1, 1])
            .clamp(0.0, 1.0);

        let pos_ids = Tensor::<1, Int>::arange(0..(m as i64), &device).unsqueeze_dim::<2>(0);
        let pos_unit = l2_normalize_rows(
            self.entity_pos_embed.forward(pos_ids).reshape([m, d]),
            d,
        )
        .reshape([1, m, d])
        .repeat_dim(0, b); // [B, M, D], unit L2 norm
        let pos_elem = pos_unit.clone().mul_scalar((d as f32).sqrt()); // unit RMS per coordinate
        let role_bound = sensory_entities.clone() * (pos_elem.mul_scalar(0.75).add_scalar(1.0));
        let tagged_ent = (role_bound.clone() + pos_unit.mul_scalar(0.25)) * ent_active.clone();
        let v_proj = activation::gelu(
            self.cross_v
                .forward(tagged_ent.clone().reshape([b * m, d]))
                .reshape([b, m, d]),
        );
        let v_ent = (role_bound + v_proj.mul_scalar(0.6)) * ent_active.clone();

        let slot_sensory_raw = if m == 1 {
            v_ent.repeat_dim(1, k) * any_active
        } else {
            let q_in = (slots.clone() + slot_emb.clone()).reshape([b * k, d]);
            let q = self.cross_q.forward(q_in).reshape([b, k, self.attn_dim]);
            let k_ent = self
                .cross_k
                .forward(tagged_ent.reshape([b * m, d]))
                .reshape([b, m, self.attn_dim]);
            let scores = q
                .matmul(k_ent.swap_dims(1, 2))
                .div_scalar((self.attn_dim as f32).sqrt()); // [B, K, M]
            let mask_bias = ent_active
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .swap_dims(1, 2)
                .mul_scalar(-1e4); // [B, 1, M]
            let attn = activation::softmax(scores + mask_bias, 2);
            attn.matmul(v_ent) * any_active
        };

        // Strictly isolate `action_cond` to Controllable Afterstate slots `0..ctrl_end` (`R-389`).
        let slot_sensory = match action_cond {
            Some(act) => {
                let act_emb = self.action_proj.forward(act).unsqueeze_dim::<3>(1);
                let ctrl_end = (k / 2).max(1).min(k);
                let mut mask_v = vec![0.0f32; k];
                for m in mask_v.iter_mut().take(ctrl_end) {
                    *m = 1.0;
                }
                let ctrl_mask =
                    Tensor::<3>::from_data(TensorData::new(mask_v, [1, k, 1]), &device);
                slot_sensory_raw + act_emb * ctrl_mask
            }
            None => slot_sensory_raw,
        };
        let memory_rep = memory.unsqueeze_dim::<3>(1).repeat_dim(1, k);
        let joined = Tensor::cat(vec![slots.clone(), slot_sensory, memory_rep, slot_emb], 2);
        let joined_flat = joined.reshape([b * k, d * 4]);

        let gate_logits = self.gate_proj.forward(joined_flat.clone()).reshape([b, k, d]);
        let cand_logits = self.cand_proj.forward(joined_flat).reshape([b, k, d]);

        let gate = activation::sigmoid(gate_logits + effective_keep_bias);
        let candidate = activation::tanh(cand_logits);
        let keep_weight = gate.clone().mul_scalar(-1.0).add_scalar(1.0);
        let blended = (gate * slots + keep_weight * candidate).reshape([b * k, d]);
        let post_gate_slots = self.slot_norm.forward(blended).reshape([b, k, d]);

        // Residual K x K Multi-Head Self-Attention binding entities/roles across slots.
        let flat_pg = post_gate_slots.clone().reshape([b * k, d]);
        let h_cnt = self.num_heads.max(1);
        let h_dim = (self.attn_dim / h_cnt).max(1);
        let sq = self
            .self_q
            .forward(flat_pg.clone())
            .reshape([b, k, h_cnt, h_dim])
            .swap_dims(1, 2);
        let sk = self
            .self_k
            .forward(flat_pg.clone())
            .reshape([b, k, h_cnt, h_dim])
            .swap_dims(1, 2);
        let sv = self
            .self_v
            .forward(flat_pg)
            .reshape([b, k, h_cnt, h_dim])
            .swap_dims(1, 2);
        let s_scores = sq
            .matmul(sk.swap_dims(2, 3))
            .div_scalar((h_dim as f32).sqrt()); // [B, H, K, K]
        let s_attn = activation::softmax(s_scores, 3);
        let s_ctx = s_attn
            .matmul(sv)
            .swap_dims(1, 2)
            .reshape([b * k, self.attn_dim]);
        let s_delta = self.self_out.forward(s_ctx).reshape([b, k, d]);
        self.self_norm
            .forward((post_gate_slots + s_delta.mul_scalar(0.35)).reshape([b * k, d]))
            .reshape([b, k, d])
    }

    fn run_coda(&self, next_slots: Tensor<3>, dt_secs: f32) -> WorkspaceStepOutput {
        let [b, k, d] = next_slots.dims();
        let slot_pred_in = apply_physical_time_rope(next_slots.clone(), dt_secs);
        let slot_delta = self
            .slot_pred_proj
            .forward(slot_pred_in.reshape([b * k, d]))
            .reshape([b, k, d]);
        let pred_next_slots = next_slots.clone() + slot_delta.mul_scalar(0.5);

        let (
            pred_next,
            pred_raw,
            pred_branches,
            pred_branches_raw,
            pred_branch_slots,
            branch_pi,
            aleatoric_spread,
            epistemic_dispersion,
        ) = self.predict_mixture_chance(&next_slots, dt_secs, None);

        let slow_start = (k / 2).min(k.saturating_sub(1));
        let pooled_slow = next_slots
            .clone()
            .slice([0..b, slow_start..k, 0..d])
            .mean_dim(1)
            .reshape([b, d]);
        let ctx_hidden = activation::gelu(self.context_hidden.forward(pooled_slow));
        let context_raw = self.context_out.forward(ctx_hidden);
        let context_state = l2_normalize_rows(context_raw.clone(), d);

        let pooled_norm = l2_normalize_rows(next_slots.clone().mean_dim(1).reshape([b, d]), d);
        let progress_coords = self.progress_head.forward(pooled_norm);

        WorkspaceStepOutput {
            next_slots,
            pred_next_slots,
            pred_next,
            pred_raw,
            pred_branches,
            pred_branches_raw,
            pred_branch_slots,
            branch_pi,
            aleatoric_spread,
            epistemic_dispersion,
            context_state,
            context_raw,
            progress_coords,
        }
    }

    /// Advances a batch of Global Workspaces with explicit `JEPA-2 Core v3` recurrent depth
    /// `think_steps` (`T in 1..=12`, `R-089`) and optional truncated BPTT (`truncate_grad_last_k`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_batched_entities_with_think_steps(
        &self,
        slots: Tensor<3>,
        sensory_entities: Tensor<3>,
        entity_mask: Option<Tensor<2>>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
        dt_secs: Option<f32>,
        slot_keep_bias_delta: Option<Tensor<3>>,
        think_steps: usize,
        truncate_grad_last_k: usize,
    ) -> WorkspaceStepOutput {
        let prelude_slots = self.run_prelude(
            slots,
            sensory_entities,
            entity_mask,
            memory,
            action_cond,
            slot_keep_bias_delta,
        );
        let next_slots = match &self.core_v3 {
            Some(core) => core.forward_recurrent(prelude_slots, think_steps, truncate_grad_last_k),
            None => prelude_slots,
        };
        self.run_coda(next_slots, dt_secs.unwrap_or(1.0))
    }

    /// Adaptive **epistemic-ignorance**-gated `Deliberative` step (`M146-4`, `R-089`/`R-329`):
    /// stops early when true `epistemic_ignorance <= dispersion_threshold`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_adaptive_think(
        &self,
        slots: Tensor<3>,
        sensory_entities: Tensor<3>,
        entity_mask: Option<Tensor<2>>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
        dt_secs: Option<f32>,
        slot_keep_bias_delta: Option<Tensor<3>>,
        min_steps: usize,
        max_steps: usize,
        dispersion_threshold: f32,
        epistemic_ignorance_override: Option<f32>,
    ) -> (WorkspaceStepOutput, usize) {
        let prelude_slots = self.run_prelude(
            slots,
            sensory_entities,
            entity_mask,
            memory,
            action_cond,
            slot_keep_bias_delta,
        );
        let dt_v = dt_secs.unwrap_or(1.0);
        let Some(ref core) = self.core_v3 else {
            return (self.run_coda(prelude_slots, dt_v), 1);
        };
        let min_s = min_steps.clamp(1, 12);
        let max_s = max_steps.clamp(min_s, 12);
        let mut h = prelude_slots.clone();
        let mut steps_used = 1usize;
        for step in 1..=max_s {
            h = core.forward_one_step(h, &prelude_slots);
            steps_used = step;
            if step >= min_s && step < max_s {
                let normed = core.apply_coda_norm(h.clone(), &prelude_slots);
                let mean_disp = match epistemic_ignorance_override {
                    Some(epi) => epi,
                    None => {
                        let (_, _, _, _, _, _, _, disp_t) =
                            self.predict_mixture_chance(&normed, dt_v, None);
                        disp_t
                            .mean()
                            .try_into_scalar::<f32>()
                            .unwrap_or(dispersion_threshold + 1.0)
                    }
                };
                if mean_disp.is_finite() && mean_disp <= dispersion_threshold {
                    let mut out = self.run_coda(normed, dt_v);
                    if let Some(epi) = epistemic_ignorance_override {
                        let b = out.epistemic_dispersion.dims()[0];
                        let dev = out.epistemic_dispersion.device();
                        out.epistemic_dispersion = Tensor::<1>::full([b], epi, &dev);
                    }
                    return (out, steps_used);
                }
            }
        }
        let final_slots = core.apply_coda_norm(h, &prelude_slots);
        let mut out = self.run_coda(final_slots, dt_v);
        if let Some(epi) = epistemic_ignorance_override {
            let b = out.epistemic_dispersion.dims()[0];
            let dev = out.epistemic_dispersion.device();
            out.epistemic_dispersion = Tensor::<1>::full([b], epi, &dev);
        }
        (out, steps_used)
    }

    /// Advances a batch of multi-slot Global Workspaces by one epoch with optional action
    /// conditioning and optional per-slot `keep_bias` modulation (`[B, K, 1]`):
    /// - `slots`: `[B, K, D]`
    /// - `sensory`: `[B, D]`
    /// - `memory`: `[B, D]`
    /// - `action_cond`: `Option<[B, ACTION_COND_DIM]>`
    /// - `slot_keep_bias_delta`: `Option<[B, K, 1]>`
    pub fn forward_step_batched_with_action_and_slot_bias(
        &self,
        slots: Tensor<3>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
        slot_keep_bias_delta: Option<Tensor<3>>,
    ) -> WorkspaceStepOutput {
        self.forward_step_batched_entities(
            slots,
            sensory.unsqueeze_dim::<3>(1),
            None,
            memory,
            action_cond,
            None,
            slot_keep_bias_delta,
        )
    }

    /// Advances a single Global Workspace (`B = 1`) from ordered entity sets `[1, M, D]`,
    /// returning `(next_slots, pred_next, pred_branches, context_state, epistemic_dispersion)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_single_entities_with_branches(
        &self,
        slots: Tensor<2>,
        sensory_entities: Tensor<3>,
        entity_mask: Option<Tensor<2>>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
        dt_secs: Option<f32>,
        slot_keep_bias_delta: Option<Tensor<3>>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<3>, Tensor<2>, Tensor<1>) {
        let out = self.forward_step_batched_entities(
            slots.unsqueeze_dim::<3>(0),
            sensory_entities,
            entity_mask,
            memory,
            action_cond,
            dt_secs,
            slot_keep_bias_delta,
        );
        (
            out.next_slots.squeeze_dim::<2>(0),
            out.pred_next,
            out.pred_branches,
            out.context_state,
            out.epistemic_dispersion,
        )
    }

    /// Advances a single Global Workspace (`B = 1`) from ordered entity sets `[1, M, D]`,
    /// returning `(next_slots, pred_next, context_state, epistemic_dispersion)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_single_entities(
        &self,
        slots: Tensor<2>,
        sensory_entities: Tensor<3>,
        entity_mask: Option<Tensor<2>>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
        dt_secs: Option<f32>,
        slot_keep_bias_delta: Option<Tensor<3>>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<1>) {
        let (next_slots, pred_next, _pred_branches, context_state, epistemic_dispersion) = self
            .forward_step_single_entities_with_branches(
                slots,
                sensory_entities,
                entity_mask,
                memory,
                action_cond,
                dt_secs,
                slot_keep_bias_delta,
            );
        (next_slots, pred_next, context_state, epistemic_dispersion)
    }

    /// Advances a batch of multi-slot Global Workspaces by one epoch with optional action
    /// conditioning (`None` or zero-vector yields exact zero action modulation):
    /// - `slots`: `[B, K, D]`
    /// - `sensory`: `[B, D]`
    /// - `memory`: `[B, D]`
    /// - `action_cond`: `Option<[B, ACTION_COND_DIM]>`
    pub fn forward_step_batched_with_action(
        &self,
        slots: Tensor<3>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
    ) -> WorkspaceStepOutput {
        self.forward_step_batched_with_action_and_slot_bias(slots, sensory, memory, action_cond, None)
    }

    /// Action-free batched workspace step delegating cleanly to [`Self::forward_step_batched_with_action`].
    pub fn forward_step_batched(
        &self,
        slots: Tensor<3>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
    ) -> WorkspaceStepOutput {
        self.forward_step_batched_with_action(slots, sensory, memory, None)
    }

    /// Advances a single Global Workspace (`B = 1`) with optional slot `keep_bias` modulation,
    /// returning `(next_slots, pred_next, context_state, epistemic_dispersion)`.
    pub fn forward_step_full_with_dispersion_and_slot_bias(
        &self,
        slots: Tensor<2>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
        slot_keep_bias_delta: Option<Tensor<3>>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<1>) {
        let out = self.forward_step_batched_with_action_and_slot_bias(
            slots.unsqueeze_dim::<3>(0),
            sensory,
            memory,
            action_cond,
            slot_keep_bias_delta,
        );
        (
            out.next_slots.squeeze_dim::<2>(0),
            out.pred_next,
            out.context_state,
            out.epistemic_dispersion,
        )
    }

    /// Advances a single Global Workspace (`B = 1`) returning
    /// `(next_slots, pred_next, context_state, epistemic_dispersion)`.
    pub fn forward_step_full_with_dispersion(
        &self,
        slots: Tensor<2>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
        action_cond: Option<Tensor<2>>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<1>) {
        self.forward_step_full_with_dispersion_and_slot_bias(
            slots,
            sensory,
            memory,
            action_cond,
            None,
        )
    }

    /// Advances a single Global Workspace (`B = 1`) returning `(next_slots, pred_next, context_state)`.
    pub fn forward_step_full(
        &self,
        slots: Tensor<2>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let (next_slots, pred_next, context_state, _) =
            self.forward_step_full_with_dispersion(slots, sensory, memory, None);
        (next_slots, pred_next, context_state)
    }

    /// Backward-compatible single-workspace step returning `(next_slots, pred_next)`.
    pub fn forward_step(
        &self,
        slots: Tensor<2>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let (next_slots, pred_next, _) = self.forward_step_full(slots, sensory, memory);
        (next_slots, pred_next)
    }

    /// Projects batched latent states `[B, D]` into asymmetric quasimetric progression
    /// coordinates `[B, PROGRESS_DIM]`.
    pub fn project_progress_coords(&self, states: Tensor<2>) -> Tensor<2> {
        let d = self.dim;
        let normed = l2_normalize_rows(states, d);
        self.progress_head.forward(normed)
    }

    /// Saves workspace weights in canonical FP32 Burn `.bpk` format via `ModuleRecord`.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        neuroaxis_grounding::save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    /// Loads workspace weights from a Burn `.bpk` checkpoint, casting to the active device dtype.
    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        neuroaxis_grounding::load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

/// Automatically loads `workspace_jepa_v3_{dim}d.bpk` (`CoreV3`) when `prefer_v3` is true and
/// the checkpoint exists; otherwise falls back cleanly to `workspace_jepa_{dim}d.bpk` (`Compact`)
/// or a fresh initialized model.
pub fn load_workspace_auto(
    ckpt_dir: &Path,
    dim: usize,
    prefer_v3: bool,
    device: &Device,
) -> (WorkspaceModel, WorkspaceConfig) {
    if prefer_v3 {
        let v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
        if v3_path.is_file() {
            let v3_cfg = WorkspaceConfig::core_v3(dim);
            if let Ok(mdl) = WorkspaceModel::new(&v3_cfg, device).load_checkpoint(&v3_path) {
                return (mdl, v3_cfg);
            }
        }
    }
    let v2_cfg = WorkspaceConfig::compact(dim);
    let v2_path = ckpt_dir.join(format!("workspace_jepa_{dim}d.bpk"));
    if v2_path.is_file() {
        if let Ok(mdl) = WorkspaceModel::new(&v2_cfg, device).load_checkpoint(&v2_path) {
            return (mdl, v2_cfg);
        }
    }
    (WorkspaceModel::new(&v2_cfg, device), v2_cfg)
}

/// Trains the workspace JEPA predictor on sequences of conceptual latent vectors `[T, dim]`.
///
/// Uses latent predictive loss (MSE between predicted $\hat{z}_{t+1}$ and observed $z_{t+1}$)
/// rather than next-token cross-entropy. Returns `(trained_model, initial_loss, final_loss)`.
pub fn train_jepa_steps(
    mut model: WorkspaceModel,
    config: &WorkspaceConfig,
    sequences: &[Vec<Vec<f32>>],
    steps: usize,
    learning_rate: f64,
    device: &Device,
) -> Result<(WorkspaceModel, f32, f32), WorkspaceError> {
    if steps == 0 || sequences.is_empty() {
        return Err(WorkspaceError::InvalidConfig(
            "steps and sequences must be non-empty".to_string(),
        ));
    }

    let train_device = device.clone().autodiff();
    model = model.to_device(&train_device);

    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let mse = MseLoss::new();

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step_idx in 0..steps {
        let mut total_loss: Option<Tensor<1>> = None;
        let mut transition_count = 0usize;

        for seq in sequences {
            if seq.len() < 2 {
                continue;
            }
            let mut slots = Tensor::<2>::zeros([config.num_slots, config.dim], &train_device);
            for t in 0..(seq.len() - 1) {
                if seq[t].len() != config.dim || seq[t + 1].len() != config.dim {
                    return Err(WorkspaceError::InvalidConfig(format!(
                        "sequence vector dimension mismatch (expected {})",
                        config.dim
                    )));
                }
                let sensory_t = Tensor::<2>::from_data(
                    TensorData::new(seq[t].clone(), [1, config.dim]),
                    &train_device,
                );
                let memory_t = sensory_t.clone();
                let target_next = Tensor::<2>::from_data(
                    TensorData::new(seq[t + 1].clone(), [1, config.dim]),
                    &train_device,
                );

                let (next_slots, pred_next) = model.forward_step(slots, sensory_t, memory_t);
                slots = next_slots;

                let step_loss = mse.forward(pred_next, target_next, Reduction::Mean);
                total_loss = Some(match total_loss {
                    Some(acc) => acc + step_loss,
                    None => step_loss,
                });
                transition_count += 1;
            }
        }

        let loss = total_loss
            .ok_or_else(|| WorkspaceError::InvalidConfig("no valid transitions in sequences".into()))?
            .div_scalar(transition_count as f32);

        let loss_val = loss
            .clone()
            .try_into_scalar::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        if step_idx == 0 {
            initial_loss = loss_val;
        }
        final_loss = loss_val;

        let grads = loss.backward();
        let grad_params = GradientsParams::from_grads(grads, &model);
        model = optimizer.step(learning_rate, model, grad_params);
    }

    Ok((model, initial_loss, final_loss))
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{deterministic_unit_vec, stable_hash};

    #[test]
    fn jepa_predictive_training_decreases_loss() {
        let device = Device::flex().autodiff();
        device.seed(7);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);

        let a = deterministic_unit_vec(stable_hash(b"traveler"), 32);
        let b = deterministic_unit_vec(stable_hash(b"walked"), 32);
        let c = deterministic_unit_vec(stable_hash(b"beach"), 32);
        let d = deterministic_unit_vec(stable_hash(b"ocean"), 32);

        let seqs = vec![vec![a, b, c, d]];
        let (_trained, init_loss, final_loss) =
            train_jepa_steps(model, &config, &seqs, 30, 0.03, &device)
                .expect("training succeeds on flex CPU autodiff");

        assert!(init_loss.is_finite() && final_loss.is_finite());
        assert!(
            final_loss < init_loss * 0.5,
            "expected JEPA loss to drop substantially: initial={init_loss}, final={final_loss}"
        );
    }

    #[test]
    fn workspace_checkpoint_save_and_load_roundtrip() {
        let device = Device::flex();
        device.seed(42);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);

        let slots = Tensor::<2>::zeros([4, 32], &device);
        let sensory =
            Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let memory = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);

        let (_, pred_a, ctx_a) = model.forward_step_full(slots.clone(), sensory.clone(), memory.clone());
        let expected_pred = pred_a
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_ctx = ctx_a
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();

        let ckpt_path = std::env::temp_dir()
            .join("neuroaxis_test_ws_ckpt")
            .join("ws_roundtrip.bpk");
        model.save_checkpoint(&ckpt_path).expect("save succeeds");

        let fresh = WorkspaceModel::new(&config, &device);
        let loaded = fresh.load_checkpoint(&ckpt_path).expect("load succeeds");
        let (_, pred_b, ctx_b) = loaded.forward_step_full(slots, sensory, memory);
        let got_pred = pred_b
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let got_ctx = ctx_b
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();

        for (a, b) in expected_pred.iter().zip(got_pred.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        for (a, b) in expected_ctx.iter().zip(got_ctx.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn action_conditioning_zero_mask_invariant_and_dispersion_valid() {
        let device = Device::flex();
        device.seed(123);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let slots = Tensor::<3>::zeros([1, 4, 32], &device);
        let sensory = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let memory = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);

        let out_none =
            model.forward_step_batched_with_action(slots.clone(), sensory.clone(), memory.clone(), None);
        let zeros_act = Tensor::<2>::zeros([1, ACTION_COND_DIM], &device);
        let out_zero = model.forward_step_batched_with_action(
            slots.clone(),
            sensory.clone(),
            memory.clone(),
            Some(zeros_act),
        );
        let nonzero_act = Tensor::<2>::ones([1, ACTION_COND_DIM], &device);
        let out_act = model.forward_step_batched_with_action(slots, sensory, memory, Some(nonzero_act));

        let p_none = out_none
            .pred_next
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let p_zero = out_zero
            .pred_next
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let p_act = out_act
            .pred_next
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let disp = out_none
            .epistemic_dispersion
            .try_into_scalar::<f32>()
            .unwrap();

        assert!(disp.is_finite() && (0.0..=2.0).contains(&disp));
        for (a, b) in p_none.iter().zip(p_zero.iter()) {
            assert!((a - b).abs() < 1e-6, "zero action must match None");
        }
        let act_diff: f32 = p_none
            .iter()
            .zip(p_act.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(act_diff > 1e-3, "non-zero action must modulate predictions");
    }

    #[test]
    fn entity_set_cross_attention_separates_swapped_roles_and_preserves_zero_invariance() {
        let device = Device::flex();
        device.seed(44);
        let config = WorkspaceConfig {
            num_slots: 8,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&config, &device);
        let slots = Tensor::<3>::zeros([1, 8, 32], &device);
        let mem = Tensor::<2>::zeros([1, 32], &device);

        // 1. M=1 matches forward_step_batched_with_action within 1e-6.
        let sens1 = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let out_m1 = model.forward_step_batched_with_action(
            slots.clone(),
            sens1.clone(),
            mem.clone(),
            None,
        );
        let out_ent1 = model.forward_step_batched_entities(
            slots.clone(),
            sens1.unsqueeze_dim::<3>(1),
            None,
            mem.clone(),
            None,
            None,
            None,
        );
        let v_m1 = out_m1
            .pred_next
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let v_e1 = out_ent1
            .pred_next
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        for (a, b) in v_m1.iter().zip(v_e1.iter()) {
            assert!((a - b).abs() < 1e-6, "M=1 mismatch: {a} vs {b}");
        }

        // 2. dt_secs = None matches Some(1.0); dt=8.0 modulates branches via physical-time RoPE.
        let (_, _, b_none, _, _) = model.predict_branches_at_horizon(&out_ent1.next_slots, None);
        let (_, _, b_one, _, _) =
            model.predict_branches_at_horizon(&out_ent1.next_slots, Some(1.0));
        let (_, _, b_eight, _, _) =
            model.predict_branches_at_horizon(&out_ent1.next_slots, Some(8.0));

        let bn_v = b_none.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        let bo_v = b_one.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        let be_v = b_eight.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        for i in 0..bn_v.len() {
            assert!((bn_v[i] - bo_v[i]).abs() < 1e-6);
        }
        let dt_diff: f32 = bn_v.iter().zip(be_v.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(dt_diff > 1e-3, "dt=8.0 must modulate future branches, got diff={dt_diff}");

        // 3. Zero entities (Idle) match M=1 zero sensory and stay finite/bounded.
        let z_m1 = Tensor::<2>::zeros([1, 32], &device);
        let z_m3 = Tensor::<3>::zeros([1, 3, 32], &device);
        let out_z1 =
            model.forward_step_batched_with_action(slots.clone(), z_m1, mem.clone(), None);
        let out_z3 = model.forward_step_batched_entities(
            slots.clone(),
            z_m3,
            None,
            mem.clone(),
            None,
            None,
            None,
        );
        let s_z1 = out_z1
            .next_slots
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let s_z3 = out_z3
            .next_slots
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        for (a, b) in s_z1.iter().zip(s_z3.iter()) {
            assert!(a.is_finite() && b.is_finite() && (a - b).abs() < 1e-5);
        }

        // 4. [cat, chased, bird] vs [bird, chased, cat] produce distinct workspace slots despite identical mean.
        let cat = deterministic_unit_vec(stable_hash(b"cat"), 32);
        let chased = deterministic_unit_vec(stable_hash(b"chased"), 32);
        let bird = deterministic_unit_vec(stable_hash(b"bird"), 32);

        let mut seq_a = Vec::with_capacity(3 * 32);
        seq_a.extend_from_slice(&cat);
        seq_a.extend_from_slice(&chased);
        seq_a.extend_from_slice(&bird);

        let mut seq_b = Vec::with_capacity(3 * 32);
        seq_b.extend_from_slice(&bird);
        seq_b.extend_from_slice(&chased);
        seq_b.extend_from_slice(&cat);

        let t_a = Tensor::<3>::from_data(TensorData::new(seq_a, [1, 3, 32]), &device);
        let t_b = Tensor::<3>::from_data(TensorData::new(seq_b, [1, 3, 32]), &device);
        let out_a = model.forward_step_batched_entities(
            slots.clone(),
            t_a,
            None,
            mem.clone(),
            None,
            None,
            None,
        );
        let out_b =
            model.forward_step_batched_entities(slots, t_b, None, mem, None, None, None);

        let sa = out_a
            .next_slots
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let sb = out_b
            .next_slots
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let l2 = neuroaxis_core::l2_distance(&sa, &sb);
        let cos = neuroaxis_core::cosine_similarity(&sa, &sb);
        let fast_l2 = neuroaxis_core::l2_distance(&sa[..32], &sb[..32]);
        let fast_cos = neuroaxis_core::cosine_similarity(&sa[..32], &sb[..32]);
        assert!(
            l2 > 1.0 && cos < 0.998 && fast_l2 > 0.4 && fast_cos < 0.995,
            "expected slot cross-attention to separate [cat,chased,bird] vs [bird,chased,cat]: l2={l2}, cos={cos}, fast_l2={fast_l2}, fast_cos={fast_cos}"
        );
    }

    #[test]
    fn core_v3_param_budget_recurrent_depth_and_compact_checkpoint_compat() {
        let device = Device::flex();

        // 1. CoreV3 at 512d must fall cleanly inside the 11M..20M budget (~11.80M after the
        //    `M146-4` 1-NFE Afterstate-Chance Coda replaced the `~2.65M` `jepa_hidden`/`jepa_branches`/`dt_proj` heads).
        let v3_cfg_512 = WorkspaceConfig::core_v3(512);
        let v3_512 = WorkspaceModel::new(&v3_cfg_512, &device);
        let params_512 = v3_512.param_count();
        assert!(
            (11_000_000..=20_000_000).contains(&params_512),
            "expected CoreV3 512d params in 11M..20M, got {params_512}"
        );
        assert_eq!(v3_512.num_slots(), 16);
        assert_eq!(v3_512.max_entities(), 16);
        assert_eq!(v3_512.profile(), WorkspaceProfile::CoreV3);

        // 2. Verify M146-4 Afterstate-Chance Core v3 checkpoint roundtrip (zero retrocompat with legacy v2 .bpk).
        let v3_ckpt_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/checkpoints/workspace_jepa_v3_512d.bpk");
        if v3_ckpt_path.is_file() {
            let loaded = WorkspaceModel::new(&v3_cfg_512, &device)
                .load_checkpoint(&v3_ckpt_path)
                .expect("CoreV3 must load the M146-4 Afterstate-Chance workspace_jepa_v3_512d.bpk");
            assert_eq!(loaded.num_slots(), 16);
            assert_eq!(loaded.profile(), WorkspaceProfile::CoreV3);
        }

        // 3. CoreV3 small-dim recurrent depth T=1..6 stability on [B=2, M=16, D=32] + adaptive think.
        let v3_small_cfg = WorkspaceConfig::core_v3(32);
        let v3_small = WorkspaceModel::new(&v3_small_cfg, &device);
        let slots = Tensor::<3>::zeros([2, 16, 32], &device);
        let mut ents_data = Vec::with_capacity(2 * 16 * 32);
        for i in 0..32u64 {
            ents_data.extend_from_slice(&deterministic_unit_vec(stable_hash(&i.to_le_bytes()), 32));
        }
        let ents = Tensor::<3>::from_data(TensorData::new(ents_data, [2, 16, 32]), &device);
        let mem = Tensor::<2>::zeros([2, 32], &device);

        for t in [1usize, 3, 6] {
            let out = v3_small.forward_step_batched_entities_with_think_steps(
                slots.clone(),
                ents.clone(),
                None,
                mem.clone(),
                None,
                None,
                None,
                t,
                2,
            );
            let vals = out
                .next_slots
                .into_data()
                .try_to_vec::<f32>()
                .expect("slot readback");
            assert_eq!(vals.len(), 2 * 16 * 32);
            assert!(
                vals.iter().all(|v| v.is_finite() && v.abs() < 20.0),
                "CoreV3 slots must remain finite & bounded at think_steps={t}"
            );
        }

        let (adapt_out, steps_used) = v3_small.forward_step_adaptive_think(
            slots,
            ents,
            None,
            mem,
            None,
            None,
            None,
            1,
            4,
            0.0, // force max_steps=4
            None,
        );
        assert_eq!(steps_used, 4);
        let pred = adapt_out
            .pred_next
            .into_data()
            .try_to_vec::<f32>()
            .expect("pred readback");
        assert!(pred.iter().all(|v| v.is_finite()));
    }
}
