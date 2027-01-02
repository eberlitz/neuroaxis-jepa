//! Self-supervised JEPA World-Model training with Sub-JEPA Epps-Pulley `SIGReg`
//! anti-collapse regularization, Truncated BPTT over multi-epoch narratives & visual streams,
//! and temporal persistence probes.

use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_core::{
    ACTION_COND_DIM, ConceptId, LanguageTag, MAX_SENSORY_ENTITIES, SensoryInput, blend_unit_vecs,
    cosine_similarity, deterministic_unit_vec, l2_norm, l2_normalize,
};
use neuroaxis_memory::AssociativeMemory;

use crate::engine::CognitiveEngine;
use crate::model::{
    WorkspaceConfig, WorkspaceError, WorkspaceModel, l2_normalize_rows, quasimetric_from_coords,
};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};

/// One continuous multi-epoch narrative or visual stream used to train/evaluate [`WorkspaceModel`].
#[derive(Debug, Clone)]
pub struct WorldEpisode {
    /// Conceptual sensory vector $z_t$ at epoch `t` (`[L, dim]`, zeros on `Idle`).
    pub sensory_vecs: Vec<Vec<f32>>,
    /// Optional ordered/role-tagged sensory entity sequences per epoch `t` (`[L, M_t <= MAX_SENSORY_ENTITIES, dim]`).
    /// When empty, training falls back cleanly to `M = 1` using `sensory_vecs[t]`.
    pub sensory_entities: Vec<Vec<Vec<f32>>>,
    /// Associative memory hint vector $m_t$ at epoch `t` (`[L, dim]`).
    pub memory_vecs: Vec<Vec<f32>>,
    /// Persistent conceptual scene/location context vector active at epoch `t` (`[L, dim]`).
    pub context_targets: Vec<Vec<f32>>,
    /// `true` when step `t -> t + 1` has a non-Idle active sensory target `sensory_vecs[t + 1]`.
    pub next_active_mask: Vec<bool>,
    /// Optional per-step `[ACTION_COND_DIM]` action/skill conditioning vectors (`vec![]` when action-free).
    pub action_conds: Vec<Vec<f32>>,
}

/// Hyperparameters for [`train_jepa_bptt`].
#[derive(Debug, Clone)]
pub struct JepaTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub chunk_len: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub weight_decay: f32,
    pub lambda_pred: f32,
    pub lambda_ctx: f32,
    pub lambda_slot_div: f32,
    pub lambda_sigreg: f32,
    pub sigreg_slices: usize,
    pub open_loop_horizon: usize,
    pub lambda_open_loop: f32,
    pub lambda_inv_dyn: f32,
    pub lambda_slot_pred: f32,
    pub lambda_multi_horizon: f32,
    pub lambda_progress: f32,
    /// Minimum `JEPA-2` recurrent thinking depth `T` sampled during training (`R-089`, default `1`).
    pub min_think_steps: usize,
    /// Maximum `JEPA-2` recurrent thinking depth `T` sampled during training (`R-089`, default `1`; `6` for `CoreV3`).
    pub max_think_steps: usize,
    /// Truncated BPTT window over the last `K` recurrent thinking steps (`0` = full, `2` for `CoreV3`).
    pub truncate_grad_last_k: usize,
    /// Depth-refinement hinge weight encouraging `T >= 3` predictions to sharpen over `T = 1` (`0.0` Compact, `0.25` CoreV3).
    pub lambda_think_refine: f32,
}

impl Default for JepaTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 18,
            batch_size: 16,
            chunk_len: 8,
            max_lr: 2.5e-3,
            min_lr: 2.5e-4,
            weight_decay: 1e-4,
            lambda_pred: 1.0,
            lambda_ctx: 1.0,
            lambda_slot_div: 0.15,
            lambda_sigreg: 12.0,
            sigreg_slices: 32,
            open_loop_horizon: 2,
            lambda_open_loop: 0.30,
            lambda_inv_dyn: 0.25,
            lambda_slot_pred: 0.25,
            lambda_multi_horizon: 0.35,
            lambda_progress: 0.25,
            min_think_steps: 1,
            max_think_steps: 1,
            truncate_grad_last_k: 0,
            lambda_think_refine: 0.0,
        }
    }
}

impl JepaTrainConfig {
    /// Randomized-depth training profile for `JEPA-2 Core v3` (`M55`, `R-089`):
    /// samples `T in [1..=6]` per step with `truncate_grad_last_k = 2` so training stays
    /// comfortably inside Strix Halo's cgroup memory wall while preventing test-time slot drift.
    pub fn core_v3() -> Self {
        Self {
            epochs: 14,
            batch_size: 24,
            chunk_len: 4,
            max_lr: 6.0e-4,
            min_lr: 6.0e-5,
            lambda_slot_div: 0.60,
            min_think_steps: 1,
            max_think_steps: 6,
            truncate_grad_last_k: 2,
            lambda_think_refine: 0.25,
            ..Self::default()
        }
    }
}

/// Anti-collapse & multi-branch health diagnostics computed on pre-normalization latent
/// representations, future branches, and workspace slots.
#[derive(Debug, Clone, Default)]
pub struct JepaDiagnostics {
    pub slot_div_loss: f32,
    pub min_dim_std: f32,
    pub mean_dim_std: f32,
    pub off_diag_cov_rms: f32,
    pub mean_inter_slot_cos: f32,
    pub sigreg_loss: f32,
    pub branch_dispersion: f32,
    pub open_loop_loss: f32,
    pub inv_dyn_loss: f32,
    pub slot_pred_loss: f32,
    pub multi_horizon_loss: f32,
    pub progress_loss: f32,
    pub progress_order_acc: f32,
}

/// Per-epoch report emitted by [`train_jepa_bptt`].
#[derive(Debug, Clone)]
pub struct WorldModelEpochReport {
    pub epoch: usize,
    pub train_loss: f32,
    pub train_pred_loss: f32,
    pub train_ctx_loss: f32,
    pub val_pred_loss: f32,
    pub val_ctx_loss: f32,
    pub diag: JepaDiagnostics,
    pub learning_rate: f64,
    pub elapsed_secs: f64,
}

/// Multi-epoch spatial/contextual persistence measurement inside a live [`CognitiveEngine`].
#[derive(Debug, Clone)]
pub struct PersistenceProbe {
    pub name: String,
    pub target_concept: ConceptId,
    pub target_label: String,
    pub switch_concept: Option<(ConceptId, String)>,
    pub cos_at_1: f32,
    pub cos_at_10: f32,
    pub cos_at_20: f32,
    pub cos_at_30: f32,
    pub top5_at_10: bool,
    pub top5_at_20: bool,
    pub top5_at_30: bool,
    pub post_switch_cos: Option<f32>,
    pub post_switch_top5: Option<bool>,
}

/// Penalizes off-diagonal cosine similarity across the `K` multi-timescale workspace slots
/// (`[M, K, D]`) so slots specialize instead of duplicating each other within a tick.
pub fn compute_slot_diversity_loss(slots_3d: Tensor<3>) -> Tensor<1> {
    let [s_m, k, d] = slots_3d.dims();
    let device = slots_3d.device();
    if k <= 1 || s_m == 0 || d == 0 {
        return Tensor::<1>::zeros([1], &device);
    }
    let flat_norm = l2_normalize_rows(slots_3d.reshape([s_m * k, d]), d).reshape([s_m, k, d]);
    let gram = flat_norm.clone().matmul(flat_norm.swap_dims(1, 2)); // [s_m, k, k]
    let eye_k = Tensor::<2>::eye(k, &device).unsqueeze_dim::<3>(0);
    let off_k = gram.clone() - gram * eye_k;
    off_k
        .square()
        .sum()
        .div_scalar((s_m * k * (k - 1)) as f32)
}

fn epps_pulley_from_proj(
    h_raw: Tensor<2>,
    flat: Vec<f32>,
    d: usize,
    cols: usize,
    device: &Device,
) -> Tensor<1> {
    let proj_mat = Tensor::<2>::from_data(TensorData::new(flat, [d, cols]), device);
    let u = h_raw.matmul(proj_mat); // [m, cols]

    const KNOTS: [f32; 9] = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
    let mut acc: Option<Tensor<1>> = None;
    for t in KNOTS {
        let scaled = u.clone().mul_scalar(t);
        let re = scaled.clone().cos().mean_dim(0);
        let im = scaled.sin().mean_dim(0);
        let target_phi = (-0.5f32 * t * t).exp();
        let knot_loss = (re.sub_scalar(target_phi).square() + im.square())
            .mean()
            .mul_scalar(target_phi);
        acc = Some(match acc {
            Some(prev) => prev + knot_loss,
            None => knot_loss,
        });
    }
    acc.map(|v| v.div_scalar(KNOTS.len() as f32))
        .unwrap_or_else(|| Tensor::<1>::zeros([1], device))
}

/// Linear $O(M \cdot S \cdot D)$ Subspace Sketched Isotropic Gaussian Regularizer (`Sub-JEPA`, `2605.09241`).
/// Partitions the `D`-dimensional space into a frozen set of mutually orthogonal coordinate
/// subspaces (`1` for `D<=16`, `2` for `D<128`, `4` for `D>=128`) and rotates 1D random slices
/// within each frozen subspace by `seed` to evaluate the Epps-Pulley characteristic-function
/// discrepancy against $\mathcal{N}(0, I_{\text{sub}})$.
pub fn compute_subspace_sigreg_loss(h_raw: Tensor<2>, num_slices: usize, seed: u64) -> Tensor<1> {
    const SUBSPACE_PARTITION_SEED: u64 = 0x51a7_9e37_79b9_7f4a;
    let [m, d] = h_raw.dims();
    let device = h_raw.device();
    let slices = num_slices.max(4);
    if m < 2 || d == 0 {
        return Tensor::<1>::zeros([1], &device);
    }

    let num_groups = if d <= 16 {
        1
    } else if d < 128 {
        2
    } else {
        4
    };
    let slices_per_group = (slices / num_groups).max(4);
    let total_slices = num_groups * slices_per_group;

    // Frozen orthogonal coordinate partition shared across all steps.
    let mut coords: Vec<usize> = (0..d).collect();
    let mut part_rng = SUBSPACE_PARTITION_SEED;
    for i in 0..d {
        let j = i + ((next_u64(&mut part_rng) as usize) % (d - i));
        coords.swap(i, j);
    }

    // Build `[D, total_slices]` unit projection matrix with rotating 1D slices inside each frozen subspace.
    let mut flat = vec![0.0f32; d * total_slices];
    for g in 0..num_groups {
        let start = (g * d) / num_groups;
        let end = ((g + 1) * d) / num_groups;
        let group_coords = &coords[start..end];
        if group_coords.is_empty() {
            continue;
        }
        for s in 0..slices_per_group {
            let col = g * slices_per_group + s;
            let v_sub = deterministic_unit_vec(
                seed.wrapping_add(((col as u64) + 1).wrapping_mul(1_000_003)),
                group_coords.len(),
            );
            for (&row, &val) in group_coords.iter().zip(v_sub.iter()) {
                flat[row * total_slices + col] = val;
            }
        }
    }
    epps_pulley_from_proj(h_raw, flat, d, total_slices, &device)
}

/// Linear $O(M \cdot S \cdot D)$ Random-Subspace Sketched Isotropic Gaussian Regularizer (`SIGReg`,
/// `LeJEPA` `2511.08544`) drawing `num_slices` unit projections on a `seed`-selected coordinate
/// subset for paired multimodal encoder co-regularization (`MM-LeJEPA`).
pub fn compute_sigreg_loss(h_raw: Tensor<2>, num_slices: usize, seed: u64) -> Tensor<1> {
    let [m, d] = h_raw.dims();
    let device = h_raw.device();
    let slices = num_slices.max(4);
    if m < 2 || d == 0 {
        return Tensor::<1>::zeros([1], &device);
    }

    let sub_dim = if d <= 16 { d } else { (d / 2).max(16) };
    let mut coords: Vec<usize> = (0..d).collect();
    let mut rng = (seed ^ 0x51a7_9e37_79b9_7f4a).max(1);
    for i in 0..sub_dim {
        let j = i + ((next_u64(&mut rng) as usize) % (d - i));
        coords.swap(i, j);
    }
    let selected = &coords[..sub_dim];

    let mut flat = vec![0.0f32; d * slices];
    for s in 0..slices {
        let v_sub = deterministic_unit_vec(
            seed.wrapping_add((s as u64 + 1).wrapping_mul(1_000_003)),
            sub_dim,
        );
        for (&row, &val) in selected.iter().zip(v_sub.iter()) {
            flat[row * slices + s] = val;
        }
    }
    epps_pulley_from_proj(h_raw, flat, d, slices, &device)
}

/// MM-LeJEPA correlated SIGReg target (`2610.24681`) preserving intentional cross-modal correlation
/// `target_rho` on matched multimodal pairs `(z_a_raw, z_b_raw)` via exact symmetric whitening.
pub fn compute_correlated_sigreg_loss(
    z_a_raw: Tensor<2>,
    z_b_raw: Tensor<2>,
    target_rho: f32,
    num_slices: usize,
    seed: u64,
) -> Tensor<1> {
    let rho = target_rho.clamp(-0.95, 0.95);
    let s_plus = 1.0 / (2.0 * (1.0 + rho)).max(1e-4).sqrt();
    let s_minus = 1.0 / (2.0 * (1.0 - rho)).max(1e-4).sqrt();
    let u_plus = (z_a_raw.clone() + z_b_raw.clone()).mul_scalar(s_plus);
    let u_minus = (z_a_raw - z_b_raw).mul_scalar(s_minus);
    let l_p = compute_sigreg_loss(u_plus, num_slices, seed);
    let l_m = compute_sigreg_loss(u_minus, num_slices, seed.wrapping_add(97));
    (l_p + l_m) * 0.5
}

/// Computes the $K$-branch spherical Energy Score + soft-WTA branch alignment loss
/// (`Branch-JEPA` `2607.05238`, preventing centroid collapse under multimodal language/scene futures).
/// Returns `(loss, mean_branch_dispersion)`.
/// Strictly proper $\pi_\theta$-weighted Mixture + Inter-Slot Gram Variogram Energy Score
/// (`M146-4`, `R-334`, `R-390`, `R-393`):
/// - Exact $\frac{1}{2}$-repulsion coefficient (improper `+ 0.15 * mean_branch_cos` and
///   `beta = 0.45` under-repulsion deleted!).
/// - Evaluates `samples` (`[B, M, D]`) with weights `weights` (`[B, M]`, summing to `1`) over:
///   (a) unit-sphere / Euclidean distance to `target_next`,
///   (b) optional inter-slot Gram variogram $\|G(\hat{S}) - G(S)\|_F$, and
///   (c) batch-marginal $\text{KL}(\text{Uniform}_K \,\|\, \bar{\pi}_{\text{batch}})$ anti-dead-branch floor.
pub fn compute_mixture_variogram_energy_score_loss(
    sample_vecs: Tensor<3>,
    sample_weights: Tensor<2>,
    target_next: Tensor<2>,
    mask: Tensor<2>,
    mask_count: f32,
    branch_pi: Option<Tensor<2>>,
    variogram_diff: Option<Tensor<2>>,
) -> (Tensor<1>, Tensor<1>) {
    let [b, m, _d] = sample_vecs.dims();
    let device = sample_vecs.device();
    if mask_count <= 0.5 || b == 0 || m == 0 {
        let z = Tensor::<1>::zeros([1], &device);
        return (z.clone(), z);
    }

    let target_exp = target_next.unsqueeze_dim::<3>(1).repeat_dim(1, m);
    let cos_to_target = (sample_vecs.clone() * target_exp)
        .sum_dim(2)
        .reshape([b, m]);
    let dist_to_target = cos_to_target
        .mul_scalar(-2.0)
        .add_scalar(2.0)
        .clamp_min(1e-6)
        .sqrt();
    let w_norm = sample_weights.clone()
        / sample_weights
            .clone()
            .sum_dim(1)
            .clamp_min(1e-6)
            .repeat_dim(1, m);
    let e_data = (dist_to_target * w_norm.clone())
        .sum_dim(1)
        .reshape([b, 1]);

    let (e_rep, spread_mean) = if m > 1 {
        let gram = sample_vecs
            .clone()
            .matmul(sample_vecs.swap_dims(1, 2)); // [B, M, M]
        let eye_m = Tensor::<2>::eye(m, &device).unsqueeze_dim::<3>(0);
        let off_mask = eye_m.mul_scalar(-1.0).add_scalar(1.0);
        let pair_dist = gram
            .mul_scalar(-2.0)
            .add_scalar(2.0)
            .clamp_min(1e-6)
            .sqrt()
            * off_mask;
        let w_outer = w_norm
            .clone()
            .unsqueeze_dim::<3>(2)
            .matmul(w_norm.unsqueeze_dim::<3>(1)); // [B, M, M]
        let weighted_pair = (pair_dist * w_outer).sum_dims(&[1, 2]).reshape([b, 1]);
        let spread = (weighted_pair.clone() * mask.clone())
            .sum()
            .div_scalar(mask_count)
            .clamp(0.0, 2.0);
        (weighted_pair.mul_scalar(0.5), spread)
    } else {
        (
            Tensor::<2>::zeros([b, 1], &device),
            Tensor::<1>::zeros([1], &device),
        )
    };

    let mut combined = e_data - e_rep;
    if let Some(v_diff) = variogram_diff {
        combined = combined + v_diff.mul_scalar(0.25);
    }
    let mut masked_loss = (combined * mask).sum().div_scalar(mask_count);

    // Anti-dead-branch batch-marginal KL(Uniform_K || pi_bar).
    if let Some(pi) = branch_pi {
        let k = pi.dims()[1];
        if k > 1 {
            let pi_bar = pi.mean_dim(0).clamp_min(1e-6); // [1, K]
            let target_u = 1.0f32 / (k as f32);
            let kl_u = (pi_bar.log().mul_scalar(-1.0) + target_u.ln()).mean();
            masked_loss = masked_loss + kl_u.mul_scalar(0.05);
        }
    }
    (masked_loss, spread_mean)
}

/// Computes inter-slot Gram variogram distance $\frac{1}{K}\|G(\hat{S}) - G(S)\|_F$ (`R-393`)
/// across `[B, M, K, D]` predicted particle slots and `[B, K, D]` target slots, weighted by `w_norm` `[B, M]`.
pub fn compute_slot_gram_variogram(
    pred_particle_slots: &Tensor<4>,
    target_slots: &Tensor<3>,
    sample_weights: &Tensor<2>,
) -> Tensor<2> {
    let [b, m, k, d] = pred_particle_slots.dims();
    if k <= 1 || b == 0 || m == 0 {
        return Tensor::<2>::zeros([b, 1], &pred_particle_slots.device());
    }
    let target_norm = l2_normalize_rows(
        target_slots.clone().reshape([b * k, d]),
        d,
    )
    .reshape([b, k, d]);
    let g_tgt = target_norm
        .clone()
        .matmul(target_norm.swap_dims(1, 2))
        .unsqueeze_dim::<4>(1); // [B, 1, K, K]
    let p_norm = l2_normalize_rows(
        pred_particle_slots.clone().reshape([b * m * k, d]),
        d,
    )
    .reshape([b * m, k, d]);
    let g_pred = p_norm
        .clone()
        .matmul(p_norm.swap_dims(1, 2))
        .reshape([b, m, k, k]);
    let diff = (g_pred - g_tgt)
        .square()
        .sum_dims(&[2, 3])
        .add_scalar(1e-6)
        .sqrt()
        .div_scalar(k as f32)
        .reshape([b, m]);
    let w_norm = sample_weights.clone()
        / sample_weights
            .clone()
            .sum_dim(1)
            .clamp_min(1e-6)
            .repeat_dim(1, m);
    (diff * w_norm).sum_dim(1).reshape([b, 1])
}

/// Deterministic Box-Muller Gaussian noise samples `[B, M, CHANCE_NOISE_DIM]` for reproducible
/// strictly proper Engression Energy Score evaluation (zero external RNG deps).
fn deterministic_gaussian_noise(
    seed: u64,
    b: usize,
    m: usize,
    noise_dim: usize,
    device: &Device,
) -> Tensor<3> {
    let total = b * m * noise_dim;
    let mut vals = Vec::with_capacity(total);
    let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut i = 0usize;
    while i < total {
        let u1 = (((next_u64(&mut st) >> 11) as f64) / ((1u64 << 53) as f64))
            .clamp(1.0e-7, 1.0 - 1.0e-7) as f32;
        let u2 = (((next_u64(&mut st) >> 11) as f64) / ((1u64 << 53) as f64)) as f32;
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        vals.push(r * theta.cos());
        if i + 1 < total {
            vals.push(r * theta.sin());
        }
        i += 2;
    }
    Tensor::<3>::from_data(TensorData::new(vals, [b, m, noise_dim]), device)
}

#[derive(Module, Debug)]
struct InverseDynamicsHead {
    fc1: Linear,
    norm: LayerNorm,
    fc2: Linear,
}

impl InverseDynamicsHead {
    fn new(dim: usize, action_dim: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(dim * 2, 128).init(device),
            norm: LayerNormConfig::new(128).init(device),
            fc2: LinearConfig::new(128, action_dim).init(device),
        }
    }

    fn forward_logits(&self, prev_ctx: Tensor<2>, next_ctx: Tensor<2>) -> Tensor<2> {
        let joined = Tensor::cat(vec![prev_ctx, next_ctx], 1);
        let h = activation::gelu(self.norm.forward(self.fc1.forward(joined)));
        self.fc2.forward(h)
    }
}

#[derive(Module, Debug)]
struct JepaTrainBundle {
    workspace: WorkspaceModel,
    inv_dyn: InverseDynamicsHead,
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn validate_episodes(episodes: &[WorldEpisode], dim: usize) -> Result<usize, WorkspaceError> {
    if episodes.is_empty() {
        return Err(WorkspaceError::InvalidConfig(
            "episodes slice must be non-empty".to_string(),
        ));
    }
    let mut min_len = usize::MAX;
    for (idx, ep) in episodes.iter().enumerate() {
        let len = ep.sensory_vecs.len();
        if len < 2 || ep.memory_vecs.len() != len || ep.context_targets.len() != len {
            return Err(WorkspaceError::InvalidConfig(format!(
                "episode {idx} length mismatch (len={len}, mem={}, ctx={})",
                ep.memory_vecs.len(),
                ep.context_targets.len()
            )));
        }
        for t in 0..len {
            if ep.sensory_vecs[t].len() != dim
                || ep.memory_vecs[t].len() != dim
                || ep.context_targets[t].len() != dim
            {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "episode {idx} step {t} dimension mismatch (expected {dim})"
                )));
            }
        }
        min_len = min_len.min(len);
    }
    Ok(min_len)
}

pub(crate) fn build_batch_matrix(
    episodes: &[&WorldEpisode],
    selector: impl Fn(&WorldEpisode) -> &[f32],
    dim: usize,
    device: &Device,
) -> Tensor<2> {
    let b = episodes.len();
    let mut flat = Vec::with_capacity(b * dim);
    for ep in episodes {
        flat.extend_from_slice(selector(ep));
    }
    Tensor::<2>::from_data(TensorData::new(flat, [b, dim]), device)
}

pub(crate) fn build_mask_tensor(
    episodes: &[&WorldEpisode],
    t: usize,
    device: &Device,
) -> (Tensor<2>, f32) {
    let b = episodes.len();
    let mut mask_vals = Vec::with_capacity(b);
    let mut count = 0.0f32;
    for ep in episodes {
        let active = ep.next_active_mask.get(t).copied().unwrap_or_else(|| {
            ep.sensory_vecs
                .get(t + 1)
                .map(|v| l2_norm(v) > 1e-4)
                .unwrap_or(false)
        });
        if active {
            mask_vals.push(1.0f32);
            count += 1.0;
        } else {
            mask_vals.push(0.0f32);
        }
    }
    (
        Tensor::<2>::from_data(TensorData::new(mask_vals, [b, 1]), device),
        count,
    )
}

pub(crate) fn build_action_tensor_if_present(
    episodes: &[&WorldEpisode],
    t: usize,
    device: &Device,
) -> Option<Tensor<2>> {
    let any_present = episodes
        .iter()
        .any(|ep| ep.action_conds.get(t).is_some_and(|v| v.len() == ACTION_COND_DIM));
    if !any_present {
        return None;
    }
    let b = episodes.len();
    let mut flat = Vec::with_capacity(b * ACTION_COND_DIM);
    for ep in episodes {
        if let Some(v) = ep.action_conds.get(t).filter(|v| v.len() == ACTION_COND_DIM) {
            flat.extend_from_slice(v);
        } else {
            flat.extend(std::iter::repeat_n(0.0f32, ACTION_COND_DIM));
        }
    }
    Some(Tensor::<2>::from_data(
        TensorData::new(flat, [b, ACTION_COND_DIM]),
        device,
    ))
}

pub(crate) fn build_entity_batch_tensors(
    episodes: &[&WorldEpisode],
    t: usize,
    dim: usize,
    max_entities: usize,
    device: &Device,
) -> (Tensor<3>, Option<Tensor<2>>) {
    let b = episodes.len();
    let cap = max_entities.max(1);
    let max_m = episodes
        .iter()
        .filter_map(|ep| ep.sensory_entities.get(t))
        .map(|v| v.len().min(cap))
        .max()
        .unwrap_or(0);
    if max_m == 0 {
        let mat = build_batch_matrix(episodes, |ep| &ep.sensory_vecs[t], dim, device);
        return (mat.unsqueeze_dim::<3>(1), None);
    }
    let max_m = max_m.max(1);
    let mut flat = Vec::with_capacity(b * max_m * dim);
    let mut mask_vals = Vec::with_capacity(b * max_m);
    for ep in episodes {
        let ents = ep.sensory_entities.get(t).filter(|v| !v.is_empty());
        match ents {
            Some(list) => {
                let take = list.len().min(max_m);
                for ent in &list[..take] {
                    if ent.len() == dim {
                        flat.extend_from_slice(ent);
                    } else {
                        flat.extend(std::iter::repeat_n(0.0f32, dim));
                    }
                    mask_vals.push(1.0f32);
                }
                let pad = max_m - take;
                if pad > 0 {
                    flat.extend(std::iter::repeat_n(0.0f32, pad * dim));
                    mask_vals.extend(std::iter::repeat_n(0.0f32, pad));
                }
            }
            None => {
                flat.extend_from_slice(&ep.sensory_vecs[t]);
                mask_vals.push(1.0f32);
                let pad = max_m - 1;
                if pad > 0 {
                    flat.extend(std::iter::repeat_n(0.0f32, pad * dim));
                    mask_vals.extend(std::iter::repeat_n(0.0f32, pad));
                }
            }
        }
    }
    let ent_t = Tensor::<3>::from_data(TensorData::new(flat, [b, max_m, dim]), device);
    let mask_t = Tensor::<2>::from_data(TensorData::new(mask_vals, [b, max_m]), device);
    (ent_t, Some(mask_t))
}

pub(crate) fn build_horizon_target_matrix(
    episodes: &[&WorldEpisode],
    target_t: usize,
    dim: usize,
    device: &Device,
) -> Tensor<2> {
    let b = episodes.len();
    let mut flat = Vec::with_capacity(b * dim);
    for ep in episodes {
        let sens = &ep.sensory_vecs[target_t];
        if l2_norm(sens) > 1e-4 {
            flat.extend_from_slice(sens);
        } else {
            flat.extend_from_slice(&ep.context_targets[target_t]);
        }
    }
    Tensor::<2>::from_data(TensorData::new(flat, [b, dim]), device)
}

struct BpttChunkOutputs {
    total_loss: Tensor<1>,
    pred_loss: Tensor<1>,
    ctx_loss: Tensor<1>,
    all_pred_raw: Tensor<2>,
    all_ctx_raw: Tensor<2>,
    all_slots: Tensor<3>,
    next_slots: Tensor<3>,
    disp_mean: Tensor<1>,
    open_loop_loss: Tensor<1>,
    inv_dyn_loss: Tensor<1>,
    slot_pred_loss: Tensor<1>,
    multi_horizon_loss: Tensor<1>,
    progress_loss: Tensor<1>,
    progress_seq: Vec<Tensor<2>>,
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn unroll_bptt_chunk(
    model: &WorkspaceModel,
    episodes: &[&WorldEpisode],
    slots: Tensor<3>,
    chunk_start: usize,
    chunk_end: usize,
    dim: usize,
    cfg: &JepaTrainConfig,
    device: &Device,
) -> (
    Tensor<1>,
    Tensor<1>,
    Tensor<1>,
    Tensor<2>,
    Tensor<2>,
    Tensor<3>,
    Tensor<3>,
) {
    let out = unroll_bptt_chunk_with_inv(
        model,
        None,
        episodes,
        slots,
        chunk_start,
        chunk_end,
        dim,
        cfg,
        0,
        device,
    );
    (
        out.total_loss,
        out.pred_loss,
        out.ctx_loss,
        out.all_pred_raw,
        out.all_ctx_raw,
        out.all_slots,
        out.next_slots,
    )
}

#[allow(clippy::too_many_arguments)]
fn unroll_bptt_chunk_with_inv(
    model: &WorkspaceModel,
    inv_dyn: Option<&InverseDynamicsHead>,
    episodes: &[&WorldEpisode],
    mut slots: Tensor<3>,
    chunk_start: usize,
    chunk_end: usize,
    dim: usize,
    cfg: &JepaTrainConfig,
    step_seed: u64,
    device: &Device,
) -> BpttChunkOutputs {
    let steps = chunk_end.saturating_sub(chunk_start);
    let mut pred_loss_acc: Option<Tensor<1>> = None;
    let mut active_pred_steps = 0.0f32;
    let mut ctx_loss_acc: Option<Tensor<1>> = None;
    let mut disp_acc: Option<Tensor<1>> = None;
    let mut open_loop_acc: Option<Tensor<1>> = None;
    let mut open_loop_steps = 0.0f32;
    let mut inv_dyn_acc: Option<Tensor<1>> = None;
    let mut inv_dyn_steps = 0.0f32;
    let mut slot_pred_acc: Option<Tensor<1>> = None;
    let mut slot_pred_steps = 0.0f32;
    let mut mh_acc: Option<Tensor<1>> = None;
    let mut mh_steps = 0.0f32;

    let mut pred_raw_list: Vec<Tensor<2>> = Vec::with_capacity(steps);
    let mut ctx_raw_list: Vec<Tensor<2>> = Vec::with_capacity(steps);
    let mut slot_list: Vec<Tensor<3>> = Vec::with_capacity(steps);
    let mut progress_list: Vec<Tensor<2>> = Vec::with_capacity(steps);
    let mut prev_ctx: Option<Tensor<2>> = None;
    let mut prev_pred_next_slots: Option<Tensor<3>> = None;
    let mut prev_particle_slots_and_pi: Option<(Tensor<4>, Tensor<2>)> = None;

    let min_ep_len = episodes
        .iter()
        .map(|e| e.sensory_vecs.len())
        .min()
        .unwrap_or(0);
    let b = episodes.len();
    let k = model.num_slots().max(1);
    let max_ent = model.max_entities().max(1);
    let mut refine_loss_acc: Option<Tensor<1>> = None;
    let mut refine_steps = 0.0f32;

    for t in chunk_start..chunk_end {
        let (entities_t, entity_mask_t) =
            build_entity_batch_tensors(episodes, t, dim, max_ent, device);
        let memory_t = build_batch_matrix(episodes, |ep| &ep.memory_vecs[t], dim, device);
        let target_next_t = build_batch_matrix(episodes, |ep| &ep.sensory_vecs[t + 1], dim, device);
        let ctx_target_t = build_batch_matrix(episodes, |ep| &ep.context_targets[t], dim, device);
        let (mask_t, mask_count) = build_mask_tensor(episodes, t, device);
        let action_t = build_action_tensor_if_present(episodes, t, device);

        let min_ts = cfg.min_think_steps.max(1);
        let max_ts = cfg.max_think_steps.max(min_ts);
        let think_steps = if max_ts > min_ts && t + 1 == chunk_end {
            let mix = step_seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add((t as u64).wrapping_mul(1442695040888963407));
            min_ts + ((mix >> 32) as usize % (max_ts - min_ts + 1))
        } else {
            min_ts
        };

        let slots_before = slots.clone();
        let out = model.forward_step_batched_entities_with_think_steps(
            slots,
            entities_t.clone(),
            entity_mask_t.clone(),
            memory_t.clone(),
            action_t.clone(),
            None,
            None,
            think_steps,
            cfg.truncate_grad_last_k,
        );
        slots = out.next_slots.clone();

        // Depth-refinement hinge (`Huginn` `R-089`): on deeper recurrent steps (`T >= 3`) at
        // the end of a chunk, nudge `T >= 3` predictions to beat detached `T = 1` predictions.
        if cfg.lambda_think_refine > 0.0
            && think_steps >= 3
            && t + 1 == chunk_end
            && mask_count > 0.5
        {
            let out_t1 = model.forward_step_batched_entities_with_think_steps(
                slots_before.detach(),
                entities_t,
                entity_mask_t,
                memory_t,
                action_t.clone(),
                None,
                None,
                1,
                0,
            );
            let cos_t1 = (out_t1.pred_next.detach() * target_next_t.clone()).sum_dim(1);
            let loss_t1 = cos_t1.mul_scalar(-1.0).add_scalar(1.0);
            let cos_deep = (out.pred_next.clone() * target_next_t.clone()).sum_dim(1);
            let loss_deep = cos_deep.mul_scalar(-1.0).add_scalar(1.0);
            let margin_hinge = (activation::relu(loss_deep - loss_t1 + 0.02) * mask_t.clone())
                .sum()
                .div_scalar(mask_count);
            refine_loss_acc = Some(match refine_loss_acc {
                Some(acc) => acc + margin_hinge,
                None => margin_hinge,
            });
            refine_steps += 1.0;
        }

        if cfg.lambda_slot_pred > 0.0 {
            if let Some(prev_ps) = prev_pred_next_slots {
                let pred_n = l2_normalize_rows(prev_ps.reshape([b * k, dim]), dim);
                let targ_n =
                    l2_normalize_rows(out.next_slots.clone().detach().reshape([b * k, dim]), dim);
                let step_sp = (pred_n * targ_n)
                    .sum_dim(1)
                    .mul_scalar(-1.0)
                    .add_scalar(1.0)
                    .mean();
                slot_pred_acc = Some(match slot_pred_acc {
                    Some(acc) => acc + step_sp,
                    None => step_sp,
                });
                slot_pred_steps += 1.0;
            }
        }
        prev_pred_next_slots = Some(out.pred_next_slots.clone());

        if mask_count > 0.5 {
            // 2 independent Engression noise draws per discrete branch (`4 x 2 = 8` samples in 1 batched matmul).
            let nb = model.num_branches().max(1);
            let m_draws = 2usize;
            let m_total = nb * m_draws;
            let mut b_idx_v = Vec::with_capacity(b * m_total);
            for _ in 0..b {
                for br in 0..nb {
                    for _ in 0..m_draws {
                        b_idx_v.push(br as i32);
                    }
                }
            }
            let b_idx_t = Tensor::<2, Int>::from_data(
                TensorData::new(b_idx_v, [b, m_total]),
                device,
            );
            let xi_t = deterministic_gaussian_noise(
                step_seed.wrapping_add((t as u64).wrapping_mul(7919)),
                b,
                m_total,
                crate::model::CHANCE_NOISE_DIM,
                device,
            );
            let particle_slots = model.sample_chance_particles(&out.next_slots, 1.0, &b_idx_t, &xi_t);
            let particle_vecs = l2_normalize_rows(
                particle_slots
                    .clone()
                    .mean_dim(2)
                    .reshape([b * m_total, dim]),
                dim,
            )
            .reshape([b, m_total, dim]);
            let pi_exp = out
                .branch_pi
                .clone()
                .unsqueeze_dim::<3>(2)
                .repeat_dim(2, m_draws)
                .reshape([b, m_total])
                .div_scalar(m_draws as f32);
            let v_diff = prev_particle_slots_and_pi
                .as_ref()
                .map(|(prev_ps, prev_pi)| {
                    compute_slot_gram_variogram(prev_ps, &out.next_slots.clone().detach(), prev_pi)
                });
            let (step_pred_raw, step_disp) = compute_mixture_variogram_energy_score_loss(
                particle_vecs.clone(),
                pi_exp.clone(),
                target_next_t.clone(),
                mask_t.clone(),
                mask_count,
                Some(out.branch_pi.clone()),
                v_diff,
            );
            // Secondary Energy Score over `progress_head[32]` coordinates (`M146-4` Spec #2b).
            let prog_dim = out.progress_coords.dims()[1];
            let p_prog = l2_normalize_rows(
                model.project_progress_coords(particle_vecs.reshape([b * m_total, dim])),
                prog_dim,
            )
            .reshape([b, m_total, prog_dim]);
            let t_prog = l2_normalize_rows(
                model.project_progress_coords(target_next_t.clone()),
                prog_dim,
            );
            let (es_prog, _) = compute_mixture_variogram_energy_score_loss(
                p_prog,
                pi_exp.clone(),
                t_prog,
                mask_t.clone(),
                mask_count,
                None,
                None,
            );
            let step_pred = step_pred_raw + es_prog.mul_scalar(0.25);
            prev_particle_slots_and_pi = Some((particle_slots, pi_exp));
            pred_loss_acc = Some(match pred_loss_acc {
                Some(acc) => acc + step_pred,
                None => step_pred,
            });
            disp_acc = Some(match disp_acc {
                Some(acc) => acc + step_disp,
                None => step_disp,
            });
            active_pred_steps += 1.0;
        }

        // Multi-horizon continuous physical-time RoPE conditioning (`R-387`) + Variogram Energy Score.
        if cfg.lambda_multi_horizon > 0.0 {
            let full_mask = Tensor::<2>::ones([b, 1], device);
            let mut prev_disp = out.aleatoric_spread.clone();
            for dt in [2usize, 4, 8] {
                if t + dt >= min_ep_len {
                    continue;
                }
                let (_, _, branches_dt, _, _, pi_dt, alea_dt, _) =
                    model.predict_mixture_chance(&out.next_slots, dt as f32, None);
                let target_dt = build_horizon_target_matrix(episodes, t + dt, dim, device);
                let (loss_dt, _) = compute_mixture_variogram_energy_score_loss(
                    branches_dt,
                    pi_dt.clone(),
                    target_dt,
                    full_mask.clone(),
                    b as f32,
                    Some(pi_dt),
                    None,
                );
                let mono_hinge =
                    activation::relu(prev_disp.detach().add_scalar(0.025) - alea_dt.clone()).mean();
                let term = loss_dt + mono_hinge * 0.35;
                mh_acc = Some(match mh_acc {
                    Some(acc) => acc + term,
                    None => term,
                });
                mh_steps += 1.0;
                prev_disp = alea_dt;
            }
        }

        // Open-loop multi-step **committed particle** rollout (`M146-4`, zero centroid averaging!).
        if cfg.open_loop_horizon >= 2 && cfg.lambda_open_loop > 0.0 && t + 2 < min_ep_len {
            let (mask_h2, mask_h2_count) = build_mask_tensor(episodes, t + 1, device);
            if mask_h2_count > 0.5 {
                let target_h2 =
                    build_batch_matrix(episodes, |ep| &ep.sensory_vecs[t + 2], dim, device);
                let mem_h1 =
                    build_batch_matrix(episodes, |ep| &ep.memory_vecs[t + 1], dim, device);
                let act_h1 = build_action_tensor_if_present(episodes, t + 1, device);
                // Sample a committed discrete branch index from `branch_pi` (never average branches!).
                let nb = model.num_branches().max(1);
                let pi_cpu = out
                    .branch_pi
                    .clone()
                    .try_into_data()
                    .ok()
                    .and_then(|d| d.try_to_vec::<f32>().ok())
                    .unwrap_or_else(|| vec![1.0 / nb as f32; b * nb]);
                let mut rng_st = step_seed.wrapping_add((t as u64).wrapping_mul(1315423911));
                let mut picked_idx = Vec::with_capacity(b);
                for bi in 0..b {
                    let u = (((next_u64(&mut rng_st) >> 11) as f64) / ((1u64 << 53) as f64)) as f32;
                    let mut cdf = 0.0f32;
                    let mut choice = nb - 1;
                    for k_i in 0..nb {
                        cdf += pi_cpu.get(bi * nb + k_i).copied().unwrap_or(0.0).max(0.0);
                        if u <= cdf {
                            choice = k_i;
                            break;
                        }
                    }
                    picked_idx.push(choice as i32);
                }
                let idx_t = Tensor::<2, Int>::from_data(TensorData::new(picked_idx, [b, 1]), device);
                let xi_ol = deterministic_gaussian_noise(
                    step_seed.wrapping_add((t as u64).wrapping_mul(10007)),
                    b,
                    1,
                    crate::model::CHANCE_NOISE_DIM,
                    device,
                );
                let committed_slots = model
                    .sample_chance_particles(&out.next_slots, 1.0, &idx_t, &xi_ol)
                    .squeeze_dim::<3>(1);
                let committed_obs_raw = l2_normalize_rows(
                    committed_slots.clone().mean_dim(1).reshape([b, dim]),
                    dim,
                );
                // Soft Modern-Hopfield multi-well attraction at `h=1` (`M146-4` Spec #3).
                let mem_h1_norm = l2_normalize_rows(mem_h1.clone(), dim);
                let well_sim = (committed_obs_raw.clone() * mem_h1_norm.clone())
                    .sum_dim(1)
                    .reshape([b, 1]);
                let well_active = well_sim.sub_scalar(0.55).mul_scalar(1e4).clamp(0.0, 1.0);
                let snapped_obs = l2_normalize_rows(
                    committed_obs_raw.clone().mul_scalar(0.80) + mem_h1_norm.mul_scalar(0.20),
                    dim,
                );
                let well_gate = well_active.repeat_dim(1, dim);
                let committed_obs = snapped_obs * well_gate.clone()
                    + committed_obs_raw * well_gate.mul_scalar(-1.0).add_scalar(1.0);
                let ol_out = model.forward_step_batched_with_action(
                    committed_slots,
                    committed_obs,
                    mem_h1,
                    act_h1,
                );
                let (step_ol, _) = compute_mixture_variogram_energy_score_loss(
                    ol_out.pred_branches,
                    ol_out.branch_pi.clone(),
                    target_h2,
                    mask_h2,
                    mask_h2_count,
                    Some(ol_out.branch_pi),
                    None,
                );
                open_loop_acc = Some(match open_loop_acc {
                    Some(acc) => acc + step_ol,
                    None => step_ol,
                });
                open_loop_steps += 1.0;
            }
        }

        // Training-only inverse dynamics (`AC-MTM` 2608.17542) predicting `action_t` from `(ctx_{t-1}, ctx_t)`.
        if let (Some(head), Some(act), Some(p_ctx)) = (inv_dyn, action_t, prev_ctx.as_ref()) {
            if mask_count > 0.5 {
                let logits = head.forward_logits(p_ctx.clone(), out.context_state.clone());
                let target_probs = activation::softmax(act.mul_scalar(6.0), 1);
                let log_probs = activation::log_softmax(logits, 1);
                let step_inv = ((target_probs * log_probs).sum_dim(1).mul_scalar(-1.0) * mask_t)
                    .sum()
                    .div_scalar(mask_count);
                inv_dyn_acc = Some(match inv_dyn_acc {
                    Some(acc) => acc + step_inv,
                    None => step_inv,
                });
                inv_dyn_steps += 1.0;
            }
        }

        let cos_ctx = (out.context_state.clone() * ctx_target_t).sum_dim(1);
        let step_ctx = cos_ctx.mul_scalar(-1.0).add_scalar(1.0).mean();
        ctx_loss_acc = Some(match ctx_loss_acc {
            Some(acc) => acc + step_ctx,
            None => step_ctx,
        });

        prev_ctx = Some(out.context_state);
        pred_raw_list.push(out.pred_raw);
        ctx_raw_list.push(out.context_raw);
        slot_list.push(out.next_slots);
        progress_list.push(out.progress_coords);
    }

    let pred_loss = match pred_loss_acc {
        Some(acc) if active_pred_steps > 0.5 => acc.div_scalar(active_pred_steps),
        _ => Tensor::<1>::zeros([1], device),
    };
    let ctx_loss = match ctx_loss_acc {
        Some(acc) if steps > 0 => acc.div_scalar(steps as f32),
        _ => Tensor::<1>::zeros([1], device),
    };
    let disp_mean = match disp_acc {
        Some(acc) if active_pred_steps > 0.5 => acc.div_scalar(active_pred_steps),
        _ => Tensor::<1>::zeros([1], device),
    };
    let open_loop_loss = match open_loop_acc {
        Some(acc) if open_loop_steps > 0.5 => acc.div_scalar(open_loop_steps),
        _ => Tensor::<1>::zeros([1], device),
    };
    let inv_dyn_loss = match inv_dyn_acc {
        Some(acc) if inv_dyn_steps > 0.5 => acc.div_scalar(inv_dyn_steps),
        _ => Tensor::<1>::zeros([1], device),
    };
    let slot_pred_loss = match slot_pred_acc {
        Some(acc) if slot_pred_steps > 0.5 => acc.div_scalar(slot_pred_steps),
        _ => Tensor::<1>::zeros([1], device),
    };
    let multi_horizon_loss = match mh_acc {
        Some(acc) if mh_steps > 0.5 => acc.div_scalar(mh_steps),
        _ => Tensor::<1>::zeros([1], device),
    };

    let progress_loss = if cfg.lambda_progress > 0.0 && progress_list.len() >= 2 {
        let mut prog_acc: Option<Tensor<1>> = None;
        let mut prog_pairs = 0.0f32;
        for lag in [1usize, 2, 4] {
            if progress_list.len() <= lag {
                continue;
            }
            let target_fwd = 0.15 * (1.0 + lag as f32).ln();
            for i in 0..(progress_list.len() - lag) {
                let d_fwd = quasimetric_from_coords(
                    progress_list[i].clone(),
                    progress_list[i + lag].clone(),
                );
                let d_bwd = quasimetric_from_coords(
                    progress_list[i + lag].clone(),
                    progress_list[i].clone(),
                );
                let order_hinge = activation::relu(d_fwd.clone() - d_bwd + 0.45).mean();
                let fwd_cal = (d_fwd - target_fwd).square().mean();
                let pair_loss = order_hinge + fwd_cal * 0.5;
                prog_acc = Some(match prog_acc {
                    Some(acc) => acc + pair_loss,
                    None => pair_loss,
                });
                prog_pairs += 1.0;
            }
        }
        let all_prog = Tensor::cat(progress_list.clone(), 0);
        let reg = all_prog.square().mean().mul_scalar(0.005);
        match prog_acc {
            Some(acc) if prog_pairs > 0.5 => acc.div_scalar(prog_pairs) + reg,
            _ => reg,
        }
    } else {
        Tensor::<1>::zeros([1], device)
    };

    let all_pred_raw = Tensor::cat(pred_raw_list, 0);
    let all_ctx_raw = Tensor::cat(ctx_raw_list, 0);
    let all_slots = Tensor::cat(slot_list, 0);

    let slot_div_loss = compute_slot_diversity_loss(all_slots.clone());
    let s_p = compute_subspace_sigreg_loss(
        all_pred_raw.clone(),
        cfg.sigreg_slices,
        4001u64.wrapping_add(step_seed.wrapping_mul(131)),
    );
    let s_c = compute_subspace_sigreg_loss(
        all_ctx_raw.clone(),
        cfg.sigreg_slices,
        7001u64.wrapping_add(step_seed.wrapping_mul(131)),
    );
    let anti_collapse = ((s_p + s_c) * 0.5) * cfg.lambda_sigreg;

    let refine_loss = match refine_loss_acc {
        Some(acc) if refine_steps > 0.5 => acc.div_scalar(refine_steps),
        _ => Tensor::<1>::zeros([1], device),
    };

    let total_loss = pred_loss.clone() * cfg.lambda_pred
        + ctx_loss.clone() * cfg.lambda_ctx
        + anti_collapse
        + slot_div_loss * cfg.lambda_slot_div
        + open_loop_loss.clone() * cfg.lambda_open_loop
        + inv_dyn_loss.clone() * cfg.lambda_inv_dyn
        + slot_pred_loss.clone() * cfg.lambda_slot_pred
        + multi_horizon_loss.clone() * cfg.lambda_multi_horizon
        + progress_loss.clone() * cfg.lambda_progress
        + refine_loss * cfg.lambda_think_refine;

    BpttChunkOutputs {
        total_loss,
        pred_loss,
        ctx_loss,
        all_pred_raw,
        all_ctx_raw,
        all_slots,
        next_slots: slots,
        disp_mean,
        open_loop_loss,
        inv_dyn_loss,
        slot_pred_loss,
        multi_horizon_loss,
        progress_loss,
        progress_seq: progress_list,
    }
}

/// Evaluates a trained [`WorkspaceModel`] on held-out episodes without autodiff, returning
/// `(val_pred_loss, val_ctx_loss, JepaDiagnostics)`.
pub fn evaluate_world_model(
    model: &WorkspaceModel,
    ws_cfg: &WorkspaceConfig,
    val_episodes: &[WorldEpisode],
    cfg: &JepaTrainConfig,
    device: &Device,
) -> Result<(f32, f32, JepaDiagnostics), WorkspaceError> {
    let min_len = validate_episodes(val_episodes, ws_cfg.dim)?;
    let infer_device = device.clone().without_autodiff();
    let valid_model = model.clone().valid().to_device(&infer_device);
    let k = ws_cfg.num_slots.max(1);
    let d = ws_cfg.dim;

    let mut pred_acc = Tensor::<1>::zeros([1], &infer_device);
    let mut ctx_acc = Tensor::<1>::zeros([1], &infer_device);
    let mut batch_count = 0usize;
    let mut ctx_batches: Vec<Tensor<2>> = Vec::new();
    let mut slot_batches: Vec<Tensor<3>> = Vec::new();
    let mut disp_acc = Tensor::<1>::zeros([1], &infer_device);
    let mut ol_acc = Tensor::<1>::zeros([1], &infer_device);
    let mut sp_acc = Tensor::<1>::zeros([1], &infer_device);
    let mut mh_acc = Tensor::<1>::zeros([1], &infer_device);
    let mut prog_acc = Tensor::<1>::zeros([1], &infer_device);
    let mut ord_correct = 0usize;
    let mut ord_total = 0usize;

    for chunk in val_episodes.chunks(cfg.batch_size.max(4)) {
        let ep_refs: Vec<&WorldEpisode> = chunk.iter().collect();
        let b = ep_refs.len();
        let slots = Tensor::<3>::zeros([b, k, d], &infer_device);
        let chunk_out = unroll_bptt_chunk_with_inv(
            &valid_model,
            None,
            &ep_refs,
            slots,
            0,
            min_len - 1,
            d,
            cfg,
            0,
            &infer_device,
        );
        let pred_loss = chunk_out.pred_loss;
        let ctx_loss = chunk_out.ctx_loss;
        let ctx_raw = chunk_out.all_ctx_raw;
        let step_slots = chunk_out.all_slots;
        let disp_t = chunk_out.disp_mean;
        let ol_t = chunk_out.open_loop_loss;

        pred_acc = pred_acc + pred_loss;
        ctx_acc = ctx_acc + ctx_loss;
        disp_acc = disp_acc + disp_t;
        ol_acc = ol_acc + ol_t;
        sp_acc = sp_acc + chunk_out.slot_pred_loss;
        mh_acc = mh_acc + chunk_out.multi_horizon_loss;
        prog_acc = prog_acc + chunk_out.progress_loss;

        for lag in [1usize, 2, 4] {
            if chunk_out.progress_seq.len() <= lag {
                continue;
            }
            for i in 0..(chunk_out.progress_seq.len() - lag) {
                let df = quasimetric_from_coords(
                    chunk_out.progress_seq[i].clone(),
                    chunk_out.progress_seq[i + lag].clone(),
                )
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                let db = quasimetric_from_coords(
                    chunk_out.progress_seq[i + lag].clone(),
                    chunk_out.progress_seq[i].clone(),
                )
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                for (&f_val, &b_val) in df.iter().zip(db.iter()) {
                    ord_total += 1;
                    if f_val < b_val {
                        ord_correct += 1;
                    }
                }
            }
        }

        batch_count += 1;
        ctx_batches.push(ctx_raw);
        slot_batches.push(step_slots);
    }

    let packed_eval = Tensor::cat(
        vec![
            pred_acc, ctx_acc, disp_acc, ol_acc, sp_acc, mh_acc, prog_acc,
        ],
        0,
    )
    .try_into_data()
    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
    .try_to_vec::<f32>()
    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
    let pred_sum = packed_eval.first().copied().unwrap_or(0.0);
    let ctx_sum = packed_eval.get(1).copied().unwrap_or(0.0);
    let disp_sum = packed_eval.get(2).copied().unwrap_or(0.0);
    let ol_sum = packed_eval.get(3).copied().unwrap_or(0.0);
    let sp_sum = packed_eval.get(4).copied().unwrap_or(0.0);
    let mh_sum = packed_eval.get(5).copied().unwrap_or(0.0);
    let prog_sum = packed_eval.get(6).copied().unwrap_or(0.0);

    let denom = batch_count.max(1) as f32;
    let val_pred = pred_sum / denom;
    let val_ctx = ctx_sum / denom;
    let branch_dispersion = disp_sum / denom;
    let open_loop_loss = ol_sum / denom;
    let slot_pred_loss = sp_sum / denom;
    let multi_horizon_loss = mh_sum / denom;
    let progress_loss = prog_sum / denom;
    let progress_order_acc = if ord_total > 0 {
        ord_correct as f32 / ord_total as f32
    } else {
        0.0
    };

    let all_ctx_raw = Tensor::cat(ctx_batches, 0);
    let all_slots = Tensor::cat(slot_batches, 0);
    let [m, _] = all_ctx_raw.dims();

    let sdiv_t = compute_slot_diversity_loss(all_slots.clone());
    let sigreg_t = compute_subspace_sigreg_loss(all_ctx_raw.clone(), cfg.sigreg_slices, 7001);

    let centered = all_ctx_raw.clone() - all_ctx_raw.mean_dim(0);
    let std_t = centered.clone().square().mean_dim(0).add_scalar(1e-4).sqrt();
    let std_vals = std_t
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

    let mut min_dim_std = f32::INFINITY;
    let mut sum_dim_std = 0.0f32;
    for &s in &std_vals {
        if s < min_dim_std {
            min_dim_std = s;
        }
        sum_dim_std += s;
    }
    if !min_dim_std.is_finite() {
        min_dim_std = 0.0;
    }
    let mean_dim_std = sum_dim_std / (std_vals.len().max(1) as f32);

    let off_diag_cov_rms = if m >= 2 && d >= 2 {
        let cov = centered
            .clone()
            .transpose()
            .matmul(centered)
            .div_scalar((m - 1) as f32);
        let eye_d = Tensor::<2>::eye(d, &infer_device);
        let off = cov.clone() - cov * eye_d;
        let mean_sq = off
            .square()
            .sum()
            .div_scalar((d * (d - 1)) as f32)
            .try_into_scalar::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        mean_sq.max(0.0).sqrt()
    } else {
        0.0
    };

    let mean_inter_slot_cos = if k > 1 && m > 0 {
        let norm_slots = l2_normalize_rows(all_slots.reshape([m * k, d]), d).reshape([m, k, d]);
        let gram = norm_slots.clone().matmul(norm_slots.swap_dims(1, 2));
        let eye_k = Tensor::<2>::eye(k, &infer_device).unsqueeze_dim::<3>(0);
        let off_k = gram.clone() - gram * eye_k;
        off_k
            .abs()
            .sum()
            .div_scalar((m * k * (k - 1)) as f32)
            .try_into_scalar::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
    } else {
        0.0
    };

    let diag = JepaDiagnostics {
        slot_div_loss: sdiv_t
            .try_into_scalar::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?,
        min_dim_std,
        mean_dim_std,
        off_diag_cov_rms,
        mean_inter_slot_cos,
        sigreg_loss: sigreg_t
            .try_into_scalar::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?,
        branch_dispersion,
        open_loop_loss,
        inv_dyn_loss: 0.0,
        slot_pred_loss,
        multi_horizon_loss,
        progress_loss,
        progress_order_acc,
    };

    Ok((val_pred, val_ctx, diag))
}

/// Trains [`WorkspaceModel`] self-supervised using Truncated BPTT across chunked continuous
/// episodes paired with pre-normalization Sub-JEPA `SIGReg` anti-collapse regularization,
/// $K=4$ Branch Energy Score prediction, open-loop rollouts, and a training-only inverse-dynamics head.
pub fn train_jepa_bptt(
    model: WorkspaceModel,
    ws_cfg: &WorkspaceConfig,
    train_episodes: &[WorldEpisode],
    val_episodes: &[WorldEpisode],
    cfg: &JepaTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&WorldModelEpochReport),
) -> Result<(WorkspaceModel, Vec<WorldModelEpochReport>), WorkspaceError> {
    if cfg.epochs == 0 || cfg.batch_size == 0 || cfg.chunk_len == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "epochs, batch_size, and chunk_len must be > 0".to_string(),
        ));
    }
    let min_train_len = validate_episodes(train_episodes, ws_cfg.dim)?;
    let _ = validate_episodes(val_episodes, ws_cfg.dim)?;

    let train_device = device.clone().autodiff();
    let k = ws_cfg.num_slots.max(1);
    let d = ws_cfg.dim;
    let mut bundle = JepaTrainBundle {
        workspace: model.valid().to_device(&train_device).train(),
        inv_dyn: InverseDynamicsHead::new(d, ACTION_COND_DIM, &train_device),
    };

    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());

    let mut order: Vec<usize> = (0..train_episodes.len()).collect();
    let mut rng = 0x9e37_79b9_feed_faceu64;
    let mut reports = Vec::with_capacity(cfg.epochs);

    for epoch in 0..cfg.epochs {
        let start = Instant::now();
        let progress = if cfg.epochs <= 1 {
            1.0
        } else {
            epoch as f64 / ((cfg.epochs - 1) as f64)
        };
        let base_lr = cfg.min_lr
            + 0.5
                * (cfg.max_lr - cfg.min_lr)
                * (1.0 + (std::f64::consts::PI * progress).cos());
        let lr = if cfg.max_think_steps > 1 && epoch == 0 {
            cfg.max_lr * 0.35
        } else {
            base_lr
        };

        for i in (1..order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut loss_acc = Tensor::<1>::zeros([1], &train_device);
        let mut pred_acc = Tensor::<1>::zeros([1], &train_device);
        let mut ctx_acc = Tensor::<1>::zeros([1], &train_device);
        let mut inv_acc = Tensor::<1>::zeros([1], &train_device);
        let mut chunk_updates = 0usize;

        for batch_indices in order.chunks(cfg.batch_size) {
            if batch_indices.len() < 2 && order.len() >= 2 {
                continue;
            }
            let batch_eps: Vec<&WorldEpisode> =
                batch_indices.iter().map(|&idx| &train_episodes[idx]).collect();
            let b = batch_eps.len();
            let mut slots = Tensor::<3>::zeros([b, k, d], &train_device);

            for chunk_start in (0..(min_train_len - 1)).step_by(cfg.chunk_len) {
                let chunk_end = (chunk_start + cfg.chunk_len).min(min_train_len - 1);
                if chunk_start > 0 {
                    // Truncated BPTT boundary: carry state forward without backprop through prior chunks.
                    slots = slots.detach();
                }

                let step_seed = (epoch as u64)
                    .wrapping_mul(1009)
                    .wrapping_add(chunk_updates as u64);
                let chunk_out = unroll_bptt_chunk_with_inv(
                    &bundle.workspace,
                    Some(&bundle.inv_dyn),
                    &batch_eps,
                    slots,
                    chunk_start,
                    chunk_end,
                    d,
                    cfg,
                    step_seed,
                    &train_device,
                );
                let total_loss = chunk_out.total_loss;
                let pred_loss = chunk_out.pred_loss;
                let ctx_loss = chunk_out.ctx_loss;
                let inv_loss = chunk_out.inv_dyn_loss;
                slots = chunk_out.next_slots;

                loss_acc = loss_acc + total_loss.clone().detach();
                pred_acc = pred_acc + pred_loss.detach();
                ctx_acc = ctx_acc + ctx_loss.detach();
                inv_acc = inv_acc + inv_loss.detach();
                chunk_updates += 1;

                let grads = total_loss.backward();
                let grad_params = GradientsParams::from_grads(grads, &bundle);
                bundle = optimizer.step(lr, bundle, grad_params);
            }
        }

        let packed_train = Tensor::cat(vec![loss_acc, pred_acc, ctx_acc, inv_acc], 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let loss_sum = packed_train.first().copied().unwrap_or(0.0);
        let pred_sum = packed_train.get(1).copied().unwrap_or(0.0);
        let ctx_sum = packed_train.get(2).copied().unwrap_or(0.0);
        let inv_sum = packed_train.get(3).copied().unwrap_or(0.0);

        let (val_pred_loss, val_ctx_loss, mut diag) =
            evaluate_world_model(&bundle.workspace, ws_cfg, val_episodes, cfg, device)?;

        let denom = chunk_updates.max(1) as f32;
        diag.inv_dyn_loss = inv_sum / denom;
        let report = WorldModelEpochReport {
            epoch: epoch + 1,
            train_loss: loss_sum / denom,
            train_pred_loss: pred_sum / denom,
            train_ctx_loss: ctx_sum / denom,
            val_pred_loss,
            val_ctx_loss,
            diag,
            learning_rate: lr,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
        on_epoch(&report);
        reports.push(report);
    }

    // Discard training-only inverse dynamics head cleanly; zero inference overhead!
    Ok((bundle.workspace, reports))
}

fn resolve_word_vec<'a>(
    memory: &'a AssociativeMemory,
    word: &str,
    hint: Option<neuroaxis_core::PartOfSpeech>,
) -> Option<(ConceptId, &'a [f32])> {
    let en = LanguageTag::en();
    let hits = memory.resolve_lexeme_with_hint(&en, word, hint);
    let &(cid, _) = hits.first()?;
    let emb = memory.concept_embedding(cid)?;
    Some((cid, emb))
}

/// Synthesizes deterministic continuous [`WorldEpisode`] narratives grounded in real
/// [`AssociativeMemory`] concepts, featuring entry utterances, distractor objects, extended
/// `Idle` retention stretches (`10–30` ticks), and mid-episode scene transitions.
#[allow(clippy::too_many_arguments)]
pub fn build_narrative_episodes(
    memory: &AssociativeMemory,
    scenes: &[(&str, &[&str])],
    agents: &[&str],
    motion_verbs: &[&str],
    spatial_preps: &[&str],
    episode_len: usize,
    count: usize,
    seed: u64,
) -> Vec<WorldEpisode> {
    let dim = memory.dim();
    let mut rng = seed.max(1);
    let mut out = Vec::with_capacity(count);
    let valid_scenes: Vec<(&str, &[&str], Vec<f32>)> = scenes
        .iter()
        .filter_map(|&(loc, dist)| {
            let (_, emb) = resolve_word_vec(memory, loc, Some(neuroaxis_core::PartOfSpeech::Noun))?;
            Some((loc, dist, emb.to_vec()))
        })
        .collect();

    if valid_scenes.is_empty() || episode_len < 4 {
        return out;
    }

    let action_verbs = ["saw", "opened"];
    let the_vec = resolve_word_vec(memory, "the", Some(neuroaxis_core::PartOfSpeech::Determiner));

    for ep_idx in 0..count {
        let s1 = ep_idx % valid_scenes.len();
        let s2 = if valid_scenes.len() > 1 {
            (s1 + 1 + ((next_u64(&mut rng) as usize) % (valid_scenes.len() - 1)))
                % valid_scenes.len()
        } else {
            s1
        };

        // Mix full 30+ retention episodes (1/4) with mid/late-episode location switches (3/4).
        let switch_t = if ep_idx % 4 == 0 {
            episode_len + 1
        } else {
            let min_sw = (episode_len / 3).max(4);
            let max_sw = episode_len.saturating_sub(4).max(min_sw + 1);
            let span = (max_sw - min_sw).max(1);
            min_sw + ((next_u64(&mut rng) as usize) % span)
        };

        let mut sensory_vecs = Vec::with_capacity(episode_len);
        let mut sensory_entities = Vec::with_capacity(episode_len);
        let mut memory_vecs = Vec::with_capacity(episode_len);
        let mut context_targets = Vec::with_capacity(episode_len);
        let mut next_active_mask = Vec::with_capacity(episode_len.saturating_sub(1));

        for t in 0..episode_len {
            let in_second = t >= switch_t;
            let scene_idx = if in_second { s2 } else { s1 };
            let (_loc_word, distractors, ref loc_emb) = valid_scenes[scene_idx];
            let local_t = if in_second { t - switch_t } else { t };

            let (sensory_vec, ents, memory_vec) = if local_t == 0 {
                // Entry utterance containing the location concept.
                let agent = agents[(next_u64(&mut rng) as usize) % agents.len()];
                let verb = motion_verbs[(next_u64(&mut rng) as usize) % motion_verbs.len()];
                let prep = spatial_preps[(next_u64(&mut rng) as usize) % spatial_preps.len()];

                let mut parts: Vec<(&[f32], f32)> = Vec::new();
                if let Some((_, e)) = resolve_word_vec(memory, agent, None) {
                    parts.push((e, 0.9));
                }
                if let Some((_, e)) =
                    resolve_word_vec(memory, verb, Some(neuroaxis_core::PartOfSpeech::MotionVerb))
                {
                    parts.push((e, 0.8));
                }
                if let Some((_, e)) = resolve_word_vec(
                    memory,
                    prep,
                    Some(neuroaxis_core::PartOfSpeech::SpatialPreposition),
                ) {
                    parts.push((e, 0.55));
                }
                if let Some((_, e)) = the_vec {
                    parts.push((e, 0.35));
                }
                parts.push((loc_emb.as_slice(), 1.0));
                let sens = blend_unit_vecs(&parts, dim);
                let ents: Vec<Vec<f32>> = parts
                    .iter()
                    .take(MAX_SENSORY_ENTITIES)
                    .map(|&(e, w)| {
                        let scale = w.clamp(0.4, 1.0);
                        e.iter().map(|&v| v * scale).collect()
                    })
                    .collect();

                // On a scene switch, real CognitiveEngine recall still carries the previous scene
                // for 1 tick before the slow slots update; train the gate under that condition too.
                let mem = if in_second {
                    let prev_loc = &valid_scenes[s1].2;
                    blend_unit_vecs(&[(prev_loc.as_slice(), 0.75)], dim)
                } else {
                    let mut mem_parts: Vec<(&[f32], f32)> = Vec::new();
                    for &d_word in distractors.iter().take(2) {
                        if let Some((_, e)) = resolve_word_vec(memory, d_word, None) {
                            mem_parts.push((e, 0.7));
                        }
                    }
                    blend_unit_vecs(&mem_parts, dim)
                };
                (sens, ents, mem)
            } else if !distractors.is_empty() && (local_t == 1 || local_t % 9 == 4) {
                // Non-location action/object utterance inside the current scene.
                let agent = agents[(next_u64(&mut rng) as usize) % agents.len()];
                let verb = action_verbs[(local_t / 9) % action_verbs.len()];
                let obj = distractors[(local_t / 4) % distractors.len()];
                let mut parts: Vec<(&[f32], f32)> = Vec::new();
                if let Some((_, e)) = resolve_word_vec(memory, agent, None) {
                    parts.push((e, 0.85));
                }
                if let Some((_, e)) =
                    resolve_word_vec(memory, verb, Some(neuroaxis_core::PartOfSpeech::Verb))
                {
                    parts.push((e, 0.75));
                }
                if let Some((_, e)) = the_vec {
                    parts.push((e, 0.30));
                }
                if let Some((_, e)) = resolve_word_vec(memory, obj, None) {
                    parts.push((e, 0.95));
                }
                let sens = blend_unit_vecs(&parts, dim);
                let mut ents: Vec<Vec<f32>> = parts
                    .iter()
                    .take(MAX_SENSORY_ENTITIES)
                    .map(|&(e, w)| {
                        let scale = w.clamp(0.4, 1.0);
                        e.iter().map(|&v| v * scale).collect()
                    })
                    .collect();
                if ents.is_empty() {
                    ents.push(sens.clone());
                }
                let mem = if t % 2 == 0 {
                    vec![0.0; dim]
                } else {
                    blend_unit_vecs(&[(loc_emb.as_slice(), 0.45)], dim)
                };
                (sens, ents, mem)
            } else {
                // Idle tick: sensory is zero; memory alternates between zero and weak noise
                // so slow recurrent slots carry the persistent scene.
                let mem = if (next_u64(&mut rng) & 3) == 0 && !distractors.is_empty() {
                    let obj = distractors[(next_u64(&mut rng) as usize) % distractors.len()];
                    resolve_word_vec(memory, obj, None)
                        .map(|(_, e)| l2_normalize(e))
                        .unwrap_or_else(|| vec![0.0; dim])
                } else {
                    vec![0.0; dim]
                };
                (vec![0.0; dim], vec![vec![0.0; dim]], mem)
            };

            sensory_vecs.push(sensory_vec);
            sensory_entities.push(ents);
            memory_vecs.push(memory_vec);
            context_targets.push(loc_emb.clone());
        }

        for t in 0..(episode_len - 1) {
            next_active_mask.push(l2_norm(&sensory_vecs[t + 1]) > 1e-4);
        }

        out.push(WorldEpisode {
            sensory_vecs,
            sensory_entities,
            memory_vecs,
            context_targets,
            next_active_mask,
            action_conds: Vec::new(),
        });
    }

    out
}

fn rank_in_memory(memory: &AssociativeMemory, query: &[f32], target: ConceptId) -> usize {
    let Some(target_emb) = memory.concept_embedding(target) else {
        return usize::MAX;
    };
    let dim = memory.dim();
    if dim == 0 || query.len() != dim || l2_norm(query) <= 1e-4 {
        return usize::MAX;
    }
    let target_sim = cosine_similarity(query, target_emb);
    let mut higher = 0usize;
    let data = memory.embedding_slice_range(0, memory.concept_count());
    for row in data.chunks_exact(dim) {
        if cosine_similarity(query, row) > target_sim + 1e-6 {
            higher += 1;
        }
    }
    higher + 1
}

/// Evaluates 10-, 20-, and 30-epoch contextual retention (plus scene switching) inside a live
/// [`CognitiveEngine`] stream without modifying model weights.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_persistence_probe(
    engine: &mut CognitiveEngine,
    name: &str,
    entry_input: SensoryInput,
    target_concept: ConceptId,
    target_label: &str,
    follow_up_steps: Vec<SensoryInput>,
    switch_step: Option<(SensoryInput, ConceptId, String)>,
) -> Result<PersistenceProbe, WorkspaceError> {
    let target_emb = engine
        .memory()
        .concept_embedding(target_concept)
        .ok_or_else(|| WorkspaceError::InvalidConfig(format!("missing concept {target_concept}")))?
        .to_vec();

    engine.step(entry_input)?;
    let cos_at_1 = cosine_similarity(engine.context_state(), &target_emb);

    let mut cos_at_10 = 0.0;
    let mut cos_at_20 = 0.0;
    let mut cos_at_30 = 0.0;
    let mut top5_at_10 = false;
    let mut top5_at_20 = false;
    let mut top5_at_30 = false;

    for idx in 1..=30usize {
        let input = follow_up_steps
            .get(idx - 1)
            .cloned()
            .unwrap_or(SensoryInput::Idle);
        engine.step(input)?;

        let sim = cosine_similarity(engine.context_state(), &target_emb);
        if idx == 10 {
            cos_at_10 = sim;
            top5_at_10 = rank_in_memory(engine.memory(), engine.context_state(), target_concept) <= 5;
        } else if idx == 20 {
            cos_at_20 = sim;
            top5_at_20 = rank_in_memory(engine.memory(), engine.context_state(), target_concept) <= 5;
        } else if idx == 30 {
            cos_at_30 = sim;
            top5_at_30 = rank_in_memory(engine.memory(), engine.context_state(), target_concept) <= 5;
        }
    }

    let (switch_concept, post_switch_cos, post_switch_top5) =
        if let Some((sw_in, sw_cid, sw_lbl)) = switch_step {
            let sw_emb = engine
                .memory()
                .concept_embedding(sw_cid)
                .ok_or_else(|| WorkspaceError::InvalidConfig(format!("missing switch concept {sw_cid}")))?
                .to_vec();
            engine.step(sw_in)?;
            let mut best_sim = cosine_similarity(engine.context_state(), &sw_emb);
            let mut best_top5 = rank_in_memory(engine.memory(), engine.context_state(), sw_cid) <= 5;
            // Allow up to 2 post-switch stream ticks for working memory & recall to settle.
            for _ in 0..2 {
                engine.step(SensoryInput::Idle)?;
                let s = cosine_similarity(engine.context_state(), &sw_emb);
                let t5 = rank_in_memory(engine.memory(), engine.context_state(), sw_cid) <= 5;
                if s > best_sim {
                    best_sim = s;
                }
                best_top5 |= t5;
            }
            (Some((sw_cid, sw_lbl)), Some(best_sim), Some(best_top5))
        } else {
            (None, None, None)
        };

    Ok(PersistenceProbe {
        name: name.to_string(),
        target_concept,
        target_label: target_label.to_string(),
        switch_concept,
        cos_at_1,
        cos_at_10,
        cos_at_20,
        cos_at_30,
        top5_at_10,
        top5_at_20,
        top5_at_30,
        post_switch_cos,
        post_switch_top5,
    })
}

impl WorldEpisode {
    /// Converts a `HIRO` hindsight-relabeled `JEPA-1` transition segment (`M54`/`M55`, `R-085`)
    /// into a stationary `JEPA-2` [`WorldEpisode`] in the `hub_dim` (`512d`) latent space.
    pub fn from_hiro_transitions(
        transitions: &[crate::jepa1::Jepa1Transition],
        codebook: &neuroaxis_core::GroundedGoalCodebook,
        hub_dim: usize,
    ) -> Option<Self> {
        if transitions.len() < 2 || hub_dim == 0 {
            return None;
        }
        let achieved_64 = codebook.snap_for_hiro(&transitions.last()?.z_next);
        let lift_64_to_hub = |v64: &[f32; neuroaxis_core::JEPA1_LATENT_DIM]| -> Vec<f32> {
            let mut out = vec![0.0f32; hub_dim];
            for (i, dst) in out.iter_mut().enumerate() {
                let b = i % neuroaxis_core::JEPA1_LATENT_DIM;
                let blk = i / neuroaxis_core::JEPA1_LATENT_DIM;
                let sign = if ((b + blk) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                *dst = sign * v64[b];
            }
            l2_normalize(&out)
        };
        let goal_hub = lift_64_to_hub(&achieved_64);
        let mut sensory_vecs = Vec::with_capacity(transitions.len());
        let mut memory_vecs = Vec::with_capacity(transitions.len());
        let mut context_targets = Vec::with_capacity(transitions.len());
        let mut next_active_mask = Vec::with_capacity(transitions.len());
        let mut action_conds = Vec::with_capacity(transitions.len());
        for (idx, tr) in transitions.iter().enumerate() {
            let s = lift_64_to_hub(&tr.z_t);
            sensory_vecs.push(s.clone());
            memory_vecs.push(goal_hub.clone());
            context_targets.push(goal_hub.clone());
            next_active_mask.push(idx + 1 < transitions.len());
            action_conds.push(tr.action.to_vec());
        }
        Some(Self {
            sensory_vecs,
            sensory_entities: Vec::new(),
            memory_vecs,
            context_targets,
            next_active_mask,
            action_conds,
        })
    }
}

/// Enriches base narrative episodes with leak-free `JEPA-2 Core v3` episodes (`M55`):
/// 1. Base WordNet/ConceptNet narrative episodes (passed in from caller),
/// 2. Multi-topic `16`-entity interleaved slot-retention episodes (`4` topics × `4` entities),
/// 3. ConceptNet 5.7.0 (`conceptnet_commonsense_en.tsv`) premise→consequence structured
///    `[M <= 16, 512]` episodes encoded via the **frozen** `ContextualTextEncoder` (zero eval overlap).
#[allow(clippy::too_many_arguments)]
pub fn build_core_v3_episodes(
    memory: &AssociativeMemory,
    mut train_eps: Vec<WorldEpisode>,
    mut val_eps: Vec<WorldEpisode>,
    contextual_text: Option<&neuroaxis_grounding::ContextualTextV2Handle>,
    word_lookup: Option<&std::collections::HashMap<String, Vec<f32>>>,
    ckpt_dir: &std::path::Path,
    dim: usize,
    device: &Device,
) -> (Vec<WorldEpisode>, Vec<WorldEpisode>) {
    let ep_len = train_eps
        .first()
        .map(|e| e.sensory_vecs.len())
        .unwrap_or(16)
        .max(10);
    let mut rng = 0x55C0_AE30u64;
    let mut next_usize = |bound: usize| -> usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        if bound == 0 {
            0
        } else {
            ((rng >> 32) as usize) % bound
        }
    };

    // Collect grounded concept vectors for multi-topic 16-entity retention episodes.
    let concept_vecs: Vec<Vec<f32>> = memory
        .concept_order()
        .iter()
        .copied()
        .filter(|&id| !memory.is_quarantined(id))
        .filter_map(|id| memory.concept_embedding(id))
        .filter(|e| e.len() == dim && l2_norm(e) > 0.5)
        .take(2048)
        .map(l2_normalize)
        .collect();

    // 2. Multi-topic 16-entity interleaved retention episodes matching `ep_len`.
    if concept_vecs.len() >= 64 {
        let build_mt = |count: usize, is_val: bool, next_u: &mut dyn FnMut(usize) -> usize| -> Vec<WorldEpisode> {
            let mut out = Vec::with_capacity(count);
            let pool_start = if is_val { concept_vecs.len() / 2 } else { 0 };
            let pool_len = (concept_vecs.len() / 2).max(32);
            for _ in 0..count {
                let mut topics: Vec<Vec<Vec<f32>>> = Vec::with_capacity(4);
                let mut topic_means: Vec<Vec<f32>> = Vec::with_capacity(4);
                for _ in 0..4 {
                    let mut ents = Vec::with_capacity(4);
                    let mut mean = vec![0.0f32; dim];
                    for _ in 0..4 {
                        let v = &concept_vecs[pool_start + next_u(pool_len)];
                        ents.push(v.clone());
                        for (m, &x) in mean.iter_mut().zip(v.iter()) {
                            *m += x;
                        }
                    }
                    topics.push(ents);
                    topic_means.push(l2_normalize(&mean));
                }
                let mut sensory_vecs = Vec::with_capacity(ep_len);
                let mut sensory_entities = Vec::with_capacity(ep_len);
                let mut memory_vecs = Vec::with_capacity(ep_len);
                let mut context_targets = Vec::with_capacity(ep_len);
                let mut next_active_mask = Vec::with_capacity(ep_len);
                let base_sched = [0usize, 1, 2, 3, 0, 2, 1, 3];
                for step_idx in 0..ep_len {
                    let tid = base_sched[step_idx % base_sched.len()];
                    let next_tid = base_sched[(step_idx + 1) % base_sched.len()];
                    let mut step_ents = Vec::new();
                    if step_idx < 4 {
                        for prev_topic in topics.iter().take(step_idx + 1) {
                            step_ents.extend(prev_topic.iter().cloned());
                        }
                    } else {
                        step_ents.extend(topics[tid].iter().cloned());
                        step_ents.push(topic_means[next_tid].clone());
                    }
                    sensory_vecs.push(topic_means[tid].clone());
                    sensory_entities.push(step_ents);
                    memory_vecs.push(topic_means[tid].clone());
                    context_targets.push(topic_means[tid].clone());
                    next_active_mask.push(step_idx + 1 < ep_len);
                }
                out.push(WorldEpisode {
                    sensory_vecs,
                    sensory_entities,
                    memory_vecs,
                    context_targets,
                    next_active_mask,
                    action_conds: Vec::new(),
                });
            }
            out
        };
        train_eps.extend(build_mt(120, false, &mut next_usize));
        val_eps.extend(build_mt(24, true, &mut next_usize));
    }

    // 3. Leak-free ConceptNet 5.7.0 premise -> consequence structured [M <= 16, 512] episodes
    //    encoded in 128-item chunks purely via frozen ContextualTextEncoder.
    let cn_tsv = ckpt_dir.join("conceptnet_commonsense_en.tsv");
    if let (Some(ctx_enc), true) = (contextual_text, cn_tsv.is_file()) {
        if let Ok(raw) = std::fs::read_to_string(&cn_tsv) {
            let mut pairs: Vec<(String, String)> = Vec::new();
            let mut matched_seen = 0usize;
            for line in raw.lines() {
                let mut cols = line.split('\t');
                let (Some(code), Some(subj), Some(obj)) = (cols.next(), cols.next(), cols.next())
                else {
                    continue;
                };
                if !matches!(code, "1" | "2" | "3" | "5" | "6" | "7" | "8") {
                    continue;
                }
                if subj.len() < 3 || obj.len() < 3 {
                    continue;
                }
                matched_seen += 1;
                if !matched_seen.is_multiple_of(4) {
                    continue;
                }
                let premise = match code {
                    "3" => format!("{subj} causes"),
                    "2" => format!("{subj} is used for"),
                    "6" => format!("{subj} requires"),
                    "5" => format!("{subj} can"),
                    "7" => format!("{subj} involves"),
                    "8" => format!("{subj} is motivated by"),
                    _ => format!("{subj} is located at"),
                };
                pairs.push((premise, obj.to_string()));
                if pairs.len() >= 1200 {
                    break;
                }
            }
            let pairs_per_ep = (ep_len / 2).max(2);
            if pairs.len() >= pairs_per_ep * 4 {
                let infer_dev = device.clone().without_autodiff();
                let _lut = word_lookup;
                let mut p_toks_all = Vec::with_capacity(pairs.len());
                let mut p_vecs_all = Vec::with_capacity(pairs.len());
                let mut t_vecs_all = Vec::with_capacity(pairs.len());
                let mut enc_ok = true;
                for ch in pairs.chunks(128) {
                    let ps: Vec<String> = ch.iter().map(|(p, _)| p.clone()).collect();
                    let ts: Vec<String> = ch.iter().map(|(_, t)| t.clone()).collect();
                    let mut pt_ok = true;
                    let mut pt_batch: Vec<Vec<(String, Vec<f32>)>> = Vec::with_capacity(ps.len());
                    for p_str in &ps {
                        let words: Vec<String> = p_str.split_whitespace().map(str::to_string).collect();
                        match ctx_enc.encode_token_embeddings(&words, &infer_dev) {
                            Ok(tv) => pt_batch.push(tv),
                            Err(_) => {
                                pt_ok = false;
                                break;
                            }
                        }
                    }
                    match (
                        pt_ok,
                        ctx_enc.encode_sentences_owned(&ps, false, &infer_dev),
                        ctx_enc.encode_sentences_owned(&ts, false, &infer_dev),
                    ) {
                        (true, Ok(pv), Ok(tv)) => {
                            p_toks_all.extend(pt_batch);
                            p_vecs_all.extend(pv);
                            t_vecs_all.extend(tv);
                        }
                        _ => {
                            enc_ok = false;
                            break;
                        }
                    }
                }
                if enc_ok && p_vecs_all.len() == pairs.len() {
                    let mut cn_eps = Vec::new();
                    for chunk_start in (0..pairs.len().saturating_sub(pairs_per_ep)).step_by(pairs_per_ep) {
                        let mut sensory_vecs = Vec::with_capacity(ep_len);
                        let mut sensory_entities = Vec::with_capacity(ep_len);
                        let mut memory_vecs = Vec::with_capacity(ep_len);
                        let mut context_targets = Vec::with_capacity(ep_len);
                        let mut next_active_mask = Vec::with_capacity(ep_len);
                        for k_i in 0..pairs_per_ep {
                            let idx = chunk_start + k_i;
                            let pv = l2_normalize(&p_vecs_all[idx]);
                            let tv = l2_normalize(&t_vecs_all[idx]);
                            let mut ents: Vec<Vec<f32>> = p_toks_all[idx]
                                .iter()
                                .take(neuroaxis_core::MAX_CORE_V3_ENTITIES)
                                .map(|(_, v)| l2_normalize(v))
                                .collect();
                            if ents.is_empty() {
                                ents.push(pv.clone());
                            }
                            sensory_vecs.push(pv.clone());
                            sensory_entities.push(ents);
                            memory_vecs.push(pv);
                            context_targets.push(tv.clone());
                            next_active_mask.push(true);

                            sensory_vecs.push(tv.clone());
                            sensory_entities.push(vec![tv.clone()]);
                            memory_vecs.push(tv.clone());
                            context_targets.push(tv);
                            next_active_mask.push(false);
                        }
                        while sensory_vecs.len() < ep_len {
                            let last_v = sensory_vecs.last().cloned().unwrap_or_else(|| vec![0.0; dim]);
                            sensory_vecs.push(last_v.clone());
                            sensory_entities.push(vec![last_v.clone()]);
                            memory_vecs.push(last_v.clone());
                            context_targets.push(last_v);
                            next_active_mask.push(false);
                        }
                        cn_eps.push(WorldEpisode {
                            sensory_vecs,
                            sensory_entities,
                            memory_vecs,
                            context_targets,
                            next_active_mask,
                            action_conds: Vec::new(),
                        });
                    }
                    let split = (cn_eps.len() * 4) / 5;
                    train_eps.extend(cn_eps.iter().take(split).cloned());
                    val_eps.extend(cn_eps.into_iter().skip(split));
                }
            }
        }
    }

    (train_eps, val_eps)
}

/// Evaluates held-out `16`-entity interleaved `4`-topic slot retention (`Core v2 8 slots` vs
/// `Core v3 16 slots`, `M55`), returning `(mean_recall_cos, mean_topic_separation)`.
pub fn evaluate_multitopic_slot_retention(
    model: &WorkspaceModel,
    memory: &AssociativeMemory,
    device: &Device,
) -> (f32, f32) {
    let dim = model.dim();
    let k_slots = model.num_slots().max(1);
    let max_ent = model.max_entities().max(1);
    let infer_dev = device.clone().without_autodiff();
    let valid = model.clone().valid().to_device(&infer_dev);

    let concept_vecs: Vec<Vec<f32>> = memory
        .concept_order()
        .iter()
        .copied()
        .filter(|&id| !memory.is_quarantined(id))
        .filter_map(|id| memory.concept_embedding(id))
        .filter(|e| e.len() == dim && l2_norm(e) > 0.5)
        .skip(512)
        .take(1024)
        .map(l2_normalize)
        .collect();
    if concept_vecs.len() < 64 {
        return (0.0, 0.0);
    }

    let mut rng = 0xDEAD_BEEF_5500u64;
    let mut next_u = |bound: usize| -> usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 32) as usize) % bound
    };

    let n_trials = 32usize;
    let mut recall_sum = 0.0f32;
    let mut sep_sum = 0.0f32;

    for _ in 0..n_trials {
        let mut topics: Vec<Vec<Vec<f32>>> = Vec::with_capacity(4);
        let mut topic_means: Vec<Vec<f32>> = Vec::with_capacity(4);
        for _ in 0..4 {
            let mut ents = Vec::with_capacity(4);
            let mut mean = vec![0.0f32; dim];
            for _ in 0..4 {
                let v = &concept_vecs[next_u(concept_vecs.len())];
                ents.push(v.clone());
                for (m, &x) in mean.iter_mut().zip(v.iter()) {
                    *m += x;
                }
            }
            topics.push(ents);
            topic_means.push(l2_normalize(&mean));
        }

        // Feed all 16 entities simultaneously (truncated to max_ent = 8 on Core v2, full 16 on Core v3!)
        let mut all_16 = Vec::with_capacity(16);
        for t in &topics {
            all_16.extend(t.iter().cloned());
        }
        let take = all_16.len().min(max_ent);
        let mut flat = Vec::with_capacity(take * dim);
        for v in &all_16[..take] {
            flat.extend_from_slice(v);
        }
        let slots0 = Tensor::<3>::zeros([1, k_slots, dim], &infer_dev);
        let ents_t = Tensor::<3>::from_data(TensorData::new(flat, [1, take, dim]), &infer_dev);
        let mem_t = Tensor::<2>::from_data(TensorData::new(topic_means[0].clone(), [1, dim]), &infer_dev);
        let think = if valid.profile() == crate::model::WorkspaceProfile::CoreV3 {
            4
        } else {
            1
        };
        let out = valid.forward_step_batched_entities_with_think_steps(
            slots0, ents_t, None, mem_t, None, None, None, think, 0,
        );
        if let Ok(slot_vals) = out.next_slots.into_data().try_to_vec::<f32>() {
            // Measure how well the workspace slots preserve ALL 16 entities across all 4 topics
            // (especially topics 2 & 3 which are entities 8..16 truncated on 8-entity Core v2!).
            let mut best_entity_cos_sum = 0.0f32;
            for ent in &all_16 {
                let mut best_c = -1.0f32;
                for s_i in 0..k_slots {
                    let c = cosine_similarity(&slot_vals[s_i * dim..(s_i + 1) * dim], ent);
                    if c > best_c {
                        best_c = c;
                    }
                }
                best_entity_cos_sum += best_c;
            }
            let mean_ent_recall = best_entity_cos_sum / 16.0;
            // Measure topic 3 (entities 12..15) retention specifically vs random distractor!
            let distractor = &concept_vecs[next_u(concept_vecs.len())];
            let mut t3_best = -1.0f32;
            let mut dist_best = -1.0f32;
            for s_i in 0..k_slots {
                let sl = &slot_vals[s_i * dim..(s_i + 1) * dim];
                t3_best = t3_best.max(cosine_similarity(sl, &topic_means[3]));
                dist_best = dist_best.max(cosine_similarity(sl, distractor));
            }
            recall_sum += mean_ent_recall;
            sep_sum += t3_best - dist_best;
        }
    }
    (recall_sum / (n_trials as f32), sep_sum / (n_trials as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::PartOfSpeech;
    use neuroaxis_memory::seed_english_lexicon;

    fn test_scenes() -> Vec<(&'static str, &'static [&'static str])> {
        vec![
            ("kitchen", &["fridge", "water"]),
            ("forest", &["tree", "river", "water"]),
            ("beach", &["ocean", "sand", "wave", "water"]),
            ("ocean", &["wave", "water", "sun"]),
            ("hospital", &["city", "person"]),
            ("city", &["hospital", "place"]),
        ]
    }

    #[test]
    fn sigreg_jepa_bptt_decreases_val_loss_without_collapse() {
        let device = Device::flex();
        device.seed(42);
        let ws_cfg = WorkspaceConfig {
            num_slots: 6,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mem = seed_english_lexicon(ws_cfg.dim);
        let scenes = test_scenes();
        let train_eps = build_narrative_episodes(
            &mem,
            &scenes,
            &["traveler", "he"],
            &["walked", "entered"],
            &["to", "into"],
            32,
            24,
            101,
        );
        let val_eps = build_narrative_episodes(
            &mem,
            &scenes,
            &["maria", "she"],
            &["arrived", "traveled"],
            &["at", "toward"],
            32,
            8,
            202,
        );

        let train_cfg = JepaTrainConfig {
            epochs: 20,
            batch_size: 8,
            chunk_len: 8,
            max_lr: 8e-3,
            min_lr: 1e-3,
            ..JepaTrainConfig::default()
        };
        let raw = WorkspaceModel::new(&ws_cfg, &device);
        let (init_val_pred, init_val_ctx, _) =
            evaluate_world_model(&raw, &ws_cfg, &val_eps, &train_cfg, &device)
                .expect("initial eval succeeds");
        let (_trained, reports) =
            train_jepa_bptt(raw, &ws_cfg, &train_eps, &val_eps, &train_cfg, &device, |_| {})
                .expect("BPTT training succeeds");

        let first = reports.first().unwrap();
        let last = reports.last().unwrap();
        assert!(
            last.val_ctx_loss < init_val_ctx * 0.40 && last.val_ctx_loss < first.val_ctx_loss * 0.80,
            "expected validation context loss to drop substantially: init={init_val_ctx}, first={}, last={}",
            first.val_ctx_loss,
            last.val_ctx_loss
        );
        assert!(
            last.val_pred_loss < init_val_pred * 0.80 && last.val_pred_loss <= first.val_pred_loss + 0.02,
            "expected validation prediction loss to improve substantially: init={init_val_pred}, first={}, last={}",
            first.val_pred_loss,
            last.val_pred_loss
        );
        assert!(
            last.diag.mean_dim_std > 0.40
                && last.diag.min_dim_std > 0.08
                && last.diag.sigreg_loss < 0.05,
            "representation collapse detected under pure Sub-JEPA SIGReg: min_dim_std={}, mean_dim_std={}, sigreg_loss={}, val_pred_loss={}, val_ctx_loss={}",
            last.diag.min_dim_std,
            last.diag.mean_dim_std,
            last.diag.sigreg_loss,
            last.val_pred_loss,
            last.val_ctx_loss
        );
        assert!(
            last.diag.mean_inter_slot_cos < 0.70,
            "slot collapse detected: mean_inter_slot_cos={}",
            last.diag.mean_inter_slot_cos
        );
    }

    #[test]
    fn temporal_context_persists_across_30_epochs_and_switches_on_new_location() {
        let device = Device::flex();
        device.seed(99);
        let ws_cfg = WorkspaceConfig {
            num_slots: 6,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mem = seed_english_lexicon(ws_cfg.dim);
        let scenes = test_scenes();
        let train_eps = build_narrative_episodes(
            &mem,
            &scenes,
            &["traveler", "she", "he", "maria"],
            &["entered", "walked", "arrived"],
            &["into", "to", "toward", "at"],
            34,
            30,
            303,
        );
        let val_eps = build_narrative_episodes(
            &mem,
            &scenes,
            &["maria", "she"],
            &["entered", "walked"],
            &["into", "toward"],
            34,
            6,
            404,
        );

        let train_cfg = JepaTrainConfig {
            epochs: 22,
            batch_size: 8,
            chunk_len: 8,
            max_lr: 8e-3,
            min_lr: 1e-3,
            ..JepaTrainConfig::default()
        };
        let raw = WorkspaceModel::new(&ws_cfg, &device);
        let (trained, _reports) =
            train_jepa_bptt(raw, &ws_cfg, &train_eps, &val_eps, &train_cfg, &device, |_| {})
                .expect("training succeeds");

        let en = LanguageTag::en();
        let kitchen_id = mem
            .resolve_lexeme_with_hint(&en, "kitchen", Some(PartOfSpeech::Noun))[0]
            .0;
        let forest_id = mem
            .resolve_lexeme_with_hint(&en, "forest", Some(PartOfSpeech::Noun))[0]
            .0;

        let mut engine = CognitiveEngine::new(trained, mem, ws_cfg, device);
        let mut follow_up = vec![
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "she opened the fridge".to_string(),
            },
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "she saw water".to_string(),
            },
        ];
        follow_up.extend(std::iter::repeat_n(SensoryInput::Idle, 28));

        let probe = evaluate_persistence_probe(
            &mut engine,
            "kitchen->forest",
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "maria entered the kitchen".to_string(),
            },
            kitchen_id,
            "kitchen",
            follow_up,
            Some((
                SensoryInput::Utterance {
                    lang: en,
                    text: "maria entered the forest".to_string(),
                },
                forest_id,
                "forest".to_string(),
            )),
        )
        .expect("persistence probe succeeds");

        assert!(
            probe.cos_at_10 > 0.45 && probe.top5_at_10,
            "expected kitchen active at t+10: {probe:?}"
        );
        assert!(
            probe.cos_at_20 > 0.45 && probe.top5_at_20,
            "expected kitchen active at t+20: {probe:?}"
        );
        assert!(
            probe.cos_at_30 > 0.45 && probe.top5_at_30,
            "expected kitchen active at t+30: {probe:?}"
        );
        assert!(
            probe.post_switch_cos.unwrap_or(0.0) > 0.45 && probe.post_switch_top5 == Some(true),
            "expected smooth switch to forest: {probe:?}"
        );
    }

    #[test]
    fn sigreg_penalizes_collapsed_constant_batch_and_accepts_gaussian() {
        let device = Device::flex();
        device.seed(123);
        let gauss = Tensor::<2>::random(
            [128, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let collapsed = Tensor::<2>::zeros([128, 32], &device);

        let l_gauss = compute_sigreg_loss(gauss, 32, 777)
            .try_into_scalar::<f32>()
            .unwrap();
        let l_col = compute_sigreg_loss(collapsed, 32, 777)
            .try_into_scalar::<f32>()
            .unwrap();

        assert!(
            l_gauss.is_finite() && l_col.is_finite(),
            "SIGReg losses must be finite"
        );
        assert!(
            l_gauss < 0.03 && l_col > l_gauss * 4.0,
            "expected SIGReg to strongly separate Gaussian ({l_gauss}) from collapsed ({l_col})"
        );
    }

    #[test]
    fn correlated_sigreg_preserves_cross_modal_correlation_without_collapse() {
        let device = Device::flex();
        device.seed(456);
        let rho = 0.65f32;
        let z_a = Tensor::<2>::random(
            [128, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let eps = Tensor::<2>::random(
            [128, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let z_b = z_a.clone().mul_scalar(rho) + eps.mul_scalar((1.0 - rho * rho).sqrt());

        let l_matched = compute_correlated_sigreg_loss(z_a.clone(), z_b, rho, 32, 888)
            .try_into_scalar::<f32>()
            .unwrap();
        let zeros = Tensor::<2>::zeros([128, 32], &device);
        let l_collapsed = compute_correlated_sigreg_loss(z_a, zeros, rho, 32, 888)
            .try_into_scalar::<f32>()
            .unwrap();

        assert!(
            l_matched < 0.04 && l_collapsed > l_matched * 3.0,
            "correlated SIGReg must accept rho-correlated Gaussians ({l_matched}) vs collapsed ({l_collapsed})"
        );
    }

    #[test]
    fn branch_energy_score_separates_bimodal_futures_without_centroid_collapse() {
        let device = Device::flex().autodiff();
        device.seed(789);
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mut model = WorkspaceModel::new(&ws_cfg, &device);
        let mut opt = AdamWConfig::new().with_weight_decay(1e-4).init();

        let cue = deterministic_unit_vec(1001, 32);
        let mode_a = deterministic_unit_vec(2001, 32);
        let mode_b = deterministic_unit_vec(3001, 32);
        let cue_t = Tensor::<2>::from_data(TensorData::new(cue.clone(), [1, 32]), &device)
            .repeat_dim(0, 8);
        let mem_t = cue_t.clone();

        let mut target_flat = Vec::with_capacity(8 * 32);
        for i in 0..8 {
            target_flat.extend_from_slice(if i % 2 == 0 { &mode_a } else { &mode_b });
        }
        let target_t = Tensor::<2>::from_data(TensorData::new(target_flat, [8, 32]), &device);
        let mask_t = Tensor::<2>::ones([8, 1], &device);

        for step in 0..100u64 {
            let slots = Tensor::<3>::zeros([8, 4, 32], &device);
            let out = model.forward_step_batched_with_action(slots, cue_t.clone(), mem_t.clone(), None);
            let noise_b = deterministic_gaussian_noise(
                77 + step,
                8,
                4,
                crate::model::CHANCE_NOISE_DIM,
                &device,
            );
            let (_, _, branches_2, _, _, _, _, _) =
                model.predict_mixture_chance(&out.next_slots, 1.0, Some(&noise_b));
            let sample_vecs = Tensor::cat(vec![out.pred_branches, branches_2], 1); // [8, 8, 32]
            let half_pi = out.branch_pi.clone().mul_scalar(0.5);
            let sample_weights = Tensor::cat(vec![half_pi.clone(), half_pi], 1); // [8, 8]
            let (loss, _) = compute_mixture_variogram_energy_score_loss(
                sample_vecs,
                sample_weights,
                target_t.clone(),
                mask_t.clone(),
                8.0,
                Some(out.branch_pi),
                None,
            );
            let grads = loss.backward();
            let gp = GradientsParams::from_grads(grads, &model);
            model = opt.step(0.02, model, gp);
        }

        let valid = model.valid();
        let out = valid.forward_step_batched_with_action(
            Tensor::<3>::zeros([1, 4, 32], &device),
            Tensor::<2>::from_data(TensorData::new(cue, [1, 32]), &device),
            Tensor::<2>::zeros([1, 32], &device),
            None,
        );
        let disp = out.aleatoric_spread.try_into_scalar::<f32>().unwrap();
        let branches_flat = out
            .pred_branches
            .reshape([neuroaxis_core::NUM_FUTURE_BRANCHES, 32])
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let best_a = branches_flat
            .as_chunks::<32>()
            .0
            .iter()
            .map(|b| cosine_similarity(b, &mode_a))
            .fold(-1.0f32, f32::max);
        let best_b = branches_flat
            .as_chunks::<32>()
            .0
            .iter()
            .map(|b| cosine_similarity(b, &mode_b))
            .fold(-1.0f32, f32::max);

        assert!(
            disp > 0.05 && best_a > 0.65 && best_b > 0.65,
            "expected branches to separate bimodal futures without centroid averaging: disp={disp}, best_a={best_a}, best_b={best_b}"
        );
    }

    #[test]
    fn action_conditioned_inverse_dynamics_learns_transitions() {
        let device = Device::flex();
        device.seed(515);
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let state_vecs: Vec<Vec<f32>> = (0..4)
            .map(|a| deterministic_unit_vec(6100 + (a as u64) * 131, ws_cfg.dim))
            .collect();

        let mut train_eps = Vec::with_capacity(12);
        for ep_idx in 0..12usize {
            let seq_len = 10usize;
            let mut sensory_vecs = Vec::with_capacity(seq_len);
            let mut memory_vecs = Vec::with_capacity(seq_len);
            let mut context_targets = Vec::with_capacity(seq_len);
            let mut action_conds = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let act = (ep_idx + t) % 4;
                let mut one_hot = vec![0.0f32; ACTION_COND_DIM];
                one_hot[act] = 1.0;
                let vec_t = state_vecs[act].clone();
                sensory_vecs.push(vec_t.clone());
                memory_vecs.push(vec_t.clone());
                context_targets.push(vec_t);
                action_conds.push(one_hot);
            }
            train_eps.push(WorldEpisode {
                sensory_vecs,
                sensory_entities: Vec::new(),
                memory_vecs,
                context_targets,
                next_active_mask: vec![true; seq_len - 1],
                action_conds,
            });
        }
        let val_eps = train_eps[..4].to_vec();

        let train_cfg = JepaTrainConfig {
            epochs: 16,
            batch_size: 6,
            chunk_len: 10,
            max_lr: 8e-3,
            min_lr: 1e-3,
            lambda_inv_dyn: 0.8,
            lambda_open_loop: 0.0,
            ..JepaTrainConfig::default()
        };
        let raw = WorkspaceModel::new(&ws_cfg, &device);
        let (trained, reports) =
            train_jepa_bptt(raw, &ws_cfg, &train_eps, &val_eps, &train_cfg, &device, |_| {})
                .expect("action-conditioned BPTT succeeds");

        let first_inv = reports.first().unwrap().diag.inv_dyn_loss;
        let last_inv = reports.last().unwrap().diag.inv_dyn_loss;
        assert!(
            last_inv < first_inv * 0.65,
            "expected inverse dynamics loss to decrease substantially: first={first_inv}, last={last_inv}"
        );

        // Inference still supports action_cond=None with zero extra runtime cost.
        let (_, _, disp_eval) = evaluate_world_model(&trained, &ws_cfg, &val_eps, &train_cfg, &device)
            .expect("eval succeeds");
        assert_eq!(disp_eval.inv_dyn_loss, 0.0);
    }

    #[test]
    fn subspace_sigreg_preserves_gaussian_acceptance_and_varies_by_subspace() {
        let device = Device::flex();
        device.seed(515);
        let gauss = Tensor::<2>::random(
            [128, 64],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let l_s1 = compute_sigreg_loss(gauss.clone(), 32, 101)
            .try_into_scalar::<f32>()
            .unwrap();
        let l_s2 = compute_sigreg_loss(gauss.clone(), 32, 202)
            .try_into_scalar::<f32>()
            .unwrap();
        assert!(l_s1.is_finite() && l_s2.is_finite());
        assert!(
            l_s1 < 0.03 && l_s2 < 0.03,
            "expected Gaussian batch < 0.03 in random subspaces, got l_s1={l_s1}, l_s2={l_s2}"
        );
        assert!(
            (l_s1 - l_s2).abs() > 1e-6,
            "expected distinct random subspace seeds to produce distinct sketches"
        );

        let active_half = Tensor::<2>::random(
            [128, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let zero_half = Tensor::<2>::zeros([128, 32], &device);
        let aniso = Tensor::cat(vec![active_half, zero_half], 1);
        let l_aniso = compute_sigreg_loss(aniso, 32, 101)
            .try_into_scalar::<f32>()
            .unwrap();
        assert!(l_aniso.is_finite());
        assert!(
            l_aniso > l_s1 * 2.0,
            "expected half-collapsed anisotropic batch ({l_aniso}) to exceed isotropic Gaussian ({l_s1}) * 2.0"
        );
    }

    #[test]
    fn core_v2_multi_horizon_dispersion_monotonic_and_quasimetric_asymmetric() {
        let device = Device::flex();
        device.seed(626);
        let ws_cfg = WorkspaceConfig {
            num_slots: 6,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mem = seed_english_lexicon(ws_cfg.dim);
        let scenes = test_scenes();
        let train_eps = build_narrative_episodes(
            &mem,
            &scenes,
            &["traveler", "he"],
            &["walked", "entered"],
            &["to", "into"],
            24,
            24,
            501,
        );
        let val_eps = build_narrative_episodes(
            &mem,
            &scenes,
            &["maria", "she"],
            &["arrived", "traveled"],
            &["at", "toward"],
            24,
            8,
            602,
        );

        let train_cfg = JepaTrainConfig {
            epochs: 18,
            batch_size: 8,
            chunk_len: 8,
            max_lr: 8e-3,
            min_lr: 1e-3,
            ..JepaTrainConfig::default()
        };
        let raw = WorkspaceModel::new(&ws_cfg, &device);
        let (_, _, init_diag) =
            evaluate_world_model(&raw, &ws_cfg, &val_eps, &train_cfg, &device)
                .expect("initial Core v2 eval succeeds");
        let (trained, reports) =
            train_jepa_bptt(raw, &ws_cfg, &train_eps, &val_eps, &train_cfg, &device, |_| {})
                .expect("Core v2 BPTT training succeeds");

        let last = reports.last().unwrap();
        assert!(
            last.diag.slot_pred_loss < init_diag.slot_pred_loss * 0.50
                && last.diag.slot_pred_loss < 0.05,
            "expected per-slot residual prediction loss to drop substantially from untrained init: init={}, last={}",
            init_diag.slot_pred_loss,
            last.diag.slot_pred_loss
        );
        assert!(
            last.diag.progress_order_acc >= 0.85,
            "expected held-out quasimetric ordering accuracy >= 0.85, got {}",
            last.diag.progress_order_acc
        );

        // Verify quasimetric self-distance and directional asymmetry directly on held-out slots.
        let infer_device = device.clone().without_autodiff();
        let valid = trained.valid().to_device(&infer_device);
        let ep_refs: Vec<&WorldEpisode> = val_eps.iter().collect();
        let b = ep_refs.len();
        let slots0 = Tensor::<3>::zeros([b, ws_cfg.num_slots, ws_cfg.dim], &infer_device);
        let (ent0, mask0) =
            build_entity_batch_tensors(&ep_refs, 0, ws_cfg.dim, MAX_SENSORY_ENTITIES, &infer_device);
        let mem0 = build_batch_matrix(&ep_refs, |ep| &ep.memory_vecs[0], ws_cfg.dim, &infer_device);
        let out0 = valid.forward_step_batched_entities(slots0, ent0, mask0, mem0, None, None, None);

        let (ent1, mask1) =
            build_entity_batch_tensors(&ep_refs, 1, ws_cfg.dim, MAX_SENSORY_ENTITIES, &infer_device);
        let mem1 = build_batch_matrix(&ep_refs, |ep| &ep.memory_vecs[1], ws_cfg.dim, &infer_device);
        let out1 = valid.forward_step_batched_entities(
            out0.next_slots.clone(),
            ent1,
            mask1,
            mem1,
            None,
            None,
            None,
        );

        let pooled0 = l2_normalize_rows(
            out0.next_slots.clone().mean_dim(1).reshape([b, ws_cfg.dim]),
            ws_cfg.dim,
        );
        let pooled1 = l2_normalize_rows(
            out1.next_slots.clone().mean_dim(1).reshape([b, ws_cfg.dim]),
            ws_cfg.dim,
        );
        let d_self = valid
            .quasimetric_distance(pooled0.clone(), pooled0.clone())
            .mean()
            .try_into_scalar::<f32>()
            .unwrap();
        let d_uv = valid
            .quasimetric_distance(pooled0.clone(), pooled1.clone())
            .mean()
            .try_into_scalar::<f32>()
            .unwrap();
        let d_vu = valid
            .quasimetric_distance(pooled1, pooled0)
            .mean()
            .try_into_scalar::<f32>()
            .unwrap();
        assert!(d_self < 1e-3, "expected self-distance < 1e-3, got {d_self}");
        assert!(
            (d_uv - d_vu).abs() > 0.05 && d_uv < d_vu,
            "expected asymmetric quasimetric d(u->v) < d(v->u), got d_uv={d_uv}, d_vu={d_vu}"
        );

        // Verify continuous physical-time RoPE modulates dispersion across horizons dt = [1, 2, 4, 8].
        let mut horizon_disps = Vec::new();
        for dt in [1.0f32, 2.0, 4.0, 8.0] {
            let (_, _, _, _, disp) = valid.predict_branches_at_horizon(&out0.next_slots, Some(dt));
            horizon_disps.push(disp.mean().try_into_scalar::<f32>().unwrap());
        }
        assert!(
            horizon_disps.iter().all(|v| v.is_finite())
                && (horizon_disps[0] - horizon_disps[3]).abs() > 1e-4,
            "expected physical-time RoPE to modulate dispersion across dt=[1,2,4,8], got {horizon_disps:?}"
        );
    }

    #[test]
    fn sub_jepa_sigreg_uses_frozen_subspace_partition_and_slot_diversity_is_standalone() {
        let device = Device::flex();
        device.seed(123);
        let d = 32usize;
        let m = 48usize;

        // Isotropic Gaussian samples have much lower SIGReg loss than collapsed constant vectors.
        let iso = Tensor::<2>::random(
            [m, d],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let collapsed = Tensor::<2>::ones([m, d], &device);
        let sig_iso = compute_subspace_sigreg_loss(iso, 32, 11)
            .try_into_scalar::<f32>()
            .unwrap();
        let sig_col = compute_subspace_sigreg_loss(collapsed, 32, 11)
            .try_into_scalar::<f32>()
            .unwrap();
        assert!(sig_iso.is_finite() && sig_col.is_finite());
        assert!(
            sig_iso < sig_col * 0.25,
            "expected isotropic Gaussian SIGReg << collapsed constant: iso={sig_iso}, col={sig_col}"
        );

        // Standalone slot diversity loss: ~0 for orthogonal slots, ~1 for identical slots.
        let mut ortho_flat = vec![0.0f32; 4 * 4 * d];
        for s in 0..4 {
            for k in 0..4 {
                ortho_flat[(s * 4 + k) * d + k] = 1.0;
            }
        }
        let ortho_t = Tensor::<3>::from_data(TensorData::new(ortho_flat, [4, 4, d]), &device);
        let dup_t = Tensor::<3>::ones([4, 4, d], &device);
        let div_ortho = compute_slot_diversity_loss(ortho_t)
            .try_into_scalar::<f32>()
            .unwrap();
        let div_dup = compute_slot_diversity_loss(dup_t)
            .try_into_scalar::<f32>()
            .unwrap();
        assert!(div_ortho < 1e-4, "expected orthogonal slot div ~0, got {div_ortho}");
        assert!(div_dup > 0.95, "expected duplicate slot div ~1, got {div_dup}");
    }

    #[test]
    fn m146_4_core_v3_symmetric_bimodal_fork_zero_chasm_collapse_and_unimodal_calibration() {
        let device = Device::flex().autodiff();
        device.seed(1464);
        let ws_cfg = WorkspaceConfig::core_v3(32);
        let mut model = WorkspaceModel::new(&ws_cfg, &device);
        let mut opt = AdamWConfig::new().with_weight_decay(1e-4).init();

        let c_fork = deterministic_unit_vec(146_101, 32);
        let c_uni = deterministic_unit_vec(146_102, 32);
        let mode_l = deterministic_unit_vec(146_201, 32);
        let mode_r = deterministic_unit_vec(146_202, 32);
        let mode_u = deterministic_unit_vec(146_203, 32);
        let chasm = l2_normalize(&[mode_l.as_slice(), mode_r.as_slice()].iter().fold(
            vec![0.0f32; 32],
            |mut acc, v| {
                for (a, &x) in acc.iter_mut().zip(v.iter()) {
                    *a += x;
                }
                acc
            },
        ));

        let b = 12usize;
        let mut cue_flat = Vec::with_capacity(b * 32);
        let mut tgt_flat = Vec::with_capacity(b * 32);
        for i in 0..8 {
            cue_flat.extend_from_slice(&c_fork);
            tgt_flat.extend_from_slice(if i < 4 { &mode_l } else { &mode_r });
        }
        for _ in 0..4 {
            cue_flat.extend_from_slice(&c_uni);
            tgt_flat.extend_from_slice(&mode_u);
        }
        let cue_t = Tensor::<2>::from_data(TensorData::new(cue_flat, [b, 32]), &device);
        let mem_t = cue_t.clone();
        let tgt_t = Tensor::<2>::from_data(TensorData::new(tgt_flat, [b, 32]), &device);
        let mask_t = Tensor::<2>::ones([b, 1], &device);

        for step in 0..200u64 {
            let slots = Tensor::<3>::zeros([b, 16, 32], &device);
            let out = model.forward_step_batched_with_action(slots, cue_t.clone(), mem_t.clone(), None);
            let nb = model.num_branches();
            let noise_a = deterministic_gaussian_noise(
                4001 + step,
                b,
                nb,
                crate::model::CHANCE_NOISE_DIM,
                &device,
            );
            let noise_b = deterministic_gaussian_noise(
                9001 + step,
                b,
                nb,
                crate::model::CHANCE_NOISE_DIM,
                &device,
            );
            let (_, _, b1, _, _, _, _, _) =
                model.predict_mixture_chance(&out.next_slots, 1.0, Some(&noise_a));
            let (_, _, b2, _, _, _, _, _) =
                model.predict_mixture_chance(&out.next_slots, 1.0, Some(&noise_b));
            let samples = Tensor::cat(vec![b1, b2], 1);
            let half_pi = out.branch_pi.clone().mul_scalar(0.5);
            let weights = Tensor::cat(vec![half_pi.clone(), half_pi], 1);
            let (loss, _) = compute_mixture_variogram_energy_score_loss(
                samples,
                weights,
                tgt_t.clone(),
                mask_t.clone(),
                b as f32,
                Some(out.branch_pi),
                None,
            );
            let gp = GradientsParams::from_grads(loss.backward(), &model);
            let lr = 0.012 * (1.0 - 0.8 * (step as f64 / 200.0));
            model = opt.step(lr, model, gp);
        }

        let valid = model.valid();
        let fork_out = valid.forward_step_batched_with_action(
            Tensor::<3>::zeros([1, 16, 32], &device),
            Tensor::<2>::from_data(TensorData::new(c_fork.clone(), [1, 32]), &device),
            Tensor::<2>::from_data(TensorData::new(c_fork, [1, 32]), &device),
            None,
        );
        let pi_fork = fork_out
            .branch_pi
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let br_fork = fork_out
            .pred_branches
            .reshape([model.num_branches(), 32])
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let mut pi_l = 0.0f32;
        let mut max_l = -1.0f32;
        let mut max_r = -1.0f32;
        for (ki, br) in br_fork.as_chunks::<32>().0.iter().enumerate() {
            let cl = cosine_similarity(br, &mode_l);
            let cr = cosine_similarity(br, &mode_r);
            max_l = max_l.max(cl);
            max_r = max_r.max(cr);
            if cl >= cr {
                pi_l += pi_fork[ki];
            }
        }
        let mut chasm_hits = 0usize;
        let n_rollouts = 128usize;
        let mut rng_st = 0x1464_CAFE_BABEu64;
        let mut pick_idx = Vec::with_capacity(n_rollouts);
        for _ in 0..n_rollouts {
            let u = (((next_u64(&mut rng_st) >> 11) as f64) / ((1u64 << 53) as f64)) as f32;
            let mut cdf = 0.0f32;
            let mut chosen = pi_fork.len() - 1;
            for (ki, &p) in pi_fork.iter().enumerate() {
                cdf += p;
                if u <= cdf {
                    chosen = ki;
                    break;
                }
            }
            pick_idx.push(chosen as i32);
        }
        let idx_t = Tensor::<2, Int>::from_data(TensorData::new(pick_idx, [1, n_rollouts]), &device);
        let xi_t = deterministic_gaussian_noise(
            1464,
            1,
            n_rollouts,
            crate::model::CHANCE_NOISE_DIM,
            &device,
        );
        let p_slots = valid.sample_chance_particles(&fork_out.next_slots, 1.0, &idx_t, &xi_t);
        let p_vecs = l2_normalize_rows(p_slots.mean_dim(2).reshape([n_rollouts, 32]), 32)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        for pv in p_vecs.as_chunks::<32>().0 {
            let cl = cosine_similarity(pv, &mode_l);
            let cr = cosine_similarity(pv, &mode_r);
            let cc = cosine_similarity(pv, &chasm);
            if cc > cl.max(cr) || cl.max(cr) < 0.90 {
                chasm_hits += 1;
            }
        }
        assert_eq!(
            chasm_hits, 0,
            "expected 0/128 chasm collapses, got {chasm_hits} (max_l={max_l:.3}, max_r={max_r:.3}, pi_l={pi_l:.3})"
        );
        assert!(
            max_l >= 0.90 && max_r >= 0.90 && (pi_l - 0.5).abs() <= 0.08,
            "bimodal gate failed: max_l={max_l:.3}, max_r={max_r:.3}, pi_l={pi_l:.3}, pi_fork={pi_fork:?}"
        );

        let uni_out = valid.forward_step_batched_with_action(
            Tensor::<3>::zeros([1, 16, 32], &device),
            Tensor::<2>::from_data(TensorData::new(c_uni.clone(), [1, 32]), &device),
            Tensor::<2>::from_data(TensorData::new(c_uni, [1, 32]), &device),
            None,
        );
        let pi_uni = uni_out
            .branch_pi
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let br_uni = uni_out
            .pred_branches
            .clone()
            .reshape([model.num_branches(), 32])
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let uni_cos: Vec<f32> = br_uni
            .as_chunks::<32>()
            .0
            .iter()
            .map(|b| cosine_similarity(b, &mode_u))
            .collect();
        // Unimodal calibration = pi-mass on the single U-mode (a strictly proper score is
        // invariant to how pi is split among coincident atoms, and the KL(Uniform || pi_bar)
        // anti-dead-branch floor deliberately spreads pi across *coincident* branches).
        let mode_mass_u: f32 = pi_uni
            .iter()
            .zip(uni_cos.iter())
            .filter(|(_, c)| **c >= 0.90)
            .map(|(p, _)| *p)
            .sum();
        let n_u = 128usize;
        let mut rng_u = 0x1465_0BAD_F00Du64;
        let mut idx_u = Vec::with_capacity(n_u);
        for _ in 0..n_u {
            let u = (((next_u64(&mut rng_u) >> 11) as f64) / ((1u64 << 53) as f64)) as f32;
            let mut cdf = 0.0f32;
            let mut chosen = pi_uni.len() - 1;
            for (ki, &p) in pi_uni.iter().enumerate() {
                cdf += p;
                if u <= cdf {
                    chosen = ki;
                    break;
                }
            }
            idx_u.push(chosen as i32);
        }
        let idx_ut = Tensor::<2, Int>::from_data(TensorData::new(idx_u, [1, n_u]), &device);
        let xi_u = deterministic_gaussian_noise(1466, 1, n_u, crate::model::CHANCE_NOISE_DIM, &device);
        let pu = valid.sample_chance_particles(&uni_out.next_slots, 1.0, &idx_ut, &xi_u);
        let pu_vecs = l2_normalize_rows(pu.mean_dim(2).reshape([n_u, 32]), 32)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let on_mode = pu_vecs
            .as_chunks::<32>()
            .0
            .iter()
            .filter(|v| cosine_similarity(v.as_slice(), &mode_u) >= 0.90)
            .count();
        let on_mode_frac = on_mode as f32 / n_u as f32;
        assert!(
            mode_mass_u >= 0.85 && on_mode_frac >= 0.85,
            "expected unimodal mode mass >= 0.85 & particle on-mode >= 0.85, got mass={mode_mass_u:.3}, on_mode={on_mode_frac:.3} (pi={pi_uni:?}, cos_u={uni_cos:?})"
        );
    }

    #[test]
    fn m146_4_core_v3_aleatoric_vs_epistemic_split_stops_deliberation_on_mastered_fork() {
        let device = Device::flex().autodiff();
        device.seed(1465);
        let ws_cfg = WorkspaceConfig::core_v3(32);
        let mut model = WorkspaceModel::new(&ws_cfg, &device);
        let mut opt = AdamWConfig::new().with_weight_decay(1e-4).init();

        let c_fork = deterministic_unit_vec(146_301, 32);
        let c_ood = deterministic_unit_vec(146_399, 32);
        let mode_l = deterministic_unit_vec(146_401, 32);
        let mode_r = deterministic_unit_vec(146_402, 32);
        let b = 8usize;
        let cue_t = Tensor::<2>::from_data(TensorData::new(c_fork.clone(), [1, 32]), &device)
            .repeat_dim(0, b);
        let mut tgt_flat = Vec::with_capacity(b * 32);
        for i in 0..b {
            tgt_flat.extend_from_slice(if i < 4 { &mode_l } else { &mode_r });
        }
        let tgt_t = Tensor::<2>::from_data(TensorData::new(tgt_flat, [b, 32]), &device);
        let mask_t = Tensor::<2>::ones([b, 1], &device);

        for _ in 0..120u64 {
            let slots = Tensor::<3>::zeros([b, 16, 32], &device);
            let out = model.forward_step_batched_with_action(slots, cue_t.clone(), cue_t.clone(), None);
            let (loss, _) = compute_mixture_variogram_energy_score_loss(
                out.pred_branches,
                out.branch_pi.clone(),
                tgt_t.clone(),
                mask_t.clone(),
                b as f32,
                Some(out.branch_pi),
                None,
            );
            let gp = GradientsParams::from_grads(loss.backward(), &model);
            model = opt.step(0.015, model, gp);
        }

        let valid = model.valid();
        let epi_mastered = crate::model::compute_epistemic_ignorance(0.95, 0.05);
        let (out_m, t_m) = valid.forward_step_adaptive_think(
            Tensor::<3>::zeros([1, 16, 32], &device),
            Tensor::<2>::from_data(TensorData::new(c_fork.clone(), [1, 32]), &device)
                .unsqueeze_dim::<3>(1),
            None,
            Tensor::<2>::from_data(TensorData::new(c_fork, [1, 32]), &device),
            None,
            None,
            None,
            1,
            6,
            0.25,
            Some(epi_mastered),
        );
        let alea_m = out_m.aleatoric_spread.try_into_scalar::<f32>().unwrap();
        assert!(
            alea_m >= 0.55 && epi_mastered <= 0.20 && t_m <= 2,
            "mastered fork failed: alea={alea_m:.3}, epi={epi_mastered:.3}, T={t_m}"
        );

        let epi_ood = crate::model::compute_epistemic_ignorance(0.05, 0.80);
        let (_out_o, t_o) = valid.forward_step_adaptive_think(
            Tensor::<3>::zeros([1, 16, 32], &device),
            Tensor::<2>::from_data(TensorData::new(c_ood.clone(), [1, 32]), &device)
                .unsqueeze_dim::<3>(1),
            None,
            Tensor::<2>::from_data(TensorData::new(c_ood, [1, 32]), &device),
            None,
            None,
            None,
            1,
            6,
            0.25,
            Some(epi_ood),
        );
        assert!(
            epi_ood >= 0.55 && t_o >= 4,
            "OOD unseen failed: epi={epi_ood:.3}, T={t_o}"
        );
    }
}

