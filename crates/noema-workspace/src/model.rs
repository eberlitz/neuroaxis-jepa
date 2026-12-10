//! Recurrent multi-timescale Global Workspace neural network and JEPA latent predictor in `burn`.

use std::path::Path;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::loss::{MseLoss, Reduction};
use burn::nn::{
    Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig,
};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::{Int, TensorData, activation};
use noema_core::{ACTION_COND_DIM, NUM_FUTURE_BRANCHES};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised during `noema-workspace` tensor execution, checkpointing, or training.
#[derive(Debug, Error)]
pub enum WorkspaceError {
    #[error("tensor data read error: {0}")]
    TensorRead(String),
    #[error("invalid training configuration: {0}")]
    InvalidConfig(String),
    #[error("checkpoint store error: {0}")]
    Store(String),
    #[error("memory error: {0}")]
    Memory(#[from] noema_memory::MemoryError),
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

/// Configuration for the recurrent multi-slot Global Workspace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceConfig {
    pub num_slots: usize,
    pub dim: usize,
    pub memory_decay: f32,
}

impl Default for WorkspaceConfig {
    fn default() -> Self {
        Self {
            num_slots: 8,
            dim: 64,
            memory_decay: 0.05,
        }
    }
}

/// Outputs emitted by one batched step of [`WorkspaceModel::forward_step_batched_with_action`].
pub struct WorkspaceStepOutput {
    pub next_slots: Tensor<3>,
    pub pred_next: Tensor<2>,
    pub pred_raw: Tensor<2>,
    pub pred_branches: Tensor<3>,
    pub pred_branches_raw: Tensor<3>,
    pub epistemic_dispersion: Tensor<1>,
    pub context_state: Tensor<2>,
    pub context_raw: Tensor<2>,
}

/// Multi-timescale gated recurrent Global Workspace paired with an action-conditioned
/// $K$-branch JEPA latent predictor (`NUM_FUTURE_BRANCHES = 4`) and a persistent slow
/// context readout head.
///
/// Each slot receives a learned symmetry-breaking `slot_embed` and a linearly
/// spaced keep-gate bias from fast sensory slots (`-0.4`) to slow persistent
/// context slots (`+2.0`), followed by `LayerNorm` so state energy stays strictly
/// bounded across arbitrarily long `Idle` runs.
#[derive(Module, Debug)]
pub struct WorkspaceModel {
    slot_embed: Embedding,
    action_proj: Linear,
    gate_proj: Linear,
    cand_proj: Linear,
    slot_norm: LayerNorm,
    jepa_hidden: Linear,
    jepa_branches: Linear,
    context_hidden: Linear,
    context_out: Linear,
    num_slots: usize,
    dim: usize,
    num_branches: usize,
    action_dim: usize,
}

impl WorkspaceModel {
    /// Initializes a fresh schema-proofed workspace model on `device`.
    pub fn new(config: &WorkspaceConfig, device: &Device) -> Self {
        let num_slots = config.num_slots.max(1);
        let in_dim = config.dim * 4;
        let num_branches = NUM_FUTURE_BRANCHES.max(1);
        let action_dim = ACTION_COND_DIM.max(1);
        Self {
            slot_embed: EmbeddingConfig::new(num_slots, config.dim).init(device),
            action_proj: LinearConfig::new(action_dim, config.dim)
                .with_bias(false)
                .init(device),
            gate_proj: LinearConfig::new(in_dim, config.dim).init(device),
            cand_proj: LinearConfig::new(in_dim, config.dim).init(device),
            slot_norm: LayerNormConfig::new(config.dim).init(device),
            jepa_hidden: LinearConfig::new(config.dim, config.dim).init(device),
            jepa_branches: LinearConfig::new(config.dim, config.dim * num_branches).init(device),
            context_hidden: LinearConfig::new(config.dim, config.dim).init(device),
            context_out: LinearConfig::new(config.dim, config.dim).init(device),
            num_slots,
            dim: config.dim,
            num_branches,
            action_dim,
        }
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
        let [b, k, d] = slots.dims();
        let nb = self.num_branches.max(1);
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
        let slot_emb = self.slot_embed.forward(slot_ids).repeat_dim(0, b);

        let sensory_cond = match action_cond {
            Some(act) => sensory + self.action_proj.forward(act),
            None => sensory,
        };
        let sensory_rep = sensory_cond.unsqueeze_dim::<3>(1).repeat_dim(1, k);
        let memory_rep = memory.unsqueeze_dim::<3>(1).repeat_dim(1, k);
        let joined = Tensor::cat(vec![slots.clone(), sensory_rep, memory_rep, slot_emb], 2);
        let joined_flat = joined.reshape([b * k, d * 4]);

        let gate_logits = self.gate_proj.forward(joined_flat.clone()).reshape([b, k, d]);
        let cand_logits = self.cand_proj.forward(joined_flat).reshape([b, k, d]);

        let gate = activation::sigmoid(gate_logits + effective_keep_bias);
        let candidate = activation::tanh(cand_logits);
        let keep_weight = gate.clone().mul_scalar(-1.0).add_scalar(1.0);
        let blended = (gate * slots + keep_weight * candidate).reshape([b * k, d]);
        let next_slots = self.slot_norm.forward(blended).reshape([b, k, d]);

        // K-branch JEPA latent prediction over all workspace slots (`[B, nb, D]`).
        let pooled_all = next_slots.clone().mean_dim(1).reshape([b, d]);
        let jepa_hidden = activation::gelu(self.jepa_hidden.forward(pooled_all));
        let pred_branches_raw = self
            .jepa_branches
            .forward(jepa_hidden)
            .reshape([b, nb, d]);
        let pred_branches =
            l2_normalize_rows(pred_branches_raw.clone().reshape([b * nb, d]), d)
                .reshape([b, nb, d]);
        let pred_raw = pred_branches_raw.clone().mean_dim(1).reshape([b, d]);
        let pred_next = l2_normalize_rows(pred_branches.clone().mean_dim(1).reshape([b, d]), d);

        let epistemic_dispersion = if nb > 1 {
            let gram = pred_branches
                .clone()
                .matmul(pred_branches.clone().swap_dims(1, 2)); // [b, nb, nb]
            let eye_b = Tensor::<2>::eye(nb, &device).unsqueeze_dim::<3>(0);
            let off_mask = eye_b.mul_scalar(-1.0).add_scalar(1.0);
            let off_sum = (gram * off_mask).sum_dims(&[1, 2]).reshape([b]);
            let mean_pair_cos = off_sum.div_scalar((nb * (nb - 1)) as f32);
            mean_pair_cos.mul_scalar(-1.0).add_scalar(1.0).clamp(0.0, 2.0)
        } else {
            Tensor::<1>::zeros([b], &device)
        };

        // Persistent context readout anchored in the slow half of the workspace slots.
        let slow_start = (k / 2).min(k.saturating_sub(1));
        let pooled_slow = next_slots
            .clone()
            .slice([0..b, slow_start..k, 0..d])
            .mean_dim(1)
            .reshape([b, d]);
        let ctx_hidden = activation::gelu(self.context_hidden.forward(pooled_slow));
        let context_raw = self.context_out.forward(ctx_hidden);
        let context_state = l2_normalize_rows(context_raw.clone(), d);

        WorkspaceStepOutput {
            next_slots,
            pred_next,
            pred_raw,
            pred_branches,
            pred_branches_raw,
            epistemic_dispersion,
            context_state,
            context_raw,
        }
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

    /// Saves workspace weights in Burn `.bpk` format via [`ModuleRecord`].
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| WorkspaceError::Store(format!("failed creating dir: {e}")))?;
        }
        self.clone()
            .into_record()
            .save(path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }

    /// Loads workspace weights from a Burn `.bpk` checkpoint.
    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        let record = ModuleRecord::load(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        self.try_load_record(record)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }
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
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();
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
    use noema_core::{deterministic_unit_vec, stable_hash};

    #[test]
    fn jepa_predictive_training_decreases_loss() {
        let device = Device::flex().autodiff();
        device.seed(7);
        let config = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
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
            .join("noema_test_ws_ckpt")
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
}
