//! Recurrent Global Workspace neural network and JEPA latent predictor in `burn`.

use burn::nn::loss::{MseLoss, Reduction};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised during `noema-workspace` tensor execution or training.
#[derive(Debug, Error)]
pub enum WorkspaceError {
    #[error("tensor data read error: {0}")]
    TensorRead(String),
    #[error("invalid training configuration: {0}")]
    InvalidConfig(String),
    #[error("memory error: {0}")]
    Memory(#[from] noema_memory::MemoryError),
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

/// Gated recurrent Global Workspace paired with a JEPA latent predictor head.
///
/// Each epoch updates `num_slots` latent working-memory slots using a convex
/// `sigmoid` gate against a `tanh` candidate followed by `LayerNorm`, keeping
/// state norms strictly bounded across arbitrarily long silent `Idle` runs.
#[derive(Module, Debug)]
pub struct WorkspaceModel {
    gate_proj: Linear,
    cand_proj: Linear,
    slot_norm: LayerNorm,
    jepa_hidden: Linear,
    jepa_out: Linear,
    num_slots: usize,
    dim: usize,
}

impl WorkspaceModel {
    /// Initializes a fresh workspace model on `device`.
    pub fn new(config: &WorkspaceConfig, device: &Device) -> Self {
        let in_dim = config.dim * 3;
        Self {
            gate_proj: LinearConfig::new(in_dim, config.dim).init(device),
            cand_proj: LinearConfig::new(in_dim, config.dim).init(device),
            slot_norm: LayerNormConfig::new(config.dim).init(device),
            jepa_hidden: LinearConfig::new(config.dim, config.dim).init(device),
            jepa_out: LinearConfig::new(config.dim, config.dim).init(device),
            num_slots: config.num_slots,
            dim: config.dim,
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

    /// Advances the Global Workspace by one epoch.
    ///
    /// - `slots`: `[num_slots, dim]`
    /// - `sensory`: `[1, dim]`
    /// - `memory`: `[1, dim]`
    ///
    /// Returns `(next_slots: [num_slots, dim], predicted_next_latent: [1, dim])`.
    pub fn forward_step(
        &self,
        slots: Tensor<2>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        let sensory_rep = sensory.repeat_dim(0, self.num_slots);
        let memory_rep = memory.repeat_dim(0, self.num_slots);
        let joined = Tensor::cat(vec![slots.clone(), sensory_rep, memory_rep], 1);

        let gate = activation::sigmoid(self.gate_proj.forward(joined.clone()));
        let candidate = activation::tanh(self.cand_proj.forward(joined));
        let keep_weight = gate.clone().mul_scalar(-1.0).add_scalar(1.0);
        let blended = gate * slots + keep_weight * candidate;
        let next_slots = self.slot_norm.forward(blended);

        let pooled = next_slots.clone().mean_dim(0);
        let hidden = activation::gelu(self.jepa_hidden.forward(pooled));
        let pred_next = self.jepa_out.forward(hidden);

        (next_slots, pred_next)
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

    let mut optimizer = AdamWConfig::new().with_weight_decay(1e-4).init();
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
}
