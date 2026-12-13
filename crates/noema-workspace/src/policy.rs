//! Active Inference actor-critic policy head operating over the Global Workspace
//! and recurrent slow-context readout to select autonomous cognitive actions per epoch.

use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::{TensorData, activation};
use noema_core::{PolicyActionKind, blend_unit_vecs, deterministic_unit_vec};
use noema_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceError, l2_normalize_rows};

/// Number of discrete policy actions (`InternalRuminate`, `FocusAssociation`, `StoreEpisode`, `EmitConceptualResponse`).
pub const NUM_POLICY_ACTIONS: usize = 4;

/// Dimensionality of [`PolicyCueFeatures`].
pub const POLICY_CUE_DIM: usize = 8;

/// Hyperparameters configuring [`ActiveInferencePolicy`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyConfig {
    pub dim: usize,
    pub hidden_dim: usize,
    pub precision_gamma: f32,
}

impl PolicyConfig {
    /// Standard configuration tuned for concept embedding dimension `dim`.
    pub fn for_dim(dim: usize) -> Self {
        Self {
            dim,
            hidden_dim: 128,
            precision_gamma: 1.8,
        }
    }
}

/// Real-time epistemic/pragmatic modality and workspace signals for one cognitive epoch.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PolicyCueFeatures {
    pub is_idle: f32,
    pub has_text: f32,
    pub has_visual: f32,
    pub unknown_ratio: f32,
    pub surprise_norm: f32,
    pub top_active_strength: f32,
    pub top_recall_strength: f32,
    pub idle_streak_norm: f32,
}

impl PolicyCueFeatures {
    /// Packs the 8 cue scalars in canonical order.
    pub fn to_vec(self) -> [f32; POLICY_CUE_DIM] {
        [
            self.is_idle,
            self.has_text,
            self.has_visual,
            self.unknown_ratio,
            self.surprise_norm,
            self.top_active_strength,
            self.top_recall_strength,
            self.idle_streak_norm,
        ]
    }

    /// Computes grounded Active Inference expected free energy $G(\pi)$ across
    /// `[InternalRuminate, FocusAssociation, StoreEpisode, EmitConceptualResponse]`.
    /// Lower $G$ raises precision-weighted posterior probability ($\text{softmax}(\ell - \gamma G)$).
    pub fn expected_free_energy(self) -> [f32; NUM_POLICY_ACTIONS] {
        let idle = self.is_idle > 0.5;
        let recall_excess = (self.top_recall_strength - 0.30).clamp(0.0, 1.0);
        let surp_excess = (self.surprise_norm - 0.45).clamp(0.0, 1.0);
        let unk_excess = (self.unknown_ratio - 0.10).clamp(0.0, 1.0);
        let vis_novel = if self.has_visual > 0.5
            && self.top_active_strength > 0.40
            && self.surprise_norm > 0.35
        {
            1.0
        } else {
            0.0
        };

        let g_ruminate = if idle {
            -1.45 - 0.70 * self.idle_streak_norm.clamp(0.0, 1.0) + 1.85 * recall_excess
        } else {
            2.60
        };

        let g_focus = 0.70 - 2.60 * recall_excess - 1.10 * self.unknown_ratio.clamp(0.0, 1.0);

        let g_store = if idle {
            2.45
        } else {
            1.05 - 2.65 * surp_excess - 1.65 * unk_excess - 1.45 * vis_novel
        };

        let g_respond = if idle {
            2.80
        } else {
            0.60 - 2.20 * (self.top_active_strength - 0.15).clamp(0.0, 1.0)
                - 0.45 * self.has_text.clamp(0.0, 1.0)
        };

        [g_ruminate, g_focus, g_store, g_respond]
    }

    /// Affect-modulated Expected Free Energy (`M32`, `D-005`) for autonomous drive/study/embodied
    /// selection while keeping [`Self::expected_free_energy`] invariant for `policy_512d.bpk`.
    pub fn expected_free_energy_with_affect(
        self,
        affect: &noema_core::AffectSnapshot,
    ) -> [f32; NUM_POLICY_ACTIONS] {
        let mut g = self.expected_free_energy();
        // Overload pain or high fatigue biases toward calming rest / rumination.
        if affect.overload_pain > 0.20 || affect.fatigue > 0.80 {
            g[0] -= 0.90 * affect.overload_pain.min(1.5) + 0.50 * (affect.fatigue - 0.75).max(0.0);
        }
        // Boredom biases toward active attentional focus / novelty seeking (anti-apathy).
        if affect.boredom > 0.25 {
            g[1] -= 0.65 * affect.boredom;
        }
        // High affective salience (pain or joy) biases toward episodic storage.
        if affect.pain > 0.25 || affect.joy > 0.25 {
            g[2] -= 0.50 * affect.pain.max(affect.joy).min(1.5);
        }
        g
    }
}

/// Neural Actor-Critic / Active Inference policy head over Workspace summary,
/// persistent slow context, and modality cues.
#[derive(Module, Debug)]
pub struct ActiveInferencePolicy {
    fc1: Linear,
    ln1: LayerNorm,
    actor_head: Linear,
    critic_head: Linear,
    dim: usize,
    precision_gamma: f32,
}

impl ActiveInferencePolicy {
    /// Initializes an [`ActiveInferencePolicy`] on `device`.
    pub fn new(config: &PolicyConfig, device: &Device) -> Self {
        let d = config.dim.max(1);
        let hidden = config.hidden_dim.max(16);
        let in_dim = d * 2 + POLICY_CUE_DIM;
        Self {
            fc1: LinearConfig::new(in_dim, hidden).init(device),
            ln1: LayerNormConfig::new(hidden).init(device),
            actor_head: LinearConfig::new(hidden, NUM_POLICY_ACTIONS).init(device),
            critic_head: LinearConfig::new(hidden, 1).init(device),
            dim: d,
            precision_gamma: config.precision_gamma,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn precision_gamma(&self) -> f32 {
        self.precision_gamma
    }

    /// Flips Active Inference precision sign for one-shot synthetic drift / rollback verification.
    pub fn invert_precision_for_drift_test(&mut self) {
        self.precision_gamma = -25.0;
    }

    /// Runs batched Actor-Critic + Active Inference posterior computation:
    /// returns `(posterior_probs [B, 4], value [B, 1], free_energy [B, 1])`.
    pub fn forward_step(
        &self,
        workspace_summary: Tensor<2>,
        context_state: Tensor<2>,
        cue_tensor: Tensor<2>,
        g_prior: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let (probs, _log_probs, value, free_energy) =
            self.forward_full(workspace_summary, context_state, cue_tensor, g_prior);
        (probs, value, free_energy)
    }

    pub(crate) fn forward_full(
        &self,
        workspace_summary: Tensor<2>,
        context_state: Tensor<2>,
        cue_tensor: Tensor<2>,
        g_prior: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
        let w_norm = l2_normalize_rows(workspace_summary, self.dim);
        let c_norm = l2_normalize_rows(context_state, self.dim);
        let feat = Tensor::cat(vec![w_norm, c_norm, cue_tensor], 1);
        let hidden = activation::gelu(self.ln1.forward(self.fc1.forward(feat)));
        let actor_logits = self.actor_head.forward(hidden.clone());
        let value = activation::sigmoid(self.critic_head.forward(hidden));

        let posterior_logits = actor_logits - g_prior.mul_scalar(self.precision_gamma);
        let max_l = posterior_logits.clone().detach().max_dim(1);
        let shifted = posterior_logits - max_l.clone().repeat_dim(1, NUM_POLICY_ACTIONS);
        let log_sum_shifted = shifted
            .clone()
            .exp()
            .sum_dim(1)
            .clamp_min(1e-6)
            .log();
        let log_z = log_sum_shifted.clone() + max_l;
        let log_probs = shifted - log_sum_shifted.repeat_dim(1, NUM_POLICY_ACTIONS);
        let probs = log_probs.clone().exp();
        let free_energy = log_z.mul_scalar(-1.0);
        (probs, log_probs, value, free_energy)
    }

    /// Saves policy weights in Burn `.bpk` format via [`ModuleRecord`].
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| WorkspaceError::Store(format!("failed creating dir: {e}")))?;
            }
        }
        self.clone()
            .into_record()
            .save(path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }

    /// Loads policy weights from a Burn `.bpk` checkpoint.
    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        let record = ModuleRecord::load(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        self.try_load_record(record)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }
}

/// One labeled cognitive trajectory step for training/evaluating [`ActiveInferencePolicy`].
#[derive(Debug, Clone)]
pub struct PolicyEpisodeSample {
    pub workspace_summary: Vec<f32>,
    pub context_state: Vec<f32>,
    pub cues: PolicyCueFeatures,
    pub target_probs: [f32; NUM_POLICY_ACTIONS],
    pub target_value: f32,
}

/// Hyperparameters for [`train_active_inference_policy`].
#[derive(Debug, Clone)]
pub struct PolicyTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub weight_decay: f32,
    pub lambda_value: f32,
}

impl Default for PolicyTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 25,
            batch_size: 32,
            max_lr: 3.5e-3,
            min_lr: 3.5e-4,
            weight_decay: 1e-4,
            lambda_value: 0.4,
        }
    }
}

/// Per-epoch diagnostic metrics emitted by [`train_active_inference_policy`].
#[derive(Debug, Clone)]
pub struct PolicyEpochReport {
    pub epoch: usize,
    pub train_loss: f32,
    pub val_policy_loss: f32,
    pub val_value_loss: f32,
    pub val_accuracy: f32,
    pub elapsed_secs: f64,
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_f32(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Synthesizes balanced epistemic/pragmatic training trajectories from `memory` concept geometry.
pub fn build_policy_training_dataset(
    memory: &AssociativeMemory,
    count: usize,
    seed: u64,
) -> Vec<PolicyEpisodeSample> {
    let dim = memory.dim();
    let order = memory.concept_order();
    if count == 0 || dim == 0 || order.is_empty() {
        return Vec::new();
    }

    let mut rng = seed ^ 0xa076_1d64_78bd_642f;
    let mut samples = Vec::with_capacity(count);
    let n = order.len();

    for idx in 0..count {
        let cid_a = order[(next_u64(&mut rng) as usize) % n];
        let cid_b = order[(next_u64(&mut rng) as usize) % n];
        let emb_a = memory
            .concept_embedding(cid_a)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| deterministic_unit_vec(idx as u64 + 1, dim));
        let emb_b = memory
            .concept_embedding(cid_b)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| deterministic_unit_vec(idx as u64 + 99, dim));
        let noise = deterministic_unit_vec(next_u64(&mut rng), dim);

        let r0 = rand_f32(&mut rng);
        let r1 = rand_f32(&mut rng);
        let r2 = rand_f32(&mut rng);

        let (ws_sum, ctx_st, cues, target_probs, target_value) = match idx % 6 {
            // 0: Calm Idle -> InternalRuminate
            0 => {
                let ws = blend_unit_vecs(&[(&emb_a, 0.7), (&noise, 0.3)], dim);
                let ctx = blend_unit_vecs(&[(&emb_a, 0.85), (&noise, 0.15)], dim);
                let c = PolicyCueFeatures {
                    is_idle: 1.0,
                    top_recall_strength: 0.05 + 0.22 * r0,
                    idle_streak_norm: 0.20 + 0.80 * r1,
                    ..Default::default()
                };
                (ws, ctx, c, [0.82, 0.14, 0.02, 0.02], 0.72)
            }
            // 1: High-recall Idle -> FocusAssociation
            1 => {
                let ws = blend_unit_vecs(&[(&emb_a, 0.55), (&emb_b, 0.45)], dim);
                let ctx = blend_unit_vecs(&[(&emb_b, 0.80), (&emb_a, 0.20)], dim);
                let c = PolicyCueFeatures {
                    is_idle: 1.0,
                    top_recall_strength: 0.60 + 0.35 * r0,
                    idle_streak_norm: 0.05 + 0.35 * r1,
                    ..Default::default()
                };
                (ws, ctx, c, [0.16, 0.80, 0.02, 0.02], 0.82)
            }
            // 2: Known Utterance -> EmitConceptualResponse
            2 => {
                let ws = blend_unit_vecs(&[(&emb_a, 0.85), (&emb_b, 0.15)], dim);
                let ctx = blend_unit_vecs(&[(&emb_a, 0.65), (&emb_b, 0.35)], dim);
                let c = PolicyCueFeatures {
                    has_text: 1.0,
                    surprise_norm: 0.10 + 0.27 * r0,
                    top_active_strength: 0.68 + 0.30 * r1,
                    top_recall_strength: 0.15 + 0.55 * r2,
                    ..Default::default()
                };
                (ws, ctx, c, [0.02, 0.16, 0.08, 0.74], 0.90)
            }
            // 3: Novel Unknown Syntax / High Surprise Switch -> StoreEpisode
            3 => {
                let ws = blend_unit_vecs(&[(&emb_b, 0.75), (&noise, 0.25)], dim);
                let ctx = emb_a;
                let c = PolicyCueFeatures {
                    has_text: 1.0,
                    unknown_ratio: 0.22 + 0.28 * r0,
                    surprise_norm: 0.68 + 0.30 * r1,
                    top_active_strength: 0.60 + 0.35 * r2,
                    top_recall_strength: 0.30 + 0.25 * r0,
                    ..Default::default()
                };
                (ws, ctx, c, [0.02, 0.18, 0.56, 0.24], 0.78)
            }
            // 4: Visual / Multimodal Novelty -> StoreEpisode
            4 => {
                let ws = blend_unit_vecs(&[(&emb_b, 0.80), (&noise, 0.20)], dim);
                let ctx = blend_unit_vecs(&[(&emb_a, 0.75), (&noise, 0.25)], dim);
                let c = PolicyCueFeatures {
                    has_visual: 1.0,
                    has_text: if r2 > 0.5 { 1.0 } else { 0.0 },
                    surprise_norm: 0.52 + 0.42 * r0,
                    top_active_strength: 0.55 + 0.40 * r1,
                    top_recall_strength: 0.25 + 0.30 * r2,
                    ..Default::default()
                };
                (ws, ctx, c, [0.02, 0.14, 0.62, 0.22], 0.86)
            }
            // 5: Familiar Visual / Rich Recall Utterance -> EmitConceptualResponse
            _ => {
                let ws = blend_unit_vecs(&[(&emb_a, 0.90), (&noise, 0.10)], dim);
                let ctx = blend_unit_vecs(&[(&emb_a, 0.80), (&emb_b, 0.20)], dim);
                let c = PolicyCueFeatures {
                    has_visual: 1.0,
                    surprise_norm: 0.10 + 0.20 * r0,
                    top_active_strength: 0.72 + 0.25 * r1,
                    top_recall_strength: 0.70 + 0.25 * r2,
                    ..Default::default()
                };
                (ws, ctx, c, [0.02, 0.24, 0.12, 0.62], 0.92)
            }
        };

        samples.push(PolicyEpisodeSample {
            workspace_summary: ws_sum,
            context_state: ctx_st,
            cues,
            target_probs,
            target_value,
        });
    }

    samples
}

fn validate_policy_samples(samples: &[PolicyEpisodeSample], dim: usize) -> Result<(), WorkspaceError> {
    if samples.is_empty() {
        return Err(WorkspaceError::InvalidConfig(
            "policy training samples must be non-empty".to_string(),
        ));
    }
    for (idx, s) in samples.iter().enumerate() {
        if s.workspace_summary.len() != dim || s.context_state.len() != dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "policy sample {idx} dimension mismatch (expected {dim})"
            )));
        }
    }
    Ok(())
}

pub(crate) fn pack_policy_batch(
    batch: &[&PolicyEpisodeSample],
    dim: usize,
    device: &Device,
) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
    let b = batch.len();
    let mut ws_flat = Vec::with_capacity(b * dim);
    let mut ctx_flat = Vec::with_capacity(b * dim);
    let mut cue_flat = Vec::with_capacity(b * POLICY_CUE_DIM);
    let mut g_flat = Vec::with_capacity(b * NUM_POLICY_ACTIONS);
    let mut tgt_flat = Vec::with_capacity(b * NUM_POLICY_ACTIONS);
    let mut val_flat = Vec::with_capacity(b);

    for s in batch {
        ws_flat.extend_from_slice(&s.workspace_summary);
        ctx_flat.extend_from_slice(&s.context_state);
        cue_flat.extend_from_slice(&s.cues.to_vec());
        g_flat.extend_from_slice(&s.cues.expected_free_energy());
        tgt_flat.extend_from_slice(&s.target_probs);
        val_flat.push(s.target_value);
    }

    (
        Tensor::<2>::from_data(TensorData::new(ws_flat, [b, dim]), device),
        Tensor::<2>::from_data(TensorData::new(ctx_flat, [b, dim]), device),
        Tensor::<2>::from_data(TensorData::new(cue_flat, [b, POLICY_CUE_DIM]), device),
        Tensor::<2>::from_data(TensorData::new(g_flat, [b, NUM_POLICY_ACTIONS]), device),
        Tensor::<2>::from_data(TensorData::new(tgt_flat, [b, NUM_POLICY_ACTIONS]), device),
        Tensor::<2>::from_data(TensorData::new(val_flat, [b, 1]), device),
    )
}

fn argmax_4(slice: &[f32]) -> usize {
    (0..NUM_POLICY_ACTIONS)
        .filter(|&i| i < slice.len())
        .max_by(|&a, &b| slice[a].total_cmp(&slice[b]))
        .unwrap_or(0)
}

/// Evaluates [`ActiveInferencePolicy`] on held-out samples without autodiff, returning
/// `(val_policy_loss, val_value_loss, val_accuracy)`.
pub fn evaluate_active_inference_policy(
    policy: &ActiveInferencePolicy,
    val_samples: &[PolicyEpisodeSample],
    batch_size: usize,
    device: &Device,
) -> Result<(f32, f32, f32), WorkspaceError> {
    let dim = policy.dim();
    validate_policy_samples(val_samples, dim)?;
    let infer_device = device.clone().without_autodiff();
    let valid_policy = policy.clone().valid().to_device(&infer_device);

    let mut ce_sum = 0.0f32;
    let mut val_sum = 0.0f32;
    let mut batches = 0usize;
    let mut correct = 0usize;
    let mut total = 0usize;

    for chunk in val_samples.chunks(batch_size.max(8)) {
        let refs: Vec<&PolicyEpisodeSample> = chunk.iter().collect();
        let (ws_t, ctx_t, cue_t, g_t, tgt_p, tgt_v) = pack_policy_batch(&refs, dim, &infer_device);
        let (probs, log_probs, value, _) = valid_policy.forward_full(ws_t, ctx_t, cue_t, g_t);

        let ce_loss = (log_probs * tgt_p).sum_dim(1).mean().mul_scalar(-1.0);
        let v_loss = (value - tgt_v).square().mean();

        ce_sum += ce_loss
            .try_into_scalar::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        val_sum += v_loss
            .try_into_scalar::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        batches += 1;

        let prob_vec = probs
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        for (i, sample) in refs.iter().enumerate() {
            let offset = i * NUM_POLICY_ACTIONS;
            if let Some(p_slice) = prob_vec.get(offset..offset + NUM_POLICY_ACTIONS) {
                if argmax_4(p_slice) == argmax_4(&sample.target_probs) {
                    correct += 1;
                }
                total += 1;
            }
        }
    }

    let denom = batches.max(1) as f32;
    Ok((
        ce_sum / denom,
        val_sum / denom,
        correct as f32 / (total.max(1) as f32),
    ))
}

/// Trains [`ActiveInferencePolicy`] with GPU/CPU autodiff on epistemic/pragmatic trajectories.
pub fn train_active_inference_policy(
    mut policy: ActiveInferencePolicy,
    train_samples: &[PolicyEpisodeSample],
    val_samples: &[PolicyEpisodeSample],
    cfg: &PolicyTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&PolicyEpochReport),
) -> Result<(ActiveInferencePolicy, Vec<PolicyEpochReport>), WorkspaceError> {
    if cfg.epochs == 0 || cfg.batch_size == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "policy training epochs and batch_size must be > 0".to_string(),
        ));
    }
    let dim = policy.dim();
    validate_policy_samples(train_samples, dim)?;
    validate_policy_samples(val_samples, dim)?;

    let train_device = device.clone().autodiff();
    policy = policy.valid().to_device(&train_device).train();

    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    let n = train_samples.len();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = 0x243f_6a88_85a3_08d3u64;
    let mut reports = Vec::with_capacity(cfg.epochs);

    for epoch_idx in 0..cfg.epochs {
        let t0 = Instant::now();
        for i in (1..n).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            perm.swap(i, j);
        }

        let frac = if cfg.epochs > 1 {
            (epoch_idx as f64) / ((cfg.epochs - 1) as f64)
        } else {
            1.0
        };
        let cos_w = 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
        let lr = cfg.min_lr + (cfg.max_lr - cfg.min_lr) * cos_w;

        let mut train_sum = 0.0f32;
        let mut batches = 0usize;

        for batch_ids in perm.chunks(cfg.batch_size) {
            let refs: Vec<&PolicyEpisodeSample> =
                batch_ids.iter().map(|&idx| &train_samples[idx]).collect();
            let (ws_t, ctx_t, cue_t, g_t, tgt_p, tgt_v) = pack_policy_batch(&refs, dim, &train_device);
            let (_probs, log_probs, value, _) = policy.forward_full(ws_t, ctx_t, cue_t, g_t);

            let ce_loss = (log_probs * tgt_p).sum_dim(1).mean().mul_scalar(-1.0);
            let v_loss = (value - tgt_v).square().mean();
            let total_loss = ce_loss + v_loss * cfg.lambda_value;

            let loss_val = total_loss
                .clone()
                .try_into_scalar::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            train_sum += loss_val;
            batches += 1;

            let grads = total_loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &policy);
            policy = optimizer.step(lr, policy, grad_params);
        }

        let (val_policy_loss, val_value_loss, val_accuracy) =
            evaluate_active_inference_policy(&policy, val_samples, cfg.batch_size, &train_device)?;

        let report = PolicyEpochReport {
            epoch: epoch_idx + 1,
            train_loss: train_sum / (batches.max(1) as f32),
            val_policy_loss,
            val_value_loss,
            val_accuracy,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };
        on_epoch(&report);
        reports.push(report);
    }

    let valid_out = policy.valid().to_device(device);
    Ok((valid_out, reports))
}

/// Converts a `[f32; 4]` probability slice into `[(PolicyActionKind, f32); 4]` sorted descending.
pub fn ranked_policy_probs(probs: &[f32]) -> [(PolicyActionKind, f32); NUM_POLICY_ACTIONS] {
    let mut pairs = [
        (PolicyActionKind::InternalRuminate, probs.first().copied().unwrap_or(0.0)),
        (PolicyActionKind::FocusAssociation, probs.get(1).copied().unwrap_or(0.0)),
        (PolicyActionKind::StoreEpisode, probs.get(2).copied().unwrap_or(0.0)),
        (PolicyActionKind::EmitConceptualResponse, probs.get(3).copied().unwrap_or(0.0)),
    ];
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use noema_memory::seed_english_lexicon;

    #[test]
    fn active_inference_policy_prefers_ruminate_on_idle_and_respond_on_utterance() {
        let device = Device::flex();
        device.seed(42);
        let cfg = PolicyConfig::for_dim(64);
        let policy = ActiveInferencePolicy::new(&cfg, &device);
        let ws = Tensor::<2>::from_data(TensorData::new(deterministic_unit_vec(1, 64), [1, 64]), &device);
        let ctx = Tensor::<2>::from_data(TensorData::new(deterministic_unit_vec(2, 64), [1, 64]), &device);

        // Idle low recall -> InternalRuminate
        let idle_cue = PolicyCueFeatures {
            is_idle: 1.0,
            top_recall_strength: 0.15,
            idle_streak_norm: 0.5,
            ..Default::default()
        };
        let (p_idle, _, fe_idle) = policy.forward_step(
            ws.clone(),
            ctx.clone(),
            Tensor::<2>::from_data(TensorData::new(idle_cue.to_vec().to_vec(), [1, POLICY_CUE_DIM]), &device),
            Tensor::<2>::from_data(TensorData::new(idle_cue.expected_free_energy().to_vec(), [1, NUM_POLICY_ACTIONS]), &device),
        );
        let idle_vec = p_idle.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        let fe_idle_val = fe_idle.try_into_scalar::<f32>().unwrap();
        assert!(fe_idle_val.is_finite());
        assert_eq!(
            PolicyActionKind::from_index(argmax_4(&idle_vec)),
            Some(PolicyActionKind::InternalRuminate),
            "expected InternalRuminate on calm Idle, probs={idle_vec:?}"
        );

        // Utterance with strong active concepts -> EmitConceptualResponse
        let utt_cue = PolicyCueFeatures {
            has_text: 1.0,
            surprise_norm: 0.25,
            top_active_strength: 0.92,
            top_recall_strength: 0.45,
            ..Default::default()
        };
        let (p_utt, _, _) = policy.forward_step(
            ws,
            ctx,
            Tensor::<2>::from_data(TensorData::new(utt_cue.to_vec().to_vec(), [1, POLICY_CUE_DIM]), &device),
            Tensor::<2>::from_data(TensorData::new(utt_cue.expected_free_energy().to_vec(), [1, NUM_POLICY_ACTIONS]), &device),
        );
        let utt_vec = p_utt.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        assert_eq!(
            PolicyActionKind::from_index(argmax_4(&utt_vec)),
            Some(PolicyActionKind::EmitConceptualResponse),
            "expected EmitConceptualResponse on utterance, probs={utt_vec:?}"
        );
    }

    #[test]
    fn active_inference_policy_training_improves_accuracy_and_checkpoint_roundtrips() {
        let device = Device::flex();
        device.seed(7);
        let dim = 64;
        let mem = seed_english_lexicon(dim);
        let train = build_policy_training_dataset(&mem, 180, 11);
        let val = build_policy_training_dataset(&mem, 60, 29);

        let cfg = PolicyConfig::for_dim(dim);
        let policy = ActiveInferencePolicy::new(&cfg, &device);
        let (init_loss, init_v_loss, _) =
            evaluate_active_inference_policy(&policy, &val, 30, &device).unwrap();

        let train_cfg = PolicyTrainConfig {
            epochs: 12,
            batch_size: 30,
            max_lr: 6e-3,
            min_lr: 1e-3,
            ..PolicyTrainConfig::default()
        };
        let (trained, reports) =
            train_active_inference_policy(policy, &train, &val, &train_cfg, &device, |_| {})
                .expect("policy training succeeds");

        let last = reports.last().expect("at least 1 report");
        assert!(
            last.val_policy_loss < init_loss,
            "expected policy loss to drop: {init_loss:.4} -> {:.4}",
            last.val_policy_loss
        );
        assert!(
            last.val_value_loss < init_v_loss,
            "expected critic value loss to drop: {init_v_loss:.4} -> {:.4}",
            last.val_value_loss
        );
        assert!(
            last.val_accuracy >= 0.90,
            "expected val accuracy >= 0.90, got {:.3}",
            last.val_accuracy
        );

        let ckpt = std::env::temp_dir().join(format!("noema_policy_test_{}.bpk", std::process::id()));
        trained.save_checkpoint(&ckpt).expect("save policy checkpoint");
        let reloaded = ActiveInferencePolicy::new(&cfg, &device)
            .load_checkpoint(&ckpt)
            .expect("load policy checkpoint");

        let (rel_ce, rel_v, rel_acc) =
            evaluate_active_inference_policy(&reloaded, &val, 30, &device).unwrap();
        let _ = std::fs::remove_file(&ckpt);
        assert!((rel_ce - last.val_policy_loss).abs() < 1e-4);
        assert!((rel_v - last.val_value_loss).abs() < 1e-4);
        assert!((rel_acc - last.val_accuracy).abs() < 1e-4);
    }
}
