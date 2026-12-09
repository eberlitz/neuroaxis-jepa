//! Lifelong sleep neural plasticity for [`WorkspaceModel`] (JEPA + VICReg) and
//! [`ActiveInferencePolicy`] via wakefulness trajectory capture, mixed-replay anchor
//! distillation, and KL/drift rollback safety.

use std::collections::VecDeque;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use noema_core::{
    CognitiveAction, PolicyActionKind, blend_unit_vecs, deterministic_unit_vec, l2_norm,
    l2_normalize,
};
use noema_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::policy::{
    ActiveInferencePolicy, NUM_POLICY_ACTIONS, PolicyCueFeatures, PolicyEpisodeSample,
    build_policy_training_dataset, pack_policy_batch,
};
use crate::world_model::{
    VicRegJepaConfig, WorldEpisode, build_batch_matrix, unroll_bptt_chunk,
};

const MAX_WAKE_TRAJECTORY: usize = 128;
const MAX_PENDING_JEPA_WINDOWS: usize = 24;
const MAX_PROMOTED_JEPA_ANCHORS: usize = 24;
const MAX_PENDING_POLICY_SAMPLES: usize = 64;
const MAX_EXPLICIT_POLICY_MEMORY: usize = 64;

/// Hyperparameters controlling mixed-replay neural consolidation during offline sleep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepPlasticityConfig {
    pub enabled: bool,
    pub window_len: usize,
    pub window_stride: usize,
    pub min_live_jepa_windows: usize,
    pub min_jepa_surprise: f32,
    pub jepa_steps: usize,
    pub jepa_lr: f64,
    pub lambda_jepa_distill: f32,
    pub lambda_jepa_vicreg: f32,
    pub min_live_policy_samples: usize,
    pub policy_steps: usize,
    pub policy_lr: f64,
    pub lambda_policy_distill: f32,
    pub explicit_feedback_weight: f32,
    pub max_anchor_drift: f32,
    pub max_policy_kl: f32,
    pub anchor_jepa_count: usize,
    pub anchor_policy_count: usize,
}

impl Default for SleepPlasticityConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            window_len: 8,
            window_stride: 6,
            min_live_jepa_windows: 3,
            min_jepa_surprise: 0.35,
            jepa_steps: 6,
            jepa_lr: 2.0e-3,
            lambda_jepa_distill: 0.9,
            lambda_jepa_vicreg: 0.30,
            min_live_policy_samples: 12,
            policy_steps: 18,
            policy_lr: 4.0e-3,
            lambda_policy_distill: 1.45,
            explicit_feedback_weight: 4.5,
            max_anchor_drift: 0.45,
            max_policy_kl: 0.20,
            anchor_jepa_count: 8,
            anchor_policy_count: 96,
        }
    }
}

/// Telemetry & introspection counters for lifelong neural sleep consolidation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NeuralPlasticityStats {
    pub jepa_updates: u64,
    pub policy_updates: u64,
    pub jepa_rollbacks: u64,
    pub policy_rollbacks: u64,
    pub pending_jepa_windows: usize,
    pub pending_policy_samples: usize,
    pub pending_explicit_feedback: usize,
    pub explicit_memory_len: usize,
    pub last_jepa_loss_delta: Option<(f32, f32)>,
    pub last_policy_loss_delta: Option<(f32, f32)>,
}

#[derive(Debug, Clone)]
struct LiveStepSnapshot {
    sensory_vec: Vec<f32>,
    memory_vec: Vec<f32>,
    context_target: Vec<f32>,
    is_active: bool,
    is_novel: bool,
    surprise: f32,
}

#[derive(Debug, Clone)]
struct LivePolicyEntry {
    sample: PolicyEpisodeSample,
    chosen_action: PolicyActionKind,
    is_explicit: bool,
    weight: f32,
}

/// Manages wakefulness trajectory buffering, explicit policy reward capture, and safe
/// sleep-time mixed-replay gradient consolidation with anchor distillation.
#[derive(Debug, Clone)]
pub struct SleepPlasticityEngine {
    config: SleepPlasticityConfig,
    dim: usize,
    wake_trajectory: VecDeque<LiveStepSnapshot>,
    running_scene_ctx: Vec<f32>,
    steps_since_window: usize,
    pending_jepa_windows: VecDeque<(WorldEpisode, f32)>,
    base_jepa_anchors: Vec<WorldEpisode>,
    promoted_jepa_anchors: VecDeque<WorldEpisode>,
    pending_policy_samples: VecDeque<LivePolicyEntry>,
    explicit_policy_memory: VecDeque<LivePolicyEntry>,
    policy_anchor_reservoir: Vec<PolicyEpisodeSample>,
    last_policy_entry: Option<LivePolicyEntry>,
    prev_active_surprise: Option<f32>,
    anchor_cursor: usize,
    jepa_updates: u64,
    policy_updates: u64,
    jepa_rollbacks: u64,
    policy_rollbacks: u64,
    pending_explicit_feedback: usize,
    last_jepa_loss_delta: Option<(f32, f32)>,
    last_policy_loss_delta: Option<(f32, f32)>,
}

impl SleepPlasticityEngine {
    /// Initializes a new [`SleepPlasticityEngine`] for concept embedding dimension `dim`.
    pub fn new(dim: usize, config: SleepPlasticityConfig) -> Self {
        Self {
            config,
            dim: dim.max(1),
            wake_trajectory: VecDeque::with_capacity(MAX_WAKE_TRAJECTORY),
            running_scene_ctx: vec![0.0; dim.max(1)],
            steps_since_window: 0,
            pending_jepa_windows: VecDeque::with_capacity(MAX_PENDING_JEPA_WINDOWS),
            base_jepa_anchors: Vec::new(),
            promoted_jepa_anchors: VecDeque::with_capacity(MAX_PROMOTED_JEPA_ANCHORS),
            pending_policy_samples: VecDeque::with_capacity(MAX_PENDING_POLICY_SAMPLES),
            explicit_policy_memory: VecDeque::with_capacity(MAX_EXPLICIT_POLICY_MEMORY),
            policy_anchor_reservoir: Vec::new(),
            last_policy_entry: None,
            prev_active_surprise: None,
            anchor_cursor: 0,
            jepa_updates: 0,
            policy_updates: 0,
            jepa_rollbacks: 0,
            policy_rollbacks: 0,
            pending_explicit_feedback: 0,
            last_jepa_loss_delta: None,
            last_policy_loss_delta: None,
        }
    }

    pub fn config(&self) -> &SleepPlasticityConfig {
        &self.config
    }

    pub fn set_config(&mut self, cfg: SleepPlasticityConfig) {
        self.config = cfg;
    }

    pub fn stats(&self) -> NeuralPlasticityStats {
        NeuralPlasticityStats {
            jepa_updates: self.jepa_updates,
            policy_updates: self.policy_updates,
            jepa_rollbacks: self.jepa_rollbacks,
            policy_rollbacks: self.policy_rollbacks,
            pending_jepa_windows: self.pending_jepa_windows.len(),
            pending_policy_samples: self.pending_policy_samples.len(),
            pending_explicit_feedback: self.pending_explicit_feedback,
            explicit_memory_len: self.explicit_policy_memory.len(),
            last_jepa_loss_delta: self.last_jepa_loss_delta,
            last_policy_loss_delta: self.last_policy_loss_delta,
        }
    }

    /// Resets the running scene context EMA (e.g. upon finishing sleep consolidation).
    pub fn reset_scene_context(&mut self) {
        self.running_scene_ctx.fill(0.0);
        self.prev_active_surprise = None;
        self.wake_trajectory.clear();
        self.steps_since_window = 0;
    }

    /// Records one completed wakefulness/idle cognitive tick without triggering GPU syncs.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_step(
        &mut self,
        sensory_vec: &[f32],
        memory_vec: &[f32],
        workspace_summary: &[f32],
        context_state: &[f32],
        policy_cues: PolicyCueFeatures,
        chosen_action: PolicyActionKind,
        is_idle: bool,
        is_novel_step: bool,
        surprise: f32,
        _epoch: u64,
    ) {
        if !self.config.enabled {
            return;
        }
        let d = self.dim;
        let is_active = !is_idle && sensory_vec.len() == d && l2_norm(sensory_vec) > 1e-4;

        if is_active {
            if l2_norm(&self.running_scene_ctx) <= 1e-4 {
                self.running_scene_ctx = l2_normalize(sensory_vec);
            } else {
                self.running_scene_ctx = blend_unit_vecs(
                    &[(&self.running_scene_ctx, 0.70), (sensory_vec, 0.30)],
                    d,
                );
            }
        }

        let sensory_norm = if is_active {
            l2_normalize(sensory_vec)
        } else {
            vec![0.0; d]
        };
        let mem_norm = if memory_vec.len() == d && l2_norm(memory_vec) > 1e-4 {
            l2_normalize(memory_vec)
        } else {
            vec![0.0; d]
        };
        let ctx_target = if l2_norm(&self.running_scene_ctx) > 1e-4 {
            self.running_scene_ctx.clone()
        } else if context_state.len() == d && l2_norm(context_state) > 1e-4 {
            l2_normalize(context_state)
        } else {
            deterministic_unit_vec(1, d)
        };

        if self.wake_trajectory.len() >= MAX_WAKE_TRAJECTORY {
            self.wake_trajectory.pop_front();
        }
        self.wake_trajectory.push_back(LiveStepSnapshot {
            sensory_vec: sensory_norm,
            memory_vec: mem_norm,
            context_target: ctx_target,
            is_active,
            is_novel: is_active && is_novel_step,
            surprise: if surprise.is_finite() {
                surprise.max(0.0)
            } else {
                0.0
            },
        });
        self.steps_since_window += 1;

        let win_len = self.config.window_len.max(4);
        let stride = self.config.window_stride.max(1);
        if self.wake_trajectory.len() >= win_len && self.steps_since_window >= stride {
            let start = self.wake_trajectory.len() - win_len;
            let slice: Vec<&LiveStepSnapshot> = self.wake_trajectory.iter().skip(start).collect();
            let mut sensory_vecs = Vec::with_capacity(win_len);
            let mut memory_vecs = Vec::with_capacity(win_len);
            let mut context_targets = Vec::with_capacity(win_len);
            let mut next_active_mask = Vec::with_capacity(win_len);
            let mut active_surp_sum = 0.0f32;
            let mut active_transitions = 0usize;
            let mut novel_steps = 0usize;

            for i in 0..win_len {
                sensory_vecs.push(slice[i].sensory_vec.clone());
                memory_vecs.push(slice[i].memory_vec.clone());
                context_targets.push(slice[i].context_target.clone());
                if slice[i].is_novel {
                    novel_steps += 1;
                }
                let next_active = slice.get(i + 1).map(|s| s.is_active).unwrap_or(false);
                next_active_mask.push(next_active);
                if next_active {
                    if let Some(next_snap) = slice.get(i + 1) {
                        active_surp_sum += next_snap.surprise;
                    }
                    active_transitions += 1;
                }
            }

            if active_transitions >= 2 && novel_steps >= 2 {
                let mean_surprise = active_surp_sum / (active_transitions as f32);
                if self.pending_jepa_windows.len() >= MAX_PENDING_JEPA_WINDOWS {
                    self.pending_jepa_windows.pop_front();
                }
                self.pending_jepa_windows.push_back((
                    WorldEpisode {
                        sensory_vecs,
                        memory_vecs,
                        context_targets,
                        next_active_mask,
                    },
                    mean_surprise,
                ));
                self.steps_since_window = 0;
            }
        }

        // Self-supervised policy trace + epistemic surprise-reduction credit assignment.
        if is_active {
            if let Some(prev_s) = self.prev_active_surprise {
                if surprise < prev_s - 0.12 {
                    if let Some(ref mut prev_entry) = self.last_policy_entry {
                        prev_entry.sample.target_value =
                            (prev_entry.sample.target_value + 0.14).clamp(0.05, 0.96);
                    }
                }
            }
            self.prev_active_surprise = Some(surprise);
        }

        if workspace_summary.len() == d && context_state.len() == d {
            let g_vals = policy_cues.expected_free_energy();
            let epistemic_probs = softmax_neg_g(&g_vals, 1.8);
            let epistemic_best = PolicyActionKind::from_index(argmax4(&epistemic_probs))
                .unwrap_or(PolicyActionKind::InternalRuminate);

            let entry = LivePolicyEntry {
                sample: PolicyEpisodeSample {
                    workspace_summary: workspace_summary.to_vec(),
                    context_state: context_state.to_vec(),
                    cues: policy_cues,
                    target_probs: epistemic_probs,
                    target_value: 0.78,
                },
                chosen_action,
                is_explicit: false,
                weight: 1.0,
            };
            self.last_policy_entry = Some(entry.clone());

            // Buffer implicit samples only when active choice disagreed with epistemic G ideal.
            let is_salient = !is_idle && chosen_action != epistemic_best;
            if is_salient {
                if self.pending_policy_samples.len() >= MAX_PENDING_POLICY_SAMPLES {
                    self.pending_policy_samples.pop_front();
                }
                self.pending_policy_samples.push_back(entry);
            }
        }
    }

    /// Attaches live user feedback to the latest observed policy state so offline sleep trains
    /// [`ActiveInferencePolicy`] toward `preferred` or reinforced/penalized `chosen_action`.
    pub fn record_policy_feedback(
        &mut self,
        preferred: Option<PolicyActionKind>,
        reward: f32,
    ) -> bool {
        let Some(mut entry) = self.last_policy_entry.clone() else {
            return false;
        };

        let chosen_idx = entry.chosen_action.index();
        if let Some(pref_kind) = preferred {
            let p_idx = pref_kind.index();
            let mut probs = [0.04f32; NUM_POLICY_ACTIONS];
            if let Some(slot) = probs.get_mut(p_idx) {
                *slot = 0.88;
            }
            entry.sample.target_probs = probs;
            entry.sample.target_value = 0.92;
        } else if reward >= 0.0 {
            let mut probs = [0.05f32; NUM_POLICY_ACTIONS];
            if let Some(slot) = probs.get_mut(chosen_idx) {
                *slot = 0.85;
            }
            entry.sample.target_probs = probs;
            entry.sample.target_value = (0.75 + 0.20 * reward.clamp(0.0, 1.0)).clamp(0.50, 0.98);
        } else {
            let base = softmax_neg_g(&entry.sample.cues.expected_free_energy(), 1.8);
            let mut probs = [0.0f32; NUM_POLICY_ACTIONS];
            let mut other_sum = 0.0f32;
            for (idx, p) in base.iter().enumerate() {
                if idx != chosen_idx {
                    probs[idx] = p.max(0.05);
                    other_sum += probs[idx];
                }
            }
            let remaining = 0.97f32;
            for (idx, p) in probs.iter_mut().enumerate() {
                if idx == chosen_idx {
                    *p = 0.03;
                } else if other_sum > 1e-6 {
                    *p = (*p / other_sum) * remaining;
                } else {
                    *p = remaining / 3.0;
                }
            }
            entry.sample.target_probs = probs;
            entry.sample.target_value = (0.35 + 0.25 * reward.clamp(-1.0, 0.0)).clamp(0.05, 0.45);
        }

        entry.is_explicit = true;
        entry.weight = self.config.explicit_feedback_weight.max(1.0);

        if self.explicit_policy_memory.len() >= MAX_EXPLICIT_POLICY_MEMORY {
            self.explicit_policy_memory.pop_front();
        }
        self.explicit_policy_memory.push_back(entry);
        self.pending_explicit_feedback = self.pending_explicit_feedback.saturating_add(1);
        true
    }

    /// Runs bounded mixed-replay consolidation for JEPA and/or Active Inference Policy during
    /// `ConsolidateSleep`, protecting prior knowledge with anchor distillation and rollback checks.
    pub fn consolidate_sleep(
        &mut self,
        model: &mut WorkspaceModel,
        policy: &mut ActiveInferencePolicy,
        ws_cfg: &WorkspaceConfig,
        memory: &AssociativeMemory,
        device: &Device,
    ) -> Result<Option<CognitiveAction>, WorkspaceError> {
        if !self.config.enabled {
            return Ok(None);
        }

        let mut jepa_windows = 0usize;
        let mut jepa_loss_before = 0.0f32;
        let mut jepa_loss_after = 0.0f32;
        let mut policy_samples = 0usize;
        let mut explicit_feedback_count = 0usize;
        let mut policy_loss_before = 0.0f32;
        let mut policy_loss_after = 0.0f32;

        // Phase A: JEPA Mixed-Replay + Anchor Distillation
        if self.pending_jepa_windows.len() >= self.config.min_live_jepa_windows {
            let mean_pending_surp = self
                .pending_jepa_windows
                .iter()
                .map(|(_, s)| *s)
                .sum::<f32>()
                / (self.pending_jepa_windows.len().max(1) as f32);
            if mean_pending_surp >= self.config.min_jepa_surprise {
                if let Some((w_cnt, b_loss, a_loss)) =
                    self.consolidate_jepa(model, ws_cfg, memory, device)?
                {
                    jepa_windows = w_cnt;
                    jepa_loss_before = b_loss;
                    jepa_loss_after = a_loss;
                    self.last_jepa_loss_delta = Some((b_loss, a_loss));
                }
            }
            self.pending_jepa_windows.clear();
        }

        // Phase B: Policy Mixed-Replay + KL Anchor Distillation
        if self.pending_explicit_feedback > 0
            || self.pending_policy_samples.len() >= self.config.min_live_policy_samples
        {
            if let Some((p_cnt, exp_cnt, b_loss, a_loss)) =
                self.consolidate_policy(policy, memory, device)?
            {
                policy_samples = p_cnt;
                explicit_feedback_count = exp_cnt;
                policy_loss_before = b_loss;
                policy_loss_after = a_loss;
                self.last_policy_loss_delta = Some((b_loss, a_loss));
            }
            self.pending_policy_samples.clear();
            self.pending_explicit_feedback = 0;
        }

        self.reset_scene_context();

        if jepa_windows > 0 || policy_samples > 0 {
            Ok(Some(CognitiveAction::ConsolidateNeuralWeights {
                jepa_windows,
                jepa_loss_before,
                jepa_loss_after,
                policy_samples,
                explicit_feedback_count,
                policy_loss_before,
                policy_loss_after,
            }))
        } else {
            Ok(None)
        }
    }

    fn consolidate_jepa(
        &mut self,
        model: &mut WorkspaceModel,
        ws_cfg: &WorkspaceConfig,
        memory: &AssociativeMemory,
        device: &Device,
    ) -> Result<Option<(usize, f32, f32)>, WorkspaceError> {
        let d = self.dim;
        let k = ws_cfg.num_slots.max(1);
        let win_len = self.config.window_len.max(4);
        if self.base_jepa_anchors.is_empty() {
            self.base_jepa_anchors =
                build_hebbian_anchor_episodes(memory, self.config.anchor_jepa_count.max(4), win_len, d);
        }

        let live_eps: Vec<WorldEpisode> = self
            .pending_jepa_windows
            .iter()
            .rev()
            .take(8)
            .map(|(ep, _)| ep.clone())
            .collect();
        let live_refs: Vec<&WorldEpisode> = live_eps.iter().collect();
        if live_refs.is_empty() {
            return Ok(None);
        }

        // Gather fixed base anchors + promoted recent anchors cleanly.
        let mut anchor_eps: Vec<WorldEpisode> = Vec::with_capacity(6);
        for ep in self.base_jepa_anchors.iter().take(4) {
            anchor_eps.push(ep.clone());
        }
        let prom_len = self.promoted_jepa_anchors.len();
        if prom_len > 0 {
            let take_prom = (6usize.saturating_sub(anchor_eps.len())).min(prom_len);
            for i in 0..take_prom {
                let idx = (self.anchor_cursor + i) % prom_len;
                if let Some(ep) = self.promoted_jepa_anchors.get(idx) {
                    anchor_eps.push(ep.clone());
                }
            }
            self.anchor_cursor = (self.anchor_cursor + take_prom) % prom_len.max(1);
        }
        let anchor_refs: Vec<&WorldEpisode> = anchor_eps.iter().collect();
        let steps = live_eps
            .iter()
            .chain(anchor_eps.iter())
            .map(|e| e.sensory_vecs.len())
            .min()
            .unwrap_or(0)
            .saturating_sub(1);
        if steps == 0 {
            return Ok(None);
        }

        let infer_device = device.clone().without_autodiff();
        let train_device = device.clone().autodiff();
        let teacher = model.clone().valid().to_device(&infer_device);

        // Precompute non-autodiff teacher targets across anchor trajectories (batched 2-sync readback).
        let b_anc = anchor_refs.len();
        let mut teacher_pred_targets: Vec<Tensor<2>> = Vec::with_capacity(steps);
        let mut teacher_ctx_targets: Vec<Tensor<2>> = Vec::with_capacity(steps);
        if b_anc > 0 {
            let mut t_slots = Tensor::<3>::zeros([b_anc, k, d], &infer_device);
            let mut raw_preds: Vec<Tensor<2>> = Vec::with_capacity(steps);
            let mut raw_ctxs: Vec<Tensor<2>> = Vec::with_capacity(steps);
            for t in 0..steps {
                let sen_t = build_batch_matrix(&anchor_refs, |ep| &ep.sensory_vecs[t], d, &infer_device);
                let mem_t = build_batch_matrix(&anchor_refs, |ep| &ep.memory_vecs[t], d, &infer_device);
                let out = teacher.forward_step_batched(t_slots, sen_t, mem_t);
                t_slots = out.next_slots;
                raw_preds.push(out.pred_next);
                raw_ctxs.push(out.context_state);
            }
            let cat_preds = Tensor::cat(raw_preds, 0);
            let cat_ctxs = Tensor::cat(raw_ctxs, 0);
            let pred_flat = cat_preds
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let ctx_flat = cat_ctxs
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let train_preds_all = Tensor::<2>::from_data(
                burn::tensor::TensorData::new(pred_flat, [steps * b_anc, d]),
                &train_device,
            );
            let train_ctxs_all = Tensor::<2>::from_data(
                burn::tensor::TensorData::new(ctx_flat, [steps * b_anc, d]),
                &train_device,
            );
            for t in 0..steps {
                let r0 = t * b_anc;
                let r1 = (t + 1) * b_anc;
                teacher_pred_targets.push(train_preds_all.clone().slice([r0..r1, 0..d]));
                teacher_ctx_targets.push(train_ctxs_all.clone().slice([r0..r1, 0..d]));
            }
        }

        let vicreg_cfg = VicRegJepaConfig {
            lambda_pred: 1.0,
            lambda_ctx: 0.35,
            lambda_var: self.config.lambda_jepa_vicreg,
            lambda_cov: self.config.lambda_jepa_vicreg * 0.08,
            lambda_slot_div: self.config.lambda_jepa_vicreg * 0.35,
            ..Default::default()
        };

        let mut cand = model.clone().valid().to_device(&train_device).train();
        let mut optimizer = AdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_grad_clipping(Some(GradientClippingConfig::Norm(0.5)))
            .init();

        let b_live = live_refs.len();
        let mut loss_before = 0.0f32;
        let mut loss_after = 0.0f32;
        let mut last_drift = 0.0f32;
        let n_steps = self.config.jepa_steps.max(1);

        for step_idx in 0..n_steps {
            let live_slots = Tensor::<3>::zeros([b_live, k, d], &train_device);
            let (live_total, live_pred, _, _, _, _, _) = unroll_bptt_chunk(
                &cand,
                &live_refs,
                live_slots,
                0,
                steps,
                d,
                &vicreg_cfg,
                &train_device,
            );

            let (total_loss, drift_scalar) = if b_anc > 0 {
                let mut a_slots = Tensor::<3>::zeros([b_anc, k, d], &train_device);
                let mut distill_acc: Option<Tensor<1>> = None;
                for t in 0..steps {
                    let sen_t =
                        build_batch_matrix(&anchor_refs, |ep| &ep.sensory_vecs[t], d, &train_device);
                    let mem_t =
                        build_batch_matrix(&anchor_refs, |ep| &ep.memory_vecs[t], d, &train_device);
                    let out = cand.forward_step_batched(a_slots, sen_t, mem_t);
                    a_slots = out.next_slots;
                    let d_pred = (out.pred_next * teacher_pred_targets[t].clone())
                        .sum_dim(1)
                        .mul_scalar(-1.0)
                        .add_scalar(1.0)
                        .mean();
                    let d_ctx = (out.context_state * teacher_ctx_targets[t].clone())
                        .sum_dim(1)
                        .mul_scalar(-1.0)
                        .add_scalar(1.0)
                        .mean();
                    let step_d = (d_pred + d_ctx) * 0.5;
                    distill_acc = Some(match distill_acc {
                        Some(acc) => acc + step_d,
                        None => step_d,
                    });
                }
                let distill_loss = distill_acc
                    .unwrap_or_else(|| Tensor::<1>::zeros([1], &train_device))
                    .div_scalar(steps as f32);
                let ds = distill_loss
                    .clone()
                    .try_into_scalar::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                (live_total + distill_loss * self.config.lambda_jepa_distill, ds)
            } else {
                (live_total, 0.0)
            };

            let pred_s = live_pred
                .try_into_scalar::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            if step_idx == 0 {
                loss_before = pred_s;
            }
            loss_after = pred_s;
            last_drift = drift_scalar;

            let grads = total_loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &cand);
            cand = optimizer.step(self.config.jepa_lr, cand, grad_params);
        }

        if loss_after.is_finite()
            && last_drift.is_finite()
            && last_drift <= self.config.max_anchor_drift
        {
            *model = cand.valid().to_device(&infer_device);
            self.jepa_updates = self.jepa_updates.saturating_add(1);
            for ep in live_eps.into_iter().take(2) {
                if self.promoted_jepa_anchors.len() >= MAX_PROMOTED_JEPA_ANCHORS {
                    self.promoted_jepa_anchors.pop_front();
                }
                self.promoted_jepa_anchors.push_back(ep);
            }
            Ok(Some((b_live, loss_before, loss_after)))
        } else {
            self.jepa_rollbacks = self.jepa_rollbacks.saturating_add(1);
            Ok(None)
        }
    }

    fn consolidate_policy(
        &mut self,
        policy: &mut ActiveInferencePolicy,
        memory: &AssociativeMemory,
        device: &Device,
    ) -> Result<Option<(usize, usize, f32, f32)>, WorkspaceError> {
        let d = self.dim;
        if self.policy_anchor_reservoir.is_empty() {
            self.policy_anchor_reservoir = build_policy_training_dataset(
                memory,
                self.config.anchor_policy_count.max(16),
                0x51ee_b007,
            );
        }

        let mut live_entries: Vec<LivePolicyEntry> = Vec::new();
        let exp_count = self.pending_explicit_feedback;
        if exp_count > 0 {
            for e in self.explicit_policy_memory.iter().rev().take(16) {
                live_entries.push(e.clone());
            }
            for e in self.pending_policy_samples.iter().rev().take(4) {
                live_entries.push(e.clone());
            }
        } else {
            for e in self.pending_policy_samples.iter().rev().take(16) {
                live_entries.push(e.clone());
            }
            for e in self.explicit_policy_memory.iter().rev().take(8) {
                live_entries.push(e.clone());
            }
        }
        if live_entries.is_empty() {
            return Ok(None);
        }

        let live_refs: Vec<&PolicyEpisodeSample> = live_entries.iter().map(|e| &e.sample).collect();
        let b_live = live_refs.len();
        let weights_vec: Vec<f32> = live_entries.iter().map(|e| e.weight.max(0.1)).collect();
        let weight_sum: f32 = weights_vec.iter().sum::<f32>().max(1e-4);

        let anchor_refs: Vec<&PolicyEpisodeSample> =
            self.policy_anchor_reservoir.iter().take(64).collect();

        let infer_device = device.clone().without_autodiff();
        let train_device = device.clone().autodiff();
        let teacher = policy.clone().valid().to_device(&infer_device);

        // Precompute non-autodiff teacher policy probabilities & critic values on anchors.
        let (a_ws_t, a_ctx_t, a_cue_t, a_g_t, teacher_probs_t, teacher_vals_t) =
            if !anchor_refs.is_empty() {
                let (aws, actx, acue, ag, _, _) =
                    pack_policy_batch(&anchor_refs, d, &infer_device);
                let (t_probs, _, t_vals, _) =
                    teacher.forward_full(aws, actx, acue, ag);
                let tp_vec = t_probs
                    .try_into_data()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                let tv_vec = t_vals
                    .try_into_data()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                let (aws_tr, actx_tr, acue_tr, ag_tr, _, _) =
                    pack_policy_batch(&anchor_refs, d, &train_device);
                let b_anc = anchor_refs.len();
                let tp_t = Tensor::<2>::from_data(
                    burn::tensor::TensorData::new(tp_vec, [b_anc, NUM_POLICY_ACTIONS]),
                    &train_device,
                );
                let tv_t = Tensor::<2>::from_data(
                    burn::tensor::TensorData::new(tv_vec, [b_anc, 1]),
                    &train_device,
                );
                (Some(aws_tr), Some(actx_tr), Some(acue_tr), Some(ag_tr), Some(tp_t), Some(tv_t))
            } else {
                (None, None, None, None, None, None)
            };

        let (l_ws, l_ctx, l_cue, l_g, l_tgt_p, l_tgt_v) =
            pack_policy_batch(&live_refs, d, &train_device);
        let l_w = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(weights_vec, [b_live, 1]),
            &train_device,
        );

        let mut cand = policy.clone().valid().to_device(&train_device).train();
        let mut optimizer = AdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
            .init();

        let mut loss_before = 0.0f32;
        let mut loss_after = 0.0f32;
        let mut last_kl = 0.0f32;
        let n_steps = self.config.policy_steps.max(1);

        for step_idx in 0..n_steps {
            let (_, log_p, v_pred, _) = cand.forward_full(
                l_ws.clone(),
                l_ctx.clone(),
                l_cue.clone(),
                l_g.clone(),
            );
            let ce_per_row = (log_p * l_tgt_p.clone()).sum_dim(1).mul_scalar(-1.0);
            let live_ce = (ce_per_row * l_w.clone()).sum().div_scalar(weight_sum);
            let val_per_row = (v_pred - l_tgt_v.clone()).square();
            let live_val = (val_per_row * l_w.clone()).sum().div_scalar(weight_sum);
            let live_loss = live_ce.clone() + live_val * 0.35;

            let (total_loss, kl_scalar) = if let (
                Some(aws),
                Some(actx),
                Some(acue),
                Some(ag),
                Some(tp),
                Some(tv),
            ) = (
                &a_ws_t,
                &a_ctx_t,
                &a_cue_t,
                &a_g_t,
                &teacher_probs_t,
                &teacher_vals_t,
            ) {
                let (_, s_log_p, s_val, _) = cand.forward_full(
                    aws.clone(),
                    actx.clone(),
                    acue.clone(),
                    ag.clone(),
                );
                let t_log_p = tp.clone().clamp_min(1e-6).log();
                let kl = (tp.clone() * (t_log_p - s_log_p)).sum_dim(1).mean();
                let val_dist = (s_val - tv.clone()).square().mean();
                let kl_s = kl
                    .clone()
                    .try_into_scalar::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                (
                    live_loss + (kl + val_dist * 0.35) * self.config.lambda_policy_distill,
                    kl_s,
                )
            } else {
                (live_loss, 0.0)
            };

            let live_s = live_ce
                .try_into_scalar::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            if step_idx == 0 {
                loss_before = live_s;
            }
            loss_after = live_s;
            last_kl = kl_scalar;

            let grads = total_loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &cand);
            cand = optimizer.step(self.config.policy_lr, cand, grad_params);
        }

        if loss_after.is_finite()
            && last_kl.is_finite()
            && last_kl <= self.config.max_policy_kl
        {
            *policy = cand.valid().to_device(&infer_device);
            self.policy_updates = self.policy_updates.saturating_add(1);
            Ok(Some((b_live, exp_count, loss_before, loss_after)))
        } else {
            self.policy_rollbacks = self.policy_rollbacks.saturating_add(1);
            Ok(None)
        }
    }
}

fn build_hebbian_anchor_episodes(
    memory: &AssociativeMemory,
    count: usize,
    win_len: usize,
    dim: usize,
) -> Vec<WorldEpisode> {
    let order = memory.concept_order();
    if order.is_empty() || count == 0 || win_len < 2 {
        return Vec::new();
    }

    let mut episodes = Vec::with_capacity(count);
    let n = order.len();
    for ep_idx in 0..count {
        let mut cur = order[(ep_idx.wrapping_mul(173).wrapping_add(7)) % n];
        let mut sensory_vecs = Vec::with_capacity(win_len);
        let mut memory_vecs = Vec::with_capacity(win_len);
        let mut context_targets = Vec::with_capacity(win_len);
        let mut next_active_mask = Vec::with_capacity(win_len);

        let anchor_vec = memory
            .concept_embedding(cur)
            .map(l2_normalize)
            .unwrap_or_else(|| deterministic_unit_vec(ep_idx as u64 + 1, dim));

        for step in 0..win_len {
            let is_idle_gap = step + 2 == win_len;
            if is_idle_gap {
                sensory_vecs.push(vec![0.0; dim]);
                memory_vecs.push(anchor_vec.clone());
            } else {
                let emb = memory
                    .concept_embedding(cur)
                    .map(l2_normalize)
                    .unwrap_or_else(|| anchor_vec.clone());
                sensory_vecs.push(emb.clone());
                memory_vecs.push(blend_unit_vecs(&[(&emb, 0.7), (&anchor_vec, 0.3)], dim));

                let lang = noema_core::LanguageTag::en();
                let next_cid = memory
                    .top_neighbors(cur, &lang, 4)
                    .into_iter()
                    .nth(step % 3)
                    .map(|(cid, _, _)| cid)
                    .unwrap_or_else(|| order[(ep_idx * 13 + step + 1) % n]);
                cur = next_cid;
            }
            context_targets.push(anchor_vec.clone());
        }
        for step in 0..win_len {
            let next_active = sensory_vecs
                .get(step + 1)
                .map(|v| l2_norm(v) > 1e-4)
                .unwrap_or(false);
            next_active_mask.push(next_active);
        }

        episodes.push(WorldEpisode {
            sensory_vecs,
            memory_vecs,
            context_targets,
            next_active_mask,
        });
    }
    episodes
}

fn softmax_neg_g(g: &[f32; NUM_POLICY_ACTIONS], gamma: f32) -> [f32; NUM_POLICY_ACTIONS] {
    let mut logits = [0.0f32; NUM_POLICY_ACTIONS];
    let mut max_l = f32::NEG_INFINITY;
    for (i, &gv) in g.iter().enumerate() {
        let l = -gamma * gv;
        logits[i] = l;
        if l > max_l {
            max_l = l;
        }
    }
    let mut sum = 0.0f32;
    for l in &mut logits {
        *l = (*l - max_l).exp();
        sum += *l;
    }
    if sum > 1e-8 {
        for l in &mut logits {
            *l /= sum;
        }
    }
    logits
}

fn argmax4(vals: &[f32; NUM_POLICY_ACTIONS]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use noema_core::{CognitiveAction, deterministic_unit_vec, l2_distance, stable_hash};
    use noema_memory::seed_english_lexicon;

    fn jepa_mean_sequence_l2(
        model: &WorkspaceModel,
        seq: &[Vec<f32>],
        cfg: &WorkspaceConfig,
        device: &Device,
    ) -> f32 {
        let infer = device.clone().without_autodiff();
        let valid = model.clone().valid().to_device(&infer);
        let mut slots = Tensor::<2>::zeros([cfg.num_slots, cfg.dim], &infer);
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for t in 0..(seq.len() - 1) {
            let s_t = Tensor::<2>::from_data(TensorData::new(seq[t].clone(), [1, cfg.dim]), &infer);
            let m_t = s_t.clone();
            let (ns, pred) = valid.forward_step(slots, s_t, m_t);
            slots = ns;
            let p_vec = pred
                .try_into_data()
                .expect("read")
                .try_to_vec::<f32>()
                .expect("vec");
            sum += l2_distance(&p_vec, &seq[t + 1]);
            cnt += 1;
        }
        sum / (cnt.max(1) as f32)
    }

    #[test]
    fn sleep_jepa_consolidation_reduces_novel_sequence_surprise_without_forgetting_anchors() {
        let device = Device::flex();
        device.seed(77);
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
        };
        let mut model = WorkspaceModel::new(&ws_cfg, &device);
        let mut policy = ActiveInferencePolicy::new(&crate::policy::PolicyConfig::for_dim(32), &device);
        let mem = seed_english_lexicon(32);

        let anchor_ep = build_hebbian_anchor_episodes(&mem, 1, 6, 32).remove(0);
        let anchor_seq: Vec<Vec<f32>> = anchor_ep
            .sensory_vecs
            .iter()
            .filter(|v| l2_norm(v) > 1e-4)
            .cloned()
            .collect();
        let anchor_l2_before = jepa_mean_sequence_l2(&model, &anchor_seq, &ws_cfg, &device);

        // Construct a novel deterministic 4-vector cycle absent from seed lexicon.
        let novel: Vec<Vec<f32>> = (0..4)
            .map(|i| deterministic_unit_vec(stable_hash(format!("novel_cycle_{i}").as_bytes()), 32))
            .collect();
        let novel_l2_before = jepa_mean_sequence_l2(&model, &novel, &ws_cfg, &device);

        let mut engine = SleepPlasticityEngine::new(
            32,
            SleepPlasticityConfig {
                window_len: 8,
                window_stride: 4,
                min_live_jepa_windows: 2,
                min_jepa_surprise: 0.20,
                jepa_steps: 10,
                jepa_lr: 4e-3,
                ..Default::default()
            },
        );

        let zero_ws = vec![0.0; 32];
        for tick in 0..16u64 {
            let s = &novel[(tick as usize) % 4];
            engine.observe_step(
                s,
                &zero_ws,
                s,
                s,
                PolicyCueFeatures::default(),
                PolicyActionKind::FocusAssociation,
                false,
                true,
                1.35,
                tick,
            );
        }

        let action = engine
            .consolidate_sleep(&mut model, &mut policy, &ws_cfg, &mem, &device)
            .expect("sleep consolidation succeeds");
        let Some(CognitiveAction::ConsolidateNeuralWeights {
            jepa_windows,
            jepa_loss_before,
            jepa_loss_after,
            ..
        }) = action
        else {
            panic!("expected ConsolidateNeuralWeights action, got {action:?}");
        };

        assert!(jepa_windows >= 2);
        assert!(
            jepa_loss_after < jepa_loss_before * 0.75,
            "expected JEPA training loss drop: {jepa_loss_before} -> {jepa_loss_after}"
        );
        assert_eq!(engine.stats().jepa_updates, 1);
        assert_eq!(engine.stats().jepa_rollbacks, 0);

        let novel_l2_after = jepa_mean_sequence_l2(&model, &novel, &ws_cfg, &device);
        let anchor_l2_after = jepa_mean_sequence_l2(&model, &anchor_seq, &ws_cfg, &device);
        assert!(
            novel_l2_after < novel_l2_before * 0.75,
            "expected novel sequence L2 distance to drop: {novel_l2_before} -> {novel_l2_after}"
        );
        assert!(
            (anchor_l2_after - anchor_l2_before).abs() < 0.35,
            "anchor prediction drifted too much: {anchor_l2_before} -> {anchor_l2_after}"
        );
    }
}
