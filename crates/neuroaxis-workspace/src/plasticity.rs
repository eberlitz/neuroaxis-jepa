//! Lifelong sleep neural plasticity for [`WorkspaceModel`] (JEPA + Sub-JEPA `SIGReg`) and
//! [`ActiveInferencePolicy`] via wakefulness trajectory capture, mixed-replay anchor
//! distillation, and KL/drift rollback safety.

use std::collections::{HashMap, HashSet, VecDeque};

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_core::{
    ACTION_COND_DIM, CognitiveAction, ConceptId, ModalityId, NUM_FUTURE_BRANCHES,
    PolicyActionKind, blend_unit_vecs, cosine_similarity, deterministic_unit_vec, l2_norm,
    l2_normalize,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel, quasimetric_from_coords};
use crate::perceptual_adapter::PerceptualAdapterBank;
use crate::policy::{
    ActiveInferencePolicy, NUM_POLICY_ACTIONS, PolicyCueFeatures, PolicyEpisodeSample,
    build_policy_training_dataset, pack_policy_batch,
};
use crate::world_model::{
    JepaTrainConfig, WorldEpisode, build_batch_matrix, unroll_bptt_chunk,
};

const MAX_WAKE_TRAJECTORY: usize = 128;
const MAX_PENDING_JEPA_WINDOWS: usize = 24;
const MAX_PROMOTED_JEPA_ANCHORS: usize = 24;
const MAX_PENDING_POLICY_SAMPLES: usize = 64;
const MAX_EXPLICIT_POLICY_MEMORY: usize = 64;
const MAX_VERIFIED_POLICY_ANCHORS: usize = 24;
const MAX_PENDING_PERCEPTUAL_PER_MODALITY: usize = 64;
const MAX_PERCEPTUAL_ANCHORS_PER_MODALITY: usize = 48;

fn default_min_perceptual_samples() -> usize {
    3
}
fn default_perceptual_steps() -> usize {
    24
}
fn default_perceptual_lr() -> f64 {
    4.0e-3
}
fn default_lambda_perceptual_distill() -> f32 {
    1.25
}
fn default_lambda_perceptual_contrast() -> f32 {
    0.30
}
fn default_min_perceptual_anchor_retention() -> f32 {
    0.85
}
fn default_max_perceptual_drift() -> f32 {
    0.35
}
fn default_lambda_jepa_sigreg() -> f32 {
    1.20
}
fn default_lambda_jepa_temporal() -> f32 {
    0.15
}
fn default_dream_replay_enabled() -> bool {
    true
}
fn default_max_dream_ratio() -> f32 {
    0.35
}
fn default_max_dream_dispersion() -> f32 {
    0.85
}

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
    #[serde(default = "default_lambda_jepa_sigreg")]
    pub lambda_jepa_sigreg: f32,
    #[serde(default = "default_lambda_jepa_temporal")]
    pub lambda_jepa_temporal: f32,
    pub min_live_policy_samples: usize,
    pub policy_steps: usize,
    pub policy_lr: f64,
    pub lambda_policy_distill: f32,
    pub explicit_feedback_weight: f32,
    pub max_anchor_drift: f32,
    pub max_policy_kl: f32,
    pub anchor_jepa_count: usize,
    pub anchor_policy_count: usize,
    #[serde(default = "default_min_perceptual_samples")]
    pub min_perceptual_samples: usize,
    #[serde(default = "default_perceptual_steps")]
    pub perceptual_steps: usize,
    #[serde(default = "default_perceptual_lr")]
    pub perceptual_lr: f64,
    #[serde(default = "default_lambda_perceptual_distill")]
    pub lambda_perceptual_distill: f32,
    #[serde(default = "default_lambda_perceptual_contrast")]
    pub lambda_perceptual_contrast: f32,
    #[serde(default = "default_min_perceptual_anchor_retention")]
    pub min_perceptual_anchor_retention: f32,
    #[serde(default = "default_max_perceptual_drift")]
    pub max_perceptual_drift: f32,
    /// Enable detached latent imagination replay ("dreaming") during `consolidate_jepa` (`M82`).
    #[serde(default = "default_dream_replay_enabled")]
    pub dream_replay_enabled: bool,
    /// Target ratio of imagined windows relative to real live windows (hard-clamped `<= 0.50` per `R-075`).
    #[serde(default = "default_max_dream_ratio")]
    pub max_dream_ratio: f32,
    /// Maximum mean epistemic dispersion allowed for a dream rollout window to enter replay (`M82`).
    #[serde(default = "default_max_dream_dispersion")]
    pub max_dream_dispersion: f32,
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
            lambda_jepa_sigreg: default_lambda_jepa_sigreg(),
            lambda_jepa_temporal: default_lambda_jepa_temporal(),
            min_live_policy_samples: 12,
            policy_steps: 18,
            policy_lr: 2.0e-3,
            lambda_policy_distill: 1.45,
            explicit_feedback_weight: 4.5,
            max_anchor_drift: 0.45,
            max_policy_kl: 0.20,
            anchor_jepa_count: 8,
            anchor_policy_count: 96,
            min_perceptual_samples: default_min_perceptual_samples(),
            perceptual_steps: default_perceptual_steps(),
            perceptual_lr: default_perceptual_lr(),
            lambda_perceptual_distill: default_lambda_perceptual_distill(),
            lambda_perceptual_contrast: default_lambda_perceptual_contrast(),
            min_perceptual_anchor_retention: default_min_perceptual_anchor_retention(),
            max_perceptual_drift: default_max_perceptual_drift(),
            dream_replay_enabled: default_dream_replay_enabled(),
            max_dream_ratio: default_max_dream_ratio(),
            max_dream_dispersion: default_max_dream_dispersion(),
        }
    }
}

/// Result of a bounded wake-time online micro-adaptation pass on a perceptual adapter (`M31`).
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineMicroAdaptReport {
    pub modality: ModalityId,
    pub samples: usize,
    pub steps_run: usize,
    pub loss_before: f32,
    pub loss_after: f32,
    pub mean_anchor_drift: f32,
    pub anchor_retention: f32,
    pub committed: bool,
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
    #[serde(default)]
    pub perceptual_updates: u64,
    #[serde(default)]
    pub perceptual_rollbacks: u64,
    #[serde(default)]
    pub pending_perceptual_samples: usize,
    #[serde(default)]
    pub last_perceptual_retention: Option<f32>,
    #[serde(default)]
    pub dream_windows_accepted: u64,
    #[serde(default)]
    pub dream_windows_rejected_dispersion: u64,
}

/// Detached latent imagination replay window tagged for `M67` quarantine (`M82`, `R-188`, `R-213`).
#[derive(Debug, Clone)]
pub struct DreamReplayWindow {
    pub episode: WorldEpisode,
    /// Always `true` for synthesized rollouts; never written to `AssociativeMemory` or anchors.
    pub is_imagination: bool,
    pub mean_dispersion: f32,
}

/// Synthesizes detached open-loop latent imagination windows from real seed episodes (`M82`,
/// `R-075`, `R-188`, `R-213`, `R-214`). Runs strictly under `without_autodiff()`, hard-caps output
/// at `max_dreams.min(seed_eps.len())` (`<= 50%` imagined ratio), filters out non-finite or
/// high-dispersion rollouts, and tags every accepted window `is_imagination = true` (`M67`).
pub fn synthesize_dream_jepa_windows(
    teacher: &WorkspaceModel,
    ws_cfg: &WorkspaceConfig,
    seed_eps: &[WorldEpisode],
    max_dreams: usize,
    win_len: usize,
    max_dispersion: f32,
    device: &Device,
) -> (Vec<DreamReplayWindow>, usize) {
    let cap = max_dreams.min(seed_eps.len());
    if cap == 0 || win_len < 2 {
        return (Vec::new(), 0);
    }
    let infer_dev = device.clone().without_autodiff();
    let d = ws_cfg.dim.max(1);
    let k = ws_cfg.num_slots.max(1);
    let mut accepted = Vec::with_capacity(cap);
    let mut rejected = 0usize;
    let mut well_bank: Vec<Vec<f32>> = Vec::new();
    for s in seed_eps {
        for v in &s.sensory_vecs {
            if v.len() == d && well_bank.len() < 256 {
                well_bank.push(l2_normalize(v));
            }
        }
    }

    for seed in seed_eps.iter().take(cap) {
        let Some(first_sen) = seed.sensory_vecs.first() else {
            continue;
        };
        let Some(first_mem) = seed.memory_vecs.first() else {
            continue;
        };
        if first_sen.len() != d || first_mem.len() != d {
            continue;
        }
        let mut cur_sen = l2_normalize(first_sen);
        let cur_mem = l2_normalize(first_mem);
        let first_ctx = seed
            .context_targets
            .first()
            .filter(|v| v.len() == d)
            .cloned()
            .unwrap_or_else(|| vec![0.0; d]);
        let mut slots = Tensor::<3>::zeros([1, k, d], &infer_dev);
        let mut sensory_vecs = Vec::with_capacity(win_len);
        let mut memory_vecs = Vec::with_capacity(win_len);
        let mut context_targets = Vec::with_capacity(win_len);
        let mut next_active_mask = Vec::with_capacity(win_len.saturating_sub(1));
        let mut disp_sum = 0.0_f32;
        let mut ok = true;

        sensory_vecs.push(cur_sen.clone());
        memory_vecs.push(cur_mem.clone());
        context_targets.push(first_ctx);

        for step_idx in 0..(win_len - 1) {
            let sen_t = Tensor::<2>::from_data(
                burn::tensor::TensorData::new(cur_sen.clone(), [1, d]),
                &infer_dev,
            );
            let mem_t = Tensor::<2>::from_data(
                burn::tensor::TensorData::new(cur_mem.clone(), [1, d]),
                &infer_dev,
            );
            let out = teacher.forward_step_batched(slots, sen_t, mem_t);
            // Sample a committed discrete branch from `branch_pi` (zero centroid averaging, `M146-4`, `R-389`).
            let nb = out.branch_pi.dims()[1].max(1);
            let pi_vec = out
                .branch_pi
                .try_into_data()
                .ok()
                .and_then(|dt| dt.try_to_vec::<f32>().ok())
                .unwrap_or_else(|| vec![1.0 / nb as f32; nb]);
            let mut h = (step_idx as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((accepted.len() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let u = (((h ^ (h >> 27)) >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
            let mut cdf = 0.0f32;
            let mut picked = nb - 1;
            for (ki, &p) in pi_vec.iter().enumerate() {
                cdf += p.max(0.0);
                if u <= cdf {
                    picked = ki;
                    break;
                }
            }
            let k_slots = out.pred_branch_slots.dims()[2];
            slots = out
                .pred_branch_slots
                .clone()
                .slice([0..1, picked..(picked + 1), 0..k_slots, 0..d])
                .squeeze_dim::<3>(1);
            let model_disp_v = out
                .epistemic_dispersion
                .try_into_data()
                .ok()
                .and_then(|dt| dt.try_to_vec::<f32>().ok())
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::INFINITY);
            let mut pred_v = out
                .pred_branches
                .slice([0..1, picked..(picked + 1), 0..d])
                .try_into_data()
                .ok()
                .and_then(|dt| dt.try_to_vec::<f32>().ok())
                .unwrap_or_default();
            let ctx_v = out
                .context_state
                .try_into_data()
                .ok()
                .and_then(|dt| dt.try_to_vec::<f32>().ok())
                .unwrap_or_default();
            if !model_disp_v.is_finite()
                || pred_v.len() != d
                || ctx_v.len() != d
                || !pred_v.iter().all(|v| v.is_finite())
                || !ctx_v.iter().all(|v| v.is_finite())
            {
                ok = false;
                break;
            }
            let pred_norm = l2_normalize(&pred_v);
            let mut best_well_sim = 0.0f32;
            let mut best_well_idx: Option<usize> = None;
            for (wi, wv) in well_bank.iter().enumerate() {
                let sim = cosine_similarity(&pred_norm, wv);
                if sim > best_well_sim {
                    best_well_sim = sim;
                    best_well_idx = Some(wi);
                }
            }
            // Soft Modern-Hopfield multi-well attraction every 2 steps (`M146-4` Spec #3).
            if (step_idx + 1) % 2 == 0 && best_well_sim >= 0.55 {
                if let Some(wi) = best_well_idx {
                    let wv = &well_bank[wi];
                    let mut blended = Vec::with_capacity(d);
                    for j in 0..d {
                        blended.push(0.80 * pred_norm[j] + 0.20 * wv[j]);
                    }
                    pred_v = l2_normalize(&blended);
                }
            } else {
                pred_v = pred_norm;
            }
            let disp_v = if !well_bank.is_empty() {
                crate::model::compute_epistemic_ignorance(best_well_sim, 0.0)
            } else {
                model_disp_v
            };
            disp_sum += disp_v.max(0.0);
            cur_sen = pred_v;
            sensory_vecs.push(cur_sen.clone());
            memory_vecs.push(cur_mem.clone());
            context_targets.push(l2_normalize(&ctx_v));
            next_active_mask.push(true);
        }

        let mean_disp = disp_sum / ((win_len - 1).max(1) as f32);
        if !ok || !mean_disp.is_finite() || mean_disp > max_dispersion {
            rejected += 1;
            continue;
        }
        accepted.push(DreamReplayWindow {
            episode: WorldEpisode {
                sensory_vecs,
                sensory_entities: Vec::new(),
                memory_vecs,
                context_targets,
                next_active_mask,
                action_conds: Vec::new(),
            },
            is_imagination: true,
            mean_dispersion: mean_disp,
        });
    }
    (accepted, rejected)
}

#[derive(Debug, Clone)]
struct LiveStepSnapshot {
    sensory_vec: Vec<f32>,
    memory_vec: Vec<f32>,
    context_target: Vec<f32>,
    slots_before: Option<Vec<f32>>,
    action_cond: Option<[f32; ACTION_COND_DIM]>,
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

#[derive(Debug, Clone)]
struct PerceptualSampleEntry {
    concept_id: ConceptId,
    raw_features: Vec<f32>,
    similarity: f32,
    was_induced: bool,
    epoch: u64,
}

#[derive(Debug, Clone)]
struct PerceptualAnchorEntry {
    concept_id: ConceptId,
    raw_features: Vec<f32>,
    epoch: u64,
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
    pending_jepa_windows: VecDeque<(WorldEpisode, Option<Vec<f32>>, f32)>,
    base_jepa_anchors: Vec<WorldEpisode>,
    promoted_jepa_anchors: VecDeque<WorldEpisode>,
    pending_policy_samples: VecDeque<LivePolicyEntry>,
    explicit_policy_memory: VecDeque<LivePolicyEntry>,
    policy_anchor_reservoir: Vec<PolicyEpisodeSample>,
    verified_policy_anchors: VecDeque<PolicyEpisodeSample>,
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
    pending_perceptual_samples: HashMap<ModalityId, VecDeque<PerceptualSampleEntry>>,
    perceptual_anchors: HashMap<ModalityId, VecDeque<PerceptualAnchorEntry>>,
    perceptual_updates: u64,
    perceptual_rollbacks: u64,
    last_perceptual_retention: Option<f32>,
    dream_windows_accepted: u64,
    dream_windows_rejected_dispersion: u64,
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
            verified_policy_anchors: VecDeque::with_capacity(MAX_VERIFIED_POLICY_ANCHORS),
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
            pending_perceptual_samples: HashMap::new(),
            perceptual_anchors: HashMap::new(),
            perceptual_updates: 0,
            perceptual_rollbacks: 0,
            last_perceptual_retention: None,
            dream_windows_accepted: 0,
            dream_windows_rejected_dispersion: 0,
        }
    }

    pub fn config(&self) -> &SleepPlasticityConfig {
        &self.config
    }

    pub(crate) fn jepa_lr(&self) -> f64 {
        self.config.jepa_lr
    }

    pub(crate) fn set_jepa_lr(&mut self, lr: f64) {
        if lr.is_finite() && lr > 0.0 {
            self.config.jepa_lr = lr;
        }
    }

    pub fn set_config(&mut self, cfg: SleepPlasticityConfig) {
        self.config = cfg;
    }

    /// Number of verified real-episode non-idle policy anchors held for sleep preservation.
    pub fn verified_policy_anchor_len(&self) -> usize {
        self.verified_policy_anchors.len()
    }

    fn push_verified_policy_anchor(&mut self, sample: PolicyEpisodeSample) {
        if sample.cues.is_idle >= 0.5 {
            return;
        }
        self.verified_policy_anchors.retain(|existing| {
            cosine_similarity(&existing.workspace_summary, &sample.workspace_summary) < 0.92
        });
        if self.verified_policy_anchors.len() >= MAX_VERIFIED_POLICY_ANCHORS {
            self.verified_policy_anchors.pop_front();
        }
        self.verified_policy_anchors.push_back(sample);
    }

    /// Removes expired quarantine `ConceptId`s from pending perceptual buffers and anchors.
    pub fn purge_expired_concepts(&mut self, expired: &[ConceptId]) {
        if expired.is_empty() {
            return;
        }
        let exp: std::collections::HashSet<ConceptId> = expired.iter().copied().collect();
        for q in self.pending_perceptual_samples.values_mut() {
            q.retain(|s| !exp.contains(&s.concept_id));
        }
        for q in self.perceptual_anchors.values_mut() {
            q.retain(|a| !exp.contains(&a.concept_id));
        }
    }

    pub fn stats(&self) -> NeuralPlasticityStats {
        let pending_perceptual_samples: usize = self
            .pending_perceptual_samples
            .values()
            .map(VecDeque::len)
            .sum();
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
            perceptual_updates: self.perceptual_updates,
            perceptual_rollbacks: self.perceptual_rollbacks,
            pending_perceptual_samples,
            last_perceptual_retention: self.last_perceptual_retention,
            dream_windows_accepted: self.dream_windows_accepted,
            dream_windows_rejected_dispersion: self.dream_windows_rejected_dispersion,
        }
    }

    /// Records a raw perceptual descriptor observed during wakefulness so offline sleep can adapt
    /// that modality's [`ModalAdapterModule`](crate::perceptual_adapter::ModalAdapterModule).
    pub fn observe_perceptual_sample(
        &mut self,
        modality: ModalityId,
        raw_features: Vec<f32>,
        concept_id: ConceptId,
        similarity: f32,
        was_induced: bool,
        epoch: u64,
    ) {
        if !self.config.enabled || raw_features.is_empty() || l2_norm(&raw_features) <= 1e-6 {
            return;
        }
        let norm_raw = l2_normalize(&raw_features);
        let q = self.pending_perceptual_samples.entry(modality).or_default();
        if q.len() >= MAX_PENDING_PERCEPTUAL_PER_MODALITY {
            q.pop_front();
        }
        q.push_back(PerceptualSampleEntry {
            concept_id,
            raw_features: norm_raw,
            similarity,
            was_induced,
            epoch,
        });
    }

    /// Registers a protected perceptual anchor for `modality` so subsequent sleep consolidation
    /// and wake-time ER-ACE micro-adaptation preserve its representation without collision.
    pub fn register_perceptual_anchor(
        &mut self,
        modality: ModalityId,
        concept_id: ConceptId,
        raw_features: Vec<f32>,
        epoch: u64,
    ) {
        if raw_features.is_empty() || l2_norm(&raw_features) <= 1e-6 {
            return;
        }
        let norm_raw = l2_normalize(&raw_features);
        let anc_q = self.perceptual_anchors.entry(modality).or_default();
        if !anc_q.iter().any(|a| a.concept_id == concept_id) {
            if anc_q.len() >= MAX_PERCEPTUAL_ANCHORS_PER_MODALITY {
                anc_q.pop_front();
            }
            anc_q.push_back(PerceptualAnchorEntry {
                concept_id,
                raw_features: norm_raw,
                epoch,
            });
        }
    }

    /// Rewrites buffered perceptual sample and anchor IDs after `UnifyConcepts` merges concepts.
    pub fn remap_unified_concepts(&mut self, memory: &AssociativeMemory) {
        for q in self.pending_perceptual_samples.values_mut() {
            for entry in q.iter_mut() {
                entry.concept_id = memory.canonical_id(entry.concept_id);
            }
        }
        for q in self.perceptual_anchors.values_mut() {
            for entry in q.iter_mut() {
                entry.concept_id = memory.canonical_id(entry.concept_id);
            }
        }
    }

    /// Consolidates per-modality perceptual adapters (`modality -> dim`) during `ConsolidateSleep`
    /// using mixed-replay, cross-concept contrast, and protected anchor distillation with rollback.
    pub fn consolidate_perceptual_adapters(
        &mut self,
        adapters: &mut PerceptualAdapterBank,
        memory: &mut AssociativeMemory,
        device: &Device,
    ) -> Result<Vec<CognitiveAction>, WorkspaceError> {
        if !self.config.enabled {
            return Ok(Vec::new());
        }

        let mut ready_modalities: Vec<ModalityId> = self
            .pending_perceptual_samples
            .iter()
            .filter(|(_, q)| q.len() >= self.config.min_perceptual_samples.max(1))
            .map(|(m, _)| m.clone())
            .collect();
        ready_modalities.sort();

        let mut emitted = Vec::new();
        let d = self.dim;
        let infer_device = device.clone().without_autodiff();
        let train_device = device.clone().autodiff();

        for modality in ready_modalities {
            let drained: Vec<PerceptualSampleEntry> = self
                .pending_perceptual_samples
                .remove(&modality)
                .map(|q| q.into_iter().collect())
                .unwrap_or_default();
            let Some(in_dim) = drained.last().map(|s| s.raw_features.len()) else {
                continue;
            };
            if in_dim == 0 {
                continue;
            }

            let samples: Vec<PerceptualSampleEntry> = drained
                .into_iter()
                .filter(|s| s.raw_features.len() == in_dim)
                .map(|mut s| {
                    s.concept_id = memory.canonical_id(s.concept_id);
                    s
                })
                .collect();
            if samples.len() < self.config.min_perceptual_samples.max(1) {
                continue;
            }

            adapters.ensure_adapter(&modality, in_dim, d, &infer_device)?;
            let base_infer = adapters.base_tensor(&modality, &infer_device)?;
            let base_train = adapters.base_tensor(&modality, &train_device)?;

            // Group live samples by canonical ConceptId and construct alignment targets.
            let mut by_cid: HashMap<ConceptId, Vec<&PerceptualSampleEntry>> = HashMap::new();
            for s in &samples {
                by_cid.entry(s.concept_id).or_default().push(s);
            }
            // Prevent single-class encoder collapse when all live samples share one ConceptId.
            if by_cid.len() < 2 {
                continue;
            }
            let mut target_by_cid: HashMap<ConceptId, Vec<f32>> = HashMap::new();
            for &cid in by_cid.keys() {
                let c_emb = memory.concept_embedding(cid).map(l2_normalize);
                let m_proto = memory.modality_prototype(cid, &modality).map(l2_normalize);
                let target = if !memory.is_nameless(cid) {
                    match (c_emb, m_proto) {
                        (Some(ce), Some(mp)) => {
                            if in_dim == d {
                                blend_unit_vecs(&[(&ce, 0.25), (&mp, 0.75)], d)
                            } else {
                                blend_unit_vecs(&[(&ce, 0.70), (&mp, 0.30)], d)
                            }
                        }
                        (Some(ce), None) => ce,
                        (None, Some(mp)) => mp,
                        (None, None) => deterministic_unit_vec(cid.0 as u64 + 1, d),
                    }
                } else {
                    match (m_proto, c_emb) {
                        (Some(mp), _) => mp,
                        (None, Some(ce)) => ce,
                        (None, None) => deterministic_unit_vec(cid.0 as u64 + 1, d),
                    }
                };
                target_by_cid.insert(cid, target);
            }

            let b_live = samples.len();
            let mut live_x_flat = Vec::with_capacity(b_live * in_dim);
            let mut live_t_flat = Vec::with_capacity(b_live * d);
            for s in &samples {
                live_x_flat.extend_from_slice(&s.raw_features);
                if let Some(tgt) = target_by_cid.get(&s.concept_id) {
                    live_t_flat.extend_from_slice(tgt);
                } else {
                    live_t_flat.extend_from_slice(&deterministic_unit_vec(1, d));
                }
            }

            let mut diff_mask_flat = vec![0.0f32; b_live * b_live];
            let mut diff_pairs = 0.0f32;
            for i in 0..b_live {
                for j in 0..b_live {
                    if samples[i].concept_id != samples[j].concept_id {
                        diff_mask_flat[i * b_live + j] = 1.0;
                        diff_pairs += 1.0;
                    }
                }
            }

            // Build protected anchors (previous anchors, or Cycle-1 nameless reference concepts).
            let mut anchor_list: Vec<PerceptualAnchorEntry> = self
                .perceptual_anchors
                .get(&modality)
                .map(|q| {
                    q.iter()
                        .filter(|a| a.raw_features.len() == in_dim)
                        .map(|a| PerceptualAnchorEntry {
                            concept_id: memory.canonical_id(a.concept_id),
                            raw_features: a.raw_features.clone(),
                            epoch: a.epoch,
                        })
                        .collect()
                })
                .unwrap_or_default();
            if anchor_list.is_empty() {
                let mut seen = HashSet::new();
                for s in &samples {
                    if memory.is_nameless(s.concept_id) && seen.insert(s.concept_id) {
                        anchor_list.push(PerceptualAnchorEntry {
                            concept_id: s.concept_id,
                            raw_features: s.raw_features.clone(),
                            epoch: s.epoch,
                        });
                        if anchor_list.len() >= 6 {
                            break;
                        }
                    }
                }
            }

            let managed_ref = adapters
                .get(&modality)
                .ok_or_else(|| WorkspaceError::InvalidConfig(format!("missing adapter '{modality}'")))?;
            let is_first_update = managed_ref.updates == 0;
            let needs_adaptation = is_first_update
                || samples
                    .iter()
                    .any(|s| s.was_induced || s.similarity < 0.72);
            if !needs_adaptation {
                continue;
            }
            let teacher_mod = managed_ref
                .module
                .clone()
                .valid()
                .to_device(&infer_device);

            let (sm_inf, tm_inf) = adapters.mean_tensors(&modality, &infer_device);
            let (sm_tr, tm_tr) = adapters.mean_tensors(&modality, &train_device);

            let b_anc = anchor_list.len();
            let (anc_x_flat, teacher_anc_cpu, teacher_anc_tr, er_ace_mask_tr, er_ace_pairs) =
                if b_anc > 0 {
                    let mut af = Vec::with_capacity(b_anc * in_dim);
                    for a in &anchor_list {
                        af.extend_from_slice(&a.raw_features);
                    }
                    let anc_x_inf = Tensor::<2>::from_data(
                        TensorData::new(af.clone(), [b_anc, in_dim]),
                        &infer_device,
                    );
                    let t_out = if is_first_update && sm_inf.is_none() && tm_inf.is_none() {
                        crate::model::l2_normalize_rows(anc_x_inf.matmul(base_infer.clone()), d)
                    } else {
                        teacher_mod.forward_with_base_and_means(
                            anc_x_inf,
                            base_infer.clone(),
                            sm_inf.clone(),
                            tm_inf.clone(),
                        )
                    };
                    let t_cpu = t_out
                        .try_into_data()
                        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                        .try_to_vec::<f32>()
                        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                    let t_tr = Tensor::<2>::from_data(
                        TensorData::new(t_cpu.clone(), [b_anc, d]),
                        &train_device,
                    );
                    // ER-ACE asymmetric old-vs-new mask: 1.0 when live sample != anchor concept.
                    let mut ace_mask = vec![0.0f32; b_live * b_anc];
                    let mut ace_cnt = 0.0f32;
                    for (i, s) in samples.iter().enumerate() {
                        for (j, a) in anchor_list.iter().enumerate() {
                            if s.concept_id != a.concept_id {
                                ace_mask[i * b_anc + j] = 1.0;
                                ace_cnt += 1.0;
                            }
                        }
                    }
                    let ace_mask_t = if ace_cnt > 0.0 {
                        Some(Tensor::<2>::from_data(
                            TensorData::new(ace_mask, [b_live, b_anc]),
                            &train_device,
                        ))
                    } else {
                        None
                    };
                    (af, t_cpu, Some(t_tr), ace_mask_t, ace_cnt)
                } else {
                    (Vec::new(), Vec::new(), None, None, 0.0)
                };

            let live_x_tr =
                Tensor::<2>::from_data(TensorData::new(live_x_flat.clone(), [b_live, in_dim]), &train_device);
            let live_t_tr =
                Tensor::<2>::from_data(TensorData::new(live_t_flat, [b_live, d]), &train_device);
            let diff_mask_tr = Tensor::<2>::from_data(
                TensorData::new(diff_mask_flat, [b_live, b_live]),
                &train_device,
            );
            let anc_x_tr = if b_anc > 0 {
                Some(Tensor::<2>::from_data(
                    TensorData::new(anc_x_flat.clone(), [b_anc, in_dim]),
                    &train_device,
                ))
            } else {
                None
            };

            let mut cand = teacher_mod.clone().valid().to_device(&train_device).train();
            let mut optimizer = AdamWConfig::new()
                .with_weight_decay(1e-4)
                .init()
                .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());

            let n_steps = self.config.perceptual_steps.max(1);
            let mut loss_before = 0.0f32;
            let mut loss_after = 0.0f32;

            for step_idx in 0..n_steps {
                let pred_live = cand.forward_with_base_and_means(
                    live_x_tr.clone(),
                    base_train.clone(),
                    sm_tr.clone(),
                    tm_tr.clone(),
                );
                let align_loss = (pred_live.clone() * live_t_tr.clone())
                    .sum_dim(1)
                    .mul_scalar(-1.0)
                    .add_scalar(1.0)
                    .mean();

                let mut supervised_loss = if diff_pairs > 0.0 {
                    let sim_mat = pred_live.clone().matmul(pred_live.clone().transpose());
                    let margin = activation::relu(sim_mat.sub_scalar(0.25)) * diff_mask_tr.clone();
                    let contrast = margin.sum().div_scalar(diff_pairs);
                    align_loss + contrast * self.config.lambda_perceptual_contrast
                } else {
                    align_loss
                };

                // ER-ACE asymmetric old-vs-new repulsion (Caccia et al., ICLR 2022):
                // pushes new concepts away from frozen prior-cycle anchor embeddings without
                // double-counting intra-batch contrast on Cycle 1 bootstrap.
                if !is_first_update {
                    if let (Some(t_anc), Some(ace_mask)) = (&teacher_anc_tr, &er_ace_mask_tr) {
                        if er_ace_pairs > 0.0 {
                            let cross_sim = pred_live.matmul(t_anc.clone().detach().transpose());
                            let hinge = activation::relu(cross_sim.sub_scalar(0.25))
                                .square()
                                * ace_mask.clone();
                            let er_ace_loss = hinge.sum().div_scalar(er_ace_pairs);
                            supervised_loss = supervised_loss
                                + er_ace_loss * (self.config.lambda_perceptual_contrast * 0.75);
                        }
                    }
                }

                let total_loss = if let (Some(ax), Some(t_anc)) = (&anc_x_tr, &teacher_anc_tr) {
                    let pred_anc = cand.forward_with_base_and_means(
                        ax.clone(),
                        base_train.clone(),
                        sm_tr.clone(),
                        tm_tr.clone(),
                    );
                    let row_drift = (pred_anc * t_anc.clone())
                        .sum_dim(1)
                        .mul_scalar(-1.0)
                        .add_scalar(1.0)
                        .reshape([b_anc]);
                    let raw_w = row_drift
                        .clone()
                        .detach()
                        .clamp_min(0.0)
                        .mul_scalar(3.0)
                        .add_scalar(1.0);
                    let mean_w = raw_w.clone().mean().clamp_min(1e-4);
                    let distill = (row_drift * (raw_w / mean_w)).mean();
                    supervised_loss.clone() + distill * self.config.lambda_perceptual_distill
                } else {
                    supervised_loss.clone()
                };

                if step_idx == 0 || step_idx + 1 == n_steps {
                    let sup_val = supervised_loss
                        .try_into_scalar::<f32>()
                        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                    if step_idx == 0 {
                        loss_before = sup_val;
                    }
                    loss_after = sup_val;
                }

                let grads = total_loss.backward();
                let grad_params = GradientsParams::from_grads(grads, &cand);
                cand = optimizer.step(self.config.perceptual_lr, cand, grad_params);
            }

            let mut cand_valid = cand.valid().to_device(&infer_device);
            let live_x_inf =
                Tensor::<2>::from_data(TensorData::new(live_x_flat, [b_live, in_dim]), &infer_device);
            let cand_live_flat = cand_valid
                .forward_with_base_and_means(
                    live_x_inf.clone(),
                    base_infer.clone(),
                    sm_inf.clone(),
                    tm_inf.clone(),
                )
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

            // Compute updated prototype per concept in `samples`.
            let mut sum_by_cid: HashMap<ConceptId, Vec<f32>> = HashMap::new();
            for (i, s) in samples.iter().enumerate() {
                if let Some(vec_i) = cand_live_flat.get(i * d..(i + 1) * d) {
                    let acc = sum_by_cid.entry(s.concept_id).or_insert_with(|| vec![0.0; d]);
                    for (dst, &src) in acc.iter_mut().zip(vec_i.iter()) {
                        *dst += src;
                    }
                }
            }
            let updated_protos: HashMap<ConceptId, Vec<f32>> = sum_by_cid
                .into_iter()
                .map(|(cid, acc)| (cid, l2_normalize(&acc)))
                .collect();

            // Build candidate prototype lookup map matching post-commit memory state.
            let mut proto_map: HashMap<ConceptId, Vec<f32>> =
                memory.modality_prototypes_for(&modality).into_iter().collect();
            for (cid, new_p) in &updated_protos {
                proto_map.insert(*cid, new_p.clone());
            }
            let proto_list: Vec<(ConceptId, Vec<f32>)> = proto_map.into_iter().collect();

            let (mean_drift, anchor_retention) = if b_anc > 0 {
                let anc_x_inf = Tensor::<2>::from_data(
                    TensorData::new(anc_x_flat, [b_anc, in_dim]),
                    &infer_device,
                );
                let cand_anc_flat = cand_valid
                    .forward_with_base_and_means(
                        anc_x_inf,
                        base_infer,
                        sm_inf.clone(),
                        tm_inf.clone(),
                    )
                    .try_into_data()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                let mut drift_sum = 0.0f32;
                let mut retained = 0usize;
                for (i, a) in anchor_list.iter().enumerate() {
                    let c_vec = &cand_anc_flat[i * d..(i + 1) * d];
                    let t_vec = &teacher_anc_cpu[i * d..(i + 1) * d];
                    drift_sum += 1.0 - cosine_similarity(c_vec, t_vec);
                    let best_cid = proto_list
                        .iter()
                        .max_by(|(_, pa), (_, pb)| {
                            cosine_similarity(c_vec, pa).total_cmp(&cosine_similarity(c_vec, pb))
                        })
                        .map(|(cid, _)| *cid);
                    if best_cid == Some(a.concept_id) {
                        retained += 1;
                    }
                }
                (drift_sum / (b_anc as f32), (retained as f32) / (b_anc as f32))
            } else {
                let teacher_live_out = if is_first_update && sm_inf.is_none() && tm_inf.is_none() {
                    crate::model::l2_normalize_rows(live_x_inf.clone().matmul(base_infer), d)
                } else {
                    teacher_mod.forward_with_base_and_means(
                        live_x_inf.clone(),
                        base_infer,
                        sm_inf.clone(),
                        tm_inf.clone(),
                    )
                };
                let teacher_live_flat = teacher_live_out
                    .try_into_data()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                let mut drift_sum = 0.0f32;
                let mut max_sample_drift = 0.0f32;
                let mut retained = 0usize;
                for (i, s) in samples.iter().enumerate() {
                    let c_vec = &cand_live_flat[i * d..(i + 1) * d];
                    let t_vec = &teacher_live_flat[i * d..(i + 1) * d];
                    let sample_drift = 1.0 - cosine_similarity(c_vec, t_vec);
                    drift_sum += sample_drift;
                    if sample_drift > max_sample_drift {
                        max_sample_drift = sample_drift;
                    }
                    let best_cid = proto_list
                        .iter()
                        .max_by(|(_, pa), (_, pb)| {
                            cosine_similarity(c_vec, pa).total_cmp(&cosine_similarity(c_vec, pb))
                        })
                        .map(|(cid, _)| *cid);
                    if best_cid == Some(s.concept_id) {
                        retained += 1;
                    }
                }
                let mean_live_drift = drift_sum / (b_live.max(1) as f32);
                let effective_drift = if in_dim == d {
                    mean_live_drift.max(max_sample_drift)
                } else {
                    mean_live_drift
                };
                (effective_drift, (retained as f32) / (b_live.max(1) as f32))
            };

            self.last_perceptual_retention = Some(anchor_retention);

            if loss_after.is_finite()
                && mean_drift.is_finite()
                && mean_drift <= self.config.max_perceptual_drift
                && anchor_retention >= self.config.min_perceptual_anchor_retention
            {
                // Continual Backpropagation (Dohare et al., Nature 2024): update unit utilities
                // and recycle at most 1 mature low-utility unit (zero immediate output perturbation).
                if let Ok(batch_u) = cand_valid.compute_unit_utilities(live_x_inf) {
                    if let Some(managed) = adapters.get_mut(&modality) {
                        for (u_ema, &bu) in managed.unit_utility.iter_mut().zip(batch_u.iter()) {
                            *u_ema = 0.90 * *u_ema + 0.10 * bu;
                        }
                        for age in &mut managed.unit_age {
                            *age = age.saturating_add(1);
                        }
                        let seed = self.perceptual_updates.wrapping_add(managed.updates).wrapping_add(1);
                        if let Ok(Some(_)) = cand_valid.recycle_lowest_utility_unit(
                            &mut managed.unit_utility,
                            &mut managed.unit_age,
                            4,
                            seed,
                        ) {
                            managed.units_recycled = managed.units_recycled.saturating_add(1);
                        }
                    }
                }
                adapters.install_adapted(&modality, cand_valid, device)?;
                for (cid, new_p) in updated_protos {
                    memory.update_perceptual_embedding(cid, modality.clone(), new_p, true)?;
                }
                let anc_q = self.perceptual_anchors.entry(modality.clone()).or_default();
                for s in samples {
                    if !anc_q.iter().any(|a| a.concept_id == s.concept_id) {
                        if anc_q.len() >= MAX_PERCEPTUAL_ANCHORS_PER_MODALITY {
                            anc_q.pop_front();
                        }
                        anc_q.push_back(PerceptualAnchorEntry {
                            concept_id: s.concept_id,
                            raw_features: s.raw_features,
                            epoch: s.epoch,
                        });
                    }
                }
                self.perceptual_updates = self.perceptual_updates.saturating_add(1);
                emitted.push(CognitiveAction::ConsolidatePerceptualAdapter {
                    modality,
                    samples: b_live,
                    loss_before,
                    loss_after,
                    anchor_retention,
                });
            } else {
                self.perceptual_rollbacks = self.perceptual_rollbacks.saturating_add(1);
            }
        }

        Ok(emitted)
    }

    /// Bounded wake-time online micro-adaptation (`3..=6` AdamW steps, tight drift cap `<= 0.12`,
    /// ER-ACE old-vs-new repulsion against frozen anchors, instant rollback on violation).
    ///
    /// Adapts ONLY the modal adapter for `modality` to unforeseen `(concept_id, raw_features, target_vec)`
    /// data without touching `neuroaxis`'s frozen 512d core or colliding with existing anchor concepts.
    pub fn adapt_perceptual_online_micro(
        &mut self,
        modality: &ModalityId,
        novel_pairs: &[(ConceptId, Vec<f32>, Vec<f32>)],
        adapters: &mut PerceptualAdapterBank,
        memory: &mut AssociativeMemory,
        device: &Device,
        max_steps: usize,
    ) -> Result<OnlineMicroAdaptReport, WorkspaceError> {
        let d = self.dim;
        if novel_pairs.is_empty() {
            return Ok(OnlineMicroAdaptReport {
                modality: modality.clone(),
                samples: 0,
                steps_run: 0,
                loss_before: 0.0,
                loss_after: 0.0,
                mean_anchor_drift: 0.0,
                anchor_retention: 1.0,
                committed: false,
            });
        }
        let in_dim = novel_pairs[0].1.len();
        if in_dim == 0 {
            return Err(WorkspaceError::InvalidConfig(
                "online micro-adapt requires non-empty raw_features".to_string(),
            ));
        }
        let samples: Vec<(ConceptId, Vec<f32>, Vec<f32>)> = novel_pairs
            .iter()
            .filter(|(_, raw, tgt)| raw.len() == in_dim && tgt.len() == d)
            .map(|(cid, raw, tgt)| {
                let canonical = memory.canonical_id(*cid);
                (canonical, l2_normalize(raw), l2_normalize(tgt))
            })
            .collect();
        if samples.is_empty() {
            return Ok(OnlineMicroAdaptReport {
                modality: modality.clone(),
                samples: 0,
                steps_run: 0,
                loss_before: 0.0,
                loss_after: 0.0,
                mean_anchor_drift: 0.0,
                anchor_retention: 1.0,
                committed: false,
            });
        }

        let infer_device = device.clone().without_autodiff();
        let train_device = device.clone().autodiff();
        adapters.ensure_adapter(modality, in_dim, d, &infer_device)?;
        let base_infer = adapters.base_tensor(modality, &infer_device)?;
        let base_train = adapters.base_tensor(modality, &train_device)?;
        let (sm_inf, tm_inf) = adapters.mean_tensors(modality, &infer_device);
        let (sm_tr, tm_tr) = adapters.mean_tensors(modality, &train_device);

        let managed_ref = adapters
            .get(modality)
            .ok_or_else(|| WorkspaceError::InvalidConfig(format!("missing adapter '{modality}'")))?;
        let is_first_update = managed_ref.updates == 0;
        let teacher_mod = managed_ref
            .module
            .clone()
            .valid()
            .to_device(&infer_device);

        let b_live = samples.len();
        let mut live_x_flat = Vec::with_capacity(b_live * in_dim);
        let mut live_t_flat = Vec::with_capacity(b_live * d);
        for (_, raw, tgt) in &samples {
            live_x_flat.extend_from_slice(raw);
            live_t_flat.extend_from_slice(tgt);
        }

        let mut diff_mask_flat = vec![0.0f32; b_live * b_live];
        let mut diff_pairs = 0.0f32;
        for i in 0..b_live {
            for j in 0..b_live {
                if samples[i].0 != samples[j].0 {
                    diff_mask_flat[i * b_live + j] = 1.0;
                    diff_pairs += 1.0;
                }
            }
        }

        let anchor_list: Vec<PerceptualAnchorEntry> = self
            .perceptual_anchors
            .get(modality)
            .map(|q| {
                q.iter()
                    .filter(|a| a.raw_features.len() == in_dim)
                    .map(|a| PerceptualAnchorEntry {
                        concept_id: memory.canonical_id(a.concept_id),
                        raw_features: a.raw_features.clone(),
                        epoch: a.epoch,
                    })
                    .collect()
            })
            .unwrap_or_default();

        let b_anc = anchor_list.len();
        let (anc_x_flat, teacher_anc_cpu, teacher_anc_tr, er_ace_mask_tr, er_ace_pairs) =
            if b_anc > 0 {
                let mut af = Vec::with_capacity(b_anc * in_dim);
                for a in &anchor_list {
                    af.extend_from_slice(&a.raw_features);
                }
                let anc_x_inf = Tensor::<2>::from_data(
                    TensorData::new(af.clone(), [b_anc, in_dim]),
                    &infer_device,
                );
                let t_out = if is_first_update && sm_inf.is_none() && tm_inf.is_none() {
                    crate::model::l2_normalize_rows(anc_x_inf.matmul(base_infer.clone()), d)
                } else {
                    teacher_mod.forward_with_base_and_means(
                        anc_x_inf,
                        base_infer.clone(),
                        sm_inf.clone(),
                        tm_inf.clone(),
                    )
                };
                let t_cpu = t_out
                    .try_into_data()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                let t_tr = Tensor::<2>::from_data(
                    TensorData::new(t_cpu.clone(), [b_anc, d]),
                    &train_device,
                );
                let mut ace_mask = vec![0.0f32; b_live * b_anc];
                let mut ace_cnt = 0.0f32;
                for (i, (cid, _, _)) in samples.iter().enumerate() {
                    for (j, a) in anchor_list.iter().enumerate() {
                        if *cid != a.concept_id {
                            ace_mask[i * b_anc + j] = 1.0;
                            ace_cnt += 1.0;
                        }
                    }
                }
                let ace_mask_t = if ace_cnt > 0.0 {
                    Some(Tensor::<2>::from_data(
                        TensorData::new(ace_mask, [b_live, b_anc]),
                        &train_device,
                    ))
                } else {
                    None
                };
                (af, t_cpu, Some(t_tr), ace_mask_t, ace_cnt)
            } else {
                (Vec::new(), Vec::new(), None, None, 0.0)
            };

        let live_x_tr = Tensor::<2>::from_data(
            TensorData::new(live_x_flat.clone(), [b_live, in_dim]),
            &train_device,
        );
        let live_t_tr =
            Tensor::<2>::from_data(TensorData::new(live_t_flat, [b_live, d]), &train_device);
        let diff_mask_tr = Tensor::<2>::from_data(
            TensorData::new(diff_mask_flat, [b_live, b_live]),
            &train_device,
        );
        let anc_x_tr = if b_anc > 0 {
            Some(Tensor::<2>::from_data(
                TensorData::new(anc_x_flat.clone(), [b_anc, in_dim]),
                &train_device,
            ))
        } else {
            None
        };

        let mut cand = teacher_mod.clone().valid().to_device(&train_device).train();
        let mut optimizer = AdamWConfig::new()
            .with_weight_decay(1e-4)
            .init()
            .with_grad_clipping(GradientClippingConfig::Norm(0.75).init());

        let steps = max_steps.clamp(3, 6);
        let micro_lr = (self.config.perceptual_lr * 0.5).min(0.004);
        let mut loss_before = 0.0f32;
        let mut loss_after = 0.0f32;

        for step_idx in 0..steps {
            let pred_live = cand.forward_with_base_and_means(
                live_x_tr.clone(),
                base_train.clone(),
                sm_tr.clone(),
                tm_tr.clone(),
            );
            let align_loss = (pred_live.clone() * live_t_tr.clone())
                .sum_dim(1)
                .mul_scalar(-1.0)
                .add_scalar(1.0)
                .mean();

            let mut supervised_loss = if diff_pairs > 0.0 {
                let sim_mat = pred_live.clone().matmul(pred_live.clone().transpose());
                let margin = activation::relu(sim_mat.sub_scalar(0.25)) * diff_mask_tr.clone();
                align_loss + margin.sum().div_scalar(diff_pairs) * self.config.lambda_perceptual_contrast
            } else {
                align_loss
            };

            if let (Some(t_anc), Some(ace_mask)) = (&teacher_anc_tr, &er_ace_mask_tr) {
                if er_ace_pairs > 0.0 {
                    let cross_sim = pred_live.matmul(t_anc.clone().detach().transpose());
                    let hinge = activation::relu(cross_sim.sub_scalar(0.25)).square()
                        * ace_mask.clone();
                    supervised_loss = supervised_loss
                        + hinge.sum().div_scalar(er_ace_pairs)
                            * (self.config.lambda_perceptual_contrast * 1.25);
                }
            }

            let total_loss = if let (Some(ax), Some(t_anc)) = (&anc_x_tr, &teacher_anc_tr) {
                let pred_anc = cand.forward_with_base_and_means(
                    ax.clone(),
                    base_train.clone(),
                    sm_tr.clone(),
                    tm_tr.clone(),
                );
                let distill = (pred_anc * t_anc.clone())
                    .sum_dim(1)
                    .mul_scalar(-1.0)
                    .add_scalar(1.0)
                    .mean();
                supervised_loss.clone() + distill * (self.config.lambda_perceptual_distill * 1.5)
            } else {
                supervised_loss.clone()
            };

            if step_idx == 0 || step_idx + 1 == steps {
                let sv = supervised_loss
                    .try_into_scalar::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                if step_idx == 0 {
                    loss_before = sv;
                }
                loss_after = sv;
            }

            let grads = total_loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &cand);
            cand = optimizer.step(micro_lr, cand, grad_params);
        }

        let cand_valid = cand.valid().to_device(&infer_device);
        let live_x_inf =
            Tensor::<2>::from_data(TensorData::new(live_x_flat, [b_live, in_dim]), &infer_device);
        let cand_live_flat = cand_valid
            .forward_with_base_and_means(
                live_x_inf.clone(),
                base_infer.clone(),
                sm_inf.clone(),
                tm_inf.clone(),
            )
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut sum_by_cid: HashMap<ConceptId, Vec<f32>> = HashMap::new();
        for (i, (cid, _, _)) in samples.iter().enumerate() {
            if let Some(vec_i) = cand_live_flat.get(i * d..(i + 1) * d) {
                let acc = sum_by_cid.entry(*cid).or_insert_with(|| vec![0.0; d]);
                for (dst, &src) in acc.iter_mut().zip(vec_i.iter()) {
                    *dst += src;
                }
            }
        }
        let updated_protos: HashMap<ConceptId, Vec<f32>> = sum_by_cid
            .into_iter()
            .map(|(cid, acc)| (cid, l2_normalize(&acc)))
            .collect();

        let mut proto_map: HashMap<ConceptId, Vec<f32>> =
            memory.modality_prototypes_for(modality).into_iter().collect();
        for (cid, new_p) in &updated_protos {
            proto_map.insert(*cid, new_p.clone());
        }
        let proto_list: Vec<(ConceptId, Vec<f32>)> = proto_map.into_iter().collect();

        let (mean_drift, anchor_retention) = if b_anc > 0 {
            let anc_x_inf = Tensor::<2>::from_data(
                TensorData::new(anc_x_flat, [b_anc, in_dim]),
                &infer_device,
            );
            let cand_anc_flat = cand_valid
                .forward_with_base_and_means(anc_x_inf, base_infer, sm_inf, tm_inf)
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let mut drift_sum = 0.0f32;
            let mut retained = 0usize;
            for (i, a) in anchor_list.iter().enumerate() {
                let c_vec = &cand_anc_flat[i * d..(i + 1) * d];
                let t_vec = &teacher_anc_cpu[i * d..(i + 1) * d];
                drift_sum += 1.0 - cosine_similarity(c_vec, t_vec);
                let best_cid = proto_list
                    .iter()
                    .max_by(|(_, pa), (_, pb)| {
                        cosine_similarity(c_vec, pa).total_cmp(&cosine_similarity(c_vec, pb))
                    })
                    .map(|(cid, _)| *cid);
                if best_cid == Some(a.concept_id) {
                    retained += 1;
                }
            }
            (drift_sum / (b_anc as f32), (retained as f32) / (b_anc as f32))
        } else {
            let teacher_live_out = if is_first_update && sm_inf.is_none() && tm_inf.is_none() {
                crate::model::l2_normalize_rows(live_x_inf.matmul(base_infer), d)
            } else {
                teacher_mod.forward_with_base_and_means(live_x_inf, base_infer, sm_inf, tm_inf)
            };
            let teacher_live_flat = teacher_live_out
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let mut drift_sum = 0.0f32;
            for i in 0..b_live {
                let c_vec = &cand_live_flat[i * d..(i + 1) * d];
                let t_vec = &teacher_live_flat[i * d..(i + 1) * d];
                drift_sum += 1.0 - cosine_similarity(c_vec, t_vec);
            }
            (drift_sum / (b_live.max(1) as f32), 1.0)
        };

        let tight_drift_cap = 0.12f32;
        let min_ret = if b_anc > 0 { 0.95f32 } else { 0.0 };
        let committed = loss_after.is_finite()
            && mean_drift.is_finite()
            && mean_drift <= tight_drift_cap
            && anchor_retention >= min_ret;

        if committed {
            adapters.install_adapted(modality, cand_valid, device)?;
            for (cid, new_p) in updated_protos {
                memory.update_perceptual_embedding(cid, modality.clone(), new_p, true)?;
            }
            self.perceptual_updates = self.perceptual_updates.saturating_add(1);
        } else {
            self.perceptual_rollbacks = self.perceptual_rollbacks.saturating_add(1);
        }

        Ok(OnlineMicroAdaptReport {
            modality: modality.clone(),
            samples: b_live,
            steps_run: steps,
            loss_before,
            loss_after,
            mean_anchor_drift: mean_drift,
            anchor_retention,
            committed,
        })
    }

    /// Resets the running scene context EMA (e.g. upon finishing sleep consolidation).
    pub fn reset_scene_context(&mut self) {
        self.flush_document_boundary();
    }

    /// Flushes in-flight wakefulness trajectory buffers at an independent document or stream
    /// boundary so JEPA replay windows never span unrelated documents, while retaining already
    /// extracted `pending_jepa_windows`.
    pub fn flush_document_boundary(&mut self) {
        self.running_scene_ctx.fill(0.0);
        self.prev_active_surprise = None;
        self.wake_trajectory.clear();
        self.steps_since_window = 0;
    }

    /// Current length of the active open wakefulness trajectory segment.
    pub fn wake_trajectory_len(&self) -> usize {
        self.wake_trajectory.len()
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
        epoch: u64,
    ) {
        self.observe_step_with_slots(
            sensory_vec,
            memory_vec,
            workspace_summary,
            context_state,
            policy_cues,
            chosen_action,
            is_idle,
            is_novel_step,
            surprise,
            epoch,
            None,
        );
    }

    /// Records one completed wakefulness/idle cognitive tick alongside the optional flattened
    /// workspace `slots_before` tensor (`[num_slots * dim]`) fed into `WorkspaceModel`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_step_with_slots(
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
        epoch: u64,
        slots_before: Option<&[f32]>,
    ) {
        self.observe_step_with_slots_and_action(
            sensory_vec,
            memory_vec,
            workspace_summary,
            context_state,
            policy_cues,
            chosen_action,
            is_idle,
            is_novel_step,
            surprise,
            epoch,
            slots_before,
            None,
        );
    }

    /// Records one completed wakefulness/idle cognitive tick alongside optional flattened
    /// `slots_before` and the live `[ACTION_COND_DIM]` motor conditioning vector.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_step_with_slots_and_action(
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
        slots_before: Option<&[f32]>,
        action_cond: Option<[f32; ACTION_COND_DIM]>,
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
            slots_before: slots_before.map(ToOwned::to_owned),
            action_cond: if is_idle { None } else { action_cond },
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
                let init_slots = slice.first().and_then(|s| s.slots_before.clone());
                let action_conds = if slice.iter().any(|s| s.action_cond.is_some()) {
                    slice
                        .iter()
                        .map(|s| {
                            s.action_cond
                                .map(|a| a.to_vec())
                                .unwrap_or_else(|| vec![0.0; ACTION_COND_DIM])
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                self.pending_jepa_windows.push_back((
                    WorldEpisode {
                        sensory_vecs,
                        sensory_entities: Vec::new(),
                        memory_vecs,
                        context_targets,
                        next_active_mask,
                        action_conds,
                    },
                    init_slots,
                    mean_surprise,
                ));
                self.steps_since_window = 0;
            }
        }

        // Self-supervised policy trace + epistemic surprise-reduction credit assignment.
        let mut verified_wake_sample: Option<PolicyEpisodeSample> = None;
        if is_active {
            if let Some(prev_s) = self.prev_active_surprise {
                if surprise < prev_s - 0.12 {
                    if let Some(ref mut prev_entry) = self.last_policy_entry {
                        prev_entry.sample.target_value =
                            (prev_entry.sample.target_value + 0.14).clamp(0.05, 0.96);
                        let prev_best = PolicyActionKind::from_index(argmax4(
                            &prev_entry.sample.target_probs,
                        ))
                        .unwrap_or(PolicyActionKind::InternalRuminate);
                        if prev_entry.sample.cues.is_idle < 0.5
                            && prev_entry.chosen_action == prev_best
                        {
                            verified_wake_sample = Some(prev_entry.sample.clone());
                        }
                    }
                }
            }
            self.prev_active_surprise = Some(surprise);
        }
        if let Some(sample) = verified_wake_sample {
            self.push_verified_policy_anchor(sample);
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

        self.verified_policy_anchors.retain(|existing| {
            cosine_similarity(&existing.workspace_summary, &entry.sample.workspace_summary) < 0.92
        });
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
                .map(|(_, _, s)| *s)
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

        let live_items: Vec<(WorldEpisode, Option<Vec<f32>>)> = self
            .pending_jepa_windows
            .iter()
            .rev()
            .take(8)
            .map(|(ep, init_s, _)| (ep.clone(), init_s.clone()))
            .collect();
        let live_eps: Vec<WorldEpisode> = live_items.iter().map(|(ep, _)| ep.clone()).collect();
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

        // M82: synthesize detached latent imagination windows (<= 50% imagined floor, R-075;
        // tagged is_imagination=true per M67; never pushed to memory or promoted anchors).
        let dream_windows: Vec<DreamReplayWindow> = if self.config.dream_replay_enabled {
            let max_ratio = self.config.max_dream_ratio.clamp(0.0, 0.50);
            let max_dreams = ((live_eps.len() as f32) * max_ratio).floor() as usize;
            let (accepted, rejected) = synthesize_dream_jepa_windows(
                &teacher,
                ws_cfg,
                &live_eps,
                max_dreams,
                steps + 1,
                self.config.max_dream_dispersion,
                &infer_device,
            );
            self.dream_windows_accepted =
                self.dream_windows_accepted.saturating_add(accepted.len() as u64);
            self.dream_windows_rejected_dispersion = self
                .dream_windows_rejected_dispersion
                .saturating_add(rejected as u64);
            accepted
        } else {
            Vec::new()
        };
        let mut train_live_eps: Vec<WorldEpisode> =
            Vec::with_capacity(live_eps.len() + dream_windows.len());
        train_live_eps.extend(live_eps.iter().cloned());
        let dream_count = dream_windows.len();
        for dw in dream_windows {
            debug_assert!(dw.is_imagination);
            train_live_eps.push(dw.episode);
        }
        let train_live_refs: Vec<&WorldEpisode> = train_live_eps.iter().collect();

        // Precompute non-autodiff teacher K-branch predictions, dispersion & context targets across anchors.
        let b_anc = anchor_refs.len();
        let mut teacher_branch_targets: Vec<Tensor<3>> = Vec::with_capacity(steps);
        let mut teacher_disp_targets: Vec<Tensor<1>> = Vec::with_capacity(steps);
        let mut teacher_ctx_targets: Vec<Tensor<2>> = Vec::with_capacity(steps);
        if b_anc > 0 {
            let nb = NUM_FUTURE_BRANCHES.max(1);
            let mut t_slots = Tensor::<3>::zeros([b_anc, k, d], &infer_device);
            let mut raw_branches: Vec<Tensor<3>> = Vec::with_capacity(steps);
            let mut raw_disps: Vec<Tensor<2>> = Vec::with_capacity(steps);
            let mut raw_ctxs: Vec<Tensor<2>> = Vec::with_capacity(steps);
            for t in 0..steps {
                let sen_t = build_batch_matrix(&anchor_refs, |ep| &ep.sensory_vecs[t], d, &infer_device);
                let mem_t = build_batch_matrix(&anchor_refs, |ep| &ep.memory_vecs[t], d, &infer_device);
                let out = teacher.forward_step_batched(t_slots, sen_t, mem_t);
                t_slots = out.next_slots;
                raw_branches.push(out.pred_branches);
                raw_disps.push(out.epistemic_dispersion.reshape([b_anc, 1]));
                raw_ctxs.push(out.context_state);
            }
            let cat_branches = Tensor::cat(raw_branches, 0);
            let cat_disps = Tensor::cat(raw_disps, 0);
            let cat_ctxs = Tensor::cat(raw_ctxs, 0);
            let branch_flat = cat_branches
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let disp_flat = cat_disps
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let ctx_flat = cat_ctxs
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let train_branches_all = Tensor::<3>::from_data(
                burn::tensor::TensorData::new(branch_flat, [steps * b_anc, nb, d]),
                &train_device,
            );
            let train_disp_all = Tensor::<2>::from_data(
                burn::tensor::TensorData::new(disp_flat, [steps * b_anc, 1]),
                &train_device,
            );
            let train_ctxs_all = Tensor::<2>::from_data(
                burn::tensor::TensorData::new(ctx_flat, [steps * b_anc, d]),
                &train_device,
            );
            for t in 0..steps {
                let r0 = t * b_anc;
                let r1 = (t + 1) * b_anc;
                teacher_branch_targets.push(train_branches_all.clone().slice([r0..r1, 0..nb, 0..d]));
                teacher_disp_targets.push(
                    train_disp_all
                        .clone()
                        .slice([r0..r1, 0..1])
                        .reshape([b_anc]),
                );
                teacher_ctx_targets.push(train_ctxs_all.clone().slice([r0..r1, 0..d]));
            }
        }

        let jepa_cfg = JepaTrainConfig {
            lambda_pred: 1.0,
            lambda_ctx: 0.35,
            lambda_slot_div: (self.config.lambda_jepa_sigreg * 0.12).clamp(0.05, 0.30),
            lambda_sigreg: self.config.lambda_jepa_sigreg,
            open_loop_horizon: 2,
            lambda_open_loop: 0.20,
            ..Default::default()
        };

        let mut cand = model.clone().valid().to_device(&train_device).train();
        let mut optimizer = AdamWConfig::new()
            .with_weight_decay(1e-4)
            .init()
            .with_grad_clipping(GradientClippingConfig::Norm(0.5).init());

        let b_live = train_live_refs.len();
        let mut init_slots_flat = Vec::with_capacity(b_live * k * d);
        for (_, slot_opt) in &live_items {
            if let Some(s) = slot_opt.as_ref().filter(|v| v.len() == k * d) {
                init_slots_flat.extend_from_slice(s);
            } else {
                init_slots_flat.extend(std::iter::repeat_n(0.0f32, k * d));
            }
        }
        for _ in 0..dream_count {
            init_slots_flat.extend(std::iter::repeat_n(0.0f32, k * d));
        }
        let live_init_slots = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(init_slots_flat, [b_live, k, d]),
            &train_device,
        );

        let temporal_tensors: Option<(Tensor<2>, Tensor<2>, Tensor<1>)> =
            if self.config.lambda_jepa_temporal > 0.0 {
                let raw_pairs = memory.timestamped_episode_pairs(16);
                let mut za_flat = Vec::new();
                let mut zb_flat = Vec::new();
                let mut tgt_flat = Vec::new();
                let episodes = memory.episodes();
                for (ia, ib, dt_secs) in raw_pairs {
                    if let (Some(ep_a), Some(ep_b)) = (episodes.get(ia), episodes.get(ib)) {
                        if ep_a.context_vec.len() == d
                            && ep_b.context_vec.len() == d
                            && l2_norm(&ep_a.context_vec) > 1e-4
                            && l2_norm(&ep_b.context_vec) > 1e-4
                        {
                            za_flat.extend_from_slice(&ep_a.context_vec);
                            zb_flat.extend_from_slice(&ep_b.context_vec);
                            let target = ((1.0 + dt_secs.max(0.0)).ln() * 0.20).clamp(0.05, 2.0);
                            tgt_flat.push(target);
                        }
                    }
                }
                let np = tgt_flat.len();
                if np > 0 {
                    Some((
                        Tensor::<2>::from_data(
                            burn::tensor::TensorData::new(za_flat, [np, d]),
                            &train_device,
                        ),
                        Tensor::<2>::from_data(
                            burn::tensor::TensorData::new(zb_flat, [np, d]),
                            &train_device,
                        ),
                        Tensor::<1>::from_data(
                            burn::tensor::TensorData::new(tgt_flat, [np]),
                            &train_device,
                        ),
                    ))
                } else {
                    None
                }
            } else {
                None
            };

        let mut first_pred_t: Option<Tensor<1>> = None;
        let mut last_pred_t: Option<Tensor<1>> = None;
        let mut last_drift_t: Option<Tensor<1>> = None;
        let n_steps = self.config.jepa_steps.max(1);

        for step_idx in 0..n_steps {
            let live_slots = live_init_slots.clone();
            let (live_total, live_pred, _, _, _, _, _) = unroll_bptt_chunk(
                &cand,
                &train_live_refs,
                live_slots,
                0,
                steps,
                d,
                &jepa_cfg,
                &train_device,
            );

            let (total_loss, drift_scalar) = if b_anc > 0 {
                let mut a_slots = Tensor::<3>::zeros([b_anc, k, d], &train_device);
                let mut distill_acc: Option<Tensor<1>> = None;
                let mut raw_drift_acc: Option<Tensor<1>> = None;
                for t in 0..steps {
                    let sen_t =
                        build_batch_matrix(&anchor_refs, |ep| &ep.sensory_vecs[t], d, &train_device);
                    let mem_t =
                        build_batch_matrix(&anchor_refs, |ep| &ep.memory_vecs[t], d, &train_device);
                    let out = cand.forward_step_batched(a_slots, sen_t, mem_t);
                    a_slots = out.next_slots;
                    let branch_drift = (out.pred_branches * teacher_branch_targets[t].clone())
                        .sum_dim(2)
                        .mul_scalar(-1.0)
                        .add_scalar(1.0)
                        .mean_dim(1)
                        .reshape([b_anc]);
                    let disp_drift = (out.epistemic_dispersion - teacher_disp_targets[t].clone())
                        .square()
                        .reshape([b_anc]);
                    let ctx_drift = (out.context_state * teacher_ctx_targets[t].clone())
                        .sum_dim(1)
                        .mul_scalar(-1.0)
                        .add_scalar(1.0)
                        .reshape([b_anc]);
                    let base_row_drift = (branch_drift + ctx_drift) * 0.5;
                    let row_drift = base_row_drift.clone() + disp_drift * 0.5;
                    let raw_w = row_drift
                        .clone()
                        .detach()
                        .clamp_min(0.0)
                        .mul_scalar(3.0)
                        .add_scalar(1.0);
                    let mean_w = raw_w.clone().mean().clamp_min(1e-4);
                    let step_d = (row_drift * (raw_w / mean_w)).mean();
                    let step_raw_drift = base_row_drift.mean();
                    distill_acc = Some(match distill_acc {
                        Some(acc) => acc + step_d,
                        None => step_d,
                    });
                    raw_drift_acc = Some(match raw_drift_acc {
                        Some(acc) => acc + step_raw_drift,
                        None => step_raw_drift,
                    });
                }
                let distill_loss = distill_acc
                    .unwrap_or_else(|| Tensor::<1>::zeros([1], &train_device))
                    .div_scalar(steps as f32);
                let raw_drift_loss = raw_drift_acc
                    .unwrap_or_else(|| Tensor::<1>::zeros([1], &train_device))
                    .div_scalar(steps as f32);
                (
                    live_total + distill_loss * self.config.lambda_jepa_distill,
                    Some(raw_drift_loss.detach()),
                )
            } else {
                (live_total, None)
            };

            let total_loss = if let Some((za_t, zb_t, tgt_t)) = &temporal_tensors {
                let pa = cand.project_progress_coords(za_t.clone());
                let pb = cand.project_progress_coords(zb_t.clone());
                let d_fwd = quasimetric_from_coords(pa.clone(), pb.clone());
                let d_bwd = quasimetric_from_coords(pb, pa);
                let order_hinge = activation::relu(d_fwd.clone() - d_bwd + 0.35).mean();
                let fwd_cal = (d_fwd - tgt_t.clone()).square().mean();
                let temporal_loss = order_hinge * 0.5 + fwd_cal;
                total_loss + temporal_loss * self.config.lambda_jepa_temporal
            } else {
                total_loss
            };

            let pred_det = live_pred.detach();
            if step_idx == 0 {
                first_pred_t = Some(pred_det.clone());
            }
            last_pred_t = Some(pred_det);
            last_drift_t = drift_scalar;

            let grads = total_loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &cand);
            cand = optimizer.step(self.config.jepa_lr, cand, grad_params);
        }

        let zero_t = Tensor::<1>::zeros([1], &train_device);
        let packed = Tensor::cat(
            vec![
                first_pred_t.unwrap_or_else(|| zero_t.clone()),
                last_pred_t.unwrap_or_else(|| zero_t.clone()),
                last_drift_t.unwrap_or(zero_t),
            ],
            0,
        )
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let loss_before = packed.first().copied().unwrap_or(0.0);
        let loss_after = packed.get(1).copied().unwrap_or(0.0);
        let last_drift = packed.get(2).copied().unwrap_or(0.0);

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

        // Prioritize synthetic Idle anchors alongside balanced non-idle synthetic anchors (<= 48),
        // then mix verified non-idle real episodes up to 25% of total anchors (max 64).
        let mut selected_anchors: Vec<&PolicyEpisodeSample> = Vec::with_capacity(64);
        for s in &self.policy_anchor_reservoir {
            if s.cues.is_idle >= 0.5 {
                selected_anchors.push(s);
                if selected_anchors.len() >= 24 {
                    break;
                }
            }
        }
        for s in &self.policy_anchor_reservoir {
            if s.cues.is_idle < 0.5 {
                selected_anchors.push(s);
                if selected_anchors.len() >= 48 {
                    break;
                }
            }
        }
        let max_verified = (selected_anchors.len() / 3).min(16);
        for s in self.verified_policy_anchors.iter().rev().take(max_verified) {
            selected_anchors.push(s);
        }
        let anchor_refs = selected_anchors;

        let infer_device = device.clone().without_autodiff();
        let train_device = device.clone().autodiff();
        let teacher = policy.clone().valid().to_device(&infer_device);

        // Precompute non-autodiff teacher policy probabilities & critic values on anchors.
        let mut teacher_argmax: Vec<usize> = Vec::new();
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
                for row in tp_vec.as_chunks::<NUM_POLICY_ACTIONS>().0 {
                    let best_idx = row
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    teacher_argmax.push(best_idx);
                }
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
            .init()
            .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());

        let mut loss_before = 0.0f32;
        let mut best_strict: Option<(ActiveInferencePolicy, f32, f32)> = None;
        let mut best_kl_only: Option<(ActiveInferencePolicy, f32, f32, f32)> = None;
        let n_steps = self.config.policy_steps.max(1);

        for step_idx in 0..=n_steps {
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

            let (total_loss, kl_scalar, kl_max_s, global_agree, min_class_agree) = if let (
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
                let s_lp_vec = s_log_p
                    .clone()
                    .try_into_data()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                let mut class_hits = [0usize; NUM_POLICY_ACTIONS];
                let mut class_totals = [0usize; NUM_POLICY_ACTIONS];
                let mut hits = 0usize;
                for (row, &t_idx) in s_lp_vec
                    .as_chunks::<NUM_POLICY_ACTIONS>()
                    .0
                    .iter()
                    .zip(teacher_argmax.iter())
                {
                    let pred_idx = row
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    if t_idx < NUM_POLICY_ACTIONS {
                        class_totals[t_idx] += 1;
                        if pred_idx == t_idx {
                            class_hits[t_idx] += 1;
                            hits += 1;
                        }
                    }
                }
                let global_agree = if teacher_argmax.is_empty() {
                    1.0
                } else {
                    (hits as f32) / (teacher_argmax.len() as f32)
                };
                let mut min_class_agree = 1.0f32;
                for (&hit, &total) in class_hits.iter().zip(class_totals.iter()) {
                    if total >= 2 {
                        let r = (hit as f32) / (total as f32);
                        if r < min_class_agree {
                            min_class_agree = r;
                        }
                    }
                }
                let t_log_p = tp.clone().clamp_min(1e-6).log();
                let kl_per_row = (tp.clone() * (t_log_p - s_log_p)).sum_dim(1);
                let kl = kl_per_row.clone().mean();
                let kl_tail = kl_per_row.clone().clamp_min(0.0).square().mean();
                let kl_max_val = kl_per_row
                    .try_into_data()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                    .into_iter()
                    .filter(|v| v.is_finite())
                    .fold(0.0f32, f32::max);
                let val_dist = (s_val - tv.clone()).square().mean();
                let kl_s = kl
                    .clone()
                    .try_into_scalar::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
                (
                    live_loss
                        + (kl + kl_tail * 4.0 + val_dist * 0.35)
                            * self.config.lambda_policy_distill,
                    kl_s,
                    kl_max_val,
                    global_agree,
                    min_class_agree,
                )
            } else {
                (live_loss, 0.0, 0.0, 1.0, 1.0)
            };

            let live_s = live_ce
                .try_into_scalar::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            if !live_s.is_finite() || !kl_scalar.is_finite() {
                break;
            }
            if step_idx == 0 {
                loss_before = live_s;
            }
            if kl_scalar <= self.config.max_policy_kl && step_idx > 0 {
                let score = live_s + kl_max_s * 2.0 + kl_scalar * 4.0;
                if kl_scalar <= self.config.max_policy_kl * 0.65
                    && kl_max_s <= self.config.max_policy_kl * 2.5
                    && min_class_agree >= 0.85
                    && global_agree >= 0.90
                    && best_strict
                        .as_ref()
                        .is_none_or(|(_, _, best_score)| score <= *best_score)
                {
                    best_strict = Some((cand.clone(), live_s, score));
                }
                let update_kl_only = match best_kl_only.as_ref() {
                    None => true,
                    Some((_, _, best_score, best_agree)) => {
                        min_class_agree > *best_agree + 1e-4
                            || ((min_class_agree - *best_agree).abs() <= 1e-4
                                && score <= *best_score)
                    }
                };
                if update_kl_only {
                    best_kl_only = Some((cand.clone(), live_s, score, min_class_agree));
                }
            }

            if step_idx < n_steps {
                let grads = total_loss.backward();
                let grad_params = GradientsParams::from_grads(grads, &cand);
                cand = optimizer.step(self.config.policy_lr, cand, grad_params);
            }
        }

        let chosen = best_strict
            .map(|(c, loss, _)| (c, loss))
            .or_else(|| best_kl_only.map(|(c, loss, _, _)| (c, loss)));
        if let Some((good_cand, good_loss)) = chosen {
            *policy = good_cand.valid().to_device(&infer_device);
            self.policy_updates = self.policy_updates.saturating_add(1);
            let mut promoted_explicit = 0usize;
            for entry in live_entries {
                if entry.is_explicit && entry.sample.cues.is_idle < 0.5 {
                    self.push_verified_policy_anchor(entry.sample);
                    promoted_explicit += 1;
                    if promoted_explicit >= 2 {
                        break;
                    }
                }
            }
            Ok(Some((b_live, exp_count, loss_before, good_loss)))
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

                let lang = neuroaxis_core::LanguageTag::en();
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
            sensory_entities: Vec::new(),
            memory_vecs,
            context_targets,
            next_active_mask,
            action_conds: Vec::new(),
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
    use neuroaxis_core::{CognitiveAction, deterministic_unit_vec, l2_distance, stable_hash};
    use neuroaxis_memory::seed_english_lexicon;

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
            ..Default::default()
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

    #[test]
    fn perceptual_adapter_sleep_consolidation_reduces_loss_and_enforces_rollback_guard() {
        let device = Device::flex();
        device.seed(123);
        let dim = 64usize;
        let mod_vis = ModalityId::vision();
        let mut mem = seed_english_lexicon(dim);
        let en = neuroaxis_core::LanguageTag::en();
        let beach_cid = mem.lookup_lexeme(&en, "beach").expect("beach")[0].0;

        let make_raw = |seed_tag: &[u8]| -> Vec<f32> {
            (0..96usize)
                .map(|i| {
                    let h = stable_hash(&[seed_tag, &i.to_le_bytes()].concat());
                    ((h % 2001) as f32) / 1000.0 - 1.0
                })
                .collect()
        };
        let raw_anchor_a = l2_normalize(&make_raw(b"anchor_a"));
        let raw_anchor_b = l2_normalize(&make_raw(b"anchor_b"));
        let raw_beach = l2_normalize(&make_raw(b"hd_beach"));

        let base_a = crate::perceptual::project_perceptual_base(&mod_vis, &raw_anchor_a, dim)
            .expect("base a");
        let base_b = crate::perceptual::project_perceptual_base(&mod_vis, &raw_anchor_b, dim)
            .expect("base b");
        let base_beach = crate::perceptual::project_perceptual_base(&mod_vis, &raw_beach, dim)
            .expect("base beach");

        let (cid_a, _, _) = mem
            .match_or_induce_perceptual_concept(mod_vis.clone(), &base_a, 0.58, &[], 1)
            .expect("induce a");
        let (cid_b, _, _) = mem
            .match_or_induce_perceptual_concept(mod_vis.clone(), &base_b, 0.58, &[], 2)
            .expect("induce b");
        mem.set_modality_prototype(beach_cid, mod_vis.clone(), base_beach)
            .expect("set beach vis");

        // 1. Strict tiny drift guard triggers rollback cleanly without mutating PerceptualAdapterBank.
        let mut strict_plast = SleepPlasticityEngine::new(
            dim,
            SleepPlasticityConfig {
                min_perceptual_samples: 3,
                max_perceptual_drift: 1e-5,
                perceptual_steps: 12,
                ..Default::default()
            },
        );
        strict_plast.observe_perceptual_sample(mod_vis.clone(), raw_anchor_a.clone(), cid_a, 1.0, true, 1);
        strict_plast.observe_perceptual_sample(mod_vis.clone(), raw_anchor_b.clone(), cid_b, 1.0, true, 2);
        strict_plast.observe_perceptual_sample(mod_vis.clone(), raw_beach.clone(), beach_cid, 0.9, false, 3);

        let mut adapters = PerceptualAdapterBank::new();
        let rb_actions = strict_plast
            .consolidate_perceptual_adapters(&mut adapters, &mut mem, &device)
            .expect("rollback pass succeeds");
        assert!(rb_actions.is_empty(), "strict drift guard should rollback");
        assert_eq!(strict_plast.stats().perceptual_rollbacks, 1);
        assert_eq!(adapters.total_updates(), 0);

        // 2. Healthy drift budget commits adapter update, cuts supervised loss, and retains anchors >= 85%.
        let mut plast = SleepPlasticityEngine::new(
            dim,
            SleepPlasticityConfig {
                min_perceptual_samples: 3,
                perceptual_steps: 24,
                max_perceptual_drift: 0.45,
                min_perceptual_anchor_retention: 0.85,
                ..Default::default()
            },
        );
        plast.observe_perceptual_sample(mod_vis.clone(), raw_anchor_a, cid_a, 1.0, true, 1);
        plast.observe_perceptual_sample(mod_vis.clone(), raw_anchor_b, cid_b, 1.0, true, 2);
        plast.observe_perceptual_sample(mod_vis.clone(), raw_beach, beach_cid, 0.9, false, 3);

        let committed = plast
            .consolidate_perceptual_adapters(&mut adapters, &mut mem, &device)
            .expect("commit pass succeeds");
        assert_eq!(committed.len(), 1);
        let CognitiveAction::ConsolidatePerceptualAdapter {
            modality,
            loss_before,
            loss_after,
            anchor_retention,
            ..
        } = &committed[0]
        else {
            panic!("expected ConsolidatePerceptualAdapter action");
        };
        assert_eq!(*modality, mod_vis);
        assert!(*loss_after < *loss_before, "expected loss drop: {loss_before} -> {loss_after}");
        assert!(*anchor_retention >= 0.85, "expected anchor retention >= 0.85, got {anchor_retention}");
        assert_eq!(adapters.total_updates(), 1);
    }

    #[test]
    fn neural_same_dim_adapter_preserves_grounded_anchor_envelope_on_first_sleep() {
        let device = Device::flex();
        device.seed(123);
        let dim = 32usize;
        let mod_aud = ModalityId::audio();
        let en = neuroaxis_core::LanguageTag::en();
        let mut mem = neuroaxis_memory::seed_english_lexicon(dim);

        let forest_cid = mem.lookup_lexeme(&en, "forest").expect("forest")[0].0;
        let ocean_cid = mem.lookup_lexeme(&en, "ocean").expect("ocean")[0].0;
        let beach_cid = mem.lookup_lexeme(&en, "beach").expect("beach")[0].0;

        // Grounded neural audio embeddings nearly orthogonal to their text embeddings.
        let emb_forest = deterministic_unit_vec(9101, dim);
        let emb_ocean = deterministic_unit_vec(9202, dim);
        let emb_beach = deterministic_unit_vec(9303, dim);
        mem.set_modality_prototype(forest_cid, mod_aud.clone(), emb_forest.clone())
            .expect("set forest aud");
        mem.set_modality_prototype(ocean_cid, mod_aud.clone(), emb_ocean.clone())
            .expect("set ocean aud");
        mem.set_modality_prototype(beach_cid, mod_aud.clone(), emb_beach.clone())
            .expect("set beach aud");

        let mut plast = SleepPlasticityEngine::new(dim, SleepPlasticityConfig::default());
        plast.observe_perceptual_sample(mod_aud.clone(), emb_forest.clone(), forest_cid, 0.50, false, 1);
        plast.observe_perceptual_sample(mod_aud.clone(), emb_ocean.clone(), ocean_cid, 0.50, false, 2);
        plast.observe_perceptual_sample(mod_aud.clone(), emb_beach.clone(), beach_cid, 0.50, false, 3);

        let mut adapters = PerceptualAdapterBank::new();
        let _actions = plast
            .consolidate_perceptual_adapters(&mut adapters, &mut mem, &device)
            .expect("consolidate same-dim audio");

        for (label, cid, orig) in [
            ("forest", forest_cid, &emb_forest),
            ("ocean", ocean_cid, &emb_ocean),
            ("beach", beach_cid, &emb_beach),
        ] {
            let cur = mem
                .modality_prototype(cid, &mod_aud)
                .expect("proto still present");
            let cos = cosine_similarity(cur, orig);
            assert!(
                cos >= 0.65,
                "first-sleep same-dim adapter moved grounded anchor '{label}' outside 0.65 envelope (cos={cos:.3})"
            );
        }
    }

    fn mean_anchor_dispersion(
        model: &WorkspaceModel,
        episodes: &[WorldEpisode],
        ws_cfg: &WorkspaceConfig,
        device: &Device,
    ) -> f32 {
        let infer = device.clone().without_autodiff();
        let valid = model.clone().valid().to_device(&infer);
        let ep_refs: Vec<&WorldEpisode> = episodes.iter().collect();
        let b = ep_refs.len();
        let steps = ep_refs
            .iter()
            .map(|e| e.sensory_vecs.len())
            .min()
            .unwrap_or(0)
            .saturating_sub(1);
        let mut slots = Tensor::<3>::zeros([b, ws_cfg.num_slots, ws_cfg.dim], &infer);
        let mut sum = 0.0f32;
        for t in 0..steps {
            let sen_t = build_batch_matrix(&ep_refs, |ep| &ep.sensory_vecs[t], ws_cfg.dim, &infer);
            let mem_t = build_batch_matrix(&ep_refs, |ep| &ep.memory_vecs[t], ws_cfg.dim, &infer);
            let out = valid.forward_step_batched(slots, sen_t, mem_t);
            slots = out.next_slots;
            sum += out
                .epistemic_dispersion
                .mean()
                .try_into_scalar::<f32>()
                .expect("read disp");
        }
        sum / (steps.max(1) as f32)
    }

    #[test]
    fn sleep_jepa_distillation_preserves_k_branch_dispersion() {
        let device = Device::flex();
        device.seed(303);
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mut model = WorkspaceModel::new(&ws_cfg, &device);
        let mut policy = ActiveInferencePolicy::new(&crate::policy::PolicyConfig::for_dim(32), &device);
        let mem = seed_english_lexicon(32);

        let anchors = build_hebbian_anchor_episodes(&mem, 4, 8, 32);
        let disp_before = mean_anchor_dispersion(&model, &anchors, &ws_cfg, &device);
        assert!(disp_before > 1e-4, "expected non-trivial anchor dispersion before sleep");

        let mut engine = SleepPlasticityEngine::new(
            32,
            SleepPlasticityConfig {
                window_len: 8,
                window_stride: 4,
                min_live_jepa_windows: 2,
                min_jepa_surprise: 0.20,
                jepa_steps: 8,
                jepa_lr: 3e-3,
                ..Default::default()
            },
        );
        let cycle: Vec<Vec<f32>> = (0..4)
            .map(|i| deterministic_unit_vec(stable_hash(format!("disp_cycle_{i}").as_bytes()), 32))
            .collect();
        let zero_ws = vec![0.0; 32];
        for tick in 0..16u64 {
            let s = &cycle[(tick as usize) % 4];
            engine.observe_step(
                s,
                &zero_ws,
                s,
                s,
                PolicyCueFeatures::default(),
                PolicyActionKind::FocusAssociation,
                false,
                true,
                1.2,
                tick,
            );
        }
        let _ = engine
            .consolidate_sleep(&mut model, &mut policy, &ws_cfg, &mem, &device)
            .expect("sleep succeeds");
        assert_eq!(engine.stats().jepa_updates, 1);
        assert_eq!(engine.stats().jepa_rollbacks, 0);

        let disp_after = mean_anchor_dispersion(&model, &anchors, &ws_cfg, &device);
        assert!(
            disp_after >= disp_before * 0.50,
            "expected K-branch distillation to preserve anchor dispersion: {disp_before:.4} -> {disp_after:.4}"
        );
    }

    #[test]
    fn sleep_policy_refreshes_verified_real_anchors_while_preserving_idle_inhibition() {
        let device = Device::flex();
        device.seed(404);
        let dim = 32usize;
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mut model = WorkspaceModel::new(&ws_cfg, &device);
        let mut policy = ActiveInferencePolicy::new(&crate::policy::PolicyConfig::for_dim(dim), &device);
        let mem = seed_english_lexicon(dim);

        let mut engine = SleepPlasticityEngine::new(
            dim,
            SleepPlasticityConfig {
                policy_steps: 12,
                policy_lr: 4e-3,
                lambda_policy_distill: 0.8,
                ..Default::default()
            },
        );

        // Pre-train baseline policy briefly so calm Idle -> InternalRuminate starts well calibrated.
        let train_samples = build_policy_training_dataset(&mem, 96, 11);
        let (trained_policy, _) = crate::policy::train_active_inference_policy(
            policy,
            &train_samples,
            &train_samples[..24],
            &crate::policy::PolicyTrainConfig {
                epochs: 12,
                batch_size: 24,
                ..Default::default()
            },
            &device,
            |_| {},
        )
        .expect("baseline policy train");
        policy = trained_policy;

        let s_a = deterministic_unit_vec(stable_hash(b"pol_ws_a"), dim);
        let s_b = deterministic_unit_vec(stable_hash(b"pol_ws_b"), dim);
        let active_cue = PolicyCueFeatures {
            has_text: 1.0,
            surprise_norm: 0.15,
            top_active_strength: 0.85,
            top_recall_strength: 0.45,
            ..Default::default()
        };
        let best_active = PolicyActionKind::from_index(argmax4(&softmax_neg_g(
            &active_cue.expected_free_energy(),
            1.8,
        )))
        .expect("best active");

        // Verified wake step: high surprise followed by sharp surprise drop when action matches epistemic best.
        engine.observe_step(
            &s_a,
            &s_b,
            &s_a,
            &s_b,
            active_cue,
            best_active,
            false,
            false,
            1.2,
            1,
        );
        engine.observe_step(
            &s_a,
            &s_b,
            &s_a,
            &s_b,
            active_cue,
            best_active,
            false,
            false,
            0.5,
            2,
        );
        assert!(engine.verified_policy_anchor_len() >= 1);

        assert!(engine.record_policy_feedback(Some(PolicyActionKind::StoreEpisode), 1.0));
        let _ = engine
            .consolidate_sleep(&mut model, &mut policy, &ws_cfg, &mem, &device)
            .expect("policy sleep succeeds");
        assert_eq!(engine.stats().policy_updates, 1);
        assert_eq!(engine.stats().policy_rollbacks, 0);
        assert!(engine.verified_policy_anchor_len() >= 1);

        // Verify calm Idle inhibition remains strong (> 0.70 InternalRuminate).
        let infer = device.clone().without_autodiff();
        let valid_pol = policy.valid().to_device(&infer);
        let idle_cue = PolicyCueFeatures {
            is_idle: 1.0,
            top_recall_strength: 0.10,
            idle_streak_norm: 0.80,
            ..Default::default()
        };
        let ws_t = Tensor::<2>::from_data(TensorData::new(s_a, [1, dim]), &infer);
        let ctx_t = Tensor::<2>::from_data(TensorData::new(s_b, [1, dim]), &infer);
        let cue_t = Tensor::<2>::from_data(
            TensorData::new(idle_cue.to_vec().to_vec(), [1, crate::policy::POLICY_CUE_DIM]),
            &infer,
        );
        let g_t = Tensor::<2>::from_data(
            TensorData::new(
                idle_cue.expected_free_energy().to_vec(),
                [1, NUM_POLICY_ACTIONS],
            ),
            &infer,
        );
        let (probs_t, _, _) = valid_pol.forward_step(ws_t, ctx_t, cue_t, g_t);
        let probs = probs_t
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            probs[PolicyActionKind::InternalRuminate.index()] > 0.70,
            "expected calm Idle InternalRuminate > 0.70 after policy anchor refresh, got {probs:?}"
        );
    }

    #[test]
    fn sleep_consolidate_jepa_supervises_temporal_progress_without_rollback() {
        let device = Device::flex();
        device.seed(415);
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mut model = WorkspaceModel::new(&ws_cfg, &device);
        let mut policy = ActiveInferencePolicy::new(&crate::policy::PolicyConfig::for_dim(32), &device);
        let mut mem = seed_english_lexicon(32);

        let vecs: Vec<Vec<f32>> = (0..4)
            .map(|i| deterministic_unit_vec(stable_hash(format!("temp_ep_{i}").as_bytes()), 32))
            .collect();
        let timestamps = [1_000u64, 1_010, 1_100, 2_000];
        for (i, (v, &ts)) in vecs.iter().zip(timestamps.iter()).enumerate() {
            mem.store_episodic_trace_with_modalities_and_timestamp(
                v.clone(),
                Vec::new(),
                0.55,
                (i as u64) + 1,
                vec![ModalityId::text()],
                ts,
            );
        }

        let mut engine = SleepPlasticityEngine::new(
            32,
            SleepPlasticityConfig {
                window_len: 8,
                window_stride: 4,
                min_live_jepa_windows: 2,
                min_jepa_surprise: 0.20,
                jepa_steps: 14,
                jepa_lr: 4e-3,
                lambda_jepa_temporal: 0.50,
                ..Default::default()
            },
        );
        let zero_ws = vec![0.0; 32];
        for tick in 0..16u64 {
            let s = &vecs[(tick as usize) % 4];
            engine.observe_step(
                s,
                &zero_ws,
                s,
                s,
                PolicyCueFeatures::default(),
                PolicyActionKind::FocusAssociation,
                false,
                true,
                1.2,
                tick,
            );
        }

        let _ = engine
            .consolidate_sleep(&mut model, &mut policy, &ws_cfg, &mem, &device)
            .expect("sleep temporal consolidation succeeds");
        assert!(engine.stats().jepa_updates >= 1);
        assert_eq!(engine.stats().jepa_rollbacks, 0);

        let infer = device.clone().without_autodiff();
        let valid = model.valid().to_device(&infer);
        let pa = valid.project_progress_coords(Tensor::<2>::from_data(
            TensorData::new(vecs[0].clone(), [1, 32]),
            &infer,
        ));
        let pb = valid.project_progress_coords(Tensor::<2>::from_data(
            TensorData::new(vecs[3].clone(), [1, 32]),
            &infer,
        ));
        let d_fwd = quasimetric_from_coords(pa.clone(), pb.clone())
            .try_into_scalar::<f32>()
            .expect("d_fwd scalar");
        let d_bwd = quasimetric_from_coords(pb, pa)
            .try_into_scalar::<f32>()
            .expect("d_bwd scalar");
        assert!(
            d_fwd + 0.01 < d_bwd,
            "expected sleep temporal replay to make progress head asymmetric d(early->late) < d(late->early): d_fwd={d_fwd:.4}, d_bwd={d_bwd:.4}"
        );
    }

    #[test]
    fn online_micro_adapt_commits_novel_class_without_anchor_collision() {
        let device = Device::flex();
        device.seed(303);
        let dim = 32usize;
        let in_dim = 24usize;
        let modality = ModalityId::audio();
        let mut mem = seed_english_lexicon(dim);
        let mut adapters = PerceptualAdapterBank::new();
        let mut engine = SleepPlasticityEngine::new(dim, SleepPlasticityConfig::default());

        let cids: Vec<ConceptId> = mem.concept_order().iter().copied().take(4).collect();
        // Seed 3 anchor concepts with stored prototypes & anchor entries.
        for (idx, &cid) in cids[..3].iter().enumerate() {
            let raw = deterministic_unit_vec(stable_hash(format!("anc_raw_{idx}").as_bytes()), in_dim);
            let proj = adapters
                .project_embedding(&modality, &raw, dim, &device)
                .expect("base proj");
            mem.update_perceptual_embedding(cid, modality.clone(), proj, true)
                .expect("store anchor proto");
            engine.observe_perceptual_sample(modality.clone(), raw.clone(), cid, 0.9, false, idx as u64 + 1);
            engine.register_perceptual_anchor(modality.clone(), cid, raw, idx as u64 + 1);
        }

        // Introduce an unforeseen 4th concept and run bounded online micro-adaptation.
        let novel_cid = cids[3];
        let novel_raw = deterministic_unit_vec(stable_hash(b"novel_sound_raw"), in_dim);
        let novel_tgt = mem
            .concept_embedding(novel_cid)
            .map(l2_normalize)
            .unwrap_or_else(|| deterministic_unit_vec(stable_hash(b"novel_tgt"), dim));

        let report = engine
            .adapt_perceptual_online_micro(
                &modality,
                &[(novel_cid, novel_raw, novel_tgt)],
                &mut adapters,
                &mut mem,
                &device,
                5,
            )
            .expect("online micro-adapt");

        assert_eq!(report.steps_run, 5);
        assert!(report.committed, "expected micro-adapt to commit: {report:?}");
        assert!(report.mean_anchor_drift <= 0.12, "drift={}", report.mean_anchor_drift);
        assert!(report.anchor_retention >= 0.95, "retention={}", report.anchor_retention);
        assert!(report.loss_after <= report.loss_before + 1e-4);
    }

    #[test]
    fn m82_dream_replay_enforces_real_data_floor_and_m67_quarantine() {
        let device = Device::flex();
        let dim = 32usize;
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&ws_cfg, &device);
        let seeds: Vec<WorldEpisode> = (0..4)
            .map(|i| WorldEpisode {
                sensory_vecs: (0..5)
                    .map(|t| deterministic_unit_vec(100 + i * 10 + t, dim))
                    .collect(),
                sensory_entities: Vec::new(),
                memory_vecs: (0..5)
                    .map(|t| deterministic_unit_vec(200 + i * 10 + t, dim))
                    .collect(),
                context_targets: (0..5)
                    .map(|t| deterministic_unit_vec(300 + i * 10 + t, dim))
                    .collect(),
                next_active_mask: vec![true; 4],
                action_conds: Vec::new(),
            })
            .collect();

        // Requesting more dreams than real seeds must still be hard-capped to <= seed_eps.len() (R-075).
        let (accepted, rejected) =
            synthesize_dream_jepa_windows(&model, &ws_cfg, &seeds, 99, 5, 10.0, &device);
        assert_eq!(rejected, 0);
        assert!(
            !accepted.is_empty() && accepted.len() <= seeds.len(),
            "expected 1..={} dream windows, got {}",
            seeds.len(),
            accepted.len()
        );
        for dw in &accepted {
            assert!(dw.is_imagination, "M67 violation: dream window must be tagged is_imagination");
            assert_eq!(dw.episode.sensory_vecs.len(), 5);
            assert!(dw.mean_dispersion.is_finite());
        }

        // Strict dispersion threshold (0.0) must reject uncertain rollouts.
        let (acc_zero, rej_zero) =
            synthesize_dream_jepa_windows(&model, &ws_cfg, &seeds, 4, 5, 0.0, &device);
        assert!(acc_zero.is_empty() && rej_zero == 4, "acc={} rej={}", acc_zero.len(), rej_zero);
    }

    #[test]
    fn m82_dream_replay_ab_zero_rollbacks_and_no_memory_leak() {
        let device = Device::flex();
        let dim = 32usize;
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim,
            ..Default::default()
        };
        let make_ep = |seed: u64| WorldEpisode {
            sensory_vecs: (0..6)
                .map(|t| deterministic_unit_vec(seed + t, dim))
                .collect(),
            sensory_entities: Vec::new(),
            memory_vecs: (0..6)
                .map(|t| deterministic_unit_vec(seed + 100 + t, dim))
                .collect(),
            context_targets: (0..6)
                .map(|t| deterministic_unit_vec(seed + 200 + t, dim))
                .collect(),
            next_active_mask: vec![true; 5],
            action_conds: Vec::new(),
        };

        let mem_base = neuroaxis_memory::seed_english_lexicon(dim);
        let init_eps_count = mem_base.episode_count();

        let cfg_off = SleepPlasticityConfig {
            dream_replay_enabled: false,
            jepa_steps: 2,
            ..Default::default()
        };
        let mut eng_off = SleepPlasticityEngine::new(dim, cfg_off);
        let mut m_off = WorkspaceModel::new(&ws_cfg, &device);
        for i in 0..4u64 {
            eng_off.pending_jepa_windows.push_back((make_ep(i * 10), None, 0.9));
        }
        let res_off = eng_off
            .consolidate_jepa(&mut m_off, &ws_cfg, &mem_base, &device)
            .expect("consolidate off");
        assert!(res_off.is_some());
        assert_eq!(eng_off.stats().jepa_rollbacks, 0);
        assert_eq!(eng_off.stats().dream_windows_accepted, 0);

        let cfg_on = SleepPlasticityConfig {
            dream_replay_enabled: true,
            max_dream_ratio: 0.99, // must clamp to <= 0.50
            max_dream_dispersion: 10.0,
            jepa_steps: 2,
            ..Default::default()
        };
        let mut eng_on = SleepPlasticityEngine::new(dim, cfg_on);
        let mut m_on = WorkspaceModel::new(&ws_cfg, &device);
        for i in 0..4u64 {
            eng_on.pending_jepa_windows.push_back((make_ep(i * 10), None, 0.9));
        }
        let res_on = eng_on
            .consolidate_jepa(&mut m_on, &ws_cfg, &mem_base, &device)
            .expect("consolidate on");
        let (batch_n, loss_b, loss_a) = res_on.expect("some on");
        assert!(loss_b.is_finite() && loss_a.is_finite());
        assert!(
            batch_n == 6,
            "expected 4 real + 2 dreamed (clamped 0.50), got {batch_n}"
        );
        assert_eq!(eng_on.stats().jepa_rollbacks, 0);
        assert_eq!(eng_on.stats().dream_windows_accepted, 2);
        assert_eq!(mem_base.episode_count(), init_eps_count);
        assert!(eng_on.promoted_jepa_anchors.len() <= 2);
    }
}
