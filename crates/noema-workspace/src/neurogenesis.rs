//! Sleep neurogenesis, wakefulness novelty clustering, dynamic `RimCell` allocation,
//! isolated offline gradient replay, and homeostatic pruning/merging for competitive RIMs.

use std::collections::{HashSet, VecDeque};
use std::path::Path;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::TensorData;
use noema_core::{
    CognitiveAction, SpecialistId, blend_unit_vecs, cosine_similarity, deterministic_unit_vec,
    l2_norm, l2_normalize, stable_hash,
};
use noema_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::rim::{
    NUM_SPECIALISTS, RimCell, RimCueFeatures, RimSpecialistBank, compute_topk_mask_and_weights,
};

const MAX_NOVELTY_BUFFER: usize = 128;
const MAX_BASELINE_REPLAY: usize = 96;
const META_FILENAME: &str = "dynamic_rim_meta.json";

fn default_min_epistemic_dispersion_for_gap() -> f32 {
    0.02
}

fn default_max_familiar_match_strength() -> f32 {
    0.70
}

/// Hyperparameters governing wakefulness novelty clustering, sleep neurogenesis,
/// and homeostatic specialist pruning/merging.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeurogenesisConfig {
    pub enabled: bool,
    pub max_dynamic_specialists: usize,
    pub min_surprise_for_gap: f32,
    #[serde(default = "default_min_epistemic_dispersion_for_gap")]
    pub min_epistemic_dispersion_for_gap: f32,
    #[serde(default = "default_max_familiar_match_strength")]
    pub max_familiar_match_strength: f32,
    pub low_confidence_threshold: f32,
    pub low_margin_threshold: f32,
    pub cluster_join_cosine: f32,
    pub min_cluster_samples: usize,
    pub min_cluster_mean_surprise: f32,
    pub min_cluster_cohesion: f32,
    pub min_novelty_separation: f32,
    pub redundancy_merge_cosine: f32,
    pub redundancy_key_cosine: f32,
    pub grace_sleep_cycles: u64,
    pub prune_after_idle_sleeps: u32,
    pub sleep_train_steps: usize,
    pub sleep_train_lr: f64,
    pub domain_affinity_floor: f32,
    pub domain_affinity_scale: f32,
    pub routing_margin: f32,
}

impl Default for NeurogenesisConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_dynamic_specialists: 6,
            min_surprise_for_gap: 0.45,
            min_epistemic_dispersion_for_gap: default_min_epistemic_dispersion_for_gap(),
            max_familiar_match_strength: default_max_familiar_match_strength(),
            low_confidence_threshold: 0.62,
            low_margin_threshold: 0.20,
            cluster_join_cosine: 0.55,
            min_cluster_samples: 5,
            min_cluster_mean_surprise: 0.45,
            min_cluster_cohesion: 0.55,
            min_novelty_separation: 0.82,
            redundancy_merge_cosine: 0.88,
            redundancy_key_cosine: 0.85,
            grace_sleep_cycles: 2,
            prune_after_idle_sleeps: 3,
            sleep_train_steps: 24,
            sleep_train_lr: 6e-3,
            domain_affinity_floor: 0.35,
            domain_affinity_scale: 4.5,
            routing_margin: 1.4,
        }
    }
}

/// Trainable neural module allocated for each dynamically spawned RIM specialist.
#[derive(Module, Debug)]
pub struct DynamicRimCellModule {
    pub cell: RimCell,
    pub router_head: Linear,
}

impl DynamicRimCellModule {
    /// Initializes a dynamic specialist module with recurrent gate/write weights and router head.
    pub fn new(dim: usize, router_key_dim: usize, keep_bias: f32, device: &Device) -> Self {
        Self {
            cell: RimCell::new(dim, keep_bias, device),
            router_head: LinearConfig::new(router_key_dim.max(1), 1).init(device),
        }
    }

    /// Saves dynamic specialist weights to `path` in Burn `.bpk` format.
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

    /// Loads dynamic specialist weights from a Burn `.bpk` checkpoint.
    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        let record = ModuleRecord::load(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        self.try_load_record(record)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }
}

/// Runtime descriptor + GPU inference module for one dynamically spawned specialist.
#[derive(Debug, Clone)]
pub struct DynamicRimSpecialist {
    pub id: SpecialistId,
    pub name: String,
    pub module: DynamicRimCellModule,
    pub domain_centroid: Vec<f32>,
    pub init_router_key: Vec<f32>,
    pub origin_sleep_cycle: u64,
    pub origin_epoch: u64,
    pub activations_since_last_sleep: u64,
    pub total_activations: u64,
    pub idle_sleep_cycles: u32,
    pub last_write_loss: f32,
}

/// Lightweight summary of an active dynamic specialist for telemetry, CLI, and Inspector UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicSpecialistSummary {
    pub id: SpecialistId,
    pub name: String,
    pub origin_sleep_cycle: u64,
    pub total_activations: u64,
    pub activations_since_last_sleep: u64,
    pub idle_sleep_cycles: u32,
    pub last_write_loss: f32,
}

#[derive(Debug, Clone)]
struct NoveltySample {
    sensory_vec: Vec<f32>,
    memory_vec: Vec<f32>,
    context_vec: Vec<f32>,
    cues: RimCueFeatures,
    surprise: f32,
    label_hint: Option<String>,
    epoch: u64,
}

struct QualifyingCluster {
    score: f32,
    members: Vec<usize>,
    centroid: Vec<f32>,
    mean_surprise: f32,
    name: String,
}

#[derive(Debug, Clone)]
struct BaselineSample {
    sensory_vec: Vec<f32>,
    memory_vec: Vec<f32>,
    context_vec: Vec<f32>,
    cues: RimCueFeatures,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DynamicSpecialistRecord {
    id: SpecialistId,
    name: String,
    checkpoint_file: String,
    domain_centroid: Vec<f32>,
    init_router_key: Vec<f32>,
    origin_sleep_cycle: u64,
    origin_epoch: u64,
    activations_since_last_sleep: u64,
    total_activations: u64,
    idle_sleep_cycles: u32,
    last_write_loss: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DynamicRimPoolMetadata {
    next_specialist_id: u32,
    dim: usize,
    router_key_dim: usize,
    specialists: Vec<DynamicSpecialistRecord>,
}

/// Dynamic competitive RIM specialist pool wrapping the 4 trained core mechanisms (`base`)
/// alongside dynamically spawned and homeostatically pruned [`DynamicRimSpecialist`] cells.
#[derive(Debug, Clone)]
pub struct DynamicRimPool {
    base: RimSpecialistBank,
    dynamic: Vec<DynamicRimSpecialist>,
    next_specialist_id: u32,
    config: NeurogenesisConfig,
    novelty_buffer: VecDeque<NoveltySample>,
    baseline_replay: VecDeque<BaselineSample>,
    cached_init_keys_t: Option<Tensor<2>>,
    cached_centroids_t: Option<Tensor<2>>,
}

impl DynamicRimPool {
    /// Creates a new pool starting from the 4 core specialists with zero dynamic cells yet.
    pub fn new(base: RimSpecialistBank, config: NeurogenesisConfig) -> Self {
        Self {
            base,
            dynamic: Vec::new(),
            next_specialist_id: 1,
            config,
            novelty_buffer: VecDeque::with_capacity(MAX_NOVELTY_BUFFER),
            baseline_replay: VecDeque::with_capacity(MAX_BASELINE_REPLAY),
            cached_init_keys_t: None,
            cached_centroids_t: None,
        }
    }

    fn rebuild_gpu_caches(&mut self, device: &Device) {
        if self.dynamic.is_empty() {
            self.cached_init_keys_t = None;
            self.cached_centroids_t = None;
            return;
        }
        let d = self.base.dim();
        let d_k = self.base.router_key_dim().max(1);
        let k_dyn = self.dynamic.len();
        let infer_device = device.clone().without_autodiff();

        let mut keys_t = vec![0.0_f32; d_k * k_dyn];
        for r in 0..d_k {
            for (j, spec) in self.dynamic.iter().enumerate() {
                keys_t[r * k_dyn + j] = spec.init_router_key.get(r).copied().unwrap_or(0.0);
            }
        }
        self.cached_init_keys_t = Some(Tensor::<2>::from_data(
            TensorData::new(keys_t, [d_k, k_dyn]),
            &infer_device,
        ));

        let mut centroids_t = vec![0.0_f32; d * k_dyn];
        for r in 0..d {
            for (j, spec) in self.dynamic.iter().enumerate() {
                centroids_t[r * k_dyn + j] = spec.domain_centroid.get(r).copied().unwrap_or(0.0);
            }
        }
        self.cached_centroids_t = Some(Tensor::<2>::from_data(
            TensorData::new(centroids_t, [d, k_dyn]),
            &infer_device,
        ));
    }

    /// Immutable reference to the 4 trained base RIM mechanisms.
    pub fn base(&self) -> &RimSpecialistBank {
        &self.base
    }

    /// Replaces the 4 trained base RIM mechanisms cleanly while keeping active config.
    pub fn set_base(&mut self, base: RimSpecialistBank) {
        self.base = base;
    }

    /// Clones the base RIM bank and all dynamically spawned specialist modules onto `target_device`
    /// in inference mode (omitting wake replay buffers) for zero-stall host CPU mirroring.
    pub fn clone_for_inference_device(&self, target_device: &Device) -> Self {
        let infer_dev = target_device.clone().without_autodiff();
        let dynamic = self
            .dynamic
            .iter()
            .map(|spec| DynamicRimSpecialist {
                id: spec.id,
                name: spec.name.clone(),
                module: spec.module.clone().valid().to_device(&infer_dev),
                domain_centroid: spec.domain_centroid.clone(),
                init_router_key: spec.init_router_key.clone(),
                origin_sleep_cycle: spec.origin_sleep_cycle,
                origin_epoch: spec.origin_epoch,
                activations_since_last_sleep: spec.activations_since_last_sleep,
                total_activations: spec.total_activations,
                idle_sleep_cycles: spec.idle_sleep_cycles,
                last_write_loss: spec.last_write_loss,
            })
            .collect();
        let mut cloned = Self {
            base: self.base.clone().valid().to_device(&infer_dev),
            dynamic,
            next_specialist_id: self.next_specialist_id,
            config: self.config.clone(),
            novelty_buffer: VecDeque::new(),
            baseline_replay: VecDeque::new(),
            cached_init_keys_t: None,
            cached_centroids_t: None,
        };
        cloned.rebuild_gpu_caches(&infer_dev);
        cloned
    }

    /// Active neurogenesis configuration.
    pub fn config(&self) -> &NeurogenesisConfig {
        &self.config
    }

    /// Updates neurogenesis & pruning hyperparameters cleanly.
    pub fn set_config(&mut self, cfg: NeurogenesisConfig) {
        self.config = cfg;
    }

    /// Number of currently live dynamically spawned specialists (`K`).
    pub fn dynamic_count(&self) -> usize {
        self.dynamic.len()
    }

    /// Total specialists competing in Top-$k$ (`M = 4 + K`).
    pub fn total_specialists(&self) -> usize {
        NUM_SPECIALISTS + self.dynamic.len()
    }

    /// Current number of unexplained high-surprise observations buffered during wakefulness.
    pub fn novelty_buffer_len(&self) -> usize {
        self.novelty_buffer.len()
    }

    /// Returns metadata summaries of all active dynamic specialists.
    pub fn summaries(&self) -> Vec<DynamicSpecialistSummary> {
        self.dynamic
            .iter()
            .map(|s| DynamicSpecialistSummary {
                id: s.id,
                name: s.name.clone(),
                origin_sleep_cycle: s.origin_sleep_cycle,
                total_activations: s.total_activations,
                activations_since_last_sleep: s.activations_since_last_sleep,
                idle_sleep_cycles: s.idle_sleep_cycles,
                last_write_loss: s.last_write_loss,
            })
            .collect()
    }

    /// Looks up `(SpecialistId, name)` for dynamic specialist slot index `dyn_idx`.
    pub fn dynamic_meta(&self, dyn_idx: usize) -> Option<(SpecialistId, &str)> {
        self.dynamic.get(dyn_idx).map(|s| (s.id, s.name.as_str()))
    }

    /// Increments wakefulness activation statistics for dynamic specialist `dyn_idx`.
    pub fn record_dynamic_activation(&mut self, dyn_idx: usize) {
        if let Some(s) = self.dynamic.get_mut(dyn_idx) {
            s.activations_since_last_sleep = s.activations_since_last_sleep.saturating_add(1);
            s.total_activations = s.total_activations.saturating_add(1);
        }
    }

    /// Executes one Top-$k$ competition step across all `M = 4 + K` specialists without any
    /// intermediate CPU readbacks, preserving strict state freeze on all `M - k` unselected cells.
    pub fn forward_step_single(
        &self,
        states: Tensor<2>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
        context: Tensor<2>,
        specialist_inputs: &[Tensor<2>; NUM_SPECIALISTS],
        cues: RimCueFeatures,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        if self.dynamic.is_empty() {
            return self.base.forward_step_single(
                states,
                sensory,
                memory,
                context,
                specialist_inputs,
                cues,
            );
        }

        let d = self.base.dim();
        let d_k = self.base.router_key_dim().max(1);
        let k_dyn = self.dynamic.len();
        let m = NUM_SPECIALISTS + k_dyn;
        let device = states.device();
        let states_3d = states.unsqueeze_dim::<3>(0);

        // 1. Router query + base 4 logits + vectorized cached dynamic logits on GPU.
        let (query, base_logits, cues_t) = self.base.compute_base_router(
            sensory.clone(),
            memory,
            context,
            &[cues],
        );
        let sensory_norm = l2_normalize_rows(sensory.clone(), d);
        let inv_sqrt_dk = 1.0 / (d_k as f32).sqrt();
        let idle_gate = (1.0 - cues.is_idle).clamp(0.0, 1.0);

        let init_terms = if let Some(ref keys_t) = self.cached_init_keys_t {
            query.clone().matmul(keys_t.clone()).mul_scalar(inv_sqrt_dk)
        } else {
            Tensor::<2>::zeros([1, k_dyn], &device)
        };
        let dom_bonuses = if idle_gate > 0.0 {
            if let Some(ref cents_t) = self.cached_centroids_t {
                sensory_norm
                    .matmul(cents_t.clone())
                    .sub_scalar(self.config.domain_affinity_floor)
                    .clamp_min(0.0)
                    .mul_scalar(self.config.domain_affinity_scale * idle_gate)
            } else {
                Tensor::<2>::zeros([1, k_dyn], &device)
            }
        } else {
            Tensor::<2>::zeros([1, k_dyn], &device)
        };
        let learned_terms = Tensor::cat(
            self.dynamic
                .iter()
                .map(|spec| spec.module.router_head.forward(query.clone()))
                .collect(),
            1,
        );
        let idle_penalty = 6.0 * cues.is_idle.clamp(0.0, 1.0);
        let dyn_logits = if idle_penalty > 0.0 {
            (init_terms + learned_terms + dom_bonuses).sub_scalar(idle_penalty)
        } else {
            init_terms + learned_terms + dom_bonuses
        };
        let all_logits = Tensor::cat(vec![base_logits, dyn_logits], 1);
        let (topk_mask, inv_mask, sparse_weights) =
            compute_topk_mask_and_weights(all_logits, self.base.top_k().clamp(1, m));

        // 2. Candidate hidden states for all M specialists + single vectorized Top-k blend.
        let base_cands = self
            .base
            .base_candidates(&states_3d, specialist_inputs, &cues_t);
        let mut cand_slices = Vec::with_capacity(m);
        for cand in base_cands {
            cand_slices.push(cand.unsqueeze_dim::<3>(1));
        }
        for (j, spec) in self.dynamic.iter().enumerate() {
            let idx = NUM_SPECIALISTS + j;
            let prev = states_3d
                .clone()
                .slice([0..1, idx..idx + 1, 0..d])
                .reshape([1, d]);
            let cand = spec
                .module
                .cell
                .forward_candidate(prev, sensory.clone(), cues_t.clone());
            cand_slices.push(cand.unsqueeze_dim::<3>(1));
        }
        let all_cands = Tensor::cat(cand_slices, 1);
        let mask_3d = topk_mask.clone().unsqueeze_dim::<3>(2).repeat_dim(2, d);
        let inv_3d = inv_mask.clone().unsqueeze_dim::<3>(2).repeat_dim(2, d);
        let stacked = mask_3d * all_cands + inv_3d * states_3d.clone();

        // 3. Sparse cross-specialist communication + exact freeze on inactive rows.
        let next_states =
            self.base
                .apply_sparse_comm(stacked, states_3d, topk_mask, inv_mask);

        // 4. Vectorized sparse weighted workspace write across all M write proposals.
        let base_props = self.base.base_write_proposals(&next_states, 1);
        let mut prop_slices = Vec::with_capacity(m);
        for prop in base_props {
            prop_slices.push(prop.unsqueeze_dim::<3>(1));
        }
        for (j, spec) in self.dynamic.iter().enumerate() {
            let idx = NUM_SPECIALISTS + j;
            let h_dyn = next_states
                .clone()
                .slice([0..1, idx..idx + 1, 0..d])
                .reshape([1, d]);
            prop_slices.push(spec.module.cell.write_proposal(h_dyn).unsqueeze_dim::<3>(1));
        }
        let all_props = Tensor::cat(prop_slices, 1);
        let write_raw = sparse_weights
            .clone()
            .unsqueeze_dim::<3>(1)
            .matmul(all_props)
            .reshape([1, d]);
        let workspace_write = l2_normalize_rows(write_raw, d);

        (next_states.squeeze_dim::<2>(0), workspace_write, sparse_weights)
    }

    /// Observes a non-idle epoch during wakefulness to populate familiar contrast replay samples
    /// and capture genuinely unexplained high-dispersion / low-match-strength gaps in `novelty_buffer`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_awake_step(
        &mut self,
        sensory_vec: &[f32],
        memory_vec: &[f32],
        context_vec: &[f32],
        cues: RimCueFeatures,
        prediction_surprise: f32,
        epistemic_dispersion: f32,
        top_winner_weight: f32,
        winner_margin: f32,
        direct_top_strength: f32,
        has_provisional_or_emergent: bool,
        label_hint: Option<String>,
        epoch: u64,
    ) {
        let d = self.base.dim();
        if !self.config.enabled
            || d == 0
            || cues.is_idle > 0.5
            || sensory_vec.len() != d
            || l2_norm(sensory_vec) <= 1e-4
        {
            return;
        }
        let sen_norm = l2_normalize(sensory_vec);
        let mem_clean = if memory_vec.len() == d {
            memory_vec.to_vec()
        } else {
            vec![0.0; d]
        };
        let ctx_clean = if context_vec.len() == d {
            context_vec.to_vec()
        } else {
            vec![0.0; d]
        };

        // Record familiar, well-grounded steps as contrastive background replay.
        let is_familiar =
            direct_top_strength >= 0.45 && cues.unknown_ratio == 0.0 && !has_provisional_or_emergent;
        if is_familiar {
            if self.baseline_replay.len() >= MAX_BASELINE_REPLAY {
                self.baseline_replay.pop_front();
            }
            self.baseline_replay.push_back(BaselineSample {
                sensory_vec: sen_norm.clone(),
                memory_vec: mem_clean.clone(),
                context_vec: ctx_clean.clone(),
                cues,
            });
        }

        // Reject familiar domain-shifts even when 1-step surprise spikes (`Asleep at the Wheel`).
        if direct_top_strength >= self.config.max_familiar_match_strength
            && cues.unknown_ratio == 0.0
            && !has_provisional_or_emergent
        {
            return;
        }

        let match_gap = (1.0 - direct_top_strength.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let disp = if epistemic_dispersion.is_finite() {
            epistemic_dispersion.max(0.0)
        } else {
            0.0
        };
        let epistemic_novelty = (0.45 * (disp / 0.25).clamp(0.0, 1.5)
            + 0.40 * match_gap
            + 0.15 * prediction_surprise.clamp(0.0, 1.5))
        .clamp(0.0, 1.5);
        let has_epistemic_gap = disp >= self.config.min_epistemic_dispersion_for_gap
            || match_gap >= 0.55
            || cues.unknown_ratio > 0.0
            || has_provisional_or_emergent;
        if epistemic_novelty < self.config.min_surprise_for_gap || !has_epistemic_gap {
            return;
        }

        let max_sim_to_dynamic = self
            .dynamic
            .iter()
            .map(|s| cosine_similarity(&sen_norm, &s.domain_centroid))
            .fold(0.0f32, f32::max);
        if max_sim_to_dynamic >= self.config.redundancy_merge_cosine {
            return;
        }

        let unexplained_visual = cues.has_visual > 0.5 && direct_top_strength < 0.45;
        let unexplained_lexical = cues.unknown_ratio > 0.0 || has_provisional_or_emergent;
        let weak_ungrounded_routing = direct_top_strength < 0.48
            && (top_winner_weight < self.config.low_confidence_threshold
                || winner_margin < self.config.low_margin_threshold);
        let high_epistemic_uncertainty = disp >= 0.12 && match_gap >= 0.35;

        if !(unexplained_visual
            || unexplained_lexical
            || weak_ungrounded_routing
            || high_epistemic_uncertainty)
        {
            return;
        }

        if self.novelty_buffer.len() >= MAX_NOVELTY_BUFFER {
            self.novelty_buffer.pop_front();
        }
        self.novelty_buffer.push_back(NoveltySample {
            sensory_vec: sen_norm,
            memory_vec: mem_clean,
            context_vec: ctx_clean,
            cues,
            surprise: epistemic_novelty,
            label_hint,
            epoch,
        });
    }

    /// Runs offline sleep neurogenesis (spawning at most one new specialized `RimCell` when a
    /// recurring high-surprise gap cluster crosses threshold) followed by homeostatic redundancy
    /// merging and under-utilization pruning, updating `rim_states` rows cleanly.
    pub fn sleep_neurogenesis_and_pruning(
        &mut self,
        memory: &AssociativeMemory,
        rim_states: &mut Tensor<2>,
        sleep_cycle: u64,
        epoch: u64,
        device: &Device,
    ) -> Result<Vec<CognitiveAction>, WorkspaceError> {
        let mut actions = Vec::new();
        let d = self.base.dim();
        let infer_device = device.clone().without_autodiff();

        // Phase A: Neurogenesis on cohesive novel clusters when capacity allows.
        if self.config.enabled
            && d > 0
            && self.dynamic.len() < self.config.max_dynamic_specialists
            && self.novelty_buffer.len() >= self.config.min_cluster_samples.max(2)
        {
            if let Some(cluster) = self.select_qualifying_novelty_cluster(memory) {
                let cluster_indices = cluster.members;
                let centroid = cluster.centroid;
                let mean_surprise = cluster.mean_surprise;
                let name = cluster.name;
                let samples: Vec<NoveltySample> = cluster_indices
                    .iter()
                    .filter_map(|&idx| self.novelty_buffer.get(idx).cloned())
                    .collect();
                let (module, init_router_key, last_write_loss) =
                    self.train_isolated_dynamic_cell(&samples, &centroid, &name, device)?;

                let spec_id = SpecialistId(self.next_specialist_id);
                self.next_specialist_id = self.next_specialist_id.saturating_add(1);

                self.dynamic.push(DynamicRimSpecialist {
                    id: spec_id,
                    name: name.clone(),
                    module,
                    domain_centroid: centroid,
                    init_router_key,
                    origin_sleep_cycle: sleep_cycle,
                    origin_epoch: epoch,
                    activations_since_last_sleep: 0,
                    total_activations: 0,
                    idle_sleep_cycles: 0,
                    last_write_loss,
                });

                let zero_row = Tensor::<2>::zeros([1, d], &infer_device);
                *rim_states = Tensor::cat(vec![rim_states.clone(), zero_row], 0);

                // Remove consumed cluster samples from novelty_buffer cleanly.
                let mut remove_sorted = cluster_indices;
                remove_sorted.sort_unstable_by(|a, b| b.cmp(a));
                for idx in remove_sorted {
                    self.novelty_buffer.remove(idx);
                }

                actions.push(CognitiveAction::SpawnSpecialist {
                    specialist_id: spec_id,
                    name,
                    cluster_size: samples.len(),
                    mean_surprise,
                });
            }
        }

        // Phase B1: Redundancy merge across dynamic specialist pairs.
        'merge_loop: loop {
            let k = self.dynamic.len();
            if k < 2 {
                break;
            }
            for i in 0..k {
                for j in (i + 1)..k {
                    let cent_cos = cosine_similarity(
                        &self.dynamic[i].domain_centroid,
                        &self.dynamic[j].domain_centroid,
                    );
                    let key_cos = cosine_similarity(
                        &self.dynamic[i].init_router_key,
                        &self.dynamic[j].init_router_key,
                    );
                    if cent_cos >= self.config.redundancy_merge_cosine
                        && key_cos >= self.config.redundancy_key_cosine
                    {
                        let (keep_idx, drop_idx) = if self.dynamic[i].total_activations
                            >= self.dynamic[j].total_activations
                        {
                            (i, j)
                        } else {
                            (j, i)
                        };
                        let keep_id = self.dynamic[keep_idx].id;
                        let drop_spec = self.dynamic.remove(drop_idx);
                        let adj_keep = if keep_idx > drop_idx {
                            keep_idx - 1
                        } else {
                            keep_idx
                        };
                        if let Some(keep_spec) = self.dynamic.get_mut(adj_keep) {
                            keep_spec.domain_centroid = blend_unit_vecs(
                                &[
                                    (&keep_spec.domain_centroid, 0.75),
                                    (&drop_spec.domain_centroid, 0.25),
                                ],
                                d,
                            );
                            keep_spec.total_activations = keep_spec
                                .total_activations
                                .saturating_add(drop_spec.total_activations);
                        }
                        *rim_states = remove_state_row(rim_states.clone(), NUM_SPECIALISTS + drop_idx);
                        actions.push(CognitiveAction::PruneSpecialist {
                            specialist_id: drop_spec.id,
                            name: drop_spec.name,
                            reason: "redundant_merge".to_string(),
                            merged_into: Some(keep_id),
                        });
                        continue 'merge_loop;
                    }
                }
            }
            break;
        }

        // Phase B2: Under-utilization pruning past grace sleep window.
        let mut to_prune = Vec::new();
        for (idx, spec) in self.dynamic.iter_mut().enumerate() {
            let age_sleeps = sleep_cycle.saturating_sub(spec.origin_sleep_cycle);
            if spec.activations_since_last_sleep == 0 {
                if age_sleeps >= self.config.grace_sleep_cycles {
                    spec.idle_sleep_cycles = spec.idle_sleep_cycles.saturating_add(1);
                }
            } else {
                spec.idle_sleep_cycles = 0;
            }
            if spec.idle_sleep_cycles >= self.config.prune_after_idle_sleeps {
                to_prune.push(idx);
            }
        }
        for idx in to_prune.into_iter().rev() {
            let dropped = self.dynamic.remove(idx);
            *rim_states = remove_state_row(rim_states.clone(), NUM_SPECIALISTS + idx);
            actions.push(CognitiveAction::PruneSpecialist {
                specialist_id: dropped.id,
                name: dropped.name,
                reason: "underutilized".to_string(),
                merged_into: None,
            });
        }

        // Reset per-cycle activation counters on all surviving dynamic specialists.
        for spec in &mut self.dynamic {
            spec.activations_since_last_sleep = 0;
        }
        self.rebuild_gpu_caches(device);

        Ok(actions)
    }

    fn select_qualifying_novelty_cluster(
        &self,
        memory: &AssociativeMemory,
    ) -> Option<QualifyingCluster> {
        let d = self.base.dim();
        let n = self.novelty_buffer.len();
        let min_samples = self.config.min_cluster_samples.max(2);
        if n < min_samples {
            return None;
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            self.novelty_buffer[b]
                .surprise
                .total_cmp(&self.novelty_buffer[a].surprise)
                .then_with(|| self.novelty_buffer[b].epoch.cmp(&self.novelty_buffer[a].epoch))
        });

        let mut assigned = vec![false; n];
        let mut best_choice: Option<QualifyingCluster> = None;

        for &seed_idx in &order {
            if assigned[seed_idx] {
                continue;
            }
            assigned[seed_idx] = true;
            let mut members = vec![seed_idx];
            let mut centroid = self.novelty_buffer[seed_idx].sensory_vec.clone();

            for &cand_idx in &order {
                if assigned[cand_idx] {
                    continue;
                }
                let sim =
                    cosine_similarity(&self.novelty_buffer[cand_idx].sensory_vec, &centroid);
                if sim >= self.config.cluster_join_cosine {
                    assigned[cand_idx] = true;
                    members.push(cand_idx);
                    let parts: Vec<(&[f32], f32)> = members
                        .iter()
                        .map(|&idx| (self.novelty_buffer[idx].sensory_vec.as_slice(), 1.0))
                        .collect();
                    centroid = blend_unit_vecs(&parts, d);
                }
            }

            if members.len() < min_samples || l2_norm(&centroid) <= 1e-4 {
                continue;
            }

            let cohesion = members
                .iter()
                .map(|&idx| cosine_similarity(&self.novelty_buffer[idx].sensory_vec, &centroid))
                .sum::<f32>()
                / (members.len() as f32);
            let mean_surprise = members
                .iter()
                .map(|&idx| self.novelty_buffer[idx].surprise)
                .sum::<f32>()
                / (members.len() as f32);

            if !cohesion.is_finite()
                || cohesion < self.config.min_cluster_cohesion
                || !mean_surprise.is_finite()
                || mean_surprise < self.config.min_cluster_mean_surprise
            {
                continue;
            }

            let max_existing = self.dynamic
                .iter()
                .map(|s| cosine_similarity(&centroid, &s.domain_centroid))
                .fold(0.0f32, f32::max);
            if max_existing >= self.config.min_novelty_separation {
                continue;
            }

            let name = self.infer_cluster_name(memory, &members, &centroid);
            let score = (members.len() as f32) * mean_surprise * cohesion;
            let replace = best_choice
                .as_ref()
                .map(|best| score > best.score)
                .unwrap_or(true);
            if replace {
                best_choice = Some(QualifyingCluster {
                    score,
                    members,
                    centroid,
                    mean_surprise,
                    name,
                });
            }
        }

        best_choice
    }

    fn infer_cluster_name(
        &self,
        memory: &AssociativeMemory,
        members: &[usize],
        centroid: &[f32],
    ) -> String {
        // 1. Prefer an uncovered EmergentCategory closely aligned with the cluster centroid.
        let mut best_ec: Option<(f32, String)> = None;
        for ec in memory.emergent_categories() {
            if self.dynamic.iter().any(|s| s.name == ec.name) {
                continue;
            }
            let sim = cosine_similarity(centroid, &ec.prototype);
            if sim >= 0.55
                && best_ec
                    .as_ref()
                    .map(|(bs, _)| sim > *bs)
                    .unwrap_or(true)
            {
                best_ec = Some((sim, ec.name.clone()));
            }
        }
        if let Some((_, ec_name)) = best_ec {
            return ec_name;
        }

        // 2. Otherwise pick the most frequent non-empty label hint across cluster samples.
        let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for &idx in members {
            if let Some(ref hint) = self.novelty_buffer[idx].label_hint {
                let clean = hint.trim();
                if !clean.is_empty() && !clean.starts_with('C') {
                    *counts.entry(clean.to_string()).or_insert(0) += 1;
                }
            }
        }
        if let Some((top_hint, _)) = counts.into_iter().max_by_key(|(_, cnt)| *cnt) {
            if !self.dynamic.iter().any(|s| s.name == top_hint) {
                return top_hint;
            }
        }

        format!("domain_{}", self.next_specialist_id)
    }

    fn train_isolated_dynamic_cell(
        &self,
        samples: &[NoveltySample],
        centroid: &[f32],
        name: &str,
        device: &Device,
    ) -> Result<(DynamicRimCellModule, Vec<f32>, f32), WorkspaceError> {
        let d = self.base.dim();
        let d_k = self.base.router_key_dim().max(1);
        let p_cnt = samples.len();
        let infer_device = device.clone().without_autodiff();
        let train_device = device.clone().autodiff();

        // Collect positive router queries and frozen second-highest base specialist logits.
        let mut pos_queries_flat = Vec::with_capacity(p_cnt * d_k);
        let mut pos_sen_flat = Vec::with_capacity(p_cnt * d);
        let mut pos_cues_flat = Vec::with_capacity(p_cnt * crate::rim::RIM_CUE_DIM);
        let mut pos_dom_bonus = Vec::with_capacity(p_cnt);
        let mut pos_second_base = Vec::with_capacity(p_cnt);
        let mut pos_queries_vecs: Vec<Vec<f32>> = Vec::with_capacity(p_cnt);

        for s in samples {
            let sen_t = Tensor::<2>::from_data(TensorData::new(s.sensory_vec.clone(), [1, d]), &infer_device);
            let mem_t = Tensor::<2>::from_data(TensorData::new(s.memory_vec.clone(), [1, d]), &infer_device);
            let ctx_t = Tensor::<2>::from_data(TensorData::new(s.context_vec.clone(), [1, d]), &infer_device);
            let (q_t, base_l_t, _) = self.base.compute_base_router(sen_t, mem_t, ctx_t, &[s.cues]);

            let q_vec = q_t
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let b_logits = base_l_t
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

            pos_queries_flat.extend_from_slice(&q_vec);
            pos_queries_vecs.push(q_vec);
            pos_sen_flat.extend_from_slice(&s.sensory_vec);
            pos_cues_flat.extend_from_slice(&s.cues.to_array());

            let sim = cosine_similarity(&s.sensory_vec, centroid);
            let bonus = (sim - self.config.domain_affinity_floor).max(0.0)
                * self.config.domain_affinity_scale
                * (1.0 - s.cues.is_idle).clamp(0.0, 1.0);
            pos_dom_bonus.push(bonus);
            pos_second_base.push(second_largest(&b_logits));
        }

        let q_parts: Vec<(&[f32], f32)> = pos_queries_vecs.iter().map(|v| (v.as_slice(), 1.0)).collect();
        let mut init_router_key = blend_unit_vecs(&q_parts, d_k);
        if l2_norm(&init_router_key) <= 1e-4 {
            init_router_key = deterministic_unit_vec(stable_hash(name.as_bytes()), d_k);
        }

        // Gather negative contrast samples (baseline_replay far from centroid + orthogonal synthesis).
        let mut neg_sources: Vec<BaselineSample> = self
            .baseline_replay
            .iter()
            .filter(|b| cosine_similarity(&b.sensory_vec, centroid) < 0.65)
            .cloned()
            .collect();
        if neg_sources.len() < 8 {
            let needed = 8 - neg_sources.len();
            for k in 0..needed {
                let raw = deterministic_unit_vec(stable_hash(format!("ortho_neg_{k}").as_bytes()), d);
                let dot = cosine_similarity(&raw, centroid);
                let mut orth: Vec<f32> = raw
                    .iter()
                    .zip(centroid.iter())
                    .map(|(&r, &c)| r - dot * c)
                    .collect();
                orth = l2_normalize(&orth);
                neg_sources.push(BaselineSample {
                    sensory_vec: orth.clone(),
                    memory_vec: vec![0.0; d],
                    context_vec: vec![0.0; d],
                    cues: RimCueFeatures {
                        has_text: 1.0,
                        memory_activity: 0.5,
                        context_persistence: 0.5,
                        ..Default::default()
                    },
                });
            }
        }

        let n_cnt = neg_sources.len();
        let mut neg_queries_flat = Vec::with_capacity(n_cnt * d_k);
        let mut neg_dom_bonus = Vec::with_capacity(n_cnt);
        let mut neg_second_base = Vec::with_capacity(n_cnt);

        for neg in &neg_sources {
            let sen_t = Tensor::<2>::from_data(TensorData::new(neg.sensory_vec.clone(), [1, d]), &infer_device);
            let mem_t = Tensor::<2>::from_data(TensorData::new(neg.memory_vec.clone(), [1, d]), &infer_device);
            let ctx_t = Tensor::<2>::from_data(TensorData::new(neg.context_vec.clone(), [1, d]), &infer_device);
            let (q_t, base_l_t, _) = self.base.compute_base_router(sen_t, mem_t, ctx_t, &[neg.cues]);

            let q_vec = q_t
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            let b_logits = base_l_t
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

            neg_queries_flat.extend_from_slice(&q_vec);
            let sim = cosine_similarity(&neg.sensory_vec, centroid);
            let bonus = (sim - self.config.domain_affinity_floor).max(0.0)
                * self.config.domain_affinity_scale
                * (1.0 - neg.cues.is_idle).clamp(0.0, 1.0);
            neg_dom_bonus.push(bonus);
            neg_second_base.push(second_largest(&b_logits));
        }

        let mut existing_keys = self.base.base_key_vectors(&infer_device)?;
        for s in &self.dynamic {
            if s.init_router_key.len() == d_k {
                existing_keys.push(l2_normalize(&s.init_router_key));
            }
        }
        let e_cnt = existing_keys.len();
        let existing_keys_flat: Vec<f32> = existing_keys
            .into_iter()
            .flat_map(|v| l2_normalize(&v))
            .collect();

        // Build constant training tensors on autodiff train_device.
        let pos_q_t =
            Tensor::<2>::from_data(TensorData::new(pos_queries_flat, [p_cnt, d_k]), &train_device);
        let pos_sen_t =
            Tensor::<2>::from_data(TensorData::new(pos_sen_flat, [p_cnt, d]), &train_device);
        let pos_cues_t = Tensor::<2>::from_data(
            TensorData::new(pos_cues_flat, [p_cnt, crate::rim::RIM_CUE_DIM]),
            &train_device,
        );
        let pos_dom_t =
            Tensor::<2>::from_data(TensorData::new(pos_dom_bonus, [p_cnt, 1]), &train_device);
        let pos_tgt_t = Tensor::<2>::from_data(
            TensorData::new(
                pos_second_base
                    .into_iter()
                    .map(|l| l + self.config.routing_margin)
                    .collect(),
                [p_cnt, 1],
            ),
            &train_device,
        );

        let neg_q_t =
            Tensor::<2>::from_data(TensorData::new(neg_queries_flat, [n_cnt, d_k]), &train_device);
        let neg_dom_t =
            Tensor::<2>::from_data(TensorData::new(neg_dom_bonus, [n_cnt, 1]), &train_device);
        let neg_ceil_t = Tensor::<2>::from_data(
            TensorData::new(
                neg_second_base
                    .into_iter()
                    .map(|l| l - self.config.routing_margin)
                    .collect(),
                [n_cnt, 1],
            ),
            &train_device,
        );

        let init_key_t =
            Tensor::<2>::from_data(TensorData::new(init_router_key.clone(), [1, d_k]), &train_device);
        let inv_sqrt_dk = 1.0 / (d_k as f32).sqrt();
        let pos_init_t = pos_q_t
            .clone()
            .matmul(init_key_t.clone().transpose())
            .mul_scalar(inv_sqrt_dk);
        let neg_init_t = neg_q_t
            .clone()
            .matmul(init_key_t.transpose())
            .mul_scalar(inv_sqrt_dk);
        let existing_keys_t = Tensor::<2>::from_data(
            TensorData::new(existing_keys_flat, [e_cnt, d_k]),
            &train_device,
        );
        let h0_pos = Tensor::<2>::zeros([p_cnt, d], &train_device);

        // Allocate & train ONLY the newly spawned specialist module; base bank stays completely untouched.
        let mut module = DynamicRimCellModule::new(d, d_k, -0.2, &train_device);
        let mut optim = AdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
            .init();

        let steps = self.config.sleep_train_steps.max(1);
        let mut final_write_loss = 0.0f32;

        for step_idx in 0..steps {
            let h1 = module
                .cell
                .forward_candidate(h0_pos.clone(), pos_sen_t.clone(), pos_cues_t.clone());
            let write_prop = module.cell.write_proposal(h1);
            let cos_w = (write_prop * pos_sen_t.clone()).sum_dim(1);
            let loss_write = (cos_w.mul_scalar(-1.0).add_scalar(1.0)).mean();

            let pos_logit =
                pos_init_t.clone() + module.router_head.forward(pos_q_t.clone()) + pos_dom_t.clone();
            let loss_pos = (pos_tgt_t.clone() - pos_logit)
                .clamp_min(0.0)
                .square()
                .mean();

            let neg_logit =
                neg_init_t.clone() + module.router_head.forward(neg_q_t.clone()) + neg_dom_t.clone();
            let loss_neg = (neg_logit - neg_ceil_t.clone())
                .clamp_min(0.0)
                .square()
                .mean();

            let head_vec = l2_normalize_rows(
                module.router_head.weight.val().reshape([1, d_k]),
                d_k,
            );
            let key_cos = head_vec.matmul(existing_keys_t.clone().transpose());
            let loss_repulse = (key_cos.sub_scalar(0.30)).clamp_min(0.0).square().mean();

            let total_loss = loss_write.clone()
                + loss_pos * 1.2
                + loss_neg * 1.5
                + loss_repulse * 0.15;

            if step_idx + 1 == steps {
                final_write_loss = loss_write
                    .clone()
                    .try_into_scalar::<f32>()
                    .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            }

            let grads = total_loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &module);
            module = optim.step(self.config.sleep_train_lr, module, grad_params);
        }

        let valid_module = module.valid().to_device(&infer_device);
        Ok((valid_module, init_router_key, final_write_loss))
    }

    /// Saves dynamic specialist metadata (`dynamic_rim_meta.json`) and `.bpk` checkpoints to `dir`.
    pub fn save_to_dir(&self, dir: &Path) -> Result<(), WorkspaceError> {
        let meta_path = dir.join(META_FILENAME);
        if self.dynamic.is_empty() {
            if meta_path.is_file() {
                let _ = std::fs::remove_file(&meta_path);
            }
            if dir.is_dir() {
                prune_orphaned_rim_checkpoints(dir, &HashSet::new());
            }
            return Ok(());
        }
        std::fs::create_dir_all(dir)
            .map_err(|e| WorkspaceError::Store(format!("failed creating dir: {e}")))?;

        let mut records = Vec::with_capacity(self.dynamic.len());
        let mut keep_files = HashSet::with_capacity(self.dynamic.len());
        for spec in &self.dynamic {
            let ckpt_name = format!("dynamic_rim_{}.bpk", spec.id.0);
            spec.module.save_checkpoint(&dir.join(&ckpt_name))?;
            keep_files.insert(ckpt_name.clone());
            records.push(DynamicSpecialistRecord {
                id: spec.id,
                name: spec.name.clone(),
                checkpoint_file: ckpt_name,
                domain_centroid: spec.domain_centroid.clone(),
                init_router_key: spec.init_router_key.clone(),
                origin_sleep_cycle: spec.origin_sleep_cycle,
                origin_epoch: spec.origin_epoch,
                activations_since_last_sleep: spec.activations_since_last_sleep,
                total_activations: spec.total_activations,
                idle_sleep_cycles: spec.idle_sleep_cycles,
                last_write_loss: spec.last_write_loss,
            });
        }

        let meta = DynamicRimPoolMetadata {
            next_specialist_id: self.next_specialist_id,
            dim: self.base.dim(),
            router_key_dim: self.base.router_key_dim(),
            specialists: records,
        };
        let body = serde_json::to_string_pretty(&meta)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        std::fs::write(&meta_path, body).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        prune_orphaned_rim_checkpoints(dir, &keep_files);
        Ok(())
    }

    /// Reloads persisted dynamic specialists from `dir` onto `device` (`Ok(0)` when absent).
    pub fn load_from_dir(&mut self, dir: &Path, device: &Device) -> Result<usize, WorkspaceError> {
        let meta_path = dir.join(META_FILENAME);
        if !meta_path.is_file() {
            return Ok(0);
        }
        let body =
            std::fs::read_to_string(&meta_path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        let meta: DynamicRimPoolMetadata =
            serde_json::from_str(&body).map_err(|e| WorkspaceError::Store(e.to_string()))?;

        let infer_device = device.clone().without_autodiff();
        let d = self.base.dim();
        let d_k = self.base.router_key_dim().max(1);
        let mut loaded = Vec::with_capacity(meta.specialists.len());
        let mut max_id = 0u32;

        for rec in meta.specialists {
            let ckpt_path = dir.join(&rec.checkpoint_file);
            if !ckpt_path.is_file() {
                continue;
            }
            let module = DynamicRimCellModule::new(d, d_k, -0.2, &infer_device)
                .load_checkpoint(&ckpt_path)?
                .valid()
                .to_device(&infer_device);
            max_id = max_id.max(rec.id.0);
            loaded.push(DynamicRimSpecialist {
                id: rec.id,
                name: rec.name,
                module,
                domain_centroid: rec.domain_centroid,
                init_router_key: rec.init_router_key,
                origin_sleep_cycle: rec.origin_sleep_cycle,
                origin_epoch: rec.origin_epoch,
                activations_since_last_sleep: rec.activations_since_last_sleep,
                total_activations: rec.total_activations,
                idle_sleep_cycles: rec.idle_sleep_cycles,
                last_write_loss: rec.last_write_loss,
            });
        }

        let count = loaded.len();
        self.dynamic = loaded;
        self.next_specialist_id = meta.next_specialist_id.max(max_id.saturating_add(1)).max(1);
        self.rebuild_gpu_caches(&infer_device);
        Ok(count)
    }

    /// Directly injects a dynamic specialist entry (useful in unit tests verifying merge/pruning
    /// without needing to run full sleep episodes twice).
    #[allow(clippy::too_many_arguments)]
    pub fn push_dynamic_for_test(
        &mut self,
        name: impl Into<String>,
        module: DynamicRimCellModule,
        domain_centroid: Vec<f32>,
        init_router_key: Vec<f32>,
        origin_sleep_cycle: u64,
        total_activations: u64,
        rim_states: &mut Tensor<2>,
        device: &Device,
    ) -> SpecialistId {
        let id = SpecialistId(self.next_specialist_id);
        self.next_specialist_id = self.next_specialist_id.saturating_add(1);
        let d = self.base.dim();
        let infer_device = device.clone().without_autodiff();
        self.dynamic.push(DynamicRimSpecialist {
            id,
            name: name.into(),
            module: module.valid().to_device(&infer_device),
            domain_centroid: l2_normalize(&domain_centroid),
            init_router_key: l2_normalize(&init_router_key),
            origin_sleep_cycle,
            origin_epoch: 0,
            activations_since_last_sleep: 0,
            total_activations,
            idle_sleep_cycles: 0,
            last_write_loss: 0.0,
        });
        let zero_row = Tensor::<2>::zeros([1, d], &infer_device);
        *rim_states = Tensor::cat(vec![rim_states.clone(), zero_row], 0);
        self.rebuild_gpu_caches(&infer_device);
        id
    }
}

fn prune_orphaned_rim_checkpoints(dir: &Path, keep_files: &HashSet<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with("dynamic_rim_")
            && name.ends_with(".bpk")
            && !keep_files.contains(name)
        {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn second_largest(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted.get(1).copied().unwrap_or(sorted[0])
}

fn remove_state_row(states: Tensor<2>, row_to_remove: usize) -> Tensor<2> {
    let [rows, dim] = states.dims();
    if rows <= 1 || row_to_remove >= rows {
        return states;
    }
    let mut parts = Vec::with_capacity(2);
    if row_to_remove > 0 {
        parts.push(states.clone().slice([0..row_to_remove, 0..dim]));
    }
    if row_to_remove + 1 < rows {
        parts.push(states.clone().slice([row_to_remove + 1..rows, 0..dim]));
    }
    if parts.len() == 1 {
        parts.into_iter().next().unwrap_or(states)
    } else {
        Tensor::cat(parts, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rim::RimConfig;

    #[test]
    fn dynamic_rim_pool_freezes_inactive_base_and_dynamic_specialists() {
        let device = Device::flex();
        device.seed(17);
        let dim = 32;
        let base_cfg = RimConfig::for_dim(dim);
        let base = RimSpecialistBank::new(&base_cfg, &device);
        let mut pool = DynamicRimPool::new(base, NeurogenesisConfig::default());

        let mut states = Tensor::<2>::random(
            [NUM_SPECIALISTS, dim],
            burn::tensor::Distribution::Default,
            &device,
        );
        let dyn_mod = DynamicRimCellModule::new(dim, base_cfg.router_key_dim, -0.2, &device);
        let dyn_cent = deterministic_unit_vec(stable_hash(b"dyn_test_domain"), dim);
        let dyn_key = deterministic_unit_vec(stable_hash(b"dyn_test_key"), base_cfg.router_key_dim);
        pool.push_dynamic_for_test(
            "novel_shape",
            dyn_mod,
            dyn_cent,
            dyn_key,
            1,
            0,
            &mut states,
            &device,
        );
        assert_eq!(pool.total_specialists(), 5);
        assert_eq!(states.dims(), [5, dim]);

        let sensory = Tensor::<2>::random([1, dim], burn::tensor::Distribution::Default, &device);
        let memory = Tensor::<2>::random([1, dim], burn::tensor::Distribution::Default, &device);
        let context = Tensor::<2>::random([1, dim], burn::tensor::Distribution::Default, &device);
        let inputs = [
            sensory.clone(),
            sensory.clone(),
            memory.clone(),
            Tensor::<2>::zeros([1, dim], &device),
        ];
        let cues = RimCueFeatures {
            has_text: 1.0,
            memory_activity: 0.6,
            context_persistence: 0.7,
            ..Default::default()
        };

        let (next_states, write, weights) =
            pool.forward_step_single(states.clone(), sensory, memory, context, &inputs, cues);
        let w_vec = weights.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        let write_vec = write.try_into_data().unwrap().try_to_vec::<f32>().unwrap();

        assert_eq!(w_vec.len(), 5);
        let active_cnt = w_vec.iter().filter(|&&w| w > 1e-4).count();
        assert_eq!(active_cnt, 2, "expected Top-2 winners among 5 cells, got {w_vec:?}");
        let sum_w: f32 = w_vec.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-4, "sum(weights)={sum_w}");
        assert!((l2_norm(&write_vec) - 1.0).abs() < 1e-3);

        let before = states.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        let after = next_states.try_into_data().unwrap().try_to_vec::<f32>().unwrap();

        for idx in 0..5 {
            if w_vec[idx] <= 1e-4 {
                let s0 = &before[idx * dim..(idx + 1) * dim];
                let s1 = &after[idx * dim..(idx + 1) * dim];
                let max_diff = s0
                    .iter()
                    .zip(s1.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-6,
                    "unselected specialist {idx} changed state by {max_diff}"
                );
            }
        }
    }

    #[test]
    fn save_to_dir_prunes_orphaned_dynamic_rim_checkpoints() {
        let device = Device::flex();
        device.seed(19);
        let dim = 32;
        let base_cfg = RimConfig::for_dim(dim);
        let base = RimSpecialistBank::new(&base_cfg, &device);
        let mut pool = DynamicRimPool::new(base.clone(), NeurogenesisConfig::default());
        let mut states = Tensor::<2>::zeros([NUM_SPECIALISTS, dim], &device);

        let dyn_mod = DynamicRimCellModule::new(dim, base_cfg.router_key_dim, -0.2, &device);
        let sid = pool.push_dynamic_for_test(
            "active_spec",
            dyn_mod,
            deterministic_unit_vec(1, dim),
            deterministic_unit_vec(2, base_cfg.router_key_dim),
            1,
            5,
            &mut states,
            &device,
        );

        let dir = std::env::temp_dir().join("noema_test_prune_orphaned_rim_bpk");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let stale_path = dir.join("dynamic_rim_999.bpk");
        let unrelated_path = dir.join("workspace_jepa_512d.bpk");
        std::fs::write(&stale_path, b"stale").unwrap();
        std::fs::write(&unrelated_path, b"keep").unwrap();

        pool.save_to_dir(&dir).expect("save with active cell");
        assert!(!stale_path.exists(), "stale dynamic_rim_999.bpk should be pruned");
        assert!(
            dir.join(format!("dynamic_rim_{}.bpk", sid.0)).is_file(),
            "active dynamic_rim .bpk must remain"
        );
        assert!(unrelated_path.is_file(), "unrelated .bpk checkpoints must not be touched");

        let empty_pool = DynamicRimPool::new(base, NeurogenesisConfig::default());
        empty_pool.save_to_dir(&dir).expect("save empty pool");
        assert!(!dir.join(format!("dynamic_rim_{}.bpk", sid.0)).exists());
        assert!(unrelated_path.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn neurogenesis_rejects_familiar_high_surprise_shift_and_accepts_epistemic_gap() {
        let device = Device::flex();
        device.seed(31);
        let dim = 32;
        let base = RimSpecialistBank::new(&RimConfig::for_dim(dim), &device);
        let mut pool = DynamicRimPool::new(base, NeurogenesisConfig::default());

        let sen = deterministic_unit_vec(stable_hash(b"neuro_gap_probe"), dim);
        let mem = vec![0.0; dim];
        let ctx = vec![0.0; dim];
        let cues = RimCueFeatures {
            has_text: 1.0,
            ..Default::default()
        };

        // 1. High-surprise familiar domain shift (high direct_top_strength, no unknown tokens) must NOT buffer.
        pool.observe_awake_step(&sen, &mem, &ctx, cues, 0.95, 0.01, 0.40, 0.05, 0.85, false, None, 1);
        assert_eq!(pool.novelty_buffer_len(), 0);

        // 2. Low dispersion with moderate match (below match_gap >= 0.55) despite high raw 1-step surprise must NOT buffer.
        pool.observe_awake_step(&sen, &mem, &ctx, cues, 0.90, 0.005, 0.40, 0.05, 0.55, false, None, 2);
        assert_eq!(pool.novelty_buffer_len(), 0);

        // 3. Genuine high epistemic dispersion + match gap accepts even at moderate 1-step surprise.
        pool.observe_awake_step(&sen, &mem, &ctx, cues, 0.20, 0.24, 0.40, 0.05, 0.50, false, None, 3);
        assert_eq!(pool.novelty_buffer_len(), 1);
    }
}
