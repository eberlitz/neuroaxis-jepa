//! Competitive Recurrent Independent Mechanisms (RIMs) with sparse Top-k routing,
//! strict state freezing for unselected specialists, and cross-specialist communication.

use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::{
    Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig,
};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::{Int, TensorData, activation};
use noema_core::{
    ConceptId, LanguageTag, SemanticCategory, blend_unit_vecs, l2_norm, l2_normalize,
};
use noema_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceError, l2_normalize_rows};

/// Fixed number of competitive RIM specialists in [`RimSpecialistBank`].
pub const NUM_SPECIALISTS: usize = 4;

/// Dimensionality of modality/context routing cue vector [`RimCueFeatures`].
pub const RIM_CUE_DIM: usize = 8;

/// Hyperparameters configuring [`RimSpecialistBank`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RimConfig {
    pub dim: usize,
    pub top_k: usize,
    pub router_hidden: usize,
    pub router_key_dim: usize,
    pub prior_strength: f32,
}

impl RimConfig {
    /// Standard configuration tuned for concept embedding dimension `dim`.
    pub fn for_dim(dim: usize) -> Self {
        Self {
            dim,
            top_k: 2,
            router_hidden: 64,
            router_key_dim: 32,
            prior_strength: 1.25,
        }
    }
}

/// Structured per-epoch modality, surprise, and continuity signals fed to the RIM router
/// alongside dense conceptual vectors.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RimCueFeatures {
    pub has_text: f32,
    pub has_visual: f32,
    pub is_multimodal: f32,
    pub is_idle: f32,
    pub unknown_ratio: f32,
    pub surprise_norm: f32,
    pub memory_activity: f32,
    pub context_persistence: f32,
}

impl RimCueFeatures {
    /// Encodes cues into a dense `[RIM_CUE_DIM]` tensor input vector.
    pub fn to_array(&self) -> [f32; RIM_CUE_DIM] {
        [
            self.has_text,
            self.has_visual,
            self.is_multimodal,
            self.is_idle,
            self.unknown_ratio,
            self.surprise_norm,
            self.memory_activity,
            self.context_persistence,
        ]
    }

    /// Inductive prior logits aligning each specialist with its domain cues
    /// (`[SyntacticRelational, SpatialVisual, CausalTemporal, SurpriseDetector]`).
    pub fn prior_logits(&self) -> [f32; NUM_SPECIALISTS] {
        [
            1.6 * self.has_text + 1.2 * self.unknown_ratio - 0.6 * self.is_idle,
            1.8 * self.has_visual + 0.5 * self.is_multimodal - 0.5 * self.is_idle,
            1.1 * self.is_idle + 0.9 * self.context_persistence + 0.8 * self.memory_activity,
            2.6 * (self.surprise_norm - 0.40).max(0.0) + 0.7 * self.unknown_ratio + 0.2 * self.is_idle,
        ]
    }
}

/// Single Recurrent Independent Mechanism (RIM) with isolated parameters and timescales.
#[derive(Module, Debug)]
pub struct RimCell {
    gate_proj: Linear,
    cand_proj: Linear,
    state_norm: LayerNorm,
    write_proj: Linear,
    keep_bias: f32,
    dim: usize,
}

impl RimCell {
    /// Initializes an independent RIM cell with custom keep-gate bias timescale.
    pub fn new(dim: usize, keep_bias: f32, device: &Device) -> Self {
        let in_dim = dim * 2 + RIM_CUE_DIM;
        Self {
            gate_proj: LinearConfig::new(in_dim, dim).init(device),
            cand_proj: LinearConfig::new(in_dim, dim).init(device),
            state_norm: LayerNormConfig::new(dim).init(device),
            write_proj: LinearConfig::new(dim, dim).init(device),
            keep_bias,
            dim,
        }
    }

    /// Computes candidate next hidden state `[B, D]` given previous state, specialist input, and cues.
    pub fn forward_candidate(
        &self,
        prev_h: Tensor<2>,
        x_in: Tensor<2>,
        cues: Tensor<2>,
    ) -> Tensor<2> {
        let joined = Tensor::cat(vec![prev_h.clone(), x_in, cues], 1);
        let gate = activation::sigmoid(self.gate_proj.forward(joined.clone()).add_scalar(self.keep_bias));
        let cand = activation::tanh(self.cand_proj.forward(joined));
        let inv_gate = gate.clone().mul_scalar(-1.0).add_scalar(1.0);
        self.state_norm.forward(gate * prev_h + inv_gate * cand)
    }

    /// Projects specialist hidden state into a normalized `[B, D]` Global Workspace write proposal.
    pub fn write_proposal(&self, h: Tensor<2>) -> Tensor<2> {
        l2_normalize_rows(self.write_proj.forward(h), self.dim)
    }
}

/// Outputs emitted by [`RimSpecialistBank::forward_step_batched`].
pub struct RimStepOutput {
    pub next_states: Tensor<3>,
    pub workspace_write: Tensor<2>,
    pub router_logits: Tensor<2>,
    pub sparse_weights: Tensor<2>,
    pub topk_mask: Tensor<2>,
}

/// Bank of 4 competing Recurrent Independent Mechanisms coordinated by key-value Top-k routing
/// and sparse cross-specialist attention.
#[derive(Module, Debug)]
pub struct RimSpecialistBank {
    router_hidden: Linear,
    router_query: Linear,
    specialist_keys: Embedding,
    syntactic_relational: RimCell,
    spatial_visual: RimCell,
    causal_temporal: RimCell,
    surprise_detector: RimCell,
    comm_q: Linear,
    comm_k: Linear,
    comm_v: Linear,
    comm_out: Linear,
    comm_norm: LayerNorm,
    dim: usize,
    top_k: usize,
    router_key_dim: usize,
    comm_dim: usize,
    prior_strength: f32,
}

impl RimSpecialistBank {
    /// Initializes a 4-specialist RIM bank on `device`.
    pub fn new(config: &RimConfig, device: &Device) -> Self {
        let d = config.dim;
        let comm_dim = (d / 4).max(16);
        let r_in = d * 3 + RIM_CUE_DIM;
        Self {
            router_hidden: LinearConfig::new(r_in, config.router_hidden).init(device),
            router_query: LinearConfig::new(config.router_hidden, config.router_key_dim).init(device),
            specialist_keys: EmbeddingConfig::new(NUM_SPECIALISTS, config.router_key_dim)
                .init(device),
            syntactic_relational: RimCell::new(d, 0.0, device),
            spatial_visual: RimCell::new(d, 0.2, device),
            causal_temporal: RimCell::new(d, 1.4, device),
            surprise_detector: RimCell::new(d, -0.3, device),
            comm_q: LinearConfig::new(d, comm_dim).init(device),
            comm_k: LinearConfig::new(d, comm_dim).init(device),
            comm_v: LinearConfig::new(d, comm_dim).init(device),
            comm_out: LinearConfig::new(comm_dim, d).init(device),
            comm_norm: LayerNormConfig::new(d).init(device),
            dim: d,
            top_k: config.top_k.clamp(1, NUM_SPECIALISTS),
            router_key_dim: config.router_key_dim.max(1),
            comm_dim,
            prior_strength: config.prior_strength,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    pub fn router_key_dim(&self) -> usize {
        self.router_key_dim
    }

    pub fn prior_strength(&self) -> f32 {
        self.prior_strength
    }

    fn build_cue_tensors(
        b: usize,
        cues: &[RimCueFeatures],
        device: &Device,
    ) -> (Tensor<2>, Tensor<2>) {
        let mut cue_flat = Vec::with_capacity(b * RIM_CUE_DIM);
        let mut prior_flat = Vec::with_capacity(b * NUM_SPECIALISTS);
        for i in 0..b {
            let feat = cues.get(i).copied().unwrap_or_default();
            cue_flat.extend_from_slice(&feat.to_array());
            prior_flat.extend_from_slice(&feat.prior_logits());
        }
        (
            Tensor::<2>::from_data(TensorData::new(cue_flat, [b, RIM_CUE_DIM]), device),
            Tensor::<2>::from_data(TensorData::new(prior_flat, [b, NUM_SPECIALISTS]), device),
        )
    }

    fn cell_slice(t: &Tensor<3>, b: usize, idx: usize, d: usize) -> Tensor<2> {
        t.clone().slice([0..b, idx..idx + 1, 0..d]).reshape([b, d])
    }

    /// Computes router query `[B, d_k]`, base specialist routing logits `[B, 4]`,
    /// and packed cue features `[B, RIM_CUE_DIM]`.
    pub fn compute_base_router(
        &self,
        sensory: Tensor<2>,
        memory: Tensor<2>,
        context: Tensor<2>,
        cues: &[RimCueFeatures],
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let [b, _] = sensory.dims();
        let device = sensory.device();
        let (cues_t, prior_logits) = Self::build_cue_tensors(b, cues, &device);

        let router_in = Tensor::cat(vec![sensory, memory, context, cues_t.clone()], 1);
        let hidden = activation::gelu(self.router_hidden.forward(router_in));
        let query = self.router_query.forward(hidden);
        let key_ids =
            Tensor::<1, Int>::arange(0..(NUM_SPECIALISTS as i64), &device).unsqueeze_dim::<2>(0);
        let keys = self
            .specialist_keys
            .forward(key_ids)
            .reshape([NUM_SPECIALISTS, self.router_key_dim]);
        let neural_logits = query
            .clone()
            .matmul(keys.transpose())
            .div_scalar((self.router_key_dim as f32).sqrt());
        let base_logits = neural_logits + prior_logits.mul_scalar(self.prior_strength);
        (query, base_logits, cues_t)
    }

    /// Computes raw candidate hidden states for the 4 base specialists from `base_states[:, 0..4, :]`.
    pub fn base_candidates(
        &self,
        base_states: &Tensor<3>,
        specialist_inputs: &[Tensor<2>; NUM_SPECIALISTS],
        cues_t: &Tensor<2>,
    ) -> [Tensor<2>; NUM_SPECIALISTS] {
        let [b, _, d] = base_states.dims();
        let prev_0 = Self::cell_slice(base_states, b, 0, d);
        let prev_1 = Self::cell_slice(base_states, b, 1, d);
        let prev_2 = Self::cell_slice(base_states, b, 2, d);
        let prev_3 = Self::cell_slice(base_states, b, 3, d);

        let cand_0 = self.syntactic_relational.forward_candidate(
            prev_0,
            specialist_inputs[0].clone(),
            cues_t.clone(),
        );
        let cand_1 = self.spatial_visual.forward_candidate(
            prev_1,
            specialist_inputs[1].clone(),
            cues_t.clone(),
        );
        let cand_2 = self.causal_temporal.forward_candidate(
            prev_2,
            specialist_inputs[2].clone(),
            cues_t.clone(),
        );
        let cand_3 = self.surprise_detector.forward_candidate(
            prev_3,
            specialist_inputs[3].clone(),
            cues_t.clone(),
        );
        [cand_0, cand_1, cand_2, cand_3]
    }

    /// Applies sparse cross-specialist attention over `[B, M, D]` (`M >= 4`) and strictly freezes
    /// unselected specialists (`topk_mask == 0.0`).
    pub fn apply_sparse_comm(
        &self,
        stacked: Tensor<3>,
        prev_states: Tensor<3>,
        topk_mask: Tensor<2>,
        inv_mask: Tensor<2>,
    ) -> Tensor<3> {
        let [b, m, d] = stacked.dims();
        let flat = stacked.clone().reshape([b * m, d]);
        let q_c = self
            .comm_q
            .forward(flat.clone())
            .reshape([b, m, self.comm_dim]);
        let k_c = self
            .comm_k
            .forward(flat.clone())
            .reshape([b, m, self.comm_dim]);
        let v_c = self
            .comm_v
            .forward(flat)
            .reshape([b, m, self.comm_dim]);

        let attn_raw = q_c
            .matmul(k_c.swap_dims(1, 2))
            .div_scalar((self.comm_dim.max(1) as f32).sqrt());
        let key_mask = inv_mask.unsqueeze_dim::<3>(1).repeat_dim(1, m);
        let attn_probs = activation::softmax(attn_raw + key_mask.mul_scalar(-1e4), 2);
        let attended = attn_probs
            .matmul(v_c)
            .reshape([b * m, self.comm_dim]);
        let comm_delta = self.comm_out.forward(attended).reshape([b, m, d]);
        let comm_updated = self
            .comm_norm
            .forward((stacked + comm_delta * 0.25).reshape([b * m, d]))
            .reshape([b, m, d]);

        let mask_3d = topk_mask.unsqueeze_dim::<3>(2).repeat_dim(2, d);
        let inv_mask_3d = mask_3d.clone().mul_scalar(-1.0).add_scalar(1.0);
        mask_3d * comm_updated + inv_mask_3d * prev_states
    }

    /// Extracts normalized write proposals from the 4 base specialists in `next_states[:, 0..4, :]`.
    pub fn base_write_proposals(
        &self,
        next_states: &Tensor<3>,
        b: usize,
    ) -> [Tensor<2>; NUM_SPECIALISTS] {
        let d = self.dim;
        [
            self.syntactic_relational
                .write_proposal(Self::cell_slice(next_states, b, 0, d)),
            self.spatial_visual
                .write_proposal(Self::cell_slice(next_states, b, 1, d)),
            self.causal_temporal
                .write_proposal(Self::cell_slice(next_states, b, 2, d)),
            self.surprise_detector
                .write_proposal(Self::cell_slice(next_states, b, 3, d)),
        ]
    }

    /// Reads the 4 base routing key vectors (`[4][d_k]`) for anti-collision repulsion during neurogenesis.
    pub fn base_key_vectors(&self, device: &Device) -> Result<Vec<Vec<f32>>, WorkspaceError> {
        let key_ids =
            Tensor::<1, Int>::arange(0..(NUM_SPECIALISTS as i64), device).unsqueeze_dim::<2>(0);
        let keys = self
            .specialist_keys
            .forward(key_ids)
            .reshape([NUM_SPECIALISTS, self.router_key_dim]);
        let flat = keys
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        Ok(flat
            .chunks_exact(self.router_key_dim)
            .map(|c| c.to_vec())
            .collect())
    }

    /// Executes one batched competition step across all 4 RIM cells without CPU readback:
    /// - `states`: `[B, 4, D]`
    /// - `sensory`, `memory`, `context`: `[B, D]`
    /// - `specialist_inputs`: 4 modality/domain vectors `[B, D]`
    pub fn forward_step_batched(
        &self,
        states: Tensor<3>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
        context: Tensor<2>,
        specialist_inputs: &[Tensor<2>; NUM_SPECIALISTS],
        cues: &[RimCueFeatures],
    ) -> RimStepOutput {
        let [b, _, d] = states.dims();

        // 1. Key-value neural router combined with cue inductive prior.
        let (query, router_logits, cues_t) =
            self.compute_base_router(sensory, memory, context, cues);
        let _ = query;

        // 2. Pure tensor Top-k binary mask (zero CPU readbacks).
        let (topk_mask, inv_mask, sparse_weights) =
            compute_topk_mask_and_weights(router_logits.clone(), self.top_k);

        // 3. Independent cell updates, freezing unselected specialist states exactly.
        let prev_0 = Self::cell_slice(&states, b, 0, d);
        let prev_1 = Self::cell_slice(&states, b, 1, d);
        let prev_2 = Self::cell_slice(&states, b, 2, d);
        let prev_3 = Self::cell_slice(&states, b, 3, d);

        let [cand_0, cand_1, cand_2, cand_3] =
            self.base_candidates(&states, specialist_inputs, &cues_t);

        let blend_active = |idx: usize, cand: Tensor<2>, prev: Tensor<2>| -> Tensor<2> {
            let m = topk_mask.clone().slice([0..b, idx..idx + 1]).repeat_dim(1, d);
            let inv_m = m.clone().mul_scalar(-1.0).add_scalar(1.0);
            m * cand + inv_m * prev
        };

        let active_0 = blend_active(0, cand_0, prev_0);
        let active_1 = blend_active(1, cand_1, prev_1);
        let active_2 = blend_active(2, cand_2, prev_2);
        let active_3 = blend_active(3, cand_3, prev_3);

        let stacked = Tensor::cat(
            vec![
                active_0.unsqueeze_dim::<3>(1),
                active_1.unsqueeze_dim::<3>(1),
                active_2.unsqueeze_dim::<3>(1),
                active_3.unsqueeze_dim::<3>(1),
            ],
            1,
        );

        // 4. Sparse cross-specialist attention among active RIMs; unselected states stay frozen.
        let next_states = self.apply_sparse_comm(
            stacked,
            states,
            topk_mask.clone(),
            inv_mask,
        );

        // 5. Sparse weighted Workspace write proposal from winning specialists.
        let w0 = sparse_weights.clone().slice([0..b, 0..1]).repeat_dim(1, d);
        let w1 = sparse_weights.clone().slice([0..b, 1..2]).repeat_dim(1, d);
        let w2 = sparse_weights.clone().slice([0..b, 2..3]).repeat_dim(1, d);
        let w3 = sparse_weights.clone().slice([0..b, 3..4]).repeat_dim(1, d);

        let [p0, p1, p2, p3] = self.base_write_proposals(&next_states, b);

        let write_raw = w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3;
        let workspace_write = l2_normalize_rows(write_raw, d);

        RimStepOutput {
            next_states,
            workspace_write,
            router_logits,
            sparse_weights,
            topk_mask,
        }
    }

    /// Single-workspace (`B = 1`) wrapper returning `(next_states, workspace_write, sparse_weights)`.
    pub fn forward_step_single(
        &self,
        states: Tensor<2>,
        sensory: Tensor<2>,
        memory: Tensor<2>,
        context: Tensor<2>,
        specialist_inputs: &[Tensor<2>; NUM_SPECIALISTS],
        cues: RimCueFeatures,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let out = self.forward_step_batched(
            states.unsqueeze_dim::<3>(0),
            sensory,
            memory,
            context,
            specialist_inputs,
            &[cues],
        );
        (
            out.next_states.squeeze_dim::<2>(0),
            out.workspace_write,
            out.sparse_weights,
        )
    }

    /// Saves RIM weights in Burn `.bpk` format via [`ModuleRecord`].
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

    /// Loads RIM weights from a Burn `.bpk` checkpoint.
    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        let record = ModuleRecord::load(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        self.try_load_record(record)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }
}

/// Computes pure-tensor Top-$k$ binary mask, inverse mask, and sparse softmax weights for an
/// arbitrary number of competing specialists `M = router_logits.dims()[1]`.
pub fn compute_topk_mask_and_weights(
    router_logits: Tensor<2>,
    top_k: usize,
) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let [b, m] = router_logits.dims();
    let device = router_logits.device();
    let k = top_k.clamp(1, m.max(1));
    let offsets: Vec<f32> = (0..m).map(|idx| -(idx as f32) * 1e-5).collect();
    let tie_offset =
        Tensor::<2>::from_data(TensorData::new(offsets, [1, m]), &device).repeat_dim(0, b);
    let tie_broken = router_logits.clone().detach() + tie_offset;
    let a = tie_broken.clone().unsqueeze_dim::<3>(2).repeat_dim(2, m);
    let b_cmp = tie_broken.unsqueeze_dim::<3>(1).repeat_dim(1, m);
    let rank = b_cmp.greater(a).float().sum_dim(2).squeeze_dim::<2>(2);
    let topk_mask = rank.lower_elem(k as f32).float();

    let inv_mask = topk_mask.clone().mul_scalar(-1.0).add_scalar(1.0);
    let masked_logits = router_logits + inv_mask.clone().mul_scalar(-1e4);
    let sparse_weights = activation::softmax(masked_logits, 1) * topk_mask.clone();
    (topk_mask, inv_mask, sparse_weights)
}

/// One multi-step multimodal/narrative/idle episode used to train and evaluate [`RimSpecialistBank`].
#[derive(Debug, Clone)]
pub struct RimTrainingEpisode {
    pub sensory_vecs: Vec<Vec<f32>>,
    pub memory_vecs: Vec<Vec<f32>>,
    pub context_vecs: Vec<Vec<f32>>,
    pub specialist_inputs: Vec<[Vec<f32>; NUM_SPECIALISTS]>,
    pub cues: Vec<RimCueFeatures>,
    pub target_routing: Vec<[f32; NUM_SPECIALISTS]>,
    pub target_write: Vec<Vec<f32>>,
}

/// Hyperparameters for [`train_rim_specialists`].
#[derive(Debug, Clone)]
pub struct RimTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub weight_decay: f32,
    pub lambda_route: f32,
    pub lambda_write: f32,
    pub lambda_balance: f32,
}

impl Default for RimTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 20,
            batch_size: 16,
            max_lr: 3.5e-3,
            min_lr: 3.5e-4,
            weight_decay: 1e-4,
            lambda_route: 1.0,
            lambda_write: 1.0,
            lambda_balance: 0.35,
        }
    }
}

/// Per-epoch diagnostic report emitted by [`train_rim_specialists`].
#[derive(Debug, Clone)]
pub struct RimEpochReport {
    pub epoch: usize,
    pub train_loss: f32,
    pub val_route_loss: f32,
    pub val_write_loss: f32,
    pub val_topk_match_rate: f32,
    pub specialist_usage: [f32; NUM_SPECIALISTS],
    pub learning_rate: f64,
    pub elapsed_secs: f64,
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Builds balanced multimodal/syntactic/idle/high-surprise episodes from `memory`
/// (and optional visual feature vectors per concept row) for RIM specialization training.
pub fn build_rim_training_episodes(
    memory: &AssociativeMemory,
    visual_samples: Option<&[Vec<f32>]>,
    count: usize,
    episode_len: usize,
    seed: u64,
) -> Vec<RimTrainingEpisode> {
    let dim = memory.dim();
    let en = LanguageTag::en();
    let total = memory.concept_count();
    if count == 0 || episode_len < 2 || total == 0 || dim == 0 {
        return Vec::new();
    }

    let mut loc_ids: Vec<ConceptId> = Vec::new();
    let mut obj_ids: Vec<ConceptId> = Vec::new();
    let mut visual_ids: Vec<ConceptId> = Vec::new();

    for &cid in memory.concept_order() {
        if let Some(node) = memory.concept(cid) {
            match node.category {
                SemanticCategory::Location => loc_ids.push(cid),
                SemanticCategory::PhysicalObject => obj_ids.push(cid),
                _ => {}
            }
            if node.has_visual_prototype {
                visual_ids.push(cid);
            }
        }
    }
    if loc_ids.is_empty() {
        loc_ids = memory.concept_order().iter().copied().take(32).collect();
    }
    if obj_ids.is_empty() {
        obj_ids = memory.concept_order().iter().copied().take(32).collect();
    }
    if visual_ids.is_empty() {
        visual_ids = loc_ids.clone();
    }

    let fallback_emb = memory
        .concept_id_at_row(0)
        .and_then(|cid| memory.concept_embedding(cid))
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| vec![0.0; dim]);

    let mut rng = seed.max(1);
    let mut episodes = Vec::with_capacity(count);

    let pick_emb = |cid: ConceptId| -> Vec<f32> {
        memory
            .concept_embedding(cid)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| fallback_emb.clone())
    };

    let verb_words = ["walked", "entered", "opened", "carried", "found"];
    let mut verb_vecs: Vec<Vec<f32>> = Vec::new();
    for w in verb_words {
        if let Some(hits) = memory.resolve_lexeme(&en, w).first() {
            verb_vecs.push(pick_emb(hits.0));
        }
    }
    if verb_vecs.is_empty() {
        verb_vecs.push(fallback_emb.clone());
    }

    for ep_idx in 0..count {
        let mut cur_scene = loc_ids[(next_u64(&mut rng) as usize) % loc_ids.len()];
        let mut prev_scene_emb = pick_emb(cur_scene);

        let mut sensory_vecs = Vec::with_capacity(episode_len);
        let mut memory_vecs = Vec::with_capacity(episode_len);
        let mut context_vecs = Vec::with_capacity(episode_len);
        let mut specialist_inputs = Vec::with_capacity(episode_len);
        let mut cues = Vec::with_capacity(episode_len);
        let mut target_routing = Vec::with_capacity(episode_len);
        let mut target_write = Vec::with_capacity(episode_len);

        for t in 0..episode_len {
            let regime = (ep_idx + t) % 6;
            let scene_emb = pick_emb(cur_scene);
            let obj_cid = obj_ids[(next_u64(&mut rng) as usize) % obj_ids.len()];
            let obj_emb = pick_emb(obj_cid);
            let verb_emb = &verb_vecs[(next_u64(&mut rng) as usize) % verb_vecs.len()];

            let vis_vec = if let Some(samples) = visual_samples {
                if !samples.is_empty() {
                    let s = &samples[(next_u64(&mut rng) as usize) % samples.len()];
                    if s.len() == dim {
                        s.clone()
                    } else {
                        scene_emb.clone()
                    }
                } else {
                    scene_emb.clone()
                }
            } else {
                let vis_cid = visual_ids[(next_u64(&mut rng) as usize) % visual_ids.len()];
                memory
                    .visual_prototype(vis_cid)
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| scene_emb.clone())
            };

            let (cue, target_route, syn_v, vis_v, cau_v, sur_v, sen_v, mem_v, ctx_v, tgt_w) =
                match regime {
                    0 => {
                        // Known syntactic utterance -> SyntacticRelational + CausalTemporal
                        let syn = blend_unit_vecs(&[(verb_emb, 0.5), (&scene_emb, 0.8)], dim);
                        let mem = blend_unit_vecs(&[(&scene_emb, 0.65), (&obj_emb, 0.35)], dim);
                        let cau = blend_unit_vecs(&[(&scene_emb, 0.6), (&mem, 0.4)], dim);
                        let zero = vec![0.0; dim];
                        let tgt = blend_unit_vecs(&[(&syn, 0.75), (&scene_emb, 0.25)], dim);
                        (
                            RimCueFeatures {
                                has_text: 1.0,
                                surprise_norm: 0.15,
                                memory_activity: 0.70,
                                context_persistence: 0.75,
                                ..Default::default()
                            },
                            [0.65, 0.0, 0.35, 0.0],
                            syn.clone(),
                            zero.clone(),
                            cau,
                            zero,
                            syn,
                            mem,
                            scene_emb.clone(),
                            tgt,
                        )
                    }
                    1 => {
                        // Syntactic frame with unknown word -> SyntacticRelational + SurpriseDetector
                        let syn = blend_unit_vecs(&[(verb_emb, 0.4), (&obj_emb, 0.8)], dim);
                        let sur = l2_normalize(
                            &syn.iter()
                                .zip(prev_scene_emb.iter())
                                .map(|(&a, &b)| a - b)
                                .collect::<Vec<_>>(),
                        );
                        let mem = blend_unit_vecs(&[(&obj_emb, 0.6), (&scene_emb, 0.4)], dim);
                        let cau = blend_unit_vecs(&[(&scene_emb, 0.5), (&mem, 0.5)], dim);
                        let tgt = blend_unit_vecs(&[(&syn, 0.70), (&sur, 0.30)], dim);
                        (
                            RimCueFeatures {
                                has_text: 1.0,
                                unknown_ratio: 0.45,
                                surprise_norm: 0.75,
                                memory_activity: 0.40,
                                context_persistence: 0.35,
                                ..Default::default()
                            },
                            [0.55, 0.0, 0.0, 0.45],
                            syn.clone(),
                            vec![0.0; dim],
                            cau,
                            sur,
                            syn,
                            mem,
                            scene_emb.clone(),
                            tgt,
                        )
                    }
                    2 => {
                        // Visual prototype perception -> SpatialVisual + CausalTemporal
                        let mem = blend_unit_vecs(&[(&vis_vec, 0.65), (&scene_emb, 0.35)], dim);
                        let cau = blend_unit_vecs(&[(&scene_emb, 0.55), (&mem, 0.45)], dim);
                        let tgt = blend_unit_vecs(&[(&vis_vec, 0.75), (&scene_emb, 0.25)], dim);
                        (
                            RimCueFeatures {
                                has_visual: 1.0,
                                surprise_norm: 0.20,
                                memory_activity: 0.70,
                                context_persistence: 0.75,
                                ..Default::default()
                            },
                            [0.0, 0.65, 0.35, 0.0],
                            vec![0.0; dim],
                            vis_vec.clone(),
                            cau,
                            vec![0.0; dim],
                            vis_vec,
                            mem,
                            scene_emb.clone(),
                            tgt,
                        )
                    }
                    3 => {
                        // Multimodal episode -> SyntacticRelational + SpatialVisual
                        let syn = blend_unit_vecs(&[(&scene_emb, 0.7), (verb_emb, 0.3)], dim);
                        let sen = blend_unit_vecs(&[(&syn, 0.5), (&vis_vec, 0.5)], dim);
                        let mem = blend_unit_vecs(&[(&sen, 0.7), (&scene_emb, 0.3)], dim);
                        let cau = blend_unit_vecs(&[(&scene_emb, 0.6), (&mem, 0.4)], dim);
                        let tgt = sen.clone();
                        (
                            RimCueFeatures {
                                has_text: 1.0,
                                has_visual: 1.0,
                                is_multimodal: 1.0,
                                surprise_norm: 0.25,
                                memory_activity: 0.50,
                                context_persistence: 0.50,
                                ..Default::default()
                            },
                            [0.50, 0.50, 0.0, 0.0],
                            syn,
                            vis_vec,
                            cau,
                            vec![0.0; dim],
                            sen,
                            mem,
                            scene_emb.clone(),
                            tgt,
                        )
                    }
                    4 => {
                        // Idle stream tick -> CausalTemporal + SurpriseDetector
                        let zero = vec![0.0; dim];
                        let mem = scene_emb.clone();
                        let cau = blend_unit_vecs(&[(&scene_emb, 0.75), (&mem, 0.25)], dim);
                        let tgt = scene_emb.clone();
                        (
                            RimCueFeatures {
                                is_idle: 1.0,
                                surprise_norm: 0.0,
                                memory_activity: 0.60,
                                context_persistence: 0.90,
                                ..Default::default()
                            },
                            [0.0, 0.0, 0.70, 0.30],
                            zero.clone(),
                            zero.clone(),
                            cau,
                            zero.clone(),
                            zero,
                            mem,
                            scene_emb.clone(),
                            tgt,
                        )
                    }
                    _ => {
                        // Sudden unexpected scene transition -> SurpriseDetector + SpatialVisual or SyntacticRelational
                        let next_scene = loc_ids[(next_u64(&mut rng) as usize) % loc_ids.len()];
                        let next_emb = pick_emb(next_scene);
                        let sur = l2_normalize(
                            &next_emb
                                .iter()
                                .zip(prev_scene_emb.iter())
                                .map(|(&a, &b)| a - b)
                                .collect::<Vec<_>>(),
                        );
                        prev_scene_emb = scene_emb.clone();
                        cur_scene = next_scene;
                        let visual_switch = (ep_idx + t) % 2 == 0;
                        let cau = blend_unit_vecs(&[(&prev_scene_emb, 0.6), (&next_emb, 0.4)], dim);
                        if visual_switch {
                            let tgt = blend_unit_vecs(&[(&next_emb, 0.70), (&sur, 0.30)], dim);
                            (
                                RimCueFeatures {
                                    has_visual: 1.0,
                                    surprise_norm: 0.92,
                                    memory_activity: 0.30,
                                    context_persistence: 0.25,
                                    ..Default::default()
                                },
                                [0.0, 0.40, 0.0, 0.60],
                                vec![0.0; dim],
                                next_emb.clone(),
                                cau,
                                sur,
                                next_emb.clone(),
                                prev_scene_emb.clone(),
                                next_emb,
                                tgt,
                            )
                        } else {
                            let syn = blend_unit_vecs(&[(verb_emb, 0.35), (&next_emb, 0.8)], dim);
                            let tgt = blend_unit_vecs(&[(&syn, 0.70), (&sur, 0.30)], dim);
                            (
                                RimCueFeatures {
                                    has_text: 1.0,
                                    unknown_ratio: 0.30,
                                    surprise_norm: 0.92,
                                    memory_activity: 0.30,
                                    context_persistence: 0.25,
                                    ..Default::default()
                                },
                                [0.40, 0.0, 0.0, 0.60],
                                syn.clone(),
                                vec![0.0; dim],
                                cau,
                                sur,
                                syn,
                                prev_scene_emb.clone(),
                                next_emb,
                                tgt,
                            )
                        }
                    }
                };

            sensory_vecs.push(sen_v);
            memory_vecs.push(mem_v);
            context_vecs.push(ctx_v);
            specialist_inputs.push([syn_v, vis_v, cau_v, sur_v]);
            cues.push(cue);
            target_routing.push(target_route);
            target_write.push(tgt_w);
        }

        episodes.push(RimTrainingEpisode {
            sensory_vecs,
            memory_vecs,
            context_vecs,
            specialist_inputs,
            cues,
            target_routing,
            target_write,
        });
    }

    episodes
}

fn validate_rim_episodes(episodes: &[RimTrainingEpisode], dim: usize) -> Result<usize, WorkspaceError> {
    if episodes.is_empty() {
        return Err(WorkspaceError::InvalidConfig(
            "RIM episodes must be non-empty".to_string(),
        ));
    }
    let mut min_len = usize::MAX;
    for (idx, ep) in episodes.iter().enumerate() {
        let len = ep.sensory_vecs.len();
        if len < 2
            || ep.memory_vecs.len() != len
            || ep.context_vecs.len() != len
            || ep.specialist_inputs.len() != len
            || ep.cues.len() != len
            || ep.target_routing.len() != len
            || ep.target_write.len() != len
        {
            return Err(WorkspaceError::InvalidConfig(format!(
                "RIM episode {idx} length mismatch"
            )));
        }
        for t in 0..len {
            if ep.sensory_vecs[t].len() != dim
                || ep.memory_vecs[t].len() != dim
                || ep.context_vecs[t].len() != dim
                || ep.target_write[t].len() != dim
                || ep.specialist_inputs[t].iter().any(|v| v.len() != dim)
            {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "RIM episode {idx} step {t} dimension mismatch (expected {dim})"
                )));
            }
        }
        min_len = min_len.min(len);
    }
    Ok(min_len)
}

fn build_rim_step_inputs(
    batch: &[&RimTrainingEpisode],
    t: usize,
    dim: usize,
    device: &Device,
) -> (
    Tensor<2>,
    Tensor<2>,
    Tensor<2>,
    [Tensor<2>; NUM_SPECIALISTS],
    Vec<RimCueFeatures>,
    Tensor<2>,
    Tensor<2>,
    Tensor<2>,
    f32,
) {
    let b = batch.len();
    let mut sen_flat = Vec::with_capacity(b * dim);
    let mut mem_flat = Vec::with_capacity(b * dim);
    let mut ctx_flat = Vec::with_capacity(b * dim);
    let mut sp0 = Vec::with_capacity(b * dim);
    let mut sp1 = Vec::with_capacity(b * dim);
    let mut sp2 = Vec::with_capacity(b * dim);
    let mut sp3 = Vec::with_capacity(b * dim);
    let mut cues = Vec::with_capacity(b);
    let mut route_flat = Vec::with_capacity(b * NUM_SPECIALISTS);
    let mut write_flat = Vec::with_capacity(b * dim);
    let mut mask_vals = Vec::with_capacity(b);
    let mut mask_count = 0.0f32;

    for ep in batch {
        sen_flat.extend_from_slice(&ep.sensory_vecs[t]);
        mem_flat.extend_from_slice(&ep.memory_vecs[t]);
        ctx_flat.extend_from_slice(&ep.context_vecs[t]);
        sp0.extend_from_slice(&ep.specialist_inputs[t][0]);
        sp1.extend_from_slice(&ep.specialist_inputs[t][1]);
        sp2.extend_from_slice(&ep.specialist_inputs[t][2]);
        sp3.extend_from_slice(&ep.specialist_inputs[t][3]);
        cues.push(ep.cues[t]);
        route_flat.extend_from_slice(&ep.target_routing[t]);
        write_flat.extend_from_slice(&ep.target_write[t]);
        if l2_norm(&ep.target_write[t]) > 1e-4 {
            mask_vals.push(1.0);
            mask_count += 1.0;
        } else {
            mask_vals.push(0.0);
        }
    }

    (
        Tensor::<2>::from_data(TensorData::new(sen_flat, [b, dim]), device),
        Tensor::<2>::from_data(TensorData::new(mem_flat, [b, dim]), device),
        Tensor::<2>::from_data(TensorData::new(ctx_flat, [b, dim]), device),
        [
            Tensor::<2>::from_data(TensorData::new(sp0, [b, dim]), device),
            Tensor::<2>::from_data(TensorData::new(sp1, [b, dim]), device),
            Tensor::<2>::from_data(TensorData::new(sp2, [b, dim]), device),
            Tensor::<2>::from_data(TensorData::new(sp3, [b, dim]), device),
        ],
        cues,
        Tensor::<2>::from_data(TensorData::new(route_flat, [b, NUM_SPECIALISTS]), device),
        Tensor::<2>::from_data(TensorData::new(write_flat, [b, dim]), device),
        Tensor::<2>::from_data(TensorData::new(mask_vals, [b, 1]), device),
        mask_count,
    )
}

fn unroll_rim_batch(
    bank: &RimSpecialistBank,
    batch: &[&RimTrainingEpisode],
    steps: usize,
    dim: usize,
    cfg: &RimTrainConfig,
    device: &Device,
) -> (Tensor<1>, Tensor<1>, Tensor<1>, Vec<Tensor<2>>) {
    let b = batch.len();
    let mut states = Tensor::<3>::zeros([b, NUM_SPECIALISTS, dim], device);
    let mut route_acc: Option<Tensor<1>> = None;
    let mut write_acc: Option<Tensor<1>> = None;
    let mut active_write_steps = 0.0f32;
    let mut probs_list: Vec<Tensor<2>> = Vec::with_capacity(steps);
    let mut mask_list: Vec<Tensor<2>> = Vec::with_capacity(steps);

    for t in 0..steps {
        let (sen_t, mem_t, ctx_t, sp_in, cues, tgt_route, tgt_write, write_mask, mask_cnt) =
            build_rim_step_inputs(batch, t, dim, device);

        let out = bank.forward_step_batched(states, sen_t, mem_t, ctx_t, &sp_in, &cues);
        states = out.next_states;

        let log_probs = activation::log_softmax(out.router_logits.clone(), 1);
        let step_route = (tgt_route * log_probs).sum_dim(1).mul_scalar(-1.0).mean();
        route_acc = Some(match route_acc {
            Some(acc) => acc + step_route,
            None => step_route,
        });

        if mask_cnt > 0.5 {
            let cos_w = (out.workspace_write * tgt_write).sum_dim(1);
            let step_write = (cos_w.mul_scalar(-1.0).add_scalar(1.0) * write_mask)
                .sum()
                .div_scalar(mask_cnt);
            write_acc = Some(match write_acc {
                Some(acc) => acc + step_write,
                None => step_write,
            });
            active_write_steps += 1.0;
        }

        probs_list.push(activation::softmax(out.router_logits, 1));
        mask_list.push(out.topk_mask);
    }

    let route_loss = match route_acc {
        Some(acc) if steps > 0 => acc.div_scalar(steps as f32),
        _ => Tensor::<1>::zeros([1], device),
    };
    let write_loss = match write_acc {
        Some(acc) if active_write_steps > 0.5 => acc.div_scalar(active_write_steps),
        _ => Tensor::<1>::zeros([1], device),
    };

    let all_probs = Tensor::cat(probs_list, 0);
    let mean_usage = all_probs.mean_dim(0); // [1, 4]
    let balance_loss = mean_usage
        .square()
        .sum()
        .mul_scalar(NUM_SPECIALISTS as f32)
        .add_scalar(-1.0)
        .clamp_min(0.0);

    let total_loss = route_loss.clone() * cfg.lambda_route
        + write_loss.clone() * cfg.lambda_write
        + balance_loss * cfg.lambda_balance;

    (total_loss, route_loss, write_loss, mask_list)
}

fn top2_set(scores: &[f32]) -> [bool; NUM_SPECIALISTS] {
    let mut indexed: Vec<(usize, f32)> = scores
        .iter()
        .take(NUM_SPECIALISTS)
        .copied()
        .enumerate()
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut mask = [false; NUM_SPECIALISTS];
    for (idx, _) in indexed.into_iter().take(2) {
        if let Some(slot) = mask.get_mut(idx) {
            *slot = true;
        }
    }
    mask
}

/// Evaluates [`RimSpecialistBank`] on held-out episodes without autodiff, returning
/// `(val_route_loss, val_write_loss, val_topk_match_rate, specialist_usage_shares)`.
pub fn evaluate_rim_specialists(
    bank: &RimSpecialistBank,
    val_episodes: &[RimTrainingEpisode],
    cfg: &RimTrainConfig,
    device: &Device,
) -> Result<(f32, f32, f32, [f32; NUM_SPECIALISTS]), WorkspaceError> {
    let min_len = validate_rim_episodes(val_episodes, bank.dim())?;
    let infer_device = device.clone().without_autodiff();
    let valid_bank = bank.clone().valid().to_device(&infer_device);
    let d = bank.dim();

    let mut route_sum = 0.0f32;
    let mut write_sum = 0.0f32;
    let mut batch_cnt = 0usize;
    let mut topk_matches = 0usize;
    let mut total_steps = 0usize;
    let mut usage_counts = [0.0f32; NUM_SPECIALISTS];

    for chunk in val_episodes.chunks(cfg.batch_size.max(4)) {
        let ep_refs: Vec<&RimTrainingEpisode> = chunk.iter().collect();
        let b = ep_refs.len();
        let (_, r_loss, w_loss, masks) =
            unroll_rim_batch(&valid_bank, &ep_refs, min_len, d, cfg, &infer_device);
        route_sum += r_loss
            .try_into_scalar::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        write_sum += w_loss
            .try_into_scalar::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        batch_cnt += 1;

        let all_masks = Tensor::cat(masks, 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        for t in 0..min_len {
            for (bi, ep) in ep_refs.iter().enumerate() {
                let offset = (t * b + bi) * NUM_SPECIALISTS;
                if let Some(pred_slice) = all_masks.get(offset..offset + NUM_SPECIALISTS) {
                    let tgt_set = top2_set(&ep.target_routing[t]);
                    let mut match_ok = true;
                    for m in 0..NUM_SPECIALISTS {
                        let active = pred_slice[m] > 0.5;
                        if active {
                            usage_counts[m] += 1.0;
                        }
                        if active != tgt_set[m] {
                            match_ok = false;
                        }
                    }
                    if match_ok {
                        topk_matches += 1;
                    }
                    total_steps += 1;
                }
            }
        }
    }

    let denom = batch_cnt.max(1) as f32;
    let total_sel = usage_counts.iter().sum::<f32>().max(1.0);
    let mut usage = [0.0f32; NUM_SPECIALISTS];
    for m in 0..NUM_SPECIALISTS {
        usage[m] = usage_counts[m] / total_sel;
    }

    Ok((
        route_sum / denom,
        write_sum / denom,
        (topk_matches as f32) / (total_steps.max(1) as f32),
        usage,
    ))
}

/// Trains [`RimSpecialistBank`] with GPU/CPU autodiff on competitive routing, sparse writes,
/// and load balance across all 4 specialists.
pub fn train_rim_specialists(
    mut bank: RimSpecialistBank,
    train_episodes: &[RimTrainingEpisode],
    val_episodes: &[RimTrainingEpisode],
    cfg: &RimTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&RimEpochReport),
) -> Result<(RimSpecialistBank, Vec<RimEpochReport>), WorkspaceError> {
    if cfg.epochs == 0 || cfg.batch_size == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "RIM training epochs and batch_size must be > 0".to_string(),
        ));
    }
    let min_train_len = validate_rim_episodes(train_episodes, bank.dim())?;
    let _ = validate_rim_episodes(val_episodes, bank.dim())?;

    let train_device = device.clone().autodiff();
    bank = bank.valid().to_device(&train_device).train();
    let d = bank.dim();

    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    let n = train_episodes.len();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = 0x517c_c1b7_2722_0a95u64;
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
        let mut batch_cnt = 0usize;

        for batch_ids in perm.chunks(cfg.batch_size) {
            let batch_eps: Vec<&RimTrainingEpisode> =
                batch_ids.iter().map(|&idx| &train_episodes[idx]).collect();
            let (total_loss, _, _, _) =
                unroll_rim_batch(&bank, &batch_eps, min_train_len, d, cfg, &train_device);
            let loss_val = total_loss
                .clone()
                .try_into_scalar::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            train_sum += loss_val;
            batch_cnt += 1;

            let grads = total_loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &bank);
            bank = optimizer.step(lr, bank, grad_params);
        }

        let (val_route_loss, val_write_loss, val_topk_match_rate, specialist_usage) =
            evaluate_rim_specialists(&bank, val_episodes, cfg, device)?;

        let report = RimEpochReport {
            epoch: epoch_idx + 1,
            train_loss: train_sum / (batch_cnt.max(1) as f32),
            val_route_loss,
            val_write_loss,
            val_topk_match_rate,
            specialist_usage,
            learning_rate: lr,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        };
        on_epoch(&report);
        reports.push(report);
    }

    Ok((bank, reports))
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::SpecialistKind;
    use noema_memory::seed_english_lexicon;

    #[test]
    fn rim_sparse_topk_gating_freezes_inactive_specialists() {
        let device = Device::flex();
        device.seed(11);
        let cfg = RimConfig::for_dim(32);
        let bank = RimSpecialistBank::new(&cfg, &device);

        let states = Tensor::<3>::random([1, NUM_SPECIALISTS, 32], burn::tensor::Distribution::Default, &device);
        let sensory = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let memory = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let context = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let inputs = [
            sensory.clone(),
            Tensor::<2>::zeros([1, 32], &device),
            memory.clone(),
            Tensor::<2>::zeros([1, 32], &device),
        ];
        let cue = RimCueFeatures {
            has_text: 1.0,
            unknown_ratio: 0.4,
            memory_activity: 0.5,
            context_persistence: 0.6,
            ..Default::default()
        };

        let out = bank.forward_step_batched(states.clone(), sensory, memory, context, &inputs, &[cue]);
        let weights = out
            .sparse_weights
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let mask = out
            .topk_mask
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();

        let active_cnt = mask.iter().filter(|&&v| v > 0.5).count();
        assert_eq!(active_cnt, 2, "expected exact top_k=2 active masks, got {mask:?}");
        let zero_cnt = weights.iter().filter(|&&w| w == 0.0).count();
        assert_eq!(zero_cnt, 2, "expected 2 zero sparse weights, got {weights:?}");
        let weight_sum: f32 = weights.iter().sum();
        assert!((weight_sum - 1.0).abs() < 1e-4, "expected sparse weights sum to 1.0, got {weight_sum}");

        let before = states
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let after = out
            .next_states
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();

        for m in 0..NUM_SPECIALISTS {
            if mask[m] < 0.5 {
                let s0 = &before[m * 32..(m + 1) * 32];
                let s1 = &after[m * 32..(m + 1) * 32];
                let max_diff = s0
                    .iter()
                    .zip(s1.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-6,
                    "inactive specialist {m} changed state by {max_diff}"
                );
            }
        }
    }

    #[test]
    fn rim_router_specializes_by_input_modality() {
        let device = Device::flex();
        device.seed(19);
        let cfg = RimConfig::for_dim(32);
        let bank = RimSpecialistBank::new(&cfg, &device);
        let states = Tensor::<2>::zeros([NUM_SPECIALISTS, 32], &device);
        let sen = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let mem = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let ctx = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let zero = Tensor::<2>::zeros([1, 32], &device);

        let top2_for = |cue: RimCueFeatures| -> [bool; NUM_SPECIALISTS] {
            let inputs = [sen.clone(), sen.clone(), mem.clone(), zero.clone()];
            let (_, _, w) = bank.forward_step_single(
                states.clone(),
                sen.clone(),
                mem.clone(),
                ctx.clone(),
                &inputs,
                cue,
            );
            let vec = w.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
            [
                vec[0] > 1e-4,
                vec[1] > 1e-4,
                vec[2] > 1e-4,
                vec[3] > 1e-4,
            ]
        };

        let text_active = top2_for(RimCueFeatures {
            has_text: 1.0,
            memory_activity: 0.6,
            context_persistence: 0.7,
            ..Default::default()
        });
        assert!(text_active[SpecialistKind::SyntacticRelational.index()]);

        let vis_active = top2_for(RimCueFeatures {
            has_visual: 1.0,
            memory_activity: 0.6,
            context_persistence: 0.7,
            ..Default::default()
        });
        assert!(vis_active[SpecialistKind::SpatialVisual.index()]);

        let idle_active = top2_for(RimCueFeatures {
            is_idle: 1.0,
            memory_activity: 0.7,
            context_persistence: 0.9,
            ..Default::default()
        });
        assert!(idle_active[SpecialistKind::CausalTemporal.index()]);

        let sur_active = top2_for(RimCueFeatures {
            has_text: 1.0,
            unknown_ratio: 0.5,
            surprise_norm: 0.95,
            ..Default::default()
        });
        assert!(sur_active[SpecialistKind::SurpriseDetector.index()]);
    }

    #[test]
    fn rim_training_improves_routing_and_balances_specialists() {
        let device = Device::flex();
        device.seed(42);
        let dim = 32;
        let mem = seed_english_lexicon(dim);
        let train_eps = build_rim_training_episodes(&mem, None, 24, 12, 77);
        let val_eps = build_rim_training_episodes(&mem, None, 12, 12, 99);

        let cfg = RimConfig::for_dim(dim);
        let train_device = device.clone().autodiff();
        train_device.seed(42);
        let bank = RimSpecialistBank::new(&cfg, &train_device);

        let train_cfg = RimTrainConfig {
            epochs: 8,
            batch_size: 8,
            max_lr: 4.5e-3,
            min_lr: 8e-4,
            ..RimTrainConfig::default()
        };

        let (trained, reports) =
            train_rim_specialists(bank, &train_eps, &val_eps, &train_cfg, &device, |_| {})
                .expect("RIM training succeeds on flex CPU");

        assert!(
            reports.last().unwrap().train_loss < reports.first().unwrap().train_loss,
            "expected RIM training loss to decrease: first={} last={}",
            reports.first().unwrap().train_loss,
            reports.last().unwrap().train_loss
        );

        let (_, _, topk_match, usage) =
            evaluate_rim_specialists(&trained, &val_eps, &train_cfg, &device)
                .expect("RIM evaluation succeeds");
        assert!(
            topk_match >= 0.85,
            "expected held-out RIM Top-2 routing accuracy >= 0.85, got {topk_match:.3}"
        );
        for (idx, &share) in usage.iter().enumerate() {
            assert!(
                share >= 0.08,
                "expected specialist {idx} usage >= 0.08, got {usage:?}"
            );
        }
    }

    #[test]
    fn rim_checkpoint_save_and_load_roundtrip() {
        let device = Device::flex();
        device.seed(7);
        let cfg = RimConfig::for_dim(32);
        let bank = RimSpecialistBank::new(&cfg, &device);

        let states = Tensor::<2>::zeros([NUM_SPECIALISTS, 32], &device);
        let sen = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let mem = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let ctx = Tensor::<2>::random([1, 32], burn::tensor::Distribution::Default, &device);
        let inputs = [sen.clone(), sen.clone(), mem.clone(), ctx.clone()];
        let cue = RimCueFeatures {
            has_text: 1.0,
            has_visual: 1.0,
            is_multimodal: 1.0,
            ..Default::default()
        };

        let (_, write_a, w_a) = bank.forward_step_single(
            states.clone(),
            sen.clone(),
            mem.clone(),
            ctx.clone(),
            &inputs,
            cue,
        );
        let exp_write = write_a.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        let exp_w = w_a.try_into_data().unwrap().try_to_vec::<f32>().unwrap();

        let ckpt = std::env::temp_dir()
            .join("noema_test_rim_ckpt")
            .join("rim_roundtrip.bpk");
        bank.save_checkpoint(&ckpt).expect("save RIM checkpoint");

        let loaded = RimSpecialistBank::new(&cfg, &device)
            .load_checkpoint(&ckpt)
            .expect("load RIM checkpoint");
        let (_, write_b, w_b) =
            loaded.forward_step_single(states, sen, mem, ctx, &inputs, cue);
        let got_write = write_b.try_into_data().unwrap().try_to_vec::<f32>().unwrap();
        let got_w = w_b.try_into_data().unwrap().try_to_vec::<f32>().unwrap();

        for (a, b) in exp_write.iter().zip(got_write.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        for (a, b) in exp_w.iter().zip(got_w.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
