//! GPU-resident concept & episodic memory index (`VramMemoryIndex`).
//!
//! Keeps dense L2-normalized conceptual embeddings `[capacity, dim]` and the
//! Modern Hopfield episodic ring buffer `[max_episodes, dim]` resident on the
//! active `burn` device (AMD Radeon 8060S Vulkan VRAM in production, `Device::flex`
//! in unit tests) for sub-millisecond batch similarity search and Hopfield recall.

use std::collections::{HashMap, HashSet};

use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use noema_core::{ConceptId, ModalityId, l2_norm, l2_normalize};
use noema_memory::AssociativeMemory;

use crate::model::WorkspaceError;

#[derive(Debug)]
struct ModalityPrototypeTable {
    matrix: Tensor<2>,
    capacity: usize,
    count: usize,
    row_to_concept: Vec<ConceptId>,
    concept_to_row: HashMap<ConceptId, usize>,
}

fn build_modality_table(
    dim: usize,
    entries: &[(ConceptId, Vec<f32>)],
    device: &Device,
) -> Option<ModalityPrototypeTable> {
    if dim == 0 || entries.is_empty() {
        return None;
    }
    let mut flat = Vec::new();
    let mut row_to_concept = Vec::new();
    let mut concept_to_row = HashMap::new();
    for (cid, proto) in entries {
        if proto.len() != dim || l2_norm(proto) <= 1e-4 {
            continue;
        }
        let row = row_to_concept.len();
        flat.extend_from_slice(&l2_normalize(proto));
        row_to_concept.push(*cid);
        concept_to_row.insert(*cid, row);
    }
    let count = row_to_concept.len();
    if count == 0 {
        return None;
    }
    let capacity = (count + 64).max(32);
    let mut matrix = Tensor::<2>::zeros([capacity, dim], device);
    let data_t = Tensor::<2>::from_data(TensorData::new(flat, [count, dim]), device);
    matrix = matrix.slice_assign([0..count, 0..dim], data_t);
    Some(ModalityPrototypeTable {
        matrix,
        capacity,
        count,
        row_to_concept,
        concept_to_row,
    })
}

/// Device-resident tensor index mirroring `AssociativeMemory` vectors, non-text modality
/// prototype tables, and episodes.
#[derive(Debug)]
pub struct VramMemoryIndex {
    device: Device,
    dim: usize,
    concept_matrix: Option<Tensor<2>>,
    capacity: usize,
    synced_concepts: usize,
    row_to_concept: Vec<ConceptId>,
    modality_tables: HashMap<ModalityId, ModalityPrototypeTable>,
    episode_matrix: Option<Tensor<2>>,
    episode_timestamps: Vec<u64>,
    max_episodes: usize,
    episode_count: usize,
    episode_cursor: usize,
}

impl VramMemoryIndex {
    /// Allocates device buffers and uploads all concepts and existing episodes from `memory`.
    pub fn new_from_memory(
        memory: &AssociativeMemory,
        max_episodes: usize,
        device: Device,
    ) -> Self {
        let dim = memory.dim();
        let n = memory.embedding_row_count();
        let capacity = (n + 1024).max(64);
        let max_eps = max_episodes.max(16);

        let concept_matrix = if dim > 0 {
            let mut mat = Tensor::<2>::zeros([capacity, dim], &device);
            if n > 0 {
                let slice = memory.embedding_slice_range(0, n);
                if slice.len() == n * dim {
                    let init_t = Tensor::<2>::from_data(TensorData::new(slice.to_vec(), [n, dim]), &device);
                    mat = mat.slice_assign([0..n, 0..dim], init_t);
                }
            }
            Some(mat)
        } else {
            None
        };

        let mut episode_matrix = if dim > 0 {
            Some(Tensor::<2>::zeros([max_eps, dim], &device))
        } else {
            None
        };

        let mut episode_timestamps = vec![0u64; max_eps];
        let mut ep_count = 0usize;
        let mut ep_cursor = 0usize;
        if dim > 0 && memory.episode_count() > 0 {
            let skip = memory.episode_count().saturating_sub(max_eps);
            let mut flat = Vec::new();
            for ep in memory.episodes().iter().skip(skip) {
                if ep.context_vec.len() == dim && ep_count < max_eps {
                    flat.extend_from_slice(&ep.context_vec);
                    episode_timestamps[ep_count] = ep.timestamp_unix_secs;
                    ep_count += 1;
                }
            }
            if ep_count > 0 {
                if let Some(mat) = episode_matrix.take() {
                    let eps_t = Tensor::<2>::from_data(
                        TensorData::new(flat, [ep_count, dim]),
                        &device,
                    );
                    episode_matrix = Some(mat.slice_assign([0..ep_count, 0..dim], eps_t));
                    ep_cursor = ep_count % max_eps;
                }
            }
        }

        let mut modality_tables = HashMap::new();
        if dim > 0 {
            for mod_id in memory.active_non_text_modalities() {
                let protos = memory.modality_prototypes_for(&mod_id);
                if let Some(table) = build_modality_table(dim, &protos, &device) {
                    modality_tables.insert(mod_id, table);
                }
            }
        }

        Self {
            device,
            dim,
            concept_matrix,
            capacity,
            synced_concepts: n,
            row_to_concept: memory.concept_order().to_vec(),
            modality_tables,
            episode_matrix,
            episode_timestamps,
            max_episodes: max_eps,
            episode_count: ep_count,
            episode_cursor: ep_cursor,
        }
    }

    /// Number of concept vectors currently synchronized in device memory.
    pub fn synced_concepts(&self) -> usize {
        self.synced_concepts
    }

    /// Number of active episodic vectors stored in device memory.
    pub fn episode_count(&self) -> usize {
        self.episode_count
    }

    /// Returns whether a non-text modality currently has an indexed GPU prototype table.
    pub fn has_modality_table(&self, modality: &ModalityId) -> bool {
        self.modality_tables
            .get(modality)
            .is_some_and(|t| t.count > 0)
    }

    /// Number of prototypes currently indexed on GPU for `modality`.
    pub fn modality_prototype_count(&self, modality: &ModalityId) -> usize {
        self.modality_tables.get(modality).map_or(0, |t| t.count)
    }

    /// Sorted list of all non-text modalities currently indexed on GPU.
    pub fn indexed_modalities(&self) -> Vec<ModalityId> {
        let mut mods: Vec<ModalityId> = self
            .modality_tables
            .iter()
            .filter(|(_, t)| t.count > 0)
            .map(|(m, _)| m.clone())
            .collect();
        mods.sort();
        mods
    }

    /// Estimated device memory occupied by concept, modality prototype, and episodic buffers in bytes.
    pub fn vram_bytes_estimate(&self) -> usize {
        let mod_elems: usize = self
            .modality_tables
            .values()
            .map(|t| t.capacity * self.dim)
            .sum();
        (self.capacity * self.dim + self.max_episodes * self.dim + mod_elems)
            * std::mem::size_of::<f32>()
    }

    /// Incrementally uploads newly induced concepts from `memory` without copying the full table
    /// unless allocated capacity must grow.
    pub fn sync_new_concepts(&mut self, memory: &AssociativeMemory) {
        let total = memory.embedding_row_count();
        if total <= self.synced_concepts || self.dim == 0 {
            return;
        }

        if total > self.capacity {
            // Release old device buffer before allocating a larger matrix to avoid peak VRAM doubling.
            self.concept_matrix = None;
            let new_capacity = (total + 1024).max(self.capacity.saturating_mul(2));
            let mut mat = Tensor::<2>::zeros([new_capacity, self.dim], &self.device);
            let all_slice = memory.embedding_slice_range(0, total);
            if all_slice.len() == total * self.dim {
                let all_t = Tensor::<2>::from_data(
                    TensorData::new(all_slice.to_vec(), [total, self.dim]),
                    &self.device,
                );
                mat = mat.slice_assign([0..total, 0..self.dim], all_t);
            }
            self.concept_matrix = Some(mat);
            self.capacity = new_capacity;
            self.row_to_concept = memory.concept_order().to_vec();
            self.synced_concepts = total;
            return;
        }

        let start = self.synced_concepts;
        let delta_count = total - start;
        let delta_slice = memory.embedding_slice_range(start, total);
        if delta_slice.len() != delta_count * self.dim {
            return;
        }

        // Take ownership before slice_assign so burn mutates the tensor buffer in place.
        let mat = self
            .concept_matrix
            .take()
            .unwrap_or_else(|| Tensor::<2>::zeros([self.capacity, self.dim], &self.device));
        let delta_t = Tensor::<2>::from_data(
            TensorData::new(delta_slice.to_vec(), [delta_count, self.dim]),
            &self.device,
        );
        self.concept_matrix = Some(mat.slice_assign([start..total, 0..self.dim], delta_t));

        if let Some(new_ids) = memory.concept_order().get(start..total) {
            self.row_to_concept.extend_from_slice(new_ids);
        }
        self.synced_concepts = total;
    }

    /// Incrementally syncs dirty non-text modality prototype tables (`O(|dirty|)`) and
    /// rebuilds only modalities affected by sleep unification or quarantine expiration.
    pub fn sync_modality_prototypes(&mut self, memory: &mut AssociativeMemory) {
        let (dirty_updates, dirty_rebuilds) = memory.take_dirty_vram_modality_updates();
        if self.dim == 0 || (dirty_updates.is_empty() && dirty_rebuilds.is_empty()) {
            return;
        }
        let text_mod = ModalityId::text();
        let mut rebuilt: HashSet<ModalityId> = HashSet::new();
        for mod_id in dirty_rebuilds {
            if mod_id == text_mod {
                continue;
            }
            let protos = memory.modality_prototypes_for(&mod_id);
            match build_modality_table(self.dim, &protos, &self.device) {
                Some(table) => {
                    self.modality_tables.insert(mod_id.clone(), table);
                }
                None => {
                    self.modality_tables.remove(&mod_id);
                }
            }
            rebuilt.insert(mod_id);
        }

        for (raw_cid, mod_id) in dirty_updates {
            if mod_id == text_mod || rebuilt.contains(&mod_id) {
                continue;
            }
            let canon = memory.canonical_id(raw_cid);
            let Some(proto) = memory.modality_prototype(canon, &mod_id) else {
                continue;
            };
            if proto.len() != self.dim || l2_norm(proto) <= 1e-4 {
                continue;
            }
            let clean = l2_normalize(proto);
            let need_rebuild = match self.modality_tables.get_mut(&mod_id) {
                Some(table) => {
                    if let Some(&row) = table.concept_to_row.get(&canon) {
                        let mat = std::mem::replace(
                            &mut table.matrix,
                            Tensor::<2>::zeros([1, 1], &self.device),
                        );
                        let row_t = Tensor::<2>::from_data(
                            TensorData::new(clean, [1, self.dim]),
                            &self.device,
                        );
                        table.matrix = mat.slice_assign([row..row + 1, 0..self.dim], row_t);
                        false
                    } else if table.count < table.capacity {
                        let row = table.count;
                        let mat = std::mem::replace(
                            &mut table.matrix,
                            Tensor::<2>::zeros([1, 1], &self.device),
                        );
                        let row_t = Tensor::<2>::from_data(
                            TensorData::new(clean, [1, self.dim]),
                            &self.device,
                        );
                        table.matrix = mat.slice_assign([row..row + 1, 0..self.dim], row_t);
                        table.row_to_concept.push(canon);
                        table.concept_to_row.insert(canon, row);
                        table.count += 1;
                        false
                    } else {
                        true
                    }
                }
                None => true,
            };
            if need_rebuild {
                let protos = memory.modality_prototypes_for(&mod_id);
                if let Some(table) = build_modality_table(self.dim, &protos, &self.device) {
                    self.modality_tables.insert(mod_id.clone(), table);
                } else {
                    self.modality_tables.remove(&mod_id);
                }
                rebuilt.insert(mod_id);
            }
        }
    }

    /// Synchronizes only modified existing concept embeddings and non-text modality prototype tables
    /// in place (`O(|dirty|)`), avoiding full matrix rebuilds when definitional learning or sleep
    /// realigns vectors.
    pub fn sync_modified_rows(&mut self, memory: &mut AssociativeMemory) {
        self.sync_modality_prototypes(memory);
        let dirty = memory.take_dirty_embedding_rows();
        if dirty.is_empty() || self.dim == 0 || self.synced_concepts == 0 {
            return;
        }
        let mut mat = self
            .concept_matrix
            .take()
            .unwrap_or_else(|| Tensor::<2>::zeros([self.capacity, self.dim], &self.device));
        for row in dirty {
            if row >= self.synced_concepts {
                continue;
            }
            if let Some(&cid) = memory.concept_order().get(row) {
                if let Some(slot) = self.row_to_concept.get_mut(row) {
                    *slot = cid;
                }
            }
            if let Some(emb) = memory.embedding_row(row) {
                if emb.len() == self.dim {
                    let row_t = Tensor::<2>::from_data(
                        TensorData::new(emb.to_vec(), [1, self.dim]),
                        &self.device,
                    );
                    mat = mat.slice_assign([row..row + 1, 0..self.dim], row_t);
                }
            }
        }
        self.concept_matrix = Some(mat);
    }

    /// Writes a new L2-normalized episodic trace into the circular VRAM Hopfield buffer in place.
    pub fn push_episode(&mut self, vec: &[f32]) {
        self.push_episode_with_timestamp(vec, 0);
    }

    /// Writes a new L2-normalized episodic trace and its Unix timestamp into the circular VRAM
    /// Hopfield buffer in place.
    pub fn push_episode_with_timestamp(&mut self, vec: &[f32], timestamp_unix_secs: u64) {
        if self.dim == 0
            || vec.len() != self.dim
            || self.max_episodes == 0
            || l2_norm(vec) <= 1e-4
        {
            return;
        }
        let clean = l2_normalize(vec);
        let cursor = self.episode_cursor;
        let mat = self
            .episode_matrix
            .take()
            .unwrap_or_else(|| Tensor::<2>::zeros([self.max_episodes, self.dim], &self.device));
        let ep_t = Tensor::<2>::from_data(TensorData::new(clean, [1, self.dim]), &self.device);
        self.episode_matrix = Some(mat.slice_assign([cursor..cursor + 1, 0..self.dim], ep_t));
        if cursor < self.episode_timestamps.len() {
            self.episode_timestamps[cursor] = timestamp_unix_secs;
        }
        self.episode_cursor = (cursor + 1) % self.max_episodes;
        self.episode_count = (self.episode_count + 1).min(self.max_episodes);
    }

    /// Computes exact cosine Top-`k` semantic matches on the GPU for a single query vector.
    pub fn search_semantic_topk(
        &self,
        query_vec: &[f32],
        top_k: usize,
        min_sim: f32,
    ) -> Result<Vec<(ConceptId, f32)>, WorkspaceError> {
        if top_k == 0
            || self.synced_concepts == 0
            || self.dim == 0
            || query_vec.len() != self.dim
            || l2_norm(query_vec) <= 1e-4
        {
            return Ok(Vec::new());
        }
        let Some(mat) = self.concept_matrix.as_ref() else {
            return Ok(Vec::new());
        };

        let n = self.synced_concepts;
        let q_norm = l2_normalize(query_vec);
        let q_t = Tensor::<2>::from_data(TensorData::new(q_norm, [1, self.dim]), &self.device);
        let scores_t = mat
            .clone()
            .slice([0..n, 0..self.dim])
            .matmul(q_t.transpose());
        let k = top_k.min(n);
        let (vals_t, idxs_t) = scores_t.reshape([n]).topk_with_indices(k, 0);
        let vals = vals_t
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let idxs = idxs_t
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<i64>()
            .try_to_vec::<i64>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut out: Vec<(ConceptId, f32)> = Vec::with_capacity(k);
        for (&sim, &row_i) in vals.iter().zip(idxs.iter()) {
            if !sim.is_finite() || sim < min_sim || row_i < 0 {
                continue;
            }
            if let Some(&cid) = self.row_to_concept.get(row_i as usize) {
                out.push((cid, sim));
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(out)
    }

    /// Computes exact GPU cosine Top-`k` prototype matches restricted cleanly to `modality`
    /// (decoupled from WordNet/text taxonomic embeddings while resolving canonical `ConceptId`s).
    pub fn search_modality_topk(
        &self,
        modality: &ModalityId,
        query_vec: &[f32],
        top_k: usize,
        min_sim: f32,
    ) -> Result<Vec<(ConceptId, f32)>, WorkspaceError> {
        if top_k == 0
            || self.dim == 0
            || query_vec.len() != self.dim
            || l2_norm(query_vec) <= 1e-4
        {
            return Ok(Vec::new());
        }
        let Some(table) = self.modality_tables.get(modality) else {
            return Ok(Vec::new());
        };
        if table.count == 0 {
            return Ok(Vec::new());
        }
        let n = table.count;
        let q_norm = l2_normalize(query_vec);
        let q_t = Tensor::<2>::from_data(TensorData::new(q_norm, [1, self.dim]), &self.device);
        let scores_t = table
            .matrix
            .clone()
            .slice([0..n, 0..self.dim])
            .matmul(q_t.transpose());
        let k = top_k.min(n);
        let (vals_t, idxs_t) = scores_t.reshape([n]).topk_with_indices(k, 0);
        let vals = vals_t
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let idxs = idxs_t
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .convert::<i64>()
            .try_to_vec::<i64>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut out: Vec<(ConceptId, f32)> = Vec::with_capacity(k);
        for (&sim, &row_i) in vals.iter().zip(idxs.iter()) {
            if !sim.is_finite() || sim < min_sim || row_i < 0 {
                continue;
            }
            if let Some(&cid) = table.row_to_concept.get(row_i as usize) {
                out.push((cid, sim));
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(out)
    }

    /// Computes batched GPU cosine Top-`k` semantic matches across multiple query vectors
    /// in a single `[Q, dim] x [dim, N]` GEMM.
    pub fn search_semantic_batch_topk(
        &self,
        queries: &[Vec<f32>],
        top_k: usize,
        min_sim: f32,
    ) -> Result<Vec<Vec<(ConceptId, f32)>>, WorkspaceError> {
        if queries.is_empty() || top_k == 0 || self.synced_concepts == 0 || self.dim == 0 {
            return Ok(vec![Vec::new(); queries.len()]);
        }
        let Some(mat) = self.concept_matrix.as_ref() else {
            return Ok(vec![Vec::new(); queries.len()]);
        };

        let q_len = queries.len();
        let n = self.synced_concepts;
        let mut flat_q = Vec::with_capacity(q_len * self.dim);
        for q in queries {
            if q.len() == self.dim && l2_norm(q) > 1e-4 {
                flat_q.extend_from_slice(&l2_normalize(q));
            } else {
                flat_q.extend(std::iter::repeat_n(0.0f32, self.dim));
            }
        }

        let q_batch = Tensor::<2>::from_data(TensorData::new(flat_q, [q_len, self.dim]), &self.device);
        let logits_t = q_batch.matmul(mat.clone().slice([0..n, 0..self.dim]).transpose());
        let scores = logits_t
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut results = Vec::with_capacity(q_len);
        for row_scores in scores.chunks_exact(n) {
            results.push(select_top_k(row_scores, &self.row_to_concept, top_k, min_sim));
        }
        Ok(results)
    }

    /// Computes Modern Hopfield episodic retrieval `normalize(softmax(beta * q E^T) E)` in VRAM.
    pub fn hopfield_retrieve(
        &self,
        query_vec: &[f32],
        beta: f32,
    ) -> Result<Vec<f32>, WorkspaceError> {
        self.hopfield_retrieve_recency_weighted(query_vec, beta, 0, 0.0)
    }

    /// Computes recency-weighted Modern Hopfield episodic retrieval in VRAM, adding log-recency
    /// decay bias `-dt / tau_secs` (clamped to `[-6.0, 0.0]`) to timestamped episode logits.
    pub fn hopfield_retrieve_recency_weighted(
        &self,
        query_vec: &[f32],
        beta: f32,
        now_unix_secs: u64,
        tau_secs: f32,
    ) -> Result<Vec<f32>, WorkspaceError> {
        if self.episode_count == 0
            || self.dim == 0
            || query_vec.len() != self.dim
            || l2_norm(query_vec) <= 1e-4
        {
            return Ok(vec![0.0; self.dim]);
        }
        let Some(mat) = self.episode_matrix.as_ref() else {
            return Ok(vec![0.0; self.dim]);
        };

        let active_eps = mat.clone().slice([0..self.episode_count, 0..self.dim]);
        let q_norm = l2_normalize(query_vec);
        let q_t = Tensor::<2>::from_data(TensorData::new(q_norm, [1, self.dim]), &self.device);
        let mut logits = q_t.matmul(active_eps.clone().transpose()).mul_scalar(beta);
        let has_timestamps = now_unix_secs > 0
            && tau_secs.is_finite()
            && tau_secs > 1e-3
            && self
                .episode_timestamps
                .get(..self.episode_count)
                .is_some_and(|s| s.iter().any(|&ts| ts > 0));
        if has_timestamps {
            let mut bias = Vec::with_capacity(self.episode_count);
            for &ts in &self.episode_timestamps[..self.episode_count] {
                if ts > 0 && now_unix_secs > ts {
                    let dt = (now_unix_secs - ts) as f32;
                    bias.push((-dt / tau_secs).clamp(-6.0, 0.0));
                } else {
                    bias.push(0.0);
                }
            }
            let bias_t =
                Tensor::<2>::from_data(TensorData::new(bias, [1, self.episode_count]), &self.device);
            logits = logits + bias_t;
        }
        let weights = activation::softmax(logits, 1);
        let retrieved = weights.matmul(active_eps);

        let raw = retrieved
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        Ok(l2_normalize(&raw))
    }
}

/// Fast O(N) bounded top-`k` selection skipping scores below the running cutoff.
fn select_top_k(
    scores: &[f32],
    row_to_concept: &[ConceptId],
    top_k: usize,
    min_sim: f32,
) -> Vec<(ConceptId, f32)> {
    let mut best: Vec<(ConceptId, f32)> = Vec::with_capacity(top_k);
    let mut floor = min_sim;

    for (&cid, &raw_score) in row_to_concept.iter().zip(scores.iter()) {
        if !raw_score.is_finite() || raw_score <= floor {
            continue;
        }
        let s = raw_score.clamp(-1.0, 1.0);
        if best.len() < top_k {
            best.push((cid, s));
            if best.len() == top_k {
                best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                if let Some(&(_, lowest)) = best.last() {
                    floor = lowest.max(min_sim);
                }
            }
        } else if let Some(last) = best.last_mut() {
            *last = (cid, s);
            best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if let Some(&(_, lowest)) = best.last() {
                floor = lowest.max(min_sim);
            }
        }
    }

    best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::cosine_similarity;
    use noema_memory::AssociativeMemory;

    #[test]
    fn vram_hopfield_recency_weighting_prefers_recent_episode() {
        let device = Device::flex();
        let mem = AssociativeMemory::new(32);
        let mut vram = VramMemoryIndex::new_from_memory(&mem, 16, device);

        let mut e_old = vec![0.0f32; 32];
        for v in &mut e_old[0..4] {
            *v = 0.5;
        }
        let mut e_new = vec![0.0f32; 32];
        for v in &mut e_new[8..12] {
            *v = 0.5;
        }
        vram.push_episode_with_timestamp(&e_old, 1_000);
        vram.push_episode_with_timestamp(&e_new, 10_000);

        let q_raw: Vec<f32> = e_old.iter().zip(e_new.iter()).map(|(a, b)| a + b).collect();
        let q = l2_normalize(&q_raw);

        let retrieved = vram
            .hopfield_retrieve_recency_weighted(&q, 4.0, 10_005, 1_800.0)
            .expect("recency-weighted Hopfield succeeds");
        let sim_old = cosine_similarity(&retrieved, &e_old);
        let sim_new = cosine_similarity(&retrieved, &e_new);
        assert!(
            sim_new > sim_old + 0.15,
            "expected recency-weighted Hopfield to favor newer episode: sim_new={sim_new:.4}, sim_old={sim_old:.4}"
        );
    }

    #[test]
    fn vram_per_modality_index_matches_cpu_and_syncs_updates_and_removals() {
        use noema_core::{LanguageTag, deterministic_unit_vec};
        use noema_memory::{SleepConfig, seed_english_lexicon};

        let device = Device::flex();
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();
        let vis_mod = ModalityId::vision();
        let aud_mod = ModalityId::audio();
        let base_vis_count = mem.modality_prototypes_for(&vis_mod).len();

        let beacon = mem
            .induce_anchor_noun("beacon", en, &deterministic_unit_vec(999, dim), 0)
            .unwrap();
        let v_a = deterministic_unit_vec(101, dim);
        let v_b = deterministic_unit_vec(202, dim);
        let a_a = deterministic_unit_vec(303, dim);
        let (cid_va, _, ind_va) = mem
            .match_or_induce_perceptual_concept(vis_mod.clone(), &v_a, 0.58, &[], 1)
            .unwrap();
        let (cid_vb, _, ind_vb) = mem
            .match_or_induce_perceptual_concept(vis_mod.clone(), &v_b, 0.58, &[], 2)
            .unwrap();
        let (cid_aa, _, _) = mem
            .match_or_induce_perceptual_concept(aud_mod.clone(), &a_a, 0.68, &[], 3)
            .unwrap();
        assert!(ind_va && ind_vb);

        let mut vram = VramMemoryIndex::new_from_memory(&mem, 16, device);
        assert!(vram.has_modality_table(&vis_mod));
        assert!(vram.has_modality_table(&aud_mod));
        assert_eq!(vram.modality_prototype_count(&vis_mod), base_vis_count + 2);
        assert_eq!(vram.modality_prototype_count(&aud_mod), 1);

        let gpu_hits = vram.search_modality_topk(&vis_mod, &v_b, 4, -1.0).unwrap();
        let cpu_hits = mem.match_modality_prototype(&vis_mod, &v_b, -1.0);
        assert_eq!(gpu_hits.len(), 4.min(cpu_hits.len()));
        assert_eq!(gpu_hits[0].0, cid_vb);
        for (g, c) in gpu_hits.iter().zip(cpu_hits.iter()) {
            assert_eq!(g.0, c.0);
            assert!((g.1 - c.1).abs() < 1e-4, "gpu={} cpu={}", g.1, c.1);
        }

        // In-place update reflects immediately after sync_modality_prototypes.
        let v_b_new = deterministic_unit_vec(404, dim);
        mem.set_modality_prototype(cid_vb, vis_mod.clone(), v_b_new.clone())
            .unwrap();
        vram.sync_modality_prototypes(&mut mem);
        let after_update = vram.search_modality_topk(&vis_mod, &v_b_new, 2, 0.5).unwrap();
        assert_eq!(after_update.first().map(|h| h.0), Some(cid_vb));
        assert!(after_update[0].1 > 0.99);

        // Sleep unification removes absorbed row cleanly and resolves canonical ConceptId.
        assert!(mem.record_explicit_identity(beacon, cid_va, 4));
        mem.unify_concepts_in_sleep(&SleepConfig::default());
        vram.sync_modality_prototypes(&mut mem);
        let after_merge = vram.search_modality_topk(&vis_mod, &v_a, 2, 0.5).unwrap();
        assert_eq!(after_merge.first().map(|h| h.0), Some(beacon));
        assert_eq!(vram.modality_prototype_count(&vis_mod), base_vis_count + 2);
        assert_eq!(vram.indexed_modalities(), vec![aud_mod, vis_mod]);
        assert!(
            vram.search_modality_topk(&ModalityId::audio(), &a_a, 1, 0.5)
                .unwrap()
                .first()
                .map(|h| h.0)
                == Some(cid_aa)
        );
    }

    #[test]
    fn vram_per_modality_search_avoids_text_hub_interference() {
        use noema_core::{LanguageTag, PartOfSpeech, SemanticCategory, blend_unit_vecs, deterministic_unit_vec};
        use noema_memory::seed_english_lexicon;

        let device = Device::flex();
        let dim = 32;
        let mut mem = seed_english_lexicon(dim);
        let en = LanguageTag::en();
        let vis_mod = ModalityId::vision();

        let v_target = deterministic_unit_vec(777, dim);
        // 200 text-only distractors sitting extremely close (cos ~ 0.99) to v_target.
        for i in 0..200u64 {
            let jitter = deterministic_unit_vec(10_000 + i, dim);
            let close_emb = blend_unit_vecs(&[(&v_target, 0.96), (&jitter, 0.04)], dim);
            let label = format!("text_hub_{i}");
            let _ = mem.induce_anchor_noun(&label, en.clone(), &close_emb, 1).unwrap();
        }

        // Concept grounded in vision whose text/semantic centroid differs, but vision prototype matches v_target.
        let text_cent = deterministic_unit_vec(888, dim);
        let c_vis = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                None,
                text_cent,
                Some(v_target.clone()),
                2,
            )
            .unwrap();

        let vram = VramMemoryIndex::new_from_memory(&mem, 16, device);
        // Whole-concept semantic index is flooded by the 200 text hubs (c_vis excluded!).
        let sem_hits = vram.search_semantic_topk(&v_target, 5, 0.5).unwrap();
        assert!(!sem_hits.iter().any(|&(cid, _)| cid == c_vis));

        // Dedicated per-modality VRAM table resolves c_vis cleanly at rank 1 with sim > 0.999.
        let mod_hits = vram.search_modality_topk(&vis_mod, &v_target, 1, 0.5).unwrap();
        assert_eq!(mod_hits.len(), 1);
        assert_eq!(mod_hits[0].0, c_vis);
        assert!(mod_hits[0].1 > 0.999, "got sim={}", mod_hits[0].1);
    }
}
