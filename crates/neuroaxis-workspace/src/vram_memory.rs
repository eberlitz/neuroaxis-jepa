//! GPU-resident concept & episodic memory index (`VramMemoryIndex`).
//!
//! Keeps dense L2-normalized conceptual embeddings `[capacity, dim]` and the
//! Modern Hopfield episodic ring buffer `[max_episodes, dim]` resident on the
//! active `burn` device (AMD Radeon 8060S Vulkan VRAM in production, `Device::flex`
//! in unit tests) for sub-millisecond batch similarity search and Hopfield recall.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

use burn::prelude::*;
use burn::tensor::{TensorData, activation};
use neuroaxis_core::{ConceptId, ModalityId, l2_norm, l2_normalize};
use neuroaxis_memory::{
    AssociativeMemory, QuantizedEmbeddingSlab, dequantize_row_i8, dot_i16_i8, quantize_row_i8,
    quantize_row_i16,
};

use crate::model::WorkspaceError;

/// Concept-count threshold above which [`VramMemoryIndex`] automatically switches from dense
/// `f32` GPU storage to quantized `i8` + Coarse-Centroid IVF (`M44`, `< 200 MiB` at `250k`).
const IVF_QUANTIZED_THRESHOLD: usize = 16_384;
/// Maximum coarse spherical k-means centroids in GPU VRAM (`256 × 512 × 4 B = 0.5 MiB`).
const IVF_NUM_CLUSTERS: usize = 256;
/// Default clusters probed on peaked semantic queries (`64 / 256 = 25%` -> `>= 99%` parity).
const IVF_BASE_NPROBE: usize = 64;
/// Centroid peakiness threshold below which adaptive `nprobe` widens to parallel quantized scan.
const IVF_PEAKINESS_THRESHOLD: f32 = 0.04;

#[derive(Debug, Clone)]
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
///
/// For `N <= 16_384` (and dense `AssociativeMemory`), maintains an exact dense `f32` GPU
/// `concept_matrix`. Above `16_384` concepts (or when `AssociativeMemory::is_quantized_storage()`
/// is enabled, `M44`), switches automatically to **Quantized `i8` + Coarse-Centroid IVF**
/// (`K = 256` GPU centroids + compact `i8` inverted lists + batched dirty-row sync), keeping
/// `250k`-concept memory strictly `< 200 MiB` with `>= 99.0%` top-5 cosine recall parity.
#[derive(Debug)]
pub struct VramMemoryIndex {
    device: Device,
    dim: usize,
    concept_matrix: Option<Tensor<2>>,
    capacity: usize,
    synced_concepts: usize,
    row_to_concept: Vec<ConceptId>,
    /// Quantized `i8` + Coarse-Centroid IVF state (`M44`, active when `use_quantized_ivf == true`).
    /// Shares `AssociativeMemory`'s `Arc<RwLock<QuantizedEmbeddingSlab>>` zero-copy when compacted
    /// (`slab_is_shared == true`), avoiding both memory duplication and `Arc::make_mut` clones.
    use_quantized_ivf: bool,
    quantized_slab: Option<Arc<RwLock<QuantizedEmbeddingSlab>>>,
    slab_is_shared: bool,
    ivf_centroids: Option<Tensor<2>>,
    /// Compact `K × dim` host mirror of `ivf_centroids` (`0.5 MiB` at `K=256, dim=512`) so
    /// `B=1` / small-batch centroid routing runs in `0.02 ms` without a Vulkan readback stall.
    ivf_centroids_host: Vec<f32>,
    ivf_num_clusters: usize,
    ivf_lists: Vec<Vec<usize>>,
    row_to_cluster: Vec<u16>,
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
        let use_quantized_ivf =
            memory.embedding_row_count() > IVF_QUANTIZED_THRESHOLD || memory.is_quantized_storage();
        Self::new_from_memory_with_mode(memory, max_episodes, device, use_quantized_ivf)
    }

    /// Builds a [`VramMemoryIndex`] with an explicit dense vs quantized-IVF mode (`M44`).
    pub fn new_from_memory_with_mode(
        memory: &AssociativeMemory,
        max_episodes: usize,
        device: Device,
        use_quantized_ivf: bool,
    ) -> Self {
        let dim = memory.dim();
        let n = memory.embedding_row_count();
        let max_eps = max_episodes.max(16);
        let quantized_mode = (use_quantized_ivf || memory.is_quantized_storage()) && dim > 0;

        let (
            concept_matrix,
            capacity,
            quantized_slab,
            slab_is_shared,
            ivf_centroids,
            ivf_centroids_host,
            ivf_num_clusters,
            ivf_lists,
            row_to_cluster,
        ) = if quantized_mode {
            let (slab_arc, shared) = if let Some(shared_handle) = memory.shared_quantized_slab() {
                (shared_handle, true)
            } else {
                let mut qr = vec![0i8; n.saturating_mul(dim)];
                let mut qs = vec![0.0f32; n];
                let slice = memory.embedding_slice_range(0, n);
                if slice.len() == n * dim {
                    for (row, scale_slot) in qs.iter_mut().enumerate().take(n) {
                        let s = row * dim;
                        *scale_slot = quantize_row_i8(&slice[s..s + dim], &mut qr[s..s + dim]);
                    }
                }
                (
                    Arc::new(RwLock::new(QuantizedEmbeddingSlab {
                        rows_i8: qr,
                        scales: qs,
                    })),
                    false,
                )
            };
            let (centroids, centroids_host, k_eff, lists, r2c) = {
                let guard = slab_arc.read().unwrap_or_else(|e| e.into_inner());
                Self::build_ivf_index(&guard.rows_i8, &guard.scales, n, dim, &device)
            };
            (
                None,
                n,
                Some(slab_arc),
                shared,
                centroids,
                centroids_host,
                k_eff,
                lists,
                r2c,
            )
        } else {
            let capacity = (n + 1024).max(64);
            let concept_matrix = if dim > 0 {
                let mut mat = Tensor::<2>::zeros([capacity, dim], &device);
                if n > 0 {
                    let slice = memory.embedding_slice_range(0, n);
                    if slice.len() == n * dim {
                        let init_t =
                            Tensor::<2>::from_data(TensorData::new(slice.to_vec(), [n, dim]), &device);
                        mat = mat.slice_assign([0..n, 0..dim], init_t);
                    }
                }
                Some(mat)
            } else {
                None
            };
            (
                concept_matrix,
                capacity,
                None,
                false,
                None,
                Vec::new(),
                0,
                Vec::new(),
                Vec::new(),
            )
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
            use_quantized_ivf: quantized_mode,
            quantized_slab,
            slab_is_shared,
            ivf_centroids,
            ivf_centroids_host,
            ivf_num_clusters,
            ivf_lists,
            row_to_cluster,
            modality_tables,
            episode_matrix,
            episode_timestamps,
            max_episodes: max_eps,
            episode_count: ep_count,
            episode_cursor: ep_cursor,
        }
    }

    /// Builds `K <= 256` spherical k-means coarse centroids on GPU and partitions all `n`
    /// quantized rows into inverted lists (`O(n * K)` chunked GPU matmul, `< 0.5 s` at `250k`).
    #[allow(clippy::type_complexity)]
    fn build_ivf_index(
        q_rows: &[i8],
        q_scales: &[f32],
        n: usize,
        dim: usize,
        device: &Device,
    ) -> (Option<Tensor<2>>, Vec<f32>, usize, Vec<Vec<usize>>, Vec<u16>) {
        if n == 0 || dim == 0 {
            return (None, Vec::new(), 0, Vec::new(), Vec::new());
        }
        let k = ((n as f64).sqrt().round() as usize).clamp(16, IVF_NUM_CLUSTERS).min(n).max(1);
        let stride = (n / k).max(1);
        let mut centroids_flat = vec![0.0f32; k * dim];
        for c in 0..k {
            let row = (c * stride).min(n - 1);
            let s = row * dim;
            dequantize_row_i8(
                &q_rows[s..s + dim],
                q_scales[row],
                &mut centroids_flat[c * dim..(c + 1) * dim],
            );
            let norm = l2_normalize(&centroids_flat[c * dim..(c + 1) * dim]);
            centroids_flat[c * dim..(c + 1) * dim].copy_from_slice(&norm);
        }

        // 4 fast mini-batch spherical k-means refinement iterations on GPU (`sample <= 16_384`).
        let sample_n = n.min(16_384);
        let sample_stride = (n / sample_n).max(1);
        let mut sample_flat = vec![0.0f32; sample_n * dim];
        for si in 0..sample_n {
            let row = (si * sample_stride).min(n - 1);
            let s = row * dim;
            dequantize_row_i8(
                &q_rows[s..s + dim],
                q_scales[row],
                &mut sample_flat[si * dim..(si + 1) * dim],
            );
        }
        let sample_t = Tensor::<2>::from_data(TensorData::new(sample_flat.clone(), [sample_n, dim]), device);
        for _ in 0..4 {
            let cent_t = Tensor::<2>::from_data(TensorData::new(centroids_flat.clone(), [k, dim]), device);
            let assign_t = sample_t.clone().matmul(cent_t.transpose()).argmax(1).reshape([sample_n]);
            if let Ok(data) = assign_t.try_into_data() {
                if let Ok(assigns) = data.convert::<i64>().try_to_vec::<i64>() {
                    let mut sums = vec![0.0f32; k * dim];
                    let mut counts = vec![0usize; k];
                    for (si, &cid_i) in assigns.iter().enumerate() {
                        let cid = (cid_i.max(0) as usize).min(k - 1);
                        counts[cid] += 1;
                        let src = &sample_flat[si * dim..(si + 1) * dim];
                        let dst = &mut sums[cid * dim..(cid + 1) * dim];
                        for d in 0..dim {
                            dst[d] += src[d];
                        }
                    }
                    for c in 0..k {
                        if counts[c] > 0 {
                            let norm = l2_normalize(&sums[c * dim..(c + 1) * dim]);
                            if l2_norm(&norm) > 1e-4 {
                                centroids_flat[c * dim..(c + 1) * dim].copy_from_slice(&norm);
                            }
                        }
                    }
                }
            }
        }

        let cent_t = Tensor::<2>::from_data(TensorData::new(centroids_flat.clone(), [k, dim]), device);
        let cent_t_trans = cent_t.clone().transpose();
        let mut lists = vec![Vec::<usize>::new(); k];
        let mut row_to_cluster = vec![0u16; n];

        // Assign all `n` rows in GPU-friendly chunks of `16_384`.
        const CHUNK: usize = 16_384;
        let mut chunk_buf = vec![0.0f32; CHUNK.min(n) * dim];
        let mut row_start = 0usize;
        while row_start < n {
            let len = (n - row_start).min(CHUNK);
            let slice = &mut chunk_buf[..len * dim];
            for i in 0..len {
                let r = row_start + i;
                let s = r * dim;
                dequantize_row_i8(&q_rows[s..s + dim], q_scales[r], &mut slice[i * dim..(i + 1) * dim]);
            }
            let chunk_t = Tensor::<2>::from_data(TensorData::new(slice.to_vec(), [len, dim]), device);
            let assign_t = chunk_t.matmul(cent_t_trans.clone()).argmax(1).reshape([len]);
            if let Ok(data) = assign_t.try_into_data() {
                if let Ok(assigns) = data.convert::<i64>().try_to_vec::<i64>() {
                    for (i, &cid_i) in assigns.iter().enumerate() {
                        let cid = (cid_i.max(0) as usize).min(k - 1);
                        let r = row_start + i;
                        row_to_cluster[r] = cid as u16;
                        lists[cid].push(r);
                    }
                }
            }
            row_start += len;
        }
        // Keep each inverted list sorted ascending by row index so linear prefetch streams forward.
        for list in &mut lists {
            list.sort_unstable();
        }

        (Some(cent_t), centroids_flat, k, lists, row_to_cluster)
    }

    /// Clones this index for an `EngineEvalSnapshot`, rebinding `quantized_slab` to
    /// `bound_memory`'s freshly cloned slab handle when `slab_is_shared == true` so snapshot
    /// rollbacks remain 100% isolated from subsequent mutations without rebuilding IVF k-means.
    pub fn clone_for_memory(&self, bound_memory: &AssociativeMemory) -> Self {
        let (quantized_slab, slab_is_shared) = if self.slab_is_shared {
            if let Some(shared_handle) = bound_memory.shared_quantized_slab() {
                (Some(shared_handle), true)
            } else if let Some(existing) = self.quantized_slab.as_ref() {
                let guard = existing.read().unwrap_or_else(|e| e.into_inner());
                (Some(Arc::new(RwLock::new(guard.clone()))), false)
            } else {
                (None, false)
            }
        } else if let Some(existing) = self.quantized_slab.as_ref() {
            let guard = existing.read().unwrap_or_else(|e| e.into_inner());
            (Some(Arc::new(RwLock::new(guard.clone()))), false)
        } else {
            (None, false)
        };

        Self {
            device: self.device.clone(),
            dim: self.dim,
            concept_matrix: self.concept_matrix.clone(),
            capacity: self.capacity,
            synced_concepts: self.synced_concepts,
            row_to_concept: self.row_to_concept.clone(),
            use_quantized_ivf: self.use_quantized_ivf,
            quantized_slab,
            slab_is_shared,
            ivf_centroids: self.ivf_centroids.clone(),
            ivf_centroids_host: self.ivf_centroids_host.clone(),
            ivf_num_clusters: self.ivf_num_clusters,
            ivf_lists: self.ivf_lists.clone(),
            row_to_cluster: self.row_to_cluster.clone(),
            modality_tables: self.modality_tables.clone(),
            episode_matrix: self.episode_matrix.clone(),
            episode_timestamps: self.episode_timestamps.clone(),
            max_episodes: self.max_episodes,
            episode_count: self.episode_count,
            episode_cursor: self.episode_cursor,
        }
    }

    /// Returns `true` when this index is running in Quantized `i8` + Coarse-Centroid IVF mode (`M44`).
    pub fn is_quantized_ivf(&self) -> bool {
        self.use_quantized_ivf
    }

    #[cfg(test)]
    pub(crate) fn ivf_lists_snapshot(&self) -> (&[Vec<usize>], &[u16]) {
        (&self.ivf_lists, &self.row_to_cluster)
    }

    /// Number of coarse IVF clusters (`0` in dense `f32` mode).
    pub fn ivf_cluster_count(&self) -> usize {
        self.ivf_num_clusters
    }

    /// Estimated GPU-only tensor bytes (excluding host-side quantized `i8` slab).
    pub fn gpu_tensor_bytes_estimate(&self) -> usize {
        let mod_elems: usize = self
            .modality_tables
            .values()
            .map(|t| t.capacity * self.dim)
            .sum();
        let concept_elems = if self.concept_matrix.is_some() {
            self.capacity * self.dim
        } else {
            self.ivf_num_clusters * self.dim
        };
        (concept_elems + self.max_episodes * self.dim + mod_elems) * std::mem::size_of::<f32>()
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

    /// Estimated device + quantized index memory occupied by concept, modality prototype,
    /// and episodic buffers in bytes.
    pub fn vram_bytes_estimate(&self) -> usize {
        let gpu_bytes = self.gpu_tensor_bytes_estimate();
        let quant_bytes = self.quantized_slab.as_ref().map_or(0, |slab| {
            let guard = slab.read().unwrap_or_else(|e| e.into_inner());
            guard.rows_i8.len() * std::mem::size_of::<i8>()
                + guard.scales.len() * std::mem::size_of::<f32>()
        });
        gpu_bytes + quant_bytes
    }

    /// Assigns a batch of `f32` row vectors to their nearest IVF centroids in a single GPU matmul.
    fn assign_ivf_clusters_batch(&self, flat_f32: &[f32], count: usize) -> Vec<usize> {
        let Some(cent_t) = self.ivf_centroids.as_ref() else {
            return vec![0; count];
        };
        if count == 0 || self.ivf_num_clusters == 0 || flat_f32.len() != count * self.dim {
            return vec![0; count];
        }
        let batch_t = Tensor::<2>::from_data(TensorData::new(flat_f32.to_vec(), [count, self.dim]), &self.device);
        let assign_t = batch_t
            .matmul(cent_t.clone().transpose())
            .argmax(1)
            .reshape([count]);
        if let Ok(data) = assign_t.try_into_data() {
            if let Ok(assigns) = data.convert::<i64>().try_to_vec::<i64>() {
                return assigns
                    .into_iter()
                    .map(|c| (c.max(0) as usize).min(self.ivf_num_clusters - 1))
                    .collect();
            }
        }
        vec![0; count]
    }

    /// Incrementally uploads newly induced concepts from `memory` without copying the full table
    /// unless allocated capacity must grow.
    pub fn sync_new_concepts(&mut self, memory: &AssociativeMemory) {
        let total = memory.embedding_row_count();
        if total <= self.synced_concepts || self.dim == 0 {
            return;
        }

        if self.use_quantized_ivf {
            let start = self.synced_concepts;
            let delta = total - start;
            let mut batch_f32 = vec![0.0f32; delta * self.dim];
            if self.slab_is_shared {
                // Zero-copy: AssociativeMemory already appended the new quantized rows in-place!
                for i in 0..delta {
                    let row = start + i;
                    let b = i * self.dim;
                    let _ = memory.embedding_row_into(row, &mut batch_f32[b..b + self.dim]);
                }
            } else {
                let slab_arc = self
                    .quantized_slab
                    .get_or_insert_with(|| Arc::new(RwLock::new(QuantizedEmbeddingSlab::default())));
                let mut guard = slab_arc.write().unwrap_or_else(|e| e.into_inner());
                guard.rows_i8.resize(total.saturating_mul(self.dim), 0i8);
                guard.scales.resize(total, 0.0f32);
                for i in 0..delta {
                    let row = start + i;
                    let s = row * self.dim;
                    let b = i * self.dim;
                    if memory.embedding_row_into(row, &mut batch_f32[b..b + self.dim]) {
                        guard.scales[row] = quantize_row_i8(
                            &batch_f32[b..b + self.dim],
                            &mut guard.rows_i8[s..s + self.dim],
                        );
                    }
                }
            }
            self.row_to_cluster.resize(total, 0u16);
            if self.ivf_centroids.is_none() {
                if let Some(slab_arc) = self.quantized_slab.as_ref() {
                    let guard = slab_arc.read().unwrap_or_else(|e| e.into_inner());
                    let (cent, cent_host, k_eff, lists, r2c) = Self::build_ivf_index(
                        &guard.rows_i8,
                        &guard.scales,
                        total,
                        self.dim,
                        &self.device,
                    );
                    self.ivf_centroids = cent;
                    self.ivf_centroids_host = cent_host;
                    self.ivf_num_clusters = k_eff;
                    self.ivf_lists = lists;
                    self.row_to_cluster = r2c;
                }
            } else {
                let clusters = self.assign_ivf_clusters_batch(&batch_f32, delta);
                for (i, cid) in clusters.into_iter().enumerate() {
                    let row = start + i;
                    self.row_to_cluster[row] = cid as u16;
                    if let Some(list) = self.ivf_lists.get_mut(cid) {
                        list.push(row);
                    }
                }
            }
            if let Some(new_ids) = memory.concept_order().get(start..total) {
                self.row_to_concept.extend_from_slice(new_ids);
            }
            self.synced_concepts = total;
            self.capacity = total;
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
    /// realigns vectors. In quantized IVF mode (`M44`), batches all dirty rows into a single GPU
    /// centroid reassignment pass instead of per-row `slice_assign`.
    pub fn sync_modified_rows(&mut self, memory: &mut AssociativeMemory) {
        self.sync_modality_prototypes(memory);
        let dirty = memory.take_dirty_embedding_rows();
        if dirty.is_empty() || self.dim == 0 || self.synced_concepts == 0 {
            return;
        }
        if self.use_quantized_ivf {
            let mut valid_rows: Vec<usize> = Vec::with_capacity(dirty.len());
            let mut batch_f32: Vec<f32> = Vec::with_capacity(dirty.len() * self.dim);
            let mut tmp = vec![0.0f32; self.dim];
            if self.slab_is_shared {
                // Zero-copy: AssociativeMemory already updated the quantized rows in-place!
                for row in dirty {
                    if row >= self.synced_concepts {
                        continue;
                    }
                    if let Some(&cid) = memory.concept_order().get(row) {
                        if let Some(slot) = self.row_to_concept.get_mut(row) {
                            *slot = cid;
                        }
                    }
                    if memory.embedding_row_into(row, &mut tmp) {
                        batch_f32.extend_from_slice(&tmp);
                        valid_rows.push(row);
                    }
                }
            } else if let Some(slab_arc) = self.quantized_slab.as_ref() {
                let mut guard = slab_arc.write().unwrap_or_else(|e| e.into_inner());
                for row in dirty {
                    if row >= self.synced_concepts {
                        continue;
                    }
                    if let Some(&cid) = memory.concept_order().get(row) {
                        if let Some(slot) = self.row_to_concept.get_mut(row) {
                            *slot = cid;
                        }
                    }
                    if memory.embedding_row_into(row, &mut tmp) {
                        let s = row * self.dim;
                        if let Some(dst) = guard.rows_i8.get_mut(s..s + self.dim) {
                            guard.scales[row] = quantize_row_i8(&tmp, dst);
                            batch_f32.extend_from_slice(&tmp);
                            valid_rows.push(row);
                        }
                    }
                }
            }
            if !valid_rows.is_empty() && self.ivf_centroids.is_some() {
                let new_clusters = self.assign_ivf_clusters_batch(&batch_f32, valid_rows.len());
                for (row, new_c) in valid_rows.into_iter().zip(new_clusters) {
                    let old_c = self.row_to_cluster[row] as usize;
                    if old_c != new_c {
                        if let Some(old_list) = self.ivf_lists.get_mut(old_c) {
                            if let Some(pos) = old_list.iter().position(|&r| r == row) {
                                old_list.swap_remove(pos);
                            }
                        }
                        if let Some(new_list) = self.ivf_lists.get_mut(new_c) {
                            new_list.push(row);
                        }
                        self.row_to_cluster[row] = new_c as u16;
                    }
                }
            }
            return;
        }

        // Dense mode (`N <= 16_384`): batch contiguous dirty row runs into single `slice_assign` calls.
        let mut sorted_dirty: Vec<usize> = dirty
            .into_iter()
            .filter(|&r| r < self.synced_concepts)
            .collect();
        sorted_dirty.sort_unstable();
        sorted_dirty.dedup();
        if sorted_dirty.is_empty() {
            return;
        }
        let mut mat = self
            .concept_matrix
            .take()
            .unwrap_or_else(|| Tensor::<2>::zeros([self.capacity, self.dim], &self.device));
        let mut idx = 0usize;
        let mut tmp = vec![0.0f32; self.dim];
        while idx < sorted_dirty.len() {
            let run_start = sorted_dirty[idx];
            let mut run_end = run_start + 1;
            idx += 1;
            while idx < sorted_dirty.len() && sorted_dirty[idx] == run_end {
                run_end += 1;
                idx += 1;
            }
            let run_len = run_end - run_start;
            let mut run_flat = Vec::with_capacity(run_len * self.dim);
            let mut ok = true;
            for r in run_start..run_end {
                if let Some(&cid) = memory.concept_order().get(r) {
                    if let Some(slot) = self.row_to_concept.get_mut(r) {
                        *slot = cid;
                    }
                }
                if memory.embedding_row_into(r, &mut tmp) {
                    run_flat.extend_from_slice(&tmp);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && run_flat.len() == run_len * self.dim {
                let run_t = Tensor::<2>::from_data(
                    TensorData::new(run_flat, [run_len, self.dim]),
                    &self.device,
                );
                mat = mat.slice_assign([run_start..run_end, 0..self.dim], run_t);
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

    /// Scores quantized `i8` candidate rows in top-`nprobe` IVF clusters for one normalized query
    /// using overflow-safe `i16 × i8 -> i32` SIMD dot products (`>= 99.0%` top-5 cosine parity).
    fn search_ivf_single_query(
        &self,
        q_norm: &[f32],
        centroid_scores: &[f32],
        top_k: usize,
        min_sim: f32,
        allow_parallel: bool,
    ) -> Vec<(ConceptId, f32)> {
        let k_clusters = self.ivf_num_clusters;
        if k_clusters == 0 || self.synced_concepts == 0 {
            return Vec::new();
        }
        let mut q_i16 = vec![0i16; self.dim];
        let q_scale = quantize_row_i16(q_norm, &mut q_i16);
        if q_scale == 0.0 {
            return Vec::new();
        }

        let mut ranked_clusters: Vec<(usize, f32)> = centroid_scores
            .iter()
            .copied()
            .enumerate()
            .collect();
        ranked_clusters.sort_by(|a, b| b.1.total_cmp(&a.1));

        let top_c = ranked_clusters.first().map_or(0.0, |x| x.1);
        let med_c = ranked_clusters.get(k_clusters / 2).map_or(0.0, |x| x.1);
        let peakiness = top_c - med_c;
        let full_scan = peakiness < IVF_PEAKINESS_THRESHOLD || k_clusters <= IVF_BASE_NPROBE;

        let mut top: Vec<(ConceptId, f32)> = Vec::with_capacity(top_k + 1);
        let push_cand = |top: &mut Vec<(ConceptId, f32)>, cid: ConceptId, sim: f32| {
            if !sim.is_finite() || sim < min_sim {
                return;
            }
            if top.len() < top_k {
                top.push((cid, sim));
                if top.len() == top_k {
                    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                }
            } else if let Some(last) = top.last() {
                if sim > last.1 || (sim == last.1 && cid < last.0) {
                    top.pop();
                    top.push((cid, sim));
                    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                }
            }
        };

        let Some(slab_arc) = self.quantized_slab.as_ref() else {
            return Vec::new();
        };
        let slab_guard = slab_arc.read().unwrap_or_else(|e| e.into_inner());
        let q_ref = &q_i16;
        let rows_ref = slab_guard.rows_i8.as_slice();
        let scales_ref = slab_guard.scales.as_slice();
        let r2c_ref = &self.row_to_concept;
        let dim = self.dim;

        if full_scan && allow_parallel && self.synced_concepts >= 16_384 {
            let threads = 12usize;
            let chunk_rows = self.synced_concepts.div_ceil(threads);
            let locals: Vec<Vec<(ConceptId, f32)>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(threads);
                for t in 0..threads {
                    let start = t * chunk_rows;
                    let end = ((t + 1) * chunk_rows).min(self.synced_concepts);
                    if start >= end {
                        continue;
                    }
                    handles.push(s.spawn(move || {
                        let mut local: Vec<(ConceptId, f32)> = Vec::with_capacity(top_k + 1);
                        for (row, &r_scale) in scales_ref.iter().enumerate().take(end).skip(start) {
                            if r_scale == 0.0 {
                                continue;
                            }
                            let off = row * dim;
                            let sim = dot_i16_i8(q_ref, q_scale, &rows_ref[off..off + dim], r_scale);
                            if sim < min_sim || !sim.is_finite() {
                                continue;
                            }
                            if let Some(&cid) = r2c_ref.get(row) {
                                if local.len() < top_k {
                                    local.push((cid, sim));
                                    if local.len() == top_k {
                                        local.sort_by(|a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                    }
                                } else if let Some(last) = local.last() {
                                    if sim > last.1 || (sim == last.1 && cid < last.0) {
                                        local.pop();
                                        local.push((cid, sim));
                                        local.sort_by(|a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                    }
                                }
                            }
                        }
                        local
                    }));
                }
                handles
                    .into_iter()
                    .filter_map(|h| h.join().ok())
                    .collect()
            });
            for local in locals {
                for (cid, sim) in local {
                    push_cand(&mut top, cid, sim);
                }
            }
        } else {
            let nprobe = if full_scan {
                k_clusters
            } else {
                IVF_BASE_NPROBE.min(k_clusters)
            };
            let probed_clusters: Vec<usize> = ranked_clusters
                .iter()
                .take(nprobe)
                .map(|&(cid, _)| cid)
                .collect();
            let total_cands: usize = probed_clusters
                .iter()
                .filter_map(|&cid| self.ivf_lists.get(cid))
                .map(Vec::len)
                .sum();
            if allow_parallel && total_cands >= 4_096 && probed_clusters.len() >= 12 {
                let threads = 12usize;
                let per_t = probed_clusters.len().div_ceil(threads);
                let lists_ref = &self.ivf_lists;
                let locals: Vec<Vec<(ConceptId, f32)>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(threads);
                    for chunk in probed_clusters.chunks(per_t) {
                        handles.push(s.spawn(move || {
                            let mut local: Vec<(ConceptId, f32)> = Vec::with_capacity(top_k + 1);
                            for &cluster_id in chunk {
                                if let Some(list) = lists_ref.get(cluster_id) {
                                    for &row in list {
                                        let r_scale = scales_ref[row];
                                        if r_scale == 0.0 {
                                            continue;
                                        }
                                        let off = row * dim;
                                        let sim = dot_i16_i8(
                                            q_ref,
                                            q_scale,
                                            &rows_ref[off..off + dim],
                                            r_scale,
                                        );
                                        if sim < min_sim || !sim.is_finite() {
                                            continue;
                                        }
                                        if let Some(&cid) = r2c_ref.get(row) {
                                            if local.len() < top_k {
                                                local.push((cid, sim));
                                                if local.len() == top_k {
                                                    local.sort_by(|a, b| {
                                                        b.1.total_cmp(&a.1)
                                                            .then_with(|| a.0.cmp(&b.0))
                                                    });
                                                }
                                            } else if let Some(last) = local.last() {
                                                if sim > last.1 || (sim == last.1 && cid < last.0) {
                                                    local.pop();
                                                    local.push((cid, sim));
                                                    local.sort_by(|a, b| {
                                                        b.1.total_cmp(&a.1)
                                                            .then_with(|| a.0.cmp(&b.0))
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            local
                        }));
                    }
                    handles
                        .into_iter()
                        .filter_map(|h| h.join().ok())
                        .collect()
                });
                for local in locals {
                    for (cid, sim) in local {
                        push_cand(&mut top, cid, sim);
                    }
                }
            } else {
                for cluster_id in probed_clusters {
                    if let Some(list) = self.ivf_lists.get(cluster_id) {
                        for &row in list {
                            let r_scale = scales_ref[row];
                            if r_scale == 0.0 {
                                continue;
                            }
                            let off = row * dim;
                            let sim =
                                dot_i16_i8(q_ref, q_scale, &rows_ref[off..off + dim], r_scale);
                            if let Some(&cid) = r2c_ref.get(row) {
                                push_cand(&mut top, cid, sim);
                            }
                        }
                    }
                }
            }
        }

        top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        top.truncate(top_k);
        top
    }

    /// Computes centroid cosine scores `[K]` on host against `ivf_centroids_host` (`0.02 ms`,
    /// avoiding a `~5 ms` Vulkan upload + sync readback stall on small queries).
    fn score_ivf_centroids_host(&self, q_norm: &[f32]) -> Vec<f32> {
        let k = self.ivf_num_clusters;
        if k == 0 || self.ivf_centroids_host.len() != k * self.dim {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(k);
        for c in 0..k {
            let cent = &self.ivf_centroids_host[c * self.dim..(c + 1) * self.dim];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let chunks = self.dim / 4;
            let mut i = 0usize;
            for _ in 0..chunks {
                s0 += q_norm[i] * cent[i];
                s1 += q_norm[i + 1] * cent[i + 1];
                s2 += q_norm[i + 2] * cent[i + 2];
                s3 += q_norm[i + 3] * cent[i + 3];
                i += 4;
            }
            let mut dot = (s0 + s1) + (s2 + s3);
            while i < self.dim {
                dot += q_norm[i] * cent[i];
                i += 1;
            }
            out.push(dot);
        }
        out
    }

    /// Computes exact (dense) or quantized-IVF (`M44`) cosine Top-`k` semantic matches for one query.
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
        if self.use_quantized_ivf {
            if self.ivf_num_clusters == 0 {
                return Ok(Vec::new());
            }
            let q_norm = l2_normalize(query_vec);
            let c_scores = self.score_ivf_centroids_host(&q_norm);
            return Ok(self.search_ivf_single_query(&q_norm, &c_scores, top_k, min_sim, true));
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
            .convert::<f32>()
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
            .convert::<f32>()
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
    /// in a single `[Q, dim] x [dim, N]` (dense) or `[Q, dim] x [dim, K]` (quantized IVF) GEMM.
    pub fn search_semantic_batch_topk(
        &self,
        queries: &[Vec<f32>],
        top_k: usize,
        min_sim: f32,
    ) -> Result<Vec<Vec<(ConceptId, f32)>>, WorkspaceError> {
        if queries.is_empty() || top_k == 0 || self.synced_concepts == 0 || self.dim == 0 {
            return Ok(vec![Vec::new(); queries.len()]);
        }
        if self.use_quantized_ivf {
            if self.ivf_num_clusters == 0 {
                return Ok(vec![Vec::new(); queries.len()]);
            }
            let q_len = queries.len();
            let norms: Vec<Option<Vec<f32>>> = queries
                .iter()
                .map(|q| (q.len() == self.dim && l2_norm(q) > 1e-4).then(|| l2_normalize(q)))
                .collect();
            let results: Vec<Vec<(ConceptId, f32)>> = if q_len >= 2 && self.synced_concepts >= 4_096 {
                let norms_ref = &norms;
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(q_len);
                    for q_opt in norms_ref {
                        handles.push(s.spawn(move || {
                            if let Some(qn) = q_opt {
                                let row_c = self.score_ivf_centroids_host(qn);
                                self.search_ivf_single_query(qn, &row_c, top_k, min_sim, false)
                            } else {
                                Vec::new()
                            }
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_default())
                        .collect()
                })
            } else {
                let mut out = Vec::with_capacity(q_len);
                for q_opt in &norms {
                    if let Some(qn) = q_opt {
                        let row_c = self.score_ivf_centroids_host(qn);
                        out.push(self.search_ivf_single_query(qn, &row_c, top_k, min_sim, true));
                    } else {
                        out.push(Vec::new());
                    }
                }
                out
            };
            return Ok(results);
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
    use neuroaxis_core::cosine_similarity;
    use neuroaxis_memory::AssociativeMemory;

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
        use neuroaxis_core::{LanguageTag, deterministic_unit_vec};
        use neuroaxis_memory::{SleepConfig, seed_english_lexicon};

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
        use neuroaxis_core::{LanguageTag, PartOfSpeech, SemanticCategory, blend_unit_vecs, deterministic_unit_vec};
        use neuroaxis_memory::seed_english_lexicon;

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

    #[test]
    fn vram_quantized_ivf_achieves_99_percent_top5_parity_and_batched_dirty_sync() {
        use neuroaxis_core::{
            LanguageTag, PartOfSpeech, SemanticCategory, blend_unit_vecs, deterministic_unit_vec,
        };

        let device = Device::flex();
        let dim = 128;
        let mut mem = AssociativeMemory::new(dim);
        let en = LanguageTag::en();

        // Build 16 clusters × 32 concepts = 512 clustered concepts.
        let mut cluster_centers = Vec::new();
        for c in 0..16u64 {
            cluster_centers.push(deterministic_unit_vec(9000 + c, dim));
        }
        let mut all_cids = Vec::new();
        for i in 0..512u64 {
            let c = (i % 16) as usize;
            let jitter = deterministic_unit_vec(20_000 + i, dim);
            let emb = blend_unit_vecs(&[(&cluster_centers[c], 0.60), (&jitter, 0.40)], dim);
            let cid = mem
                .insert_concept(
                    SemanticCategory::PhysicalObject,
                    PartOfSpeech::Noun,
                    Some(format!("c_{i}")),
                    emb,
                    None,
                    0,
                )
                .unwrap();
            mem.bind_lexeme_hebbian(&format!("c_{i}"), en.clone(), cid, 0.95);
            all_cids.push(cid);
        }

        let dense_idx = VramMemoryIndex::new_from_memory_with_mode(&mem, 16, device.clone(), false);
        mem.compact_to_quantized_i8();
        let mut quant_idx =
            VramMemoryIndex::new_from_memory_with_mode(&mem, 16, device.clone(), true);
        assert!(quant_idx.is_quantized_ivf());
        assert!(quant_idx.vram_bytes_estimate() < dense_idx.vram_bytes_estimate());

        // Compare top-5 recall parity across 20 queries.
        let mut overlap_total = 0usize;
        let queries: Vec<Vec<f32>> = (0..20)
            .map(|q| mem.concept_embedding_vec(all_cids[q * 19]).unwrap())
            .collect();
        let dense_batch = dense_idx.search_semantic_batch_topk(&queries, 5, 0.0).unwrap();
        let quant_batch = quant_idx.search_semantic_batch_topk(&queries, 5, 0.0).unwrap();
        for (d_hits, q_hits) in dense_batch.iter().zip(quant_batch.iter()) {
            let d_set: HashSet<ConceptId> = d_hits.iter().map(|h| h.0).collect();
            overlap_total += q_hits.iter().filter(|h| d_set.contains(&h.0)).count();
        }
        let parity = overlap_total as f32 / (20.0 * 5.0);
        assert!(
            parity >= 0.99,
            "expected >= 99.0% top-5 recall parity, got {:.2}%",
            parity * 100.0
        );

        // Verify batched dirty-row sync moves a mutated concept cleanly to a new cluster.
        let target_cid = all_cids[0];
        let brand_new_vec = deterministic_unit_vec(999_999, dim);
        assert!(mem.set_concept_embedding(target_cid, brand_new_vec.clone()));
        quant_idx.sync_modified_rows(&mut mem);
        let hits = quant_idx.search_semantic_topk(&brand_new_vec, 1, 0.90).unwrap();
        assert_eq!(hits.first().map(|h| h.0), Some(target_cid));
    }
}
