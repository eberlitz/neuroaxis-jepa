//! Milestone 54: `JEPA-1` Nervous System — MOSAIC sparse paired micro-experts,
//! `ACT` action chunking + temporal ensembling, `Director` grounded goal manifold,
//! `DAgger` NMI recovery logging, `HIRO` hindsight sleep distillation, and strictly
//! read-only cache-resident CPU runtime (`<= 1.0 ms/tick` @ `50-200 Hz`, `0` GPU contention).

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use neuroaxis_core::{
    GroundedGoalCodebook, JEPA1_CHUNK_LEN, JEPA1_LATENT_DIM, JEPA1_MAX_ACTION_DIM, JEPA1_OBS_DIM,
    Jepa1ActionChunk, Jepa1Config, Jepa1EventSummary, Jepa1ExpertId, Jepa1GoalCommand,
    Jepa1Observation, Jepa1TelemetrySnapshot, Jepa1TickOutput, MotorActionKind, NmiReason,
    NmiSignal,
};
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;
use crate::system1::SafetyLayer;

const FWD_IN_DIM: usize = JEPA1_LATENT_DIM + JEPA1_MAX_ACTION_DIM; // 72
const CTRL_IN_DIM: usize = JEPA1_LATENT_DIM + JEPA1_LATENT_DIM + JEPA1_OBS_DIM; // 160
const CTRL_OUT_DIM: usize = JEPA1_CHUNK_LEN * JEPA1_MAX_ACTION_DIM; // 48

/// Deterministic, smooth, bounded, zero-allocation CPU sensorimotor encoder (`32 -> 64`).
///
/// Maps sanitized observation features into a unit-normalized `z_t in R^64` latent vector
/// combining direct linear features (`0..32`) with pairwise smooth nonlinear interactions (`32..64`).
pub fn encode_obs_to_latent(obs: &Jepa1Observation) -> [f32; JEPA1_LATENT_DIM] {
    let x = obs.sanitized_features();
    encode_features_to_latent(&x)
}

/// Zero-allocation encoder from a raw sanitized `[f32; JEPA1_OBS_DIM]` array to unit-norm `R^64`.
pub fn encode_features_to_latent(x: &[f32; JEPA1_OBS_DIM]) -> [f32; JEPA1_LATENT_DIM] {
    let mut z = [0.0f32; JEPA1_LATENT_DIM];
    for i in 0..JEPA1_OBS_DIM {
        let v = if x[i].is_finite() {
            x[i].clamp(-2.0, 2.0)
        } else {
            0.0
        };
        z[i] = v.tanh();
    }
    for i in 0..JEPA1_OBS_DIM {
        let a = z[i];
        let b = z[(i + 5) % JEPA1_OBS_DIM];
        let c = z[(i + 13) % JEPA1_OBS_DIM];
        z[JEPA1_OBS_DIM + i] = (0.65 * a * b + 0.35 * (a - c)).tanh();
    }
    l2_normalize_64(z)
}

#[inline]
fn l2_normalize_64(mut v: [f32; JEPA1_LATENT_DIM]) -> [f32; JEPA1_LATENT_DIM] {
    let mut sq = 0.0f32;
    for &x in &v {
        sq += x * x;
    }
    let norm = sq.sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for x in &mut v {
            *x *= inv;
        }
    } else {
        v.fill(0.0);
        v[0] = 1.0;
    }
    v
}

#[inline]
fn l2_dist_sq_64(a: &[f32; JEPA1_LATENT_DIM], b: &[f32; JEPA1_LATENT_DIM]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..JEPA1_LATENT_DIM {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

#[inline]
fn cosine_slice_64(a: &[f32; JEPA1_LATENT_DIM], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (i, &av) in a.iter().enumerate() {
        let bv = b.get(i).copied().unwrap_or(0.0);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-8 { dot / denom } else { 0.0 }
}

#[inline]
fn dot_row(row: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&w, &xi) in row.iter().zip(x.iter()) {
        acc += w * xi;
    }
    acc
}

/// Reusable zero-allocation scratchpad for hot-path `JEPA-1` CPU inference.
#[derive(Debug, Clone)]
pub struct Jepa1Scratch {
    pub hidden_dim: usize,
    pub fwd_in: [f32; FWD_IN_DIM],
    pub ctrl_in: [f32; CTRL_IN_DIM],
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    pub pred_z: [f32; JEPA1_LATENT_DIM],
}

impl Jepa1Scratch {
    pub fn new(hidden_dim: usize) -> Self {
        let h = hidden_dim.max(8);
        Self {
            hidden_dim: h,
            fwd_in: [0.0; FWD_IN_DIM],
            ctrl_in: [0.0; CTRL_IN_DIM],
            h1: vec![0.0; h],
            h2: vec![0.0; h],
            pred_z: [0.0; JEPA1_LATENT_DIM],
        }
    }

    pub fn ensure_hidden(&mut self, hidden_dim: usize) {
        if self.h1.len() < hidden_dim {
            self.h1.resize(hidden_dim, 0.0);
            self.h2.resize(hidden_dim, 0.0);
            self.hidden_dim = hidden_dim;
        }
    }
}

/// Row-major 2-hidden-layer MLP (`in_dim -> hidden -> hidden -> out_dim`) with `tanh` activations.
///
/// Structurally read-only when exposed via `&self`: weights are only modified inside
/// [`Jepa1SleepCompiler`] during offline sleep consolidation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuMlp3 {
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    /// `[hidden_dim, in_dim]` row-major
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    /// `[hidden_dim, hidden_dim]` row-major
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    /// `[out_dim, hidden_dim]` row-major
    pub w3: Vec<f32>,
    pub b3: Vec<f32>,
}

impl CpuMlp3 {
    pub fn new_seeded(in_dim: usize, hidden_dim: usize, out_dim: usize, seed: u64) -> Self {
        let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_u = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = ((rng >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
            bits * 2.0 - 1.0
        };
        let s1 = (1.0 / (in_dim.max(1) as f32)).sqrt() * 0.5;
        let s2 = (1.0 / (hidden_dim.max(1) as f32)).sqrt() * 0.5;
        let s3 = (1.0 / (hidden_dim.max(1) as f32)).sqrt() * 0.25;

        let w1 = (0..hidden_dim * in_dim).map(|_| next_u() * s1).collect();
        let b1 = vec![0.0; hidden_dim];
        let w2 = (0..hidden_dim * hidden_dim).map(|_| next_u() * s2).collect();
        let b2 = vec![0.0; hidden_dim];
        let w3 = (0..out_dim * hidden_dim).map(|_| next_u() * s3).collect();
        let b3 = vec![0.0; out_dim];

        Self {
            in_dim,
            hidden_dim,
            out_dim,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        }
    }

    pub fn param_count(&self) -> usize {
        self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
            + self.w3.len()
            + self.b3.len()
    }

    /// Zero-allocation forward pass into `out` using pre-allocated `h1`/`h2` scratch slices.
    pub fn forward_into(&self, x: &[f32], h1: &mut [f32], h2: &mut [f32], out: &mut [f32]) {
        let hd = self.hidden_dim;
        let id = self.in_dim;
        let od = self.out_dim.min(out.len());

        for (j, h1j) in h1.iter_mut().enumerate().take(hd) {
            let row_start = j * id;
            let row_end = (row_start + id).min(self.w1.len());
            let b = self.b1.get(j).copied().unwrap_or(0.0);
            let acc = b + dot_row(&self.w1[row_start..row_end], x);
            *h1j = acc.tanh();
        }

        let h1_slice = &h1[..hd];
        for (j, h2j) in h2.iter_mut().enumerate().take(hd) {
            let row_start = j * hd;
            let row_end = (row_start + hd).min(self.w2.len());
            let b = self.b2.get(j).copied().unwrap_or(0.0);
            let acc = b + dot_row(&self.w2[row_start..row_end], h1_slice);
            *h2j = acc.tanh();
        }

        let h2_slice = &h2[..hd];
        for (o, out_o) in out.iter_mut().enumerate().take(od) {
            let row_start = o * hd;
            let row_end = (row_start + hd).min(self.w3.len());
            let b = self.b3.get(o).copied().unwrap_or(0.0);
            *out_o = b + dot_row(&self.w3[row_start..row_end], h2_slice);
        }
    }

    fn mix_checksum(&self, mut h: u64) -> u64 {
        let mut feed = |slice: &[f32]| {
            for &v in slice {
                h ^= v.to_bits() as u64;
                h = h.wrapping_mul(1099511628211);
            }
        };
        feed(&self.w1);
        feed(&self.b1);
        feed(&self.w2);
        feed(&self.b2);
        feed(&self.w3);
        feed(&self.b3);
        h
    }
}

/// One MOSAIC paired `(ForwardPredictor, ActionChunkController)` micro-expert (`R-083`, `R-087`).
///
/// Structurally read-only when awake: exposes only `&self` inference, sizing, and checksum methods.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MosaicMicroExpert {
    pub id: Jepa1ExpertId,
    pub hidden_dim: usize,
    pub action_dim: usize,
    pub chunk_horizon: usize,
    pub forward_predictor: CpuMlp3,
    pub action_controller: CpuMlp3,
    pub prototype_z: Vec<f32>,
    pub prototype_goal: Vec<f32>,
    pub compiled_epoch: u64,
    pub demo_count: usize,
    pub val_fwd_mse: f32,
    pub val_act_mse: f32,
}

impl MosaicMicroExpert {
    /// Total parameter count across both paired networks (`~427K` at `hidden_dim = 384`).
    pub fn param_count(&self) -> usize {
        self.forward_predictor.param_count() + self.action_controller.param_count()
    }

    /// Deterministic FNV-1a checksum over all weights for awake immutability auditing.
    pub fn weights_checksum(&self) -> u64 {
        let mut h: u64 = 14695981039346656037;
        for b in self.id.as_str().as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(1099511628211);
        }
        h = self.forward_predictor.mix_checksum(h);
        h = self.action_controller.mix_checksum(h);
        h
    }

    /// Predicts the next sensorimotor latent `z_{t+1}` from `(z_t, a_t)` with zero heap alloc.
    pub fn predict_next_latent(
        &self,
        z_t: &[f32; JEPA1_LATENT_DIM],
        action: &[f32; JEPA1_MAX_ACTION_DIM],
        scratch: &mut Jepa1Scratch,
    ) -> [f32; JEPA1_LATENT_DIM] {
        scratch.ensure_hidden(self.hidden_dim);
        scratch.fwd_in[..JEPA1_LATENT_DIM].copy_from_slice(z_t);
        scratch.fwd_in[JEPA1_LATENT_DIM..].copy_from_slice(action);

        let mut delta = [0.0f32; JEPA1_LATENT_DIM];
        self.forward_predictor.forward_into(
            &scratch.fwd_in,
            &mut scratch.h1,
            &mut scratch.h2,
            &mut delta,
        );
        let mut next = [0.0f32; JEPA1_LATENT_DIM];
        for i in 0..JEPA1_LATENT_DIM {
            let d = if delta[i].is_finite() { delta[i] } else { 0.0 };
            next[i] = z_t[i] + d.tanh();
        }
        l2_normalize_64(next)
    }

    /// Predicts a coherent `JEPA1_CHUNK_LEN` (`H = 6`) action chunk from `(z_t, goal_z, obs)`.
    pub fn predict_action_chunk(
        &self,
        z_t: &[f32; JEPA1_LATENT_DIM],
        goal_z: &[f32; JEPA1_LATENT_DIM],
        obs_features: &[f32; JEPA1_OBS_DIM],
        scratch: &mut Jepa1Scratch,
    ) -> Jepa1ActionChunk {
        scratch.ensure_hidden(self.hidden_dim);
        scratch.ctrl_in[..JEPA1_LATENT_DIM].copy_from_slice(z_t);
        scratch.ctrl_in[JEPA1_LATENT_DIM..2 * JEPA1_LATENT_DIM].copy_from_slice(goal_z);
        scratch.ctrl_in[2 * JEPA1_LATENT_DIM..].copy_from_slice(obs_features);

        let mut raw = [0.0f32; CTRL_OUT_DIM];
        self.action_controller.forward_into(
            &scratch.ctrl_in,
            &mut scratch.h1,
            &mut scratch.h2,
            &mut raw,
        );

        let mut chunk = Jepa1ActionChunk {
            horizon: self.chunk_horizon.clamp(1, JEPA1_CHUNK_LEN),
            action_dim: self.action_dim.clamp(1, JEPA1_MAX_ACTION_DIM),
            steps: [[0.0; JEPA1_MAX_ACTION_DIM]; JEPA1_CHUNK_LEN],
        };
        for h in 0..chunk.horizon {
            for a in 0..chunk.action_dim {
                let v = raw[h * JEPA1_MAX_ACTION_DIM + a];
                chunk.steps[h][a] = if v.is_finite() {
                    v.tanh().clamp(-1.0, 1.0)
                } else {
                    0.0
                };
            }
        }
        chunk
    }

    /// Prior context affinity score based on prototype `(z_t, goal_z)` alignment.
    pub fn prior_affinity(
        &self,
        z_t: &[f32; JEPA1_LATENT_DIM],
        goal_z: &[f32; JEPA1_LATENT_DIM],
        preferred: Option<&Jepa1ExpertId>,
    ) -> f32 {
        let z_cos = cosine_slice_64(z_t, &self.prototype_z);
        let g_cos = cosine_slice_64(goal_z, &self.prototype_goal);
        let sim = (0.55 * g_cos + 0.45 * z_cos).clamp(-1.0, 1.0);
        let base = (sim * 3.5).exp();
        if preferred == Some(&self.id) {
            base * 2.0
        } else {
            base
        }
    }
}

/// Immutable bank of MOSAIC paired micro-experts + grounded goal codebook (`Director`, `R-084`).
///
/// Swapped atomically via `Arc<MosaicExpertBank>` only during offline sleep consolidation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MosaicExpertBank {
    pub config: Jepa1Config,
    pub experts: Vec<MosaicMicroExpert>,
    pub goal_codebook: GroundedGoalCodebook,
    pub version: u64,
}

impl Default for MosaicExpertBank {
    fn default() -> Self {
        Self {
            config: Jepa1Config::default(),
            experts: Vec::new(),
            goal_codebook: GroundedGoalCodebook::new(),
            version: 0,
        }
    }
}

impl MosaicExpertBank {
    pub fn new(config: Jepa1Config) -> Self {
        Self {
            config,
            experts: Vec::new(),
            goal_codebook: GroundedGoalCodebook::new(),
            version: 0,
        }
    }

    pub fn add_or_replace_expert(&mut self, expert: MosaicMicroExpert) {
        if let Some(slot) = self.experts.iter_mut().find(|e| e.id == expert.id) {
            *slot = expert;
        } else {
            self.experts.push(expert);
        }
        self.version = self.version.saturating_add(1);
    }

    pub fn expert_count(&self) -> usize {
        self.experts.len()
    }

    pub fn total_params(&self) -> usize {
        self.experts.iter().map(MosaicMicroExpert::param_count).sum()
    }

    /// Active parameter budget across Top-`top_k_experts` experts per tick.
    pub fn active_params(&self) -> usize {
        let k = self.config.top_k_experts.max(1).min(self.experts.len());
        self.experts
            .iter()
            .take(k)
            .map(MosaicMicroExpert::param_count)
            .sum()
    }

    /// Combined FNV-1a checksum over all experts in the bank.
    pub fn bank_weights_checksum(&self) -> u64 {
        let mut h: u64 = 14695981039346656037;
        for expert in &self.experts {
            h ^= expert.weights_checksum();
            h = h.wrapping_mul(1099511628211);
        }
        h
    }

    pub fn save_json(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                WorkspaceError::Store(format!(
                    "failed to create JEPA-1 bank dir '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        let encoded = serde_json::to_string_pretty(self)
            .map_err(|e| WorkspaceError::Store(format!("failed to serialize JEPA-1 bank: {e}")))?;
        let mut file = File::create(path).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed to create JEPA-1 bank '{}': {e}",
                path.display()
            ))
        })?;
        file.write_all(encoded.as_bytes()).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed to write JEPA-1 bank '{}': {e}",
                path.display()
            ))
        })?;
        Ok(())
    }

    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        // Streamed: a full bank is ~30 MB of JSON, which would otherwise sit in RAM during parse (M77 RSS gate).
        let file = File::open(path).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed to read JEPA-1 bank '{}': {e}",
                path.display()
            ))
        })?;
        serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| {
            WorkspaceError::Store(format!(
                "failed to parse JEPA-1 bank '{}': {e}",
                path.display()
            ))
        })
    }
}

/// ACT temporal ensembling ring buffer (`R-087`) with multimodal mode-switch protection.
///
/// Averages overlapping action chunks with exponential decay `w_k = exp(-m * k)` while
/// **immediately clearing** when the dominant MOSAIC expert switches so opposing modes
/// (e.g. `fork_left` vs `fork_right`) never average into a center collision.
#[derive(Debug, Clone)]
pub struct TemporalEnsembleBuffer {
    decay_m: f32,
    entries: Vec<(usize, Jepa1ActionChunk)>,
    last_dominant: Option<Jepa1ExpertId>,
}

impl TemporalEnsembleBuffer {
    pub fn new(decay_m: f32) -> Self {
        Self {
            decay_m: decay_m.clamp(0.05, 4.0),
            entries: Vec::with_capacity(JEPA1_CHUNK_LEN + 2),
            last_dominant: None,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.last_dominant = None;
    }

    /// Pushes a new action chunk for `dominant_expert` and returns the temporally ensembled
    /// immediate action `[f32; JEPA1_MAX_ACTION_DIM]`.
    pub fn push_and_ensemble(
        &mut self,
        dominant_expert: &Jepa1ExpertId,
        chunk: Jepa1ActionChunk,
    ) -> [f32; JEPA1_MAX_ACTION_DIM] {
        if self.last_dominant.as_ref() != Some(dominant_expert) {
            self.entries.clear();
            self.last_dominant = Some(dominant_expert.clone());
        }

        // Advance age of existing buffered chunks and drop expired ones.
        for (age, _) in &mut self.entries {
            *age += 1;
        }
        self.entries.retain(|(age, c)| *age < c.horizon);
        self.entries.push((0, chunk));

        let action_dim = chunk.action_dim.min(JEPA1_MAX_ACTION_DIM);
        let mut accum = [0.0f32; JEPA1_MAX_ACTION_DIM];
        let mut weight_sum = 0.0f32;
        for (age, c) in &self.entries {
            let w = (-self.decay_m * (*age as f32)).exp();
            weight_sum += w;
            for a in 0..action_dim {
                accum[a] += w * c.steps[*age][a];
            }
        }
        if weight_sum > 1e-8 {
            let inv = 1.0 / weight_sum;
            for v in accum.iter_mut().take(action_dim) {
                *v = (*v * inv).clamp(-1.0, 1.0);
            }
        }
        accum
    }
}

mod serde_array_64 {
    use super::JEPA1_LATENT_DIM;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(arr: &[f32; JEPA1_LATENT_DIM], s: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        arr.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D>(d: D) -> Result<[f32; JEPA1_LATENT_DIM], D::Error>
    where
        D: Deserializer<'de>,
    {
        let v = Vec::<f32>::deserialize(d)?;
        let mut out = [0.0f32; JEPA1_LATENT_DIM];
        for (dst, &src) in out.iter_mut().zip(v.iter()) {
            *dst = src;
        }
        Ok(out)
    }
}

/// One sensorimotor transition recorded by `JEPA-1` for offline sleep distillation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Jepa1Transition {
    pub obs_features: [f32; JEPA1_OBS_DIM],
    #[serde(with = "serde_array_64")]
    pub z_t: [f32; JEPA1_LATENT_DIM],
    pub action: [f32; JEPA1_MAX_ACTION_DIM],
    pub next_obs_features: [f32; JEPA1_OBS_DIM],
    #[serde(with = "serde_array_64")]
    pub z_next: [f32; JEPA1_LATENT_DIM],
    #[serde(with = "serde_array_64")]
    pub goal_z: [f32; JEPA1_LATENT_DIM],
    pub expert_id: Jepa1ExpertId,
}

/// One `DAgger` NMI recovery demonstration logged when `JEPA-2` takes over from `JEPA-1` (`R-086`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaggerRecoveryRecord {
    pub obs_features: [f32; JEPA1_OBS_DIM],
    #[serde(with = "serde_array_64")]
    pub z_t: [f32; JEPA1_LATENT_DIM],
    #[serde(with = "serde_array_64")]
    pub goal_z: [f32; JEPA1_LATENT_DIM],
    pub target_chunk: Jepa1ActionChunk,
    #[serde(with = "serde_array_64")]
    pub next_z: [f32; JEPA1_LATENT_DIM],
    pub expert_id: Jepa1ExpertId,
    pub nmi_reason: NmiReason,
}

/// One unreached/drifted trajectory segment eligible for `HIRO` hindsight sub-goal relabeling (`R-085`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HiroSegment {
    pub transitions: Vec<Jepa1Transition>,
}

/// Offline sleep replay buffer holding `DAgger` recoveries and `HIRO` hindsight segments.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Jepa1SleepBuffer {
    pub dagger_recoveries: Vec<DaggerRecoveryRecord>,
    pub hiro_segments: Vec<HiroSegment>,
    pub relabeled_records: Vec<DaggerRecoveryRecord>,
    pub total_dagger_logged: u64,
    pub total_hiro_relabeled: u64,
}

impl Jepa1SleepBuffer {
    pub fn record_dagger_recovery(&mut self, record: DaggerRecoveryRecord) {
        self.dagger_recoveries.push(record);
        self.total_dagger_logged = self.total_dagger_logged.saturating_add(1);
    }

    pub fn record_hiro_segment(&mut self, segment: HiroSegment) {
        if !segment.transitions.is_empty() {
            self.hiro_segments.push(segment);
        }
    }

    /// Applies `HIRO` (`R-085`) hindsight sub-goal relabeling to all buffered segments:
    /// each step `(obs_t, z_t, a_t..a_{t+H-1})` is relabeled with the actually achieved
    /// endpoint `z_final` snapped onto `codebook`, producing valid training tuples for sleep.
    pub fn apply_hiro_hindsight_relabeling(&mut self, codebook: &GroundedGoalCodebook) -> usize {
        let mut newly_relabeled = 0usize;
        let segments = std::mem::take(&mut self.hiro_segments);
        for seg in segments {
            let Some(last) = seg.transitions.last() else {
                continue;
            };
            let achieved_goal = codebook.snap_for_hiro(&last.z_next);
            let n = seg.transitions.len();
            for (idx, tr) in seg.transitions.iter().enumerate() {
                let mut chunk = Jepa1ActionChunk {
                    horizon: JEPA1_CHUNK_LEN,
                    action_dim: JEPA1_MAX_ACTION_DIM,
                    ..Default::default()
                };
                for (h, step_slot) in chunk.steps.iter_mut().enumerate() {
                    let src_idx = (idx + h).min(n - 1);
                    *step_slot = seg.transitions[src_idx].action;
                }
                self.relabeled_records.push(DaggerRecoveryRecord {
                    obs_features: tr.obs_features,
                    z_t: tr.z_t,
                    goal_z: achieved_goal,
                    target_chunk: chunk,
                    next_z: tr.z_next,
                    expert_id: tr.expert_id.clone(),
                    nmi_reason: NmiReason::Jepa1ForwardErrorSpike,
                });
                newly_relabeled += 1;
            }
        }
        self.total_hiro_relabeled = self
            .total_hiro_relabeled
            .saturating_add(newly_relabeled as u64);
        newly_relabeled
    }
}

/// Summary report returned by [`Jepa1SleepCompiler::distill_sleep_updates`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Jepa1SleepDistillReport {
    pub accepted: bool,
    pub rollbacks: u64,
    pub dagger_samples_used: usize,
    pub hiro_samples_relabeled: usize,
    pub pre_recovery_act_mse: f32,
    pub post_recovery_act_mse: f32,
    pub pre_recovery_fwd_mse: f32,
    pub post_recovery_fwd_mse: f32,
    pub pre_anchor_act_mse: f32,
    pub post_anchor_act_mse: f32,
    pub experts_updated: Vec<String>,
}

/// Offline/sleep compiler and retention-gated distiller for `JEPA-1` MOSAIC micro-experts.
#[derive(Debug, Clone)]
pub struct Jepa1SleepCompiler {
    pub learning_rate: f32,
    pub momentum: f32,
    pub compile_epochs: usize,
    pub distill_epochs: usize,
    pub max_anchor_regression: f32,
}

impl Default for Jepa1SleepCompiler {
    fn default() -> Self {
        Self {
            learning_rate: 0.035,
            momentum: 0.7,
            compile_epochs: 36,
            distill_epochs: 32,
            max_anchor_regression: 0.04,
        }
    }
}

impl Jepa1SleepCompiler {
    /// Compiles a fresh paired `(ForwardPredictor, ActionChunkController)` micro-expert from
    /// supervised transitions + target action chunks on pure CPU (zero GPU contention).
    #[allow(clippy::too_many_arguments)]
    pub fn compile_micro_expert(
        &self,
        id: Jepa1ExpertId,
        cfg: &Jepa1Config,
        samples: &[DaggerRecoveryRecord],
        prototype_z: [f32; JEPA1_LATENT_DIM],
        prototype_goal: [f32; JEPA1_LATENT_DIM],
        epoch: u64,
        seed: u64,
    ) -> MosaicMicroExpert {
        let hd = cfg.hidden_dim.max(16);
        let mut expert = MosaicMicroExpert {
            id,
            hidden_dim: hd,
            action_dim: cfg.action_dim.clamp(1, JEPA1_MAX_ACTION_DIM),
            chunk_horizon: cfg.chunk_horizon.clamp(1, JEPA1_CHUNK_LEN),
            forward_predictor: CpuMlp3::new_seeded(FWD_IN_DIM, hd, JEPA1_LATENT_DIM, seed),
            action_controller: CpuMlp3::new_seeded(CTRL_IN_DIM, hd, CTRL_OUT_DIM, seed ^ 0xA5A5_5A5A),
            prototype_z: l2_normalize_64(prototype_z).to_vec(),
            prototype_goal: l2_normalize_64(prototype_goal).to_vec(),
            compiled_epoch: epoch,
            demo_count: samples.len(),
            val_fwd_mse: 0.0,
            val_act_mse: 0.0,
        };

        if !samples.is_empty() {
            let (fwd_mse, act_mse) = self.train_expert_on_samples(
                &mut expert,
                samples,
                self.compile_epochs,
                self.learning_rate,
            );
            expert.val_fwd_mse = fwd_mse;
            expert.val_act_mse = act_mse;
        }
        expert
    }

    /// Evaluates `(mean_fwd_mse, mean_act_mse)` of a bank on a slice of recovery/anchor samples.
    pub fn evaluate_samples(
        bank: &MosaicExpertBank,
        samples: &[DaggerRecoveryRecord],
    ) -> (f32, f32) {
        if samples.is_empty() || bank.experts.is_empty() {
            return (0.0, 0.0);
        }
        let mut scratch = Jepa1Scratch::new(bank.config.hidden_dim);
        let mut fwd_sum = 0.0f32;
        let mut act_sum = 0.0f32;
        let mut count = 0usize;

        for s in samples {
            let Some(expert) = bank
                .experts
                .iter()
                .find(|e| e.id == s.expert_id)
                .or_else(|| bank.experts.first())
            else {
                continue;
            };
            let pred_z = expert.predict_next_latent(&s.z_t, &s.target_chunk.steps[0], &mut scratch);
            fwd_sum += l2_dist_sq_64(&pred_z, &s.next_z) / (JEPA1_LATENT_DIM as f32);

            let pred_chunk =
                expert.predict_action_chunk(&s.z_t, &s.goal_z, &s.obs_features, &mut scratch);
            let mut c_err = 0.0f32;
            let mut c_n = 0usize;
            for h in 0..expert.chunk_horizon {
                for a in 0..expert.action_dim {
                    let d = pred_chunk.steps[h][a] - s.target_chunk.steps[h][a];
                    c_err += d * d;
                    c_n += 1;
                }
            }
            if c_n > 0 {
                act_sum += c_err / (c_n as f32);
            }
            count += 1;
        }
        if count == 0 {
            (0.0, 0.0)
        } else {
            (fwd_sum / count as f32, act_sum / count as f32)
        }
    }

    /// Offline sleep distillation: applies `HIRO` hindsight relabeling, updates or adds MOSAIC
    /// micro-experts on `DAgger` + `HIRO` + anchor rehearsal tuples, and gates promotion against
    /// anchor retention so zero catastrophic forgetting can enter the live bank.
    pub fn distill_sleep_updates(
        &self,
        current_bank: &MosaicExpertBank,
        buffer: &mut Jepa1SleepBuffer,
        anchor_samples: &[DaggerRecoveryRecord],
        epoch: u64,
    ) -> (MosaicExpertBank, Jepa1SleepDistillReport) {
        let hiro_relabeled = buffer.apply_hiro_hindsight_relabeling(&current_bank.goal_codebook);
        let mut all_new: Vec<DaggerRecoveryRecord> = Vec::new();
        all_new.extend(buffer.dagger_recoveries.iter().cloned());
        all_new.extend(buffer.relabeled_records.iter().cloned());

        let (pre_rec_fwd, pre_rec_act) = Self::evaluate_samples(current_bank, &all_new);
        let (_, pre_anc_act) = Self::evaluate_samples(current_bank, anchor_samples);

        if all_new.is_empty() {
            return (
                current_bank.clone(),
                Jepa1SleepDistillReport {
                    accepted: true,
                    rollbacks: 0,
                    dagger_samples_used: 0,
                    hiro_samples_relabeled: hiro_relabeled,
                    pre_recovery_act_mse: pre_rec_act,
                    post_recovery_act_mse: pre_rec_act,
                    pre_recovery_fwd_mse: pre_rec_fwd,
                    post_recovery_fwd_mse: pre_rec_fwd,
                    pre_anchor_act_mse: pre_anc_act,
                    post_anchor_act_mse: pre_anc_act,
                    experts_updated: Vec::new(),
                },
            );
        }

        let mut candidate = current_bank.clone();
        let mut target_ids: Vec<Jepa1ExpertId> = Vec::new();
        for rec in &all_new {
            if !target_ids.contains(&rec.expert_id) {
                target_ids.push(rec.expert_id.clone());
            }
        }

        let mut updated_names = Vec::new();
        for (idx, eid) in target_ids.iter().enumerate() {
            let mut batch: Vec<DaggerRecoveryRecord> = all_new
                .iter()
                .filter(|r| &r.expert_id == eid)
                .cloned()
                .collect();
            // Mix matching anchor samples to prevent forgetting existing regimes on the same expert.
            for anc in anchor_samples.iter().filter(|a| &a.expert_id == eid) {
                batch.push(anc.clone());
            }
            if batch.is_empty() {
                continue;
            }

            if let Some(existing) = candidate.experts.iter_mut().find(|e| &e.id == eid) {
                let (f_mse, a_mse) = self.train_expert_on_samples(
                    existing,
                    &batch,
                    self.distill_epochs,
                    self.learning_rate * 0.85,
                );
                existing.val_fwd_mse = f_mse;
                existing.val_act_mse = a_mse;
                existing.compiled_epoch = epoch;
                existing.demo_count = existing.demo_count.saturating_add(batch.len());
                updated_names.push(eid.as_str().to_string());
            } else {
                // Mint a brand-new specialized MOSAIC expert for the novel perturbation regime!
                let mut mean_z = [0.0f32; JEPA1_LATENT_DIM];
                let mut mean_g = [0.0f32; JEPA1_LATENT_DIM];
                for s in &batch {
                    for i in 0..JEPA1_LATENT_DIM {
                        mean_z[i] += s.z_t[i];
                        mean_g[i] += s.goal_z[i];
                    }
                }
                let expert = self.compile_micro_expert(
                    eid.clone(),
                    &candidate.config,
                    &batch,
                    mean_z,
                    mean_g,
                    epoch,
                    0x54_0000 ^ (epoch.wrapping_mul(31)) ^ (idx as u64),
                );
                candidate.add_or_replace_expert(expert);
                updated_names.push(eid.as_str().to_string());
            }
        }
        candidate.version = candidate.version.saturating_add(1);

        let (post_rec_fwd, post_rec_act) = Self::evaluate_samples(&candidate, &all_new);
        let (_, post_anc_act) = Self::evaluate_samples(&candidate, anchor_samples);

        let anchor_ok = anchor_samples.is_empty()
            || post_anc_act <= pre_anc_act + self.max_anchor_regression;
        let improved = post_rec_act <= pre_rec_act + 1e-4 || post_rec_fwd < pre_rec_fwd;

        if anchor_ok && improved {
            let used = buffer.dagger_recoveries.len();
            buffer.dagger_recoveries.clear();
            buffer.relabeled_records.clear();
            (
                candidate,
                Jepa1SleepDistillReport {
                    accepted: true,
                    rollbacks: 0,
                    dagger_samples_used: used,
                    hiro_samples_relabeled: hiro_relabeled,
                    pre_recovery_act_mse: pre_rec_act,
                    post_recovery_act_mse: post_rec_act,
                    pre_recovery_fwd_mse: pre_rec_fwd,
                    post_recovery_fwd_mse: post_rec_fwd,
                    pre_anchor_act_mse: pre_anc_act,
                    post_anchor_act_mse: post_anc_act,
                    experts_updated: updated_names,
                },
            )
        } else {
            (
                current_bank.clone(),
                Jepa1SleepDistillReport {
                    accepted: false,
                    rollbacks: 1,
                    dagger_samples_used: 0,
                    hiro_samples_relabeled: hiro_relabeled,
                    pre_recovery_act_mse: pre_rec_act,
                    post_recovery_act_mse: post_rec_act,
                    pre_recovery_fwd_mse: pre_rec_fwd,
                    post_recovery_fwd_mse: post_rec_fwd,
                    pre_anchor_act_mse: pre_anc_act,
                    post_anchor_act_mse: post_anc_act,
                    experts_updated: Vec::new(),
                },
            )
        }
    }

    fn train_expert_on_samples(
        &self,
        expert: &mut MosaicMicroExpert,
        samples: &[DaggerRecoveryRecord],
        epochs: usize,
        lr: f32,
    ) -> (f32, f32) {
        if samples.is_empty() {
            return (0.0, 0.0);
        }
        let hd = expert.hidden_dim;
        let mut h1 = vec![0.0f32; hd];
        let mut h2 = vec![0.0f32; hd];
        let mut dh2 = vec![0.0f32; hd];
        let mut dh1 = vec![0.0f32; hd];

        let mut fwd_in = [0.0f32; FWD_IN_DIM];
        let mut fwd_out = [0.0f32; JEPA1_LATENT_DIM];
        let mut ctrl_in = [0.0f32; CTRL_IN_DIM];
        let mut ctrl_out = [0.0f32; CTRL_OUT_DIM];

        let mut last_fwd_mse = 0.0f32;
        let mut last_act_mse = 0.0f32;
        let inv_n = 1.0 / (samples.len() as f32);
        let eff_lr = (lr * inv_n.sqrt()).clamp(0.002, 0.05);

        for ep in 0..epochs.max(1) {
            let decay = 1.0 / (1.0 + 0.015 * (ep as f32));
            let step_lr = eff_lr * decay;
            let mut fwd_mse_sum = 0.0f32;
            let mut act_mse_sum = 0.0f32;

            for s in samples {
                // --- 1. Train Forward Predictor: (z_t, a_0) -> delta_z so z_t + tanh(out) ≈ next_z ---
                fwd_in[..JEPA1_LATENT_DIM].copy_from_slice(&s.z_t);
                fwd_in[JEPA1_LATENT_DIM..].copy_from_slice(&s.target_chunk.steps[0]);
                expert
                    .forward_predictor
                    .forward_into(&fwd_in, &mut h1, &mut h2, &mut fwd_out);

                let mut d_fwd_out = [0.0f32; JEPA1_LATENT_DIM];
                let mut f_err = 0.0f32;
                for i in 0..JEPA1_LATENT_DIM {
                    let th = fwd_out[i].tanh();
                    let pred = s.z_t[i] + th;
                    let diff = pred - s.next_z[i];
                    f_err += diff * diff;
                    // dL/d(fwd_out_i) = 2 * diff * (1 - th^2)
                    d_fwd_out[i] = (2.0 * diff * (1.0 - th * th)).clamp(-1.5, 1.5);
                }
                fwd_mse_sum += f_err / (JEPA1_LATENT_DIM as f32);
                let fwd_lr = (step_lr * 2.5).min(0.12);
                backprop_mlp3_sgd(
                    &mut expert.forward_predictor,
                    &fwd_in,
                    &h1,
                    &h2,
                    &d_fwd_out,
                    &mut dh2,
                    &mut dh1,
                    fwd_lr,
                );

                // --- 2. Train Action-Chunk Controller: (z_t, goal_z, obs) -> chunk [H x action_dim] ---
                ctrl_in[..JEPA1_LATENT_DIM].copy_from_slice(&s.z_t);
                ctrl_in[JEPA1_LATENT_DIM..2 * JEPA1_LATENT_DIM].copy_from_slice(&s.goal_z);
                ctrl_in[2 * JEPA1_LATENT_DIM..].copy_from_slice(&s.obs_features);
                expert
                    .action_controller
                    .forward_into(&ctrl_in, &mut h1, &mut h2, &mut ctrl_out);

                let mut d_ctrl_out = [0.0f32; CTRL_OUT_DIM];
                let mut a_err = 0.0f32;
                let mut a_cnt = 0usize;
                for (h, step_row) in s
                    .target_chunk
                    .steps
                    .iter()
                    .enumerate()
                    .take(expert.chunk_horizon)
                {
                    for (a, &raw_target) in step_row.iter().enumerate().take(expert.action_dim) {
                        let o = h * JEPA1_MAX_ACTION_DIM + a;
                        let th = ctrl_out[o].tanh();
                        let target = raw_target.clamp(-0.98, 0.98);
                        let diff = th - target;
                        a_err += diff * diff;
                        a_cnt += 1;
                        d_ctrl_out[o] = (2.0 * diff * (1.0 - th * th)).clamp(-1.5, 1.5);
                    }
                }
                if a_cnt > 0 {
                    act_mse_sum += a_err / (a_cnt as f32);
                }
                backprop_mlp3_sgd(
                    &mut expert.action_controller,
                    &ctrl_in,
                    &h1,
                    &h2,
                    &d_ctrl_out,
                    &mut dh2,
                    &mut dh1,
                    step_lr,
                );
            }
            last_fwd_mse = fwd_mse_sum * inv_n;
            last_act_mse = act_mse_sum * inv_n;
        }
        (last_fwd_mse, last_act_mse)
    }
}

#[allow(clippy::too_many_arguments)]
fn backprop_mlp3_sgd(
    mlp: &mut CpuMlp3,
    x: &[f32],
    h1: &[f32],
    h2: &[f32],
    d_out: &[f32],
    dh2: &mut [f32],
    dh1: &mut [f32],
    lr: f32,
) {
    let hd = mlp.hidden_dim;
    let id = mlp.in_dim;
    let od = mlp.out_dim;

    dh2[..hd].fill(0.0);
    for o in 0..od {
        let g = d_out[o];
        if g.abs() < 1e-8 {
            continue;
        }
        mlp.b3[o] -= lr * g;
        let row_start = o * hd;
        let row = &mut mlp.w3[row_start..row_start + hd];
        for j in 0..hd {
            let w_old = row[j];
            dh2[j] += g * w_old;
            row[j] = w_old - lr * g * h2[j];
        }
    }

    for j in 0..hd {
        dh2[j] = (dh2[j] * (1.0 - h2[j] * h2[j])).clamp(-1.5, 1.5);
    }

    dh1[..hd].fill(0.0);
    for j in 0..hd {
        let g = dh2[j];
        if g.abs() < 1e-8 {
            continue;
        }
        mlp.b2[j] -= lr * g;
        let row_start = j * hd;
        let row = &mut mlp.w2[row_start..row_start + hd];
        for i in 0..hd {
            let w_old = row[i];
            dh1[i] += g * w_old;
            row[i] = w_old - lr * g * h1[i];
        }
    }

    for i in 0..hd {
        dh1[i] = (dh1[i] * (1.0 - h1[i] * h1[i])).clamp(-1.5, 1.5);
    }

    for j in 0..hd {
        let g = dh1[j];
        if g.abs() < 1e-8 {
            continue;
        }
        mlp.b1[j] -= lr * g;
        let row_start = j * id;
        let row = &mut mlp.w1[row_start..row_start + id];
        for i in 0..id {
            row[i] -= lr * g * x[i];
        }
    }
}

/// Synchronous, strictly read-only awake worker state for `JEPA-1` Nervous System.
///
/// Can be driven directly in deterministic tests/benchmarks (`step_once_sync`) or hosted inside
/// the dedicated `"neuroaxis-jepa1-nervous-system"` OS thread ([`Jepa1Runtime`]).
pub struct Jepa1WorkerState {
    bank: Arc<MosaicExpertBank>,
    awake_baseline_checksum: u64,
    weights_immutable_awake: bool,
    safety: SafetyLayer,
    ensemble: TemporalEnsembleBuffer,
    scratch: Jepa1Scratch,
    active_goal: Option<Jepa1GoalCommand>,
    prev_predictions: Vec<(Jepa1ExpertId, [f32; JEPA1_LATENT_DIM])>,
    has_prev_step: bool,
    consecutive_high_err: u32,
    sleeping: bool,
    ticks: u64,
    total_latency_us: u64,
    max_latency_us: u64,
    nmi_count: u64,
    last_nmi: Option<NmiReason>,
    last_dominant: Option<String>,
    last_responsibilities: Vec<(String, f32, f32)>,
    dagger_logged: u64,
    hiro_relabeled: u64,
}

impl Jepa1WorkerState {
    pub fn new(bank: Arc<MosaicExpertBank>) -> Self {
        let checksum = bank.bank_weights_checksum();
        let hidden = bank.config.hidden_dim;
        let decay = bank.config.ensemble_decay;
        Self {
            bank,
            awake_baseline_checksum: checksum,
            weights_immutable_awake: true,
            safety: SafetyLayer::default(),
            ensemble: TemporalEnsembleBuffer::new(decay),
            scratch: Jepa1Scratch::new(hidden),
            active_goal: None,
            prev_predictions: Vec::new(),
            has_prev_step: false,
            consecutive_high_err: 0,
            sleeping: false,
            ticks: 0,
            total_latency_us: 0,
            max_latency_us: 0,
            nmi_count: 0,
            last_nmi: None,
            last_dominant: None,
            last_responsibilities: Vec::new(),
            dagger_logged: 0,
            hiro_relabeled: 0,
        }
    }

    pub fn set_goal(&mut self, goal: Option<Jepa1GoalCommand>) {
        self.active_goal = goal;
    }

    pub fn set_sleeping(&mut self, sleeping: bool) {
        self.sleeping = sleeping;
        if sleeping {
            self.ensemble.clear();
            self.has_prev_step = false;
            self.consecutive_high_err = 0;
        }
    }

    /// Atomically swaps in a freshly consolidated [`MosaicExpertBank`].
    ///
    /// Enforces the M54 read-only-awake contract: fails if `sleeping == false`.
    pub fn install_bank_in_sleep(
        &mut self,
        new_bank: Arc<MosaicExpertBank>,
        dagger_logged: u64,
        hiro_relabeled: u64,
    ) -> Result<(), WorkspaceError> {
        if !self.sleeping {
            return Err(WorkspaceError::Store(
                "JEPA-1 bank swap rejected while awake (strictly read-only awake invariant)".into(),
            ));
        }
        self.scratch.ensure_hidden(new_bank.config.hidden_dim);
        self.awake_baseline_checksum = new_bank.bank_weights_checksum();
        self.bank = new_bank;
        self.prev_predictions.clear();
        self.has_prev_step = false;
        self.consecutive_high_err = 0;
        self.ensemble.clear();
        self.dagger_logged = dagger_logged;
        self.hiro_relabeled = hiro_relabeled;
        Ok(())
    }

    pub fn reset_episode_state(&mut self) {
        self.prev_predictions.clear();
        self.has_prev_step = false;
        self.consecutive_high_err = 0;
        self.ensemble.clear();
    }

    /// Executes one strictly read-only `JEPA-1` sensorimotor tick (`<= 1.0 ms` @ `hidden_dim = 384`).
    pub fn step_once_sync(
        &mut self,
        obs: &Jepa1Observation,
    ) -> (Jepa1TickOutput, Option<NmiSignal>, Jepa1EventSummary) {
        let start = Instant::now();
        let action_dim = self.bank.config.action_dim.clamp(1, JEPA1_MAX_ACTION_DIM);
        let z_t = encode_obs_to_latent(obs);

        // Enforce 0.0 sleep actuator torque cutoff immediately when sleeping!
        if self.sleeping {
            let latency_us = start.elapsed().as_micros() as u64;
            let out = Jepa1TickOutput {
                action: [0.0; JEPA1_MAX_ACTION_DIM],
                action_dim,
                motor_kind: MotorActionKind::Hold,
                dominant_expert: Jepa1ExpertId::new("sleep_cutoff"),
                active_experts: Vec::new(),
                min_fwd_error: 0.0,
                safety_intervened: false,
                safety_reason: None,
                sleep_cutoff_zero: true,
                latency_us,
            };
            let summary = Jepa1EventSummary {
                ticks: self.ticks,
                dominant_expert: Jepa1ExpertId::new("sleep_cutoff"),
                mean_fwd_error: 0.0,
                nmi_fired: None,
                achieved_latent: z_t.to_vec(),
            };
            return (out, None, summary);
        }

        // Verify awake read-only immutability checksum periodically (every 64 ticks + tick 0).
        if (self.ticks == 0 || (self.ticks & 63) == 0)
            && self.bank.bank_weights_checksum() != self.awake_baseline_checksum
        {
            self.weights_immutable_awake = false;
        }

        if self.bank.experts.is_empty() {
            let latency_us = start.elapsed().as_micros() as u64;
            self.ticks += 1;
            self.total_latency_us += latency_us;
            self.max_latency_us = self.max_latency_us.max(latency_us);
            let out = Jepa1TickOutput {
                action: [0.0; JEPA1_MAX_ACTION_DIM],
                action_dim,
                motor_kind: MotorActionKind::Hold,
                dominant_expert: Jepa1ExpertId::new("none"),
                active_experts: Vec::new(),
                min_fwd_error: 0.0,
                safety_intervened: false,
                safety_reason: None,
                sleep_cutoff_zero: false,
                latency_us,
            };
            let summary = Jepa1EventSummary {
                ticks: self.ticks,
                dominant_expert: Jepa1ExpertId::new("none"),
                mean_fwd_error: 0.0,
                nmi_fired: None,
                achieved_latent: z_t.to_vec(),
            };
            return (out, None, summary);
        }

        let goal_z = self
            .active_goal
            .as_ref()
            .map(Jepa1GoalCommand::latent_array)
            .unwrap_or(z_t);
        let preferred = self
            .active_goal
            .as_ref()
            .and_then(|g| g.preferred_expert.as_ref());

        // 1. MOSAIC responsibility scoring via previous tick's forward prediction errors + prior.
        let sigma = self.bank.config.mosaic_sigma.max(0.05);
        let sigma2 = sigma * sigma;
        let mut measured: Vec<Option<f32>> = Vec::with_capacity(self.bank.experts.len());
        let mut min_fwd_error = f32::INFINITY;
        for expert in &self.bank.experts {
            let err_opt = if self.has_prev_step {
                self.prev_predictions
                    .iter()
                    .find(|(id, _)| id == &expert.id)
                    .map(|(_, pred)| l2_dist_sq_64(&z_t, pred).sqrt())
            } else {
                None
            };
            if let Some(err) = err_opt {
                if err < min_fwd_error {
                    min_fwd_error = err;
                }
            }
            measured.push(err_opt);
        }
        if !min_fwd_error.is_finite() {
            min_fwd_error = 0.0;
        }

        let neutral_err = min_fwd_error.max(sigma);
        let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(self.bank.experts.len());
        for (idx, expert) in self.bank.experts.iter().enumerate() {
            let eff_err = if self.has_prev_step {
                measured[idx].unwrap_or(neutral_err)
            } else {
                0.0
            };
            let prior = expert.prior_affinity(&z_t, &goal_z, preferred);
            let likelihood = if self.has_prev_step {
                (-(eff_err * eff_err) / (2.0 * sigma2)).exp()
            } else {
                1.0
            };
            let raw_resp = (prior * likelihood).max(1e-6);
            scored.push((idx, raw_resp, eff_err));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_k = self
            .bank
            .config
            .top_k_experts
            .max(1)
            .min(scored.len());
        let resp_sum: f32 = scored.iter().take(top_k).map(|x| x.1).sum();
        let inv_resp = if resp_sum > 1e-8 {
            1.0 / resp_sum
        } else {
            1.0 / (top_k as f32)
        };

        let mut active_experts: Vec<(Jepa1ExpertId, f32, f32)> = Vec::with_capacity(top_k);
        let mut active_indices: Vec<(usize, f32)> = Vec::with_capacity(top_k);
        for &(idx, raw_r, err) in scored.iter().take(top_k) {
            let norm_r = raw_r * inv_resp;
            active_experts.push((self.bank.experts[idx].id.clone(), norm_r, err));
            active_indices.push((idx, norm_r));
        }
        let dominant_idx = active_indices[0].0;
        let dominant_id = self.bank.experts[dominant_idx].id.clone();

        // 2. Run ONLY Top-K Action-Chunk Controllers (`~0.5-1.5M` active params total).
        let x_sanitized = obs.sanitized_features();
        let mut chunks: Vec<(f32, Jepa1ActionChunk)> = Vec::with_capacity(top_k);
        for &(idx, norm_r) in &active_indices {
            let chunk = self.bank.experts[idx].predict_action_chunk(
                &z_t,
                &goal_z,
                &x_sanitized,
                &mut self.scratch,
            );
            chunks.push((norm_r, chunk));
        }

        // Multimodal safeguard: if Top-2 experts propose opposing directions (dot < 0.0) or
        // dominant responsibility >= 0.65, execute the dominant expert's coherent chunk directly
        // instead of averaging opposing modes into a center collision!
        let blended_chunk = if chunks.len() == 1 || chunks[0].0 >= 0.65 {
            chunks[0].1
        } else {
            let mut dot = 0.0f32;
            for a in 0..action_dim {
                dot += chunks[0].1.steps[0][a] * chunks[1].1.steps[0][a];
            }
            if dot < 0.0 {
                chunks[0].1
            } else {
                let mut out_c = chunks[0].1;
                let w0 = chunks[0].0;
                let w1 = chunks[1].0;
                for h in 0..out_c.horizon {
                    for a in 0..action_dim {
                        out_c.steps[h][a] =
                            (w0 * chunks[0].1.steps[h][a] + w1 * chunks[1].1.steps[h][a])
                                .clamp(-1.0, 1.0);
                    }
                }
                out_c
            }
        };

        // 3. ACT Temporal Ensembling with dominant-expert mode-switch reset.
        let mut raw_action = self
            .ensemble
            .push_and_ensemble(&dominant_id, blended_chunk);

        // 4. Deterministic real-time SafetyLayer envelope on primary 3 axes + clamp all axes.
        let raw_kind = if raw_action[0].abs() > 0.15 {
            MotorActionKind::Approach
        } else if raw_action[1].abs() > 0.15 {
            MotorActionKind::OrientFocus
        } else {
            MotorActionKind::Hold
        };
        let raw_3 = [raw_action[0], raw_action[1], raw_action[2]];
        let (safe_kind, safe_3, safety_intervened, safety_reason) =
            self.safety.filter(&obs.s1_obs, raw_kind, raw_3);
        raw_action[0] = safe_3[0];
        raw_action[1] = safe_3[1];
        raw_action[2] = safe_3[2];
        for v in raw_action.iter_mut().take(action_dim) {
            *v = if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }

        // 5. Predict next latent z_{t+1} ONLY for active Top-K experts (`O(K)` active params/tick).
        self.prev_predictions.clear();
        for &(idx, _) in &active_indices {
            let expert = &self.bank.experts[idx];
            let pred = expert.predict_next_latent(&z_t, &raw_action, &mut self.scratch);
            self.prev_predictions.push((expert.id.clone(), pred));
        }
        self.has_prev_step = true;

        // 6. Perturbation NMI trigger if ALL active experts suffer sustained forward-prediction error.
        let mut nmi_out: Option<NmiSignal> = None;
        if min_fwd_error > self.bank.config.nmi_fwd_err_threshold {
            self.consecutive_high_err = self.consecutive_high_err.saturating_add(1);
            if self.consecutive_high_err >= self.bank.config.nmi_sustained_ticks {
                self.nmi_count = self.nmi_count.saturating_add(1);
                self.last_nmi = Some(NmiReason::Jepa1ForwardErrorSpike);
                nmi_out = Some(NmiSignal {
                    reason: NmiReason::Jepa1ForwardErrorSpike,
                    severity: (min_fwd_error / self.bank.config.nmi_fwd_err_threshold.max(0.05))
                        .clamp(0.5, 2.0),
                    tick: self.ticks,
                    skill_id: neuroaxis_core::SkillId::new(dominant_id.as_str()),
                    detail: format!(
                        "JEPA-1 sustained forward prediction error {:.3} > {:.3} (dominant={})",
                        min_fwd_error,
                        self.bank.config.nmi_fwd_err_threshold,
                        dominant_id.as_str()
                    ),
                });
            }
        } else {
            self.consecutive_high_err = 0;
        }

        let motor_kind = safe_kind;

        let latency_us = start.elapsed().as_micros() as u64;
        self.ticks = self.ticks.saturating_add(1);
        self.total_latency_us = self.total_latency_us.saturating_add(latency_us);
        self.max_latency_us = self.max_latency_us.max(latency_us);
        self.last_dominant = Some(dominant_id.as_str().to_string());
        self.last_responsibilities = active_experts
            .iter()
            .map(|(id, r, e)| (id.as_str().to_string(), *r, *e))
            .collect();

        let tick_out = Jepa1TickOutput {
            action: raw_action,
            action_dim,
            motor_kind,
            dominant_expert: dominant_id.clone(),
            active_experts,
            min_fwd_error,
            safety_intervened,
            safety_reason,
            sleep_cutoff_zero: false,
            latency_us,
        };
        let summary = Jepa1EventSummary {
            ticks: self.ticks,
            dominant_expert: dominant_id,
            mean_fwd_error: min_fwd_error,
            nmi_fired: nmi_out.as_ref().map(|n| n.reason),
            achieved_latent: z_t.to_vec(),
        };
        (tick_out, nmi_out, summary)
    }

    pub fn telemetry(&self, dormant: bool) -> Jepa1TelemetrySnapshot {
        let mean_ms = if self.ticks > 0 {
            (self.total_latency_us as f64) / (self.ticks as f64) / 1000.0
        } else {
            0.0
        };
        let escalation_rate = if self.ticks > 0 {
            (self.nmi_count as f32) / (self.ticks as f32)
        } else {
            0.0
        };
        Jepa1TelemetrySnapshot {
            dormant,
            sleep_cutoff_active: self.sleeping,
            ticks: self.ticks,
            mean_tick_ms: mean_ms,
            max_tick_ms: (self.max_latency_us as f64) / 1000.0,
            active_params_per_tick: self.bank.active_params(),
            total_bank_params: self.bank.total_params(),
            expert_count: self.bank.expert_count(),
            dominant_expert: self.last_dominant.clone(),
            expert_responsibilities: self.last_responsibilities.clone(),
            nmi_count: self.nmi_count,
            routine_escalation_rate: escalation_rate,
            last_nmi: self.last_nmi,
            weights_checksum: self.bank.bank_weights_checksum(),
            weights_immutable_awake: self.weights_immutable_awake,
            dagger_recoveries_logged: self.dagger_logged,
            hiro_transitions_relabeled: self.hiro_relabeled,
        }
    }
}

type PendingBankSlot = Arc<Mutex<Option<(Arc<MosaicExpertBank>, u64, u64)>>>;

struct DormantGate {
    active: bool,
    shutdown: bool,
}

/// Non-blocking handle to the dedicated `"neuroaxis-jepa1-nervous-system"` OS thread.
///
/// Starts **dormant** (`0%` CPU, `0` ticks, `0` GPU contention) until [`Self::activate`] is called.
pub struct Jepa1Handle {
    gate: Arc<(Mutex<DormantGate>, Condvar)>,
    sleeping: Arc<AtomicBool>,
    pending_obs: Arc<Mutex<Option<Jepa1Observation>>>,
    pending_goal: Arc<Mutex<Option<Option<Jepa1GoalCommand>>>>,
    pending_bank: PendingBankSlot,
    latest_output: Arc<RwLock<Option<Jepa1TickOutput>>>,
    telemetry: Arc<RwLock<Jepa1TelemetrySnapshot>>,
    nmi_rx: Mutex<Receiver<NmiSignal>>,
    summary_rx: Mutex<Receiver<Jepa1EventSummary>>,
    join: Mutex<Option<JoinHandle<()>>>,
}

impl Jepa1Handle {
    /// Wakes the `JEPA-1` thread to begin real-time `50-200 Hz` sensorimotor ticking.
    pub fn activate(&self) {
        let (lock, cv) = &*self.gate;
        if let Ok(mut g) = lock.lock() {
            g.active = true;
            cv.notify_all();
        }
    }

    /// Parks the `JEPA-1` thread in zero-overhead dormant mode when no body/stream is attached.
    pub fn deactivate(&self) {
        let (lock, cv) = &*self.gate;
        if let Ok(mut g) = lock.lock() {
            g.active = false;
            cv.notify_all();
        }
    }

    pub fn is_dormant(&self) -> bool {
        let (lock, _) = &*self.gate;
        lock.lock().map(|g| !g.active).unwrap_or(true)
    }

    /// Enforces `0.0` actuator torque cutoff while `JEPA-2` is sleeping.
    pub fn set_sleeping(&self, sleeping: bool) {
        self.sleeping.store(sleeping, Ordering::SeqCst);
        if sleeping {
            if let Ok(mut out) = self.latest_output.write() {
                if let Some(prev) = out.as_mut() {
                    prev.action = [0.0; JEPA1_MAX_ACTION_DIM];
                    prev.sleep_cutoff_zero = true;
                    prev.motor_kind = MotorActionKind::Hold;
                }
            }
        }
    }

    /// Schedules an atomic `Arc<MosaicExpertBank>` swap to be applied **only while sleeping**.
    pub fn install_bank_in_sleep(
        &self,
        new_bank: Arc<MosaicExpertBank>,
        dagger_logged: u64,
        hiro_relabeled: u64,
    ) -> Result<(), WorkspaceError> {
        if !self.sleeping.load(Ordering::SeqCst) {
            return Err(WorkspaceError::Store(
                "JEPA-1 bank swap rejected while awake (strictly read-only awake invariant)".into(),
            ));
        }
        if let Ok(mut slot) = self.pending_bank.lock() {
            *slot = Some((new_bank, dagger_logged, hiro_relabeled));
        }
        Ok(())
    }

    pub fn push_observation(&self, obs: Jepa1Observation) {
        if let Ok(mut slot) = self.pending_obs.lock() {
            *slot = Some(obs);
        }
    }

    pub fn set_goal(&self, goal: Option<Jepa1GoalCommand>) {
        if let Ok(mut slot) = self.pending_goal.lock() {
            *slot = Some(goal);
        }
    }

    pub fn latest_output(&self) -> Option<Jepa1TickOutput> {
        self.latest_output.read().ok().and_then(|g| g.clone())
    }

    pub fn drain_nmis(&self) -> Vec<NmiSignal> {
        let mut out = Vec::new();
        if let Ok(rx) = self.nmi_rx.lock() {
            while let Ok(sig) = rx.try_recv() {
                out.push(sig);
            }
        }
        out
    }

    pub fn drain_event_summaries(&self) -> Vec<Jepa1EventSummary> {
        let mut out = Vec::new();
        if let Ok(rx) = self.summary_rx.lock() {
            while let Ok(ev) = rx.try_recv() {
                out.push(ev);
            }
        }
        out
    }

    pub fn telemetry(&self) -> Jepa1TelemetrySnapshot {
        self.telemetry
            .read()
            .map(|t| t.clone())
            .unwrap_or_default()
    }

    pub fn shutdown(&self) {
        let (lock, cv) = &*self.gate;
        if let Ok(mut g) = lock.lock() {
            g.shutdown = true;
            g.active = true;
            cv.notify_all();
        }
        if let Ok(mut j) = self.join.lock() {
            if let Some(handle) = j.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for Jepa1Handle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Spawns the dedicated `"neuroaxis-jepa1-nervous-system"` OS thread (dormant by default).
pub struct Jepa1Runtime;

impl Jepa1Runtime {
    pub fn spawn(bank: Arc<MosaicExpertBank>, start_active: bool) -> Result<Jepa1Handle, WorkspaceError> {
        let tick_hz = bank.config.tick_hz.clamp(10.0, 200.0);
        let period = Duration::from_secs_f64(1.0 / (tick_hz as f64));
        let initial_telemetry = Jepa1WorkerState::new(Arc::clone(&bank)).telemetry(!start_active);

        let gate = Arc::new((
            Mutex::new(DormantGate {
                active: start_active,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let sleeping = Arc::new(AtomicBool::new(false));
        let pending_obs: Arc<Mutex<Option<Jepa1Observation>>> = Arc::new(Mutex::new(None));
        let pending_goal: Arc<Mutex<Option<Option<Jepa1GoalCommand>>>> =
            Arc::new(Mutex::new(None));
        let pending_bank: PendingBankSlot = Arc::new(Mutex::new(None));
        let latest_output: Arc<RwLock<Option<Jepa1TickOutput>>> = Arc::new(RwLock::new(None));
        let telemetry: Arc<RwLock<Jepa1TelemetrySnapshot>> =
            Arc::new(RwLock::new(initial_telemetry));
        let (nmi_tx, nmi_rx) = mpsc::channel();
        let (summary_tx, summary_rx) = mpsc::channel();

        let g_clone = Arc::clone(&gate);
        let s_clone = Arc::clone(&sleeping);
        let obs_clone = Arc::clone(&pending_obs);
        let goal_clone = Arc::clone(&pending_goal);
        let bank_clone = Arc::clone(&pending_bank);
        let out_clone = Arc::clone(&latest_output);
        let tel_clone = Arc::clone(&telemetry);

        let join = thread::Builder::new()
            .name("neuroaxis-jepa1-nervous-system".to_string())
            .spawn(move || {
                let mut worker = Jepa1WorkerState::new(bank);
                let mut last_obs = Jepa1Observation::default();
                let mut has_obs = false;

                loop {
                    // 1. Zero-overhead dormant wait when inactive.
                    {
                        let (lock, cv) = &*g_clone;
                        let Ok(mut guard) = lock.lock() else {
                            break;
                        };
                        while !guard.active && !guard.shutdown {
                            if let Ok(mut t) = tel_clone.write() {
                                *t = worker.telemetry(true);
                            }
                            guard = match cv.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                        if guard.shutdown {
                            break;
                        }
                    }

                    let tick_start = Instant::now();

                    // 2. Sync sleeping flag & apply sleep-only bank swap if queued.
                    let is_sleeping = s_clone.load(Ordering::SeqCst);
                    worker.set_sleeping(is_sleeping);
                    if is_sleeping {
                        if let Ok(mut slot) = bank_clone.lock() {
                            if let Some((new_bank, d_cnt, h_cnt)) = slot.take() {
                                let _ = worker.install_bank_in_sleep(new_bank, d_cnt, h_cnt);
                            }
                        }
                    }

                    // 3. Apply pending goal & latest observation.
                    if let Ok(mut g_slot) = goal_clone.lock() {
                        if let Some(goal) = g_slot.take() {
                            worker.set_goal(goal);
                        }
                    }
                    if let Ok(mut o_slot) = obs_clone.lock() {
                        if let Some(obs) = o_slot.take() {
                            last_obs = obs;
                            has_obs = true;
                        }
                    }

                    if has_obs || is_sleeping {
                        let (tick_out, nmi_opt, summary) = worker.step_once_sync(&last_obs);
                        if let Ok(mut o) = out_clone.write() {
                            *o = Some(tick_out);
                        }
                        if let Some(sig) = nmi_opt {
                            let _ = nmi_tx.send(sig);
                        }
                        if summary.ticks % 10 == 0 || summary.nmi_fired.is_some() {
                            let _ = summary_tx.send(summary);
                        }
                    }

                    if let Ok(mut t) = tel_clone.write() {
                        *t = worker.telemetry(false);
                    }

                    let elapsed = tick_start.elapsed();
                    if elapsed < period {
                        thread::sleep(period - elapsed);
                    }
                }
            })
            .map_err(|e| WorkspaceError::Store(format!("failed to spawn JEPA-1 thread: {e}")))?;

        Ok(Jepa1Handle {
            gate,
            sleeping,
            pending_obs,
            pending_goal,
            pending_bank,
            latest_output,
            telemetry,
            nmi_rx: Mutex::new(nmi_rx),
            summary_rx: Mutex::new(summary_rx),
            join: Mutex::new(Some(join)),
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use neuroaxis_core::S1Observation;

    /// One-expert `compact_test` bank, for persistence tests outside this module.
    pub(crate) fn compact_test_bank() -> MosaicExpertBank {
        let cfg = Jepa1Config::compact_test();
        let obs = make_obs(0.45, 0.0, 0.30, 0.0, 0.0);
        let next = make_obs(0.55, 0.0, 0.30, 0.0, 0.0);
        let goal = encode_obs_to_latent(&next);
        let mut bank = MosaicExpertBank::new(cfg);
        bank.add_or_replace_expert(Jepa1SleepCompiler::default().compile_micro_expert(
            Jepa1ExpertId::new("cruise"),
            &cfg,
            &[make_record(obs, next, goal, [0.75, 0.0, 0.0], "cruise")],
            encode_obs_to_latent(&obs),
            goal,
            1,
            42,
        ));
        bank
    }

    fn make_obs(x: f32, y: f32, vx: f32, vy: f32, extra: f32) -> Jepa1Observation {
        let mut s1 = S1Observation::default();
        s1.sensor_channels[0] = x;
        s1.sensor_channels[1] = y;
        s1.sensor_channels[6] = vx;
        s1.sensor_channels[7] = vy;
        s1.goal_heading_delta = y.clamp(-1.0, 1.0);
        s1.goal_distance = (x * x + y * y).sqrt();
        let mut obs = Jepa1Observation::from_s1(s1);
        obs.features[16] = extra;
        obs
    }

    fn make_record(
        obs: Jepa1Observation,
        next_obs: Jepa1Observation,
        goal_z: [f32; JEPA1_LATENT_DIM],
        action: [f32; 3],
        expert_id: &str,
    ) -> DaggerRecoveryRecord {
        let z_t = encode_obs_to_latent(&obs);
        let next_z = encode_obs_to_latent(&next_obs);
        let mut chunk = Jepa1ActionChunk {
            horizon: JEPA1_CHUNK_LEN,
            action_dim: 3,
            ..Default::default()
        };
        for step_slot in &mut chunk.steps {
            step_slot[0] = action[0];
            step_slot[1] = action[1];
            step_slot[2] = action[2];
        }
        DaggerRecoveryRecord {
            obs_features: obs.sanitized_features(),
            z_t,
            goal_z,
            target_chunk: chunk,
            next_z,
            expert_id: Jepa1ExpertId::new(expert_id),
            nmi_reason: NmiReason::Jepa1ForwardErrorSpike,
        }
    }

    #[test]
    fn jepa1_awake_weights_immutable_and_sleep_torque_cutoff_is_zero() {
        let cfg = Jepa1Config::compact_test();
        let compiler = Jepa1SleepCompiler::default();
        let obs = make_obs(0.6, 0.0, 0.2, 0.0, 0.0);
        let next = make_obs(0.7, 0.0, 0.25, 0.0, 0.0);
        let goal = encode_obs_to_latent(&next);
        let samples = vec![make_record(obs, next, goal, [0.75, 0.0, 0.0], "cruise")];

        let expert = compiler.compile_micro_expert(
            Jepa1ExpertId::new("cruise"),
            &cfg,
            &samples,
            encode_obs_to_latent(&obs),
            goal,
            1,
            42,
        );
        let mut bank = MosaicExpertBank::new(cfg);
        bank.add_or_replace_expert(expert);
        let bank_arc = Arc::new(bank);
        let before_checksum = bank_arc.bank_weights_checksum();

        let mut worker = Jepa1WorkerState::new(Arc::clone(&bank_arc));
        for _ in 0..40 {
            let (out, _, _) = worker.step_once_sync(&obs);
            assert!(!out.sleep_cutoff_zero);
            assert!(out.action[0].abs() > 0.1, "awake expert should emit motor torque");
        }
        let tel = worker.telemetry(false);
        assert!(tel.weights_immutable_awake);
        assert_eq!(tel.weights_checksum, before_checksum);

        // Reject bank swap while awake!
        assert!(worker.install_bank_in_sleep(Arc::clone(&bank_arc), 0, 0).is_err());

        // Sleeping must enforce exact 0.0 actuator torque cutoff and permit atomic swap.
        worker.set_sleeping(true);
        for _ in 0..10 {
            let (out, _, _) = worker.step_once_sync(&obs);
            assert!(out.sleep_cutoff_zero);
            assert!(
                out.action.iter().all(|&a| a == 0.0),
                "sleep torque cutoff violated: {:?}",
                out.action
            );
        }
        assert!(worker.install_bank_in_sleep(bank_arc, 0, 0).is_ok());
    }

    #[test]
    fn jepa1_dormant_runtime_uses_zero_ticks_until_activated() {
        let cfg = Jepa1Config::compact_test();
        let bank = Arc::new(MosaicExpertBank::new(cfg));
        let handle = Jepa1Runtime::spawn(bank, false).expect("spawn dormant jepa1");
        thread::sleep(Duration::from_millis(40));
        let tel = handle.telemetry();
        assert!(tel.dormant);
        assert_eq!(tel.ticks, 0);
        handle.shutdown();
    }

    #[test]
    fn jepa1_mosaic_forked_path_avoids_multimodal_center_averaging() {
        let cfg = Jepa1Config::compact_test();
        let compiler = Jepa1SleepCompiler {
            compile_epochs: 60,
            ..Default::default()
        };

        let obs_left = make_obs(0.5, 0.7, 0.1, 0.2, -1.0);
        let next_left = make_obs(0.6, 0.85, 0.1, 0.3, -1.0);
        let goal_left = encode_obs_to_latent(&next_left);
        let rec_left = vec![make_record(obs_left, next_left, goal_left, [0.5, 0.85, 0.0], "fork_left")];

        let obs_right = make_obs(0.5, -0.7, 0.1, -0.2, 1.0);
        let next_right = make_obs(0.6, -0.85, 0.1, -0.3, 1.0);
        let goal_right = encode_obs_to_latent(&next_right);
        let rec_right = vec![make_record(obs_right, next_right, goal_right, [0.5, -0.85, 0.0], "fork_right")];

        let mut bank = MosaicExpertBank::new(cfg);
        bank.add_or_replace_expert(compiler.compile_micro_expert(
            Jepa1ExpertId::new("fork_left"),
            &cfg,
            &rec_left,
            encode_obs_to_latent(&obs_left),
            goal_left,
            1,
            101,
        ));
        bank.add_or_replace_expert(compiler.compile_micro_expert(
            Jepa1ExpertId::new("fork_right"),
            &cfg,
            &rec_right,
            encode_obs_to_latent(&obs_right),
            goal_right,
            1,
            202,
        ));

        let mut worker = Jepa1WorkerState::new(Arc::new(bank));

        // Left branch must steer strongly left (+y), never average to ~0!
        let (out_l, _, _) = worker.step_once_sync(&obs_left);
        assert_eq!(out_l.dominant_expert.as_str(), "fork_left");
        assert!(out_l.action[1] > 0.35, "expected left steer, got {}", out_l.action[1]);

        // Switch to right branch: ACT ensemble resets immediately and SafetyLayer slew-rate
        // transitions cleanly within 2 ticks to strong right steer (-y) with zero center trap.
        let (out_r1, _, _) = worker.step_once_sync(&obs_right);
        assert_eq!(out_r1.dominant_expert.as_str(), "fork_right");
        let (out_r2, _, _) = worker.step_once_sync(&obs_right);
        assert_eq!(out_r2.dominant_expert.as_str(), "fork_right");
        assert!(
            out_r2.action[1] < -0.35,
            "expected right steer after slew transition, got {}",
            out_r2.action[1]
        );
    }

    #[test]
    fn jepa1_perturbation_nmi_and_dagger_hiro_sleep_distillation_eliminates_nmis() {
        let mut cfg = Jepa1Config::compact_test();
        cfg.nmi_fwd_err_threshold = 0.28;
        cfg.nmi_sustained_ticks = 2;

        let compiler = Jepa1SleepCompiler {
            compile_epochs: 55,
            distill_epochs: 55,
            ..Default::default()
        };

        // Nominal regime: smooth forward cruise.
        let obs_nom = make_obs(0.4, 0.0, 0.3, 0.0, 0.0);
        let next_nom = make_obs(0.5, 0.0, 0.3, 0.0, 0.0);
        let goal_nom = encode_obs_to_latent(&next_nom);
        let anchors = vec![make_record(obs_nom, next_nom, goal_nom, [0.7, 0.0, 0.0], "cruise")];

        let mut bank = MosaicExpertBank::new(cfg);
        bank.goal_codebook.register_entry("cruise_goal", None, goal_nom);
        bank.add_or_replace_expert(compiler.compile_micro_expert(
            Jepa1ExpertId::new("cruise"),
            &cfg,
            &anchors,
            encode_obs_to_latent(&obs_nom),
            goal_nom,
            1,
            77,
        ));

        // Unseen crosswind gust regime: dynamics push sharply sideways!
        let obs_gust = make_obs(-0.6, -0.9, -0.4, 0.85, 1.5);
        let next_gust = make_obs(-0.2, 0.9, 0.5, -0.85, -1.5);
        let goal_gust = encode_obs_to_latent(&next_gust);
        bank.goal_codebook.register_entry("gust_recovery", None, goal_gust);

        let mut worker = Jepa1WorkerState::new(Arc::new(bank.clone()));
        let mut pre_nmis = 0usize;
        for step in 0..8 {
            let cur = if step % 2 == 0 { obs_gust } else { next_gust };
            let (_, nmi, _) = worker.step_once_sync(&cur);
            if let Some(sig) = nmi {
                assert_eq!(sig.reason, NmiReason::Jepa1ForwardErrorSpike);
                pre_nmis += 1;
            }
        }
        assert!(pre_nmis >= 2, "perturbation must trigger forward-error NMI, got {pre_nmis}");

        // Log DAgger recovery + HIRO hindsight segment during JEPA-2 takeover.
        let mut sleep_buf = Jepa1SleepBuffer::default();
        sleep_buf.record_dagger_recovery(make_record(
            obs_gust,
            next_gust,
            goal_gust,
            [0.65, -0.75, 0.0],
            "crosswind_recovery",
        ));
        sleep_buf.record_dagger_recovery(make_record(
            next_gust,
            obs_gust,
            encode_obs_to_latent(&obs_gust),
            [0.65, 0.75, 0.0],
            "crosswind_recovery",
        ));
        sleep_buf.record_hiro_segment(HiroSegment {
            transitions: vec![Jepa1Transition {
                obs_features: obs_gust.sanitized_features(),
                z_t: encode_obs_to_latent(&obs_gust),
                action: [0.65, -0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                next_obs_features: next_gust.sanitized_features(),
                z_next: encode_obs_to_latent(&next_gust),
                goal_z: goal_nom,
                expert_id: Jepa1ExpertId::new("crosswind_recovery"),
            }],
        });

        let (distilled_bank, report) =
            compiler.distill_sleep_updates(&bank, &mut sleep_buf, &anchors, 2);
        assert!(report.accepted, "sleep distillation should pass retention gate: {report:?}");
        assert_eq!(report.rollbacks, 0);
        assert!(report.hiro_samples_relabeled >= 1);
        assert!(distilled_bank.expert_count() == 2);

        // Install distilled bank during sleep and re-test the same gust regime.
        worker.set_sleeping(true);
        worker
            .install_bank_in_sleep(
                Arc::new(distilled_bank),
                sleep_buf.total_dagger_logged,
                sleep_buf.total_hiro_relabeled,
            )
            .expect("sleep swap");
        worker.set_sleeping(false);

        let mut post_nmis = 0usize;
        for step in 0..8 {
            let cur = if step % 2 == 0 { obs_gust } else { next_gust };
            let (_, nmi, _) = worker.step_once_sync(&cur);
            if nmi.is_some() {
                post_nmis += 1;
            }
        }
        assert!(
            post_nmis * 2 <= pre_nmis,
            "expected >=50% NMI reduction after sleep distillation: pre={pre_nmis}, post={post_nmis}"
        );
    }
}
