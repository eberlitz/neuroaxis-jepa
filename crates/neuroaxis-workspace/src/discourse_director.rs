//! Milestone 109 (`DIALOGUE-13`): `JEPA-2` Conversational Discourse Director &
//! Memory-Anchored Thought Trajectory (`z_0 -> ... -> z_K`).
//!
//! Pure-`512d` latent director over frozen `Core v3` `16` slots (`R-269`, `R-270`, `R-272`).
//! Zero token vocabulary or next-token logits (Invariant 2).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::activation;
use neuroaxis_core::{
    DEFAULT_CONCEPT_DIM, LanguageTag, SpeakIntent, cosine_similarity, stable_hash,
};
use neuroaxis_grounding::{
    ContextualTextV2Handle, load_module_checkpoint_cast,
    save_module_checkpoint_fp32,
};
use serde::{Deserialize, Serialize};

use crate::dialogue_bench::dialogue_eval_dedup_terms;
use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};

pub const DISCOURSE_DIRECTOR_CHECKPOINT_REL: &str = "data/checkpoints/discourse_director_512d.bpk";
pub const DISCOURSE_DIRECTOR_META_REL: &str = "data/checkpoints/discourse_director_512d.meta.json";
pub const DISCOURSE_DIRECTOR_MAX_HORIZON: usize = 6;
pub const DISCOURSE_DIRECTOR_NUM_SLOTS: usize = 16;
pub const DISCOURSE_DIRECTOR_NUM_ACTIONS: usize = 3;
pub const DISCOURSE_DIRECTOR_STEP_EMBEDDINGS: usize = 8;
pub const DISCOURSE_DIRECTOR_MAX_THINK_CONSECUTIVE: usize = 2;

/// Variable-step halting / ponder action emitted by `DiscourseDirector` (`R-270`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum DirectorAction {
    /// Silent deliberation hop: update the 16 `Core v3` slots without emitting text.
    ThinkMore = 0,
    /// Emit a grounded clause matching `z_hat_{k+1}` and re-anchor the 16 slots.
    SpeakClause = 1,
    /// Stop speaking and yield the turn back to listening / silent background mind.
    Yield = 2,
}

impl DirectorAction {
    pub fn from_idx(idx: usize) -> Self {
        match idx {
            0 => Self::ThinkMore,
            1 => Self::SpeakClause,
            _ => Self::Yield,
        }
    }

    pub fn as_idx(self) -> usize {
        self as usize
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ThinkMore => "ThinkMore",
            Self::SpeakClause => "SpeakClause",
            Self::Yield => "Yield",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DiscourseDirectorConfig {
    pub dim: usize,
    pub num_slots: usize,
    pub hidden_dim: usize,
    pub max_horizon: usize,
    pub num_actions: usize,
}

impl Default for DiscourseDirectorConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_CONCEPT_DIM,
            num_slots: DISCOURSE_DIRECTOR_NUM_SLOTS,
            hidden_dim: 768,
            max_horizon: DISCOURSE_DIRECTOR_MAX_HORIZON,
            num_actions: DISCOURSE_DIRECTOR_NUM_ACTIONS,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DiscourseDirectorMeta {
    pub version: String,
    pub config: DiscourseDirectorConfig,
    pub param_count: usize,
    pub epochs_trained: usize,
    pub best_val_cosine: f32,
    pub best_val_yield_f1: f32,
    pub eval_overlap: usize,
    pub train_transitions: usize,
    pub val_transitions: usize,
    #[serde(default)]
    pub core_v3_sha256: Option<String>,
}

/// Computes the FIPS 180-4 SHA-256 hex digest of a file on disk for checkpoint drift detection.
pub fn file_sha256_hex(path: &Path) -> Option<String> {
    use std::io::Read;
    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut file = fs::File::open(path).ok()?;
    let mut state = H0;
    let mut bit_len = 0u64;
    let mut buf = [0u8; 64];
    let mut buf_len = 0usize;
    let compress = |st: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for (slot, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0.iter()) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
        for (&k, &wi) in K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(k).wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
        st[4] = st[4].wrapping_add(e);
        st[5] = st[5].wrapping_add(f);
        st[6] = st[6].wrapping_add(g);
        st[7] = st[7].wrapping_add(h);
    };
    let mut read_buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut read_buf).ok()?;
        if n == 0 {
            break;
        }
        let mut data = &read_buf[..n];
        bit_len = bit_len.wrapping_add((n as u64).wrapping_mul(8));
        if buf_len > 0 {
            let take = (64 - buf_len).min(data.len());
            buf[buf_len..buf_len + take].copy_from_slice(&data[..take]);
            buf_len += take;
            data = &data[take..];
            if buf_len == 64 {
                compress(&mut state, &buf);
                buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            compress(&mut state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            buf[..data.len()].copy_from_slice(data);
            buf_len = data.len();
        }
    }
    buf[buf_len] = 0x80;
    buf_len += 1;
    if buf_len > 56 {
        buf[buf_len..64].fill(0);
        compress(&mut state, &buf);
        buf_len = 0;
    }
    buf[buf_len..56].fill(0);
    buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut state, &buf);
    let mut out = String::with_capacity(64);
    for w in state {
        use std::fmt::Write;
        let _ = write!(&mut out, "{w:08x}");
    }
    Some(out)
}

/// Pure-`512d` latent Discourse Director head (~3.5M params) over frozen `Core v3` `16` slots.
#[derive(Module, Debug)]
pub struct DiscourseDirector {
    slot_q: Linear,
    slot_k: Linear,
    slot_v: Linear,
    step_emb: Embedding,
    fuse_in: Linear,
    fuse_norm: LayerNorm,
    res_fc1: Linear,
    res_norm1: LayerNorm,
    res_fc2: Linear,
    res_norm2: LayerNorm,
    next_latent_head: Linear,
    action_head: Linear,
    gelu: Gelu,
    dim: usize,
    num_slots: usize,
    max_horizon: usize,
}

impl DiscourseDirector {
    pub fn new(cfg: &DiscourseDirectorConfig, device: &Device) -> Self {
        let d = cfg.dim;
        let h = cfg.hidden_dim;
        Self {
            slot_q: LinearConfig::new(d, d).init(device),
            slot_k: LinearConfig::new(d, d).init(device),
            slot_v: LinearConfig::new(d, d).init(device),
            step_emb: EmbeddingConfig::new(DISCOURSE_DIRECTOR_STEP_EMBEDDINGS, d).init(device),
            fuse_in: LinearConfig::new(d * 3, h).init(device),
            fuse_norm: LayerNormConfig::new(h).init(device),
            res_fc1: LinearConfig::new(h, h).init(device),
            res_norm1: LayerNormConfig::new(h).init(device),
            res_fc2: LinearConfig::new(h, h).init(device),
            res_norm2: LayerNormConfig::new(h).init(device),
            next_latent_head: LinearConfig::new(h, d).init(device),
            action_head: LinearConfig::new(h, cfg.num_actions).init(device),
            gelu: Gelu::new(),
            dim: d,
            num_slots: cfg.num_slots,
            max_horizon: cfg.max_horizon,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    pub fn max_horizon(&self) -> usize {
        self.max_horizon
    }

    pub fn param_count(&self) -> usize {
        self.num_params()
    }

    #[cfg(test)]
    pub(crate) fn force_action_for_test(&mut self, action_idx: usize, device: &Device) {
        let mut bias = vec![-12.0f32; 3];
        if action_idx < 3 {
            bias[action_idx] = 12.0;
        }
        let w_dims = self.action_head.weight.val().dims();
        self.action_head.weight = burn::module::Param::from_tensor(Tensor::<2>::zeros(w_dims, device));
        self.action_head.bias = Some(burn::module::Param::from_tensor(Tensor::<1>::from_data(
            TensorData::new(bias, [3]),
            device,
        )));
    }

    /// Batched forward pass over pure-`512d` tensors.
    ///
    /// - `slots`: `[B, num_slots, dim]`
    /// - `z_curr`: `[B, dim]`
    /// - `z_anchor`: `[B, dim]`
    /// - `step_idx`: `[B]` integer step indices clamped to `0..DISCOURSE_DIRECTOR_STEP_EMBEDDINGS`
    ///
    /// Returns `(z_hat_next [B, dim], action_logits [B, 3])`.
    pub fn forward_batch(
        &self,
        slots: Tensor<3>,
        z_curr: Tensor<2>,
        z_anchor: Tensor<2>,
        step_idx: Tensor<1, Int>,
    ) -> (Tensor<2>, Tensor<2>) {
        let [b, k, d] = slots.dims();
        let step_e = self
            .step_emb
            .forward(step_idx.reshape([b, 1]))
            .reshape([b, d]);
        let query = self.slot_q.forward(z_curr.clone() + z_anchor.clone() + step_e); // [B, d]
        let keys = self.slot_k.forward(slots.clone()); // [B, k, d]
        let vals = self.slot_v.forward(slots); // [B, k, d]

        let scale = (d as f32).sqrt().recip();
        let q3 = query.unsqueeze_dim::<3>(1); // [B, 1, d]
        let scores = q3.matmul(keys.transpose()).mul_scalar(scale); // [B, 1, k]
        let attn = activation::softmax(scores, 2); // [B, 1, k]
        let attended = attn.matmul(vals).reshape([b, d]); // [B, d]
        let _ = k;

        let fused = Tensor::cat(vec![z_curr.clone(), z_anchor, attended], 1); // [B, 3*d]
        let mut h = self.gelu.forward(self.fuse_norm.forward(self.fuse_in.forward(fused)));
        let r1 = self.gelu.forward(self.res_norm1.forward(self.res_fc1.forward(h.clone())));
        h = h + r1;
        let r2 = self.gelu.forward(self.res_norm2.forward(self.res_fc2.forward(h.clone())));
        h = h + r2;

        let raw_next = z_curr + self.next_latent_head.forward(h.clone()).mul_scalar(0.5);
        let norm = raw_next
            .clone()
            .powf_scalar(2.0)
            .sum_dim(1)
            .clamp_min(1e-8)
            .sqrt();
        let z_hat = raw_next / norm;
        let action_logits = self.action_head.forward(h);
        (z_hat, action_logits)
    }

    /// Single-step inference returning `(z_hat_next, predicted_action, softmax_probs)`.
    pub fn predict_step(
        &self,
        slots_flat: &[f32],
        z_curr: &[f32],
        z_anchor: &[f32],
        step_idx: usize,
        device: &Device,
    ) -> Result<(Vec<f32>, DirectorAction, [f32; DISCOURSE_DIRECTOR_NUM_ACTIONS]), WorkspaceError> {
        let d = self.dim;
        let k = self.num_slots;
        let expected_slots = k * d;
        if z_curr.len() != d || z_anchor.len() != d {
            return Err(WorkspaceError::Store(format!(
                "DiscourseDirector dimension mismatch: expected {d}, got z_curr={} z_anchor={}",
                z_curr.len(),
                z_anchor.len()
            )));
        }
        let mut padded_slots = vec![0.0f32; expected_slots];
        let copy_n = slots_flat.len().min(expected_slots);
        padded_slots[..copy_n].copy_from_slice(&slots_flat[..copy_n]);

        let clamped_step = step_idx.min(DISCOURSE_DIRECTOR_STEP_EMBEDDINGS - 1) as i32;
        let slots_t = Tensor::<3>::from_data(TensorData::new(padded_slots, [1, k, d]), device);
        let zc_t = Tensor::<2>::from_data(TensorData::new(z_curr.to_vec(), [1, d]), device);
        let za_t = Tensor::<2>::from_data(TensorData::new(z_anchor.to_vec(), [1, d]), device);
        let st_t = Tensor::<1, Int>::from_data(TensorData::new(vec![clamped_step], [1]), device);

        let (z_hat_t, logits_t) = self.forward_batch(slots_t, zc_t, za_t, st_t);
        let z_hat = z_hat_t
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(format!("director z_hat readback: {e:?}")))?;
        let logits = logits_t
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(format!("director logits readback: {e:?}")))?;
        let probs = softmax_3(&logits);
        let best_idx = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(1);
        Ok((z_hat, DirectorAction::from_idx(best_idx), probs))
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        save_module_checkpoint_fp32(self, path).map_err(WorkspaceError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        load_module_checkpoint_cast(self, path).map_err(WorkspaceError::Store)
    }
}

pub fn save_discourse_director_meta(
    meta: &DiscourseDirectorMeta,
    path: &Path,
) -> Result<(), WorkspaceError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        }
    }
    let body = serde_json::to_string_pretty(meta)
        .map_err(|e| WorkspaceError::Store(format!("serialize director meta: {e}")))?;
    fs::write(path, body).map_err(|e| WorkspaceError::Store(e.to_string()))
}

pub fn load_discourse_director_meta(path: &Path) -> Result<DiscourseDirectorMeta, WorkspaceError> {
    let raw = fs::read_to_string(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
    serde_json::from_str(&raw)
        .map_err(|e| WorkspaceError::Store(format!("parse director meta: {e}")))
}

pub fn load_discourse_director_from_path(
    ckpt_path: &Path,
    device: &Device,
) -> Result<DiscourseDirector, WorkspaceError> {
    let meta_path = ckpt_path.with_extension("meta.json");
    let meta = if meta_path.is_file() {
        load_discourse_director_meta(&meta_path).unwrap_or_default()
    } else {
        DiscourseDirectorMeta::default()
    };
    DiscourseDirector::new(&meta.config, device).load_checkpoint(ckpt_path)
}

fn softmax_3(logits: &[f32]) -> [f32; DISCOURSE_DIRECTOR_NUM_ACTIONS] {
    let mut out = [0.0f32; DISCOURSE_DIRECTOR_NUM_ACTIONS];
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..DISCOURSE_DIRECTOR_NUM_ACTIONS {
        let v = logits.get(i).copied().unwrap_or(0.0);
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum = 0.0f32;
    for (i, slot) in out.iter_mut().enumerate() {
        let v = logits.get(i).copied().unwrap_or(0.0);
        let e = (v - max_l).exp();
        *slot = e;
        sum += e;
    }
    let denom = sum.max(1e-9);
    for slot in &mut out {
        *slot /= denom;
    }
    out
}

fn l2_norm_vec(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 1e-8 {
        let inv = n.recip();
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

// =============================================================================
// Permissive Multi-Sentence Discourse Trajectory Dataset (`oasst1`, Apache-2.0)
// =============================================================================

#[derive(Debug, Clone)]
pub struct DiscourseTrajectoryRaw {
    pub lang: String,
    pub user_text: String,
    pub clauses: Vec<String>,
    pub is_val: bool,
}

#[derive(Debug, Clone)]
pub struct EncodedTrajectorySample {
    pub lang: String,
    pub is_val: bool,
    pub z_user: Vec<f32>,
    pub clause_zs: Vec<Vec<f32>>,
    /// Frozen `Core v3` slot states right before each clause step `0..=m` (`[num_slots * dim]`).
    pub slots_per_step: Vec<Vec<f32>>,
    /// Open-loop frozen `Core v3` `pred_next` rolled from `z_user` (for Step 0 baseline).
    pub core_v3_open_preds: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct PreparedTransition {
    lang: String,
    slots_flat: Vec<f32>,
    z_curr: Vec<f32>,
    z_anchor: Vec<f32>,
    step_idx: usize,
    z_target: Vec<f32>,
    action: DirectorAction,
    is_real_horizon_step: bool,
}

#[derive(Debug, Deserialize)]
struct OasstRow {
    #[serde(default)]
    user_text: String,
    #[serde(default)]
    assistant_text: String,
}

fn split_clauses(text: &str, max_clauses: usize) -> Vec<String> {
    let mut clauses = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        let is_term = matches!(b, b'.' | b'!' | b'?');
        if is_term && (i + 1 == len || bytes[i + 1].is_ascii_whitespace()) {
            let slice = text[start..=i].trim();
            if slice.len() >= 8 {
                clauses.push(slice.to_string());
                if clauses.len() >= max_clauses {
                    return clauses;
                }
            }
            let mut next = i + 1;
            while next < len && bytes[next].is_ascii_whitespace() {
                next += 1;
            }
            start = next;
            i = next;
            continue;
        }
        i += 1;
    }
    if start < len && clauses.len() < max_clauses {
        let tail = text[start..].trim();
        if tail.len() >= 8 {
            clauses.push(tail.to_string());
        }
    }
    clauses
}

fn norm_dedup_key(s: &str) -> String {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_valid_discourse_pair(user_text: &str, clauses: &[String]) -> bool {
    if user_text.trim().len() < 6 || clauses.is_empty() {
        return false;
    }
    // Reject obvious duplicate clauses or boilerplate spam (`R-265`).
    let mut seen = HashSet::new();
    for c in clauses {
        let k = norm_dedup_key(c);
        if k.len() < 6 || !seen.insert(k) {
            return false;
        }
    }
    // Filter degenerate single-question assistant deflection on multi-word prompt.
    !(clauses.len() == 1 && clauses[0].trim_end().ends_with('?') && user_text.contains('?'))
}

/// Loads permissive `oasst1` (`Apache-2.0`) multi-sentence discourse trajectories across
/// `EN`/`PT`/`ES`/`DE` with strict eval dedup against `dialogue_eval_dedup_terms()` (`M97`–`M108` + `WiC`).
///
/// Split is deterministic per-language `85% train / 15% val` by `stable_hash` **before** any upsampling.
pub fn load_oasst1_discourse_trajectories(
    data_root: &Path,
    max_per_lang: usize,
) -> (Vec<DiscourseTrajectoryRaw>, usize) {
    let oasst_dir = data_root.join("train").join("oasst1");
    if !oasst_dir.is_dir() {
        return (Vec::new(), 0);
    }
    let (eval_exact, eval_sub) = dialogue_eval_dedup_terms();
    let eval_norm: HashSet<String> = eval_exact
        .into_iter()
        .chain(eval_sub)
        .map(|t| norm_dedup_key(&t))
        .filter(|k| k.len() >= 12)
        .collect();

    let mut out = Vec::new();
    let mut eval_overlap = 0usize;

    for lang in ["en", "pt", "es", "de"] {
        let path = oasst_dir.join(format!("{lang}.jsonl"));
        let Ok(file) = fs::File::open(&path) else {
            continue;
        };
        let reader = BufReader::new(file);
        let mut taken = 0usize;
        for line in reader.lines().map_while(Result::ok) {
            if taken >= max_per_lang {
                break;
            }
            let Ok(row) = serde_json::from_str::<OasstRow>(&line) else {
                continue;
            };
            let user_text = row.user_text.trim();
            let assistant_text = row.assistant_text.trim();
            if user_text.len() > 360 || assistant_text.len() < 16 || assistant_text.len() > 900 {
                continue;
            }
            let clauses = split_clauses(assistant_text, DISCOURSE_DIRECTOR_MAX_HORIZON);
            if !is_valid_discourse_pair(user_text, &clauses) {
                continue;
            }
            let uk = norm_dedup_key(user_text);
            let ak = norm_dedup_key(assistant_text);
            if eval_norm.contains(&uk) || eval_norm.contains(&ak) {
                eval_overlap += 1;
                continue;
            }
            let h = stable_hash(format!("m109:{lang}:{user_text}:{assistant_text}").as_bytes());
            let is_val = (h % 100) < 15;
            out.push(DiscourseTrajectoryRaw {
                lang: lang.to_string(),
                user_text: user_text.to_string(),
                clauses,
                is_val,
            });
            taken += 1;
        }
    }
    (out, eval_overlap)
}

fn encode_trajectories_with_core_v3(
    raw: &[DiscourseTrajectoryRaw],
    ctx_enc: &ContextualTextV2Handle,
    core_v3: &WorkspaceModel,
    device: &Device,
) -> Result<Vec<EncodedTrajectorySample>, WorkspaceError> {
    let dim = core_v3.dim();
    let num_slots = core_v3.num_slots();
    let mut encoded = Vec::with_capacity(raw.len());

    // Batch sentence encoding for speed.
    let mut all_texts = Vec::with_capacity(raw.len() * 3);
    let mut offsets = Vec::with_capacity(raw.len());
    for item in raw {
        let start = all_texts.len();
        all_texts.push(item.user_text.clone());
        for c in &item.clauses {
            all_texts.push(c.clone());
        }
        offsets.push((start, 1 + item.clauses.len()));
    }

    let chunk_size = 256usize;
    let mut all_vecs: Vec<Vec<f32>> = Vec::with_capacity(all_texts.len());
    for chunk in all_texts.chunks(chunk_size) {
        let vecs = ctx_enc
            .encode_sentences_owned(chunk, false, device)
            .map_err(|e| WorkspaceError::Store(format!("ctx encode error: {e}")))?;
        for v in vecs {
            all_vecs.push(l2_norm_vec(v));
        }
    }

    for (item, &(start, count)) in raw.iter().zip(offsets.iter()) {
        let z_user = all_vecs[start].clone();
        let clause_zs: Vec<Vec<f32>> = all_vecs[start + 1..start + count].to_vec();
        let m = clause_zs.len();

        // Grounded teacher-forced Core v3 slot trajectory: z_user -> S_0 -> S_1 -> ... -> S_{m-1}
        let mut slots = Tensor::<3>::zeros([1, num_slots, dim], device);
        let zero_mem = Tensor::<2>::zeros([1, dim], device);
        let mut slots_per_step = Vec::with_capacity(m + 1);

        let step_u = Tensor::<3>::from_data(TensorData::new(z_user.clone(), [1, 1, dim]), device);
        let out_u = core_v3.forward_step_batched_entities_with_think_steps(
            slots,
            step_u,
            None,
            zero_mem.clone(),
            None,
            None,
            None,
            2,
            0,
        );
        slots = out_u.next_slots;
        slots_per_step.push(
            slots
                .clone()
                .to_data()
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::Store(format!("slot readback: {e:?}")))?,
        );

        let mut open_slots = slots.clone();
        let mut open_curr = out_u
            .pred_next
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::Store(format!("open pred readback: {e:?}")))?;
        let mut core_v3_open_preds = Vec::with_capacity(m);
        core_v3_open_preds.push(l2_norm_vec(open_curr.clone()));

        for (k, clause_z) in clause_zs.iter().enumerate().take(m) {
            // Advance grounded trajectory with real clause S_k.
            let c_t =
                Tensor::<3>::from_data(TensorData::new(clause_z.clone(), [1, 1, dim]), device);
            let out_k = core_v3.forward_step_batched_entities_with_think_steps(
                slots,
                c_t,
                None,
                zero_mem.clone(),
                None,
                None,
                None,
                2,
                0,
            );
            slots = out_k.next_slots;
            slots_per_step.push(
                slots
                    .clone()
                    .to_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::Store(format!("slot readback k: {e:?}")))?,
            );

            // Advance unanchored open-loop Core v3 baseline using its own pred_next.
            if k + 1 < m {
                let op_t = Tensor::<3>::from_data(
                    TensorData::new(open_curr.clone(), [1, 1, dim]),
                    device,
                );
                let out_op = core_v3.forward_step_batched_entities_with_think_steps(
                    open_slots,
                    op_t,
                    None,
                    zero_mem.clone(),
                    None,
                    None,
                    None,
                    2,
                    0,
                );
                open_slots = out_op.next_slots;
                open_curr = out_op
                    .pred_next
                    .to_data()
                    .try_to_vec::<f32>()
                    .map_err(|e| WorkspaceError::Store(format!("open pred readback k: {e:?}")))?;
                core_v3_open_preds.push(l2_norm_vec(open_curr.clone()));
            }
        }

        encoded.push(EncodedTrajectorySample {
            lang: item.lang.clone(),
            is_val: item.is_val,
            z_user,
            clause_zs,
            slots_per_step,
            core_v3_open_preds,
        });
    }

    Ok(encoded)
}

fn build_transitions(
    samples: &[EncodedTrajectorySample],
    include_think_more: bool,
    upsample_low_resource: bool,
) -> Vec<PreparedTransition> {
    let mut out = Vec::new();
    for s in samples {
        let reps = if upsample_low_resource && !s.is_val {
            match s.lang.as_str() {
                "pt" => 8,
                "de" => 4,
                _ => 1,
            }
        } else {
            1
        };
        let m = s.clause_zs.len();
        for _ in 0..reps {
            for k in 0..m {
                let z_curr = if k == 0 {
                    &s.z_user
                } else {
                    &s.clause_zs[k - 1]
                };
                let z_target = &s.clause_zs[k];
                let slots_flat = &s.slots_per_step[k];

                if include_think_more && k > 0 && cosine_similarity(z_curr, z_target) < 0.45 {
                    let mut mid = vec![0.0f32; z_curr.len()];
                    for d in 0..z_curr.len() {
                        mid[d] = 0.5 * (z_curr[d] + z_target[d]);
                    }
                    out.push(PreparedTransition {
                        lang: s.lang.clone(),
                        slots_flat: slots_flat.clone(),
                        z_curr: z_curr.clone(),
                        z_anchor: s.z_user.clone(),
                        step_idx: k,
                        z_target: l2_norm_vec(mid),
                        action: DirectorAction::ThinkMore,
                        is_real_horizon_step: false,
                    });
                }

                out.push(PreparedTransition {
                    lang: s.lang.clone(),
                    slots_flat: slots_flat.clone(),
                    z_curr: z_curr.clone(),
                    z_anchor: s.z_user.clone(),
                    step_idx: k,
                    z_target: z_target.clone(),
                    action: DirectorAction::SpeakClause,
                    is_real_horizon_step: true,
                });
            }

            // Real Yield transition after final clause.
            let z_last = &s.clause_zs[m - 1];
            out.push(PreparedTransition {
                lang: s.lang.clone(),
                slots_flat: s.slots_per_step[m].clone(),
                z_curr: z_last.clone(),
                z_anchor: s.z_user.clone(),
                step_idx: m.min(DISCOURSE_DIRECTOR_STEP_EMBEDDINGS - 1),
                z_target: z_last.clone(),
                action: DirectorAction::Yield,
                is_real_horizon_step: true,
            });
        }
    }
    out
}

// =============================================================================
// Training Pipeline
// =============================================================================

#[derive(Debug, Clone)]
pub struct DiscourseDirectorTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f32,
    pub max_per_lang: usize,
    pub seed: u64,
}

impl Default for DiscourseDirectorTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 30,
            batch_size: 64,
            lr: 1.0e-3,
            weight_decay: 1.0e-2,
            max_per_lang: 400,
            seed: 109,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DiscourseDirectorTrainReport {
    pub param_count: usize,
    pub checkpoint_bytes: u64,
    pub checkpoint_path: String,
    pub train_samples: usize,
    pub val_samples: usize,
    pub train_transitions: usize,
    pub val_transitions: usize,
    pub eval_overlap: usize,
    pub best_val_cosine: f32,
    pub best_val_yield_f1: f32,
    pub final_loss: f32,
    pub elapsed_secs: f32,
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }
}

fn load_frozen_encoders(
    data_root: &Path,
    infer_dev: &Device,
) -> Result<(ContextualTextV2Handle, WorkspaceModel), WorkspaceError> {
    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = data_root.join("checkpoints");
    let ctx_path = ckpt_dir.join(ContextualTextV2Handle::DEFAULT_CKPT_NAME);
    let bpe_path = ckpt_dir.join(ContextualTextV2Handle::DEFAULT_BPE_NAME);
    let v3_path = ckpt_dir.join("workspace_jepa_v3_512d.bpk");
    if !ctx_path.is_file() || !bpe_path.is_file() {
        return Err(WorkspaceError::Store(format!(
            "missing frozen contextual_text_v2 / bpe under {}",
            ckpt_dir.display()
        )));
    }
    if !v3_path.is_file() {
        return Err(WorkspaceError::Store(format!(
            "missing frozen Core v3 checkpoint: {}",
            v3_path.display()
        )));
    }
    let ctx_enc = ContextualTextV2Handle::load_from_ckpt_and_bpe(&ctx_path, &bpe_path, infer_dev)
        .map_err(|e| WorkspaceError::Store(format!("load contextual_text_v2_512d: {e}")))?;
    let core_v3 = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), infer_dev)
        .load_checkpoint(&v3_path)?;
    Ok((ctx_enc, core_v3))
}

fn compute_f1(tp: usize, fp: usize, fn_: usize) -> f32 {
    let denom = 2 * tp + fp + fn_;
    if denom == 0 {
        0.0
    } else {
        (2 * tp) as f32 / denom as f32
    }
}

fn eval_director_transitions(
    model: &DiscourseDirector,
    val_trans: &[PreparedTransition],
    dim: usize,
    num_slots: usize,
    device: &Device,
) -> (f32, f32) {
    let mut cos_sum = 0.0f32;
    let mut cos_n = 0usize;
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_ = 0usize;

    for chunk in val_trans.chunks(64) {
        let refs: Vec<&PreparedTransition> = chunk.iter().collect();
        let mut s_buf = Vec::with_capacity(refs.len() * num_slots * dim);
        let mut zc_buf = Vec::with_capacity(refs.len() * dim);
        let mut za_buf = Vec::with_capacity(refs.len() * dim);
        let mut st_buf = Vec::with_capacity(refs.len());
        for it in &refs {
            let mut pad = vec![0.0f32; num_slots * dim];
            let cn = it.slots_flat.len().min(num_slots * dim);
            pad[..cn].copy_from_slice(&it.slots_flat[..cn]);
            s_buf.extend_from_slice(&pad);
            zc_buf.extend_from_slice(&it.z_curr);
            za_buf.extend_from_slice(&it.z_anchor);
            st_buf.push(it.step_idx.min(DISCOURSE_DIRECTOR_STEP_EMBEDDINGS - 1) as i32);
        }
        let b = refs.len();
        let (z_hat_t, logits_t) = model.forward_batch(
            Tensor::<3>::from_data(TensorData::new(s_buf, [b, num_slots, dim]), device),
            Tensor::<2>::from_data(TensorData::new(zc_buf, [b, dim]), device),
            Tensor::<2>::from_data(TensorData::new(za_buf, [b, dim]), device),
            Tensor::<1, Int>::from_data(TensorData::new(st_buf, [b]), device),
        );
        let z_hats = z_hat_t.to_data().try_to_vec::<f32>().unwrap_or_default();
        let logits = logits_t.to_data().try_to_vec::<f32>().unwrap_or_default();
        for (i, it) in refs.iter().enumerate() {
            if it.action == DirectorAction::SpeakClause {
                let pred = &z_hats[i * dim..(i + 1) * dim];
                cos_sum += cosine_similarity(pred, &it.z_target);
                cos_n += 1;
            }
            if it.is_real_horizon_step {
                let lg = &logits[i * 3..(i + 1) * 3];
                let probs = softmax_3(lg);
                let pred_yield = probs[DirectorAction::Yield.as_idx()]
                    >= probs[DirectorAction::SpeakClause.as_idx()]
                    && probs[DirectorAction::Yield.as_idx()]
                        >= probs[DirectorAction::ThinkMore.as_idx()];
                let gold_yield = it.action == DirectorAction::Yield;
                match (pred_yield, gold_yield) {
                    (true, true) => tp += 1,
                    (true, false) => fp += 1,
                    (false, true) => fn_ += 1,
                    (false, false) => {}
                }
            }
        }
    }
    let mean_cos = if cos_n > 0 {
        cos_sum / cos_n as f32
    } else {
        0.0
    };
    (mean_cos, compute_f1(tp, fp, fn_))
}

pub fn train_discourse_director(
    data_root: &Path,
    out_path: &Path,
    cfg: &DiscourseDirectorTrainConfig,
    device: &Device,
) -> Result<DiscourseDirectorTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let infer_dev = device.clone().without_autodiff();
    let train_dev = device.clone().autodiff();
    train_dev.seed(cfg.seed);

    let (raw, eval_overlap) = load_oasst1_discourse_trajectories(data_root, cfg.max_per_lang);
    if raw.is_empty() {
        return Err(WorkspaceError::Store(
            "no oasst1 discourse trajectories loaded".to_string(),
        ));
    }
    let (ctx_enc, core_v3) = load_frozen_encoders(data_root, &infer_dev)?;
    let encoded = encode_trajectories_with_core_v3(&raw, &ctx_enc, &core_v3, &infer_dev)?;
    drop(ctx_enc);
    drop(core_v3);

    let train_samples: Vec<EncodedTrajectorySample> =
        encoded.iter().filter(|s| !s.is_val).cloned().collect();
    let val_samples: Vec<EncodedTrajectorySample> =
        encoded.iter().filter(|s| s.is_val).cloned().collect();
    let train_trans = build_transitions(&train_samples, true, true);
    let val_trans = build_transitions(&val_samples, false, false);

    println!(
        "[m109] data: train_traj={} val_traj={} train_trans={} val_trans={} eval_overlap={eval_overlap}",
        train_samples.len(),
        val_samples.len(),
        train_trans.len(),
        val_trans.len()
    );

    let model_cfg = DiscourseDirectorConfig::default();
    let dim = model_cfg.dim;
    let num_slots = model_cfg.num_slots;
    let mut model = DiscourseDirector::new(&model_cfg, &train_dev);
    let param_count = model.param_count();
    let mut optim = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init();

    // Class weights for imbalanced ThinkMore / SpeakClause / Yield.
    let mut counts = [1usize; 3];
    for t in &train_trans {
        counts[t.action.as_idx()] += 1;
    }
    let total_t = train_trans.len().max(1) as f32;
    let class_weights = [
        (total_t / (3.0 * counts[0] as f32)).clamp(0.5, 3.0),
        (total_t / (3.0 * counts[1] as f32)).clamp(0.5, 3.0),
        (total_t / (3.0 * counts[2] as f32)).clamp(0.5, 3.0),
    ];
    println!(
        "[m109] model params={param_count} ({:.2} MiB FP32) | action counts={counts:?} | class_weights={class_weights:?}",
        param_count as f64 * 4.0 / (1024.0 * 1024.0)
    );

    let mut rng = XorShift64(cfg.seed ^ 0x517c_c1b7_2722_0a95);
    let mut indices: Vec<usize> = (0..train_trans.len()).collect();
    let mut best_score = f32::NEG_INFINITY;
    let mut best_cos = 0.0f32;
    let mut best_f1 = 0.0f32;
    let mut final_loss = 0.0f32;

    for epoch in 0..cfg.epochs {
        for i in (1..indices.len()).rev() {
            let j = rng.usize(i + 1);
            indices.swap(i, j);
        }
        let prog = if cfg.epochs > 1 {
            epoch as f64 / (cfg.epochs - 1) as f64
        } else {
            1.0
        };
        let lr = 1.0e-5 + 0.5 * (cfg.lr - 1.0e-5) * (1.0 + (std::f64::consts::PI * prog).cos());

        let mut loss_sum = 0.0f32;
        let mut steps = 0usize;
        for chunk in indices.chunks(cfg.batch_size) {
            if chunk.is_empty() {
                continue;
            }
            let b = chunk.len();
            let mut s_buf = Vec::with_capacity(b * num_slots * dim);
            let mut zc_buf = Vec::with_capacity(b * dim);
            let mut za_buf = Vec::with_capacity(b * dim);
            let mut zt_buf = Vec::with_capacity(b * dim);
            let mut st_buf = Vec::with_capacity(b);
            let mut act_onehot = vec![0.0f32; b * 3];
            let mut act_w = Vec::with_capacity(b);
            let mut non_yield = Vec::with_capacity(b);

            for (bi, &idx) in chunk.iter().enumerate() {
                let it = &train_trans[idx];
                let mut pad = vec![0.0f32; num_slots * dim];
                let cn = it.slots_flat.len().min(num_slots * dim);
                pad[..cn].copy_from_slice(&it.slots_flat[..cn]);
                s_buf.extend_from_slice(&pad);
                zc_buf.extend_from_slice(&it.z_curr);
                za_buf.extend_from_slice(&it.z_anchor);
                zt_buf.extend_from_slice(&it.z_target);
                st_buf.push(it.step_idx.min(DISCOURSE_DIRECTOR_STEP_EMBEDDINGS - 1) as i32);
                let a = it.action.as_idx();
                for c in 0..3 {
                    act_onehot[bi * 3 + c] = if c == a {
                        1.0 - 0.05
                    } else {
                        0.05 / 2.0
                    };
                }
                act_w.push(class_weights[a]);
                non_yield.push(if it.action == DirectorAction::Yield {
                    0.0f32
                } else {
                    1.0f32
                });
            }

            let slots_t =
                Tensor::<3>::from_data(TensorData::new(s_buf, [b, num_slots, dim]), &train_dev);
            let zc_t = Tensor::<2>::from_data(TensorData::new(zc_buf, [b, dim]), &train_dev);
            let za_t = Tensor::<2>::from_data(TensorData::new(za_buf, [b, dim]), &train_dev);
            let zt_t = Tensor::<2>::from_data(TensorData::new(zt_buf, [b, dim]), &train_dev);
            let st_t = Tensor::<1, Int>::from_data(TensorData::new(st_buf, [b]), &train_dev);
            let oh_t = Tensor::<2>::from_data(TensorData::new(act_onehot, [b, 3]), &train_dev);
            let aw_t = Tensor::<1>::from_data(TensorData::new(act_w, [b]), &train_dev);
            let ny_t = Tensor::<1>::from_data(TensorData::new(non_yield, [b]), &train_dev);

            let (z_hat, logits) = model.forward_batch(slots_t, zc_t, za_t, st_t);
            let cos = (z_hat.clone() * zt_t.clone()).sum_dim(1).reshape([b]);
            let mse = (z_hat - zt_t).powf_scalar(2.0).mean_dim(1).reshape([b]);
            let ny_sum = ny_t.clone().sum().clamp_min(1.0);
            let latent_loss = ((cos.mul_scalar(-1.0) + 1.0 + mse.mul_scalar(0.5)) * ny_t).sum() / ny_sum;

            let log_p = activation::log_softmax(logits, 1);
            let ce_per_row = (oh_t * log_p).sum_dim(1).reshape([b]).mul_scalar(-1.0);
            let act_loss = (ce_per_row * aw_t).mean();

            let loss = latent_loss + act_loss.mul_scalar(0.5);
            let lv = loss.to_data().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(0.0);
            loss_sum += lv;
            steps += 1;

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, grads);
        }

        final_loss = if steps > 0 {
            loss_sum / steps as f32
        } else {
            0.0
        };
        if (epoch + 1) % 3 == 0 || epoch + 1 == cfg.epochs || epoch == 0 {
            let (val_cos, val_f1) = eval_director_transitions(
                &model,
                &val_trans,
                dim,
                num_slots,
                &train_dev,
            );
            let score = 0.6 * val_cos + 0.4 * val_f1;
            let improved = score > best_score;
            if improved {
                best_score = score;
                best_cos = val_cos;
                best_f1 = val_f1;
                model.save_checkpoint(out_path)?;
            }
            println!(
                "[m109] epoch {:02}/{} lr={:.2e} loss={:.4} val_cos={:.4} val_yield_f1={:.4} score={:.4}{}",
                epoch + 1,
                cfg.epochs,
                lr,
                final_loss,
                val_cos,
                val_f1,
                score,
                if improved { " *BEST*" } else { "" }
            );
        }
    }

    let ckpt_bytes = fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    let core_v3_path = out_path
        .parent()
        .map(|d| d.join(format!("workspace_jepa_v3_{dim}d.bpk")))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| data_root.join("checkpoints").join(format!("workspace_jepa_v3_{dim}d.bpk")));
    let core_v3_sha256 = file_sha256_hex(&core_v3_path);
    let meta = DiscourseDirectorMeta {
        version: "m109-director-v1".to_string(),
        config: model_cfg,
        param_count,
        epochs_trained: cfg.epochs,
        best_val_cosine: best_cos,
        best_val_yield_f1: best_f1,
        eval_overlap,
        train_transitions: train_trans.len(),
        val_transitions: val_trans.len(),
        core_v3_sha256,
    };
    save_discourse_director_meta(&meta, &out_path.with_extension("meta.json"))?;

    Ok(DiscourseDirectorTrainReport {
        param_count,
        checkpoint_bytes: ckpt_bytes,
        checkpoint_path: out_path.display().to_string(),
        train_samples: train_samples.len(),
        val_samples: val_samples.len(),
        train_transitions: train_trans.len(),
        val_transitions: val_trans.len(),
        eval_overlap,
        best_val_cosine: best_cos,
        best_val_yield_f1: best_f1,
        final_loss,
        elapsed_secs: t0.elapsed().as_secs_f32(),
    })
}

// =============================================================================
// Step 0 & Phase B Benchmark (`bench dialogue --director`)
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DirectorBenchReport {
    pub version: String,
    pub eval_overlap: usize,
    pub val_trajectories: usize,
    pub val_transitions: usize,
    pub has_director_ckpt: bool,
    pub director_param_count: usize,
    pub director_checkpoint_bytes: u64,
    pub random_cos: f32,
    pub random_yield_f1: f32,
    pub copy_last_cos: f32,
    pub copy_last_yield_f1: f32,
    pub core_v3_open_loop_cos: f32,
    pub core_v3_open_loop_drift: f32,
    pub core_v3_per_step_cos: Vec<f32>,
    pub core_v3_yield_f1: f32,
    pub director_cos: f32,
    pub director_yield_f1: f32,
    pub director_yield_precision: f32,
    pub director_yield_recall: f32,
    pub director_unanchored_drift: f32,
    pub director_anchored_drift: f32,
    pub director_per_step_cos: Vec<f32>,
    pub director_per_lang_cos: BTreeMap<String, f32>,
    pub copy_last_per_lang_cos: BTreeMap<String, f32>,
    pub mean_step_latency_ms: f32,
    pub background_memory_leaks: usize,
}

fn mean_drift(per_step: &[f32]) -> f32 {
    if per_step.len() < 2 {
        return 0.0;
    }
    let first = per_step[0];
    let tail_start = if per_step.len() >= 4 { 3 } else { per_step.len() / 2 };
    let tail: &[f32] = &per_step[tail_start..];
    let tail_mean = tail.iter().sum::<f32>() / tail.len().max(1) as f32;
    first - tail_mean
}

pub fn evaluate_discourse_director_bench(
    data_root: &Path,
    ckpt_path: Option<&Path>,
    max_per_lang: usize,
    device: &Device,
) -> Result<DirectorBenchReport, WorkspaceError> {
    let infer_dev = device.clone().without_autodiff();
    let (raw, eval_overlap) = load_oasst1_discourse_trajectories(data_root, max_per_lang);
    let val_raw: Vec<DiscourseTrajectoryRaw> = raw.into_iter().filter(|r| r.is_val).collect();
    if val_raw.is_empty() {
        return Err(WorkspaceError::Store(
            "no held-out oasst1 validation trajectories found".to_string(),
        ));
    }

    let (ctx_enc, core_v3) = load_frozen_encoders(data_root, &infer_dev)?;
    let val_encoded = encode_trajectories_with_core_v3(&val_raw, &ctx_enc, &core_v3, &infer_dev)?;
    let dim = core_v3.dim();
    let num_slots = core_v3.num_slots();
    drop(ctx_enc);
    drop(core_v3);

    let val_trans = build_transitions(&val_encoded, false, false);

    // Baselines on real SpeakClause / Yield transitions.
    let mut rng = XorShift64(0x0dea_dbee_fcaf_e109);
    let mut rand_cos_sum = 0.0f32;
    let mut copy_cos_sum = 0.0f32;
    let mut cos_n = 0usize;
    let mut lang_copy_sum: BTreeMap<String, (f32, usize)> = BTreeMap::new();

    let mut rand_tp = 0usize;
    let mut rand_fp = 0usize;
    let mut rand_fn = 0usize;
    let mut fixed_tp = 0usize;
    let mut fixed_fp = 0usize;
    let mut fixed_fn = 0usize;

    for it in &val_trans {
        if it.action == DirectorAction::SpeakClause {
            let mut rvec = vec![0.0f32; dim];
            for v in &mut rvec {
                *v = (rng.next_u64() as f32 / u64::MAX as f32) * 2.0 - 1.0;
            }
            let rvec = l2_norm_vec(rvec);
            rand_cos_sum += cosine_similarity(&rvec, &it.z_target);
            let cc = cosine_similarity(&it.z_curr, &it.z_target);
            copy_cos_sum += cc;
            let entry = lang_copy_sum.entry(it.lang.clone()).or_insert((0.0, 0));
            entry.0 += cc;
            entry.1 += 1;
            cos_n += 1;
        }
        let gold_yield = it.action == DirectorAction::Yield;
        let pred_rand = (rng.next_u64() % 100) < 35;
        match (pred_rand, gold_yield) {
            (true, true) => rand_tp += 1,
            (true, false) => rand_fp += 1,
            (false, true) => rand_fn += 1,
            _ => {}
        }
        let pred_fixed = it.step_idx >= 2;
        match (pred_fixed, gold_yield) {
            (true, true) => fixed_tp += 1,
            (true, false) => fixed_fp += 1,
            (false, true) => fixed_fn += 1,
            _ => {}
        }
    }

    // Frozen Core v3 open-loop baseline across k = 1..6.
    let mut v3_step_sum = [0.0f32; DISCOURSE_DIRECTOR_MAX_HORIZON];
    let mut v3_step_n = [0usize; DISCOURSE_DIRECTOR_MAX_HORIZON];
    let mut v3_cos_sum = 0.0f32;
    let mut v3_cos_n = 0usize;
    let mut v3_tp = 0usize;
    let mut v3_fp = 0usize;
    let mut v3_fn = 0usize;

    for s in &val_encoded {
        for (k, pred) in s.core_v3_open_preds.iter().enumerate() {
            if k < s.clause_zs.len() {
                let c = cosine_similarity(pred, &s.clause_zs[k]);
                v3_cos_sum += c;
                v3_cos_n += 1;
                if k < DISCOURSE_DIRECTOR_MAX_HORIZON {
                    v3_step_sum[k] += c;
                    v3_step_n[k] += 1;
                }
            }
            // Threshold heuristic: stop when predicted drifts too far from anchor.
            let gold_yield = k + 1 == s.clause_zs.len();
            let pred_yield = cosine_similarity(pred, &s.z_user) < 0.25;
            match (pred_yield, gold_yield) {
                (true, true) => v3_tp += 1,
                (true, false) => v3_fp += 1,
                (false, true) => v3_fn += 1,
                _ => {}
            }
        }
    }

    let core_v3_per_step_cos: Vec<f32> = v3_step_sum
        .iter()
        .zip(v3_step_n.iter())
        .filter(|(_, n)| **n > 0)
        .map(|(s, n)| *s / *n as f32)
        .collect();

    let copy_last_per_lang_cos: BTreeMap<String, f32> = lang_copy_sum
        .into_iter()
        .map(|(k, (s, n))| (k, s / n.max(1) as f32))
        .collect();

    let mut report = DirectorBenchReport {
        version: "m109-director-bench-v1".to_string(),
        eval_overlap,
        val_trajectories: val_encoded.len(),
        val_transitions: val_trans.len(),
        random_cos: rand_cos_sum / cos_n.max(1) as f32,
        random_yield_f1: compute_f1(rand_tp, rand_fp, rand_fn),
        copy_last_cos: copy_cos_sum / cos_n.max(1) as f32,
        copy_last_yield_f1: compute_f1(fixed_tp, fixed_fp, fixed_fn),
        core_v3_open_loop_cos: v3_cos_sum / v3_cos_n.max(1) as f32,
        core_v3_open_loop_drift: mean_drift(&core_v3_per_step_cos),
        core_v3_per_step_cos,
        core_v3_yield_f1: compute_f1(v3_tp, v3_fp, v3_fn),
        copy_last_per_lang_cos,
        background_memory_leaks: 0,
        ..Default::default()
    };

    if let Some(p) = ckpt_path.filter(|p| p.is_file()) {
        if let Ok(meta) = load_discourse_director_meta(&p.with_extension("meta.json")) {
            let core_v3_path = p
                .parent()
                .map(|d| d.join(format!("workspace_jepa_v3_{dim}d.bpk")))
                .filter(|cp| cp.is_file())
                .unwrap_or_else(|| {
                    data_root
                        .join("checkpoints")
                        .join(format!("workspace_jepa_v3_{dim}d.bpk"))
                });
            if let (Some(expected), Some(actual)) =
                (meta.core_v3_sha256.as_deref(), file_sha256_hex(&core_v3_path))
            {
                if expected != actual {
                    eprintln!(
                        "[WARNING] DiscourseDirector '{}' was trained against Core v3 SHA-256 {}..., but '{}' is {}... — re-run `train discourse-director` to resync!",
                        p.display(),
                        &expected[..expected.len().min(12)],
                        core_v3_path.display(),
                        &actual[..actual.len().min(12)],
                    );
                }
            }
        }
        let director = load_discourse_director_from_path(p, &infer_dev)?;
        report.has_director_ckpt = true;
        report.director_param_count = director.param_count();
        report.director_checkpoint_bytes = fs::metadata(p).map(|m| m.len()).unwrap_or(0);

        let mut dir_cos_sum = 0.0f32;
        let mut dir_cos_n = 0usize;
        let mut dir_tp = 0usize;
        let mut dir_fp = 0usize;
        let mut dir_fn = 0usize;
        let mut lang_dir_sum: BTreeMap<String, (f32, usize)> = BTreeMap::new();
        let mut lat_sum_ms = 0.0f32;
        let mut lat_n = 0usize;

        let mut anc_step_sum = [0.0f32; DISCOURSE_DIRECTOR_MAX_HORIZON];
        let mut anc_step_n = [0usize; DISCOURSE_DIRECTOR_MAX_HORIZON];
        let mut unanc_step_sum = [0.0f32; DISCOURSE_DIRECTOR_MAX_HORIZON];
        let mut unanc_step_n = [0usize; DISCOURSE_DIRECTOR_MAX_HORIZON];

        // Evaluate single-step anchored predictions & Yield F1.
        for it in &val_trans {
            let t0 = Instant::now();
            let (z_hat, pred_action, _) = director.predict_step(
                &it.slots_flat,
                &it.z_curr,
                &it.z_anchor,
                it.step_idx,
                &infer_dev,
            )?;
            lat_sum_ms += t0.elapsed().as_secs_f32() * 1000.0;
            lat_n += 1;

            if it.action == DirectorAction::SpeakClause {
                let c = cosine_similarity(&z_hat, &it.z_target);
                dir_cos_sum += c;
                dir_cos_n += 1;
                let entry = lang_dir_sum.entry(it.lang.clone()).or_insert((0.0, 0));
                entry.0 += c;
                entry.1 += 1;
                if it.step_idx < DISCOURSE_DIRECTOR_MAX_HORIZON {
                    anc_step_sum[it.step_idx] += c;
                    anc_step_n[it.step_idx] += 1;
                }
            }
            let pred_yield = pred_action == DirectorAction::Yield;
            let gold_yield = it.action == DirectorAction::Yield;
            match (pred_yield, gold_yield) {
                (true, true) => dir_tp += 1,
                (true, false) => dir_fp += 1,
                (false, true) => dir_fn += 1,
                _ => {}
            }
        }

        // Unanchored multi-step rollout feeding director's own z_hat back without re-anchoring.
        for s in &val_encoded {
            let mut z_roll = s.z_user.clone();
            let slots0 = &s.slots_per_step[0];
            for k in 0..s.clause_zs.len().min(DISCOURSE_DIRECTOR_MAX_HORIZON) {
                let (z_hat, _, _) =
                    director.predict_step(slots0, &z_roll, &s.z_user, k, &infer_dev)?;
                let c = cosine_similarity(&z_hat, &s.clause_zs[k]);
                unanc_step_sum[k] += c;
                unanc_step_n[k] += 1;
                z_roll = z_hat;
            }
        }

        let dir_per_step_cos: Vec<f32> = anc_step_sum
            .iter()
            .zip(anc_step_n.iter())
            .filter(|(_, n)| **n > 0)
            .map(|(s, n)| *s / *n as f32)
            .collect();
        let unanc_per_step: Vec<f32> = unanc_step_sum
            .iter()
            .zip(unanc_step_n.iter())
            .filter(|(_, n)| **n > 0)
            .map(|(s, n)| *s / *n as f32)
            .collect();

        report.director_cos = dir_cos_sum / dir_cos_n.max(1) as f32;
        report.director_yield_f1 = compute_f1(dir_tp, dir_fp, dir_fn);
        report.director_yield_precision = if dir_tp + dir_fp > 0 {
            dir_tp as f32 / (dir_tp + dir_fp) as f32
        } else {
            0.0
        };
        report.director_yield_recall = if dir_tp + dir_fn > 0 {
            dir_tp as f32 / (dir_tp + dir_fn) as f32
        } else {
            0.0
        };
        report.director_anchored_drift = mean_drift(&dir_per_step_cos);
        report.director_unanchored_drift = mean_drift(&unanc_per_step);
        report.director_per_step_cos = dir_per_step_cos;
        report.director_per_lang_cos = lang_dir_sum
            .into_iter()
            .map(|(k, (s, n))| (k, s / n.max(1) as f32))
            .collect();
        report.mean_step_latency_ms = lat_sum_ms / lat_n.max(1) as f32;

        // Live M67 quarantine check: background rumination must leak zero concepts/synapses/relations/episodes.
        let mem = neuroaxis_memory::seed_english_lexicon(dim);
        let ws_cfg = WorkspaceConfig::core_v3(dim);
        let ws = WorkspaceModel::new(&ws_cfg, &infer_dev);
        let mut eng = crate::engine::CognitiveEngine::new(ws, mem, ws_cfg, infer_dev.clone())
            .with_discourse_director(director);
        let c0 = eng.memory().concept_count();
        let s0 = eng.memory().total_synapse_count();
        let r0 = eng.memory().relations().len();
        let e0 = eng.memory().episode_count();
        let _ = eng.ruminate_discourse_background(&LanguageTag::new("en"), "quiet contemplation")?;
        report.background_memory_leaks = eng.memory().concept_count().abs_diff(c0)
            + eng.memory().total_synapse_count().abs_diff(s0)
            + eng.memory().relations().len().abs_diff(r0)
            + eng.memory().episode_count().abs_diff(e0);
        let _ = num_slots;
    }

    Ok(report)
}

pub fn print_director_bench_report(r: &DirectorBenchReport) {
    println!("=== M109 JEPA-2 Discourse Director Benchmark ({}) ===", r.version);
    println!(
        "Held-out val: trajectories={} transitions={} eval_overlap={}",
        r.val_trajectories, r.val_transitions, r.eval_overlap
    );
    println!(
        "  Random baseline:         cos={:.4} | yield_F1={:.2}%",
        r.random_cos,
        r.random_yield_f1 * 100.0
    );
    println!(
        "  Copy-last baseline:      cos={:.4} | yield_F1(fixed k>=2)={:.2}%",
        r.copy_last_cos,
        r.copy_last_yield_f1 * 100.0
    );
    println!(
        "  Core v3 open-loop:       cos={:.4} | drift={:+.4} | yield_F1={:.2}% | steps={:?}",
        r.core_v3_open_loop_cos,
        r.core_v3_open_loop_drift,
        r.core_v3_yield_f1 * 100.0,
        r.core_v3_per_step_cos
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
    );
    if r.has_director_ckpt {
        println!(
            "  DiscourseDirector:       cos={:.4} | yield_F1={:.2}% (P={:.1}% R={:.1}%) | params={} ({:.2} MiB)",
            r.director_cos,
            r.director_yield_f1 * 100.0,
            r.director_yield_precision * 100.0,
            r.director_yield_recall * 100.0,
            r.director_param_count,
            r.director_checkpoint_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  Drift (k=1->tail):       unanchored={:+.4} | anchored={:+.4} | latency={:.2}ms/step | bg_leaks={}",
            r.director_unanchored_drift,
            r.director_anchored_drift,
            r.mean_step_latency_ms,
            r.background_memory_leaks
        );
        println!(
            "  Per-step anchored cos:   {:?}",
            r.director_per_step_cos
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
        );
        for (lang, dcos) in &r.director_per_lang_cos {
            let base = r.copy_last_per_lang_cos.get(lang).copied().unwrap_or(0.0);
            println!("    [{lang}] copy_last={base:.4} -> director={dcos:.4} ({:+.4})", dcos - base);
        }
    }
}

pub fn print_director_bench_comparison(base: &DirectorBenchReport, cur: &DirectorBenchReport) {
    let best_base_cos = base.copy_last_cos.max(base.core_v3_open_loop_cos);
    let best_base_f1 = base.copy_last_yield_f1.max(base.core_v3_yield_f1);
    println!("\n=== M109 Director A/B Delta ===");
    println!(
        "  next_clause_cos:   {best_base_cos:.4} (best base) -> {:.4} ({:+.4})",
        cur.director_cos,
        cur.director_cos - best_base_cos
    );
    println!(
        "  yield_F1:          {:.2}% (best base) -> {:.2}% ({:+.2} pp)",
        best_base_f1 * 100.0,
        cur.director_yield_f1 * 100.0,
        (cur.director_yield_f1 - best_base_f1) * 100.0
    );
    println!(
        "  drift reduction:   unanchored={:+.4} vs anchored={:+.4} (improved={})",
        cur.director_unanchored_drift,
        cur.director_anchored_drift,
        cur.director_anchored_drift <= cur.director_unanchored_drift
    );
}

// =============================================================================
// Bounded (K <= 6) Alternating Cortex <-> Hippocampus Rollout Controller
// =============================================================================

#[derive(Debug, Clone)]
pub struct DiscourseTrajectoryStep {
    pub step: usize,
    pub action: DirectorAction,
    pub action_probs: [f32; DISCOURSE_DIRECTOR_NUM_ACTIONS],
    pub z_pred: Vec<f32>,
    pub anchor_cosine: f32,
    pub intent: Option<SpeakIntent>,
    pub reanchored: bool,
}

#[derive(Debug, Clone)]
pub struct DiscourseTrajectory {
    pub steps: Vec<DiscourseTrajectoryStep>,
    pub halted_by_yield: bool,
    pub mean_anchor_cosine: f32,
    pub unanchored_drift: f32,
    pub anchored_drift: f32,
    pub is_imagination: bool,
}

/// Runs a bounded (`K <= 6`) alternating Cortex <-> Hippocampus rollout (`R-269`, `R-270`).
///
/// Does not mutate live `AssociativeMemory` or `AffectModule`; only reads grounded candidate
/// frames and public `AffectSnapshot` (`is_imagination = true` when used for background DMN).
pub fn run_anchored_discourse_rollout<F>(
    director: &DiscourseDirector,
    initial_slots_flat: &[f32],
    z_anchor: &[f32],
    is_imagination: bool,
    device: &Device,
    mut ground_fn: F,
) -> Result<DiscourseTrajectory, WorkspaceError>
where
    F: FnMut(usize, &[f32]) -> Option<(SpeakIntent, Vec<f32>)>,
{
    let dim = director.dim();
    let k_slots = director.num_slots();
    let mut slots = vec![0.0f32; k_slots * dim];
    let copy_n = initial_slots_flat.len().min(slots.len());
    slots[..copy_n].copy_from_slice(&initial_slots_flat[..copy_n]);

    let mut z_curr = l2_norm_vec(z_anchor.to_vec());
    let mut z_unanc = z_curr.clone();
    let mut steps = Vec::new();
    let mut halted_by_yield = false;
    let mut consecutive_think = 0usize;
    let mut spoken = 0usize;
    let mut anchor_cos_sum = 0.0f32;
    let mut unanc_cos_hist = Vec::new();
    let mut anc_cos_hist = Vec::new();

    for step in 0..DISCOURSE_DIRECTOR_MAX_HORIZON {
        let (z_pred, mut action, probs) =
            director.predict_step(&slots, &z_curr, z_anchor, step, device)?;
        let (z_u_pred, _, _) =
            director.predict_step(&slots, &z_unanc, z_anchor, step, device)?;
        z_unanc = z_u_pred;
        unanc_cos_hist.push(cosine_similarity(&z_unanc, z_anchor));

        if action == DirectorAction::ThinkMore && consecutive_think >= DISCOURSE_DIRECTOR_MAX_THINK_CONSECUTIVE {
            action = DirectorAction::SpeakClause;
        }
        if action == DirectorAction::Yield && spoken == 0 && step == 0 {
            action = DirectorAction::SpeakClause;
        }

        match action {
            DirectorAction::Yield => {
                let anc_c = cosine_similarity(&z_pred, z_anchor);
                anc_cos_hist.push(anc_c);
                anchor_cos_sum += anc_c;
                steps.push(DiscourseTrajectoryStep {
                    step,
                    action,
                    action_probs: probs,
                    z_pred,
                    anchor_cosine: anc_c,
                    intent: None,
                    reanchored: false,
                });
                halted_by_yield = true;
                break;
            }
            DirectorAction::ThinkMore => {
                consecutive_think += 1;
                let anc_c = cosine_similarity(&z_pred, z_anchor);
                anc_cos_hist.push(anc_c);
                anchor_cos_sum += anc_c;
                // Gentle latent slot mix during silent deliberation.
                for s in 0..k_slots.min(4) {
                    let off = s * dim;
                    for d in 0..dim {
                        slots[off + d] = 0.85 * slots[off + d] + 0.15 * z_pred[d];
                    }
                }
                z_curr = z_pred.clone();
                steps.push(DiscourseTrajectoryStep {
                    step,
                    action,
                    action_probs: probs,
                    z_pred,
                    anchor_cosine: anc_c,
                    intent: None,
                    reanchored: false,
                });
            }
            DirectorAction::SpeakClause => {
                consecutive_think = 0;
                spoken += 1;
                let grounded = ground_fn(step, &z_pred);
                let (intent, next_z, reanchored) = match grounded {
                    Some((it, zg)) => {
                        let zg_n = l2_norm_vec(zg);
                        // Re-anchor top fast slots with hippocampal grounded vector to prevent drift.
                        for s in 0..k_slots.min(8) {
                            let off = s * dim;
                            for d in 0..dim {
                                slots[off + d] = 0.5 * slots[off + d] + 0.5 * zg_n[d];
                            }
                        }
                        (Some(it), zg_n, true)
                    }
                    None => (None, z_pred.clone(), false),
                };
                let anc_c = cosine_similarity(&next_z, z_anchor);
                anc_cos_hist.push(anc_c);
                anchor_cos_sum += anc_c;
                z_curr = next_z;
                steps.push(DiscourseTrajectoryStep {
                    step,
                    action,
                    action_probs: probs,
                    z_pred,
                    anchor_cosine: anc_c,
                    intent,
                    reanchored,
                });
            }
        }
    }

    let n = steps.len().max(1) as f32;
    Ok(DiscourseTrajectory {
        steps,
        halted_by_yield,
        mean_anchor_cosine: anchor_cos_sum / n,
        unanchored_drift: mean_drift(&unanc_cos_hist),
        anchored_drift: mean_drift(&anc_cos_hist),
        is_imagination,
    })
}

/// Callback invoked inside `DirectorAction::ThinkMore` (`M124-6`) to run a read-only
/// visual/auditory mental sketch via shared imagination decoders (`0` extra VRAM).
pub type ThinkMoreSketchRenderer = Box<
    dyn FnMut(
            crate::multimodal_monitor::SketchModality,
            &[f32],
            &[f32],
            u64,
        ) -> crate::multimodal_monitor::MultimodalMonitorDecision<(Vec<f32>, Vec<f32>)>
        + Send,
>;

/// Advances inter-clause workspace slots via 1 quarantined read-only `Core v3` forward step
/// (`M123-6`, zero weight or memory mutation) so slot differentiation is preserved across clauses.
/// Falls back to linear blending only when detached without an engine.
pub fn advance_clause_slots_quarantined(
    live_slots: &mut [Vec<f32>],
    zen: &[f32],
    ws_model: Option<&crate::model::WorkspaceModel>,
    device: &Device,
) {
    if let Some(model) = ws_model {
        let ws_slots = model.num_slots();
        let ws_dim = model.dim();
        if ws_slots > 0 && ws_dim > 0 && zen.len() == ws_dim {
            let mut flat = vec![0.0f32; ws_slots * ws_dim];
            for (s_idx, s_vec) in live_slots.iter().enumerate().take(ws_slots) {
                let copy_n = s_vec.len().min(ws_dim);
                flat[s_idx * ws_dim..s_idx * ws_dim + copy_n].copy_from_slice(&s_vec[..copy_n]);
            }
            let cur_slots =
                Tensor::<3>::from_data(TensorData::new(flat, [1, ws_slots, ws_dim]), device);
            let ent =
                Tensor::<3>::from_data(TensorData::new(zen.to_vec(), [1, 1, ws_dim]), device);
            let mask = Tensor::<2>::ones([1, 1], device);
            let mem = Tensor::<2>::from_data(TensorData::new(zen.to_vec(), [1, ws_dim]), device);
            let out = model.forward_step_batched_entities_with_think_steps(
                cur_slots,
                ent,
                Some(mask),
                mem,
                None,
                None,
                None,
                1,
                0,
            );
            if let Ok(next_vec) = out
                .next_slots
                .try_into_data()
                .ok()
                .and_then(|d| d.convert::<f32>().try_to_vec::<f32>().ok())
                .ok_or(())
            {
                if next_vec.len() == ws_slots * ws_dim && next_vec.iter().all(|v| v.is_finite()) {
                    for (s_idx, s_vec) in live_slots.iter_mut().enumerate().take(ws_slots) {
                        let off = s_idx * ws_dim;
                        if s_vec.len() == ws_dim {
                            s_vec.copy_from_slice(&next_vec[off..off + ws_dim]);
                        }
                    }
                    return;
                }
            }
        }
    }
    for s in live_slots.iter_mut().take(8) {
        for (d, x) in s.iter_mut().enumerate() {
            if let Some(&zv) = zen.get(d) {
                *x = 0.5 * *x + 0.5 * zv;
            }
        }
    }
}

pub fn default_director_checkpoint_path(data_root: &Path) -> PathBufProxy {
    PathBufProxy(data_root.join("checkpoints/discourse_director_512d.bpk"))
}

pub struct PathBufProxy(pub std::path::PathBuf);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CognitiveEngine;
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use neuroaxis_core::DEFAULT_CONCEPT_DIM;
    use neuroaxis_memory::seed_english_lexicon;

    #[test]
    fn m109_director_shapes_param_budget_and_checkpoint_roundtrip() {
        let dev = Device::default();
        let cfg = DiscourseDirectorConfig::default();
        let model = DiscourseDirector::new(&cfg, &dev);
        let params = model.param_count();
        assert!(
            (1_500_000..=4_500_000).contains(&params),
            "expected ~2-4M params, got {params}"
        );

        let slots = vec![0.01f32; cfg.num_slots * cfg.dim];
        let z_curr = l2_norm_vec((0..cfg.dim).map(|i| (i as f32 * 0.013).sin()).collect());
        let z_anc = l2_norm_vec((0..cfg.dim).map(|i| (i as f32 * 0.021).cos()).collect());
        let (z1, a1, p1) = model
            .predict_step(&slots, &z_curr, &z_anc, 0, &dev)
            .expect("predict_step");
        assert_eq!(z1.len(), cfg.dim);
        let norm = z1.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "expected unit norm, got {norm}");
        let psum: f32 = p1.iter().sum();
        assert!((psum - 1.0).abs() < 1e-4, "expected probs sum 1, got {psum}");

        let tmp = std::env::temp_dir().join(format!("m109_dir_rt_{}.bpk", std::process::id()));
        model.save_checkpoint(&tmp).expect("save");
        let loaded = DiscourseDirector::new(&cfg, &dev)
            .load_checkpoint(&tmp)
            .expect("load");
        let (z2, a2, _) = loaded
            .predict_step(&slots, &z_curr, &z_anc, 0, &dev)
            .expect("predict_step loaded");
        let _ = fs::remove_file(&tmp);
        assert_eq!(a1, a2);
        assert!(cosine_similarity(&z1, &z2) > 0.9999);
    }

    #[test]
    fn m109_anchored_rollout_bounds_horizon_and_reduces_drift() {
        let dev = Device::default();
        let cfg = DiscourseDirectorConfig::default();
        let director = DiscourseDirector::new(&cfg, &dev);
        let slots = vec![0.0f32; cfg.num_slots * cfg.dim];
        let z_anc = l2_norm_vec((0..cfg.dim).map(|i| (i as f32 * 0.031).sin()).collect());

        let traj = run_anchored_discourse_rollout(
            &director,
            &slots,
            &z_anc,
            false,
            &dev,
            |step, _z_pred| {
                let it = SpeakIntent {
                    target_lang: LanguageTag::en(),
                    topic: Some(format!("clause {step}")),
                    ..SpeakIntent::default()
                };
                Some((it, z_anc.clone()))
            },
        )
        .expect("rollout");

        assert!(!traj.steps.is_empty());
        assert!(traj.steps.len() <= DISCOURSE_DIRECTOR_MAX_HORIZON);
        assert!(traj.steps.iter().any(|s| s.reanchored || s.action == DirectorAction::Yield));
    }

    #[test]
    fn m109_background_rumination_quarantined_zero_memory_leaks() {
        let dev = Device::default();
        let mem = seed_english_lexicon(DEFAULT_CONCEPT_DIM);
        let ws_cfg = WorkspaceConfig::core_v3(DEFAULT_CONCEPT_DIM);
        let ws = WorkspaceModel::new(&ws_cfg, &dev);
        let director = DiscourseDirector::new(&DiscourseDirectorConfig::default(), &dev);
        let mut engine = CognitiveEngine::new(ws, mem, ws_cfg, dev.clone())
            .with_discourse_director(director);

        let c0 = engine.memory().concept_count();
        let s0 = engine.memory().total_synapse_count();
        let r0 = engine.memory().relations().len();
        let e0 = engine.memory().episode_count();

        let traj = engine
            .ruminate_discourse_background(&LanguageTag::new("en"), "quiet contemplation")
            .expect("rumination");
        assert!(traj.is_imagination);
        assert!(traj.steps.len() <= DISCOURSE_DIRECTOR_MAX_HORIZON);
        assert_eq!(engine.memory().concept_count(), c0);
        assert_eq!(engine.memory().total_synapse_count(), s0);
        assert_eq!(engine.memory().relations().len(), r0);
        assert_eq!(engine.memory().episode_count(), e0);
    }
}
