//! Sparse neural multi-decoder output router (`M22`, `ADR-029`).
//!
//! Reads the intact `512d` latent workspace state (`[l2(workspace_summary), l2(context_state), PolicyCueFeatures]`)
//! without slicing discrete selector bits out of `WorkspaceModel`'s isotropic hypersphere, and
//! emits sparse Top-`k`/thresholded channel gates coordinated with [`ActiveInferencePolicy`].
//! Includes counterfactual modality-swap verification (`arXiv:2607.27530`) proving routing is
//! driven by semantic content rather than surface modality cue channelization.

use std::fs;
use std::path::Path;
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::{TensorData, activation};
use noema_core::{
    DEFAULT_CONCEPT_DIM, DecoderChannelKind, NUM_DECODER_CHANNELS, PolicyActionKind,
    blend_unit_vecs, deterministic_unit_vec, l2_norm, l2_normalize, stable_hash,
};
use noema_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::policy::{POLICY_CUE_DIM, PolicyCueFeatures};

const LAYER_NORM_EPS: f64 = 1e-5;

/// Hyperparameters for [`OutputRouterModule`] and sparse Top-`k` / threshold gating.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputRouterConfig {
    pub dim: usize,
    pub hidden1: usize,
    pub hidden2: usize,
    pub top_k: usize,
    pub gate_threshold: f32,
    pub silent_inhibit_threshold: f32,
}

impl OutputRouterConfig {
    pub fn for_dim(dim: usize) -> Self {
        Self {
            dim,
            hidden1: 128,
            hidden2: 64,
            top_k: 2,
            gate_threshold: 0.20,
            silent_inhibit_threshold: 0.55,
        }
    }
}

impl Default for OutputRouterConfig {
    fn default() -> Self {
        Self::for_dim(DEFAULT_CONCEPT_DIM)
    }
}

/// Additive neural multi-decoder router reading `[ws_summary, ctx_state, PolicyCueFeatures]`
/// and predicting logits over all [`NUM_DECODER_CHANNELS`] output channels.
#[derive(Module, Debug)]
pub struct OutputRouterModule {
    pub fc1: Linear,
    pub ln1: LayerNorm,
    pub fc2: Linear,
    pub ln2: LayerNorm,
    pub channel_head: Linear,
    pub dim: usize,
    pub hidden1: usize,
    pub hidden2: usize,
}

impl OutputRouterModule {
    pub fn new(config: &OutputRouterConfig, device: &Device) -> Self {
        let d = config.dim.max(1);
        let h1 = config.hidden1.max(16);
        let h2 = config.hidden2.max(16);
        let in_dim = d * 2 + POLICY_CUE_DIM;
        Self {
            fc1: LinearConfig::new(in_dim, h1).init(device),
            ln1: LayerNormConfig::new(h1)
                .with_epsilon(LAYER_NORM_EPS)
                .init(device),
            fc2: LinearConfig::new(h1, h2).init(device),
            ln2: LayerNormConfig::new(h2)
                .with_epsilon(LAYER_NORM_EPS)
                .init(device),
            channel_head: LinearConfig::new(h2, NUM_DECODER_CHANNELS).init(device),
            dim: d,
            hidden1: h1,
            hidden2: h2,
        }
    }

    /// Forward pass returning raw channel logits `[B, NUM_DECODER_CHANNELS]`.
    pub fn forward(
        &self,
        workspace_summary: Tensor<2>,
        context_state: Tensor<2>,
        cues: Tensor<2>,
    ) -> Tensor<2> {
        let ws = l2_normalize_rows(workspace_summary, self.dim);
        let ctx = l2_normalize_rows(context_state, self.dim);
        let x = Tensor::cat(vec![ws, ctx, cues], 1);
        let h1 = activation::gelu(self.ln1.forward(self.fc1.forward(x)));
        let h2 = activation::gelu(self.ln2.forward(self.fc2.forward(h1)));
        self.channel_head.forward(h2)
    }

    /// Saves weights to a Burn `.bpk` checkpoint (`output_router_512d.bpk`).
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| WorkspaceError::Store(e.to_string()))?;
            }
        }
        self.clone()
            .into_record()
            .save(path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }

    /// Loads weights from a Burn `.bpk` checkpoint.
    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        let record = ModuleRecord::load(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        self.try_load_record(record)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }
}

/// Sparse routing decision produced on host CPU each epoch without stalling the GPU queue.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub probs: [f32; NUM_DECODER_CHANNELS],
    pub selected: Vec<(DecoderChannelKind, f32)>,
    pub all_gates: Vec<(DecoderChannelKind, f32)>,
    pub top_channel: DecoderChannelKind,
    pub is_silent: bool,
}

/// Zero-stall pure-Rust CPU inference cache mirroring [`OutputRouterModule`] (`< 1e-4` parity).
#[derive(Debug, Clone)]
pub struct HostOutputRouterCache {
    config: OutputRouterConfig,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    ln1_gamma: Vec<f32>,
    ln1_beta: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    ln2_gamma: Vec<f32>,
    ln2_beta: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

fn exact_erf(z: f32) -> f32 {
    let sign = if z < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let az = f64::from(z.abs());
    let t = 1.0 / (1.0 + 0.3275911 * az);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let y = 1.0 - poly * (-az * az).exp();
    (sign * y) as f32
}

fn exact_gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + exact_erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn linear_forward_host(
    input: &[f32],
    w: &[f32],
    b: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut out = b.to_vec();
    for (i, &xi) in input.iter().take(in_dim).enumerate() {
        if xi.abs() <= 1e-8 {
            continue;
        }
        let row = &w[i * out_dim..(i + 1) * out_dim];
        for (dst, &wij) in out.iter_mut().zip(row.iter()) {
            *dst += xi * wij;
        }
    }
    out
}

fn layernorm_gelu_host(vec: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let n_f = vec.len().max(1) as f32;
    let mean = vec.iter().sum::<f32>() / n_f;
    let var = vec.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n_f;
    let inv_std = 1.0 / (var + (LAYER_NORM_EPS as f32)).sqrt();
    for idx in 0..vec.len() {
        let normed = (vec[idx] - mean) * inv_std * gamma[idx] + beta[idx];
        vec[idx] = exact_gelu(normed);
    }
}

fn softmax_channels(logits: &[f32]) -> [f32; NUM_DECODER_CHANNELS] {
    let mut out = [0.0f32; NUM_DECODER_CHANNELS];
    if logits.len() < NUM_DECODER_CHANNELS {
        out[0] = 1.0;
        return out;
    }
    let max_l = logits[..NUM_DECODER_CHANNELS]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for i in 0..NUM_DECODER_CHANNELS {
        let e = (logits[i] - max_l).exp();
        out[i] = if e.is_finite() { e } else { 0.0 };
        sum += out[i];
    }
    if sum > 1e-8 && sum.is_finite() {
        for v in &mut out {
            *v /= sum;
        }
    } else {
        out[0] = 1.0;
    }
    out
}

impl HostOutputRouterCache {
    /// Extracts all weights in a single batched tensor readback from `module`.
    pub fn from_module(
        module: &OutputRouterModule,
        config: OutputRouterConfig,
    ) -> Result<Self, WorkspaceError> {
        let d = module.dim;
        let h1 = module.hidden1;
        let h2 = module.hidden2;
        let in_dim = d * 2 + POLICY_CUE_DIM;
        let dev = module.fc1.weight.val().device();

        macro_rules! opt_vec {
            ($opt:expr, $len:expr) => {
                $opt.as_ref()
                    .map(|p| p.val().reshape([$len]))
                    .unwrap_or_else(|| Tensor::<1>::zeros([$len], &dev))
            };
        }

        let parts = vec![
            module.fc1.weight.val().reshape([in_dim * h1]),
            opt_vec!(module.fc1.bias, h1),
            module.ln1.gamma.val().reshape([h1]),
            opt_vec!(module.ln1.beta, h1),
            module.fc2.weight.val().reshape([h1 * h2]),
            opt_vec!(module.fc2.bias, h2),
            module.ln2.gamma.val().reshape([h2]),
            opt_vec!(module.ln2.beta, h2),
            module.channel_head.weight.val().reshape([h2 * NUM_DECODER_CHANNELS]),
            opt_vec!(module.channel_head.bias, NUM_DECODER_CHANNELS),
        ];

        let flat = Tensor::cat(parts, 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut off = 0usize;
        let mut take = |len: usize| -> Result<Vec<f32>, WorkspaceError> {
            let next = off + len;
            let slice = flat
                .get(off..next)
                .ok_or_else(|| {
                    WorkspaceError::TensorRead("truncated output router weight cache".to_string())
                })?
                .to_vec();
            off = next;
            Ok(slice)
        };

        let mut cfg = config;
        cfg.dim = d;
        cfg.hidden1 = h1;
        cfg.hidden2 = h2;

        Ok(Self {
            config: cfg,
            fc1_w: take(in_dim * h1)?,
            fc1_b: take(h1)?,
            ln1_gamma: take(h1)?,
            ln1_beta: take(h1)?,
            fc2_w: take(h1 * h2)?,
            fc2_b: take(h2)?,
            ln2_gamma: take(h2)?,
            ln2_beta: take(h2)?,
            head_w: take(h2 * NUM_DECODER_CHANNELS)?,
            head_b: take(NUM_DECODER_CHANNELS)?,
        })
    }

    /// Loads `output_router_<dim>d.bpk` onto `device` and builds a zero-stall host cache.
    pub fn load_checkpoint(
        path: &Path,
        dim: usize,
        device: &Device,
    ) -> Result<Self, WorkspaceError> {
        let infer_device = device.clone().without_autodiff();
        let cfg = OutputRouterConfig::for_dim(dim);
        let module = OutputRouterModule::new(&cfg, &infer_device).load_checkpoint(path)?;
        Self::from_module(&module, cfg)
    }

    pub fn config(&self) -> &OutputRouterConfig {
        &self.config
    }

    pub fn dim(&self) -> usize {
        self.config.dim
    }

    /// Evaluates raw neural channel logits `[NUM_DECODER_CHANNELS]` on host CPU (`< 0.05 ms`).
    pub fn infer_logits(
        &self,
        ws_summary: &[f32],
        ctx_state: &[f32],
        cues: PolicyCueFeatures,
    ) -> Result<[f32; NUM_DECODER_CHANNELS], WorkspaceError> {
        let d = self.config.dim;
        if ws_summary.len() != d || ctx_state.len() != d {
            return Err(WorkspaceError::InvalidConfig(format!(
                "output router expected dim {d}, got ({}, {})",
                ws_summary.len(),
                ctx_state.len()
            )));
        }
        let ws = if l2_norm(ws_summary) > 1e-6 {
            l2_normalize(ws_summary)
        } else {
            vec![0.0; d]
        };
        let ctx = if l2_norm(ctx_state) > 1e-6 {
            l2_normalize(ctx_state)
        } else {
            vec![0.0; d]
        };
        let cue_v = cues.to_vec();
        let mut x = Vec::with_capacity(d * 2 + POLICY_CUE_DIM);
        x.extend_from_slice(&ws);
        x.extend_from_slice(&ctx);
        x.extend_from_slice(&cue_v);

        let mut h1 = linear_forward_host(
            &x,
            &self.fc1_w,
            &self.fc1_b,
            d * 2 + POLICY_CUE_DIM,
            self.config.hidden1,
        );
        layernorm_gelu_host(&mut h1, &self.ln1_gamma, &self.ln1_beta);

        let mut h2 = linear_forward_host(
            &h1,
            &self.fc2_w,
            &self.fc2_b,
            self.config.hidden1,
            self.config.hidden2,
        );
        layernorm_gelu_host(&mut h2, &self.ln2_gamma, &self.ln2_beta);

        let logits = linear_forward_host(
            &h2,
            &self.head_w,
            &self.head_b,
            self.config.hidden2,
            NUM_DECODER_CHANNELS,
        );
        let mut out = [0.0f32; NUM_DECODER_CHANNELS];
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = logits.get(i).copied().unwrap_or(0.0);
        }
        Ok(out)
    }

    /// Evaluates sparse channel gates coordinated with [`ActiveInferencePolicy`].
    pub fn infer(
        &self,
        ws_summary: &[f32],
        ctx_state: &[f32],
        cues: PolicyCueFeatures,
        policy_probs: &[(PolicyActionKind, f32); 4],
        is_idle: bool,
    ) -> Result<RoutingDecision, WorkspaceError> {
        let mut logits = self.infer_logits(ws_summary, ctx_state, cues)?;
        let p_ruminate = policy_probs
            .iter()
            .find(|(k, _)| *k == PolicyActionKind::InternalRuminate)
            .map(|(_, p)| *p)
            .unwrap_or(0.0);

        // Coordinate with ActiveInferencePolicy: calm idle rumination suppresses external channels.
        let force_silent = is_idle
            && p_ruminate >= self.config.silent_inhibit_threshold
            && cues.surprise_norm < 0.35;
        if force_silent {
            logits[DecoderChannelKind::Silent.index()] += 6.0;
        }

        let probs = softmax_channels(&logits);
        let mut all_gates: Vec<(DecoderChannelKind, f32)> = (0..NUM_DECODER_CHANNELS)
            .map(|i| (DecoderChannelKind::from_index(i), probs[i]))
            .collect();
        all_gates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.index().cmp(&b.0.index())));

        let top_channel = all_gates
            .first()
            .map(|(k, _)| k.clone())
            .unwrap_or(DecoderChannelKind::Silent);
        let silent_prob = probs[DecoderChannelKind::Silent.index()];
        let is_silent = force_silent
            || (top_channel == DecoderChannelKind::Silent
                && silent_prob >= self.config.silent_inhibit_threshold);

        let selected = if is_silent {
            Vec::new()
        } else {
            all_gates
                .iter()
                .filter(|(k, p)| {
                    *k != DecoderChannelKind::Silent && *p >= self.config.gate_threshold
                })
                .take(self.config.top_k.max(1))
                .cloned()
                .collect()
        };

        Ok(RoutingDecision {
            probs,
            selected,
            all_gates,
            top_channel,
            is_silent,
        })
    }
}

/// Supervised training sample for [`OutputRouterModule`].
#[derive(Debug, Clone)]
pub struct RouterSample {
    pub ws_summary: Vec<f32>,
    pub ctx_state: Vec<f32>,
    pub cues: PolicyCueFeatures,
    pub target_channel: usize,
}

/// Hyperparameters for training [`OutputRouterModule`].
#[derive(Debug, Clone)]
pub struct RouterTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub weight_decay: f32,
}

impl Default for RouterTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 30,
            batch_size: 32,
            max_lr: 4.0e-3,
            min_lr: 4.0e-4,
            weight_decay: 1.0e-4,
        }
    }
}

/// Per-epoch training telemetry for [`train_output_router`].
#[derive(Debug, Clone)]
pub struct RouterEpochReport {
    pub epoch: usize,
    pub train_loss: f32,
    pub val_acc: f32,
    pub lr: f64,
    pub elapsed_secs: f32,
}

/// Validation report for [`evaluate_output_router`].
#[derive(Debug, Clone)]
pub struct RouterEvalReport {
    pub samples: usize,
    pub top1_acc: f32,
    pub channel_usage: [f32; NUM_DECODER_CHANNELS],
}

/// Counterfactual modality-swap verification report (`arXiv:2607.27530`) proving that
/// [`OutputRouterModule`] routes by `512d` semantics rather than surface cue channelization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterCounterfactualReport {
    pub cue_swap_samples: usize,
    pub cue_swap_top1_flip_rate: f32,
    pub cue_swap_tv_dist: f32,
    pub semantic_swap_pairs: usize,
    pub semantic_swap_top1_change_rate: f32,
    pub semantic_swap_tv_dist: f32,
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn rand_f32(state: &mut u64) -> f32 {
    ((next_u64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Returns a deterministic semantic prototype direction in `dim` for channel index `0..8`.
/// Used consistently during router training and `router-demo` / `decoders-demo` probes.
pub fn channel_semantic_prototype(channel: &DecoderChannelKind, dim: usize) -> Vec<f32> {
    let tag = format!("noema:output_router:semantic_proto:{}", channel.index());
    deterministic_unit_vec(stable_hash(tag.as_bytes()), dim)
}

/// Generates balanced synthetic `(train, val)` routing datasets grounded in `memory`'s embeddings.
///
/// Crucially, surface modality cues (`has_text`, `has_visual`) are **randomized independently**
/// across all non-`Silent` channels so `OutputRouterModule` cannot cheat via surface-modality
/// channelization (`arXiv:2607.27530`) and must read the intact `512d` semantic manifold.
pub fn build_router_training_dataset(
    memory: &AssociativeMemory,
    train_count: usize,
    val_count: usize,
    seed: u64,
) -> (Vec<RouterSample>, Vec<RouterSample>) {
    let dim = memory.dim().max(1);
    let mut rng = seed.wrapping_add(0x51a7_3c91_204b_8e3d);
    let mut pool: Vec<Vec<f32>> = memory
        .concept_order()
        .iter()
        .filter_map(|&cid| memory.concept_embedding(cid).map(|e| e.to_vec()))
        .take(512)
        .collect();
    if pool.is_empty() {
        for k in 0..32u64 {
            pool.push(deterministic_unit_vec(k + 101, dim));
        }
    }

    let protos: Vec<Vec<f32>> = DecoderChannelKind::builtin_all()
        .iter()
        .map(|ch| channel_semantic_prototype(ch, dim))
        .collect();

    let total = train_count + val_count;
    let mut all = Vec::with_capacity(total);
    for idx in 0..total {
        let ch = idx % NUM_DECODER_CHANNELS;
        let base_a = &pool[(next_u64(&mut rng) as usize) % pool.len()];
        let base_b = &pool[(next_u64(&mut rng) as usize) % pool.len()];
        let proto = &protos[ch];

        let (ws_summary, ctx_state, cues) = if ch == DecoderChannelKind::Silent.index() {
            let ws = blend_unit_vecs(&[(proto, 0.72), (base_a, 0.28)], dim);
            let ctx = blend_unit_vecs(&[(proto, 0.65), (base_b, 0.35)], dim);
            let cues = PolicyCueFeatures {
                is_idle: 1.0,
                has_text: 0.0,
                has_visual: 0.0,
                unknown_ratio: 0.0,
                surprise_norm: rand_f32(&mut rng) * 0.12,
                top_active_strength: rand_f32(&mut rng) * 0.15,
                top_recall_strength: rand_f32(&mut rng) * 0.20,
                idle_streak_norm: 0.50 + rand_f32(&mut rng) * 0.50,
            };
            (ws, ctx, cues)
        } else {
            let ws = blend_unit_vecs(&[(proto, 0.78), (base_a, 0.22)], dim);
            let ctx = blend_unit_vecs(&[(proto, 0.70), (base_b, 0.30)], dim);
            // Independent randomized surface modality flags prevent cue-based channelization.
            let has_text = if (next_u64(&mut rng) & 1) == 0 { 1.0 } else { 0.0 };
            let has_visual = if (next_u64(&mut rng) & 1) == 0 { 1.0 } else { 0.0 };
            let cues = PolicyCueFeatures {
                is_idle: 0.0,
                has_text,
                has_visual,
                unknown_ratio: rand_f32(&mut rng) * 0.40,
                surprise_norm: 0.20 + rand_f32(&mut rng) * 0.75,
                top_active_strength: 0.45 + rand_f32(&mut rng) * 0.55,
                top_recall_strength: 0.25 + rand_f32(&mut rng) * 0.70,
                idle_streak_norm: 0.0,
            };
            (ws, ctx, cues)
        };

        all.push(RouterSample {
            ws_summary,
            ctx_state,
            cues,
            target_channel: ch,
        });
    }

    let val = all.split_off(train_count.min(all.len()));
    (all, val)
}

fn pack_router_batch(
    samples: &[&RouterSample],
    dim: usize,
    device: &Device,
) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
    let b = samples.len();
    let mut ws = Vec::with_capacity(b * dim);
    let mut ctx = Vec::with_capacity(b * dim);
    let mut cues = Vec::with_capacity(b * POLICY_CUE_DIM);
    let mut targets = vec![0.0f32; b * NUM_DECODER_CHANNELS];
    for (row, s) in samples.iter().enumerate() {
        ws.extend_from_slice(&s.ws_summary);
        ctx.extend_from_slice(&s.ctx_state);
        cues.extend_from_slice(&s.cues.to_vec());
        if s.target_channel < NUM_DECODER_CHANNELS {
            targets[row * NUM_DECODER_CHANNELS + s.target_channel] = 1.0;
        }
    }
    (
        Tensor::<2>::from_data(TensorData::new(ws, [b, dim]), device),
        Tensor::<2>::from_data(TensorData::new(ctx, [b, dim]), device),
        Tensor::<2>::from_data(TensorData::new(cues, [b, POLICY_CUE_DIM]), device),
        Tensor::<2>::from_data(TensorData::new(targets, [b, NUM_DECODER_CHANNELS]), device),
    )
}

fn log_softmax_2d(logits: Tensor<2>) -> Tensor<2> {
    let shifted = logits.clone() - logits.max_dim(1);
    let log_sum = shifted.clone().exp().sum_dim(1).log();
    shifted - log_sum
}

/// Evaluates validation accuracy and per-channel usage of [`OutputRouterModule`].
pub fn evaluate_output_router(
    module: &OutputRouterModule,
    val: &[RouterSample],
    batch_size: usize,
    device: &Device,
) -> Result<RouterEvalReport, WorkspaceError> {
    if val.is_empty() {
        return Ok(RouterEvalReport {
            samples: 0,
            top1_acc: 0.0,
            channel_usage: [0.0; NUM_DECODER_CHANNELS],
        });
    }
    let infer_device = device.clone().without_autodiff();
    let valid_mod = module.clone().valid().to_device(&infer_device);
    let d = valid_mod.dim;
    let bs = batch_size.max(1);
    let mut correct = 0usize;
    let mut counts = [0usize; NUM_DECODER_CHANNELS];

    for chunk in val.chunks(bs) {
        let refs: Vec<&RouterSample> = chunk.iter().collect();
        let (ws_t, ctx_t, cue_t, _) = pack_router_batch(&refs, d, &infer_device);
        let logits = valid_mod.forward(ws_t, ctx_t, cue_t);
        let vals = logits
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        for (i, sample) in chunk.iter().enumerate() {
            let row = &vals[i * NUM_DECODER_CHANNELS..(i + 1) * NUM_DECODER_CHANNELS];
            let pred = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| k)
                .unwrap_or(0);
            counts[pred] += 1;
            if pred == sample.target_channel {
                correct += 1;
            }
        }
    }

    let n = val.len() as f32;
    let mut usage = [0.0f32; NUM_DECODER_CHANNELS];
    for (dst, &cnt) in usage.iter_mut().zip(counts.iter()) {
        *dst = cnt as f32 / n;
    }
    Ok(RouterEvalReport {
        samples: val.len(),
        top1_acc: correct as f32 / n,
        channel_usage: usage,
    })
}

/// Trains [`OutputRouterModule`] with AdamW + cosine LR schedule.
pub fn train_output_router(
    mut module: OutputRouterModule,
    train: &[RouterSample],
    val: &[RouterSample],
    cfg: &RouterTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&RouterEpochReport),
) -> Result<(OutputRouterModule, Vec<RouterEpochReport>), WorkspaceError> {
    let mut optim = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    let d = module.dim;
    let bs = cfg.batch_size.max(1);
    let mut indices: Vec<usize> = (0..train.len()).collect();
    let mut shuffle_rng = 0x9b0d_7a24_6e18_c351u64;
    let mut reports = Vec::with_capacity(cfg.epochs);

    for ep in 0..cfg.epochs {
        let t0 = Instant::now();
        for i in (1..indices.len()).rev() {
            let j = (next_u64(&mut shuffle_rng) as usize) % (i + 1);
            indices.swap(i, j);
        }

        let progress = if cfg.epochs <= 1 {
            1.0
        } else {
            (ep as f64) / ((cfg.epochs - 1) as f64)
        };
        let lr = cfg.min_lr
            + 0.5 * (cfg.max_lr - cfg.min_lr) * (1.0 + (std::f64::consts::PI * progress).cos());

        let mut loss_sum = 0.0f32;
        let mut steps = 0usize;
        for batch_idx in indices.chunks(bs) {
            let batch_refs: Vec<&RouterSample> = batch_idx.iter().map(|&i| &train[i]).collect();
            let (ws_t, ctx_t, cue_t, tgt_t) = pack_router_batch(&batch_refs, d, device);
            let logits = module.forward(ws_t, ctx_t, cue_t);
            let log_probs = log_softmax_2d(logits);
            let ce_loss = (-(tgt_t * log_probs).sum_dim(1)).mean();

            let lv = ce_loss
                .clone()
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .first()
                .copied()
                .unwrap_or(0.0);
            if lv.is_finite() {
                loss_sum += lv;
                steps += 1;
            }

            let grads = ce_loss.backward();
            let grads = GradientsParams::from_grads(grads, &module);
            module = optim.step(lr, module, grads);
        }

        let eval = evaluate_output_router(&module, val, bs, device)?;
        let report = RouterEpochReport {
            epoch: ep + 1,
            train_loss: if steps > 0 {
                loss_sum / (steps as f32)
            } else {
                0.0
            },
            val_acc: eval.top1_acc,
            lr,
            elapsed_secs: t0.elapsed().as_secs_f32(),
        };
        on_epoch(&report);
        reports.push(report);
    }

    Ok((module, reports))
}

fn tv_distance_channels(
    a: &[f32; NUM_DECODER_CHANNELS],
    b: &[f32; NUM_DECODER_CHANNELS],
) -> f32 {
    0.5 * a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
}

fn argmax_channel(probs: &[f32; NUM_DECODER_CHANNELS]) -> usize {
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Runs counterfactual cue-swap (`swap(has_text, has_visual)`) and semantic-swap probes on
/// [`HostOutputRouterCache`] to verify routing is driven by `512d` semantics rather than
/// surface modality channelization (`arXiv:2607.27530`).
pub fn evaluate_router_counterfactual(
    cache: &HostOutputRouterCache,
    val: &[RouterSample],
) -> Result<RouterCounterfactualReport, WorkspaceError> {
    let active_samples: Vec<&RouterSample> = val
        .iter()
        .filter(|s| s.target_channel != DecoderChannelKind::Silent.index())
        .collect();

    // 1. Cue-swap probe: swap (has_text, has_visual) on asymmetric non-idle samples while holding
    //    the 512d semantic vectors fixed.
    let mut cue_swap_samples = 0usize;
    let mut cue_flips = 0usize;
    let mut cue_tv_sum = 0.0f32;
    for s in &active_samples {
        if (s.cues.has_text - s.cues.has_visual).abs() < 0.5 {
            continue;
        }
        let orig_probs = softmax_channels(&cache.infer_logits(&s.ws_summary, &s.ctx_state, s.cues)?);
        let mut swapped_cues = s.cues;
        std::mem::swap(&mut swapped_cues.has_text, &mut swapped_cues.has_visual);
        let swap_probs =
            softmax_channels(&cache.infer_logits(&s.ws_summary, &s.ctx_state, swapped_cues)?);
        cue_swap_samples += 1;
        if argmax_channel(&orig_probs) != argmax_channel(&swap_probs) {
            cue_flips += 1;
        }
        cue_tv_sum += tv_distance_channels(&orig_probs, &swap_probs);
    }

    // 2. Semantic-swap probe: pair samples with distinct target channels, swap their 512d latent
    //    payloads while keeping original PolicyCueFeatures fixed.
    let mut sem_pairs = 0usize;
    let mut sem_changes = 0usize;
    let mut sem_tv_sum = 0.0f32;
    for i in 0..active_samples.len() {
        let a = active_samples[i];
        let b = active_samples[(i + 1) % active_samples.len()];
        if a.target_channel == b.target_channel {
            continue;
        }
        let orig_probs = softmax_channels(&cache.infer_logits(&a.ws_summary, &a.ctx_state, a.cues)?);
        let swap_probs = softmax_channels(&cache.infer_logits(&b.ws_summary, &b.ctx_state, a.cues)?);
        sem_pairs += 1;
        if argmax_channel(&orig_probs) != argmax_channel(&swap_probs) {
            sem_changes += 1;
        }
        sem_tv_sum += tv_distance_channels(&orig_probs, &swap_probs);
    }

    Ok(RouterCounterfactualReport {
        cue_swap_samples,
        cue_swap_top1_flip_rate: if cue_swap_samples > 0 {
            cue_flips as f32 / cue_swap_samples as f32
        } else {
            0.0
        },
        cue_swap_tv_dist: if cue_swap_samples > 0 {
            cue_tv_sum / cue_swap_samples as f32
        } else {
            0.0
        },
        semantic_swap_pairs: sem_pairs,
        semantic_swap_top1_change_rate: if sem_pairs > 0 {
            sem_changes as f32 / sem_pairs as f32
        } else {
            0.0
        },
        semantic_swap_tv_dist: if sem_pairs > 0 {
            sem_tv_sum / sem_pairs as f32
        } else {
            0.0
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_memory::seed_english_lexicon;

    #[test]
    fn host_output_router_matches_burn_forward_within_1e4() {
        let device = Device::flex();
        device.seed(19);
        let dim = 32;
        let cfg = OutputRouterConfig::for_dim(dim);
        let module = OutputRouterModule::new(&cfg, &device);
        let cache = HostOutputRouterCache::from_module(&module, cfg).expect("build cache");

        let ws = deterministic_unit_vec(101, dim);
        let ctx = deterministic_unit_vec(202, dim);
        let cues = PolicyCueFeatures {
            is_idle: 0.0,
            has_text: 1.0,
            has_visual: 0.0,
            unknown_ratio: 0.1,
            surprise_norm: 0.45,
            top_active_strength: 0.9,
            top_recall_strength: 0.6,
            idle_streak_norm: 0.0,
        };

        let ws_t = Tensor::<2>::from_data(TensorData::new(ws.clone(), [1, dim]), &device);
        let ctx_t = Tensor::<2>::from_data(TensorData::new(ctx.clone(), [1, dim]), &device);
        let cue_t = Tensor::<2>::from_data(
            TensorData::new(cues.to_vec().to_vec(), [1, POLICY_CUE_DIM]),
            &device,
        );
        let burn_logits = module
            .forward(ws_t, ctx_t, cue_t)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let host_logits = cache.infer_logits(&ws, &ctx, cues).expect("host infer");
        let max_diff = burn_logits
            .iter()
            .zip(host_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "HostOutputRouterCache diverged from Burn forward: max_diff={max_diff}"
        );
    }

    #[test]
    fn output_router_learns_semantic_routing_and_passes_counterfactual_swaps() {
        let device = Device::flex();
        device.seed(42);
        let dim = 32;
        let mem = seed_english_lexicon(dim);
        let (train, val) = build_router_training_dataset(&mem, 320, 96, 2026);
        let cfg = OutputRouterConfig::for_dim(dim);
        let module = OutputRouterModule::new(&cfg, &device.clone().autodiff());
        let train_cfg = RouterTrainConfig {
            epochs: 14,
            batch_size: 32,
            max_lr: 6.0e-3,
            min_lr: 5.0e-4,
            weight_decay: 1.0e-4,
        };
        let (trained, _reports) = train_output_router(
            module,
            &train,
            &val,
            &train_cfg,
            &device.clone().autodiff(),
            |_| {},
        )
        .expect("router training succeeds");

        let eval = evaluate_output_router(&trained, &val, 32, &device).expect("eval");
        assert!(
            eval.top1_acc >= 0.90,
            "expected >=90% router val acc, got {:.2}%",
            eval.top1_acc * 100.0
        );

        let cache = HostOutputRouterCache::from_module(&trained.valid(), cfg).expect("host cache");
        let cf = evaluate_router_counterfactual(&cache, &val).expect("counterfactual");
        assert!(
            cf.cue_swap_samples >= 10 && cf.cue_swap_top1_flip_rate < 0.08,
            "router must not channelize on surface modality cues: {cf:?}"
        );
        assert!(
            cf.semantic_swap_pairs >= 10 && cf.semantic_swap_top1_change_rate >= 0.85,
            "router must follow 512d semantics on semantic swap: {cf:?}"
        );
    }
}
