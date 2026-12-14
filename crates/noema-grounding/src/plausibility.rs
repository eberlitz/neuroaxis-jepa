//! Milestone 53a: Additive Causal & Commonsense Plausibility JEPA Scorer (`PlausibilityScorer`).
//!
//! Operates strictly over `512d` `ContextualTextEncoder` embeddings (zero core retrain, `< 5 MiB`
//! checkpoint `plausibility_{dim}d.bpk`), combining:
//! 1. An **asymmetric Premise -> Consequence JEPA predictor** `pred_c = L2Norm(h_p + MLP(h_p))`
//!    measuring directional causal/commonsense alignment `cos(pred_c, h_c)`.
//! 2. A **joint interaction plausibility classifier** over `[h_p, h_c, h_pc, h_p ⊙ h_c, |h_p - h_c|]`
//!    trained with hard negatives (same-relation, same-document, antonym/in-batch) strictly on
//!    leak-free `ConceptNet 5.7.0`, `SimpleWiki`, `TinyStories`, and `WordNet 3.0`.

use std::fs;
use std::path::Path;

use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::{TensorData, activation};

use crate::GroundingError;

/// Configuration for [`PlausibilityScorer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlausibilityConfig {
    pub dim: usize,
    pub hidden: usize,
}

impl PlausibilityConfig {
    pub const fn for_dim(dim: usize) -> Self {
        let h = if dim >= 256 { 384 } else { 128 };
        Self { dim, hidden: h }
    }
}

/// Additive Burn `0.22.1` Premise -> Consequence JEPA + Bilinear Interaction Plausibility Scorer.
#[derive(Module, Debug)]
pub struct PlausibilityScorer {
    pred_fc1: Linear,
    pred_ln: LayerNorm,
    pred_fc2: Linear,
    pair_fc1: Linear,
    pair_ln: LayerNorm,
    pair_fc2: Linear,
    pair_out: Linear,
    dim: usize,
}

fn l2_normalize_rows(x: Tensor<2>, dim: usize) -> Tensor<2> {
    let norm = x
        .clone()
        .square()
        .sum_dim(1)
        .clamp_min(1e-8)
        .sqrt()
        .repeat_dim(1, dim);
    x / norm
}

impl PlausibilityScorer {
    pub fn new(cfg: &PlausibilityConfig, device: &Device) -> Self {
        let d = cfg.dim.max(8);
        let h = cfg.hidden.max(32);
        let h2 = (h / 2).max(16);
        Self {
            pred_fc1: LinearConfig::new(d, h).init(device),
            pred_ln: LayerNormConfig::new(h).init(device),
            pred_fc2: LinearConfig::new(h, d).init(device),
            pair_fc1: LinearConfig::new(d * 5, h).init(device),
            pair_ln: LayerNormConfig::new(h).init(device),
            pair_fc2: LinearConfig::new(h, h2).init(device),
            pair_out: LinearConfig::new(h2, 1).init(device),
            dim: d,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Asymmetric residual JEPA predictor: predicts the L2-normalized consequence direction from `h_p`.
    pub fn predict_consequence(&self, h_p: Tensor<2>) -> Tensor<2> {
        let delta = self
            .pred_fc2
            .forward(activation::silu(self.pred_ln.forward(self.pred_fc1.forward(h_p.clone()))));
        l2_normalize_rows(h_p + delta, self.dim)
    }

    /// Joint interaction plausibility logit from `[h_p, h_c, h_pc, h_p * h_c, |h_p - h_c|]`.
    pub fn forward_pair_logit(
        &self,
        h_p: Tensor<2>,
        h_c: Tensor<2>,
        h_pc: Tensor<2>,
    ) -> Tensor<1> {
        let prod = h_p.clone() * h_c.clone();
        let diff = (h_p.clone() - h_c.clone()).abs();
        let feat = Tensor::cat(vec![h_p, h_c, h_pc, prod, diff], 1);
        let h1 = activation::silu(self.pair_ln.forward(self.pair_fc1.forward(feat)));
        let h2 = activation::silu(self.pair_fc2.forward(h1));
        self.pair_out.forward(h2).squeeze_dim::<1>(1)
    }

    /// Combined forward pass returning `(pred_c_unit [B, dim], pair_logits [B])`.
    pub fn forward_scores(
        &self,
        h_p: Tensor<2>,
        h_c: Tensor<2>,
        h_pc: Tensor<2>,
    ) -> (Tensor<2>, Tensor<1>) {
        let pred_c = self.predict_consequence(h_p.clone());
        let logits = self.forward_pair_logit(h_p, h_c, h_pc);
        (pred_c, logits)
    }

    /// Batched read-only plausibility scoring for `(premise, choice, combined)` unit vectors.
    /// Returns bounded scores in `[-1.0, 1.0]`: `0.45 * cos(pred(h_p), h_c) + 0.55 * tanh(logit * 0.5)`.
    pub fn score_pairs_batch(
        &self,
        h_p_vecs: &[Vec<f32>],
        h_c_vecs: &[Vec<f32>],
        h_pc_vecs: &[Vec<f32>],
        device: &Device,
    ) -> Result<Vec<f32>, GroundingError> {
        let n = h_p_vecs.len().min(h_c_vecs.len()).min(h_pc_vecs.len());
        if n == 0 {
            return Ok(Vec::new());
        }
        let d = self.dim;
        let infer_dev = device.clone().without_autodiff();
        let valid = self.clone().valid().to_device(&infer_dev);
        let mut out = Vec::with_capacity(n);

        for chunk_start in (0..n).step_by(256) {
            let chunk_end = (chunk_start + 256).min(n);
            let b = chunk_end - chunk_start;
            let mut p_flat = Vec::with_capacity(b * d);
            let mut c_flat = Vec::with_capacity(b * d);
            let mut pc_flat = Vec::with_capacity(b * d);
            for i in chunk_start..chunk_end {
                p_flat.extend_from_slice(&h_p_vecs[i][..d]);
                c_flat.extend_from_slice(&h_c_vecs[i][..d]);
                pc_flat.extend_from_slice(&h_pc_vecs[i][..d]);
            }
            let hp = Tensor::<2>::from_data(TensorData::new(p_flat, [b, d]), &infer_dev);
            let hc = Tensor::<2>::from_data(TensorData::new(c_flat, [b, d]), &infer_dev);
            let hpc = Tensor::<2>::from_data(TensorData::new(pc_flat, [b, d]), &infer_dev);
            let (pred_c, logits) = valid.forward_scores(hp, hc.clone(), hpc);
            let jepa_cos = (pred_c * hc).sum_dim(1).squeeze_dim::<1>(1);
            let combined = jepa_cos.mul_scalar(0.45) + logits.mul_scalar(0.5).tanh().mul_scalar(0.55);
            let vals = combined
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            out.extend(vals);
        }
        Ok(out)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), GroundingError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| GroundingError::Store(format!("failed creating dir: {e}")))?;
        }
        self.clone()
            .into_record()
            .save(path)
            .map_err(|e| GroundingError::Store(e.to_string()))
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, GroundingError> {
        let record = ModuleRecord::load(path).map_err(|e| GroundingError::Store(e.to_string()))?;
        self.try_load_record(record)
            .map_err(|e| GroundingError::Store(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::{AdamWConfig, GradientsParams};
    use noema_core::deterministic_unit_vec;

    #[test]
    fn plausibility_scorer_checkpoint_roundtrip() {
        let dev = Device::flex();
        let cfg = PlausibilityConfig::for_dim(64);
        let model = PlausibilityScorer::new(&cfg, &dev);
        let path = std::env::temp_dir().join(format!(
            "noema_plausibility_rt_{}.bpk",
            std::process::id()
        ));
        model.save_checkpoint(&path).expect("save plausibility");
        let loaded = PlausibilityScorer::new(&cfg, &dev)
            .load_checkpoint(&path)
            .expect("load plausibility");

        let p = vec![deterministic_unit_vec(11, 64)];
        let c = vec![deterministic_unit_vec(22, 64)];
        let pc = vec![deterministic_unit_vec(33, 64)];
        let s1 = model.score_pairs_batch(&p, &c, &pc, &dev).expect("s1");
        let s2 = loaded.score_pairs_batch(&p, &c, &pc, &dev).expect("s2");
        let _ = fs::remove_file(&path);
        assert!((s1[0] - s2[0]).abs() < 1e-5, "s1={} vs s2={}", s1[0], s2[0]);
    }

    #[test]
    fn plausibility_scorer_learns_asymmetric_premise_consequence() {
        let dev = Device::flex().autodiff();
        dev.seed(53);
        let cfg = PlausibilityConfig::for_dim(64);
        let mut model = PlausibilityScorer::new(&cfg, &dev);
        let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();

        let p_vecs: Vec<Vec<f32>> = (0..16).map(|i| deterministic_unit_vec(100 + i, 64)).collect();
        let c_pos: Vec<Vec<f32>> = (0..16).map(|i| deterministic_unit_vec(200 + i, 64)).collect();
        let c_neg: Vec<Vec<f32>> = (0..16).map(|i| deterministic_unit_vec(300 + i, 64)).collect();

        let flat = |vs: &[Vec<f32>]| -> Tensor<2> {
            let mut f = Vec::with_capacity(vs.len() * 64);
            for v in vs {
                f.extend_from_slice(v);
            }
            Tensor::<2>::from_data(TensorData::new(f, [vs.len(), 64]), &dev)
        };

        for _ in 0..40 {
            let hp = flat(&p_vecs);
            let hcp = flat(&c_pos);
            let hcn = flat(&c_neg);
            let (pred_c, pos_log) = model.forward_scores(hp.clone(), hcp.clone(), hcp.clone());
            let neg_log = model.forward_pair_logit(hp, hcn.clone(), hcn);
            let jepa_loss = ((pred_c * hcp).sum_dim(1).mean() * -1.0) + 1.0;
            let rank_loss = activation::softplus(neg_log - pos_log + 1.0, 1.0).mean();
            let loss = jepa_loss * 0.5 + rank_loss;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(3e-3, model, grads);
        }

        let pos_s = model
            .score_pairs_batch(&p_vecs, &c_pos, &c_pos, &dev.clone().without_autodiff())
            .expect("pos");
        let neg_s = model
            .score_pairs_batch(&p_vecs, &c_neg, &c_neg, &dev.clone().without_autodiff())
            .expect("neg");
        let pos_mean = pos_s.iter().sum::<f32>() / (pos_s.len() as f32);
        let neg_mean = neg_s.iter().sum::<f32>() / (neg_s.len() as f32);
        assert!(
            pos_mean - neg_mean > 0.3,
            "expected positive pairs to beat negative pairs: pos={pos_mean:.4} vs neg={neg_mean:.4}"
        );
    }
}
