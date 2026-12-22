//! Text Encoder B (`M118`, `R-275` ColBERT): a `dim -> 64` late-interaction sense head over frozen
//! [`ContextualTextEncoder`] token states, compared with MaxSim instead of one mean-pooled vector.

use std::path::Path;

use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{TensorData, activation};

use crate::GroundingError;
use crate::contextual_text::{
    CTX_MAX_SEQ_LEN, ContextualTextEncoder, build_contextual_text_batch_trimmed_with_lex,
    lookup_with_morph,
};

/// Per-token width of the late-interaction space.
pub const SENSE_DIM: usize = 64;
/// Inverse temperature the head is trained with; `softmax(SENSE_LOGIT_SCALE * maxsim)` is its posterior.
pub const SENSE_LOGIT_SCALE: f32 = 20.0;

/// Pre-norm residual MLP (`dim -> 2*dim -> dim -> 64`, ~1.08M params at `dim = 512`, ~4.14 MiB
/// FP32 `.bpk`) over frozen contextual token states (`sense_head_64d.bpk`).
#[derive(Module, Debug)]
pub struct SenseHead {
    norm1: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    norm2: LayerNorm,
    proj: Linear,
}

impl SenseHead {
    pub fn new(dim: usize, device: &Device) -> Self {
        let hidden = dim * 2;
        Self {
            norm1: LayerNormConfig::new(dim).init(device),
            fc1: LinearConfig::new(dim, hidden).init(device),
            fc2: LinearConfig::new(hidden, dim).init(device),
            norm2: LayerNormConfig::new(dim).init(device),
            proj: LinearConfig::new(dim, SENSE_DIM).with_bias(false).init(device),
        }
    }

    /// Projects `[B, L, dim]` token states through the residual MLP to unit rows `[B, L, 64]`.
    pub fn forward(&self, tokens: Tensor<3>) -> Tensor<3> {
        let h = self.fc2.forward(activation::gelu(
            self.fc1.forward(self.norm1.forward(tokens.clone())),
        ));
        let res = self.norm2.forward(tokens + h);
        let out = self.proj.forward(res);
        let norm = out.clone().square().sum_dim(2).clamp_min(1e-8).sqrt();
        out / norm
    }

    /// Projects a batch of `[dim]` vectors (e.g. masked target vectors `z_m1`, `z_m2`) to `64d`
    /// unit vectors via [`Self::forward`].
    pub fn project_vectors(
        &self,
        vecs: &[&[f32]],
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError> {
        if vecs.is_empty() {
            return Ok(Vec::new());
        }
        let dim = vecs[0].len();
        let infer_dev = device.clone().without_autodiff();
        let mut flat = Vec::with_capacity(vecs.len() * dim);
        for v in vecs {
            if v.len() != dim {
                return Err(GroundingError::TensorRead(format!(
                    "SenseHead::project_vectors dimension mismatch: expected {dim}, got {}",
                    v.len()
                )));
            }
            flat.extend_from_slice(v);
        }
        let t = Tensor::<3>::from_data(TensorData::new(flat, [vecs.len(), 1, dim]), &infer_dev);
        let out = self
            .forward(t)
            .try_into_data()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
        Ok(out
            .as_chunks::<SENSE_DIM>()
            .0
            .iter()
            .map(|c| c.to_vec())
            .collect())
    }

    /// Encodes `(tokens, masked_position)` items into row-major `[n_tokens * 64]` unit matrices.
    pub fn encode_tokens<'a, F>(
        &self,
        encoder: &ContextualTextEncoder,
        items: &[(Vec<String>, Option<usize>)],
        lookup: F,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError>
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        let infer_dev = device.clone().without_autodiff();
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(128) {
            let batch = build_contextual_text_batch_trimmed_with_lex(
                chunk,
                encoder.dim(),
                &lookup,
                &infer_dev,
            );
            let stride = batch.word_ids.dims()[1] * SENSE_DIM;
            let (_, _, tok_unit, _) = encoder.forward_full(&batch);
            let flat = self
                .forward(tok_unit)
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            for (row, (toks, _)) in flat.chunks_exact(stride).zip(chunk) {
                // Row 0 is `[CLS]`.
                let n = toks.len().min(CTX_MAX_SEQ_LEN);
                out.push(row[SENSE_DIM..SENSE_DIM * (n + 1)].to_vec());
            }
        }
        Ok(out)
    }

    /// Like [`Self::encode_tokens`], but runs the full sequence through the encoder so syntax and
    /// `[MASK]` context stay intact, then retains the `[MASK]` target token (when present) together
    /// with grounded content tokens (falling back to non-empty `[MASK]` / `>= 3`-char / all tokens).
    pub fn encode_content_tokens<'a, F>(
        &self,
        encoder: &ContextualTextEncoder,
        items: &[(Vec<String>, Option<usize>)],
        lookup: F,
        device: &Device,
    ) -> Result<Vec<Vec<f32>>, GroundingError>
    where
        F: Fn(&str) -> Option<&'a [f32]>,
    {
        let infer_dev = device.clone().without_autodiff();
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(128) {
            let batch = build_contextual_text_batch_trimmed_with_lex(
                chunk,
                encoder.dim(),
                &lookup,
                &infer_dev,
            );
            let stride = batch.word_ids.dims()[1] * SENSE_DIM;
            let (_, _, tok_unit, _) = encoder.forward_full(&batch);
            let flat = self
                .forward(tok_unit)
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
            for (row, (toks, mpos)) in flat.chunks_exact(stride).zip(chunk) {
                let n = toks.len().min(CTX_MAX_SEQ_LEN);
                let mut selected: Vec<usize> = (0..n)
                    .filter(|&i| {
                        if *mpos == Some(i) {
                            return true;
                        }
                        let clean = toks[i]
                            .trim_matches(|c: char| !c.is_alphanumeric())
                            .to_lowercase();
                        !clean.is_empty() && lookup_with_morph(&clean, &lookup).is_some()
                    })
                    .collect();
                if selected.is_empty() {
                    selected = (0..n)
                        .filter(|&i| {
                            *mpos == Some(i)
                                || toks[i]
                                    .trim_matches(|c: char| !c.is_alphanumeric())
                                    .chars()
                                    .count()
                                    >= 3
                        })
                        .collect();
                }
                if selected.is_empty() {
                    selected = (0..n)
                        .filter(|&i| *mpos == Some(i) || !toks[i].trim().is_empty())
                        .collect();
                }
                let mut vec_out = Vec::with_capacity(selected.len() * SENSE_DIM);
                for i in selected {
                    let off = (i + 1) * SENSE_DIM;
                    vec_out.extend_from_slice(&row[off..off + SENSE_DIM]);
                }
                out.push(vec_out);
            }
        }
        Ok(out)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), GroundingError> {
        crate::save_module_checkpoint_fp32(self, path).map_err(GroundingError::Store)
    }

    pub fn load_checkpoint(self, path: &Path) -> Result<Self, GroundingError> {
        crate::load_module_checkpoint_cast(self, path).map_err(GroundingError::Store)
    }
}

/// Mean over query tokens of the best-matching document token, for row-major 64d unit matrices.
pub fn maxsim(query: &[f32], doc: &[f32]) -> f32 {
    if query.len() < SENSE_DIM || doc.len() < SENSE_DIM {
        return 0.0;
    }
    let (rows, _) = query.as_chunks::<SENSE_DIM>();
    let (docs, _) = doc.as_chunks::<SENSE_DIM>();
    let best = |q: &[f32; SENSE_DIM]| {
        docs.iter()
            .map(|d| q.iter().zip(d).map(|(a, b)| a * b).sum::<f32>())
            .fold(f32::NEG_INFINITY, f32::max)
    };
    rows.iter().map(best).sum::<f32>() / rows.len() as f32
}

/// Differentiable all-pairs MaxSim: `q [B, Lq, D]` against `d [N, Ld, D]` with `1/0` masks -> `[B, N]`.
pub fn maxsim_matrix(
    q: Tensor<3>,
    q_mask: Tensor<2>,
    d: Tensor<3>,
    d_mask: Tensor<2>,
) -> Tensor<2> {
    let [b, lq, dim] = q.dims();
    let [n, ld, _] = d.dims();
    let sims = q
        .reshape([b * lq, dim])
        .matmul(d.reshape([n * ld, dim]).transpose())
        .reshape([b * lq, n, ld]);
    let pad = (d_mask.clone().ones_like() - d_mask.clone())
        .mul_scalar(-1.0e4)
        .reshape([1, n, ld]);
    let best = (sims + pad).max_dim(2).reshape([b, lq, n]);
    let q_len = q_mask.clone().sum_dim(1).clamp_min(1.0);
    let summed = (best * q_mask.reshape([b, lq, 1])).sum_dim(1).reshape([b, n]);
    let doc_nonempty = d_mask
        .sum_dim(1)
        .greater_elem(0.0)
        .float()
        .reshape([1, n]);
    (summed / q_len) * doc_nonempty
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contextual_text::ContextualTextConfig;
    use burn::tensor::TensorData;

    fn words(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn sense_head_encodes_unit_tokens_and_roundtrips() {
        let dev = Device::flex();
        dev.seed(118);
        let enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(64), &dev);
        let head = SenseHead::new(64, &dev);
        let items = vec![
            (words("the river bank flooded"), None),
            (words("bank"), Some(0)),
        ];
        let toks = head.encode_tokens(&enc, &items, |_| None, &dev).expect("encode");
        assert_eq!(toks[0].len(), 4 * SENSE_DIM);
        assert_eq!(toks[1].len(), SENSE_DIM);
        assert!((maxsim(&toks[0], &toks[0]) - 1.0).abs() < 1e-3);
        assert_eq!(maxsim(&[], &toks[0]), 0.0);

        let path = std::env::temp_dir().join(format!("neuroaxis_sense_rt_{}.bpk", std::process::id()));
        head.save_checkpoint(&path).expect("save");
        let loaded = SenseHead::new(64, &dev).load_checkpoint(&path).expect("load");
        let again = loaded.encode_tokens(&enc, &items, |_| None, &dev).expect("encode");
        let _ = std::fs::remove_file(&path);
        assert!((maxsim(&toks[0], &again[0]) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn maxsim_matrix_ignores_padding_and_matches_scalar_maxsim() {
        let dev = Device::flex();
        let unit = |i: usize| (0..SENSE_DIM).map(|j| f32::from(j == i)).collect::<Vec<_>>();
        let q = [unit(0), unit(1)].concat();
        let docs = [unit(0), unit(2), unit(1), unit(1)].concat();
        let t = |v: Vec<f32>, s: [usize; 3]| Tensor::<3>::from_data(TensorData::new(v, s), &dev);
        let m = |v: Vec<f32>, s: [usize; 2]| Tensor::<2>::from_data(TensorData::new(v, s), &dev);
        // The second document's first token matches q[1]; its second token is padding.
        let got = maxsim_matrix(
            t(q.clone(), [1, 2, SENSE_DIM]),
            m(vec![1.0, 1.0], [1, 2]),
            t(docs.clone(), [2, 2, SENSE_DIM]),
            m(vec![1.0, 1.0, 1.0, 0.0], [2, 2]),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("read");
        assert!((got[0] - maxsim(&q, &docs[..2 * SENSE_DIM])).abs() < 1e-6);
        assert!((got[1] - maxsim(&q, &docs[2 * SENSE_DIM..3 * SENSE_DIM])).abs() < 1e-6);

        // An all-zero document mask row must yield 0.0 (matching scalar `maxsim`), not ~-1e4.
        let got_empty = maxsim_matrix(
            t(q, [1, 2, SENSE_DIM]),
            m(vec![1.0, 1.0], [1, 2]),
            t(docs, [2, 2, SENSE_DIM]),
            m(vec![0.0, 0.0, 1.0, 0.0], [2, 2]),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("read empty");
        assert_eq!(got_empty[0], 0.0);
        assert!((got_empty[1] - got[1]).abs() < 1e-6);
    }

    #[test]
    fn encode_content_tokens_keeps_grounded_and_masked_tokens() {
        let dev = Device::flex();
        dev.seed(118);
        let enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(64), &dev);
        let head = SenseHead::new(64, &dev);
        let v = vec![0.1f32; 64];
        let items = vec![
            (words("the river bank flooded"), Some(2)),
            (words("zz qq"), None),
        ];
        let toks = head
            .encode_content_tokens(
                &enc,
                &items,
                |w| matches!(w, "river" | "bank" | "flooded").then_some(v.as_slice()),
                &dev,
            )
            .expect("encode content");
        // "the" is ungrounded; "river", masked "bank" (idx 2), and "flooded" remain.
        assert_eq!(toks[0].len(), 3 * SENSE_DIM);
        // No grounded or >=3-char token -> falls back to all non-empty tokens.
        assert_eq!(toks[1].len(), 2 * SENSE_DIM);

        let proj = head
            .project_vectors(&[v.as_slice(), v.as_slice()], &dev)
            .expect("project_vectors");
        assert_eq!(proj.len(), 2);
        assert_eq!(proj[0].len(), SENSE_DIM);
        assert!((maxsim(&proj[0], &proj[1]) - 1.0).abs() < 1e-3);
    }
}
