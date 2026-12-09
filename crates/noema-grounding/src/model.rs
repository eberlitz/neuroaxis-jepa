//! Shared `256d` VisionBackbone, DefinitionProjector, and burnpack checkpoint helpers.

use std::path::Path;

use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{
    Embedding, EmbeddingConfig, GroupNorm, GroupNormConfig, LayerNorm, LayerNormConfig, Linear,
    LinearConfig, PaddingConfig2d,
};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::activation;

use crate::GroundingError;
use crate::features::{TextFeatureBatch, VOCAB_BUCKETS};

/// Normalizes each row of a `[batch, dim]` matrix to unit L2 norm.
pub fn l2_normalize_rows(x: Tensor<2>, dim: usize) -> Tensor<2> {
    let norm = x
        .clone()
        .square()
        .sum_dim(1)
        .clamp_min(1e-8)
        .sqrt()
        .repeat_dim(1, dim);
    x / norm
}

/// Single shared convolutional vision backbone ("retina" + `256d` conceptual projection).
#[derive(Module, Debug)]
pub struct VisionBackbone {
    stem_conv: Conv2d,
    stem_norm: GroupNorm,
    s1_down: Conv2d,
    s1_down_norm: GroupNorm,
    s1_res: Conv2d,
    s1_res_norm: GroupNorm,
    s2_down: Conv2d,
    s2_down_norm: GroupNorm,
    s2_res: Conv2d,
    s2_res_norm: GroupNorm,
    s3_down: Conv2d,
    s3_down_norm: GroupNorm,
    fc1: Linear,
    fc2: Linear,
    dim: usize,
}

impl VisionBackbone {
    pub fn new(dim: usize, device: &Device) -> Self {
        Self::new_with_width(dim, 48, device)
    }

    pub fn new_with_width(dim: usize, base: usize, device: &Device) -> Self {
        let c1 = base;
        let c2 = base * 2;
        let c3 = base * 4;
        let c4 = (base * 6).min(384).max(c3);
        let groups_for = |ch: usize| -> usize {
            for g in [8usize, 4, 2, 1] {
                if ch >= g * 8 && ch.is_multiple_of(g) {
                    return g;
                }
            }
            1
        };
        Self {
            stem_conv: Conv2dConfig::new([3, c1], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            stem_norm: GroupNormConfig::new(groups_for(c1), c1).init(device),
            s1_down: Conv2dConfig::new([c1, c2], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            s1_down_norm: GroupNormConfig::new(groups_for(c2), c2).init(device),
            s1_res: Conv2dConfig::new([c2, c2], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            s1_res_norm: GroupNormConfig::new(groups_for(c2), c2).init(device),
            s2_down: Conv2dConfig::new([c2, c3], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            s2_down_norm: GroupNormConfig::new(groups_for(c3), c3).init(device),
            s2_res: Conv2dConfig::new([c3, c3], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            s2_res_norm: GroupNormConfig::new(groups_for(c3), c3).init(device),
            s3_down: Conv2dConfig::new([c3, c4], [3, 3])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            s3_down_norm: GroupNormConfig::new(groups_for(c4), c4).init(device),
            fc1: LinearConfig::new(c4, dim).init(device),
            fc2: LinearConfig::new(dim, dim).init(device),
            dim,
        }
    }

    /// Projects `[batch, 3, 32, 32]` RGB images into unit-normalized `[batch, dim]` conceptual vectors.
    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let x = activation::gelu(self.stem_norm.forward(self.stem_conv.forward(images)));

        let x = activation::gelu(self.s1_down_norm.forward(self.s1_down.forward(x)));
        let r1 = activation::gelu(self.s1_res_norm.forward(self.s1_res.forward(x.clone())));
        let x = x + r1;

        let x = activation::gelu(self.s2_down_norm.forward(self.s2_down.forward(x)));
        let r2 = activation::gelu(self.s2_res_norm.forward(self.s2_res.forward(x.clone())));
        let x = x + r2;

        let x = activation::gelu(self.s3_down_norm.forward(self.s3_down.forward(x)));

        let [b, c, _, _] = x.dims();
        let pooled = x.mean_dims(&[2, 3]).reshape([b, c]);
        let h = activation::gelu(self.fc1.forward(pooled));
        let proj = self.fc2.forward(h);
        l2_normalize_rows(proj, self.dim)
    }
}

/// Projects dictionary lemmas/glosses, POS tags, and semantic categories into the shared `256d` space.
#[derive(Module, Debug)]
pub struct DefinitionProjector {
    token_embed: Embedding,
    pos_embed: Embedding,
    cat_embed: Embedding,
    fc1: Linear,
    norm: LayerNorm,
    fc2: Linear,
    dim: usize,
}

impl DefinitionProjector {
    pub fn new(dim: usize, device: &Device) -> Self {
        let tok_dim = 256;
        let tag_dim = 32;
        let hidden = dim.max(384);
        Self {
            token_embed: EmbeddingConfig::new(VOCAB_BUCKETS, tok_dim).init(device),
            pos_embed: EmbeddingConfig::new(16, tag_dim).init(device),
            cat_embed: EmbeddingConfig::new(16, tag_dim).init(device),
            fc1: LinearConfig::new(tok_dim + tag_dim * 2, hidden).init(device),
            norm: LayerNormConfig::new(hidden).init(device),
            fc2: LinearConfig::new(hidden, dim).init(device),
            dim,
        }
    }

    /// Projects a [`TextFeatureBatch`] into unit-normalized `[batch, dim]` conceptual vectors.
    pub fn forward(&self, batch: &TextFeatureBatch) -> Tensor<2> {
        let [b, k] = batch.token_ids.dims();
        let tok_vecs = self.token_embed.forward(batch.token_ids.clone()); // [B, K, 256]
        let weights = batch.token_weights.clone().reshape([b, k, 1]);
        let pooled_tok = (tok_vecs * weights).sum_dim(1).reshape([b, 256]);

        let pos_vec = self
            .pos_embed
            .forward(batch.pos_ids.clone().reshape([b, 1]))
            .reshape([b, 32]);
        let cat_vec = self
            .cat_embed
            .forward(batch.cat_ids.clone().reshape([b, 1]))
            .reshape([b, 32]);

        let joined = Tensor::cat(vec![pooled_tok, pos_vec, cat_vec], 1);
        let h = activation::gelu(self.norm.forward(self.fc1.forward(joined)));
        let out = self.fc2.forward(h);
        l2_normalize_rows(out, self.dim)
    }
}

/// Joint multimodal grounding model aligning visual perceptions and WordNet dictionary concepts.
#[derive(Module, Debug)]
pub struct ConceptualGroundingModel {
    pub vision: VisionBackbone,
    pub definition: DefinitionProjector,
    dim: usize,
}

impl ConceptualGroundingModel {
    pub fn new(dim: usize, device: &Device) -> Self {
        Self {
            vision: VisionBackbone::new(dim, device),
            definition: DefinitionProjector::new(dim, device),
            dim,
        }
    }

    pub fn new_with_width(dim: usize, base_width: usize, device: &Device) -> Self {
        Self {
            vision: VisionBackbone::new_with_width(dim, base_width, device),
            definition: DefinitionProjector::new(dim, device),
            dim,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), GroundingError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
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

    #[test]
    fn checkpoint_save_and_load_roundtrip() {
        let device = Device::flex();
        device.seed(99);
        let model = ConceptualGroundingModel::new(64, &device);

        let img = Tensor::<4>::random([1, 3, 32, 32], burn::tensor::Distribution::Default, &device);
        let before = model
            .vision
            .forward(img.clone())
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();

        let tmp_dir = std::env::temp_dir().join("noema_test_ckpt");
        let ckpt = tmp_dir.join("roundtrip.bpk");
        model.save_checkpoint(&ckpt).expect("save succeeds");

        let fresh = ConceptualGroundingModel::new(64, &device);
        let loaded = fresh.load_checkpoint(&ckpt).expect("load succeeds");
        let after = loaded
            .vision
            .forward(img)
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();

        let _ = std::fs::remove_file(&ckpt);
        for (a, b) in before.iter().zip(after.iter()) {
            assert!((a - b).abs() < 1e-5, "mismatch {a} vs {b}");
        }
    }
}
