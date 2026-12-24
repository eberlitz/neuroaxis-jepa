//! Dual InfoNCE contrastive trainer aligning images, definitions, POS tags, and WordNet relations.

use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Int, TensorData};
use neuroaxis_core::DEFAULT_CONCEPT_DIM;
use neuroaxis_ingest::WordNetSynset;

/// Bytes per `32×32` RGB CHW image stored in [`VisualGroundingSplit`].
pub const VISUAL_GROUNDING_IMAGE_BYTES: usize = 3 * 32 * 32;

/// Pure-Rust dataset split of `32×32` RGB CHW images paired with visual WordNet concept class IDs
/// indexing into `SelectedLexicon::visual_indices`.
#[derive(Debug, Clone, Default)]
pub struct VisualGroundingSplit {
    pub pixels_chw: Vec<u8>,
    pub concept_labels: Vec<u32>,
    pub num_images: usize,
}

impl VisualGroundingSplit {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn image_slice(&self, idx: usize) -> Option<&[u8]> {
        if idx >= self.num_images {
            return None;
        }
        let start = idx * VISUAL_GROUNDING_IMAGE_BYTES;
        let end = start + VISUAL_GROUNDING_IMAGE_BYTES;
        self.pixels_chw.get(start..end)
    }

    pub fn indices_for_class(&self, class_idx: usize) -> Vec<usize> {
        let target = class_idx as u32;
        self.concept_labels
            .iter()
            .enumerate()
            .filter_map(|(i, &label)| (label == target).then_some(i))
            .collect()
    }
}

use crate::GroundingError;
use crate::features::{
    build_concept_text_batch, build_image_batch, build_raw_gloss_batch, next_u64,
    tokenize_ordered_words,
};
use crate::lexicon::SelectedLexicon;
use crate::model::ConceptualGroundingModel;

/// Training hyperparameters for [`train_grounding`].
#[derive(Debug, Clone)]
pub struct GroundingTrainConfig {
    pub dim: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub max_lr: f64,
    pub min_lr: f64,
    pub temperature_inv: f32,
    pub def_batch_size: usize,
    pub def_loss_weight: f32,
    pub order_aux_weight: f32,
}

impl Default for GroundingTrainConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_CONCEPT_DIM,
            epochs: 12,
            batch_size: 128,
            max_lr: 2.5e-3,
            min_lr: 2.5e-4,
            temperature_inv: 14.0,
            def_batch_size: 96,
            def_loss_weight: 0.5,
            order_aux_weight: 0.06,
        }
    }
}

fn build_order_negation_triples(
    glosses: &[&str],
    limit: usize,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut origs = Vec::with_capacity(limit);
    let mut revs = Vec::with_capacity(limit);
    let mut negs = Vec::with_capacity(limit);
    for &gloss in glosses {
        if origs.len() >= limit {
            break;
        }
        let toks = tokenize_ordered_words(gloss);
        if toks.len() < 3 {
            continue;
        }
        let mut rev_toks = toks.clone();
        rev_toks.reverse();
        if rev_toks == toks {
            continue;
        }
        let orig = toks.join(" ");
        let rev = rev_toks.join(" ");
        let neg = format!("not {orig}");
        origs.push(orig);
        revs.push(rev);
        negs.push(neg);
    }
    (origs, revs, negs)
}

/// Per-epoch training telemetry emitted by [`train_grounding`].
#[derive(Debug, Clone)]
pub struct GroundingEpochReport {
    pub epoch: usize,
    pub avg_loss: f32,
    pub avg_vis_loss: f32,
    pub avg_def_loss: f32,
    pub learning_rate: f64,
    pub elapsed_secs: f64,
}

/// Trains [`ConceptualGroundingModel`] jointly on image-concept alignment and
/// masked-headword definition / WordNet relational alignment.
pub fn train_grounding(
    mut model: ConceptualGroundingModel,
    lexicon: &SelectedLexicon,
    train_split: &VisualGroundingSplit,
    config: &GroundingTrainConfig,
    device: &Device,
    mut on_epoch: impl FnMut(&GroundingEpochReport),
) -> Result<(ConceptualGroundingModel, Vec<GroundingEpochReport>), GroundingError> {
    if config.epochs == 0 || lexicon.concepts.is_empty() {
        return Err(GroundingError::InvalidConfig(
            "epochs and lexicon concepts must be non-empty".to_string(),
        ));
    }

    let has_visual = train_split.num_images > 0 && !lexicon.visual_indices.is_empty();
    let train_device = device.clone().autodiff();
    model = model.to_device(&train_device);

    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(1e-4)
        .init()
        .with_grad_clipping(GradientClippingConfig::Norm(1.0).init());
    let ce = CrossEntropyLossConfig::new().init(&train_device);

    let vis_synsets: Vec<&WordNetSynset> = lexicon
        .visual_indices
        .iter()
        .map(|&idx| &lexicon.concepts[idx])
        .collect();
    let total_concepts = lexicon.concepts.len();

    let mut order: Vec<usize> = if has_visual {
        (0..train_split.num_images).collect()
    } else {
        (0..total_concepts).collect()
    };
    let mut concept_order: Vec<usize> = (0..total_concepts).collect();
    let mut rng = 0x5eed_1234_cafe_beefu64;
    let mut reports = Vec::with_capacity(config.epochs);

    for epoch in 0..config.epochs {
        let start = Instant::now();
        // Cosine learning rate decay across epochs.
        let progress = if config.epochs <= 1 {
            1.0
        } else {
            epoch as f64 / (config.epochs - 1) as f64
        };
        let lr = config.min_lr
            + 0.5 * (config.max_lr - config.min_lr) * (1.0 + (std::f64::consts::PI * progress).cos());

        // Fisher-Yates shuffle image and concept indices for this epoch.
        for i in (1..order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }
        for i in (1..concept_order.len()).rev() {
            let j = (next_u64(&mut rng) as usize) % (i + 1);
            concept_order.swap(i, j);
        }

        let mut loss_acc = Tensor::<1>::zeros([1], &train_device);
        let mut vis_acc = Tensor::<1>::zeros([1], &train_device);
        let mut def_acc = Tensor::<1>::zeros([1], &train_device);
        let mut step_count = 0usize;

        for (step_idx, batch_indices) in order.chunks(config.batch_size).enumerate() {
            // 1. Visual -> WordNet Concept contrastive loss (masking headword 50% per concept per step).
            let loss_vis = if has_visual {
                let mut img_slices = Vec::with_capacity(batch_indices.len());
                let mut labels = Vec::with_capacity(batch_indices.len());
                for &img_i in batch_indices {
                    if let Some(slice) = train_split.image_slice(img_i) {
                        img_slices.push(slice);
                        labels.push(train_split.concept_labels[img_i] as i32);
                    }
                }
                if img_slices.is_empty() {
                    continue;
                }
                let b = img_slices.len();

                let aug_seed = next_u64(&mut rng);
                let images_t = build_image_batch(&img_slices, Some(aug_seed), &train_device);
                let img_emb = model.vision.forward(images_t); // [B, D]

                let vis_concept_items: Vec<(&WordNetSynset, bool)> = vis_synsets
                    .iter()
                    .map(|&s| (s, (next_u64(&mut rng) & 1) == 1))
                    .collect();
                let vis_text_batch = build_concept_text_batch(&vis_concept_items, &train_device);
                let vis_concept_emb = model.definition.forward(&vis_text_batch); // [num_vis, D]

                let logits_vis =
                    img_emb.matmul(vis_concept_emb.transpose()) * config.temperature_inv;
                let targets_vis =
                    Tensor::<1, Int>::from_ints(TensorData::new(labels, [b]), &train_device);
                ce.forward(logits_vis, targets_vis)
            } else {
                Tensor::<1>::zeros([1], &train_device)
            };

            // 2. Definition alignment across full WordNet subgraph:
            //    symmetric InfoNCE between full concepts and headword-masked raw glosses
            //    over strictly unique concept indices inside each batch.
            let def_n = config.def_batch_size.min(total_concepts);
            let mut full_items = Vec::with_capacity(def_n);
            let mut masked_items = Vec::with_capacity(def_n);
            let start_c = (step_idx * def_n) % total_concepts;
            for k in 0..def_n {
                let c_idx = concept_order[(start_c + k) % total_concepts];
                let syn = &lexicon.concepts[c_idx];
                full_items.push((syn, false));
                masked_items.push((syn, true));
            }
            let full_batch = build_concept_text_batch(&full_items, &train_device);
            let masked_batch = build_concept_text_batch(&masked_items, &train_device);
            let full_emb = model.definition.forward(&full_batch);
            let masked_emb = model.definition.forward(&masked_batch);

            let logits_def = full_emb.matmul(masked_emb.transpose()) * config.temperature_inv;
            let def_labels = Tensor::<1, Int>::arange(0..(def_n as i64), &train_device);
            let loss_def_a = ce.forward(logits_def.clone(), def_labels.clone());
            let loss_def_b = ce.forward(logits_def.transpose(), def_labels);
            let mut loss_def = (loss_def_a + loss_def_b) * 0.5;

            // Gentle WordNet relational margin-hinge pull (target cosine >= 0.35 without collapse).
            if !lexicon.relation_edges.is_empty() {
                let rel_n = 32usize.min(lexicon.relation_edges.len());
                let mut u_items = Vec::with_capacity(rel_n);
                let mut v_items = Vec::with_capacity(rel_n);
                for _ in 0..rel_n {
                    let e_idx = (next_u64(&mut rng) as usize) % lexicon.relation_edges.len();
                    let (u, v, _) = lexicon.relation_edges[e_idx];
                    u_items.push((&lexicon.concepts[u], false));
                    v_items.push((&lexicon.concepts[v], false));
                }
                let u_emb = model
                    .definition
                    .forward(&build_concept_text_batch(&u_items, &train_device));
                let v_emb = model
                    .definition
                    .forward(&build_concept_text_batch(&v_items, &train_device));
                let cos_uv = (u_emb * v_emb).sum_dim(1);
                let rel_loss = cos_uv
                    .mul_scalar(-1.0)
                    .add_scalar(0.35)
                    .clamp_min(0.0)
                    .square()
                    .mean();
                loss_def = loss_def + rel_loss * 0.20;
            }

            if config.order_aux_weight > 0.0 {
                let def_glosses: Vec<&str> = full_items
                    .iter()
                    .map(|(syn, _)| syn.gloss.as_str())
                    .collect();
                let (origs, revs, negs) = build_order_negation_triples(&def_glosses, 16);
                if !origs.is_empty() {
                    let orig_refs: Vec<&str> = origs.iter().map(String::as_str).collect();
                    let rev_refs: Vec<&str> = revs.iter().map(String::as_str).collect();
                    let neg_refs: Vec<&str> = negs.iter().map(String::as_str).collect();
                    let z_orig = model
                        .definition
                        .forward(&build_raw_gloss_batch(&orig_refs, &train_device));
                    let z_rev = model
                        .definition
                        .forward(&build_raw_gloss_batch(&rev_refs, &train_device));
                    let z_neg = model
                        .definition
                        .forward(&build_raw_gloss_batch(&neg_refs, &train_device));
                    let rev_loss = ((z_orig.clone() * z_rev).sum_dim(1) - 0.85)
                        .clamp_min(0.0)
                        .square()
                        .mean();
                    let neg_loss = ((z_orig * z_neg).sum_dim(1) - 0.65)
                        .clamp_min(0.0)
                        .square()
                        .mean();
                    loss_def = loss_def + (rev_loss + neg_loss) * config.order_aux_weight;
                }
            }

            let total_loss = loss_vis.clone() + loss_def.clone() * config.def_loss_weight;

            loss_acc = loss_acc + total_loss.clone().detach();
            vis_acc = vis_acc + loss_vis.detach();
            def_acc = def_acc + loss_def.detach();
            step_count += 1;

            let grads = total_loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(lr, model, grad_params);
        }

        let packed = Tensor::cat(vec![loss_acc, vis_acc, def_acc], 0)
            .try_into_data()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
        let loss_sum = packed.first().copied().unwrap_or(0.0);
        let vis_sum = packed.get(1).copied().unwrap_or(0.0);
        let def_sum = packed.get(2).copied().unwrap_or(0.0);

        let denom = step_count.max(1) as f32;
        let report = GroundingEpochReport {
            epoch: epoch + 1,
            avg_loss: loss_sum / denom,
            avg_vis_loss: vis_sum / denom,
            avg_def_loss: def_sum / denom,
            learning_rate: lr,
            elapsed_secs: start.elapsed().as_secs_f64(),
        };
        on_epoch(&report);
        reports.push(report);
    }

    Ok((model, reports))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::top_k_cosine;
    use neuroaxis_core::{PartOfSpeech, SemanticCategory, SemanticRelationKind};
    use neuroaxis_ingest::{SynsetKey, WordNetSynset};

    #[test]
    fn contrastive_infonce_aligns_synthetic_multimodal_pairs() {
        let device = Device::flex().autodiff();
        device.seed(42);
        let dim = 64;

        let classes = [
            ("sea", "large body of salt water", SemanticCategory::Location, [20u8, 80, 220]),
            ("forest", "dense collection of trees and woodland", SemanticCategory::LivingBeing, [30u8, 170, 40]),
            ("apple", "crisp red edible orchard fruit", SemanticCategory::PhysicalObject, [220u8, 30, 30]),
            ("sun", "bright yellow star warming earth", SemanticCategory::PhysicalObject, [240u8, 220, 40]),
            ("road", "paved way for wheeled vehicles", SemanticCategory::PhysicalObject, [110u8, 110, 120]),
            ("rose", "fragrant pink garden flower", SemanticCategory::LivingBeing, [230u8, 90, 170]),
        ];

        let mut concepts = Vec::new();
        let mut key_to_idx = std::collections::HashMap::new();
        let mut visual_indices = Vec::new();

        for (i, (lemma, gloss, cat, _rgb)) in classes.iter().enumerate() {
            let key = SynsetKey::new('n', (i as u32) + 1);
            key_to_idx.insert(key, i);
            visual_indices.push(i);
            concepts.push(WordNetSynset {
                key,
                lex_filenum: 17,
                pos: PartOfSpeech::Noun,
                category: *cat,
                lemmas: vec![(*lemma).to_string()],
                gloss: (*gloss).to_string(),
                raw_gloss: (*gloss).to_string(),
                pointers: Vec::new(),
            });
        }

        let lexicon = SelectedLexicon {
            concepts,
            key_to_idx,
            visual_indices,
            relation_edges: vec![(0, 1, SemanticRelationKind::Associated)],
        };

        // 8 textured images per class = 48 synthetic images
        let mut pixels_chw = Vec::new();
        let mut concept_labels = Vec::new();
        for rep in 0..8usize {
            for (c_idx, (_, _, _, rgb)) in classes.iter().enumerate() {
                concept_labels.push(c_idx as u32);
                for &base_ch in rgb {
                    for y in 0..32usize {
                        for x in 0..32usize {
                            let stripe = if ((x + y + rep) / (c_idx + 2)).is_multiple_of(2) {
                                25i16
                            } else {
                                -25i16
                            };
                            let val = (i16::from(base_ch) + stripe).clamp(0, 255) as u8;
                            pixels_chw.push(val);
                        }
                    }
                }
            }
        }
        let split = VisualGroundingSplit {
            num_images: concept_labels.len(),
            concept_labels,
            pixels_chw,
        };

        let cfg = GroundingTrainConfig {
            dim,
            epochs: 20,
            batch_size: 12,
            max_lr: 4e-3,
            min_lr: 8e-4,
            temperature_inv: 12.0,
            def_batch_size: 6,
            def_loss_weight: 0.5,
            order_aux_weight: 0.06,
        };
        let model = ConceptualGroundingModel::new_with_width(dim, 16, &device);
        let (trained, reports) =
            train_grounding(model, &lexicon, &split, &cfg, &device, |_| {}).expect("train succeeds");

        assert!(
            reports.last().unwrap().avg_loss < reports.first().unwrap().avg_loss * 0.4,
            "expected loss to fall sharply: {:?}",
            reports
        );

        let infer = device.without_autodiff();
        let valid = trained.valid().to_device(&infer);
        let refs: Vec<&WordNetSynset> = lexicon.concepts.iter().collect();
        let concept_vecs =
            crate::eval::encode_concepts_matrix(&valid, &refs, false, &infer).unwrap();

        let mut img_slices = Vec::new();
        for c in 0..6 {
            img_slices.push(split.image_slice(c).unwrap());
        }
        let img_emb = valid
            .vision
            .forward(build_image_batch(&img_slices, None, &infer))
            .try_into_data()
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();

        let mut correct = 0;
        for c in 0..6 {
            let q = &img_emb[c * dim..(c + 1) * dim];
            let hits = top_k_cosine(q, &concept_vecs, dim, 1);
            if hits.first().map(|&(idx, _)| idx) == Some(c) {
                correct += 1;
            }
        }
        assert!(correct >= 5, "expected >=5/6 synthetic visual alignments, got {correct}/6");
    }
}
