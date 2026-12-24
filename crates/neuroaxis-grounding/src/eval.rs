//! Evaluation metrics and Top-K retrieval diagnostics for `ConceptualGroundingModel`.

use burn::prelude::*;
use neuroaxis_ingest::WordNetSynset;

use crate::GroundingError;
use crate::features::{build_concept_text_batch, build_image_batch, build_raw_gloss_batch};
use crate::lexicon::SelectedLexicon;
use crate::model::ConceptualGroundingModel;
use crate::train::VisualGroundingSplit;

/// Held-out evaluation metrics for visual and headword-masked dictionary grounding.
#[derive(Debug, Clone)]
pub struct GroundingMetrics {
    pub image_top1: f32,
    pub image_top5: f32,
    pub masked_def_100_top1: f32,
    pub masked_def_100_top5: f32,
    pub masked_def_all_top1: f32,
    pub masked_def_all_top5: f32,
    pub evaluated_images: usize,
    pub evaluated_concepts: usize,
}

/// Projects a list of synsets in mini-batches on `device` into normalized `[N, dim]` vectors.
pub fn encode_concepts_matrix(
    model: &ConceptualGroundingModel,
    synsets: &[&WordNetSynset],
    mask_headword: bool,
    device: &Device,
) -> Result<Vec<f32>, GroundingError> {
    let dim = model.dim();
    let mut all = Vec::with_capacity(synsets.len() * dim);
    let infer_device = device.clone().without_autodiff();
    let valid_model = model.clone().valid().to_device(&infer_device);

    for chunk in synsets.chunks(1024) {
        let items: Vec<(&WordNetSynset, bool)> =
            chunk.iter().map(|&s| (s, mask_headword)).collect();
        let batch = build_concept_text_batch(&items, &infer_device);
        let emb = valid_model.definition.forward(&batch);
        let data = emb
            .try_into_data()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
        all.extend_from_slice(&data);
    }

    Ok(all)
}

/// Projects free-form English gloss/caption strings in mini-batches of 256 into normalized `[N, dim]` vectors.
pub fn encode_raw_glosses_matrix(
    model: &ConceptualGroundingModel,
    glosses: &[String],
    device: &Device,
) -> Result<Vec<f32>, GroundingError> {
    let dim = model.dim();
    let mut all = Vec::with_capacity(glosses.len() * dim);
    let infer_device = device.clone().without_autodiff();
    let valid_model = model.clone().valid().to_device(&infer_device);

    for chunk in glosses.chunks(256) {
        let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
        let batch = build_raw_gloss_batch(&refs, &infer_device);
        let emb = valid_model.definition.forward(&batch);
        let data = emb
            .try_into_data()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
        all.extend_from_slice(&data);
    }

    Ok(all)
}

/// Evaluates Top-1 and Top-5 retrieval across unseen `test_split` images and masked-headword glosses.
pub fn evaluate_grounding(
    model: &ConceptualGroundingModel,
    lexicon: &SelectedLexicon,
    test_split: &VisualGroundingSplit,
    device: &Device,
) -> Result<GroundingMetrics, GroundingError> {
    let dim = model.dim();
    let infer_device = device.clone().without_autodiff();
    let valid_model = model.clone().valid().to_device(&infer_device);

    // 1. Encode all selected concepts (unmasked canonical concept targets) & visual subset.
    let all_refs: Vec<&WordNetSynset> = lexicon.concepts.iter().collect();
    let vis_refs: Vec<&WordNetSynset> = lexicon
        .visual_indices
        .iter()
        .map(|&idx| &lexicon.concepts[idx])
        .collect();

    let all_concept_vecs = encode_concepts_matrix(&valid_model, &all_refs, false, &infer_device)?;
    let vis_concept_vecs = encode_concepts_matrix(&valid_model, &vis_refs, false, &infer_device)?;
    let all_masked_vecs = encode_concepts_matrix(&valid_model, &all_refs, true, &infer_device)?;

    let num_vis = vis_refs.len();
    let num_all = all_refs.len();

    // 2. Evaluate masked-headword raw gloss retrieval on the visual concepts & full subgraph.
    let mut masked_100_top1 = 0usize;
    let mut masked_100_top5 = 0usize;
    for (i, &lex_idx) in lexicon.visual_indices.iter().enumerate() {
        let q = &all_masked_vecs[lex_idx * dim..(lex_idx + 1) * dim];
        let hits = top_k_cosine(q, &vis_concept_vecs, dim, 5);
        if hits.first().map(|&(idx, _)| idx) == Some(i) {
            masked_100_top1 += 1;
        }
        if hits.iter().any(|&(idx, _)| idx == i) {
            masked_100_top5 += 1;
        }
    }

    let mut masked_all_top1 = 0usize;
    let mut masked_all_top5 = 0usize;
    for i in 0..num_all {
        let q = &all_masked_vecs[i * dim..(i + 1) * dim];
        let hits = top_k_cosine(q, &all_concept_vecs, dim, 5);
        if hits.first().map(|&(idx, _)| idx) == Some(i) {
            masked_all_top1 += 1;
        }
        if hits.iter().any(|&(idx, _)| idx == i) {
            masked_all_top5 += 1;
        }
    }

    // 3. Evaluate held-out test images against the visual WordNet concept vectors on GPU.
    let mut img_top1 = 0usize;
    let mut img_top5 = 0usize;
    let total_imgs = test_split.num_images;

    if num_vis > 0 && total_imgs > 0 {
        let vis_matrix = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(vis_concept_vecs, [num_vis, dim]),
            &infer_device,
        )
        .transpose();

        for start in (0..total_imgs).step_by(256) {
            let end = (start + 256).min(total_imgs);
            let mut slices = Vec::with_capacity(end - start);
            for idx in start..end {
                if let Some(s) = test_split.image_slice(idx) {
                    slices.push(s);
                }
            }
            let batch_n = slices.len();
            let img_t = build_image_batch(&slices, None, &infer_device);
            let img_emb = valid_model.vision.forward(img_t);
            let logits = img_emb.matmul(vis_matrix.clone()); // [B, num_vis]
            let scores = logits
                .try_into_data()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| GroundingError::TensorRead(e.to_string()))?;

            for row in 0..batch_n {
                let target = test_split.concept_labels[start + row] as usize;
                let row_scores = &scores[row * num_vis..(row + 1) * num_vis];
                let mut ranked: Vec<(usize, f32)> = row_scores.iter().copied().enumerate().collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                if ranked.first().map(|&(idx, _)| idx) == Some(target) {
                    img_top1 += 1;
                }
                if ranked.iter().take(5).any(|&(idx, _)| idx == target) {
                    img_top5 += 1;
                }
            }
        }
    }

    Ok(GroundingMetrics {
        image_top1: img_top1 as f32 / (total_imgs.max(1) as f32),
        image_top5: img_top5 as f32 / (total_imgs.max(1) as f32),
        masked_def_100_top1: masked_100_top1 as f32 / (num_vis.max(1) as f32),
        masked_def_100_top5: masked_100_top5 as f32 / (num_vis.max(1) as f32),
        masked_def_all_top1: masked_all_top1 as f32 / (num_all.max(1) as f32),
        masked_def_all_top5: masked_all_top5 as f32 / (num_all.max(1) as f32),
        evaluated_images: total_imgs,
        evaluated_concepts: num_all,
    })
}

/// Projects free-form English descriptions and returns top-`k` matching indices in `concept_matrix`.
pub fn query_free_text_top_k(
    model: &ConceptualGroundingModel,
    gloss: &str,
    concept_matrix: &[f32],
    k: usize,
    device: &Device,
) -> Result<Vec<(usize, f32)>, GroundingError> {
    let infer_device = device.clone().without_autodiff();
    let valid_model = model.clone().valid().to_device(&infer_device);
    let batch = build_raw_gloss_batch(&[gloss], &infer_device);
    let emb = valid_model.definition.forward(&batch);
    let vec = emb
        .try_into_data()
        .map_err(|e| GroundingError::TensorRead(e.to_string()))?
        .try_to_vec::<f32>()
        .map_err(|e| GroundingError::TensorRead(e.to_string()))?;
    Ok(top_k_cosine(&vec, concept_matrix, model.dim(), k))
}

/// Brute-force dot/cosine Top-K over normalized row-major matrix `[N, dim]`.
pub fn top_k_cosine(query: &[f32], matrix: &[f32], dim: usize, k: usize) -> Vec<(usize, f32)> {
    if dim == 0 || query.len() != dim {
        return Vec::new();
    }
    let mut scores: Vec<(usize, f32)> = matrix
        .chunks_exact(dim)
        .enumerate()
        .map(|(idx, row)| {
            let dot: f32 = query.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();
            (idx, dot)
        })
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    scores.truncate(k);
    scores
}
