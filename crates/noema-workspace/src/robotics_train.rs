//! Milestone 51: Anchored Multimodal Robotics World-Model & Cross-Modal Co-Trainer (`train-robotics`).
//!
//! Co-trains three strictly additive `512d` Core v2 components on synchronized robotics trajectories
//! (`LIBERO`, `WT-MM/lerobot_tactile`, or local MuJoCo episodes) with strict `Train`/`Eval`
//! split isolation (`episode_index % 5 == 0` held out):
//! 1. [`TemporalVisionEncoder`] (`temporal_vision_{dim}d.bpk`): `T=4` V-JEPA action-conditioned
//!    next-frame predictor + forward-vs-reversed temporal order + clip-to-language alignment.
//! 2. [`ModalAdapterModule`] (`tactile_adapter_{dim}d.bpk`): aligns `64d` [`TactilePipeline`]
//!    force/taxel descriptors into the `512d` hub against synchronized language/state semantics.
//! 3. [`WorkspaceModel`] (`workspace_jepa_{dim}d.bpk`): anchored multi-horizon (`dt in {1,2,4}`)
//!    action-conditioned JEPA + asymmetric `progress_head` + `Sub-JEPA` `SIGReg` with mandatory
//!    50/50 WordNet anchor replay and a hard `core_anchor_cos >= 0.95` overwrite guard.

use std::fs;
use std::path::Path;
use std::time::Instant;

use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::TensorData;
use noema_core::{
    DT_COND_DIM, LanguageTag, ModalityId, NUM_FUTURE_BRANCHES, PROGRESS_DIM, TactileSnapshot,
    cosine_similarity, encode_dt_features, l2_norm, l2_normalize,
};
use noema_grounding::{
    ConceptualGroundingModel, ContextualTextConfig, ContextualTextEncoder, encode_raw_glosses_matrix,
};
use noema_ingest::{RoboticsDatasetIndex, RoboticsFrameRecord, RoboticsSplit};
use noema_memory::AssociativeMemory;

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::neural_encoders::{
    NeuralVisionEncoder, TEMPORAL_VISION_ACTION_DIM, TemporalVisionEncoder, VIDEO_CLIP_FRAMES,
    rgb_frame_to_chw,
};
use crate::perceptual::{
    RgbImageFrame, TACTILE_RAW_DIM, TactilePipeline, base_projection_matrix,
    project_perceptual_base,
};
use crate::perceptual_adapter::ModalAdapterModule;
use crate::text_train::build_word_embedding_lookup;
use crate::world_model::compute_sigreg_loss;

/// Hyperparameters for [`train_robotics_world_model`].
#[derive(Debug, Clone)]
pub struct RoboticsTrainConfig {
    pub dim: usize,
    pub temporal_epochs: usize,
    pub tactile_epochs: usize,
    pub jepa_epochs: usize,
    pub batch_size: usize,
    pub min_core_anchor_cos: f32,
    pub seed: u64,
    /// When `true`, trains/saves `CoreV3` (`workspace_jepa_v3_{dim}d.bpk`, `16` slots, `M55`).
    pub core_v3: bool,
    /// When `true`, keeps `TemporalVisionEncoder` & `TactileAdapter` frozen (zero encoder retraining).
    pub jepa_only: bool,
}

impl Default for RoboticsTrainConfig {
    fn default() -> Self {
        Self {
            dim: noema_core::DEFAULT_CONCEPT_DIM,
            temporal_epochs: 12,
            tactile_epochs: 12,
            jepa_epochs: 8,
            batch_size: 32,
            min_core_anchor_cos: 0.95,
            seed: 51,
            core_v3: false,
            jepa_only: false,
        }
    }
}

/// Before/after held-out evaluation report from [`train_robotics_world_model`].
#[derive(Debug, Clone)]
pub struct RoboticsTrainReport {
    pub train_episodes: usize,
    pub eval_episodes: usize,
    pub train_frames: usize,
    pub eval_frames: usize,
    pub tactile_train_samples: usize,
    pub tactile_eval_samples: usize,
    pub eval_dt1_cos_before: f32,
    pub eval_dt1_cos_after: f32,
    pub eval_dt1_best_branch_cos_before: f32,
    pub eval_dt1_best_branch_cos_after: f32,
    pub eval_dt2_cos_before: f32,
    pub eval_dt2_cos_after: f32,
    pub eval_dt4_cos_before: f32,
    pub eval_dt4_cos_after: f32,
    pub eval_video_order_acc_before: f32,
    pub eval_video_order_acc_after: f32,
    pub eval_video_lang_cos_before: f32,
    pub eval_video_lang_cos_after: f32,
    pub eval_tactile_lang_cos_before: f32,
    pub eval_tactile_lang_cos_after: f32,
    pub eval_quasimetric_acc_before: f32,
    pub eval_quasimetric_acc_after: f32,
    pub core_anchor_cos_before: f32,
    pub core_anchor_cos_after: f32,
    pub saved_temporal_vision: bool,
    pub saved_tactile_adapter: bool,
    pub saved_workspace_jepa: bool,
    pub elapsed_secs: f64,
}

struct EncodedEpisode {
    has_vision: bool,
    frame_vecs: Vec<Vec<f32>>,
    state_vecs: Vec<Vec<f32>>,
    actions: Vec<[f32; TEMPORAL_VISION_ACTION_DIM]>,
    lang_vecs: Vec<Vec<f32>>,
    tactile_raw64: Vec<Option<Vec<f32>>>,
}

fn quasimetric_from_coords(p_u: Tensor<2>, p_v: Tensor<2>) -> Tensor<1> {
    let diff = (p_v - p_u).clamp_min(0.0);
    (diff.powf_scalar(2.0).sum_dim(1) + 1e-6)
        .sqrt()
        .squeeze_dim::<1>(1)
}

#[allow(dead_code)]
fn k_branch_wta_loss(
    pred_branches: Tensor<3>,
    pred_next: Tensor<2>,
    y_t: Tensor<2>,
) -> Tensor<1> {
    // pred_branches: [B, K, D] (L2-normalized), y_t: [B, D] (L2-normalized)
    let cos_bk = (pred_branches * y_t.clone().unsqueeze_dim::<3>(1))
        .sum_dim(2)
        .squeeze_dim::<2>(2);
    let best_cos = cos_bk.max_dim(1).squeeze_dim::<1>(1);
    let wta_loss = (best_cos.mean() * -1.0) + 1.0;
    let mean_loss = ((pred_next * y_t).sum_dim(1).mean() * -1.0) + 1.0;
    wta_loss * 0.65 + mean_loss * 0.35
}

fn action_to_cond8(raw: &[f32]) -> [f32; TEMPORAL_VISION_ACTION_DIM] {
    let mut out = [0.0_f32; TEMPORAL_VISION_ACTION_DIM];
    for (i, dst) in out.iter_mut().enumerate() {
        let v = raw.get(i).copied().unwrap_or(0.0);
        *dst = if v.is_finite() {
            (v * 0.5).tanh()
        } else {
            0.0
        };
    }
    out
}

fn encode_text_fallback(memory: &AssociativeMemory, text: &str, dim: usize) -> Vec<f32> {
    let en = LanguageTag::en();
    let mut acc = vec![0.0_f32; dim];
    let mut hits = 0usize;
    for raw_tok in text.split(|c: char| !c.is_alphanumeric()) {
        let tok = raw_tok.to_ascii_lowercase();
        if tok.len() < 3 {
            continue;
        }
        if let Some(cands) = memory.lookup_lexeme(&en, &tok) {
            if let Some(&(cid, _)) = cands.first() {
                if let Some(emb) = memory.concept_embedding(cid) {
                    if emb.len() == dim {
                        for (dst, &v) in acc.iter_mut().zip(emb.iter()) {
                            *dst += v;
                        }
                        hits += 1;
                    }
                }
            }
        }
    }
    if hits > 0 && l2_norm(&acc) > 1e-6 {
        l2_normalize(&acc)
    } else {
        noema_core::deterministic_unit_vec(noema_core::stable_hash(text.as_bytes()), dim)
    }
}

fn load_png_rgb_frame(path: &Path) -> Option<RgbImageFrame> {
    let img = image::open(path).ok()?.to_rgb8();
    let (w, h) = img.dimensions();
    Some(RgbImageFrame {
        width: w,
        height: h,
        rgb: img.into_raw(),
    })
}

fn frame_to_tactile_snapshot(rec: &RoboticsFrameRecord) -> Option<TactileSnapshot> {
    let tac = rec.tactile.as_ref()?;
    if tac.is_empty() {
        return None;
    }
    let peak = tac.iter().copied().fold(0.0_f32, f32::max);
    let rows = rec.tactile_rows.max(1);
    let cols = rec.tactile_cols.max(1);
    let mut ft = [0.0_f32; 6];
    ft[2] = peak;
    for (i, dst) in ft.iter_mut().enumerate().take(6) {
        if let Some(&s) = rec.state.get(i) {
            if s.is_finite() && i != 2 {
                *dst = s * 0.05;
            }
        }
    }
    Some(TactileSnapshot {
        taxels: tac.clone(),
        grid_rows: rows,
        grid_cols: cols,
        force_torque: ft,
        slip_estimate: 0.0,
        compliance_estimate: if peak > 5.0 { 0.2 } else { 0.6 },
        contact_active: peak > 0.2,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_episodes(
    index: &RoboticsDatasetIndex,
    memory: &AssociativeMemory,
    vis_enc: Option<&NeuralVisionEncoder>,
    ctx_text: Option<&ContextualTextEncoder>,
    grounding: Option<&ConceptualGroundingModel>,
    word_lookup: &std::collections::HashMap<String, Vec<f32>>,
    dim: usize,
    infer_dev: &Device,
) -> Result<(Vec<EncodedEpisode>, usize), WorkspaceError> {
    let mut out = Vec::new();
    let mut total_frames = 0usize;
    let mut lang_cache: std::collections::HashMap<String, Vec<f32>> =
        std::collections::HashMap::new();
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);

    for ep_i in 0..index.len() {
        let frames = index
            .read_episode_frames(ep_i)
            .map_err(|e| WorkspaceError::Store(e.to_string()))?;
        if frames.len() < 5 {
            continue;
        }
        total_frames += frames.len();

        // Batch-encode RGB frames if present
        let mut img_positions = Vec::new();
        let mut flat_chw = Vec::new();
        for (fi, rec) in frames.iter().enumerate() {
            if let Some(p) = index.resolve_image_path(ep_i, rec) {
                if let Some(rgb) = load_png_rgb_frame(&p) {
                    img_positions.push(fi);
                    flat_chw.extend_from_slice(&rgb_frame_to_chw(&rgb));
                }
            }
        }

        let has_vision = !img_positions.is_empty();
        let mut vis_by_pos: Vec<Option<Vec<f32>>> = vec![None; frames.len()];
        if has_vision {
            if let Some(ve) = vis_enc {
                let frame_floats = 3
                    * crate::neural_encoders::VISION_INPUT_SIZE
                    * crate::neural_encoders::VISION_INPUT_SIZE;
                for chunk_start in (0..img_positions.len()).step_by(64) {
                    let chunk_end = (chunk_start + 64).min(img_positions.len());
                    let n = chunk_end - chunk_start;
                    let slice = &flat_chw[chunk_start * frame_floats..chunk_end * frame_floats];
                    let flat_z = ve.forward_chw_valid(slice, n, infer_dev)?;
                    for k in 0..n {
                        vis_by_pos[img_positions[chunk_start + k]] =
                            Some(l2_normalize(&flat_z[k * dim..(k + 1) * dim]));
                    }
                }
            } else {
                for &fi in &img_positions {
                    let p = index.resolve_image_path(ep_i, &frames[fi]);
                    if let Some(rgb) = p.as_deref().and_then(load_png_rgb_frame) {
                        let feat96 = crate::perceptual::extract_vision_descriptor_96(&rgb);
                        if let Ok(v) = project_perceptual_base(&ModalityId::vision(), &feat96, dim)
                        {
                            vis_by_pos[fi] = Some(v);
                        }
                    }
                }
            }
        }

        let mut frame_vecs = Vec::with_capacity(frames.len());
        let mut state_vecs = Vec::with_capacity(frames.len());
        let mut actions = Vec::with_capacity(frames.len());
        let mut lang_vecs = Vec::with_capacity(frames.len());
        let mut tactile_raw64 = Vec::with_capacity(frames.len());
        let mut prev_tac: Option<TactileSnapshot> = None;

        for (fi, rec) in frames.iter().enumerate() {
            let lang_str = rec
                .language
                .as_deref()
                .unwrap_or("manipulate object")
                .to_string();
            let lang_z = if let Some(cached) = lang_cache.get(&lang_str) {
                cached.clone()
            } else {
                let encoded = if let Some(ce) = ctx_text {
                    ce.encode_sentences_with_lookup(
                        std::slice::from_ref(&lang_str),
                        lookup_fn,
                        infer_dev,
                    )
                    .ok()
                    .and_then(|mut v| v.pop())
                    .map(|v| l2_normalize(&v))
                } else if let Some(gm) = grounding {
                    encode_raw_glosses_matrix(gm, std::slice::from_ref(&lang_str), infer_dev)
                        .ok()
                        .filter(|v| v.len() == dim)
                        .map(|v| l2_normalize(&v))
                } else {
                    None
                }
                .unwrap_or_else(|| encode_text_fallback(memory, &lang_str, dim));
                lang_cache.insert(lang_str, encoded.clone());
                encoded
            };

            let tac_snap = frame_to_tactile_snapshot(rec);
            let tac_feat = tac_snap
                .as_ref()
                .map(|s| TactilePipeline::extract_raw_features(s, prev_tac.as_ref()));
            prev_tac = tac_snap;

            let mut raw_s = vec![0.0_f32; 48];
            for (k, &sv) in rec.state.iter().take(48).enumerate() {
                raw_s[k] = if sv.is_finite() {
                    (sv * 0.1).tanh()
                } else {
                    0.0
                };
            }
            let state_z = project_perceptual_base(&ModalityId::sensor(), &raw_s, dim)
                .unwrap_or_else(|_| lang_z.clone());

            // Construct unified frame latent: vision if present, else tactile or proprio projection
            let f_vec = if let Some(vz) = vis_by_pos[fi].clone() {
                vz
            } else if let Some(ref tf) = tac_feat {
                project_perceptual_base(&ModalityId::tactile(), tf, dim)
                    .unwrap_or_else(|_| state_z.clone())
            } else {
                state_z.clone()
            };

            frame_vecs.push(f_vec);
            state_vecs.push(state_z);
            actions.push(action_to_cond8(&rec.action));
            lang_vecs.push(lang_z);
            tactile_raw64.push(tac_feat);
        }

        out.push(EncodedEpisode {
            has_vision,
            frame_vecs,
            state_vecs,
            actions,
            lang_vecs,
            tactile_raw64,
        });
    }

    Ok((out, total_frames))
}

fn eval_temporal_vision(
    enc: &TemporalVisionEncoder,
    eval_eps: &[EncodedEpisode],
    dim: usize,
    infer_dev: &Device,
) -> (f32, f32) {
    let valid = enc.clone().valid().to_device(infer_dev);
    let mut order_hits = 0usize;
    let mut order_tot = 0usize;
    let mut lang_sum = 0.0_f32;
    let mut lang_cnt = 0usize;

    for ep in eval_eps {
        if !ep.has_vision || ep.frame_vecs.len() < VIDEO_CLIP_FRAMES + 1 {
            continue;
        }
        let step = ((ep.frame_vecs.len() - VIDEO_CLIP_FRAMES) / 8).max(1);
        for t in (0..=(ep.frame_vecs.len() - VIDEO_CLIP_FRAMES - 1)).step_by(step) {
            let fwd: Vec<Vec<f32>> = ep.frame_vecs[t..t + VIDEO_CLIP_FRAMES].to_vec();
            let mut rev = fwd.clone();
            rev.reverse();
            let mut flat = Vec::with_capacity(2 * VIDEO_CLIP_FRAMES * dim);
            for f in &fwd {
                flat.extend_from_slice(f);
            }
            for f in &rev {
                flat.extend_from_slice(f);
            }
            let x = Tensor::<3>::from_data(
                TensorData::new(flat, [2, VIDEO_CLIP_FRAMES, dim]),
                infer_dev,
            );
            let mut act_flat = Vec::with_capacity(2 * TEMPORAL_VISION_ACTION_DIM);
            act_flat.extend_from_slice(&ep.actions[t + VIDEO_CLIP_FRAMES - 1]);
            act_flat.extend_from_slice(&ep.actions[t]);
            let a = Tensor::<2>::from_data(
                TensorData::new(act_flat, [2, TEMPORAL_VISION_ACTION_DIM]),
                infer_dev,
            );
            let (clip_z, _, pred_next) = valid.forward_clip(x, Some(a));
            if let (Ok(cz), Ok(pn)) = (
                clip_z.into_data().try_to_vec::<f32>(),
                pred_next.into_data().try_to_vec::<f32>(),
            ) {
                let fwd_pred = &pn[0..dim];
                let rev_pred = &pn[dim..2 * dim];
                let tgt = &ep.frame_vecs[t + VIDEO_CLIP_FRAMES];
                let c_fwd = cosine_similarity(fwd_pred, tgt);
                let c_rev = cosine_similarity(rev_pred, tgt);
                if c_fwd > c_rev {
                    order_hits += 1;
                }
                order_tot += 1;

                let c_lang = cosine_similarity(&cz[0..dim], &ep.lang_vecs[t]);
                if c_lang.is_finite() {
                    lang_sum += c_lang;
                    lang_cnt += 1;
                }
            }
        }
    }
    let acc = if order_tot > 0 {
        (order_hits as f32) / (order_tot as f32)
    } else {
        0.0
    };
    let lang_cos = if lang_cnt > 0 {
        lang_sum / (lang_cnt as f32)
    } else {
        0.0
    };
    (acc, lang_cos)
}

fn shuffle_with_seed<T>(slice: &mut [T], seed: u64) {
    let n = slice.len();
    if n < 2 {
        return;
    }
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..n).rev() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((state >> 33) as usize) % (i + 1);
        slice.swap(i, j);
    }
}

fn eval_tactile_adapter(
    adapter: &ModalAdapterModule,
    base_mat: &[f32],
    eval_eps: &[EncodedEpisode],
    dim: usize,
    infer_dev: &Device,
) -> (f32, usize) {
    let mut xs: Vec<&[f32]> = Vec::new();
    let mut ys: Vec<&[f32]> = Vec::new();
    for ep in eval_eps {
        for (raw_opt, lang_z) in ep.tactile_raw64.iter().zip(ep.lang_vecs.iter()) {
            if let Some(raw) = raw_opt {
                if raw.len() == TACTILE_RAW_DIM {
                    xs.push(raw.as_slice());
                    ys.push(lang_z.as_slice());
                }
            }
        }
    }
    let n = ys.len();
    if n == 0 {
        return (0.0, 0);
    }
    let valid = adapter.clone().valid().to_device(infer_dev);
    let b_t = Tensor::<2>::from_data(
        TensorData::new(base_mat.to_vec(), [TACTILE_RAW_DIM, dim]),
        infer_dev,
    );
    let mut sum = 0.0_f32;
    let mut cnt = 0usize;
    for chunk_start in (0..n).step_by(512) {
        let chunk_end = (chunk_start + 512).min(n);
        let cn = chunk_end - chunk_start;
        let mut flat = Vec::with_capacity(cn * TACTILE_RAW_DIM);
        for x in &xs[chunk_start..chunk_end] {
            flat.extend_from_slice(x);
        }
        let x_t = Tensor::<2>::from_data(TensorData::new(flat, [cn, TACTILE_RAW_DIM]), infer_dev);
        let out = valid.forward_with_base(x_t, b_t.clone());
        let Ok(vals) = out.into_data().try_to_vec::<f32>() else {
            continue;
        };
        for (i, y) in ys[chunk_start..chunk_end].iter().enumerate() {
            let c = cosine_similarity(&vals[i * dim..(i + 1) * dim], y);
            if c.is_finite() {
                sum += c;
                cnt += 1;
            }
        }
    }
    let mean = if cnt > 0 { sum / (cnt as f32) } else { 0.0 };
    (mean, n)
}

fn eval_workspace_on_robotics(
    model: &WorkspaceModel,
    ws_cfg: &WorkspaceConfig,
    eval_eps: &[EncodedEpisode],
    infer_dev: &Device,
) -> (f32, f32, f32, f32, f32) {
    let valid = model.clone().valid().to_device(infer_dev);
    let dim = ws_cfg.dim;
    let k_slots = ws_cfg.num_slots;
    let k_branches = NUM_FUTURE_BRANCHES.max(1);

    let eval_dt = |dt: usize| -> (f32, f32) {
        let mut cos_sum = 0.0_f32;
        let mut best_sum = 0.0_f32;
        let mut cnt = 0usize;
        for ep in eval_eps {
            if ep.frame_vecs.len() <= dt + 1 {
                continue;
            }
            let step = ((ep.frame_vecs.len() - dt) / 10).max(1);
            let mut s_vecs = Vec::new();
            let mut a_vecs = Vec::new();
            let mut dt_vecs = Vec::new();
            let mut tgts = Vec::new();
            let dt_feat = encode_dt_features(dt as f32);
            for t in (0..(ep.frame_vecs.len() - dt)).step_by(step) {
                s_vecs.extend_from_slice(&ep.frame_vecs[t]);
                s_vecs.extend_from_slice(&ep.state_vecs[t]);
                a_vecs.extend_from_slice(&ep.actions[t]);
                dt_vecs.extend_from_slice(&dt_feat);
                tgts.push(&ep.frame_vecs[t + dt]);
            }
            let b = tgts.len();
            if b == 0 {
                continue;
            }
            let slots = Tensor::<3>::zeros([b, k_slots, dim], infer_dev);
            let sens = Tensor::<3>::from_data(TensorData::new(s_vecs, [b, 2, dim]), infer_dev);
            let mem_hint = Tensor::<2>::zeros([b, dim], infer_dev);
            let act_t = Tensor::<2>::from_data(
                TensorData::new(a_vecs, [b, TEMPORAL_VISION_ACTION_DIM]),
                infer_dev,
            );
            let dt_t = Tensor::<2>::from_data(TensorData::new(dt_vecs, [b, DT_COND_DIM]), infer_dev);
            let out = valid.forward_step_batched_entities(
                slots,
                sens,
                None,
                mem_hint,
                Some(act_t),
                Some(dt_t),
                None,
            );
            if let (Ok(preds), Ok(branches)) = (
                out.pred_next.into_data().try_to_vec::<f32>(),
                out.pred_branches.into_data().try_to_vec::<f32>(),
            ) {
                for (i, tgt) in tgts.iter().enumerate() {
                    let c = cosine_similarity(&preds[i * dim..(i + 1) * dim], tgt);
                    let mut best_c = f32::NEG_INFINITY;
                    for br in 0..k_branches {
                        let off = (i * k_branches + br) * dim;
                        let bc = cosine_similarity(&branches[off..off + dim], tgt);
                        if bc.is_finite() && bc > best_c {
                            best_c = bc;
                        }
                    }
                    if c.is_finite() {
                        cos_sum += c;
                        best_sum += if best_c.is_finite() { best_c } else { c };
                        cnt += 1;
                    }
                }
            }
        }
        if cnt > 0 {
            (cos_sum / (cnt as f32), best_sum / (cnt as f32))
        } else {
            (0.0, 0.0)
        }
    };

    let (dt1, dt1_best) = eval_dt(1);
    let (dt2, _) = eval_dt(2);
    let (dt4, _) = eval_dt(4);

    // Evaluate task-conditioned (M=3: [frame_z, state_z, lang_z]) long-horizon quasimetric
    // ordering on goal-directed LIBERO episodes (fallback to all eval episodes if no vision).
    let has_any_vision = eval_eps.iter().any(|e| e.has_vision);
    let mut qm_hits = 0usize;
    let mut qm_tot = 0usize;
    for ep in eval_eps {
        if has_any_vision && !ep.has_vision {
            continue;
        }
        let n = ep.frame_vecs.len();
        if n < 4 {
            continue;
        }
        let min_gap = (n / 4).max(8).min(n - 1);
        let mut u_flat = Vec::new();
        let mut v_flat = Vec::new();
        let mut pairs = 0usize;
        let stride = ((n - min_gap) / 8).max(1);
        for t in (0..(n - min_gap)).step_by(stride) {
            let late = (t + min_gap).min(n - 1);
            u_flat.extend_from_slice(&ep.frame_vecs[t]);
            u_flat.extend_from_slice(&ep.state_vecs[t]);
            u_flat.extend_from_slice(&ep.lang_vecs[t]);
            v_flat.extend_from_slice(&ep.frame_vecs[late]);
            v_flat.extend_from_slice(&ep.state_vecs[late]);
            v_flat.extend_from_slice(&ep.lang_vecs[late]);
            pairs += 1;
        }
        if pairs == 0 {
            continue;
        }
        let slots = Tensor::<3>::zeros([pairs, k_slots, dim], infer_dev);
        let mem = Tensor::<2>::zeros([pairs, dim], infer_dev);
        let u_ent = Tensor::<3>::from_data(TensorData::new(u_flat, [pairs, 3, dim]), infer_dev);
        let v_ent = Tensor::<3>::from_data(TensorData::new(v_flat, [pairs, 3, dim]), infer_dev);
        let p_u = valid
            .forward_step_batched_entities(slots.clone(), u_ent, None, mem.clone(), None, None, None)
            .progress_coords;
        let p_v = valid
            .forward_step_batched_entities(slots, v_ent, None, mem, None, None, None)
            .progress_coords;
        let d_fwd = quasimetric_from_coords(p_u.clone(), p_v.clone());
        let d_rev = quasimetric_from_coords(p_v, p_u);
        if let (Ok(df), Ok(dr)) = (
            d_fwd.into_data().try_to_vec::<f32>(),
            d_rev.into_data().try_to_vec::<f32>(),
        ) {
            for (f, r) in df.iter().zip(dr.iter()) {
                if f < r {
                    qm_hits += 1;
                }
                qm_tot += 1;
            }
        }
    }
    let qm_acc = if qm_tot > 0 {
        (qm_hits as f32) / (qm_tot as f32)
    } else {
        0.5
    };
    (dt1, dt1_best, dt2, dt4, qm_acc)
}

fn collect_core_anchor_pairs(
    memory: &AssociativeMemory,
    dim: usize,
    max_pairs: usize,
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let mut pairs = Vec::with_capacity(max_pairs);
    let ids = memory.concept_order();
    for (idx, &cid) in ids.iter().enumerate() {
        if pairs.len() >= max_pairs {
            break;
        }
        let Some(e1) = memory.concept_embedding(cid) else {
            continue;
        };
        if e1.len() != dim || l2_norm(e1) <= 1e-4 {
            continue;
        }
        let next_cid = ids[(idx + 1) % ids.len()];
        let Some(e2) = memory.concept_embedding(next_cid) else {
            continue;
        };
        if e2.len() != dim || l2_norm(e2) <= 1e-4 {
            continue;
        }
        pairs.push((l2_normalize(e1), l2_normalize(e2)));
    }
    pairs
}

fn capture_workspace_anchor_outputs(
    model: &WorkspaceModel,
    ws_cfg: &WorkspaceConfig,
    pairs: &[(Vec<f32>, Vec<f32>)],
    infer_dev: &Device,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    if pairs.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let valid = model.clone().valid().to_device(infer_dev);
    let dim = ws_cfg.dim;
    let b = pairs.len();
    let mut flat = Vec::with_capacity(b * dim);
    for (u, _) in pairs {
        flat.extend_from_slice(u);
    }
    let slots = Tensor::<3>::zeros([b, ws_cfg.num_slots, dim], infer_dev);
    let sens = Tensor::<3>::from_data(TensorData::new(flat, [b, 1, dim]), infer_dev);
    let mem = Tensor::<2>::zeros([b, dim], infer_dev);
    let out = valid.forward_step_batched_entities(slots, sens, None, mem, None, None, None);
    let preds = out
        .pred_next
        .into_data()
        .try_to_vec::<f32>()
        .map(|vals| vals.chunks_exact(dim).map(l2_normalize).collect())
        .unwrap_or_default();
    let progs = out
        .progress_coords
        .into_data()
        .try_to_vec::<f32>()
        .map(|vals| {
            vals.as_chunks::<PROGRESS_DIM>()
                .0
                .iter()
                .map(|c| c.to_vec())
                .collect()
        })
        .unwrap_or_default();
    (preds, progs)
}

fn mean_vec_cosine(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 1.0;
    }
    let mut sum = 0.0_f32;
    let mut cnt = 0usize;
    for (x, y) in a.iter().zip(b.iter()) {
        let c = cosine_similarity(x, y);
        if c.is_finite() {
            sum += c;
            cnt += 1;
        }
    }
    if cnt > 0 { sum / (cnt as f32) } else { 1.0 }
}

/// Runs Milestone 51 anchored multimodal robotics co-training across `TemporalVisionEncoder`,
/// `tactile_adapter`, and `WorkspaceModel` (`workspace_jepa`), strictly preserving
/// `core_anchor_cos >= cfg.min_core_anchor_cos` and disjoint `Train`/`Eval` evaluation.
pub fn train_robotics_world_model(
    memory: &AssociativeMemory,
    robotics_root: &Path,
    ckpt_dir: &Path,
    cfg: &RoboticsTrainConfig,
    device: &Device,
) -> Result<RoboticsTrainReport, WorkspaceError> {
    let t0 = Instant::now();
    let dim = cfg.dim;
    let infer_dev = device.clone().without_autodiff();
    let train_dev = device.clone().autodiff();
    train_dev.seed(cfg.seed);

    let train_idx = RoboticsDatasetIndex::discover(robotics_root, RoboticsSplit::Train)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    let eval_idx = RoboticsDatasetIndex::discover(robotics_root, RoboticsSplit::Eval)
        .map_err(|e| WorkspaceError::Store(e.to_string()))?;
    if train_idx.is_empty() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "no staged robotics train episodes found under '{}'. Run `bash scripts/download_robotics_datasets.sh` first.",
            robotics_root.display()
        )));
    }

    let vis_path = ckpt_dir.join(format!("vision_encoder_{dim}d.bpk"));
    let vis_enc = if vis_path.is_file() {
        NeuralVisionEncoder::new(dim, &infer_dev)
            .load_checkpoint(&vis_path)
            .ok()
            .map(|e| e.valid().to_device(&infer_dev))
    } else {
        None
    };
    let ctx_path = ckpt_dir.join(format!("contextual_text_{dim}d.bpk"));
    let ctx_text = if ctx_path.is_file() {
        ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
            .load_checkpoint(&ctx_path)
            .ok()
    } else {
        None
    };
    let gnd_path = ckpt_dir.join(format!("grounding_{dim}d.bpk"));
    let grounding = if gnd_path.is_file() {
        ConceptualGroundingModel::new(dim, &infer_dev)
            .load_checkpoint(&gnd_path)
            .ok()
    } else {
        None
    };
    let word_lookup = build_word_embedding_lookup(memory);

    let (train_eps, train_frames) = encode_episodes(
        &train_idx,
        memory,
        vis_enc.as_ref(),
        ctx_text.as_ref(),
        grounding.as_ref(),
        &word_lookup,
        dim,
        &infer_dev,
    )?;
    let (eval_eps, eval_frames) = encode_episodes(
        &eval_idx,
        memory,
        vis_enc.as_ref(),
        ctx_text.as_ref(),
        grounding.as_ref(),
        &word_lookup,
        dim,
        &infer_dev,
    )?;

    // ------------------------------------------------------------------
    // Stage 1: Train TemporalVisionEncoder (V-JEPA 4-frame clip + order + language)
    // ------------------------------------------------------------------
    type TemporalSample = (
        [Vec<f32>; VIDEO_CLIP_FRAMES],
        [f32; TEMPORAL_VISION_ACTION_DIM],
        Vec<f32>,
        Vec<f32>,
    );
    let mut temp_samples: Vec<TemporalSample> = Vec::new();
    for ep in &train_eps {
        if !ep.has_vision || ep.frame_vecs.len() < VIDEO_CLIP_FRAMES + 1 {
            continue;
        }
        for t in 0..(ep.frame_vecs.len() - VIDEO_CLIP_FRAMES) {
            temp_samples.push((
                [
                    ep.frame_vecs[t].clone(),
                    ep.frame_vecs[t + 1].clone(),
                    ep.frame_vecs[t + 2].clone(),
                    ep.frame_vecs[t + 3].clone(),
                ],
                ep.actions[t + 3],
                ep.frame_vecs[t + 4].clone(),
                ep.lang_vecs[t].clone(),
            ));
        }
    }

    shuffle_with_seed(&mut temp_samples, cfg.seed ^ 0x1001);
    temp_samples.truncate(6000);

    let mut temp_enc = TemporalVisionEncoder::new(dim, &train_dev);
    if cfg.jepa_only {
        let temp_ckpt = ckpt_dir.join(format!("temporal_vision_{dim}d.bpk"));
        if temp_ckpt.is_file() {
            if let Ok(loaded) = TemporalVisionEncoder::new(dim, &infer_dev).load_checkpoint(&temp_ckpt) {
                temp_enc = loaded;
            }
        }
    }
    let (eval_video_order_acc_before, eval_video_lang_cos_before) =
        eval_temporal_vision(&temp_enc, &eval_eps, dim, &infer_dev);
    let mut saved_temporal_vision = false;
    if !cfg.jepa_only && !temp_samples.is_empty() && cfg.temporal_epochs > 0 {
        let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();
        let bs = cfg.batch_size.clamp(4, 64).min(temp_samples.len());
        let mut step_seed = cfg.seed;
        for ep_i in 0..cfg.temporal_epochs {
            for start in (0..temp_samples.len()).step_by(bs) {
                let end = (start + bs).min(temp_samples.len());
                let n = end - start;
                if n < 2 {
                    continue;
                }
                let mut fwd_flat = Vec::with_capacity(n * VIDEO_CLIP_FRAMES * dim);
                let mut rev_flat = Vec::with_capacity(n * VIDEO_CLIP_FRAMES * dim);
                let mut act_flat = Vec::with_capacity(n * TEMPORAL_VISION_ACTION_DIM);
                let mut nxt_flat = Vec::with_capacity(n * dim);
                let mut lng_flat = Vec::with_capacity(n * dim);
                let mut mean_flat = Vec::with_capacity(n * dim);
                for (clip, act, nxt, lng) in &temp_samples[start..end] {
                    let mut m = vec![0.0_f32; dim];
                    for f in clip {
                        fwd_flat.extend_from_slice(f);
                        for (dst, &v) in m.iter_mut().zip(f.iter()) {
                            *dst += v;
                        }
                    }
                    for f in clip.iter().rev() {
                        rev_flat.extend_from_slice(f);
                    }
                    mean_flat.extend_from_slice(&l2_normalize(&m));
                    act_flat.extend_from_slice(act);
                    nxt_flat.extend_from_slice(nxt);
                    lng_flat.extend_from_slice(lng);
                }
                let x_fwd = Tensor::<3>::from_data(
                    TensorData::new(fwd_flat, [n, VIDEO_CLIP_FRAMES, dim]),
                    &train_dev,
                );
                let x_rev = Tensor::<3>::from_data(
                    TensorData::new(rev_flat, [n, VIDEO_CLIP_FRAMES, dim]),
                    &train_dev,
                );
                let a_t = Tensor::<2>::from_data(
                    TensorData::new(act_flat, [n, TEMPORAL_VISION_ACTION_DIM]),
                    &train_dev,
                );
                let y_nxt = Tensor::<2>::from_data(TensorData::new(nxt_flat, [n, dim]), &train_dev);
                let y_lng = Tensor::<2>::from_data(TensorData::new(lng_flat, [n, dim]), &train_dev);
                let y_mean =
                    Tensor::<2>::from_data(TensorData::new(mean_flat, [n, dim]), &train_dev);

                let (clip_z, clip_raw, pred_next) = temp_enc.forward_clip(x_fwd, Some(a_t));
                let (rev_z, _, _) = temp_enc.forward_clip(x_rev, None);

                let pred_loss = ((pred_next * y_nxt).sum_dim(1).mean() * -1.0) + 1.0;
                let lang_loss = ((clip_z.clone() * y_lng).sum_dim(1).mean() * -1.0) + 1.0;
                let anchor_loss = ((clip_z.clone() * y_mean).sum_dim(1).mean() * -1.0) + 1.0;
                // Push reversed clip away from forward clip (margin 0.85)
                let order_cos = (clip_z * rev_z).sum_dim(1);
                let order_loss = (order_cos - 0.85).clamp_min(0.0).mean();
                let sigreg = compute_sigreg_loss(clip_raw, 16, step_seed);
                step_seed = step_seed.wrapping_add(17);

                let total = pred_loss
                    + lang_loss * 0.25
                    + order_loss * 0.35
                    + anchor_loss * 0.30
                    + sigreg * 0.04;
                let grads = GradientsParams::from_grads(total.backward(), &temp_enc);
                let lr = 1.5e-3 * (1.0 - 0.7 * (ep_i as f64) / (cfg.temporal_epochs.max(1) as f64));
                temp_enc = optim.step(lr, temp_enc, grads);
            }
        }
        let temp_ckpt = ckpt_dir.join(format!("temporal_vision_{dim}d.bpk"));
        temp_enc.save_checkpoint(&temp_ckpt)?;
        saved_temporal_vision = true;
    }
    let (eval_video_order_acc_after, eval_video_lang_cos_after) =
        eval_temporal_vision(&temp_enc, &eval_eps, dim, &infer_dev);

    // ------------------------------------------------------------------
    // Stage 2: Train Tactile ModalAdapterModule (64d -> dim)
    // ------------------------------------------------------------------
    let mut tac_train: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for ep in &train_eps {
        for (raw_opt, lang_z) in ep.tactile_raw64.iter().zip(ep.lang_vecs.iter()) {
            if let Some(raw) = raw_opt {
                if raw.len() == TACTILE_RAW_DIM {
                    tac_train.push((raw.clone(), lang_z.clone()));
                }
            }
        }
    }
    shuffle_with_seed(&mut tac_train, cfg.seed ^ 0x2002);
    tac_train.truncate(6000);
    let tactile_train_samples = tac_train.len();
    let tac_base_cpu = base_projection_matrix(&ModalityId::tactile(), TACTILE_RAW_DIM, dim);
    let mut tac_adapter = ModalAdapterModule::new_zero_residual(TACTILE_RAW_DIM, dim, &train_dev);
    if cfg.jepa_only {
        let tac_ckpt = ckpt_dir.join(format!("tactile_adapter_{dim}d.bpk"));
        if tac_ckpt.is_file() {
            if let Ok(loaded) = ModalAdapterModule::new_zero_residual(TACTILE_RAW_DIM, dim, &infer_dev)
                .load_checkpoint(&tac_ckpt)
            {
                tac_adapter = loaded;
            }
        }
    }
    let (eval_tactile_lang_cos_before, tactile_eval_samples) =
        eval_tactile_adapter(&tac_adapter, &tac_base_cpu, &eval_eps, dim, &infer_dev);
    let mut saved_tactile_adapter = false;
    if !cfg.jepa_only && tactile_train_samples >= 4 && cfg.tactile_epochs > 0 {
        let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();
        let b_t = Tensor::<2>::from_data(
            TensorData::new(tac_base_cpu.clone(), [TACTILE_RAW_DIM, dim]),
            &train_dev,
        );
        let bs = cfg.batch_size.clamp(4, 64).min(tactile_train_samples);
        let mut step_seed = cfg.seed ^ 0x55AA;
        for ep_i in 0..cfg.tactile_epochs {
            for start in (0..tactile_train_samples).step_by(bs) {
                let end = (start + bs).min(tactile_train_samples);
                let n = end - start;
                if n < 2 {
                    continue;
                }
                let mut x_flat = Vec::with_capacity(n * TACTILE_RAW_DIM);
                let mut y_flat = Vec::with_capacity(n * dim);
                for (x, y) in &tac_train[start..end] {
                    x_flat.extend_from_slice(x);
                    y_flat.extend_from_slice(y);
                }
                let x_t =
                    Tensor::<2>::from_data(TensorData::new(x_flat, [n, TACTILE_RAW_DIM]), &train_dev);
                let y_t = Tensor::<2>::from_data(TensorData::new(y_flat, [n, dim]), &train_dev);
                let pred = tac_adapter.forward_with_base(x_t, b_t.clone());
                let align_loss = ((pred.clone() * y_t).sum_dim(1).mean() * -1.0) + 1.0;
                let sigreg = compute_sigreg_loss(pred, 16, step_seed);
                step_seed = step_seed.wrapping_add(13);
                let loss = align_loss + sigreg * 0.04;
                let grads = GradientsParams::from_grads(loss.backward(), &tac_adapter);
                let lr = 2e-3 * (1.0 - 0.6 * (ep_i as f64) / (cfg.tactile_epochs.max(1) as f64));
                tac_adapter = optim.step(lr, tac_adapter, grads);
            }
        }
        let tac_ckpt = ckpt_dir.join(format!("tactile_adapter_{dim}d.bpk"));
        tac_adapter.save_checkpoint(&tac_ckpt)?;
        saved_tactile_adapter = true;
    }
    let (eval_tactile_lang_cos_after, _) =
        eval_tactile_adapter(&tac_adapter, &tac_base_cpu, &eval_eps, dim, &infer_dev);

    // ------------------------------------------------------------------
    // Stage 3: Anchored Action-Conditioned WorkspaceModel Co-Training
    // ------------------------------------------------------------------
    let ws_cfg = if cfg.core_v3 {
        WorkspaceConfig::core_v3(dim)
    } else {
        WorkspaceConfig::compact(dim)
    };
    let ckpt_stem = if cfg.core_v3 {
        format!("workspace_jepa_v3_{dim}d")
    } else {
        format!("workspace_jepa_{dim}d")
    };
    let ws_ckpt = ckpt_dir.join(format!("{ckpt_stem}.bpk"));
    let backup_dir = ckpt_dir.join("backups");
    let backup_path = backup_dir.join(format!("{ckpt_stem}.pre_m51.bpk"));
    let mut ws_model = if !cfg.core_v3 && backup_path.is_file() {
        WorkspaceModel::new(&ws_cfg, &train_dev).load_checkpoint(&backup_path)?
    } else if ws_ckpt.is_file() {
        let _ = fs::create_dir_all(&backup_dir);
        if !backup_path.is_file() {
            let _ = fs::copy(&ws_ckpt, &backup_path);
        }
        WorkspaceModel::new(&ws_cfg, &train_dev).load_checkpoint(&ws_ckpt)?
    } else {
        WorkspaceModel::new(&ws_cfg, &train_dev)
    };

    let anchor_pairs = collect_core_anchor_pairs(memory, dim, 256);
    let (anchor_ref_outs, anchor_ref_progs) =
        capture_workspace_anchor_outputs(&ws_model, &ws_cfg, &anchor_pairs, &infer_dev);
    let core_anchor_cos_before = mean_vec_cosine(&anchor_ref_outs, &anchor_ref_outs);

    let (
        eval_dt1_cos_before,
        eval_dt1_best_branch_cos_before,
        eval_dt2_cos_before,
        eval_dt4_cos_before,
        eval_quasimetric_acc_before,
    ) = eval_workspace_on_robotics(&ws_model, &ws_cfg, &eval_eps, &infer_dev);

    // Build balanced multi-horizon (dt in {1, 2, 4}) action-conditioned robotics transitions
    // with M=2 [frame_z, state_z] + M59 innovation-kurtosis weight, keeping vision (LIBERO)
    // and tactile (~50/50) balanced.
    type RoboTransition = (
        Vec<f32>,
        Vec<f32>,
        [f32; TEMPORAL_VISION_ACTION_DIM],
        usize,
        Vec<f32>,
        f32,
    );
    let mut vis_trans: Vec<RoboTransition> = Vec::new();
    let mut tac_trans: Vec<RoboTransition> = Vec::new();
    for ep in &train_eps {
        let ep_weights = crate::jepa_geom::compute_episode_kurtosis_weights(&ep.frame_vecs, None);
        let dst = if ep.has_vision {
            &mut vis_trans
        } else {
            &mut tac_trans
        };
        for &dt in &[1usize, 2, 4] {
            if ep.frame_vecs.len() <= dt {
                continue;
            }
            for t in 0..(ep.frame_vecs.len() - dt) {
                let w = ep_weights.get(t).copied().unwrap_or(1.0);
                dst.push((
                    ep.frame_vecs[t].clone(),
                    ep.state_vecs[t].clone(),
                    ep.actions[t],
                    dt,
                    ep.frame_vecs[t + dt].clone(),
                    w,
                ));
            }
        }
    }
    shuffle_with_seed(&mut vis_trans, cfg.seed ^ 0x3003);
    shuffle_with_seed(&mut tac_trans, cfg.seed ^ 0x4004);
    vis_trans.truncate(6000);
    let tac_cap = if vis_trans.is_empty() {
        6000
    } else {
        vis_trans.len().clamp(2000, 6000)
    };
    tac_trans.truncate(tac_cap);
    let mut robo_trans: Vec<RoboTransition> = Vec::with_capacity(vis_trans.len() + tac_trans.len());
    robo_trans.append(&mut vis_trans);
    robo_trans.append(&mut tac_trans);
    shuffle_with_seed(&mut robo_trans, cfg.seed ^ 0x5005);

    // Build task-conditioned long-horizon quasimetric pairs on goal-directed LIBERO episodes
    // (fallback to all train episodes if no vision episodes are present, e.g. unit tests).
    type QmPair = (
        [Vec<f32>; 3], // early [frame_z, state_z, lang_z]
        [Vec<f32>; 3], // late  [frame_z, state_z, lang_z]
    );
    let has_train_vision = train_eps.iter().any(|e| e.has_vision);
    let mut qm_pairs: Vec<QmPair> = Vec::new();
    for ep in &train_eps {
        if has_train_vision && !ep.has_vision {
            continue;
        }
        let n = ep.frame_vecs.len();
        if n < 4 {
            continue;
        }
        let min_gap = (n / 4).max(8).min(n - 1);
        for t in 0..(n - min_gap) {
            for &gap in &[min_gap, (min_gap * 2).min(n - 1 - t)] {
                let late = (t + gap).min(n - 1);
                if late > t {
                    qm_pairs.push((
                        [
                            ep.frame_vecs[t].clone(),
                            ep.state_vecs[t].clone(),
                            ep.lang_vecs[t].clone(),
                        ],
                        [
                            ep.frame_vecs[late].clone(),
                            ep.state_vecs[late].clone(),
                            ep.lang_vecs[late].clone(),
                        ],
                    ));
                }
            }
        }
    }
    shuffle_with_seed(&mut qm_pairs, cfg.seed ^ 0x6006);
    qm_pairs.truncate(6000);

    let mut saved_workspace_jepa = false;
    if !robo_trans.is_empty() && cfg.jepa_epochs > 0 {
        let bs = cfg.batch_size.clamp(4, 48).min(robo_trans.len());
        let mut step_seed = cfg.seed ^ 0xA5A5;

        // Phase 3a: Decoupled action_proj + dt_proj warm-up (zero WordNet core drift because
        // WordNet anchor replay uses action_cond = None and dt_cond = None).
        let warmup_epochs = 6usize.min(cfg.jepa_epochs.max(2));
        let mut opt_act = AdamWConfig::new().with_weight_decay(1e-4).init();
        let mut opt_dt = AdamWConfig::new().with_weight_decay(1e-4).init();
        for ep_i in 0..warmup_epochs {
            let decay = 1.0 - 0.5 * (ep_i as f64) / (warmup_epochs.max(1) as f64);
            for start in (0..robo_trans.len()).step_by(bs) {
                let end = (start + bs).min(robo_trans.len());
                let n = end - start;
                if n < 2 {
                    continue;
                }
                let mut s_flat = Vec::with_capacity(n * 2 * dim);
                let mut a_flat = Vec::with_capacity(n * TEMPORAL_VISION_ACTION_DIM);
                let mut dt_flat = Vec::with_capacity(n * DT_COND_DIM);
                let mut y_flat = Vec::with_capacity(n * dim);
                let mut w_flat = Vec::with_capacity(n);
                for (u_frame, u_state, act, dt, v, w) in &robo_trans[start..end] {
                    s_flat.extend_from_slice(u_frame);
                    s_flat.extend_from_slice(u_state);
                    a_flat.extend_from_slice(act);
                    dt_flat.extend_from_slice(&encode_dt_features(*dt as f32));
                    y_flat.extend_from_slice(v);
                    w_flat.push(*w);
                }
                let slots = Tensor::<3>::zeros([n, ws_cfg.num_slots, dim], &train_dev);
                let sens =
                    Tensor::<3>::from_data(TensorData::new(s_flat, [n, 2, dim]), &train_dev);
                let mem = Tensor::<2>::zeros([n, dim], &train_dev);
                let act_t = Tensor::<2>::from_data(
                    TensorData::new(a_flat, [n, TEMPORAL_VISION_ACTION_DIM]),
                    &train_dev,
                );
                let dt_t =
                    Tensor::<2>::from_data(TensorData::new(dt_flat, [n, DT_COND_DIM]), &train_dev);
                let y_t = Tensor::<2>::from_data(TensorData::new(y_flat, [n, dim]), &train_dev);
                let w_t = Tensor::<1>::from_data(TensorData::new(w_flat, [n]), &train_dev);

                let out = ws_model.forward_step_batched_entities(
                    slots,
                    sens,
                    None,
                    mem,
                    Some(act_t),
                    Some(dt_t),
                    None,
                );
                let pred_loss = crate::jepa_geom::weighted_k_branch_wta_loss(
                    out.pred_branches,
                    out.pred_next,
                    y_t,
                    w_t,
                );
                let sigreg = compute_sigreg_loss(out.pred_raw, 16, step_seed);
                step_seed = step_seed.wrapping_add(11);
                let total = pred_loss + sigreg * 0.02;

                let mut raw_grads = total.backward();
                let g_act = GradientsParams::from_module(&mut raw_grads, &ws_model.action_proj);
                let g_dt = GradientsParams::from_module(&mut raw_grads, &ws_model.dt_proj);
                ws_model.action_proj = opt_act.step(2.5e-3 * decay, ws_model.action_proj, g_act);
                ws_model.dt_proj = opt_dt.step(6.0e-4 * decay, ws_model.dt_proj, g_dt);
            }
        }

        // Phase 3b: Full-trunk anchored co-training (K=4 WTA + task-conditioned M=3 long-horizon
        // quasimetric + 50/50 WordNet core pred_next & progress_coords anchor replay).
        let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();
        let mut qm_cursor = 0usize;
        for ep_i in 0..cfg.jepa_epochs {
            let mut anchor_cursor = 0usize;
            for start in (0..robo_trans.len()).step_by(bs) {
                let end = (start + bs).min(robo_trans.len());
                let n = end - start;
                if n < 2 {
                    continue;
                }
                let mut s_flat = Vec::with_capacity(n * 2 * dim);
                let mut a_flat = Vec::with_capacity(n * TEMPORAL_VISION_ACTION_DIM);
                let mut dt_flat = Vec::with_capacity(n * DT_COND_DIM);
                let mut y_flat = Vec::with_capacity(n * dim);
                let mut w_flat = Vec::with_capacity(n);
                for (u_frame, u_state, act, dt, v, w) in &robo_trans[start..end] {
                    s_flat.extend_from_slice(u_frame);
                    s_flat.extend_from_slice(u_state);
                    a_flat.extend_from_slice(act);
                    dt_flat.extend_from_slice(&encode_dt_features(*dt as f32));
                    y_flat.extend_from_slice(v);
                    w_flat.push(*w);
                }

                let slots = Tensor::<3>::zeros([n, ws_cfg.num_slots, dim], &train_dev);
                let sens =
                    Tensor::<3>::from_data(TensorData::new(s_flat, [n, 2, dim]), &train_dev);
                let mem = Tensor::<2>::zeros([n, dim], &train_dev);
                let act_t = Tensor::<2>::from_data(
                    TensorData::new(a_flat, [n, TEMPORAL_VISION_ACTION_DIM]),
                    &train_dev,
                );
                let dt_t =
                    Tensor::<2>::from_data(TensorData::new(dt_flat, [n, DT_COND_DIM]), &train_dev);
                let y_t = Tensor::<2>::from_data(TensorData::new(y_flat, [n, dim]), &train_dev);
                let w_t = Tensor::<1>::from_data(TensorData::new(w_flat, [n]), &train_dev);

                let out = ws_model.forward_step_batched_entities(
                    slots,
                    sens,
                    None,
                    mem,
                    Some(act_t),
                    Some(dt_t),
                    None,
                );
                let pred_loss = crate::jepa_geom::weighted_k_branch_wta_loss(
                    out.pred_branches,
                    out.pred_next,
                    y_t,
                    w_t,
                );
                let sigreg = compute_sigreg_loss(out.pred_raw, 16, step_seed);
                step_seed = step_seed.wrapping_add(19);

                // Task-conditioned (M=3: [frame_z, state_z, lang_z]) long-horizon quasimetric loss
                let qm_loss = if !qm_pairs.is_empty() {
                    let qn = (n / 2).max(2).min(qm_pairs.len());
                    let mut qu_flat = Vec::with_capacity(qn * 3 * dim);
                    let mut qv_flat = Vec::with_capacity(qn * 3 * dim);
                    for k in 0..qn {
                        let idx = (qm_cursor + k) % qm_pairs.len();
                        for tok in &qm_pairs[idx].0 {
                            qu_flat.extend_from_slice(tok);
                        }
                        for tok in &qm_pairs[idx].1 {
                            qv_flat.extend_from_slice(tok);
                        }
                    }
                    qm_cursor = (qm_cursor + qn) % qm_pairs.len();
                    let q_slots = Tensor::<3>::zeros([qn, ws_cfg.num_slots, dim], &train_dev);
                    let q_mem = Tensor::<2>::zeros([qn, dim], &train_dev);
                    let qu_ent =
                        Tensor::<3>::from_data(TensorData::new(qu_flat, [qn, 3, dim]), &train_dev);
                    let qv_ent =
                        Tensor::<3>::from_data(TensorData::new(qv_flat, [qn, 3, dim]), &train_dev);
                    let p_u = ws_model
                        .forward_step_batched_entities(
                            q_slots.clone(),
                            qu_ent,
                            None,
                            q_mem.clone(),
                            None,
                            None,
                            None,
                        )
                        .progress_coords;
                    let p_v = ws_model
                        .forward_step_batched_entities(
                            q_slots, qv_ent, None, q_mem, None, None, None,
                        )
                        .progress_coords;
                    let d_fwd = quasimetric_from_coords(p_u.clone(), p_v.clone());
                    let d_rev = quasimetric_from_coords(p_v, p_u);
                    (d_fwd - d_rev + 0.35).clamp_min(0.0).mean()
                } else {
                    Tensor::<1>::zeros([1], &train_dev)
                };

                // Mandatory 50/50 core WordNet anchor replay (pred_next cosine + progress_coords MSE)
                let (anchor_pred_loss, anchor_prog_loss) =
                    if !anchor_pairs.is_empty() && anchor_ref_outs.len() == anchor_pairs.len() {
                        let an = n.min(anchor_pairs.len());
                        let mut au_flat = Vec::with_capacity(an * dim);
                        let mut ar_flat = Vec::with_capacity(an * dim);
                        let mut ap_flat = Vec::with_capacity(an * PROGRESS_DIM);
                        let has_prog_refs = anchor_ref_progs.len() == anchor_pairs.len();
                        for k in 0..an {
                            let idx = (anchor_cursor + k) % anchor_pairs.len();
                            au_flat.extend_from_slice(&anchor_pairs[idx].0);
                            ar_flat.extend_from_slice(&anchor_ref_outs[idx]);
                            if has_prog_refs {
                                ap_flat.extend_from_slice(&anchor_ref_progs[idx]);
                            }
                        }
                        anchor_cursor = (anchor_cursor + an) % anchor_pairs.len();
                        let a_slots = Tensor::<3>::zeros([an, ws_cfg.num_slots, dim], &train_dev);
                        let a_sens = Tensor::<3>::from_data(
                            TensorData::new(au_flat, [an, 1, dim]),
                            &train_dev,
                        );
                        let a_mem = Tensor::<2>::zeros([an, dim], &train_dev);
                        let a_ref =
                            Tensor::<2>::from_data(TensorData::new(ar_flat, [an, dim]), &train_dev);
                        let a_out = ws_model.forward_step_batched_entities(
                            a_slots, a_sens, None, a_mem, None, None, None,
                        );
                        let p_loss = ((a_out.pred_next * a_ref).sum_dim(1).mean() * -1.0) + 1.0;
                        let pr_loss = if has_prog_refs {
                            let a_pref = Tensor::<2>::from_data(
                                TensorData::new(ap_flat, [an, PROGRESS_DIM]),
                                &train_dev,
                            );
                            (a_out.progress_coords - a_pref).powf_scalar(2.0).mean()
                        } else {
                            Tensor::<1>::zeros([1], &train_dev)
                        };
                        (p_loss, pr_loss)
                    } else {
                        (
                            Tensor::<1>::zeros([1], &train_dev),
                            Tensor::<1>::zeros([1], &train_dev),
                        )
                    };

                let total = pred_loss
                    + qm_loss * 0.50
                    + sigreg * 0.03
                    + anchor_pred_loss * 2.5
                    + anchor_prog_loss * 2.0;
                let grads = GradientsParams::from_grads(total.backward(), &ws_model);
                let lr = 1.2e-4 * (1.0 - 0.5 * (ep_i as f64) / (cfg.jepa_epochs.max(1) as f64));
                ws_model = optim.step(lr, ws_model, grads);
            }
        }

        let (post_anchor_outs, _) =
            capture_workspace_anchor_outputs(&ws_model, &ws_cfg, &anchor_pairs, &infer_dev);
        let core_anchor_cos_after = mean_vec_cosine(&anchor_ref_outs, &post_anchor_outs);
        if core_anchor_cos_after < cfg.min_core_anchor_cos || !core_anchor_cos_after.is_finite() {
            return Err(WorkspaceError::InvalidConfig(format!(
                "train-robotics aborted workspace_jepa overwrite: core_anchor_cos={core_anchor_cos_after:.4} < {:.4}",
                cfg.min_core_anchor_cos
            )));
        }
        ws_model.save_checkpoint(&ws_ckpt)?;
        saved_workspace_jepa = true;

        let (
            eval_dt1_cos_after,
            eval_dt1_best_branch_cos_after,
            eval_dt2_cos_after,
            eval_dt4_cos_after,
            eval_quasimetric_acc_after,
        ) = eval_workspace_on_robotics(&ws_model, &ws_cfg, &eval_eps, &infer_dev);

        return Ok(RoboticsTrainReport {
            train_episodes: train_eps.len(),
            eval_episodes: eval_eps.len(),
            train_frames,
            eval_frames,
            tactile_train_samples,
            tactile_eval_samples,
            eval_dt1_cos_before,
            eval_dt1_cos_after,
            eval_dt1_best_branch_cos_before,
            eval_dt1_best_branch_cos_after,
            eval_dt2_cos_before,
            eval_dt2_cos_after,
            eval_dt4_cos_before,
            eval_dt4_cos_after,
            eval_video_order_acc_before,
            eval_video_order_acc_after,
            eval_video_lang_cos_before,
            eval_video_lang_cos_after,
            eval_tactile_lang_cos_before,
            eval_tactile_lang_cos_after,
            eval_quasimetric_acc_before,
            eval_quasimetric_acc_after,
            core_anchor_cos_before,
            core_anchor_cos_after,
            saved_temporal_vision,
            saved_tactile_adapter,
            saved_workspace_jepa,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        });
    }

    Ok(RoboticsTrainReport {
        train_episodes: train_eps.len(),
        eval_episodes: eval_eps.len(),
        train_frames,
        eval_frames,
        tactile_train_samples,
        tactile_eval_samples,
        eval_dt1_cos_before,
        eval_dt1_cos_after: eval_dt1_cos_before,
        eval_dt1_best_branch_cos_before,
        eval_dt1_best_branch_cos_after: eval_dt1_best_branch_cos_before,
        eval_dt2_cos_before,
        eval_dt2_cos_after: eval_dt2_cos_before,
        eval_dt4_cos_before,
        eval_dt4_cos_after: eval_dt4_cos_before,
        eval_video_order_acc_before,
        eval_video_order_acc_after,
        eval_video_lang_cos_before,
        eval_video_lang_cos_after,
        eval_tactile_lang_cos_before,
        eval_tactile_lang_cos_after,
        eval_quasimetric_acc_before,
        eval_quasimetric_acc_after: eval_quasimetric_acc_before,
        core_anchor_cos_before,
        core_anchor_cos_after: core_anchor_cos_before,
        saved_temporal_vision,
        saved_tactile_adapter,
        saved_workspace_jepa,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Evaluates two [`WorkspaceModel`] checkpoints (`Core v2 Compact` vs `Core v3`) side-by-side
/// on the exact same held-out disjoint robotics eval split (`dt1`, `dt1_best`, `dt2`, `dt4`, `quasimetric_acc`).
#[allow(clippy::type_complexity)]
pub fn evaluate_robotics_models_ab(
    memory: &AssociativeMemory,
    robotics_root: &Path,
    ckpt_dir: &Path,
    dim: usize,
    v2_model: &WorkspaceModel,
    v3_model: &WorkspaceModel,
    device: &Device,
) -> Result<(usize, (f32, f32, f32, f32, f32), (f32, f32, f32, f32, f32)), WorkspaceError> {
    let infer_dev = device.clone().without_autodiff();
    let eval_idx = RoboticsDatasetIndex::discover(robotics_root, RoboticsSplit::Eval)
        .map_err(|e| WorkspaceError::Store(format!("failed discovering robotics eval split: {e}")))?;
    if eval_idx.episodes.is_empty() {
        return Err(WorkspaceError::InvalidConfig(format!(
            "no held-out robotics eval episodes under '{}'",
            robotics_root.display()
        )));
    }
    let vis_path = ckpt_dir.join(format!("vision_encoder_{dim}d.bpk"));
    let vis_enc = if vis_path.is_file() {
        NeuralVisionEncoder::new(dim, &infer_dev)
            .load_checkpoint(&vis_path)
            .ok()
    } else {
        None
    };
    let ctx_path = ckpt_dir.join(format!("contextual_text_{dim}d.bpk"));
    let ctx_text = if ctx_path.is_file() {
        ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
            .load_checkpoint(&ctx_path)
            .ok()
    } else {
        None
    };
    let gnd_path = ckpt_dir.join(format!("grounding_{dim}d.bpk"));
    let grounding = if gnd_path.is_file() {
        ConceptualGroundingModel::new(dim, &infer_dev)
            .load_checkpoint(&gnd_path)
            .ok()
    } else {
        None
    };
    let word_lookup = build_word_embedding_lookup(memory);
    let (eval_eps, _) = encode_episodes(
        &eval_idx,
        memory,
        vis_enc.as_ref(),
        ctx_text.as_ref(),
        grounding.as_ref(),
        &word_lookup,
        dim,
        &infer_dev,
    )?;

    let v2_cfg = WorkspaceConfig::compact(dim);
    let v3_cfg = WorkspaceConfig::core_v3(dim);
    let v2_scores = eval_workspace_on_robotics(v2_model, &v2_cfg, &eval_eps, &infer_dev);
    let v3_scores = eval_workspace_on_robotics(v3_model, &v3_cfg, &eval_eps, &infer_dev);
    Ok((eval_eps.len(), v2_scores, v3_scores))
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_memory::seed_english_lexicon;

    #[test]
    fn train_robotics_world_model_converges_and_preserves_core_anchors() {
        let root = std::env::temp_dir().join(format!("noema_m51_robo_train_{}", std::process::id()));
        let ckpt_dir = root.join("ckpts");
        let robo_dir = root.join("robotics");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&ckpt_dir).expect("mkdir ckpts");

        for ep in 0..6usize {
            let ep_dir = robo_dir.join("synth_tactile").join(format!("ep_{ep:04}"));
            fs::create_dir_all(&ep_dir).expect("mkdir ep");
            let mut lines = String::new();
            for f in 0..10usize {
                let p = if f >= 5 { 6.0_f32 } else { 0.0_f32 };
                let rec = serde_json::json!({
                    "dataset": "synth_tactile",
                    "episode_index": ep,
                    "frame_index": f,
                    "timestamp": (f as f32) * 0.2,
                    "language": if f >= 5 { "firm tactile grasp holding object" } else { "move robotic gripper arm" },
                    "state": [f as f32 * 0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
                    "action": [0.2, -0.1, 0.05, 0.0, 0.0, 0.0],
                    "tactile": [p, p * 0.5, 0.0, p],
                    "tactile_rows": 2,
                    "tactile_cols": 2,
                    "image_path": null,
                    "audio_path": null
                });
                lines.push_str(&rec.to_string());
                lines.push('\n');
            }
            fs::write(ep_dir.join("episode.jsonl"), lines).expect("write jsonl");
        }

        let dim = 64usize;
        let mem = seed_english_lexicon(dim);
        let device = Device::flex();
        let cfg = RoboticsTrainConfig {
            dim,
            temporal_epochs: 2,
            tactile_epochs: 6,
            jepa_epochs: 4,
            batch_size: 8,
            min_core_anchor_cos: 0.95,
            seed: 51,
            ..Default::default()
        };
        let rep = train_robotics_world_model(&mem, &robo_dir, &ckpt_dir, &cfg, &device)
            .expect("train_robotics succeeds");
        assert_eq!(rep.train_episodes, 4);
        assert_eq!(rep.eval_episodes, 2);
        assert!(rep.saved_tactile_adapter);
        assert!(rep.saved_workspace_jepa);
        assert!(
            rep.core_anchor_cos_after >= 0.95,
            "core_anchor_cos drifted: {:.4}",
            rep.core_anchor_cos_after
        );
        assert!(
            rep.eval_tactile_lang_cos_after > rep.eval_tactile_lang_cos_before,
            "expected tactile-language gain: {:.4} -> {:.4}",
            rep.eval_tactile_lang_cos_before,
            rep.eval_tactile_lang_cos_after
        );
        assert!(rep.eval_dt1_cos_after.is_finite());

        let _ = fs::remove_dir_all(&root);
    }
}
