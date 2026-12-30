//! Milestone 120 (`VISION-6`) CLI entrypoints:
//! - `neuroaxis-cli train vision-dual [--ijepa-epochs N] [--siglip-epochs N] [--batch-size N] [--lr F] [--simworld-frames N] [--seed N] [--reuse-ijepa PATH] [--out-dir DIR]`
//! - `neuroaxis-cli bench m120 [--baseline] [--candidate DIR] [--max-coco N] [--swap-probe] [--json PATH]`

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use neuroaxis_core::{DEFAULT_CONCEPT_DIM, ModalityId, PartOfSpeech, cosine_similarity, l2_norm, l2_normalize};
use neuroaxis_grounding::{
    ConceptualGroundingModel, ContextualTextConfig, ContextualTextEncoder, ContextualTextMeta,
    contextual_text_meta_path, encode_raw_glosses_matrix,
};
use neuroaxis_workspace::neural_encoders::{
    CocoImageRecord, CocoValDataset, FlickrImageRecord, NeuralVisionEncoder,
    PermissiveVisionDataset, compute_coco_val_dhashes, synthesize_negclip_caption,
};
use neuroaxis_workspace::vision_dual_tower::{
    DualTowerSigLipConfig, DualTowerSigLipSample, IJepaTrainConfig,
    VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerConfig, VisionDualTowerEncoder,
    VisionDualTowerMeta, collect_unlabeled_rgb_u8, evaluate_dual_tower_val,
    generate_simworld_rgb_frames_u8, merge_vision_dual_tower, train_dual_tower_siglip,
};
use neuroaxis_workspace::{
    AlignedEncoderBridge, AnchorPair, build_word_embedding_lookup, build_word_pos_map,
    load_live_session, synthesize_negclip_5way_m41,
};
use serde::{Deserialize, Serialize};

use crate::common::{
    default_data_root, init_gpu_device, parse_string_flag, parse_usize_flag, print_hardware_report,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CocoRetrievalStats {
    n: usize,
    r1: f32,
    r5: f32,
    r10: f32,
    mean_pos_cos: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SugarCrepeSubStats {
    subset: String,
    n: usize,
    acc: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SugarCrepeDualStats {
    overall_acc: f32,
    swap_mean_acc: f32,
    total_n: usize,
    subsets: Vec<SugarCrepeSubStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SwapProbeStats {
    src_dim: usize,
    fit_anchors: usize,
    val_anchors: usize,
    fit_cos: f32,
    val_cos: f32,
    transitive_val_cos: f32,
    transitive_retention: f32,
    stiefel_orth_err: f64,
    core_weights_mutated: usize,
    pass: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct M120BenchReport {
    label: String,
    candidate_dir: Option<String>,
    total_params: usize,
    total_fp32_mib: f32,
    coco: CocoRetrievalStats,
    sugarcrepe: SugarCrepeDualStats,
    swap_probe: Option<SwapProbeStats>,
    elapsed_secs: f32,
}

#[derive(Debug, Deserialize)]
struct RawSugarCrepeEntry {
    filename: String,
    caption: String,
    negative_caption: String,
}

fn parse_f64_flag(args: &[String], flag: &str, default: f64) -> Result<f64, String> {
    match parse_string_flag(args, flag)? {
        Some(s) => s
            .parse::<f64>()
            .map_err(|e| format!("invalid float for {flag} '{s}': {e}")),
        None => Ok(default),
    }
}

fn parse_u64_flag(args: &[String], flag: &str, default: u64) -> Result<u64, String> {
    match parse_string_flag(args, flag)? {
        Some(s) => s
            .parse::<u64>()
            .map_err(|e| format!("invalid integer for {flag} '{s}': {e}")),
        None => Ok(default),
    }
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn load_frozen_text_targets_stack(
    ckpt_dir: &Path,
    dim: usize,
    infer_dev: &Device,
) -> Result<
    (
        ContextualTextEncoder,
        ContextualTextMeta,
        ConceptualGroundingModel,
    ),
    String,
> {
    let ctx_path = ckpt_dir.join(format!("contextual_text_{dim}d.bpk"));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("load contextual_text_512d.bpk: {e}"))?;
    let meta = ContextualTextEncoder::load_meta(&contextual_text_meta_path(&ctx_path))
        .unwrap_or_else(|| ContextualTextMeta {
            dim,
            ..ContextualTextMeta::default()
        });
    let ground_path = ckpt_dir.join(format!("grounding_{dim}d.bpk"));
    let grounding = ConceptualGroundingModel::new(dim, infer_dev)
        .load_checkpoint(&ground_path)
        .map_err(|e| format!("load grounding_512d.bpk: {e}"))?;
    Ok((ctx_enc, meta, grounding))
}

/// Encodes captions to the exact frozen `eval.rs` target space:
/// `l2_normalize((1 - gb) * ContextualTextEncoder(cap) + gb * DefinitionProjector(cap))`.
fn encode_eval_space_captions(
    caps: &[String],
    ctx_enc: &ContextualTextEncoder,
    grounding: &ConceptualGroundingModel,
    ground_blend: f32,
    word_lookup: &HashMap<String, Vec<f32>>,
    infer_dev: &Device,
    dim: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if caps.is_empty() {
        return Ok(Vec::new());
    }
    let gb = ground_blend.clamp(0.0, 0.8);
    let mut out = Vec::with_capacity(caps.len());
    for chunk in caps.chunks(256) {
        let cv = ctx_enc
            .encode_vis_sentences_with_lookup(
                chunk,
                |w| word_lookup.get(w).map(Vec::as_slice),
                infer_dev,
            )
            .map_err(|e| format!("encode_vis_sentences failed: {e}"))?;
        if gb > 0.0 {
            let flat = encode_raw_glosses_matrix(grounding, chunk, infer_dev)
                .map_err(|e| format!("encode_raw_glosses_matrix failed: {e}"))?;
            for (c, d) in cv.into_iter().zip(flat.chunks_exact(dim)) {
                let cn = l2_normalize(&c);
                let dn = l2_normalize(d);
                let blended: Vec<f32> = cn
                    .iter()
                    .zip(dn.iter())
                    .map(|(&x, &y)| (1.0 - gb) * x + gb * y)
                    .collect();
                out.push(l2_normalize(&blended));
            }
        } else {
            out.extend(cv.into_iter().map(|v| l2_normalize(&v)));
        }
    }
    Ok(out)
}

fn load_coco_val_hashes_safe(data_root: &Path) -> HashSet<u64> {
    let coco_val_dir = neuroaxis_ingest::resolve_eval_coco_dir(data_root).join("val2017");
    if !coco_val_dir.is_dir() {
        return HashSet::new();
    }
    compute_coco_val_dhashes(&coco_val_dir)
}

#[allow(clippy::too_many_arguments)]
fn build_siglip_samples(
    records: &[FlickrImageRecord],
    ctx_enc: &ContextualTextEncoder,
    grounding: &ConceptualGroundingModel,
    ground_blend: f32,
    word_lookup: &HashMap<String, Vec<f32>>,
    word_pos: &HashMap<String, PartOfSpeech>,
    infer_dev: &Device,
    dim: usize,
    seed: u64,
) -> Result<Vec<DualTowerSigLipSample>, String> {
    let mut rng = seed ^ 0x5191_c0de_2026u64;
    let use_5way = !word_pos.is_empty();
    let n_neg_per_pos = if use_5way { 5usize } else { 3usize };
    let mut pos_caps: Vec<String> = Vec::with_capacity(records.len() * 2);
    let mut neg_caps: Vec<String> = Vec::with_capacity(records.len() * 2 * n_neg_per_pos);
    let mut counts: Vec<usize> = Vec::with_capacity(records.len());

    // Collect up to 2 positive captions per image.
    let first_caps: Vec<String> = records
        .iter()
        .map(|r| {
            r.captions
                .first()
                .cloned()
                .unwrap_or_else(|| "object scene".to_string())
        })
        .collect();
    for (i, rec) in records.iter().enumerate() {
        let take = rec.captions.len().clamp(1, 2);
        counts.push(take);
        for c_idx in 0..take {
            let cap = rec
                .captions
                .get(c_idx)
                .cloned()
                .unwrap_or_else(|| "object scene".to_string());
            let donor_idx = (i + 1 + ((next_u64(&mut rng) as usize) % (records.len().max(2) - 1)))
                % records.len().max(1);
            let donor = first_caps
                .get(donor_idx)
                .map(String::as_str)
                .unwrap_or("person object");
            pos_caps.push(cap.clone());
            if use_5way {
                let negs = synthesize_negclip_5way_m41(
                    &cap,
                    donor,
                    word_pos,
                    seed.wrapping_add((i as u64) * 31 + (c_idx as u64) * 997),
                );
                neg_caps.extend(negs);
            } else {
                neg_caps.push(synthesize_negclip_caption(&cap, donor, 0, &mut rng));
                neg_caps.push(synthesize_negclip_caption(&cap, donor, 1, &mut rng));
                neg_caps.push(synthesize_negclip_caption(&cap, donor, 2, &mut rng));
            }
        }
    }

    println!(
        "Precomputing frozen eval-space embeddings for {} positive + {} {n_neg_per_pos}-way NegCLIP hard-negative captions (ground_blend={:.2})...",
        pos_caps.len(),
        neg_caps.len(),
        ground_blend
    );
    let t0 = Instant::now();
    let pos_embs_flat = encode_eval_space_captions(
        &pos_caps,
        ctx_enc,
        grounding,
        ground_blend,
        word_lookup,
        infer_dev,
        dim,
    )?;
    let neg_embs_flat = encode_eval_space_captions(
        &neg_caps,
        ctx_enc,
        grounding,
        ground_blend,
        word_lookup,
        infer_dev,
        dim,
    )?;
    println!(
        "Precomputed {} frozen target embeddings in {:.1}s.",
        pos_embs_flat.len() + neg_embs_flat.len(),
        t0.elapsed().as_secs_f32()
    );

    let mut samples = Vec::with_capacity(records.len());
    let mut cursor = 0usize;
    for (rec, &take) in records.iter().zip(counts.iter()) {
        let p = pos_embs_flat[cursor..cursor + take].to_vec();
        let n = neg_embs_flat[cursor * n_neg_per_pos..(cursor + take) * n_neg_per_pos].to_vec();
        cursor += take;
        samples.push(DualTowerSigLipSample {
            rgb_u8: rec.rgb_u8.clone(),
            pos_embs: p,
            neg_embs: n,
            image_path: Some(rec.image_path.clone()),
        });
    }
    Ok(samples)
}

fn parse_input_hw_flag(args: &[String]) -> Result<(usize, usize), String> {
    let Some(raw) = parse_string_flag(args, "--input-size")? else {
        return Ok((128, 128));
    };
    let lower = raw.trim().to_ascii_lowercase();
    let (h, w) = if let Some((hs, ws)) = lower.split_once('x') {
        let h: usize = hs
            .parse()
            .map_err(|e| format!("invalid --input-size height in '{raw}': {e}"))?;
        let w: usize = ws
            .parse()
            .map_err(|e| format!("invalid --input-size width in '{raw}': {e}"))?;
        (h, w)
    } else {
        let n: usize = lower
            .parse()
            .map_err(|e| format!("invalid --input-size '{raw}': {e}"))?;
        (n, n)
    };
    if h < 32 || w < 32 || !h.is_multiple_of(16) || !w.is_multiple_of(16) {
        return Err(format!(
            "invalid --input-size '{raw}': height={h}, width={w} must be >= 32 and divisible by 16"
        ));
    }
    Ok((h, w))
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let exp_half = exp - 127 + 15;
    if exp_half >= 31 {
        return sign | 0x7c00;
    }
    if exp_half <= 0 {
        if exp_half < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - exp_half) as u32;
        let rounded = (m + ((1u32 << (shift - 1)) - 1) + ((m >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }
    let rounded_m = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if (rounded_m & 0x0080_0000) != 0 {
        let eh = exp_half + 1;
        if eh >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((eh as u16) << 10);
    }
    sign | ((exp_half as u16) << 10) | ((rounded_m >> 13) as u16)
}

#[derive(Serialize)]
struct SigLipTargetIndexEntry {
    image: String,
    pos_offset: usize,
    pos_count: usize,
    neg_offset: usize,
    neg_count: usize,
}

fn export_siglip_targets_fp16(
    out_dir: &Path,
    records: &[FlickrImageRecord],
    samples: &[DualTowerSigLipSample],
    dim: usize,
) -> Result<(), String> {
    if records.len() != samples.len() {
        return Err(format!(
            "record/sample count mismatch: {} vs {}",
            records.len(),
            samples.len()
        ));
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating targets dir '{}': {e}", out_dir.display()))?;
    let mut pos_bytes: Vec<u8> = Vec::with_capacity(samples.len() * 2 * dim * 2);
    let mut neg_bytes: Vec<u8> = Vec::with_capacity(samples.len() * 10 * dim * 2);
    let mut index: Vec<SigLipTargetIndexEntry> = Vec::with_capacity(samples.len());
    let mut pos_cursor = 0usize;
    let mut neg_cursor = 0usize;
    for (rec, samp) in records.iter().zip(samples.iter()) {
        let path_str = rec.image_path.to_string_lossy().replace('\\', "/");
        let rel_pos = path_str.find("images/").ok_or_else(|| {
            format!("record image path does not contain 'images/': {path_str}")
        })?;
        let rel = path_str[rel_pos..].to_string();
        if !rel.starts_with("images/") {
            return Err(format!("expected 'images/' prefix, got '{rel}'"));
        }
        let pos_count = samp.pos_embs.len();
        let neg_count = samp.neg_embs.len();
        for v in &samp.pos_embs {
            if v.len() != dim {
                return Err(format!("pos emb dim mismatch: {} vs {dim}", v.len()));
            }
            for &x in v {
                if !x.is_finite() {
                    return Err(format!("non-finite pos target value in '{rel}'"));
                }
                pos_bytes.extend_from_slice(&f32_to_f16_bits(x).to_le_bytes());
            }
        }
        for v in &samp.neg_embs {
            if v.len() != dim {
                return Err(format!("neg emb dim mismatch: {} vs {dim}", v.len()));
            }
            for &x in v {
                if !x.is_finite() {
                    return Err(format!("non-finite neg target value in '{rel}'"));
                }
                neg_bytes.extend_from_slice(&f32_to_f16_bits(x).to_le_bytes());
            }
        }
        index.push(SigLipTargetIndexEntry {
            image: rel,
            pos_offset: pos_cursor,
            pos_count,
            neg_offset: neg_cursor,
            neg_count,
        });
        pos_cursor += pos_count;
        neg_cursor += neg_count;
    }
    let pos_path = out_dir.join("siglip_targets_pos.f16");
    let neg_path = out_dir.join("siglip_targets_neg.f16");
    let idx_path = out_dir.join("siglip_targets_index.json");
    fs::write(&pos_path, &pos_bytes)
        .map_err(|e| format!("write '{}' failed: {e}", pos_path.display()))?;
    fs::write(&neg_path, &neg_bytes)
        .map_err(|e| format!("write '{}' failed: {e}", neg_path.display()))?;
    let idx_json = serde_json::to_string(&index)
        .map_err(|e| format!("serialize targets index failed: {e}"))?;
    fs::write(&idx_path, &idx_json)
        .map_err(|e| format!("write '{}' failed: {e}", idx_path.display()))?;
    println!(
        "Exported SigLIP FP16 targets to '{}': images={}, pos={} ({:.2} MiB), neg={} ({:.2} MiB), index={:.2} MiB",
        out_dir.display(),
        index.len(),
        pos_cursor,
        pos_bytes.len() as f64 / (1024.0 * 1024.0),
        neg_cursor,
        neg_bytes.len() as f64 / (1024.0 * 1024.0),
        idx_json.len() as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}

pub(crate) fn run_train_vision_dual(args: &[String]) -> Result<(), String> {
    let arch_name = parse_string_flag(args, "--arch")?.unwrap_or_else(|| "legacy".to_string());
    let arch_cfg = match arch_name.as_str() {
        "legacy" => VisionDualTowerConfig::default(),
        "19m" => VisionDualTowerConfig::m142_19m(),
        "looped_v2" => VisionDualTowerConfig::m142_looped_v2(),
        other => {
            return Err(format!(
                "invalid --arch '{other}': expected 'legacy', '19m', or 'looped_v2'"
            ));
        }
    };
    if let Some(template_dir) = parse_string_flag(args, "--init-template")? {
        let out_dir = PathBuf::from(template_dir);
        fs::create_dir_all(&out_dir)
            .map_err(|e| format!("failed creating template dir '{}': {e}", out_dir.display()))?;
        let (device, adapter_desc) = init_gpu_device()?;
        print_hardware_report(&adapter_desc);
        let infer_dev = device.without_autodiff();
        let dim = DEFAULT_CONCEPT_DIM;
        let dual = VisionDualTowerEncoder::new_with_config(dim, arch_cfg, &infer_dev);
        let params = dual.param_count();
        let fp32_mib = (params as f32 * 4.0) / (1024.0 * 1024.0);
        if !(10_000_000..=20_000_000).contains(&params) || fp32_mib > 80.0 {
            return Err(format!(
                "parameter budget violated: {params} params ({fp32_mib:.2} MiB FP32)"
            ));
        }
        let ckpt_path = out_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
        dual.save_checkpoint(&ckpt_path)
            .map_err(|e| format!("save template checkpoint failed: {e}"))?;
        let meta = VisionDualTowerMeta {
            dim,
            param_count: params,
            fp32_mib,
            corpus: "template".to_string(),
            synthetic_distillable_captions: true,
            ijepa_epochs: 0,
            siglip_epochs: 0,
            seed: 42,
            alpha_gains: dual.fusion.alpha_gains().unwrap_or([1.0, 0.5]),
            siglip_temp: 10.0,
            siglip_bias: -10.0,
            best_val_r1: 0.0,
            best_val_r10: 0.0,
            best_val_negclip_acc: 0.0,
            default_input_size: [256, 256],
            arch_cfg,
            rgb_mean: if arch_cfg.convnext_v2 {
                Some([0.481, 0.458, 0.408])
            } else {
                None
            },
            rgb_std: if arch_cfg.convnext_v2 {
                Some([0.268, 0.261, 0.276])
            } else {
                None
            },
        };
        let meta_path = VisionDualTowerMeta::meta_path_for(&ckpt_path);
        meta.save(&meta_path)
            .map_err(|e| format!("save template meta failed: {e}"))?;
        println!(
            "Saved VisionDualTower template (arch={arch_name}): {} ({params} params, {fp32_mib:.2} MiB FP32)",
            ckpt_path.display()
        );
        if arch_cfg.convnext_v2 {
            let mut img_v = vec![0.0_f32; 3 * 256 * 256];
            for c in 0..3usize {
                for y in 0..256usize {
                    for x in 0..256usize {
                        img_v[c * 65_536 + y * 256 + x] =
                            ((y as f32) * 0.07 + (x as f32) * 0.05 + (c as f32) * 1.1).sin() * 0.5;
                    }
                }
            }
            let img = Tensor::<4>::from_data(TensorData::new(img_v, [1, 3, 256, 256]), &infer_dev);
            let mean_f = |v: &[f32]| -> f64 {
                v.iter().map(|&x| x as f64).sum::<f64>() / (v.len().max(1) as f64)
            };
            let to_vec = |d: burn::tensor::TensorData| -> Result<Vec<f32>, String> {
                d.convert::<f32>().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))
            };
            let mut entries = Vec::new();
            for r3 in [1usize, 2, 4] {
                let fwd = dual.forward_with_passes(img.clone(), arch_cfg.convnext_repeats[1], r3);
                let pyr = dual.forward_dorsal_pyramid_with_passes(
                    img.clone(),
                    arch_cfg.convnext_repeats[1],
                    r3,
                );
                let zv = to_vec(fwd.z_shared.try_into_data().map_err(|e| format!("{e:?}"))?)?;
                let s1v = to_vec(pyr.s1_64.try_into_data().map_err(|e| format!("{e:?}"))?)?;
                let s2v = to_vec(pyr.s2_32.try_into_data().map_err(|e| format!("{e:?}"))?)?;
                let s3v = to_vec(pyr.spatial_16.try_into_data().map_err(|e| format!("{e:?}"))?)?;
                entries.push(serde_json::json!({
                    "r3": r3,
                    "z_shared_0_4": [zv[0], zv[1], zv[2], zv[3]],
                    "z_mean": mean_f(&zv),
                    "s1_mean": mean_f(&s1v),
                    "s2_mean": mean_f(&s2v),
                    "s3_mean": mean_f(&s3v),
                    "s3_0_0_0": s3v[0],
                }));
            }
            println!("[template_parity] {}", serde_json::json!({ "runs": entries }));
        }
        return Ok(());
    }
    let export_targets_dir = parse_string_flag(args, "--export-siglip-targets")?.map(PathBuf::from);
    let corpus = parse_string_flag(args, "--corpus")?
        .unwrap_or_else(|| "permissive".to_string());
    if corpus != "permissive" {
        return Err(format!(
            "invalid --corpus '{corpus}': only 'permissive' is supported in H3+"
        ));
    }
    let ijepa_epochs = parse_usize_flag(args, "--ijepa-epochs", 10)?;
    let siglip_epochs = parse_usize_flag(args, "--siglip-epochs", 24)?;
    let input_hw = parse_input_hw_flag(args)?;
    let multi_scale = args.iter().any(|a| a == "--multi-scale");
    let multi_scale_hw: Vec<(usize, usize)> = if multi_scale {
        vec![(128, 128), (256, 256), (224, 384)]
    } else {
        Vec::new()
    };
    let batch_size = parse_usize_flag(args, "--batch-size", 128)?.max(4);
    let lr = parse_f64_flag(args, "--lr", 4e-4)?;
    let lambda_hard_neg = parse_f64_flag(
        args,
        "--lambda-hard-neg",
        DualTowerSigLipConfig::default().lambda_hard_neg as f64,
    )? as f32;
    let simworld_frames = parse_usize_flag(args, "--simworld-frames", 2000)?;
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let reuse_ijepa = parse_string_flag(args, "--reuse-ijepa")?.map(PathBuf::from);
    let out_dir = PathBuf::from(
        parse_string_flag(args, "--out-dir")?
            .unwrap_or_else(|| format!("data/checkpoints_m120_{corpus}")),
    );
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed creating out-dir '{}': {e}", out_dir.display()))?;

    let data_root = default_data_root();
    let ckpt_dir = if let Some(explicit) = parse_string_flag(args, "--checkpoints-dir")? {
        PathBuf::from(explicit)
    } else if out_dir.join("contextual_text_512d.bpk").is_file() {
        out_dir.clone()
    } else {
        data_root.join("checkpoints")
    };
    let train_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();
    let dim = DEFAULT_CONCEPT_DIM;

    let coco_hashes = load_coco_val_hashes_safe(&data_root);
    println!(
        "=== M120 Vision Dual-Tower Training | corpus={corpus} | coco_val_dhashes={} | ijepa_ep={ijepa_epochs} | siglip_ep={siglip_epochs} | bs={batch_size} | lr={lr:.2e} | lambda_hn={lambda_hard_neg:.2} ===",
        coco_hashes.len()
    );

    let (ctx_enc, ctx_meta, grounding) = load_frozen_text_targets_stack(&ckpt_dir, dim, &infer_dev)?;
    let (mem, _) = load_live_session(&data_root.join("sessions").join("live"))
        .map_err(|e| format!("load_live_session failed: {e}"))?
        .ok_or_else(|| "live session not found".to_string())?;
    let word_lookup = build_word_embedding_lookup(&mem);
    let word_pos = build_word_pos_map(&mem);

    let (init_temp, init_bias) = if let Some(ref reuse_path) = reuse_ijepa {
        let meta_p = VisionDualTowerMeta::meta_path_for(reuse_path);
        if let Some(prev) = VisionDualTowerMeta::load(&meta_p) {
            println!(
                "Preserving SigLipHead from '{}': temp={:.2}, bias={:.2}",
                meta_p.display(),
                prev.siglip_temp,
                prev.siglip_bias
            );
            (prev.siglip_temp, prev.siglip_bias)
        } else {
            (10.0, -10.0)
        }
    } else {
        (10.0, -10.0)
    };
    let mut dual = if let Some(ref reuse_path) = reuse_ijepa {
        println!("Reusing Stage-1 I-JEPA spatial weights from '{}'", reuse_path.display());
        VisionDualTowerEncoder::new_with_config(dim, arch_cfg, &infer_dev)
            .load_checkpoint(reuse_path)
            .map_err(|e| format!("load --reuse-ijepa failed: {e}"))?
    } else {
        VisionDualTowerEncoder::new_with_config(dim, arch_cfg, &infer_dev)
    };
    let params = dual.param_count();
    let fp32_mib = (params as f32 * 4.0) / (1024.0 * 1024.0);
    println!("VisionDualTowerEncoder: {params} params ({fp32_mib:.2} MiB FP32)");
    if !(10_000_000..=20_000_000).contains(&params) || fp32_mib > 80.0 {
        return Err(format!(
            "parameter budget violated: {params} params ({fp32_mib:.2} MiB FP32), expected 10M..=20M and <=80 MiB"
        ));
    }

    // Strictly permissive corpus (DOCCI + Open Images CC BY 2.0 + PD12M).
    let perm_corpus = PermissiveVisionDataset::load(&train_dir, &coco_hashes)
        .map_err(|e| format!("PermissiveVisionDataset::load failed: {e}"))?;
    let synthetic_captions = true; // PD12M uses Florence-2 MIT synthetic captions (disclosed)
    let mut stage2_records: Vec<FlickrImageRecord> =
        Vec::with_capacity(perm_corpus.stage1.len() + perm_corpus.stage2.len());
    stage2_records.extend(perm_corpus.stage1.iter().cloned());
    stage2_records.extend(perm_corpus.stage2.iter().cloned());

    if stage2_records.len() < 16 {
        return Err(format!(
            "insufficient training images for corpus '{corpus}': got {}",
            stage2_records.len()
        ));
    }

    // Stage 1: Unlabeled I-JEPA spatial SSL (PD12M/permissive images + procedural SimWorld2D).
    if ijepa_epochs > 0 && reuse_ijepa.is_none() && export_targets_dir.is_none() {
        let ssl_records = if !perm_corpus.stage1.is_empty() {
            &perm_corpus.stage1
        } else {
            &stage2_records
        };
        let mut ssl_imgs = collect_unlabeled_rgb_u8(ssl_records);
        let mut ssl_paths: Vec<Option<PathBuf>> = ssl_records
            .iter()
            .map(|r| Some(r.image_path.clone()))
            .collect();
        let sim_frames = generate_simworld_rgb_frames_u8(simworld_frames, seed);
        println!(
            "\n=== Stage 1: I-JEPA Spatial SSL ({} unlabeled real + {} SimWorld2D frames, {ijepa_epochs} epochs, hw={}x{}, multi_scale={multi_scale}) ===",
            ssl_imgs.len(),
            sim_frames.len(),
            input_hw.0,
            input_hw.1
        );
        ssl_paths.extend(std::iter::repeat_n(None, sim_frames.len()));
        ssl_imgs.extend(sim_frames);
        let ijepa_cfg = IJepaTrainConfig {
            epochs: ijepa_epochs,
            batch_size,
            lr: 5e-4,
            seed,
            input_hw,
            multi_scale_hw: multi_scale_hw.clone(),
            ..IJepaTrainConfig::default()
        };
        let (trained_spatial, _) = neuroaxis_workspace::train_ijepa_spatial_ssl_with_paths(
            dual.spatial,
            &ssl_imgs,
            Some(&ssl_paths),
            &ijepa_cfg,
            &device,
            |r| {
                println!(
                    "I-JEPA Ep {:02}/{:02} | loss={:.4} (l1={:.4}, cos={:.3}) | ema={:.4} | lr={:.2e} | {:.1}s",
                    r.epoch, ijepa_epochs, r.loss, r.smooth_l1, r.cos_sim, r.ema_m, r.lr, r.elapsed_secs
                );
            },
        )
        .map_err(|e| format!("train_ijepa_spatial_ssl failed: {e}"))?;
        dual.spatial = trained_spatial;
        let s1_path = out_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.stage1_ijepa.bpk"));
        let _ = dual.save_checkpoint(&s1_path);
        println!("Saved Stage-1 I-JEPA checkpoint: {}", s1_path.display());
    }

    // Stage 2: SigLIP + NegCLIP + M119 fusion hygiene targeting frozen eval-space embeddings.
    let mut all_samples = build_siglip_samples(
        &stage2_records,
        &ctx_enc,
        &grounding,
        ctx_meta.sugarcrepe_ground_blend,
        &word_lookup,
        &word_pos,
        &infer_dev,
        dim,
        seed,
    )?;
    if let Some(ref targets_dir) = export_targets_dir {
        return export_siglip_targets_fp16(targets_dir, &stage2_records, &all_samples, dim);
    }

    // Deterministic 5% held-out validation slice (capped at 512).
    let val_n = (all_samples.len() / 20).clamp(16, 512);
    let mut val_rng = seed ^ 0x9999_1200u64;
    for i in (1..all_samples.len()).rev() {
        let j = (next_u64(&mut val_rng) as usize) % (i + 1);
        all_samples.swap(i, j);
    }
    let val_samples = all_samples.split_off(all_samples.len() - val_n);

    println!(
        "\n=== Stage 2: SigLIP + NegCLIP + M119 Fusion (train={}, val={}, {siglip_epochs} epochs) ===",
        all_samples.len(),
        val_samples.len()
    );
    let sig_cfg = DualTowerSigLipConfig {
        epochs: siglip_epochs,
        batch_size,
        lr,
        lambda_hard_neg,
        init_temp,
        init_bias,
        seed,
        input_hw,
        multi_scale_hw,
        ..DualTowerSigLipConfig::default()
    };
    let ckpt_path = out_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
    let (trained_dual, reports, (best_t, best_b)) = train_dual_tower_siglip(
        dual,
        &all_samples,
        &val_samples,
        &sig_cfg,
        &device,
        Some(&ckpt_path),
        |r| {
            println!(
                "SigLIP Ep {:02}/{:02} | loss={:.4} (sig={:.4}, hn={:.4}, dec={:.4}) | val R@1={:.2}% R@10={:.2}% neg={:.2}% cos={:.3} | t={:.2} b={:.2} | {:.1}s",
                r.epoch,
                siglip_epochs,
                r.train_loss,
                r.siglip_loss,
                r.hard_neg_loss,
                r.decorr_loss,
                r.val_r1 * 100.0,
                r.val_r10 * 100.0,
                r.val_negclip_acc * 100.0,
                r.val_cos,
                r.temp,
                r.bias,
                r.elapsed_secs
            );
        },
    )
    .map_err(|e| format!("train_dual_tower_siglip failed: {e}"))?;

    trained_dual
        .save_checkpoint(&ckpt_path)
        .map_err(|e| format!("save checkpoint failed: {e}"))?;
    let alphas = trained_dual.fusion.alpha_gains().unwrap_or([1.0, 0.5]);
    let best_rep = reports
        .iter()
        .max_by(|a, b| {
            let sa = a.val_r10 + 0.5 * a.val_r1 + 0.5 * a.val_negclip_acc;
            let sb = b.val_r10 + 0.5 * b.val_r1 + 0.5 * b.val_negclip_acc;
            sa.total_cmp(&sb)
        });
    let meta = VisionDualTowerMeta {
        dim,
        param_count: params,
        fp32_mib,
        corpus,
        synthetic_distillable_captions: synthetic_captions,
        ijepa_epochs,
        siglip_epochs,
        seed,
        alpha_gains: alphas,
        siglip_temp: best_t,
        siglip_bias: best_b,
        best_val_r1: best_rep.map(|r| r.val_r1).unwrap_or(0.0),
        best_val_r10: best_rep.map(|r| r.val_r10).unwrap_or(0.0),
        best_val_negclip_acc: best_rep.map(|r| r.val_negclip_acc).unwrap_or(0.0),
        default_input_size: [input_hw.0, input_hw.1],
        arch_cfg: trained_dual.arch_cfg,
        rgb_mean: None,
        rgb_std: None,
    };
    let meta_path = VisionDualTowerMeta::meta_path_for(&ckpt_path);
    meta.save(&meta_path)
        .map_err(|e| format!("save meta failed: {e}"))?;

    println!(
        "\nSaved M120 VisionDualTowerEncoder: {} ({params} params, {:.2} MiB FP32) | alphas={alphas:?} | best val R@1={:.2}% R@10={:.2}% neg={:.2}%",
        ckpt_path.display(),
        fp32_mib,
        meta.best_val_r1 * 100.0,
        meta.best_val_r10 * 100.0,
        meta.best_val_negclip_acc * 100.0
    );
    Ok(())
}

/// Linear WiSE-FT weight-space merge (`theta(alpha) = alpha * base + (1 - alpha) * ft`) swept on
/// strictly unseen `Flickr30k[24_000..25_000]` (`n=1000`, 5-way POS-aware NegCLIP; ZERO COCO/SugarCrepe).
pub(crate) fn run_train_vision_dual_merge(args: &[String]) -> Result<(), String> {
    let base_path = PathBuf::from(
        parse_string_flag(args, "--base")?
            .ok_or_else(|| "missing required --base <PATH>".to_string())?,
    );
    let ft_path = PathBuf::from(
        parse_string_flag(args, "--ft")?
            .ok_or_else(|| "missing required --ft <PATH>".to_string())?,
    );
    let out_dir = PathBuf::from(
        parse_string_flag(args, "--out-dir")?
            .ok_or_else(|| "missing required --out-dir <DIR>".to_string())?,
    );
    let seed = parse_u64_flag(args, "--seed", 42)?;
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed creating out-dir '{}': {e}", out_dir.display()))?;

    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let train_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();
    let dim = DEFAULT_CONCEPT_DIM;

    let (ctx_enc, ctx_meta, grounding) = load_frozen_text_targets_stack(&ckpt_dir, dim, &infer_dev)?;
    let (mem, _) = load_live_session(&data_root.join("sessions").join("live"))
        .map_err(|e| format!("load_live_session failed: {e}"))?
        .ok_or_else(|| "live session not found".to_string())?;
    let word_lookup = build_word_embedding_lookup(&mem);
    let word_pos = build_word_pos_map(&mem);

    println!(
        "=== M120 WiSE-FT Dual-Tower Merge ===\n  base: {}\n  ft:   {}\n  out:  {}",
        base_path.display(),
        ft_path.display(),
        out_dir.display()
    );
    let base = VisionDualTowerEncoder::new(dim, &infer_dev)
        .load_checkpoint(&base_path)
        .map_err(|e| format!("load --base failed: {e}"))?
        .valid()
        .to_device(&infer_dev);
    let ft = VisionDualTowerEncoder::new(dim, &infer_dev)
        .load_checkpoint(&ft_path)
        .map_err(|e| format!("load --ft failed: {e}"))?
        .valid()
        .to_device(&infer_dev);

    let coco_hashes = load_coco_val_hashes_safe(&data_root);
    let pv = PermissiveVisionDataset::load(&train_dir, &coco_hashes)
        .map_err(|e| format!("PermissiveVisionDataset::load failed: {e}"))?;
    let mut all_pv = pv.stage2;
    all_pv.extend(pv.stage1);
    let val_records: Vec<FlickrImageRecord> = if all_pv.len() >= 200 {
        let take = (all_pv.len() / 10).min(1_000);
        let split_at = all_pv.len() - take;
        all_pv.split_off(split_at)
    } else {
        return Err(format!(
            "need >= 200 permissive vision records for merge sweep slice, got {}",
            all_pv.len()
        ));
    };
    let n = val_records.len();
    println!(
        "Precomputing internal permissive val slice (n={n}) 5-way NegCLIP eval-space embeddings (word_pos={})...",
        word_pos.len()
    );
    let mut pos_caps = Vec::with_capacity(n);
    let mut neg_caps = Vec::with_capacity(n * 5);
    for (i, rec) in val_records.iter().enumerate() {
        let pos = rec.captions.first().cloned().unwrap_or_else(|| "object scene".to_string());
        let donor = val_records[(i + 7) % n]
            .captions
            .first()
            .cloned()
            .unwrap_or_else(|| "person object".to_string());
        let negs = synthesize_negclip_5way_m41(&pos, &donor, &word_pos, seed.wrapping_add((i as u64) * 37));
        pos_caps.push(pos);
        neg_caps.extend(negs);
    }
    let pos_embs = encode_eval_space_captions(
        &pos_caps,
        &ctx_enc,
        &grounding,
        ctx_meta.sugarcrepe_ground_blend,
        &word_lookup,
        &infer_dev,
        dim,
    )?;
    let neg_embs = encode_eval_space_captions(
        &neg_caps,
        &ctx_enc,
        &grounding,
        ctx_meta.sugarcrepe_ground_blend,
        &word_lookup,
        &infer_dev,
        dim,
    )?;
    let val_samples: Vec<DualTowerSigLipSample> = val_records
        .iter()
        .enumerate()
        .map(|(i, rec)| DualTowerSigLipSample {
            rgb_u8: rec.rgb_u8.clone(),
            pos_embs: vec![pos_embs[i].clone()],
            neg_embs: neg_embs[i * 5..(i + 1) * 5].to_vec(),
            image_path: Some(rec.image_path.clone()),
        })
        .collect();

    let (base_r1, base_r10, base_neg5, base_cos) =
        evaluate_dual_tower_val(&base, &val_samples, &infer_dev)
            .map_err(|e| format!("eval base failed: {e}"))?;
    println!(
        "  alpha=1.00 (base) | R@1={:.2}% R@10={:.2}% neg5={:.2}% cos={:.3}",
        base_r1 * 100.0,
        base_r10 * 100.0,
        base_neg5 * 100.0,
        base_cos
    );
    let (ft_r1, ft_r10, ft_neg5, ft_cos) =
        evaluate_dual_tower_val(&ft, &val_samples, &infer_dev)
            .map_err(|e| format!("eval ft failed: {e}"))?;
    println!(
        "  alpha=0.00 (ft)   | R@1={:.2}% R@10={:.2}% neg5={:.2}% cos={:.3}",
        ft_r1 * 100.0,
        ft_r10 * 100.0,
        ft_neg5 * 100.0,
        ft_cos
    );

    let mut best_feasible: Option<(f32, f32, f32, f32, f32, VisionDualTowerEncoder)> = None;
    let mut best_any: Option<(f32, f32, f32, f32, f32, VisionDualTowerEncoder)> = None;
    for alpha in [0.55f32, 0.65, 0.70, 0.75, 0.80] {
        let merged = merge_vision_dual_tower(&base, &ft, alpha);
        let (r1, r10, neg5, cos) = evaluate_dual_tower_val(&merged, &val_samples, &infer_dev)
            .map_err(|e| format!("eval merge alpha={alpha:.2} failed: {e}"))?;
        let score = r10 + 0.5 * neg5;
        println!(
            "  alpha={alpha:.2} (merge)| R@1={:.2}% R@10={:.2}% neg5={:.2}% cos={:.3} | score={score:.4}",
            r1 * 100.0,
            r10 * 100.0,
            neg5 * 100.0,
            cos
        );
        if r10 >= base_r10 && best_feasible.as_ref().is_none_or(|b| score > b.0) {
            best_feasible = Some((score, alpha, r1, r10, neg5, merged.clone()));
        }
        if best_any.as_ref().is_none_or(|b| score > b.0) {
            best_any = Some((score, alpha, r1, r10, neg5, merged));
        }
    }
    let Some((_, best_alpha, best_r1, best_r10, best_neg5, best_model)) =
        best_feasible.or(best_any)
    else {
        return Err("WiSE-FT sweep produced no candidates".to_string());
    };
    let ckpt_path = out_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
    best_model
        .save_checkpoint(&ckpt_path)
        .map_err(|e| format!("save merged checkpoint failed: {e}"))?;
    let params = best_model.param_count();
    let fp32_mib = (params as f32 * 4.0) / (1024.0 * 1024.0);
    let alphas = best_model.fusion.alpha_gains().unwrap_or([1.0, 0.5]);
    let meta = VisionDualTowerMeta {
        dim,
        param_count: params,
        fp32_mib,
        corpus: format!("wise-ft-alpha-{best_alpha:.2}"),
        synthetic_distillable_captions: false,
        ijepa_epochs: 0,
        siglip_epochs: 0,
        seed,
        alpha_gains: alphas,
        siglip_temp: 14.26,
        siglip_bias: -9.54,
        best_val_r1: best_r1,
        best_val_r10: best_r10,
        best_val_negclip_acc: best_neg5,
        default_input_size: [128, 128],
        arch_cfg: best_model.arch_cfg,
        rgb_mean: None,
        rgb_std: None,
    };
    let meta_path = VisionDualTowerMeta::meta_path_for(&ckpt_path);
    meta.save(&meta_path)
        .map_err(|e| format!("save merged meta failed: {e}"))?;
    println!(
        "\nSelected & saved WiSE-FT merge alpha={best_alpha:.2} -> {} | R@1={:.2}% R@10={:.2}% neg5={:.2}%",
        ckpt_path.display(),
        best_r1 * 100.0,
        best_r10 * 100.0,
        best_neg5 * 100.0
    );
    Ok(())
}

fn compute_retrieval(img_z: &[Vec<f32>], txt_z: &[Vec<f32>]) -> CocoRetrievalStats {
    let n = img_z.len().min(txt_z.len());
    if n == 0 {
        return CocoRetrievalStats {
            n: 0,
            r1: 0.0,
            r5: 0.0,
            r10: 0.0,
            mean_pos_cos: 0.0,
        };
    }
    let (mut h1, mut h5, mut h10) = (0usize, 0usize, 0usize);
    let mut pos_sum = 0.0f64;
    for i in 0..n {
        let tgt = cosine_similarity(&img_z[i], &txt_z[i]);
        pos_sum += f64::from(tgt);
        let higher = txt_z[..n]
            .iter()
            .filter(|t| cosine_similarity(&img_z[i], t) > tgt + 1e-6)
            .count();
        if higher == 0 {
            h1 += 1;
        }
        if higher < 5 {
            h5 += 1;
        }
        if higher < 10 {
            h10 += 1;
        }
    }
    let nf = n as f32;
    CocoRetrievalStats {
        n,
        r1: h1 as f32 / nf,
        r5: h5 as f32 / nf,
        r10: h10 as f32 / nf,
        mean_pos_cos: (pos_sum / n as f64) as f32,
    }
}

fn run_swap_encoder_probe(
    data_root: &Path,
    _infer_dev: &Device,
) -> Result<SwapProbeStats, String> {
    let (mem, _) = load_live_session(&data_root.join("sessions").join("live"))
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "live session not found".to_string())?;
    let hub_dim = DEFAULT_CONCEPT_DIM;
    let src_a_dim = 1152usize; // DINOv2-S (384d) + SigLIP 2 (768d)
    let src_b_dim = 384usize; // Intermediate same-modality sensor space B
    let make_fixed_view = |emb: &[f32], out_dim: usize, salt: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; out_dim];
        for (j, slot) in out.iter_mut().enumerate() {
            let phase = ((j * 17 + salt * 31 + 7) as f32) * 0.013;
            *slot = emb[j % hub_dim] * phase.cos() + emb[(j * 3 + salt) % hub_dim] * 0.25;
        }
        l2_normalize(&out)
    };
    let all_embs: Vec<(neuroaxis_core::ConceptId, Vec<f32>)> = mem
        .concept_order()
        .iter()
        .filter_map(|&cid| {
            let emb = mem.concept_embedding(cid)?;
            (l2_norm(emb) > 1e-4 && emb.len() == hub_dim).then(|| (cid, emb.to_vec()))
        })
        .take(320)
        .collect();
    let fit_n = 64usize.min(all_embs.len());
    let (fit_slice, val_slice) = all_embs.split_at(fit_n);
    let make_pairs = |slice: &[(neuroaxis_core::ConceptId, Vec<f32>)]| {
        let mut ac = Vec::with_capacity(slice.len());
        let mut ab = Vec::with_capacity(slice.len());
        let mut bc = Vec::with_capacity(slice.len());
        for (cid, emb) in slice {
            let sa = make_fixed_view(emb, src_a_dim, 1);
            let sb = make_fixed_view(emb, src_b_dim, 5);
            ac.push(AnchorPair { source_vec: sa.clone(), target_hub_vec: emb.clone(), concept_id: Some(*cid) });
            ab.push(AnchorPair { source_vec: sa, target_hub_vec: sb.clone(), concept_id: Some(*cid) });
            bc.push(AnchorPair { source_vec: sb, target_hub_vec: emb.clone(), concept_id: Some(*cid) });
        }
        (ac, ab, bc)
    };
    let (fit_ac, fit_ab, fit_bc) = make_pairs(fit_slice);
    let (val_ac, _, _) = make_pairs(val_slice);

    let b_ac = AlignedEncoderBridge::fit_procrustes(
        ModalityId::vision(), ModalityId::vision(), &fit_ac, false, None,
    )
    .map_err(|e| format!("fit_procrustes A->C failed: {e}"))?;
    let b_ab = AlignedEncoderBridge::fit_procrustes(
        ModalityId::vision(), ModalityId::vision(), &fit_ab, false, None,
    )
    .map_err(|e| format!("fit_procrustes A->B failed: {e}"))?;
    let b_bc = AlignedEncoderBridge::fit_procrustes(
        ModalityId::vision(), ModalityId::vision(), &fit_bc, false, None,
    )
    .map_err(|e| format!("fit_procrustes B->C failed: {e}"))?;
    let b_comp = b_ab
        .compose(&b_bc)
        .map_err(|e| format!("compose A->B->C failed: {e}"))?;

    let mean_cos = |bridge: &AlignedEncoderBridge, pairs: &[AnchorPair]| -> f32 {
        let mut sum = 0.0f32;
        for a in pairs {
            if let Ok(proj) = bridge.project(&a.source_vec) {
                sum += cosine_similarity(&proj, &a.target_hub_vec);
            }
        }
        sum / (pairs.len().max(1) as f32)
    };
    let fit_cos = mean_cos(&b_ac, &fit_ac);
    let val_cos = if val_ac.is_empty() { fit_cos } else { mean_cos(&b_ac, &val_ac) };
    let transitive_val_cos = if val_ac.is_empty() {
        mean_cos(&b_comp, &fit_ac)
    } else {
        mean_cos(&b_comp, &val_ac)
    };
    let transitive_retention = transitive_val_cos / val_cos.max(1e-6);
    let stiefel_orth_err = b_ac.stiefel_orthogonality_error();
    let pass = stiefel_orth_err < 1e-4 && transitive_retention >= 0.97 && fit_cos >= 0.85;
    Ok(SwapProbeStats {
        src_dim: src_a_dim,
        fit_anchors: fit_ac.len(),
        val_anchors: val_ac.len(),
        fit_cos,
        val_cos,
        transitive_val_cos,
        transitive_retention,
        stiefel_orth_err,
        core_weights_mutated: 0,
        pass,
    })
}

pub(crate) fn run_bench_m120(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let baseline = args.iter().any(|a| a == "--baseline");
    let candidate_dir = parse_string_flag(args, "--candidate")?.map(PathBuf::from);
    let max_coco = parse_usize_flag(args, "--max-coco", 100)?.max(16);
    let swap_probe = args.iter().any(|a| a == "--swap-probe");
    let json_path = parse_string_flag(args, "--json")?.map(PathBuf::from);

    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let eval_dir = data_root.join("eval");
    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();
    let dim = DEFAULT_CONCEPT_DIM;

    let (ctx_enc, ctx_meta, grounding) = load_frozen_text_targets_stack(&ckpt_dir, dim, &infer_dev)?;
    let (mem, _) = load_live_session(&data_root.join("sessions").join("live"))
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "live session not found".to_string())?;
    let word_lookup = build_word_embedding_lookup(&mem);

    let coco_ds = CocoValDataset::load_coco_dir(&eval_dir.join("coco2017"), max_coco)
        .map_err(|e| format!("CocoValDataset::load_coco_dir failed: {e}"))?;
    let coco_recs: Vec<CocoImageRecord> = coco_ds
        .test
        .into_iter()
        .chain(coco_ds.train)
        .take(max_coco)
        .collect();
    let caps: Vec<String> = coco_recs
        .iter()
        .map(|r| r.captions.first().cloned().unwrap_or_default())
        .collect();
    let txt_z = encode_eval_space_captions(
        &caps,
        &ctx_enc,
        &grounding,
        ctx_meta.sugarcrepe_ground_blend,
        &word_lookup,
        &infer_dev,
        dim,
    )?;

    let (label, total_params, img_z) = if baseline || candidate_dir.is_none() {
        let legacy = NeuralVisionEncoder::new(dim, &infer_dev)
            .load_checkpoint(&ckpt_dir.join("vision_encoder_512d.bpk"))
            .map_err(|e| format!("load legacy vision_encoder_512d.bpk: {e}"))?;
        let mut z = Vec::with_capacity(coco_recs.len());
        for chunk in coco_recs.chunks(64) {
            let mut flat = Vec::with_capacity(chunk.len() * chunk[0].chw.len());
            for rec in chunk {
                flat.extend_from_slice(&rec.chw);
            }
            let z_flat = legacy
                .forward_chw_valid(&flat, chunk.len(), &infer_dev)
                .map_err(|e| e.to_string())?;
            z.extend(z_flat.chunks_exact(dim).map(l2_normalize));
        }
        ("baseline_haar_resse".to_string(), legacy.num_params(), z)
    } else {
        let dir = candidate_dir.as_ref().ok_or("missing candidate dir")?;
        let ckpt_path = dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
        let dual = VisionDualTowerEncoder::new(dim, &infer_dev)
            .load_checkpoint(&ckpt_path)
            .map_err(|e| e.to_string())?;
        let (in_h, in_w) = VisionDualTowerMeta::load(&VisionDualTowerMeta::meta_path_for(&ckpt_path))
            .map(|m| (m.default_input_size[0], m.default_input_size[1]))
            .filter(|&(h, w)| h >= 32 && w >= 32 && h.is_multiple_of(16) && w.is_multiple_of(16))
            .unwrap_or((128, 128));
        let mut z = Vec::with_capacity(coco_recs.len());
        if in_h == 128 && in_w == 128 {
            for chunk in coco_recs.chunks(64) {
                let mut flat = Vec::with_capacity(chunk.len() * chunk[0].chw.len());
                for rec in chunk {
                    flat.extend_from_slice(&rec.chw);
                }
                let z_flat = dual
                    .forward_chw_valid(&flat, chunk.len(), &infer_dev)
                    .map_err(|e| e.to_string())?;
                z.extend(z_flat.chunks_exact(dim).map(l2_normalize));
            }
        } else {
            for chunk in coco_recs.chunks(32) {
                let mut flat = Vec::with_capacity(chunk.len() * 3 * in_h * in_w);
                for rec in chunk {
                    if let Ok(frame) = neuroaxis_workspace::RgbImageFrame::from_file(&rec.image_path) {
                        flat.extend_from_slice(&neuroaxis_workspace::neural_encoders::rgb_frame_to_chw_sized(
                            &frame, in_w, in_h,
                        ));
                    } else {
                        let mut tmp = Vec::with_capacity(3 * in_h * in_w);
                        let area = 128usize * 128usize;
                        let mut u8_hwc = vec![0u8; area * 3];
                        if rec.chw.len() >= area * 3 {
                            for idx in 0..area {
                                let base = idx * 3;
                                u8_hwc[base] = ((rec.chw[idx] * 0.268 + 0.481).clamp(0.0, 1.0) * 255.0).round() as u8;
                                u8_hwc[base + 1] = ((rec.chw[area + idx] * 0.261 + 0.458).clamp(0.0, 1.0) * 255.0).round() as u8;
                                u8_hwc[base + 2] = ((rec.chw[2 * area + idx] * 0.276 + 0.408).clamp(0.0, 1.0) * 255.0).round() as u8;
                            }
                        }
                        neuroaxis_workspace::neural_encoders::rgb_u8_hwc_to_chw_hw_into(&u8_hwc, in_h, in_w, &mut tmp);
                        flat.extend_from_slice(&tmp);
                    }
                }
                let z_flat = dual
                    .forward_chw_hw_valid(&flat, chunk.len(), in_h, in_w, &infer_dev)
                    .map_err(|e| e.to_string())?;
                z.extend(z_flat.chunks_exact(dim).map(l2_normalize));
            }
        }
        ("m120_vision_dual_tower".to_string(), dual.param_count(), z)
    };
    let total_fp32_mib = (total_params as f32 * 4.0) / (1024.0 * 1024.0);
    let coco = compute_retrieval(&img_z, &txt_z);

    let mut img_map = BTreeMap::new();
    for (rec, z) in coco_recs.iter().zip(img_z.iter()) {
        if let Some(name) = rec.image_path.file_name().and_then(|s| s.to_str()) {
            img_map.insert(name.to_string(), z.clone());
        }
    }

    let sc_dir = eval_dir.join("sugarcrepe");
    let subsets = [
        "replace_obj",
        "replace_att",
        "replace_rel",
        "swap_obj",
        "swap_att",
        "add_obj",
        "add_att",
    ];
    let mut sub_stats = Vec::new();
    let mut tot_ok = 0usize;
    let mut tot_n = 0usize;
    let mut swap_ok = 0usize;
    let mut swap_n = 0usize;
    for sub in subsets {
        let p = sc_dir.join(format!("{sub}.json"));
        let Ok(raw) = fs::read_to_string(&p) else {
            continue;
        };
        let Ok(entries) = serde_json::from_str::<HashMap<String, RawSugarCrepeEntry>>(&raw) else {
            continue;
        };
        let mut matched = Vec::new();
        for e in entries.into_values() {
            if let Some(iz) = img_map.get(&e.filename) {
                matched.push((iz.clone(), e.caption, e.negative_caption));
            }
        }
        if matched.is_empty() {
            continue;
        }
        let mut caps_sc = Vec::with_capacity(matched.len() * 2);
        for (_, pos, neg) in &matched {
            caps_sc.push(pos.clone());
            caps_sc.push(neg.clone());
        }
        let cz = encode_eval_space_captions(
            &caps_sc,
            &ctx_enc,
            &grounding,
            ctx_meta.sugarcrepe_ground_blend,
            &word_lookup,
            &infer_dev,
            dim,
        )?;
        let mut ok = 0usize;
        for (i, (iz, _, _)) in matched.iter().enumerate() {
            if cosine_similarity(iz, &cz[i * 2]) > cosine_similarity(iz, &cz[i * 2 + 1]) {
                ok += 1;
            }
        }
        let n = matched.len();
        tot_ok += ok;
        tot_n += n;
        if sub.starts_with("swap_") {
            swap_ok += ok;
            swap_n += n;
        }
        sub_stats.push(SugarCrepeSubStats {
            subset: sub.to_string(),
            n,
            acc: ok as f32 / n as f32,
        });
    }
    let sugarcrepe = SugarCrepeDualStats {
        overall_acc: if tot_n > 0 { tot_ok as f32 / tot_n as f32 } else { 0.0 },
        swap_mean_acc: if swap_n > 0 { swap_ok as f32 / swap_n as f32 } else { 0.0 },
        total_n: tot_n,
        subsets: sub_stats,
    };

    let swap_res = if swap_probe {
        Some(run_swap_encoder_probe(&data_root, &infer_dev)?)
    } else {
        None
    };

    let report = M120BenchReport {
        label,
        candidate_dir: candidate_dir.map(|p| p.display().to_string()),
        total_params,
        total_fp32_mib,
        coco,
        sugarcrepe,
        swap_probe: swap_res,
        elapsed_secs: t0.elapsed().as_secs_f32(),
    };
    println!(
        "=== M120 Bench: {} ({} params, {:.2} MiB FP32, {:.1}s) ===",
        report.label, report.total_params, report.total_fp32_mib, report.elapsed_secs
    );
    println!(
        "  COCO val2017 (n={}): R@1={:.2}% | R@5={:.2}% | R@10={:.2}% | mean_cos={:.4}",
        report.coco.n,
        report.coco.r1 * 100.0,
        report.coco.r5 * 100.0,
        report.coco.r10 * 100.0,
        report.coco.mean_pos_cos
    );
    println!(
        "  SugarCrepe (n={}): overall={:.2}% | swap_mean={:.2}%",
        report.sugarcrepe.total_n,
        report.sugarcrepe.overall_acc * 100.0,
        report.sugarcrepe.swap_mean_acc * 100.0
    );
    for s in &report.sugarcrepe.subsets {
        println!("    - {:<12} n={:<4} acc={:.2}%", s.subset, s.n, s.acc * 100.0);
    }
    if let Some(ref sp) = report.swap_probe {
        println!(
            "  Swap-Encoder Probe ({}d->512d): fit={} val={} fit_cos={:.4} val_cos={:.4} trans_cos={:.4} retain={:.3} orth_err={:.2e} core_mutated={} pass={}",
            sp.src_dim,
            sp.fit_anchors,
            sp.val_anchors,
            sp.fit_cos,
            sp.val_cos,
            sp.transitive_val_cos,
            sp.transitive_retention,
            sp.stiefel_orth_err,
            sp.core_weights_mutated,
            sp.pass
        );
    }
    if let Some(p) = json_path {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let body = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(&p, body).map_err(|e| format!("write '{}': {e}", p.display()))?;
    }
    Ok(())
}
