//! M121 (`DATA-6`): CLI entrypoints for synchronized tri-modal pre-training
//! (`train trimodal`) and shard/sync/physics diagnostics (`bench m121`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use burn::module::Module;
use burn::tensor::Device;
use neuroaxis_core::{DEFAULT_CONCEPT_DIM, l2_normalize};
use neuroaxis_grounding::{
    ConceptualGroundingModel, ContextualTextConfig, ContextualTextEncoder, ContextualTextMeta,
    contextual_text_meta_path, encode_raw_glosses_matrix,
};
use neuroaxis_ingest::{TriModalShardDataset, resolve_eval_coco_dir, resolve_train_dir};
use neuroaxis_workspace::fusion_hygiene::{
    FusionHygieneAdapter, FusionHygieneConfig, FusionHygieneMeta,
};
use neuroaxis_workspace::{
    AUDIO_ENV_CKPT_BASENAME, AUDIO_MEL_BANDS, AUDIO_TIME_FRAMES, AudioEnvEncoderMeta,
    EnvironmentalAudioEncoder, NeuralAudioEncoder, PermissiveVisionDataset, StaticAudioAnchor,
    StaticVisionAnchor, SpatialTemporalPredictor, TriModalPreparedClip, TriModalTrainConfig,
    VISION_DUAL_TOWER_CKPT_BASENAME, VisionDualTowerEncoder, build_m121_audio_env_meta,
    build_word_embedding_lookup, compute_coco_val_dhashes, evaluate_trimodal_val, load_live_session,
    prepare_trimodal_clip, rgb_u8_to_chw_norm, train_trimodal_sync,
};
use serde::{Deserialize, Serialize};

use crate::common::{
    ckpt_name, default_data_root, init_gpu_device, parse_optional_path_flag, parse_string_flag,
    parse_usize_flag, print_hardware_report,
};

fn parse_f64_flag(args: &[String], flag: &str, default: f64) -> Result<f64, String> {
    match parse_string_flag(args, flag)? {
        Some(raw) => raw.parse::<f64>().map_err(|e| format!("invalid {flag} '{raw}': {e}")),
        None => Ok(default),
    }
}

fn parse_u64_flag(args: &[String], flag: &str, default: u64) -> Result<u64, String> {
    match parse_string_flag(args, flag)? {
        Some(raw) => raw.parse::<u64>().map_err(|e| format!("invalid {flag} '{raw}': {e}")),
        None => Ok(default),
    }
}

fn copy_frozen_dir(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst)
        .map_err(|e| format!("failed creating candidate dir '{}': {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("read_dir '{}': {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("read_dir entry: {e}"))?;
        let path = entry.path();
        if path.is_file() {
            let name = entry.file_name();
            let target = dst.join(&name);
            fs::copy(&path, &target).map_err(|e| {
                format!("copy '{}' -> '{}': {e}", path.display(), target.display())
            })?;
        }
    }
    Ok(())
}

fn load_frozen_text_stack(
    ckpt_dir: &Path,
    dim: usize,
    infer_dev: &Device,
) -> Result<(ContextualTextEncoder, ContextualTextMeta, ConceptualGroundingModel), String> {
    let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("load contextual_text: {e}"))?;
    let meta = ContextualTextEncoder::load_meta(&contextual_text_meta_path(&ctx_path))
        .unwrap_or_else(|| ContextualTextMeta {
            dim,
            ..ContextualTextMeta::default()
        });
    let ground_path = ckpt_dir.join(ckpt_name("grounding", dim));
    let grounding = ConceptualGroundingModel::new(dim, infer_dev)
        .load_checkpoint(&ground_path)
        .map_err(|e| format!("load grounding: {e}"))?;
    Ok((ctx_enc, meta, grounding))
}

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
    let coco_val_dir = resolve_eval_coco_dir(data_root).join("val2017");
    if !coco_val_dir.is_dir() {
        return HashSet::new();
    }
    compute_coco_val_dhashes(&coco_val_dir)
}

fn load_speech_gate_mels_train_only(
    data_root: &Path,
    max_clips: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let train_dir = resolve_train_dir(data_root);
    let sc_dir = train_dir.join("speech_commands_v2");
    if !sc_dir.is_dir() {
        return Err(format!(
            "missing Speech Commands v2 directory '{}' for train-only gate calibration",
            sc_dir.display()
        ));
    }
    let per_class = max_clips.div_ceil(35).max(4);
    let ds = neuroaxis_workspace::SpeechCommandsDataset::load_train_val(&train_dir, per_class, 0)
        .map_err(|e| {
            format!(
                "failed loading Speech Commands v2 train split from '{}': {e}",
                sc_dir.display()
            )
        })?;
    let expected = AUDIO_MEL_BANDS * AUDIO_TIME_FRAMES;
    let mut by_class: std::collections::BTreeMap<usize, Vec<Vec<f32>>> =
        std::collections::BTreeMap::new();
    for rec in ds.train {
        if rec.mel_40x64.len() == expected {
            by_class.entry(rec.target).or_default().push(rec.mel_40x64);
        }
    }
    let mut out = Vec::with_capacity(max_clips);
    let mut round = 0usize;
    while out.len() < max_clips {
        let mut added = false;
        for mels in by_class.values() {
            if let Some(m) = mels.get(round) {
                out.push(m.clone());
                added = true;
                if out.len() >= max_clips {
                    break;
                }
            }
        }
        if !added {
            break;
        }
        round += 1;
    }
    if out.is_empty() {
        return Err(format!(
            "Speech Commands v2 train split under '{}' yielded 0 valid mel clips",
            sc_dir.display()
        ));
    }
    Ok(out)
}

pub(crate) fn run_train_trimodal(args: &[String]) -> Result<(), String> {
    let arm = parse_string_flag(args, "--arm")?.unwrap_or_else(|| "trimodal".to_string());
    let static_only = match arm.as_str() {
        "static" => true,
        "trimodal" => false,
        other => return Err(format!("invalid --arm '{other}': expected static|trimodal")),
    };
    let shards_dir = parse_optional_path_flag(args, "--shards-dir")?
        .unwrap_or_else(|| default_data_root().join("train").join("trimodal_shards_m121"));
    let out_dir = parse_optional_path_flag(args, "--out-dir")?.unwrap_or_else(|| {
        default_data_root().join(if static_only {
            "checkpoints_m121_arm_a"
        } else {
            "checkpoints_m121_arm_b"
        })
    });
    let epochs = parse_usize_flag(args, "--epochs", 6)?.max(1);
    let batch_size = parse_usize_flag(args, "--batch-size", 8)?.max(2);
    let lr = parse_f64_flag(args, "--lr", 3.0e-4)?;
    let vision_lr_scale = parse_f64_flag(args, "--vision-lr-scale", 0.0)?;
    let audio_lr_scale = parse_f64_flag(args, "--audio-lr-scale", 0.05)?;
    let save_audio_env = args.iter().any(|a| a == "--save-audio-env");
    let w_temporal = parse_f64_flag(args, "--w-temporal", 8.0)? as f32;
    let text_dropout_p =
        parse_f64_flag(args, "--text-dropout", if static_only { 0.0 } else { 0.4 })? as f32;
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let max_clips: Option<usize> = parse_string_flag(args, "--max-clips")?
        .map(|raw| raw.parse::<usize>().map_err(|e| format!("invalid --max-clips '{raw}': {e}")))
        .transpose()?;

    let data_root = default_data_root();
    let ckpt_dir = if let Some(explicit) = parse_optional_path_flag(args, "--checkpoints-dir")? {
        explicit
    } else if out_dir.join("contextual_text_512d.bpk").is_file() {
        out_dir.clone()
    } else {
        data_root.join("checkpoints")
    };
    let train_dir = resolve_train_dir(&data_root);
    let dim = DEFAULT_CONCEPT_DIM;

    println!(
        "=== M121 Synchronized Tri-Modal Training | arm={arm} | epochs={epochs} | bs={batch_size} | lr={lr:.2e} | v_scale={vision_lr_scale:.2} | a_scale={audio_lr_scale:.2} | text_drop={text_dropout_p:.2} | ckpt_dir={} ===",
        ckpt_dir.display()
    );
    if ckpt_dir != out_dir {
        copy_frozen_dir(&ckpt_dir, &out_dir)?;
    } else {
        fs::create_dir_all(&out_dir)
            .map_err(|e| format!("failed creating out-dir '{}': {e}", out_dir.display()))?;
    }

    let coco_dhashes = load_coco_val_hashes_safe(&data_root);
    let esc50_excl = TriModalShardDataset::load_esc50_excluded_ids(&train_dir);
    let ds = TriModalShardDataset::load(&shards_dir, &coco_dhashes, &esc50_excl, max_clips)
        .map_err(|e| format!("TriModalShardDataset::load failed: {e}"))?;
    println!(
        "Loaded shards: train={} val={} real_audio={} | rejected(non_perm={}, coco_val={}, esc50={}) | coco_val_dhashes={}",
        ds.train.len(),
        ds.val.len(),
        ds.audit.real_audio_clips,
        ds.audit.rejected_non_permissive,
        ds.audit.rejected_coco_val_overlap,
        ds.audit.rejected_esc50_overlap,
        coco_dhashes.len()
    );
    if ds.audit.rejected_non_permissive > 0 {
        return Err(format!(
            "permissive pack rejected {} non-permissive clips",
            ds.audit.rejected_non_permissive
        ));
    }

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();

    let (ctx_enc, ctx_meta, grounding) = load_frozen_text_stack(&ckpt_dir, dim, &infer_dev)?;
    let (mem, _) = load_live_session(&data_root.join("sessions").join("live"))
        .map_err(|e| format!("load_live_session failed: {e}"))?
        .ok_or_else(|| "live session not found".to_string())?;
    let word_lookup = build_word_embedding_lookup(&mem);

    let train_caps: Vec<String> = ds.train.iter().map(|c| c.entry.caption.clone()).collect();
    let val_caps: Vec<String> = ds.val.iter().map(|c| c.entry.caption.clone()).collect();
    let train_targets = encode_eval_space_captions(
        &train_caps,
        &ctx_enc,
        &grounding,
        ctx_meta.sugarcrepe_ground_blend,
        &word_lookup,
        &infer_dev,
        dim,
    )?;
    let val_targets = encode_eval_space_captions(
        &val_caps,
        &ctx_enc,
        &grounding,
        ctx_meta.sugarcrepe_ground_blend,
        &word_lookup,
        &infer_dev,
        dim,
    )?;

    let train_prepared: Vec<TriModalPreparedClip> = ds
        .train
        .iter()
        .zip(train_targets)
        .map(|(c, t)| prepare_trimodal_clip(c, t))
        .collect();
    let val_prepared: Vec<TriModalPreparedClip> = ds
        .val
        .iter()
        .zip(val_targets)
        .map(|(c, t)| prepare_trimodal_clip(c, t))
        .collect();

    // Permissive DOCCI (CC BY 4.0) static anchors so COCO/SugarCrepe stay well-anchored.
    let mut static_vis_anchors: Vec<StaticVisionAnchor> = Vec::new();
    if let Ok((docci, _)) = PermissiveVisionDataset::load_docci_train(&train_dir, &coco_dhashes) {
        let kept: Vec<_> = docci.into_iter().take(256).collect();
        let docci_caps: Vec<String> = kept
            .iter()
            .filter_map(|r| r.captions.first().cloned())
            .collect();
        if docci_caps.len() == kept.len() {
            if let Ok(docci_targets) = encode_eval_space_captions(
                &docci_caps,
                &ctx_enc,
                &grounding,
                ctx_meta.sugarcrepe_ground_blend,
                &word_lookup,
                &infer_dev,
                dim,
            ) {
                for (rec, t) in kept.into_iter().zip(docci_targets) {
                    if rec.rgb_u8.len() == 128 * 128 * 3 {
                        static_vis_anchors.push(StaticVisionAnchor {
                            chw_norm: rgb_u8_to_chw_norm(&rec.rgb_u8, 128),
                            frame_size: 128,
                            text_target: t,
                            neg_text_target: None,
                        });
                    }
                }
            }
        }
        println!(
            "Loaded {} permissive DOCCI (CC BY 4.0) static vision anchors",
            static_vis_anchors.len()
        );
    }
    if static_vis_anchors.is_empty() {
        static_vis_anchors = train_prepared
            .iter()
            .take(128)
            .map(|c| StaticVisionAnchor {
                chw_norm: c.frames_chw[c.frames_chw.len() / 2].clone(),
                frame_size: c.frame_size,
                text_target: c.text_target.clone(),
                neg_text_target: None,
            })
            .collect();
    }
    let static_aud_anchors: Vec<StaticAudioAnchor> = train_prepared
        .iter()
        .take(128)
        .map(|c| StaticAudioAnchor {
            mel_40x64: c.mel_40x64.clone(),
            text_target: c.text_target.clone(),
        })
        .collect();

    // Warm-start VisionDualTowerEncoder (promoted P0-B) & EnvironmentalAudioEncoder (promoted P0-A).
    let dual_ckpt = ckpt_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
    let vision = VisionDualTowerEncoder::new(dim, &device)
        .load_checkpoint(&dual_ckpt)
        .map_err(|e| format!("load vision_dual_tower ({}): {e}", dual_ckpt.display()))?;
    let temporal = SpatialTemporalPredictor::new(dim, &device)
        .load_checkpoint(&ckpt_dir.join(ckpt_name("temporal_vision", dim)))
        .unwrap_or_else(|e| {
            println!("[m121] initializing fresh SpatialTemporalPredictor (previous checkpoint incompatible: {e})");
            SpatialTemporalPredictor::new(dim, &device)
        });
    let env_src_path = ckpt_dir.join(format!("{AUDIO_ENV_CKPT_BASENAME}_{dim}d.bpk"));
    let preserved_gate_meta = AudioEnvEncoderMeta::load_for_ckpt(&env_src_path);
    let audio_env = if env_src_path.is_file() {
        println!(
            "Warm-starting EnvironmentalAudioEncoder from {}",
            env_src_path.display()
        );
        EnvironmentalAudioEncoder::new(dim, &device)
            .load_checkpoint(&env_src_path)
            .map_err(|e| format!("load audio_env: {e}"))?
    } else {
        EnvironmentalAudioEncoder::new(dim, &device)
    };
    let fh_cfg = FusionHygieneConfig {
        dim,
        num_streams: 3,
        ..FusionHygieneConfig::default()
    };
    let fh_src = ckpt_dir.join(ckpt_name("fusion_hygiene", dim));
    let fusion = if fh_src.is_file() {
        FusionHygieneAdapter::new(&fh_cfg, &device)
            .load_checkpoint(&fh_src)
            .map_err(|e| format!("load fusion_hygiene: {e}"))?
    } else {
        FusionHygieneAdapter::new(&fh_cfg, &device)
    };
    let audio_speech_frozen = NeuralAudioEncoder::new(dim, &infer_dev)
        .load_checkpoint(&ckpt_dir.join(ckpt_name("audio_encoder", dim)))
        .ok();

    let speech_gate_mels = load_speech_gate_mels_train_only(&data_root, 120)?;
    let env_gate_mels: Vec<Vec<f32>> = ds
        .train
        .iter()
        .take(120)
        .map(|c| c.mel_40x64.clone())
        .collect();

    let cfg = TriModalTrainConfig {
        epochs,
        batch_size,
        lr,
        text_dropout_p,
        w_temporal,
        vision_lr_scale,
        audio_lr_scale,
        static_only_control: static_only,
        seed,
        dim,
        ..TriModalTrainConfig::default()
    };

    let result = train_trimodal_sync(
        vision,
        temporal,
        audio_env,
        fusion,
        audio_speech_frozen.as_ref(),
        &train_prepared,
        &val_prepared,
        &static_vis_anchors,
        &static_aud_anchors,
        &speech_gate_mels,
        &env_gate_mels,
        &cfg,
        &device,
        |r| {
            println!(
                "M121 Ep {:02}/{:02} | tot={:.4} (temp={:.4}, av={:.4}, txt={:.4}, fh={:.4}, anc={:.4}) | drop={:.2} | val avR5={:.3} tCos={:.3} copyCos={:.3} violAcc={:.3} | {:.1}s",
                r.epoch, epochs, r.loss_total, r.loss_temporal_vjepa, r.loss_av_siglip, r.loss_text_siglip, r.loss_fusion_hygiene, r.loss_anchor, r.text_drop_frac, r.val_av_r5, r.val_temporal_cos, r.val_copy_last_cos, r.val_violation_acc, r.elapsed_secs
            );
        },
    )
    .map_err(|e| format!("train_trimodal_sync failed: {e}"))?;

    if vision_lr_scale > 0.0 {
        result
            .vision
            .save_checkpoint(&out_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk")))
            .map_err(|e| format!("save vision_dual_tower: {e}"))?;
    }
    result
        .temporal
        .save_checkpoint(&out_dir.join(ckpt_name("temporal_vision", dim)))
        .map_err(|e| format!("save temporal_vision: {e}"))?;
    if save_audio_env && audio_lr_scale > 0.0 {
        let env_out = out_dir.join(format!("{AUDIO_ENV_CKPT_BASENAME}_{dim}d.bpk"));
        result
            .audio_env
            .save_checkpoint(&env_out)
            .map_err(|e| format!("save audio_env: {e}"))?;
        let gate_to_save = preserved_gate_meta
            .as_ref()
            .map(|m| m.gate.clone())
            .unwrap_or_else(|| result.gate_config.clone());
        let mut env_meta = build_m121_audio_env_meta(
            &result.audio_env,
            dim,
            gate_to_save,
            ds.train.len(),
            ds.val.len(),
        );
        if let Some(prev) = preserved_gate_meta.as_ref() {
            env_meta.best_val_top1 = prev.best_val_top1;
            env_meta.best_val_top5 = prev.best_val_top5;
            env_meta.fsd50k_train_clips = prev.fsd50k_train_clips;
            env_meta.fsd50k_val_clips = prev.fsd50k_val_clips;
            env_meta.shared_esc50_ids = prev.shared_esc50_ids;
            env_meta.permissive_only = prev.permissive_only;
        }
        let _ = fs::write(
            out_dir.join(format!("{AUDIO_ENV_CKPT_BASENAME}_{dim}d.meta.json")),
            serde_json::to_string_pretty(&env_meta).unwrap_or_default(),
        );
    } else if audio_lr_scale > 0.0 {
        println!(
            "[m121] skipping standalone '{AUDIO_ENV_CKPT_BASENAME}_{dim}d' overwrite (pass --save-audio-env to persist)"
        );
    }
    let fh_out = out_dir.join(ckpt_name("fusion_hygiene", dim));
    result
        .fusion
        .save_checkpoint(&fh_out)
        .map_err(|e| format!("save fusion_hygiene: {e}"))?;
    let fh_meta = FusionHygieneMeta {
        config: fh_cfg.clone(),
        seed,
        epochs,
        best_val_loss: result.reports.last().map(|r| r.loss_total).unwrap_or(0.0),
        alpha_gains: result
            .fusion
            .alpha_gains_tensor()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap_or_else(|_| vec![1.0; 3]),
        param_count: result.fusion.num_params(),
        stream_names: vec![
            "vision".to_string(),
            "audio".to_string(),
            "text".to_string(),
        ],
    };
    let _ = fs::write(
        out_dir.join(format!("fusion_hygiene_{dim}d.meta.json")),
        serde_json::to_string_pretty(&fh_meta).unwrap_or_default(),
    );

    println!(
        "Saved M121 ({arm}) candidate checkpoints to '{}' | gate={:?}",
        out_dir.display(),
        result.gate_config
    );
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M121BenchReport {
    pub checkpoints_dir: String,
    pub val_clips: usize,
    pub rejected_non_permissive: usize,
    pub rejected_coco_val_overlap: usize,
    pub rejected_esc50_overlap: usize,
    pub val_av_r5: f32,
    pub val_temporal_cos: f32,
    pub val_copy_last_cos: f32,
    pub val_violation_acc: f32,
    pub has_audio_env: bool,
    pub audio_env_params: usize,
}

pub(crate) fn run_bench_m121(args: &[String]) -> Result<(), String> {
    let data_root = default_data_root();
    let ckpt_dir = parse_optional_path_flag(args, "--checkpoints-dir")?
        .unwrap_or_else(|| data_root.join("checkpoints"));
    let shards_dir = parse_optional_path_flag(args, "--shards-dir")?
        .unwrap_or_else(|| data_root.join("train").join("trimodal_shards_m121"));
    let json_out = parse_optional_path_flag(args, "--json")?;
    let train_dir = resolve_train_dir(&data_root);
    let dim = DEFAULT_CONCEPT_DIM;

    let coco_dhashes = load_coco_val_hashes_safe(&data_root);
    let esc50_excl = TriModalShardDataset::load_esc50_excluded_ids(&train_dir);
    let ds = TriModalShardDataset::load(&shards_dir, &coco_dhashes, &esc50_excl, None)
        .map_err(|e| format!("TriModalShardDataset::load failed: {e}"))?;

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();

    let dual_ckpt = ckpt_dir.join(format!("{VISION_DUAL_TOWER_CKPT_BASENAME}_{dim}d.bpk"));
    let vision = VisionDualTowerEncoder::new(dim, &infer_dev)
        .load_checkpoint(&dual_ckpt)
        .map_err(|e| format!("load vision_dual_tower ({}): {e}", dual_ckpt.display()))?;
    let temporal = SpatialTemporalPredictor::new(dim, &infer_dev)
        .load_checkpoint(&ckpt_dir.join(ckpt_name("temporal_vision", dim)))
        .map_err(|e| format!("load temporal_vision: {e}"))?;
    let env_path = ckpt_dir.join(format!("{AUDIO_ENV_CKPT_BASENAME}_{dim}d.bpk"));
    let has_audio_env = env_path.is_file();
    let audio_env = if has_audio_env {
        EnvironmentalAudioEncoder::new(dim, &infer_dev)
            .load_checkpoint(&env_path)
            .map_err(|e| format!("load audio_env: {e}"))?
    } else {
        EnvironmentalAudioEncoder::new(dim, &infer_dev)
    };

    let val_prepared: Vec<TriModalPreparedClip> = ds
        .val
        .iter()
        .map(|c| {
            let frames_chw = c
                .frames_rgb_u8
                .iter()
                .map(|f| rgb_u8_to_chw_norm(f, c.entry.frame_size))
                .collect();
            TriModalPreparedClip {
                frames_chw,
                mel_40x64: c.mel_40x64.clone(),
                text_target: vec![0.0; dim],
                is_real_audio: c.entry.has_real_audio,
                frame_size: c.entry.frame_size,
            }
        })
        .collect();

    let (val_av_r5, val_temporal_cos, val_copy_last_cos, val_violation_acc) =
        evaluate_trimodal_val(&vision, &temporal, &audio_env, &val_prepared, dim, &infer_dev)
            .map_err(|e| format!("evaluate_trimodal_val failed: {e}"))?;

    let report = M121BenchReport {
        checkpoints_dir: ckpt_dir.display().to_string(),
        val_clips: val_prepared.len(),
        rejected_non_permissive: ds.audit.rejected_non_permissive,
        rejected_coco_val_overlap: ds.audit.rejected_coco_val_overlap,
        rejected_esc50_overlap: ds.audit.rejected_esc50_overlap,
        val_av_r5,
        val_temporal_cos,
        val_copy_last_cos,
        val_violation_acc,
        has_audio_env,
        audio_env_params: audio_env.param_count(),
    };

    println!("=== M121 Tri-Modal Sync Bench ({}) ===", report.checkpoints_dir);
    println!(
        "Audit: val_clips={} | rejected(non_perm={}, coco_val={}, esc50={})",
        report.val_clips,
        report.rejected_non_permissive,
        report.rejected_coco_val_overlap,
        report.rejected_esc50_overlap
    );
    println!(
        "Params: audio_env={} (has_ckpt={})",
        report.audio_env_params, report.has_audio_env
    );
    println!(
        "Metrics: V<->A R@5={:.3} | temporal_cos={:.4} vs copy_last_cos={:.4} | violation_acc={:.3}",
        report.val_av_r5, report.val_temporal_cos, report.val_copy_last_cos, report.val_violation_acc
    );

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
        let body = serde_json::to_string_pretty(&report).map_err(|e| format!("serialize: {e}"))?;
        fs::write(&out_path, body).map_err(|e| format!("write: {e}"))?;
        println!("Wrote M121 report to {}", out_path.display());
    }
    Ok(())
}

/// Builds `data/train/trimodal_shards_m121_v3` (`H6`):
/// `>= 2,000` contact-synchronized 3D `MuJoCo` (`Apache 2.0`) + clean permissive `FSD50K`
/// (`CC0`/`CC BY 3.0`, `0` ESC-50 IDs) clips (`has_real_audio = true`), merged with existing
/// `CLEVRER` (`CC BY 4.0`) clips from `data/train/trimodal_shards_m121_v2` (`has_real_audio = false`).
#[cfg(not(feature = "mujoco"))]
pub(crate) fn run_build_trimodal_v3(_args: &[String]) -> Result<(), String> {
    Err("train trimodal-build-v3 requires building with `--features mujoco`".to_string())
}

#[cfg(feature = "mujoco")]
pub(crate) fn run_build_trimodal_v3(args: &[String]) -> Result<(), String> {
    use std::io::Write;
    use neuroaxis_ingest::{
        Esc50SourceFilter, Fsd50kManifest, TRIMODAL_DEFAULT_FRAME_SIZE,
        TRIMODAL_DEFAULT_MEL_BANDS, TRIMODAL_DEFAULT_MEL_FRAMES, TRIMODAL_DEFAULT_NUM_FRAMES,
        TRIMODAL_SHARD_MAGIC, TriModalShardManifestEntry,
    };
    use neuroaxis_mujoco::{MujocoEnv, MujocoTaskKind};
    use neuroaxis_workspace::neural_encoders::{AUDIO_TARGET_SR, resample_to_target_sr};
    use neuroaxis_workspace::perceptual::read_wav_mono;
    use neuroaxis_workspace::waveform_to_log_mel_40x64;

    let data_root = default_data_root();
    let train_dir = resolve_train_dir(&data_root);
    let mujoco_clips = parse_usize_flag(args, "--mujoco-clips", 2_400)?;
    let v2_dir = parse_optional_path_flag(args, "--v2-dir")?
        .unwrap_or_else(|| train_dir.join("trimodal_shards_m121_v2"));
    let out_dir = parse_optional_path_flag(args, "--out-dir")?
        .unwrap_or_else(|| train_dir.join("trimodal_shards_m121_v3"));
    fs::create_dir_all(&out_dir).map_err(|e| format!("create_dir_all {}: {e}", out_dir.display()))?;

    // 1. Load clean permissive FSD50K audio pool (0 ESC-50 IDs; eval CSV used read-only as exclusion).
    let fsd_dev_csv = train_dir.join("fsd50k/FSD50K.ground_truth/dev.csv");
    let fsd_info = train_dir.join("fsd50k/FSD50K.metadata/dev_clips_info_FSD50K.json");
    let fsd_audio_dir = train_dir.join("fsd50k/FSD50K.dev_audio");
    let esc_eval_csv = neuroaxis_ingest::resolve_eval_esc50_dir(&data_root)
        .join("meta")
        .join("esc50.csv");
    let filter = Esc50SourceFilter::from_csv_paths(&[esc_eval_csv])
        .map_err(|e| format!("ESC-50 exclusion filter: {e}"))?;
    let manifest = Fsd50kManifest::load_safe(
        &fsd_dev_csv,
        fsd_info.exists().then_some(fsd_info.as_path()),
        &filter,
        true,
    )
    .map_err(|e| format!("load FSD50K manifest: {e}"))?;

    // Bucket permissive FSD50K clips by acoustic motion class so physics contacts match sound class.
    let mut impact_pool: Vec<(u64, std::path::PathBuf, String)> = Vec::new();
    let mut slide_pool: Vec<(u64, std::path::PathBuf, String)> = Vec::new();
    let mut ambient_pool: Vec<(u64, std::path::PathBuf, String)> = Vec::new();
    for rec in &manifest.entries {
        let Ok(fid_u64) = rec.freesound_id.parse::<u64>() else {
            continue;
        };
        let wav = fsd_audio_dir.join(format!("{}.wav", rec.freesound_id));
        if !wav.is_file() {
            continue;
        }
        let lic = if rec.license.to_ascii_lowercase().contains("cc0") {
            "CC0-1.0".to_string()
        } else {
            "CC-BY-3.0".to_string()
        };
        let lbl_lc = rec.labels.join(" ").to_ascii_lowercase();
        if lbl_lc.contains("thump")
            || lbl_lc.contains("knock")
            || lbl_lc.contains("tap")
            || lbl_lc.contains("hit")
            || lbl_lc.contains("slam")
            || lbl_lc.contains("crash")
            || lbl_lc.contains("drop")
            || lbl_lc.contains("bounce")
            || lbl_lc.contains("wood")
            || lbl_lc.contains("metal")
        {
            if impact_pool.len() < 400 {
                impact_pool.push((fid_u64, wav, lic));
            }
        } else if lbl_lc.contains("scrape")
            || lbl_lc.contains("slide")
            || lbl_lc.contains("rub")
            || lbl_lc.contains("squeak")
            || lbl_lc.contains("roll")
            || lbl_lc.contains("scratch")
        {
            if slide_pool.len() < 400 {
                slide_pool.push((fid_u64, wav, lic));
            }
        } else if ambient_pool.len() < 200 {
            ambient_pool.push((fid_u64, wav, lic));
        }
        if impact_pool.len() >= 400 && slide_pool.len() >= 400 && ambient_pool.len() >= 200 {
            break;
        }
    }
    if impact_pool.is_empty() {
        impact_pool.extend(ambient_pool.iter().cloned());
    }
    if slide_pool.is_empty() {
        slide_pool.extend(impact_pool.iter().cloned());
    }
    if ambient_pool.is_empty() {
        ambient_pool.extend(impact_pool.iter().take(32).cloned());
    }
    println!(
        "[trimodal-v3] FSD50K permissive pool: impact={}, slide={}, ambient={} (ESC-50 excluded={})",
        impact_pool.len(),
        slide_pool.len(),
        ambient_pool.len(),
        manifest.report.dropped_esc50_overlap
    );

    // Pre-decode a compact cache of 16 kHz waveforms so shard generation runs fast.
    let load_pool_wavs = |pool: &[(u64, std::path::PathBuf, String)], cap: usize| -> Vec<(u64, Vec<f32>, String)> {
        let mut out = Vec::new();
        for (fid, path, lic) in pool.iter().take(cap) {
            if let Ok((pcm, sr)) = read_wav_mono(path) {
                let pcm16 = if sr == AUDIO_TARGET_SR {
                    pcm
                } else {
                    resample_to_target_sr(&pcm, sr, AUDIO_TARGET_SR, 2.0)
                };
                if pcm16.len() >= 1_600 {
                    out.push((*fid, pcm16, lic.clone()));
                }
            }
        }
        out
    };
    let impact_wavs = load_pool_wavs(&impact_pool, 160);
    let slide_wavs = load_pool_wavs(&slide_pool, 160);
    let ambient_wavs = load_pool_wavs(&ambient_pool, 64);
    if impact_wavs.is_empty() {
        return Err("no readable permissive FSD50K impact/ambient WAVs found".to_string());
    }

    // Helper: write TRI1 shards cleanly.
    const MAX_CLIPS_PER_SHARD: usize = 512;
    let manifest_path = out_dir.join("manifest.jsonl");
    let mut mf = fs::File::create(&manifest_path)
        .map_err(|e| format!("create {}: {e}", manifest_path.display()))?;
    let mut shard_idx = 0usize;
    let mut clips_in_shard = 0usize;
    let mut shard_file: Option<fs::File> = None;
    let mut byte_offset = 0u64;
    let mut shard_name = String::new();
    let mut write_clip = |mut entry: TriModalShardManifestEntry,
                          frames_bytes: &[u8],
                          mel_bytes: &[u8]|
     -> Result<(), String> {
        if shard_file.is_none() || clips_in_shard >= MAX_CLIPS_PER_SHARD {
            shard_name = format!("shard_{shard_idx:04}.tri");
            let mut f = fs::File::create(out_dir.join(&shard_name))
                .map_err(|e| format!("create shard {shard_name}: {e}"))?;
            f.write_all(TRIMODAL_SHARD_MAGIC)
                .map_err(|e| format!("write magic: {e}"))?;
            byte_offset = TRIMODAL_SHARD_MAGIC.len() as u64;
            shard_file = Some(f);
            clips_in_shard = 0;
            shard_idx += 1;
        }
        let sf = shard_file.as_mut().ok_or("shard file missing")?;
        entry.shard_file = shard_name.clone();
        entry.byte_offset = byte_offset;
        sf.write_all(frames_bytes).map_err(|e| format!("write frames: {e}"))?;
        sf.write_all(mel_bytes).map_err(|e| format!("write mel: {e}"))?;
        byte_offset += (frames_bytes.len() + mel_bytes.len()) as u64;
        clips_in_shard += 1;
        let line = serde_json::to_string(&entry).map_err(|e| format!("json: {e}"))?;
        writeln!(mf, "{line}").map_err(|e| format!("write manifest: {e}"))?;
        Ok(())
    };

    // 2. Generate contact-synchronized 3D MuJoCo + FSD50K clips (5 frames @ 5 fps = 1.0 s window).
    let tasks = [
        (MujocoTaskKind::HopperHop, "hopper"),
        (MujocoTaskKind::WalkerWalk, "walker"),
        (MujocoTaskKind::CheetahRun, "cheetah"),
        (MujocoTaskKind::QuadrupedWalk, "quadruped"),
        (MujocoTaskKind::CartPole, "cartpole"),
        (MujocoTaskKind::Reacher, "reacher"),
        (MujocoTaskKind::PointMass, "pointmass"),
    ];
    let fs_sz = TRIMODAL_DEFAULT_FRAME_SIZE;
    let mut mujoco_written = 0usize;
    let mut mujoco_train = 0usize;
    let mut mujoco_val = 0usize;
    let mut rng: u64 = 0x5EED_C0DE_2026_0006;
    let next_f32 = |st: &mut u64| -> f32 {
        *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };

    for (ti, &(task, task_name)) in tasks.iter().enumerate() {
        let target_for_task = mujoco_clips / tasks.len()
            + usize::from(ti < mujoco_clips % tasks.len());
        let mut env = MujocoEnv::new(task, true)
            .map_err(|e| format!("MujocoEnv({task_name}) init failed: {e}"))?;
        let n_act = env.actuator_count();
        let mut made = 0usize;
        let mut ep_idx = 0usize;
        while made < target_for_task {
            let seed = 10_000u64 + (ti as u64) * 100_000 + ep_idx as u64;
            ep_idx += 1;
            env.reset_dmcontrol(seed);
            // Warm up 2..12 control steps so clips cover varied poses & mid-stride contacts.
            let warm = 2 + (ep_idx % 11);
            let mut ctrl = vec![0.0_f32; n_act];
            for _ in 0..warm {
                for c in &mut ctrl {
                    *c = next_f32(&mut rng);
                }
                let _ = env.step_dmcontrol_action(&ctrl, 2, false);
            }
            // Capture 5 frames @ ~5 fps (200 ms spacing via action_repeat).
            let mut frames_bytes = Vec::with_capacity(TRIMODAL_DEFAULT_NUM_FRAMES * fs_sz * fs_sz * 3);
            let mut impulses = [0.0_f32; TRIMODAL_DEFAULT_NUM_FRAMES];
            let mut ok = true;
            for imp_slot in impulses.iter_mut().take(TRIMODAL_DEFAULT_NUM_FRAMES) {
                for c in &mut ctrl {
                    *c = (*c * 0.5 + next_f32(&mut rng) * 0.7).clamp(-1.0, 1.0);
                }
                match env.step_dmcontrol_action(&ctrl, 4, true) {
                    Ok((obs, _)) => {
                        *imp_slot = env.contact_impulse_norm();
                        if let Some(ref rgb) = obs.rgb_frame {
                            if rgb.width as usize == fs_sz && rgb.height as usize == fs_sz {
                                frames_bytes.extend_from_slice(&rgb.rgb);
                            } else {
                                let sw = rgb.width as usize;
                                let sh = rgb.height as usize;
                                for dy in 0..fs_sz {
                                    let sy = (dy * sh) / fs_sz;
                                    for dx in 0..fs_sz {
                                        let sx = (dx * sw) / fs_sz;
                                        let off = (sy * sw + sx) * 3;
                                        frames_bytes.extend_from_slice(&rgb.rgb[off..off + 3]);
                                    }
                                }
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || frames_bytes.len() != TRIMODAL_DEFAULT_NUM_FRAMES * fs_sz * fs_sz * 3 {
                continue;
            }

            // Build 1.0s (16 kHz) audio window aligned to peak contact-impulse frame offset!
            let mut peak_f = 0usize;
            let mut peak_imp = 0.0_f32;
            for (fi, &imp) in impulses.iter().enumerate() {
                if imp > peak_imp {
                    peak_imp = imp;
                    peak_f = fi;
                }
            }
            // Build 1.0s (16 kHz) audio window with a consistent, physically grounded
            // `(task_idx, contact_kind)` FSD50K sound family (2 distinct clips per family)
            // aligned to the exact `peak_f` contact-impulse frame offset and scaled by `peak_imp`.
            let mut audio_16k = vec![0.0_f32; AUDIO_TARGET_SR as usize];
            let amb_slot = (ti * 2 + (made % 2)) % ambient_wavs.len();
            let (fid, amb_pcm, _) = &ambient_wavs[amb_slot];
            let mut chosen_fid = *fid;
            for (i, dst) in audio_16k.iter_mut().enumerate() {
                *dst = amb_pcm[i % amb_pcm.len()] * 0.08;
            }
            let contact_kind = if peak_imp > 1.5 {
                let imp_slot = (ti * 2 + (made % 2)) % impact_wavs.len();
                let (imp_fid, imp_pcm, _) = &impact_wavs[imp_slot];
                chosen_fid = *imp_fid;
                let offset = (peak_f * AUDIO_TARGET_SR as usize) / TRIMODAL_DEFAULT_NUM_FRAMES;
                let gain = (0.35 + (peak_imp / 15.0).min(0.65)).clamp(0.35, 1.0);
                let len = (AUDIO_TARGET_SR as usize / 2).min(imp_pcm.len());
                for i in 0..len {
                    if offset + i < audio_16k.len() {
                        let env_fade = (1.0 - i as f32 / len as f32).max(0.0);
                        audio_16k[offset + i] += imp_pcm[i] * gain * env_fade;
                    }
                }
                "impact"
            } else if peak_imp > 0.1 {
                let sl_slot = (ti * 2 + (made % 2)) % slide_wavs.len();
                let (sl_fid, sl_pcm, _) = &slide_wavs[sl_slot];
                chosen_fid = *sl_fid;
                let offset = (peak_f * AUDIO_TARGET_SR as usize) / TRIMODAL_DEFAULT_NUM_FRAMES;
                let len = (AUDIO_TARGET_SR as usize * 3 / 5).min(sl_pcm.len());
                for i in 0..len {
                    if offset + i < audio_16k.len() {
                        audio_16k[offset + i] += sl_pcm[i] * 0.45;
                    }
                }
                "slide"
            } else {
                "airborne"
            };
            let mel = waveform_to_log_mel_40x64(&audio_16k, AUDIO_TARGET_SR);
            let mut mel_bytes = Vec::with_capacity(mel.len() * 4);
            for &v in &mel {
                mel_bytes.extend_from_slice(&v.to_le_bytes());
            }

            let split = if made.is_multiple_of(10) { "val" } else { "train" };
            if split == "val" {
                mujoco_val += 1;
            } else {
                mujoco_train += 1;
            }
            let entry = TriModalShardManifestEntry {
                clip_id: format!("mujoco_{task_name}_{made:05}"),
                source_id: format!("mujoco_{task_name}"),
                source: "mujoco_fsd50k_sync".to_string(),
                license: "APACHE-2.0".to_string(),
                caption: format!(
                    "3D MuJoCo {task_name} physics clip with {contact_kind} contact at frame {peak_f}"
                ),
                timestamp_sec: peak_f as f64 * 0.2,
                split: split.to_string(),
                has_real_audio: true,
                freesound_id: Some(chosen_fid),
                shard_file: String::new(),
                byte_offset: 0,
                num_frames: TRIMODAL_DEFAULT_NUM_FRAMES,
                frame_size: fs_sz,
                mel_bands: TRIMODAL_DEFAULT_MEL_BANDS,
                mel_frames: TRIMODAL_DEFAULT_MEL_FRAMES,
            };
            write_clip(entry, &frames_bytes, &mel_bytes)?;
            made += 1;
            mujoco_written += 1;
        }
        println!("[trimodal-v3] task={task_name}: {made} contact-synced clips written");
    }

    // 3. Merge existing permissive CLEVRER (CC BY 4.0) clips from v2 (has_real_audio = false).
    let mut clevrer_written = 0usize;
    if v2_dir.join("manifest.jsonl").is_file() {
        let coco_dhashes = load_coco_val_hashes_safe(&data_root);
        let esc50_excl = TriModalShardDataset::load_esc50_excluded_ids(&train_dir);
        if let Ok(ds_v2) = TriModalShardDataset::load(&v2_dir, &coco_dhashes, &esc50_excl, None) {
            for clip in ds_v2.train.into_iter().chain(ds_v2.val) {
                let mut entry = clip.entry;
                entry.has_real_audio = false;
                let mut frames_bytes = Vec::with_capacity(
                    clip.frames_rgb_u8.len() * entry.frame_size * entry.frame_size * 3,
                );
                for f in &clip.frames_rgb_u8 {
                    frames_bytes.extend_from_slice(f);
                }
                let mut mel_bytes = Vec::with_capacity(clip.mel_40x64.len() * 4);
                for &v in &clip.mel_40x64 {
                    mel_bytes.extend_from_slice(&v.to_le_bytes());
                }
                write_clip(entry, &frames_bytes, &mel_bytes)?;
                clevrer_written += 1;
            }
        }
    }

    // 4. Write ATTRIBUTION.json.
    let attr = serde_json::json!({
        "dataset": "trimodal_shards_m121_v3",
        "license": "Apache-2.0, CC-BY-4.0, CC0-1.0, CC-BY-3.0",
        "tier": "Permissive",
        "sources": [
            "MuJoCo 3D physics simulations (Apache-2.0)",
            "FSD50K dev permissive subset (CC0-1.0 / CC-BY-3.0, 0 ESC-50 IDs)",
            "CLEVRER physics clips (CC-BY-4.0, visual-only)"
        ],
        "mujoco_clips": mujoco_written,
        "mujoco_train": mujoco_train,
        "mujoco_val": mujoco_val,
        "clevrer_clips": clevrer_written,
        "total_clips": mujoco_written + clevrer_written,
        "esc50_excluded_overlap": manifest.report.dropped_esc50_overlap,
        "fps": 5,
    });
    fs::write(
        out_dir.join("ATTRIBUTION.json"),
        serde_json::to_string_pretty(&attr).map_err(|e| format!("attr json: {e}"))?,
    )
    .map_err(|e| format!("write ATTRIBUTION.json: {e}"))?;
    println!(
        "[trimodal-v3] DONE: {} total clips ({} contact-synced MuJoCo+FSD50K + {} CLEVRER) -> {}",
        mujoco_written + clevrer_written,
        mujoco_written,
        clevrer_written,
        out_dir.display()
    );
    Ok(())
}
