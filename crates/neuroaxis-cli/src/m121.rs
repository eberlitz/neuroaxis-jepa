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
    StaticVisionAnchor, TemporalVisionEncoder, TriModalPreparedClip, TriModalTrainConfig,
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
    let w_temporal = parse_f64_flag(args, "--w-temporal", 8.0)? as f32;
    let text_dropout_p =
        parse_f64_flag(args, "--text-dropout", if static_only { 0.0 } else { 0.4 })? as f32;
    let seed = parse_u64_flag(args, "--seed", 42)?;
    let max_clips: Option<usize> = parse_string_flag(args, "--max-clips")?
        .map(|raw| raw.parse::<usize>().map_err(|e| format!("invalid --max-clips '{raw}': {e}")))
        .transpose()?;

    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let train_dir = resolve_train_dir(&data_root);
    let dim = DEFAULT_CONCEPT_DIM;

    println!(
        "=== M121 Synchronized Tri-Modal Training | arm={arm} | epochs={epochs} | bs={batch_size} | lr={lr:.2e} | v_scale={vision_lr_scale:.2} | a_scale={audio_lr_scale:.2} | text_drop={text_dropout_p:.2} ==="
    );
    copy_frozen_dir(&ckpt_dir, &out_dir)?;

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
    let temporal = TemporalVisionEncoder::new(dim, &device)
        .load_checkpoint(&ckpt_dir.join(ckpt_name("temporal_vision", dim)))
        .map_err(|e| format!("load temporal_vision: {e}"))?;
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
    let env_out = out_dir.join(format!("{AUDIO_ENV_CKPT_BASENAME}_{dim}d.bpk"));
    result
        .audio_env
        .save_checkpoint(&env_out)
        .map_err(|e| format!("save audio_env: {e}"))?;
    let gate_to_save = preserved_gate_meta
        .as_ref()
        .map(|m| m.gate.clone())
        .unwrap_or_else(|| result.gate_config.clone());
    let env_meta = build_m121_audio_env_meta(
        &result.audio_env,
        dim,
        gate_to_save,
        ds.train.len(),
        ds.val.len(),
    );
    let _ = fs::write(
        out_dir.join(format!("{AUDIO_ENV_CKPT_BASENAME}_{dim}d.meta.json")),
        serde_json::to_string_pretty(&env_meta).unwrap_or_default(),
    );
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
    let temporal = TemporalVisionEncoder::new(dim, &infer_dev)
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
