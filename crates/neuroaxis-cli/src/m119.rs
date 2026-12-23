//! Milestone 119 (`BRAIN-8`) CLI entrypoints:
//! - `neuroaxis-cli bench m119 [--baseline] [--ckpt <path>] [--json <path>]`
//! - `neuroaxis-cli train fusion-hygiene [--dropout <f32>] [--epochs <usize>] [--batch-size <usize>] [--lr <f32>] [--seed <u64>] [--out <path>]`

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::{Device, TensorData};
use neuroaxis_core::{
    DEFAULT_CONCEPT_DIM, ModalityId, SensoryFrame, SensoryInput, cosine_similarity, l2_norm,
    l2_normalize,
};
use neuroaxis_grounding::{
    ConceptualGroundingModel, ContextualTextConfig, ContextualTextEncoder, encode_raw_glosses_matrix,
};
use neuroaxis_memory::AssociativeMemory;
use neuroaxis_workspace::fusion_hygiene::{
    FUSION_HYGIENE_CKPT_BASENAME, FUSION_HYGIENE_META_BASENAME, FusionHygieneAdapter,
    FusionHygieneConfig, HostFusionHygieneCache, STREAM_AUDIO, STREAM_TEXT, STREAM_VISION,
    compute_fusion_hygiene_loss, fuse_streams_default, mean_abs_cross_corr, rms_normalize_slice,
    sample_branch_dropout_mask,
};
use neuroaxis_workspace::model::{WorkspaceConfig, WorkspaceModel};
use neuroaxis_workspace::neural_encoders::{
    CocoValDataset, Esc50Dataset, Flickr30kDataset, NeuralPerceptualEncoders, SpeechCommandsDataset,
};
use neuroaxis_workspace::{CognitiveEngine, build_word_embedding_lookup};
use serde::{Deserialize, Serialize};

use crate::common::init_gpu_device;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EncoderNormStats {
    name: String,
    samples: usize,
    mean_l2: f32,
    std_l2: f32,
    mean_rms: f32,
    min_l2: f32,
    max_l2: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ScaleSkewRow {
    scale: f32,
    naive_cos_retention: f32,
    hygiene_cos_retention: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MissingModalityReport {
    dataset: String,
    samples: usize,
    full_r5: f32,
    full_r10: f32,
    drop_text_cos_to_full: f32,
    drop_text_r5: f32,
    drop_text_r10: f32,
    drop_perc_cos_to_full: f32,
    drop_perc_r5: f32,
    drop_perc_r10: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DecorrReport {
    samples: usize,
    mean_abs_corr: f32,
    cross_cov_frob: f32,
    private_recon_r2: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MultiSlotProbeReport {
    squashed_sep_cos_dist: f32,
    multislot_sep_cos_dist: f32,
    idle_max_drift: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct M119BenchReport {
    label: String,
    checkpoint: Option<String>,
    alpha_gains: Vec<f32>,
    norm_audit: Vec<EncoderNormStats>,
    norm_ratio_max_over_min: f32,
    scale_skew: Vec<ScaleSkewRow>,
    coco_missing_modality: Option<MissingModalityReport>,
    esc50_missing_modality: Option<MissingModalityReport>,
    decorrelation: Option<DecorrReport>,
    multislot_probe: MultiSlotProbeReport,
    elapsed_secs: f32,
}

fn compute_norm_stats(name: &str, vecs: &[Vec<f32>]) -> EncoderNormStats {
    if vecs.is_empty() {
        return EncoderNormStats {
            name: name.to_string(),
            samples: 0,
            mean_l2: 0.0,
            std_l2: 0.0,
            mean_rms: 0.0,
            min_l2: 0.0,
            max_l2: 0.0,
        };
    }
    let mut l2s = Vec::with_capacity(vecs.len());
    let mut rms_sum = 0.0f64;
    let mut min_l2 = f32::INFINITY;
    let mut max_l2 = 0.0f32;
    for v in vecs {
        let n = l2_norm(v);
        let rms = (v.iter().map(|&x| x * x).sum::<f32>() / (v.len().max(1) as f32)).sqrt();
        l2s.push(n);
        rms_sum += f64::from(rms);
        min_l2 = min_l2.min(n);
        max_l2 = max_l2.max(n);
    }
    let nf = l2s.len() as f32;
    let mean_l2 = l2s.iter().sum::<f32>() / nf;
    let var = l2s
        .iter()
        .map(|&x| (x - mean_l2) * (x - mean_l2))
        .sum::<f32>()
        / nf;
    EncoderNormStats {
        name: name.to_string(),
        samples: l2s.len(),
        mean_l2,
        std_l2: var.sqrt(),
        mean_rms: (rms_sum / f64::from(nf)) as f32,
        min_l2: if min_l2.is_finite() { min_l2 } else { 0.0 },
        max_l2,
    }
}

fn encode_chw_batches(
    encs: &NeuralPerceptualEncoders,
    chws: &[Vec<f32>],
    bs: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let mut out = Vec::with_capacity(chws.len());
    for chunk in chws.chunks(bs.max(1)) {
        let batch = encs
            .encode_chw_batch(chunk)
            .map_err(|e| format!("vision batch encode failed: {e}"))?
            .ok_or_else(|| "vision encoder missing".to_string())?;
        out.extend(batch);
    }
    Ok(out)
}

fn encode_mel_batches(
    encs: &NeuralPerceptualEncoders,
    mels: &[Vec<f32>],
    bs: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let mut out = Vec::with_capacity(mels.len());
    for chunk in mels.chunks(bs.max(1)) {
        let batch = encs
            .encode_mels_batch(chunk)
            .map_err(|e| format!("audio batch encode failed: {e}"))?
            .ok_or_else(|| "audio encoder missing".to_string())?;
        out.extend(batch);
    }
    Ok(out)
}

fn encode_text_sentences(
    ctx_enc: Option<&ContextualTextEncoder>,
    grounding: Option<&ConceptualGroundingModel>,
    word_lookup: &HashMap<String, Vec<f32>>,
    texts: &[String],
    device: &Device,
) -> Result<Vec<Vec<f32>>, String> {
    if let Some(enc) = ctx_enc {
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(128) {
            let v = chunk.to_vec();
            let embs = enc
                .encode_vis_sentences_with_lookup(
                    &v,
                    |w| word_lookup.get(w).map(Vec::as_slice),
                    device,
                )
                .map_err(|e| format!("contextual text encode failed: {e}"))?;
            out.extend(embs);
        }
        return Ok(out);
    }
    if let Some(gm) = grounding {
        let flat = encode_raw_glosses_matrix(gm, texts, device)
            .map_err(|e| format!("grounding encode failed: {e}"))?;
        return Ok(flat
            .as_chunks::<DEFAULT_CONCEPT_DIM>()
            .0
            .iter()
            .map(|r| r.to_vec())
            .collect());
    }
    Err("no text or grounding encoder available".to_string())
}

fn recall_at_k(queries: &[Vec<f32>], targets: &[Vec<f32>]) -> (f32, f32) {
    let n = queries.len().min(targets.len());
    if n < 2 {
        return (0.0, 0.0);
    }
    let mut h5 = 0usize;
    let mut h10 = 0usize;
    for i in 0..n {
        let q = &queries[i];
        let tgt = cosine_similarity(q, &targets[i]);
        let higher = targets[..n]
            .iter()
            .filter(|t| cosine_similarity(q, t) > tgt + 1e-6)
            .count();
        if higher < 5 {
            h5 += 1;
        }
        if higher < 10 {
            h10 += 1;
        }
    }
    (h5 as f32 / n as f32, h10 as f32 / n as f32)
}

fn load_grounding_model(
    ckpt_dir: &Path,
    device: &Device,
) -> Option<ConceptualGroundingModel> {
    let path = ckpt_dir.join(format!("grounding_{DEFAULT_CONCEPT_DIM}d.bpk"));
    if !path.is_file() {
        return None;
    }
    let gm = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, device);
    gm.load_checkpoint(&path).ok()
}

fn load_ctx_text(
    ckpt_dir: &Path,
    device: &Device,
) -> Option<ContextualTextEncoder> {
    let path = ckpt_dir.join(format!("contextual_text_{DEFAULT_CONCEPT_DIM}d.bpk"));
    if !path.is_file() {
        return None;
    }
    ContextualTextEncoder::new(&ContextualTextConfig::for_dim(DEFAULT_CONCEPT_DIM), device)
        .load_checkpoint(&path)
        .ok()
}

fn build_word_lookup_from_live_session() -> HashMap<String, Vec<f32>> {
    let mem_path = Path::new("data/sessions/live/memory.cbor");
    if mem_path.is_file() {
        if let Ok(mem) = AssociativeMemory::load_cbor(mem_path) {
            return build_word_embedding_lookup(&mem);
        }
    }
    HashMap::new()
}

fn run_multislot_probe(cache: Option<&HostFusionHygieneCache>) -> Result<MultiSlotProbeReport, String> {
    let dim = 64usize;
    let dev = Device::default();
    let cfg = WorkspaceConfig::core_v3(dim);
    // Construct ONE WorkspaceModel and clone it so squashed vs multi-slot comparisons share
    // identical weights (zero random-init noise).
    let shared_model = WorkspaceModel::new(&cfg, &dev);
    let make_engine = || {
        let model = shared_model.clone();
        let mem = AssociativeMemory::new(dim);
        let mut eng = CognitiveEngine::new(model, mem, cfg.clone(), dev.clone());
        if let Some(c) = cache.filter(|c| c.dim == dim) {
            eng.set_fusion_hygiene(Some(c.clone()));
        }
        eng
    };

    let v_a: Vec<f32> = l2_normalize(&(0..dim).map(|i| ((i as f32) * 0.17).sin()).collect::<Vec<_>>());
    let v_b: Vec<f32> = l2_normalize(&(0..dim).map(|i| ((i as f32) * 0.43).cos()).collect::<Vec<_>>());
    let slot_1: Vec<f32> = l2_normalize(&(0..dim).map(|i| ((i as f32) * 0.71).sin()).collect::<Vec<_>>());
    let slot_2: Vec<f32> = l2_normalize(&(0..dim).map(|i| ((i as f32) * 0.89).cos()).collect::<Vec<_>>());
    let a_shared: Vec<f32> = l2_normalize(&(0..dim).map(|i| ((i as f32) * 0.23).cos()).collect::<Vec<_>>());

    // Squashed single-vector comparison
    let mut eng_sq_1 = make_engine();
    let sq_1 = SensoryFrame {
        modality: ModalityId::vision(),
        embedding: v_a.clone(),
        raw_features: None,
        text: None,
        salience: 1.0,
        source_summary: None,
        is_imagination: false,
        slots: Vec::new(),
    };
    let sq_2 = SensoryFrame {
        modality: ModalityId::audio(),
        embedding: a_shared.clone(),
        raw_features: None,
        text: None,
        salience: 1.0,
        source_summary: None,
        is_imagination: false,
        slots: Vec::new(),
    };
    eng_sq_1
        .step(SensoryInput::MultiFrame(vec![sq_1, sq_2.clone()]))
        .map_err(|e| format!("multislot sq1 step failed: {e}"))?;
    let state_sq_1 = eng_sq_1.cached_slots_flat().to_vec();

    let mut eng_sq_2 = make_engine();
    let sq_1b = SensoryFrame {
        modality: ModalityId::vision(),
        embedding: v_b.clone(),
        raw_features: None,
        text: None,
        salience: 1.0,
        source_summary: None,
        is_imagination: false,
        slots: Vec::new(),
    };
    eng_sq_2
        .step(SensoryInput::MultiFrame(vec![sq_1b, sq_2]))
        .map_err(|e| format!("multislot sq2 step failed: {e}"))?;
    let state_sq_2 = eng_sq_2.cached_slots_flat().to_vec();
    let squashed_sep_cos_dist = (1.0 - cosine_similarity(&state_sq_1, &state_sq_2)).max(0.0);

    // Multi-slot Plane-1 comparison (extra grounded slots attached)
    let mut eng_ms_1 = make_engine();
    let ms_1 = SensoryFrame {
        modality: ModalityId::vision(),
        embedding: v_a,
        raw_features: None,
        text: None,
        salience: 1.0,
        source_summary: None,
        is_imagination: false,
        slots: vec![slot_1.clone(), slot_2.clone()],
    };
    let ms_a = SensoryFrame {
        modality: ModalityId::audio(),
        embedding: a_shared.clone(),
        raw_features: None,
        text: None,
        salience: 1.0,
        source_summary: None,
        is_imagination: false,
        slots: vec![slot_1.clone()],
    };
    eng_ms_1
        .step(SensoryInput::MultiFrame(vec![ms_1, ms_a.clone()]))
        .map_err(|e| format!("multislot ms1 step failed: {e}"))?;
    let state_ms_1 = eng_ms_1.cached_slots_flat().to_vec();

    let mut eng_ms_2 = make_engine();
    let ms_1b = SensoryFrame {
        modality: ModalityId::vision(),
        embedding: v_b,
        raw_features: None,
        text: None,
        salience: 1.0,
        source_summary: None,
        is_imagination: false,
        slots: vec![slot_2, slot_1],
    };
    eng_ms_2
        .step(SensoryInput::MultiFrame(vec![ms_1b, ms_a]))
        .map_err(|e| format!("multislot ms2 step failed: {e}"))?;
    let state_ms_2 = eng_ms_2.cached_slots_flat().to_vec();
    let multislot_sep_cos_dist = (1.0 - cosine_similarity(&state_ms_1, &state_ms_2)).max(0.0);

    // Idle drift check (max finite slot delta after warmup)
    let mut eng_idle = make_engine();
    for _ in 0..10 {
        eng_idle
            .step(SensoryInput::Idle)
            .map_err(|e| format!("idle warmup step failed: {e}"))?;
    }
    let mut prev_idle = eng_idle.cached_slots_flat().to_vec();
    let mut idle_max_drift = 0.0f32;
    for _ in 0..10 {
        eng_idle
            .step(SensoryInput::Idle)
            .map_err(|e| format!("idle step failed: {e}"))?;
        let cur = eng_idle.cached_slots_flat();
        let d = prev_idle
            .iter()
            .zip(cur.iter())
            .map(|(&a, &b)| (b - a).abs())
            .fold(0.0f32, f32::max);
        idle_max_drift = idle_max_drift.max(d);
        prev_idle = cur.to_vec();
    }

    Ok(MultiSlotProbeReport {
        squashed_sep_cos_dist,
        multislot_sep_cos_dist,
        idle_max_drift,
    })
}

pub(crate) fn run_bench_m119(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let mut baseline = false;
    let mut ckpt_override: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--baseline" => baseline = true,
            "--ckpt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    ckpt_override = Some(PathBuf::from(v));
                }
            }
            "--json" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    json_out = Some(PathBuf::from(v));
                }
            }
            other => return Err(format!("unknown bench m119 flag: {other}")),
        }
        i += 1;
    }

    let (device, desc) = init_gpu_device()?;
    let infer_dev = device.without_autodiff();
    println!("=== M119 Multi-Encoder Fusion Hygiene Benchmark ({desc}) ===");

    let ckpt_dir = PathBuf::from("data/checkpoints");
    let fh_cache: Option<HostFusionHygieneCache> = if baseline {
        None
    } else if let Some(ref p) = ckpt_override {
        HostFusionHygieneCache::load_from_checkpoint(p, &infer_dev)
            .map_err(|e| format!("failed loading fusion hygiene ckpt {}: {e}", p.display()))?
    } else {
        HostFusionHygieneCache::load_from_checkpoint(&ckpt_dir, &infer_dev)
            .map_err(|e| format!("failed loading default fusion hygiene ckpt: {e}"))?
    };

    let label = if baseline {
        "step0_naive_baseline".to_string()
    } else if let Some(ref p) = ckpt_override {
        p.display().to_string()
    } else if fh_cache.is_some() {
        "default_promoted".to_string()
    } else {
        "fallback_rmsnorm_alpha1".to_string()
    };

    let alpha_gains = fh_cache
        .as_ref()
        .map(|c| c.alpha_gains.clone())
        .unwrap_or_else(|| vec![1.0, 1.0, 1.0]);

    let encs = NeuralPerceptualEncoders::load_from_checkpoint_dir(
        &ckpt_dir,
        DEFAULT_CONCEPT_DIM,
        &infer_dev,
    );
    let grounding = load_grounding_model(&ckpt_dir, &infer_dev);
    let ctx_text = load_ctx_text(&ckpt_dir, &infer_dev);
    let word_lookup = build_word_lookup_from_live_session();

    let eval_dir = neuroaxis_ingest::resolve_eval_dir(Path::new("data"));
    let coco_dir = eval_dir.join("coco2017");
    let esc_dir = eval_dir.join("esc50");
    let sc_dir = eval_dir.join("speech_commands_v2");

    let mut norm_audit = Vec::new();
    let mut coco_vis_embs: Vec<Vec<f32>> = Vec::new();
    let mut coco_txt_embs: Vec<Vec<f32>> = Vec::new();
    let mut coco_gnd_embs: Vec<Vec<f32>> = Vec::new();

    if encs.has_vision() && coco_dir.is_dir() {
        if let Ok(ds) = CocoValDataset::load_coco_dir(&coco_dir, 300) {
            let recs: Vec<_> = ds.test.iter().take(256).collect();
            let chws: Vec<Vec<f32>> = recs.iter().map(|r| r.chw.clone()).collect();
            let caps: Vec<String> = recs
                .iter()
                .map(|r| r.captions.first().cloned().unwrap_or_default())
                .collect();
            coco_vis_embs = encode_chw_batches(&encs, &chws, 64)?;
            coco_txt_embs = encode_text_sentences(
                ctx_text.as_ref(),
                grounding.as_ref(),
                &word_lookup,
                &caps,
                &infer_dev,
            )?;
            if let Some(ref gm) = grounding {
                let flat = encode_raw_glosses_matrix(gm, &caps, &infer_dev)
                    .map_err(|e| format!("coco grounding encode: {e}"))?;
                coco_gnd_embs = flat
                    .as_chunks::<DEFAULT_CONCEPT_DIM>()
                    .0
                    .iter()
                    .map(|r| r.to_vec())
                    .collect();
            }
            norm_audit.push(compute_norm_stats("vision_coco", &coco_vis_embs[..coco_vis_embs.len().min(128)]));
            norm_audit.push(compute_norm_stats("text_coco", &coco_txt_embs[..coco_txt_embs.len().min(128)]));
            if !coco_gnd_embs.is_empty() {
                norm_audit.push(compute_norm_stats("grounding_coco", &coco_gnd_embs[..coco_gnd_embs.len().min(128)]));
            }
        }
    }

    let mut esc_aud_embs: Vec<Vec<f32>> = Vec::new();
    let mut esc_txt_embs: Vec<Vec<f32>> = Vec::new();
    if encs.has_audio() && esc_dir.is_dir() {
        if let Ok(ds) = Esc50Dataset::load_eval_only_dir(&esc_dir) {
            let recs: Vec<_> = ds.test.iter().take(200).collect();
            let mels: Vec<Vec<f32>> = recs.iter().map(|r| r.mel_40x64.clone()).collect();
            let caps: Vec<String> = recs
                .iter()
                .map(|r| {
                    let cat = ds.categories.get(r.target).map(String::as_str).unwrap_or("sound");
                    format!("{cat} sound acoustic audio")
                })
                .collect();
            esc_aud_embs = encode_mel_batches(&encs, &mels, 64)?;
            esc_txt_embs = if let Some(ref gm) = grounding {
                let flat = encode_raw_glosses_matrix(gm, &caps, &infer_dev)
                    .map_err(|e| format!("esc grounding encode: {e}"))?;
                flat.as_chunks::<DEFAULT_CONCEPT_DIM>()
                    .0
                    .iter()
                    .map(|r| r.to_vec())
                    .collect()
            } else {
                encode_text_sentences(ctx_text.as_ref(), None, &word_lookup, &caps, &infer_dev)?
            };
            norm_audit.push(compute_norm_stats("audio_esc50", &esc_aud_embs[..esc_aud_embs.len().min(128)]));
        }
    }

    if encs.has_audio() && sc_dir.is_dir() {
        if let Ok(sc) = SpeechCommandsDataset::load_eval_only_dir(&sc_dir, 4) {
            let mels: Vec<Vec<f32>> = sc.test.iter().take(128).map(|r| r.mel_40x64.clone()).collect();
            let sc_embs = encode_mel_batches(&encs, &mels, 64)?;
            norm_audit.push(compute_norm_stats("audio_speechcmd", &sc_embs));
        }
    }

    let min_mean = norm_audit
        .iter()
        .filter(|s| s.samples > 0 && s.mean_l2 > 1e-6)
        .map(|s| s.mean_l2)
        .fold(f32::INFINITY, f32::min);
    let max_mean = norm_audit
        .iter()
        .filter(|s| s.samples > 0)
        .map(|s| s.mean_l2)
        .fold(0.0f32, f32::max);
    let norm_ratio_max_over_min = if min_mean.is_finite() && min_mean > 1e-6 {
        max_mean / min_mean
    } else {
        1.0
    };

    // Scale-skew stress test (1x, 5x, 10x) on paired vision+text samples
    let mut scale_skew = Vec::new();
    let skew_n = coco_vis_embs.len().min(coco_txt_embs.len()).min(128);
    if skew_n > 0 {
        for &scale in &[1.0f32, 5.0, 10.0] {
            let mut naive_sum = 0.0f32;
            let mut hyg_sum = 0.0f32;
            for idx in 0..skew_n {
                let v = &coco_vis_embs[idx];
                let t = &coco_txt_embs[idx];
                let v_scaled: Vec<f32> = v.iter().map(|&x| x * scale).collect();
                let nb = l2_normalize(&v.iter().zip(t.iter()).map(|(&a, &b)| a + b).collect::<Vec<_>>());
                let ns = l2_normalize(&v_scaled.iter().zip(t.iter()).map(|(&a, &b)| a + b).collect::<Vec<_>>());
                naive_sum += cosine_similarity(&nb, &ns);

                let (hb, hs) = if let Some(ref c) = fh_cache {
                    (
                        c.fuse_streams(&[(STREAM_VISION, v), (STREAM_TEXT, t)]).z_shared,
                        c.fuse_streams(&[(STREAM_VISION, &v_scaled), (STREAM_TEXT, t)]).z_shared,
                    )
                } else {
                    (
                        fuse_streams_default(&[v, t], DEFAULT_CONCEPT_DIM),
                        fuse_streams_default(&[&v_scaled, t], DEFAULT_CONCEPT_DIM),
                    )
                };
                hyg_sum += cosine_similarity(&hb, &hs);
            }
            scale_skew.push(ScaleSkewRow {
                scale,
                naive_cos_retention: naive_sum / (skew_n as f32),
                hygiene_cos_retention: hyg_sum / (skew_n as f32),
            });
        }
    }

    // Missing-modality probe helper
    let eval_missing = |dataset: &str,
                        perc: &[Vec<f32>],
                        txt: &[Vec<f32>],
                        perc_stream: usize|
     -> Option<MissingModalityReport> {
        let n = perc.len().min(txt.len());
        if n < 10 {
            return None;
        }
        let mut full = Vec::with_capacity(n);
        let mut drop_txt = Vec::with_capacity(n);
        let mut drop_perc = Vec::with_capacity(n);
        for idx in 0..n {
            let p = &perc[idx];
            let t = &txt[idx];
            if let Some(ref c) = fh_cache {
                full.push(c.fuse_streams(&[(perc_stream, p), (STREAM_TEXT, t)]).z_shared);
                drop_txt.push(c.fuse_streams(&[(perc_stream, p)]).z_shared);
                drop_perc.push(c.fuse_streams(&[(STREAM_TEXT, t)]).z_shared);
            } else {
                full.push(l2_normalize(&p.iter().zip(t.iter()).map(|(&a, &b)| a + b).collect::<Vec<_>>()));
                drop_txt.push(l2_normalize(p));
                drop_perc.push(l2_normalize(t));
            }
        }
        let target_ref: Vec<Vec<f32>> = (0..n)
            .map(|idx| {
                if idx < coco_gnd_embs.len() && dataset == "coco_val2017" {
                    l2_normalize(&coco_gnd_embs[idx])
                } else {
                    l2_normalize(&txt[idx])
                }
            })
            .collect();
        let (full_r5, full_r10) = recall_at_k(&full, &target_ref);
        let (dt_r5, dt_r10) = recall_at_k(&drop_txt, &target_ref);
        let (dp_r5, dp_r10) = recall_at_k(&drop_perc, &target_ref);
        let dt_cos = full
            .iter()
            .zip(drop_txt.iter())
            .map(|(a, b)| cosine_similarity(a, b))
            .sum::<f32>()
            / (n as f32);
        let dp_cos = full
            .iter()
            .zip(drop_perc.iter())
            .map(|(a, b)| cosine_similarity(a, b))
            .sum::<f32>()
            / (n as f32);
        Some(MissingModalityReport {
            dataset: dataset.to_string(),
            samples: n,
            full_r5,
            full_r10,
            drop_text_cos_to_full: dt_cos,
            drop_text_r5: dt_r5,
            drop_text_r10: dt_r10,
            drop_perc_cos_to_full: dp_cos,
            drop_perc_r5: dp_r5,
            drop_perc_r10: dp_r10,
        })
    };

    let coco_missing_modality = eval_missing("coco_val2017", &coco_vis_embs, &coco_txt_embs, STREAM_VISION);
    let esc50_missing_modality = eval_missing("esc50_fold5", &esc_aud_embs, &esc_txt_embs, STREAM_AUDIO);

    // z_shared / z_private decorrelation & private-residual reconstruction across COCO + ESC-50 (n=260).
    let decorrelation = if let Some(ref c) = fh_cache {
        let coco_n = coco_vis_embs.len().min(coco_txt_embs.len());
        let esc_n = esc_aud_embs.len().min(esc_txt_embs.len());
        if coco_n + esc_n >= 8 {
            let mut z_s = Vec::with_capacity(coco_n + esc_n);
            let mut z_p = Vec::with_capacity(coco_n + esc_n);
            let mut sse = 0.0f64;
            let mut sst = 0.0f64;
            for idx in 0..coco_n {
                let v = &coco_vis_embs[idx];
                let t = &coco_txt_embs[idx];
                let out = c.fuse_streams(&[(STREAM_VISION, v), (STREAM_TEXT, t)]);
                let zp_v = out
                    .z_privates
                    .iter()
                    .find(|(k, _)| *k == STREAM_VISION)
                    .map(|(_, vec)| vec.clone())
                    .unwrap_or_else(|| vec![0.0; c.private_dim]);
                let xn = rms_normalize_slice(v, c.eps);
                let dot: f32 = xn.iter().zip(out.z_shared.iter()).map(|(&a, &b)| a * b).sum();
                let res: Vec<f32> = xn
                    .iter()
                    .zip(out.z_shared.iter())
                    .map(|(&a, &b)| a - dot * b)
                    .collect();
                let pred = c.decode_private(&zp_v);
                for (&r, &p) in res.iter().zip(pred.iter()) {
                    let e = f64::from(r - p);
                    sse += e * e;
                    sst += f64::from(r) * f64::from(r);
                }
                z_s.push(out.z_shared);
                z_p.push(zp_v);
            }
            for idx in 0..esc_n {
                let a = &esc_aud_embs[idx];
                let t = &esc_txt_embs[idx];
                let out = c.fuse_streams(&[(STREAM_AUDIO, a), (STREAM_TEXT, t)]);
                let zp_a = out
                    .z_privates
                    .iter()
                    .find(|(k, _)| *k == STREAM_AUDIO)
                    .map(|(_, vec)| vec.clone())
                    .unwrap_or_else(|| vec![0.0; c.private_dim]);
                let xn = rms_normalize_slice(a, c.eps);
                let dot: f32 = xn.iter().zip(out.z_shared.iter()).map(|(&a, &b)| a * b).sum();
                let res: Vec<f32> = xn
                    .iter()
                    .zip(out.z_shared.iter())
                    .map(|(&a, &b)| a - dot * b)
                    .collect();
                let pred = c.decode_private(&zp_a);
                for (&r, &p) in res.iter().zip(pred.iter()) {
                    let e = f64::from(r - p);
                    sse += e * e;
                    sst += f64::from(r) * f64::from(r);
                }
                z_s.push(out.z_shared);
                z_p.push(zp_a);
            }
            let (mac, frob) = mean_abs_cross_corr(&z_s, &z_p);
            let r2 = if sst > 1e-8 {
                (1.0 - sse / sst) as f32
            } else {
                0.0
            };
            Some(DecorrReport {
                samples: coco_n + esc_n,
                mean_abs_corr: mac,
                cross_cov_frob: frob,
                private_recon_r2: r2,
            })
        } else {
            None
        }
    } else {
        // Unfactorized baseline across COCO + ESC-50 (n=260): z_shared and raw stream share correlation.
        let coco_n = coco_vis_embs.len().min(coco_txt_embs.len());
        let esc_n = esc_aud_embs.len().min(esc_txt_embs.len());
        if coco_n + esc_n >= 8 {
            let mut z_s = Vec::with_capacity(coco_n + esc_n);
            let mut z_p = Vec::with_capacity(coco_n + esc_n);
            for idx in 0..coco_n {
                z_s.push(l2_normalize(
                    &coco_vis_embs[idx]
                        .iter()
                        .zip(coco_txt_embs[idx].iter())
                        .map(|(&a, &b)| a + b)
                        .collect::<Vec<_>>(),
                ));
                z_p.push(coco_vis_embs[idx][..128.min(coco_vis_embs[idx].len())].to_vec());
            }
            for idx in 0..esc_n {
                z_s.push(l2_normalize(
                    &esc_aud_embs[idx]
                        .iter()
                        .zip(esc_txt_embs[idx].iter())
                        .map(|(&a, &b)| a + b)
                        .collect::<Vec<_>>(),
                ));
                z_p.push(esc_aud_embs[idx][..128.min(esc_aud_embs[idx].len())].to_vec());
            }
            let (mac, frob) = mean_abs_cross_corr(&z_s, &z_p);
            Some(DecorrReport {
                samples: coco_n + esc_n,
                mean_abs_corr: mac,
                cross_cov_frob: frob,
                private_recon_r2: 0.0,
            })
        } else {
            None
        }
    };

    let multislot_probe = run_multislot_probe(fh_cache.as_ref())?;
    let elapsed_secs = t0.elapsed().as_secs_f32();

    let report = M119BenchReport {
        label,
        checkpoint: ckpt_override.map(|p| p.display().to_string()),
        alpha_gains,
        norm_audit,
        norm_ratio_max_over_min,
        scale_skew,
        coco_missing_modality,
        esc50_missing_modality,
        decorrelation,
        multislot_probe,
        elapsed_secs,
    };

    println!("\nLabel: {}", report.label);
    println!("Alpha gains (V/A/T): {:?}", report.alpha_gains);
    println!("Norm ratio (max/min): {:.4}", report.norm_ratio_max_over_min);
    for s in &report.norm_audit {
        println!(
            "  {:16} n={:3} mean_l2={:.4} std={:.4} mean_rms={:.4} [min={:.4}, max={:.4}]",
            s.name, s.samples, s.mean_l2, s.std_l2, s.mean_rms, s.min_l2, s.max_l2
        );
    }
    for row in &report.scale_skew {
        println!(
            "  Scale skew {:4.1}x : naive_cos={:.4} | hygiene_cos={:.4}",
            row.scale, row.naive_cos_retention, row.hygiene_cos_retention
        );
    }
    if let Some(ref m) = report.coco_missing_modality {
        println!(
            "  COCO missing (n={}): full R@5={:.2}% R@10={:.2}% | drop_txt cos={:.4} R@5={:.2}% R@10={:.2}% | drop_vis cos={:.4} R@5={:.2}% R@10={:.2}%",
            m.samples,
            m.full_r5 * 100.0,
            m.full_r10 * 100.0,
            m.drop_text_cos_to_full,
            m.drop_text_r5 * 100.0,
            m.drop_text_r10 * 100.0,
            m.drop_perc_cos_to_full,
            m.drop_perc_r5 * 100.0,
            m.drop_perc_r10 * 100.0
        );
    }
    if let Some(ref m) = report.esc50_missing_modality {
        println!(
            "  ESC-50 missing (n={}): full R@5={:.2}% R@10={:.2}% | drop_txt cos={:.4} R@5={:.2}% R@10={:.2}% | drop_aud cos={:.4} R@5={:.2}% R@10={:.2}%",
            m.samples,
            m.full_r5 * 100.0,
            m.full_r10 * 100.0,
            m.drop_text_cos_to_full,
            m.drop_text_r5 * 100.0,
            m.drop_text_r10 * 100.0,
            m.drop_perc_cos_to_full,
            m.drop_perc_r5 * 100.0,
            m.drop_perc_r10 * 100.0
        );
    }
    if let Some(ref d) = report.decorrelation {
        println!(
            "  Decorrelation (n={}): mean_abs_corr={:.4} frob={:.4} private_recon_r2={:.4}",
            d.samples, d.mean_abs_corr, d.cross_cov_frob, d.private_recon_r2
        );
    }
    println!(
        "  Multi-slot probe: squashed_sep={:.4} multislot_sep={:.4} idle_max_drift={:.6}",
        report.multislot_probe.squashed_sep_cos_dist,
        report.multislot_probe.multislot_sep_cos_dist,
        report.multislot_probe.idle_max_drift
    );
    println!("Elapsed: {:.2}s", report.elapsed_secs);

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let body = serde_json::to_string_pretty(&report).map_err(|e| format!("json ser: {e}"))?;
        fs::write(&out_path, body).map_err(|e| format!("write {}: {e}", out_path.display()))?;
        println!("Saved JSON report: {}", out_path.display());
    }
    Ok(())
}

struct PairedSample {
    vision: Option<Vec<f32>>,
    audio: Option<Vec<f32>>,
    text: Vec<f32>,
    anchor: Vec<f32>,
}

fn pack_batch(
    samples: &[PairedSample],
    indices: &[usize],
    dim: usize,
    device: &Device,
) -> (
    Vec<Option<Tensor<2>>>,
    Tensor<2>,
    Tensor<2>,
    Vec<f32>,
) {
    let b = indices.len();
    let mut v_buf = vec![0.0f32; b * dim];
    let mut a_buf = vec![0.0f32; b * dim];
    let mut t_buf = vec![0.0f32; b * dim];
    let mut anc_buf = vec![0.0f32; b * dim];
    let mut present = vec![0.0f32; b * 3];

    for (row, &idx) in indices.iter().enumerate() {
        let s = &samples[idx];
        let off = row * dim;
        if let Some(ref v) = s.vision {
            v_buf[off..off + dim].copy_from_slice(v);
            present[row * 3 + STREAM_VISION] = 1.0;
        }
        if let Some(ref a) = s.audio {
            a_buf[off..off + dim].copy_from_slice(a);
            present[row * 3 + STREAM_AUDIO] = 1.0;
        }
        t_buf[off..off + dim].copy_from_slice(&s.text);
        present[row * 3 + STREAM_TEXT] = 1.0;
        anc_buf[off..off + dim].copy_from_slice(&s.anchor);
    }

    let streams = vec![
        Some(Tensor::<2>::from_data(TensorData::new(v_buf, [b, dim]), device)),
        Some(Tensor::<2>::from_data(TensorData::new(a_buf, [b, dim]), device)),
        Some(Tensor::<2>::from_data(TensorData::new(t_buf, [b, dim]), device)),
    ];
    let anchor = Tensor::<2>::from_data(TensorData::new(anc_buf, [b, dim]), device);
    let present_t = Tensor::<2>::from_data(TensorData::new(present.clone(), [b, 3]), device);
    (streams, anchor, present_t, present)
}

pub(crate) fn run_train_fusion_hygiene(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let mut dropout_p: f32 = 0.20;
    let mut epochs: usize = 30;
    let mut batch_size: usize = 128;
    let mut lr: f64 = 1e-3;
    let mut seed: u64 = 42;
    let mut max_flickr: usize = 4000;
    let mut max_sc_per_class: usize = 40;
    let mut out_dir = PathBuf::from("data/checkpoints_research/m119_candidate");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dropout" => {
                i += 1;
                dropout_p = args
                    .get(i)
                    .ok_or("missing --dropout value")?
                    .parse()
                    .map_err(|_| "invalid --dropout")?;
            }
            "--epochs" => {
                i += 1;
                epochs = args
                    .get(i)
                    .ok_or("missing --epochs value")?
                    .parse()
                    .map_err(|_| "invalid --epochs")?;
            }
            "--batch-size" => {
                i += 1;
                batch_size = args
                    .get(i)
                    .ok_or("missing --batch-size value")?
                    .parse()
                    .map_err(|_| "invalid --batch-size")?;
            }
            "--lr" => {
                i += 1;
                lr = args
                    .get(i)
                    .ok_or("missing --lr value")?
                    .parse()
                    .map_err(|_| "invalid --lr")?;
            }
            "--seed" => {
                i += 1;
                seed = args
                    .get(i)
                    .ok_or("missing --seed value")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            "--max-flickr" => {
                i += 1;
                max_flickr = args
                    .get(i)
                    .ok_or("missing --max-flickr value")?
                    .parse()
                    .map_err(|_| "invalid --max-flickr")?;
            }
            "--max-sc-per-class" => {
                i += 1;
                max_sc_per_class = args
                    .get(i)
                    .ok_or("missing --max-sc-per-class value")?
                    .parse()
                    .map_err(|_| "invalid --max-sc-per-class")?;
            }
            "--out" => {
                i += 1;
                out_dir = PathBuf::from(args.get(i).ok_or("missing --out value")?);
            }
            other => return Err(format!("unknown train fusion-hygiene flag: {other}")),
        }
        i += 1;
    }

    let (base_device, desc) = init_gpu_device()?;
    let device = base_device.clone().autodiff();
    let infer_dev = base_device.without_autodiff();
    println!(
        "=== M119 Training FusionHygieneAdapter ({desc}, dtype=f32) ==="
    );
    println!(
        "Config: dropout_p={dropout_p:.2} epochs={epochs} bs={batch_size} lr={lr:.2e} seed={seed} out={}",
        out_dir.display()
    );

    let ckpt_dir = PathBuf::from("data/checkpoints");
    let train_root = PathBuf::from("data/train");

    let encs = NeuralPerceptualEncoders::load_from_checkpoint_dir(
        &ckpt_dir,
        DEFAULT_CONCEPT_DIM,
        &infer_dev,
    );
    let grounding = load_grounding_model(&ckpt_dir, &infer_dev)
        .ok_or_else(|| "missing grounding_512d.bpk".to_string())?;
    let ctx_text = load_ctx_text(&ckpt_dir, &infer_dev);
    let word_lookup = build_word_lookup_from_live_session();

    let mut train_samples: Vec<PairedSample> = Vec::new();
    let mut val_samples: Vec<PairedSample> = Vec::new();

    // 1. Vision+Text from Flickr30k train/val (strictly train_root; never COCO val2017 / SugarCrepe).
    if encs.has_vision() && train_root.join("flickr30k").is_dir() {
        let fl = Flickr30kDataset::load(&train_root, max_flickr, 256, 0)
            .map_err(|e| format!("Flickr30k load failed: {e}"))?;
        let push_fl = |recs: &[neuroaxis_workspace::neural_encoders::FlickrImageRecord],
                       dst: &mut Vec<PairedSample>|
         -> Result<(), String> {
            if recs.is_empty() {
                return Ok(());
            }
            let area = 128usize * 128usize;
            let mean = [0.481f32, 0.458, 0.408];
            let std = [0.268f32, 0.261, 0.276];
            let chws: Vec<Vec<f32>> = recs
                .iter()
                .map(|r| {
                    let mut chw = vec![0.0f32; 3 * area];
                    let px_n = area.min(r.rgb_u8.len() / 3);
                    for p in 0..px_n {
                        let base = p * 3;
                        chw[p] = (r.rgb_u8[base] as f32 / 255.0 - mean[0]) / std[0];
                        chw[area + p] = (r.rgb_u8[base + 1] as f32 / 255.0 - mean[1]) / std[1];
                        chw[2 * area + p] = (r.rgb_u8[base + 2] as f32 / 255.0 - mean[2]) / std[2];
                    }
                    chw
                })
                .collect();
            let caps: Vec<String> = recs
                .iter()
                .map(|r| r.captions.first().cloned().unwrap_or_default())
                .collect();
            let vis = encode_chw_batches(&encs, &chws, 64)?;
            let txt = encode_text_sentences(
                ctx_text.as_ref(),
                Some(&grounding),
                &word_lookup,
                &caps,
                &infer_dev,
            )?;
            for (v, t) in vis.into_iter().zip(txt) {
                let anc = fuse_streams_default(&[&v, &t], DEFAULT_CONCEPT_DIM);
                dst.push(PairedSample {
                    vision: Some(v),
                    audio: None,
                    text: t,
                    anchor: anc,
                });
            }
            Ok(())
        };
        push_fl(&fl.train, &mut train_samples)?;
        push_fl(&fl.val, &mut val_samples)?;
        println!(
            "Loaded Flickr30k: train={} val={}",
            fl.train.len(),
            fl.val.len()
        );
    }

    // 2. Audio+Text from ESC-50 (Folds 1..3 train / Fold 4 val; Fold 5 excluded!).
    if encs.has_audio() && train_root.join("esc50").is_dir() {
        let esc = Esc50Dataset::load_train_val(&train_root)
            .map_err(|e| format!("ESC-50 train_val load failed: {e}"))?;
        let push_esc = |recs: &[neuroaxis_workspace::Esc50ClipRecord],
                        dst: &mut Vec<PairedSample>|
         -> Result<(), String> {
            if recs.is_empty() {
                return Ok(());
            }
            let mels: Vec<Vec<f32>> = recs.iter().map(|r| r.mel_40x64.clone()).collect();
            let caps: Vec<String> = recs
                .iter()
                .map(|r| {
                    let cat = esc.categories.get(r.target).map(String::as_str).unwrap_or("sound");
                    format!("{cat} sound acoustic audio")
                })
                .collect();
            let aud = encode_mel_batches(&encs, &mels, 64)?;
            let gnd_flat = encode_raw_glosses_matrix(&grounding, &caps, &infer_dev)
                .map_err(|e| format!("esc grounding encode: {e}"))?;
            for (idx, a) in aud.into_iter().enumerate() {
                let off = idx * DEFAULT_CONCEPT_DIM;
                let t = gnd_flat[off..off + DEFAULT_CONCEPT_DIM].to_vec();
                let anc = fuse_streams_default(&[&a, &t], DEFAULT_CONCEPT_DIM);
                dst.push(PairedSample {
                    vision: None,
                    audio: Some(a),
                    text: t,
                    anchor: anc,
                });
            }
            Ok(())
        };
        let (esc_tr, esc_vl): (Vec<_>, Vec<_>) = esc
            .train
            .iter()
            .cloned()
            .partition(|r| r.fold != 4);
        push_esc(&esc_tr, &mut train_samples)?;
        push_esc(&esc_vl, &mut val_samples)?;
        println!(
            "Loaded ESC-50 (Folds 1..4): train={} val={}",
            esc_tr.len(),
            esc_vl.len()
        );
    }

    // 3. Audio+Text from Speech Commands v2 (train/val only; test excluded!).
    if encs.has_audio() && train_root.join("speech_commands_v2").is_dir() {
        let sc = SpeechCommandsDataset::load_train_val(&train_root, max_sc_per_class, 10)
            .map_err(|e| format!("SpeechCmd train_val load failed: {e}"))?;
        let push_sc = |recs: &[neuroaxis_workspace::SpeechCommandRecord],
                       dst: &mut Vec<PairedSample>|
         -> Result<(), String> {
            if recs.is_empty() {
                return Ok(());
            }
            let mels: Vec<Vec<f32>> = recs.iter().map(|r| r.mel_40x64.clone()).collect();
            let caps: Vec<String> = recs
                .iter()
                .map(|r| {
                    let w = sc.categories.get(r.target).map(String::as_str).unwrap_or("word");
                    format!("spoken word {w} speech voice audio command")
                })
                .collect();
            let aud = encode_mel_batches(&encs, &mels, 64)?;
            let gnd_flat = encode_raw_glosses_matrix(&grounding, &caps, &infer_dev)
                .map_err(|e| format!("sc grounding encode: {e}"))?;
            for (idx, a) in aud.into_iter().enumerate() {
                let off = idx * DEFAULT_CONCEPT_DIM;
                let t = gnd_flat[off..off + DEFAULT_CONCEPT_DIM].to_vec();
                let anc = fuse_streams_default(&[&a, &t], DEFAULT_CONCEPT_DIM);
                dst.push(PairedSample {
                    vision: None,
                    audio: Some(a),
                    text: t,
                    anchor: anc,
                });
            }
            Ok(())
        };
        let mut sc_tr = Vec::new();
        let mut sc_vl = Vec::new();
        for (idx, rec) in sc.train.iter().cloned().enumerate() {
            if idx % 10 == 0 {
                sc_vl.push(rec);
            } else {
                sc_tr.push(rec);
            }
        }
        push_sc(&sc_tr, &mut train_samples)?;
        push_sc(&sc_vl, &mut val_samples)?;
        println!(
            "Loaded SpeechCmd (train/internal-val): train={} val={}",
            sc_tr.len(),
            sc_vl.len()
        );
    }

    if train_samples.len() < batch_size.min(32) {
        return Err(format!(
            "insufficient paired training samples ({}) for fusion-hygiene",
            train_samples.len()
        ));
    }

    let cfg = FusionHygieneConfig {
        dim: DEFAULT_CONCEPT_DIM,
        branch_dropout_p: dropout_p,
        ..Default::default()
    };
    let mut model = FusionHygieneAdapter::new(&cfg, &device);
    let mut optim = AdamWConfig::new().with_weight_decay(1e-4).init();
    println!("FusionHygieneAdapter params: {}", model.param_count());

    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let ckpt_path = out_dir.join(FUSION_HYGIENE_CKPT_BASENAME);
    let meta_path = out_dir.join(FUSION_HYGIENE_META_BASENAME);

    let mut best_val = f32::INFINITY;
    let mut order: Vec<usize> = (0..train_samples.len()).collect();
    let val_indices: Vec<usize> = (0..val_samples.len()).collect();

    for ep in 1..=epochs {
        // Deterministic Fisher-Yates shuffle
        let mut s = seed.wrapping_add((ep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for idx in (1..order.len()).rev() {
            s = s.wrapping_add(0xBF58_476D_1CE4_E5B9);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let j = (z as usize) % (idx + 1);
            order.swap(idx, j);
        }

        let frac = (ep.saturating_sub(1) as f64) / (epochs.max(1) as f64);
        let cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos()));

        let mut train_loss_sum = 0.0f32;
        let mut train_dec_sum = 0.0f32;
        let mut train_rec_sum = 0.0f32;
        let mut steps = 0usize;

        for (step_i, chunk) in order.chunks(batch_size.max(1)).enumerate() {
            if chunk.len() < 4 {
                continue;
            }
            let (streams, anchor, present_t, present_vec) =
                pack_batch(&train_samples, chunk, DEFAULT_CONCEPT_DIM, &device);
            let drop_vec = sample_branch_dropout_mask(
                &present_vec,
                chunk.len(),
                3,
                dropout_p,
                seed.wrapping_add((ep * 10_000 + step_i) as u64),
            );
            let drop_t = Tensor::<2>::from_data(TensorData::new(drop_vec, [chunk.len(), 3]), &device);
            let (loss, bd) = compute_fusion_hygiene_loss(
                &model,
                &cfg,
                &streams,
                &anchor,
                &present_t,
                &drop_t,
                seed.wrapping_add((ep * 1000 + step_i) as u64),
                &device,
            )
            .map_err(|e| format!("loss failed: {e}"))?;
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(cur_lr, model, grads);

            train_loss_sum += bd.total;
            train_dec_sum += bd.decorr;
            train_rec_sum += bd.private_recon;
            steps += 1;
        }

        // Validation loss (eval with full present mask — zero dropout).
        let mut val_loss_sum = 0.0f32;
        let mut val_steps = 0usize;
        if !val_indices.is_empty() {
            for chunk in val_indices.chunks(batch_size.max(1)) {
                if chunk.len() < 2 {
                    continue;
                }
                let (streams, anchor, present_t, _) =
                    pack_batch(&val_samples, chunk, DEFAULT_CONCEPT_DIM, &device);
                let (_, bd) = compute_fusion_hygiene_loss(
                    &model,
                    &cfg,
                    &streams,
                    &anchor,
                    &present_t,
                    &present_t,
                    seed + 999_999,
                    &device,
                )
                .map_err(|e| format!("val loss failed: {e}"))?;
                val_loss_sum += bd.total;
                val_steps += 1;
            }
        }
        let tr = train_loss_sum / (steps.max(1) as f32);
        let td = train_dec_sum / (steps.max(1) as f32);
        let trec = train_rec_sum / (steps.max(1) as f32);
        let vl = if val_steps > 0 {
            val_loss_sum / (val_steps as f32)
        } else {
            tr
        };
        if ep == 1 || ep % 5 == 0 || ep == epochs || vl < best_val {
            println!(
                "Epoch {:2}/{epochs} | lr={cur_lr:.2e} | train={tr:.4} (decorr={td:.4} recon={trec:.4}) | val={vl:.4}",
                ep
            );
        }
        if vl < best_val {
            best_val = vl;
            model
                .save_checkpoint(&ckpt_path)
                .map_err(|e| format!("save ckpt: {e}"))?;
            let meta = model
                .build_meta(&cfg, ep, seed, best_val)
                .map_err(|e| format!("build meta: {e}"))?;
            let body = serde_json::to_string_pretty(&meta).map_err(|e| format!("meta ser: {e}"))?;
            fs::write(&meta_path, body).map_err(|e| format!("write meta: {e}"))?;
        }
    }

    println!(
        "Done in {:.1}s | best_val={best_val:.4} | saved {}",
        t0.elapsed().as_secs_f32(),
        ckpt_path.display()
    );
    Ok(())
}
