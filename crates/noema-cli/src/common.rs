//! Shared GPU setup, flag parsing, and session/engine loading helpers for `noema-cli`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DeviceKind;
use noema_core::{CognitiveAction, DEFAULT_CONCEPT_DIM, EpochTelemetry, LanguageTag};
use noema_grounding::{
    ContextualTextConfig, ContextualTextEncoder, load_or_hydrate_cached_memory,
};
use noema_memory::seed_english_lexicon;
use noema_workspace::{
    ActiveInferencePolicy, CognitiveEngine, HostOutputRouterCache, HostSpeechDecoderCache,
    PolicyConfig, RimConfig, RimSpecialistBank, SleepPlasticityConfig, SyntacticFrameLearner,
    WorkspaceConfig, WorkspaceModel, load_live_session, load_session_neural_state_into_engine,
};

pub(crate) fn load_frame_learner_from_dir(ckpt_dir: &Path, dim: usize) -> Result<Option<SyntacticFrameLearner>, String> {
    let canonical = ckpt_dir.join(format!("frame_learner_{dim}d.json"));
    if canonical.is_file() {
        let fl = SyntacticFrameLearner::load_json(&canonical)
            .map_err(|e| format!("failed loading frame learner '{}': {e}", canonical.display()))?;
        return Ok(Some(fl));
    }
    Ok(None)
}

pub(crate) fn ckpt_name(base: &str, dim: usize) -> String {
    format!("{base}_{dim}d.bpk")
}


pub(crate) fn default_data_root() -> PathBuf {
    if let Ok(custom) = std::env::var("NOEMA_DATA_DIR") {
        return PathBuf::from(custom);
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("data"))
        .unwrap_or_else(|| PathBuf::from("data"))
}


pub(crate) fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> Result<usize, String> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value after {flag}"))?;
            return val
                .parse::<usize>()
                .map_err(|e| format!("invalid integer for {flag}: {e}"));
        }
        i += 1;
    }
    Ok(default)
}


pub(crate) fn parse_f32_flag(args: &[String], flag: &str, default: f32) -> Result<f32, String> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value after {flag}"))?;
            let parsed = val
                .parse::<f32>()
                .map_err(|e| format!("invalid float for {flag}: {e}"))?;
            if !parsed.is_finite() || parsed <= 0.0 {
                return Err(format!("{flag} must be a positive finite number"));
            }
            return Ok(parsed);
        }
        i += 1;
    }
    Ok(default)
}


pub(crate) fn read_sysfs_gib(path: &str) -> Option<f64> {
    let raw = fs::read_to_string(path).ok()?;
    let bytes: f64 = raw.trim().parse().ok()?;
    Some(bytes / (1024.0 * 1024.0 * 1024.0))
}


pub(crate) fn configure_training_dtype(device: &mut Device, use_bf16: bool) -> Result<&'static str, String> {
    let env_bf16 = std::env::var("NOEMA_TRAIN_DTYPE")
        .ok()
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("bf16"));
    if use_bf16 || env_bf16 {
        if !device.supports_dtype(burn::tensor::FloatDType::BF16) {
            return Err(format!(
                "--bf16 requested, but active device {device:?} does not support BF16 (on AMD Strix Halo, build with `--features rocm` and run with `BURN_DEVICE=rocm` inside `rocm-dev` with `rocwmma-devel` installed)"
            ));
        }
        device
            .configure(burn::tensor::FloatDType::BF16)
            .map_err(|e| format!("failed configuring BF16 on {device:?}: {e}"))?;
        println!("Active Training DType:   BF16 (rocWMMA tensor cores enabled)");
        Ok("bf16")
    } else {
        Ok("f32")
    }
}


pub(crate) fn init_strix_halo_gpu() -> Result<(Device, String), String> {
    let env_dev = std::env::var("BURN_DEVICE")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase());
    let use_rocm = matches!(env_dev.as_deref(), Some("rocm"))
        || (env_dev.is_none() && cfg!(feature = "rocm"));
    if use_rocm {
        let mut device = Device::default();
        let dtype_label = configure_training_dtype(&mut device, false)?;
        let desc = format!("ROCm/HIP | dtype={dtype_label} | device={device:?}");
        return Ok((device, desc));
    }
    let use_vulkan_spirv = matches!(env_dev.as_deref(), Some("vulkan"))
        || (env_dev.is_none() && cfg!(feature = "vulkan"));
    if use_vulkan_spirv {
        let mut device = Device::default();
        let dtype_label = configure_training_dtype(&mut device, false)?;
        let desc = format!("Vulkan/SPIR-V (CubeCL) | dtype={dtype_label} | device={device:?}");
        return Ok((device, desc));
    }
    match Device::wgpu_options()
        .device_kind(DeviceKind::IntegratedGpu(0))
        .init_with_setup()
    {
        Ok((device, setup)) => {
            let info = setup.adapter.get_info();
            let desc = format!(
                "{} | backend={:?} | type={:?} | driver={} ({})",
                info.name, info.backend, info.device_type, info.driver, info.driver_info
            );
            Ok((device, desc))
        }
        Err(first_err) => {
            let (device, setup) = Device::wgpu_options()
                .device_kind(DeviceKind::DefaultDevice)
                .init_with_setup()
                .map_err(|second_err| {
                    format!(
                        "failed to initialize WGPU GPU (IntegratedGpu(0): {first_err}; DefaultDevice: {second_err})"
                    )
                })?;
            let info = setup.adapter.get_info();
            let desc = format!(
                "{} | backend={:?} | type={:?} | driver={} ({})",
                info.name, info.backend, info.device_type, info.driver, info.driver_info
            );
            Ok((device, desc))
        }
    }
}


pub(crate) fn print_hardware_report(adapter_desc: &str) {
    println!("=== Hardware & WGPU/Vulkan Probe ===");
    if let Some(vram_gib) = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_total") {
        println!("GPU VRAM (sysfs card1):  {vram_gib:.2} GiB");
    }
    if let Some(gtt_gib) = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_gtt_total") {
        println!("GPU GTT  (sysfs card1):  {gtt_gib:.2} GiB");
    }
    println!("Active WGPU Adapter:     {adapter_desc}");
    println!();
}


pub(crate) fn build_warmup_sequences(mem: &noema_memory::AssociativeMemory) -> Vec<Vec<Vec<f32>>> {
    let en = LanguageTag::en();
    let sample_chains = [
        ["traveler", "walk", "beach", "ocean"],
        ["traveler", "enter", "forest", "tree"],
        ["traveler", "enter", "kitchen", "fridge"],
        ["traveler", "see", "river", "water"],
    ];

    let mut sequences = Vec::new();
    for chain in sample_chains {
        let mut seq = Vec::new();
        for word in chain {
            let hits = mem.resolve_lexeme(&en, word);
            if let Some(&(cid, _)) = hits.first() {
                if let Some(emb) = mem.concept_embedding_vec(cid) {
                    seq.push(emb);
                }
            }
        }
        if seq.len() >= 2 {
            sequences.push(seq);
        }
    }
    sequences
}


pub(crate) fn parse_string_flag(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value after {flag}"))?;
            return Ok(Some(val.clone()));
        }
        i += 1;
    }
    Ok(None)
}


pub(crate) fn load_engine_for_session(
    session_dir: &Path,
    use_starter: bool,
    max_concepts: usize,
    device: Device,
) -> Result<(CognitiveEngine, bool), String> {
    let data_root = default_data_root();
    let infer_device = device.clone().without_autodiff();
    let t_start = Instant::now();

    let loaded_session = load_live_session(session_dir)
        .map_err(|e| format!("failed loading session '{}': {e}", session_dir.display()))?;

    let (mem, opt_learner, resumed) = if let Some((mem, learner)) = loaded_session {
        println!(
            "Resumed saved live session from '{}' ({} concepts, {} synapses, {} episodes) in {:.2}s.",
            session_dir.display(),
            mem.concept_count(),
            mem.total_synapse_count(),
            mem.episode_count(),
            t_start.elapsed().as_secs_f64()
        );
        (mem, Some(learner), true)
    } else if use_starter {
        let mem = seed_english_lexicon(64);
        println!("Initialized 64d starter memory ({} concepts).", mem.concept_count());
        (mem, None, false)
    } else {
        let grounding_ckpt = data_root.join("checkpoints").join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        if grounding_ckpt.is_file() {
            let (mem, cache_hit) = load_or_hydrate_cached_memory(
                &data_root.join("cache"),
                &grounding_ckpt,
                max_concepts,
                &infer_device,
            )
            .map_err(|e| format!("cached hydration failed: {e}"))?;
            println!(
                "Hydrated {} WordNet {DEFAULT_CONCEPT_DIM}d concepts in {:.2}s ({}).",
                mem.concept_count(),
                t_start.elapsed().as_secs_f64(),
                if cache_hit {
                    "disk cache hit"
                } else {
                    "built disk cache"
                }
            );
            (mem, None, false)
        } else {
            let mem = seed_english_lexicon(64);
            println!(
            "No {}d checkpoints found; initialized 64d starter memory.",
            DEFAULT_CONCEPT_DIM
        );
            (mem, None, false)
        }
    };

    let dim = mem.dim();
    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_model = if dim == DEFAULT_CONCEPT_DIM {
        let p = data_root.join("checkpoints").join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM));
        if p.is_file() {
            WorkspaceModel::new(&ws_cfg, &infer_device)
                .load_checkpoint(&p)
                .map_err(|e| format!("failed loading workspace checkpoint: {e}"))?
        } else {
            WorkspaceModel::new(&ws_cfg, &infer_device)
        }
    } else {
        WorkspaceModel::new(&ws_cfg, &infer_device)
    };

    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, device);
    if dim == DEFAULT_CONCEPT_DIM {
        let rim_p = data_root.join("checkpoints").join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM));
        if rim_p.is_file() {
            let rim = RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_device)
                .load_checkpoint(&rim_p)
                .map_err(|e| format!("failed loading RIM checkpoint: {e}"))?;
            engine = engine.with_rim_bank(rim);
        }
        let pol_p = data_root.join("checkpoints").join(ckpt_name("policy", DEFAULT_CONCEPT_DIM));
        if pol_p.is_file() {
            let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &infer_device)
                .load_checkpoint(&pol_p)
                .map_err(|e| format!("failed loading policy checkpoint: {e}"))?;
            engine = engine.with_policy(pol);
        }
        let speech_p = data_root.join("checkpoints").join(ckpt_name("speech_decoder", DEFAULT_CONCEPT_DIM));
        if speech_p.is_file() {
            let dec = HostSpeechDecoderCache::load_checkpoint(&speech_p, dim, &infer_device)
                .map_err(|e| format!("failed loading speech decoder checkpoint: {e}"))?;
            engine = engine.with_speech_decoder(dec);
        }
        let router_p = data_root
            .join("checkpoints")
            .join(ckpt_name("output_router", DEFAULT_CONCEPT_DIM));
        if router_p.is_file() {
            let router = HostOutputRouterCache::load_checkpoint(&router_p, dim, &infer_device)
                .map_err(|e| format!("failed loading output router checkpoint: {e}"))?;
            engine = engine.with_output_router(router);
        }
        let ctx_text_p = data_root
            .join("checkpoints")
            .join(ckpt_name("contextual_text", DEFAULT_CONCEPT_DIM));
        if ctx_text_p.is_file() {
            if let Ok(ctx_enc) =
                ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_device)
                    .load_checkpoint(&ctx_text_p)
            {
                engine = engine.with_contextual_text_encoder(ctx_enc);
            }
        }
    }

    if let Some(learner) = opt_learner {
        engine = engine.with_frame_learner(learner);
    } else if let Some(fl) = load_frame_learner_from_dir(&data_root.join("checkpoints"), dim)? {
        engine = engine.with_frame_learner(fl);
    }

    if resumed {
        let neural_report = load_session_neural_state_into_engine(&mut engine, session_dir)
            .map_err(|e| format!("failed loading neural session weights: {e}"))?;
        if neural_report.loaded_jepa || neural_report.loaded_policy || neural_report.loaded_dynamic_rims > 0 {
            println!(
                "Resumed adapted session neural state: jepa={}, policy={}, dynamic_rims={}",
                neural_report.loaded_jepa,
                neural_report.loaded_policy,
                neural_report.loaded_dynamic_rims
            );
        }
    }

    Ok((engine, resumed))
}


pub(crate) fn build_embodied_engine(
    max_concepts: usize,
) -> Result<(CognitiveEngine, String, bool, f64), String> {
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema-cli train grounding` first.",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    let infer_device = gpu_device.clone().without_autodiff();
    let t_boot = Instant::now();
    let (mem, cache_hit) =
        load_or_hydrate_cached_memory(&cache_dir, &ground_ckpt, max_concepts, &infer_device)
            .map_err(|e| format!("cached lexicon hydration failed: {e}"))?;
    let dim = mem.dim();
    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_p = ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM));
    let ws_model = if ws_p.is_file() {
        WorkspaceModel::new(&ws_cfg, &infer_device)
            .load_checkpoint(&ws_p)
            .map_err(|e| format!("workspace ckpt error: {e}"))?
    } else {
        WorkspaceModel::new(&ws_cfg, &infer_device)
    };
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, gpu_device)
        .with_sleep_config(noema_memory::SleepConfig {
            idle_trigger_streak: 4,
            sleep_interval_ticks: 12,
            min_unify_cooccurrences: 2,
            min_unify_strength: 0.90,
            ..Default::default()
        })
        .with_sleep_plasticity_config(SleepPlasticityConfig {
            window_len: 8,
            window_stride: 4,
            min_live_jepa_windows: 2,
            min_jepa_surprise: 0.25,
            jepa_steps: 8,
            jepa_lr: 3.0e-3,
            ..Default::default()
        });
    let rim_p = ckpt_dir.join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM));
    if rim_p.is_file() {
        let rim = RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_device)
            .load_checkpoint(&rim_p)
            .map_err(|e| format!("RIM ckpt error: {e}"))?;
        engine = engine.with_rim_bank(rim);
    }
    let pol_p = ckpt_dir.join(ckpt_name("policy", DEFAULT_CONCEPT_DIM));
    if pol_p.is_file() {
        let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &infer_device)
            .load_checkpoint(&pol_p)
            .map_err(|e| format!("policy ckpt error: {e}"))?;
        engine = engine.with_policy(pol);
    }
    if let Some(fl) = load_frame_learner_from_dir(&ckpt_dir, dim)? {
        engine = engine.with_frame_learner(fl);
    }
    let speech_p = ckpt_dir.join(ckpt_name("speech_decoder", DEFAULT_CONCEPT_DIM));
    if speech_p.is_file() {
        let dec = HostSpeechDecoderCache::load_checkpoint(&speech_p, dim, &infer_device)
            .map_err(|e| format!("speech decoder load failed: {e}"))?;
        engine = engine.with_speech_decoder(dec);
    }
    let boot_s = t_boot.elapsed().as_secs_f64();
    Ok((engine, adapter_desc, cache_hit, boot_s))
}


pub(crate) fn extract_response(t: &EpochTelemetry) -> String {
    t.actions
        .iter()
        .find_map(|a| match a {
            CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "<silent>".to_string())
}


pub(crate) fn parse_multi_string_flag(args: &[String], flag: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value after {flag}"))?;
            out.push(val.clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    Ok(out)
}


pub(crate) fn split_study_file_spec(raw: &str) -> (PathBuf, LanguageTag) {
    if let Some((path, tag)) = raw.rsplit_once(':') {
        let t = tag.trim().to_ascii_lowercase();
        if !path.is_empty() && !t.is_empty() && t.len() <= 5 && t.chars().all(|c| c.is_ascii_alphabetic()) {
            return (PathBuf::from(path), LanguageTag::new(&t));
        }
    }
    (PathBuf::from(raw), LanguageTag::en())
}


pub(crate) fn split_media_spec(raw: &str) -> (PathBuf, Option<String>) {
    if let Some((path, cap)) = raw.split_once(':') {
        let clean_cap = cap.trim();
        if !path.is_empty() && !clean_cap.is_empty() {
            return (PathBuf::from(path), Some(clean_cap.to_string()));
        }
    }
    (PathBuf::from(raw), None)
}


pub(crate) fn default_repo_docs_dir() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("docs"))
        .filter(|d| d.is_dir())
}


pub(crate) fn parse_talker_endpoint_flags(args: &[String]) -> Result<Option<noema_workspace::LlmTalkerEndpoint>, String> {
    let model = parse_string_flag(args, "--talker-model")?
        .unwrap_or_else(|| "local-talker".to_string());
    if let Some(sock) = parse_string_flag(args, "--talker-sock")? {
        return Ok(Some(noema_workspace::LlmTalkerEndpoint::UnixSocket(
            PathBuf::from(sock),
        )));
    }
    if let Some(url) = parse_string_flag(args, "--talker-url")? {
        return noema_workspace::LlmTalkerEndpoint::parse_spec(&url, &model).map(Some);
    }
    Ok(None)
}


pub(crate) fn copy_dir_recursive_simple(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir '{}': {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("readdir '{}': {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let path = entry.path();
        let file_name = entry.file_name();
        if file_name == "noema.sock" {
            continue;
        }
        let target = dst.join(file_name);
        if path.is_dir() {
            copy_dir_recursive_simple(&path, &target)?;
        } else if path.is_file() {
            fs::copy(&path, &target)
                .map_err(|e| format!("copy '{}' -> '{}': {e}", path.display(), target.display()))?;
        }
    }
    Ok(())
}


pub(crate) fn parse_optional_path_flag(args: &[String], flag: &str) -> Result<Option<PathBuf>, String> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing path after {flag}"))?;
            return Ok(Some(PathBuf::from(val)));
        }
        i += 1;
    }
    Ok(None)
}

