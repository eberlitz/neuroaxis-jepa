//! Shared GPU setup, flag parsing, and session/engine loading helpers for `neuroaxis-cli`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DeviceKind;
use neuroaxis_core::{CognitiveAction, DEFAULT_CONCEPT_DIM, EpochTelemetry, ExecutionMode, LanguageTag};
use neuroaxis_grounding::load_or_hydrate_cached_memory;
use neuroaxis_memory::seed_english_lexicon;
use neuroaxis_workspace::{
    CognitiveEngine, SleepPlasticityConfig, build_configured_engine_from_dir, load_live_session,
    load_session_neural_state_into_engine,
};

pub(crate) fn ckpt_name(base: &str, dim: usize) -> String {
    format!("{base}_{dim}d.bpk")
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct EngineLoadOptions {
    pub prefer_core_v3: bool,
    pub execution_mode: ExecutionMode,
}

impl Default for EngineLoadOptions {
    fn default() -> Self {
        Self {
            prefer_core_v3: true,
            execution_mode: ExecutionMode::EmbodiedRealtime,
        }
    }
}


pub(crate) fn default_data_root() -> PathBuf {
    if let Ok(custom) = std::env::var("NEUROAXIS_DATA_DIR") {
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


pub(crate) fn configure_training_dtype(
    device: &mut Device,
    requested_bf16: Option<bool>,
    auto_bf16: bool,
) -> Result<&'static str, String> {
    let env_pref = std::env::var("NEUROAXIS_TRAIN_DTYPE")
        .ok()
        .and_then(|v| {
            let trimmed = v.trim();
            if trimmed.eq_ignore_ascii_case("bf16") {
                Some(true)
            } else if trimmed.eq_ignore_ascii_case("f32") {
                Some(false)
            } else {
                None
            }
        });
    match requested_bf16.or(env_pref) {
        Some(true) => {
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
        }
        Some(false) => Ok("f32"),
        None => {
            if auto_bf16 && device.supports_dtype(burn::tensor::FloatDType::BF16) {
                device
                    .configure(burn::tensor::FloatDType::BF16)
                    .map_err(|e| format!("failed configuring BF16 on {device:?}: {e}"))?;
                println!("Active Training DType:   BF16 (auto-enabled; rocWMMA tensor cores)");
                Ok("bf16")
            } else {
                Ok("f32")
            }
        }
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
        let dtype_label = configure_training_dtype(&mut device, None, false)?;
        let desc = format!("ROCm/HIP | dtype={dtype_label} | device={device:?}");
        return Ok((device, desc));
    }
    let use_vulkan_spirv = matches!(env_dev.as_deref(), Some("vulkan"))
        || (env_dev.is_none() && cfg!(feature = "vulkan"));
    if use_vulkan_spirv {
        let mut device = Device::default();
        let dtype_label = configure_training_dtype(&mut device, None, false)?;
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


pub(crate) fn build_warmup_sequences(mem: &neuroaxis_memory::AssociativeMemory) -> Vec<Vec<Vec<f32>>> {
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
    load_engine_for_session_with_options(
        session_dir,
        use_starter,
        max_concepts,
        device,
        EngineLoadOptions::default(),
    )
}

pub(crate) fn load_engine_for_session_with_options(
    session_dir: &Path,
    use_starter: bool,
    max_concepts: usize,
    device: Device,
    opts: EngineLoadOptions,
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

    let mut engine = build_configured_engine_from_dir(
        mem,
        &data_root.join("checkpoints"),
        opt_learner,
        opts.prefer_core_v3,
        device,
    )
    .map_err(|e| format!("failed loading default engine checkpoints: {e}"))?;
    engine.set_execution_mode(opts.execution_mode);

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
            "missing checkpoint '{}'. Run `neuroaxis-cli train grounding` first.",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    let infer_device = gpu_device.clone().without_autodiff();
    let t_boot = Instant::now();
    let (mem, cache_hit) =
        load_or_hydrate_cached_memory(&cache_dir, &ground_ckpt, max_concepts, &infer_device)
            .map_err(|e| format!("cached lexicon hydration failed: {e}"))?;
    let engine = build_configured_engine_from_dir(mem, &ckpt_dir, None, true, gpu_device)
        .map_err(|e| format!("failed building embodied Core v3 engine: {e}"))?
        .with_sleep_config(neuroaxis_memory::SleepConfig {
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


pub(crate) fn parse_talker_endpoint_flags(args: &[String]) -> Result<Option<neuroaxis_workspace::LlmTalkerEndpoint>, String> {
    let model = parse_string_flag(args, "--talker-model")?
        .unwrap_or_else(|| "local-talker".to_string());
    if let Some(sock) = parse_string_flag(args, "--talker-sock")? {
        return Ok(Some(neuroaxis_workspace::LlmTalkerEndpoint::UnixSocket(
            PathBuf::from(sock),
        )));
    }
    if let Some(url) = parse_string_flag(args, "--talker-url")? {
        return neuroaxis_workspace::LlmTalkerEndpoint::parse_spec(&url, &model).map(Some);
    }
    Ok(None)
}


pub(crate) fn copy_dir_recursive_simple(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir '{}': {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("readdir '{}': {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let path = entry.path();
        let file_name = entry.file_name();
        if file_name == "neuroaxis.sock" {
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

