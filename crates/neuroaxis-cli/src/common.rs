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

pub(crate) fn parse_nonneg_f32_flag(args: &[String], flag: &str, default: f32) -> Result<f32, String> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag {
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value after {flag}"))?;
            let parsed = val
                .parse::<f32>()
                .map_err(|e| format!("invalid float for {flag}: {e}"))?;
            if !parsed.is_finite() || parsed < 0.0 {
                return Err(format!("{flag} must be a non-negative finite number"));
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

/// Scans Linux DRM sysfs (`/sys/class/drm/card*/device/<attr>`) for the first GPU reporting
/// `attr` (e.g. `mem_info_vram_total`, `mem_info_vram_used`, `mem_info_gtt_total`).
/// Returns `None` cleanly on macOS and non-AMD GPUs.
pub(crate) fn read_drm_sysfs_gib(attr: &str) -> Option<f64> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    let mut cards: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|s| s.starts_with("card") && !s.contains('-'))
        })
        .collect();
    cards.sort();
    for card in cards {
        let p = card.join("device").join(attr);
        if let Some(val) = p.to_str().and_then(read_sysfs_gib) {
            return Some(val);
        }
    }
    None
}

/// Queries the active GPU's reported memory budget in GiB (via Burn 0.23 `device.description()`
/// across ROCm, Vulkan, and macOS WGPU/Metal, with Linux DRM sysfs fallback).
#[allow(dead_code)]
pub(crate) fn device_memory_gib(device: &Device) -> Option<f64> {
    if let Some(bytes) = device.description().and_then(|d| d.max_memory) {
        if bytes > 0 {
            return Some((bytes as f64) / (1024.0 * 1024.0 * 1024.0));
        }
    }
    read_drm_sysfs_gib("mem_info_vram_total")
}

fn describe_device(device: &Device, backend_tag: &str) -> String {
    if let Some(info) = device.description() {
        let mem = info
            .max_memory
            .map(|b| format!(" | mem={:.2} GiB", (b as f64) / (1024.0 * 1024.0 * 1024.0)))
            .unwrap_or_default();
        let arch = info
            .architecture
            .as_deref()
            .map(|a| format!(" | arch={a}"))
            .unwrap_or_default();
        format!(
            "{} | backend={backend_tag} | kind={:?}{arch}{mem}",
            info.name, info.kind
        )
    } else {
        format!("{backend_tag} | device={device:?}")
    }
}

/// Automatically configures the fastest hardware-supported mixed-precision training dtype on
/// `device` (`BF16` on ROCm/CUDA > `F16` on Vulkan/WGPU/Apple Silicon > `F32` fallback).
///
/// `NEUROAXIS_TRAIN_DTYPE=bf16|f16|f32` may still override the auto selection for diagnostics.
pub(crate) fn configure_training_dtype(device: &mut Device) -> Result<&'static str, String> {
    if let Ok(raw) = std::env::var("NEUROAXIS_TRAIN_DTYPE") {
        let trimmed = raw.trim().to_ascii_lowercase();
        let (target, label) = match trimmed.as_str() {
            "bf16" => (burn::tensor::FloatDType::BF16, "bf16"),
            "f16" => (burn::tensor::FloatDType::F16, "f16"),
            "f32" => return Ok("f32"),
            other => {
                return Err(format!(
                    "invalid NEUROAXIS_TRAIN_DTYPE='{other}' (expected bf16|f16|f32)"
                ));
            }
        };
        if !device.supports_dtype(target) {
            return Err(format!(
                "NEUROAXIS_TRAIN_DTYPE={label} requested, but active device {device:?} does not support {label}"
            ));
        }
        device
            .configure(target)
            .map_err(|e| format!("failed configuring {label} on {device:?}: {e}"))?;
        return Ok(label);
    }

    if device.supports_dtype(burn::tensor::FloatDType::BF16) {
        device
            .configure(burn::tensor::FloatDType::BF16)
            .map_err(|e| format!("failed configuring BF16 on {device:?}: {e}"))?;
        Ok("bf16")
    } else if device.supports_dtype(burn::tensor::FloatDType::F16) {
        device
            .configure(burn::tensor::FloatDType::F16)
            .map_err(|e| format!("failed configuring F16 on {device:?}: {e}"))?;
        Ok("f16")
    } else {
        Ok("f32")
    }
}

/// Initializes the best available GPU device in canonical `FP32` (for inference, eval, runtime,
/// and `FP32`-only trainers):
/// - `BURN_DEVICE` env var takes explicit precedence when set.
/// - Linux with `--features cuda`: `CUDA` automatically (e.g. Colab A100/H100).
/// - Linux with `--features rocm`: `ROCm/HIP` automatically.
/// - Linux host (default build): `Vulkan/SPIR-V` (`burn/vulkan`) automatically.
/// - macOS / other OS (generic): `wgpu` (`IntegratedGpu(0)` → `DefaultDevice` fallback).
pub(crate) fn init_gpu_device() -> Result<(Device, String), String> {
    let env_dev = std::env::var("BURN_DEVICE")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase());
    if let Some(ref forced) = env_dev {
        let device = Device::default();
        let desc = describe_device(&device, forced);
        return Ok((device, desc));
    }
    if cfg!(feature = "cuda") {
        let device = Device::default();
        let desc = describe_device(&device, "CUDA");
        return Ok((device, desc));
    }
    if cfg!(feature = "rocm") {
        // Guard against transient KFD/HIP status-100 races right after a previous ROCm job:
        // when `device.description()` is `None`, `cubecl-hip`'s `DeferredServer` will panic with
        // `hipGetDevicePropertiesR0600 failed with status 100` and can stall container teardown.
        const MAX_HIP_ATTEMPTS: usize = 5;
        let mut last_desc = String::new();
        for attempt in 1..=MAX_HIP_ATTEMPTS {
            let device = Device::default();
            if device.description().is_some() {
                let desc = describe_device(&device, "ROCm/HIP");
                return Ok((device, desc));
            }
            last_desc = describe_device(&device, "ROCm/HIP");
            if attempt < MAX_HIP_ATTEMPTS {
                eprintln!(
                    "[gpu] ROCm/HIP device description unavailable (attempt {attempt}/{MAX_HIP_ATTEMPTS}); retrying in 2s..."
                );
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        }
        return Err(format!(
            "ROCm/HIP device 0 did not report properties after {MAX_HIP_ATTEMPTS} attempts (last='{last_desc}'). Refusing to launch cubecl-hip DeferredServer."
        ));
    }
    if cfg!(target_os = "linux") {
        let device = Device::default();
        let desc = describe_device(&device, "Vulkan/SPIR-V");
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

/// Initializes the best available GPU device with automatic fastest mixed-precision training dtype
/// (`BF16` > `F16` > `F32`) for `Fp32Master*` / `BatchedHybridOptimizer` trainers.
pub(crate) fn init_training_gpu() -> Result<(Device, &'static str, String), String> {
    let (mut device, base_desc) = init_gpu_device()?;
    let dtype_label = configure_training_dtype(&mut device)?;
    let desc = format!("{base_desc} | train_dtype={dtype_label}");
    Ok((device, dtype_label, desc))
}


pub(crate) fn print_hardware_report(adapter_desc: &str) {
    println!("=== Hardware & GPU Probe ===");
    if let Some(vram_gib) = read_drm_sysfs_gib("mem_info_vram_total") {
        println!("GPU VRAM (DRM sysfs):    {vram_gib:.2} GiB");
    }
    if let Some(gtt_gib) = read_drm_sysfs_gib("mem_info_gtt_total") {
        println!("GPU GTT  (DRM sysfs):    {gtt_gib:.2} GiB");
    }
    println!("Active GPU Adapter:      {adapter_desc}");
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

    let (gpu_device, adapter_desc) = init_gpu_device()?;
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

pub(crate) fn parse_broca_endpoint_flags_explicit_only(
    args: &[String],
) -> Result<Option<neuroaxis_workspace::LocalBrocaEndpoint>, String> {
    if args.iter().any(|a| a == "--no-broca") {
        return Ok(None);
    }
    let model = parse_string_flag(args, "--broca-model")?
        .unwrap_or_else(|| "local-broca".to_string());
    if let Some(url) = parse_string_flag(args, "--broca-url")? {
        return neuroaxis_workspace::LocalBrocaEndpoint::parse_local_spec(&url, &model)
            .map(Some)
            .map_err(|e| e.to_string());
    }
    Ok(None)
}

pub(crate) fn parse_broca_endpoint_flags(
    args: &[String],
) -> Result<Option<neuroaxis_workspace::LocalBrocaEndpoint>, String> {
    if args.iter().any(|a| a == "--no-broca") {
        return Ok(None);
    }
    if let Some(ep) = parse_broca_endpoint_flags_explicit_only(args)? {
        return Ok(Some(ep));
    }
    neuroaxis_workspace::LocalBrocaEndpoint::from_env().map_err(|e| e.to_string())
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

