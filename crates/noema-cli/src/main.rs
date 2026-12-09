//! CLI entrypoint for `noema`: hardware GPU checks (`doctor`) and cognitive loop demo (`demo`).

use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DeviceKind;
use noema_core::{CognitiveAction, EpochTelemetry, LanguageTag, SensoryInput};
use noema_memory::seed_english_lexicon;
use noema_workspace::{CognitiveEngine, WorkspaceConfig, WorkspaceModel, train_jepa_steps};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("demo");

    let result = match cmd {
        "doctor" => run_doctor(),
        "demo" => run_demo(),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{other}'. Run with --help for usage.")),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    println!("noema — continuous associative stream-of-consciousness prototype");
    println!();
    println!("USAGE:");
    println!("  noema doctor   Verify AMD Strix Halo Vulkan/WGPU GPU compute & autodiff");
    println!("  noema demo     Run the 4-act cognitive stream-of-consciousness demo on GPU");
}

fn read_sysfs_gib(path: &str) -> Option<f64> {
    let raw = fs::read_to_string(path).ok()?;
    let bytes: f64 = raw.trim().parse().ok()?;
    Some(bytes / (1024.0 * 1024.0 * 1024.0))
}

fn init_strix_halo_gpu() -> Result<(Device, String), String> {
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

fn print_hardware_report(adapter_desc: &str) {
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

fn build_warmup_sequences(mem: &noema_memory::AssociativeMemory) -> Vec<Vec<Vec<f32>>> {
    let en = LanguageTag::en();
    let sample_chains = [
        ["traveler", "walked", "beach", "ocean"],
        ["traveler", "entered", "forest", "tree"],
        ["maria", "entered", "kitchen", "fridge"],
        ["traveler", "saw", "river", "water"],
    ];

    let mut sequences = Vec::new();
    for chain in sample_chains {
        let mut seq = Vec::new();
        for word in chain {
            if let Some(hits) = mem.lookup_lexeme(&en, word) {
                if let Some(&(cid, _)) = hits.first() {
                    if let Some(emb) = mem.concept_embedding(cid) {
                        seq.push(emb.to_vec());
                    }
                }
            }
        }
        if seq.len() >= 2 {
            sequences.push(seq);
        }
    }
    sequences
}

fn run_doctor() -> Result<(), String> {
    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let config = WorkspaceConfig::default();
    let mem = seed_english_lexicon(config.dim);
    let sequences = build_warmup_sequences(&mem);

    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let model = WorkspaceModel::new(&config, &train_device);

    println!("Running 25 JEPA GPU autodiff training steps (dim={}, slots={})...", config.dim, config.num_slots);
    let start = Instant::now();
    let (_trained, init_loss, final_loss) =
        train_jepa_steps(model, &config, &sequences, 25, 0.025, &train_device)
            .map_err(|e| format!("GPU training failed: {e}"))?;
    train_device
        .sync()
        .map_err(|e| format!("GPU sync error: {e}"))?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    println!("Initial JEPA MSE loss: {init_loss:.6}");
    println!("Final   JEPA MSE loss: {final_loss:.6}");
    println!("Elapsed GPU time:      {elapsed_ms:.2} ms");
    if final_loss >= init_loss {
        return Err(format!(
            "expected GPU training loss to decrease (init={init_loss}, final={final_loss})"
        ));
    }
    println!("Status: OK (Vulkan compute + Autodiff verified in GPU VRAM)");
    Ok(())
}

fn print_telemetry(t: &EpochTelemetry) {
    let active_str: Vec<String> = t
        .active_concepts
        .iter()
        .map(|(id, label, w)| format!("{label}({id}:{w:.2})"))
        .collect();
    let recall_str: Vec<String> = t
        .recalled_associations
        .iter()
        .map(|(id, label, w)| format!("{label}({id}:{w:.2})"))
        .collect();

    println!(
        "[Epoch {:02}] {} | energy={:.3} | surprise={:.3}",
        t.epoch, t.input_summary, t.workspace_energy, t.prediction_surprise
    );
    println!(
        "           active=[{}]",
        if active_str.is_empty() {
            "-".to_string()
        } else {
            active_str.join(", ")
        }
    );
    println!(
        "           recall=[{}]",
        if recall_str.is_empty() {
            "-".to_string()
        } else {
            recall_str.join(", ")
        }
    );
    for act in &t.actions {
        match act {
            CognitiveAction::InternalRuminate => {
                println!("           action=InternalRuminate");
            }
            CognitiveAction::FocusAssociation { target, strength } => {
                println!("           action=FocusAssociation(target={target}, strength={strength:.2})");
            }
            CognitiveAction::InduceConcept {
                surface,
                lang,
                pos,
                category,
                assigned_id,
            } => {
                println!(
                    "           action=InduceConcept(surface=\"{surface}\", lang={lang}, pos={pos:?}, category={category:?}, id={assigned_id})"
                );
            }
            CognitiveAction::BindLexeme {
                surface,
                lang,
                concept,
                confidence,
            } => {
                println!(
                    "           action=BindLexeme(surface=\"{surface}\", lang={lang}, concept={concept}, conf={confidence:.2})"
                );
            }
            CognitiveAction::EmitConceptualResponse { summary, .. } => {
                println!("           action=EmitConceptualResponse{summary}");
            }
        }
    }
}

fn run_demo() -> Result<(), String> {
    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let config = WorkspaceConfig::default();
    let mem = seed_english_lexicon(config.dim);
    let sequences = build_warmup_sequences(&mem);

    println!("=== Act 1: JEPA Latent World-Model Warmup (GPU Autodiff) ===");
    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let raw_model = WorkspaceModel::new(&config, &train_device);
    let (trained_model, init_loss, final_loss) =
        train_jepa_steps(raw_model, &config, &sequences, 40, 0.025, &train_device)
            .map_err(|e| format!("warmup failed: {e}"))?;
    println!("JEPA warmup loss: {init_loss:.6} -> {final_loss:.6}\n");

    let mut engine = CognitiveEngine::new(trained_model, mem, config, gpu_device);
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();

    println!("=== Act 2: Associative Priming & Continuous Stream of Consciousness ===");
    let t1 = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler walked to the beach".to_string(),
        })
        .map_err(|e| format!("step failed: {e}"))?;
    print_telemetry(&t1);

    for _ in 0..4 {
        let tidle = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("idle step failed: {e}"))?;
        print_telemetry(&tidle);
    }
    println!();

    println!("=== Act 3: Zero-Shot Location Induction (Jan 2016 Note #1) ===");
    let t_induce = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler walked toward valdris".to_string(),
        })
        .map_err(|e| format!("induction step failed: {e}"))?;
    print_telemetry(&t_induce);

    let t_query = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "valdris".to_string(),
        })
        .map_err(|e| format!("query step failed: {e}"))?;
    print_telemetry(&t_query);
    println!();

    println!("=== Act 4: Cross-Lingual Associative Grounding (Portuguese \"praia\") ===");
    let beach_id = engine
        .memory()
        .lookup_lexeme(&en, "beach")
        .and_then(|h| h.first().map(|(id, _)| *id))
        .ok_or_else(|| "missing seeded 'beach' concept".to_string())?;
    let beach_vis = engine
        .memory()
        .visual_prototype(beach_id)
        .ok_or_else(|| "missing visual prototype for 'beach'".to_string())?
        .to_vec();

    let t_mm = engine
        .step(SensoryInput::MultimodalEpisode {
            lang: pt.clone(),
            text: "praia".to_string(),
            visual_embedding: beach_vis,
        })
        .map_err(|e| format!("multimodal episode failed: {e}"))?;
    print_telemetry(&t_mm);

    for _ in 0..20 {
        engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("idle decay failed: {e}"))?;
    }

    let t_pt = engine
        .step(SensoryInput::Utterance {
            lang: pt,
            text: "praia".to_string(),
        })
        .map_err(|e| format!("pt query failed: {e}"))?;
    print_telemetry(&t_pt);

    Ok(())
}
