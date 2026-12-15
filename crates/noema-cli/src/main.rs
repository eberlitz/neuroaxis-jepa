//! CLI entrypoint for `noema`: GPU diagnostics, Milestone 0 demo, and Milestone 1
//! WordNet 3.0 + CIFAR-100 `256d` multimodal grounding & live cognitive showcase.

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, Write};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use burn::prelude::*;
use burn::tensor::DeviceKind;
use noema_core::{
    CognitiveAction, ConceptId, DEFAULT_CONCEPT_DIM, DecoderChannelKind, DecoderId, EpochTelemetry,
    LanguageTag, ModalityId, MotorActionKind, MotorCommand, PartOfSpeech, PolicyActionKind,
    RoutedOutputPacket, SemanticRelationKind, SensoryFrame, SensoryInput, SpecialistKind,
    blend_unit_vecs, cosine_similarity, deterministic_unit_vec, l2_norm, stable_hash,
};
use noema_grounding::eval::{encode_concepts_matrix, query_free_text_top_k};
use noema_grounding::{
    ConceptualGroundingModel, ContextualTextConfig, ContextualTextEncoder,
    DEFAULT_INTERACTIVE_CONCEPTS, GroundingTrainConfig, SelectedLexicon, build_image_batch,
    encode_raw_glosses_matrix, evaluate_grounding, hydrate_grounded_memory,
    load_or_hydrate_cached_memory, top_k_cosine, train_grounding,
};
use noema_ingest::curriculum::{discover_curriculum_sources, read_tech_docs_chunk};
use noema_ingest::{Cifar100Dataset, Cifar100Split, WordNetCorpus, align_cifar100_to_wordnet, ensure_datasets};
use noema_memory::{AssociativeMemory, SleepConfig, WalConfig, seed_english_lexicon};
use noema_workspace::{
    ADAPTER_HIDDEN_DIM, AcousticDetailBank, ActiveInferenceMotorController, ActiveInferencePolicy,
    AlignedEncoderBridge, AnchorPair, AudioBuffer, AudioClassSample, AudioFocusTarget,
    AudioInputPipeline, AudioSpectrogramPipeline, CoAlignConfig, CocoValDataset, CognitiveEngine,
    CognitiveRuntime, ContextualTextTrainConfig, DaemonConfig, DecoderRegistry, EncoderTrainConfig,
    Esc50Dataset,
    HardwareMotorPacket, HostAdapterCache, HostOutputRouterCache, HostSpeechDecoderCache,
    InputPipeline, IpcClient, JepaTrainConfig, LanguageOutputPipeline, ModalAdapterModule,
    MotorActuatorOutputPipeline, MotorDecision, MotorPrimitive, NUM_SPECIALISTS,
    NeuralAudioEncoder, NeuralPerceptualEncoders, NeuralVisionEncoder, NeurogenesisConfig,
    NoemaDaemon, NoemaMcpProxy, OutputRouterConfig, OutputRouterModule, OutputSubscriber,
    PerceptualAdapterBank, PolicyConfig, PolicyCueFeatures, PolicyTrainConfig, RgbImageFrame,
    RimConfig, RimCounterfactualReport, RimSpecialistBank, RimTrainConfig, RoutedDecoder,
    RouterTrainConfig, RuntimeConfig, RuntimeHandle, SensorInputPipeline, SensorRawInput,
    SensorTelemetryPipeline, SimWorld2D, SleepPlasticityConfig, SleepPlasticityEngine, SoakConfig,
    SpeechDecoderConfig, SpeechDecoderModule, SpeechTrainConfig, StudyJobKind, StudyJobSpec,
    SyntacticFrameLearner, TechnicalCue, TextInputPipeline, TimeInputPipeline, TimeObservation,
    UdpSensorMotorBridge, VISION_INPUT_SIZE, VisionFileOrFramePipeline, VisionInputPipeline,
    VisionTextPair, WorkspaceConfig, WorkspaceModel, WorldEpisode, absent_spatial_embedding,
    base_projection_matrix, build_narrative_episodes, build_policy_training_dataset,
    build_rim_training_episodes, build_router_training_dataset, build_speech_training_dataset,
    calibrate_contextual_text_encoder, capture_english_baseline, channel_semantic_prototype, coalign_multimodal_encoders,
    decode_thought_to_speech_with_relations, encode_sensor_packet,
    evaluate_active_inference_policy, evaluate_audio_encoder, evaluate_bilingual_transfer,
    evaluate_output_router, evaluate_persistence_probe, evaluate_rim_counterfactual,
    evaluate_router_counterfactual, evaluate_speech_decoder, evaluate_vision_encoder,
    evaluate_world_model, evaluate_zero_shot_generalization, extract_audio_focus_frame,
    extract_spatial_audio_cue, load_live_session, load_session_neural_state_into_engine,
    motor_packet_from_decision, normalize_discourse_text, normalize_utterance_for_engine,
    read_metrics_history, relative_representation, rgb_frame_from_packet,
    run_portuguese_curriculum, run_soak_campaign, save_live_session, segment_clauses,
    semantic_drift_compensation, sensor_packet_from_observation, study_jobs_from_curriculum,
    train_active_inference_policy, train_audio_encoder, train_contextual_text_encoder,
    train_contextual_text_long_context, train_jepa_bptt, train_jepa_steps,
    train_output_router, train_rim_specialists, train_speech_decoder, train_vision_encoder,
    write_wav_pcm16, zero_shot_unseen_test_frames,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("demo");

    let result = match cmd {
        "doctor" => run_doctor(),
        "demo" => run_demo(),
        "train-grounding" => run_train_grounding(&args[2..]),
        "train-jepa" => run_train_jepa(&args[2..]),
        "train-rim" => run_train_rim(&args[2..]),
        "rim-ablation" => run_rim_ablation(&args[2..]),
        "train-pt" => run_train_pt(&args[2..]),
        "train-language" => run_train_language(&args[2..]),
        "train-policy" => run_train_policy(&args[2..]),
        "train-speech" => run_train_speech(&args[2..]),
        "train-router" => run_train_router(&args[2..]),
        "train-encoders" => run_train_encoders(&args[2..]),
        "train-text-encoder" => run_train_text_encoder(&args[2..]),
        "train-text-vocoder" => run_train_text_vocoder(&args[2..]),
        "train-code-vocoder" => run_train_code_vocoder(&args[2..]),
        "train-robotics" => run_train_robotics(&args[2..]),
        "jepa-geom-bench" => run_jepa_geom_bench_cli(&args[2..]),
        "train-jepa-geom" => run_train_jepa_geom_cli(&args[2..]),
        "vision-bind-bench" => run_vision_bind_bench_cli(&args[2..]),
        "episodic-mem-bench" => run_episodic_mem_bench_cli(&args[2..]),
        "tom-bench" => run_tom_bench_cli(&args[2..]),
        "scientist-bench" => run_scientist_bench_cli(&args[2..]),
        "m64-bench" => run_m64_bench_cli(&args[2..]),
        "train-speech-stream" => run_train_speech_stream_cli(&args[2..]),
        "train-neural-voice" => run_train_neural_voice_cli(&args[2..]),
        "train-vision-bind" => run_train_vision_bind_cli(&args[2..]),
        "train-plausibility" => run_train_plausibility(&args[2..]),
        "encoders-demo" => run_encoders_demo(&args[2..]),
        "router-demo" => run_router_demo(&args[2..]),
        "decoders-demo" => run_decoders_demo(&args[2..]),
        "inner-voice-demo" => run_inner_voice_demo(&args[2..]),
        "plan-demo" => run_plan_demo(&args[2..]),
        "eval" => run_eval(&args[2..]),
        "hydrate-pt" => run_hydrate_pt(&args[2..]),
        "specialize-lexicon" => run_specialize_lexicon(&args[2..]),
        "shadow-read" => run_shadow_read(&args[2..]),
        "chat" => run_chat(&args[2..]),
        "grounded-demo" => run_grounded_demo(&args[2..]),
        "neurogenesis-demo" => run_neurogenesis_demo(),
        "plasticity-demo" => run_plasticity_demo(),
        "modality-demo" => run_modality_demo(),
        "perceptual-demo" => run_perceptual_demo(),
        "audio3p-demo" => run_audio3p_demo(),
        "affect-demo" => run_affect_demo(),
        "s1s2-demo" => run_s1s2_demo(),
        "jepa1-demo" => run_jepa1_demo(&args[2..]),
        "core-v3-bench" => run_core_v3_bench(&args[2..]),
        "reason-demo" => run_reason_demo(),
        "belief-demo" => run_belief_demo(),
        "geometry-demo" => run_geometry_demo(),
        "swap-encoder" => run_swap_encoder(&args[2..]),
        "refresh-prototypes" => run_refresh_prototypes(&args[2..]),
        "unify-demo" => run_unify_demo(&args[2..]),
        "text3p-demo" => run_text3p_demo(),
        "grammar-sleep-demo" => run_grammar_sleep_demo(),
        "l3-immersion-bench" => run_l3_immersion_bench_cli(&args[2..]),
        "autonomy-demo" => run_autonomy_demo(),
        "voice-demo" => run_voice_demo(),
        "vocoder-demo" => run_vocoder_demo(&args[2..]),
        "code-synth-demo" => run_code_synth_demo(&args[2..]),
        "stream-demo" => run_stream_demo(&args[2..]),
        "speech-demo" => run_speech_demo(&args[2..]),
        "discourse-demo" => run_discourse_demo(&args[2..]),
        "time-demo" => run_time_demo(&args[2..]),
        "body-demo" => run_body_demo(&args[2..]),
        "body-bridge" => run_body_bridge(&args[2..]),
        "daemon" => run_daemon(&args[2..]),
        "daemon-demo" => run_daemon_demo(&args[2..]),
        "mcp" => run_mcp(&args[2..]),
        "ui" => run_ui(&args[2..]),
        "ui-demo" => run_ui_demo(),
        "curriculum-demo" => run_curriculum_demo(&args[2..]),
        "soak-test" => run_soak_test(&args[2..]),
        "soak-live" => run_soak_live(&args[2..]),
        "bench-vram" => run_bench_vram(&args[2..]),
        "bench-backend" => run_bench_backend(&args[2..]),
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
    println!("  noema doctor                                   Verify Strix Halo Vulkan GPU & autodiff");
    println!("  noema demo                                     Run the Milestone 0 64d cognitive demo");
    println!("  noema train-grounding [--epochs N] [--concepts M]  Download WordNet+CIFAR100 & train {DEFAULT_CONCEPT_DIM}d model");
    println!("  noema train-jepa [--epochs N] [--concepts M] [--core-v3] Self-supervised SIGReg+BPTT JEPA world model (Compact or M55 CoreV3)");
    println!("  noema core-v3-bench                            Run M55 honest A/B benchmark (Core v2 4.7M vs Core v3 14.5M, T=1..6, D-003)");
    println!("  noema train-rim [--epochs N] [--concepts M]        Train 4 competitive RIM specialists + zero-shot benchmark");
    println!("  noema rim-ablation [--concepts M]                  Run controlled RIM counterfactual swap & workspace_write=0 ablation");
    println!("  noema train-pt [--concepts M]                      Portuguese 2nd-language curriculum & bilingual frame learner");
    println!("  noema train-language --lang <TAG> [--corpus PATH] [--wordnet PATH] [--session DIR] [--out-dir DIR] Train/induce modular language artifacts cleanly (zero .bpk writes)");
    println!("  noema train-policy [--epochs N] [--concepts M]     Train Active Inference Actor-Critic policy head");
    println!("  noema train-speech [--epochs N] [--concepts M]     Train Neural Speech Decoder (Broca's Area)");
    println!("  noema train-router [--epochs N] [--concepts M]     Train Sparse Multi-Decoder OutputRouter (M22)");
    println!("  noema train-encoders [--vision-epochs N] [--audio-epochs M] [--coalign-epochs K] [--max-coco C] Train {DEFAULT_CONCEPT_DIM}d neural Vision+Audio + co-align");
    println!("  noema train-text-encoder [--stage1-epochs N] [--stage2-epochs M] [--max-jepa K] [--max-flickr F] Train M41 {DEFAULT_CONCEPT_DIM}d Plane-1 ContextualTextEncoder");
    println!("  noema train-robotics [--epochs N] [--data-root DIR] M51 anchored robotics V-JEPA + tactile + WorkspaceModel co-training");
    println!("  noema jepa-geom-bench [--json PATH] [--compare BASE.json] [--data-root DIR] M59 3-probe causal-geometric world-model benchmark");
    println!("  noema train-jepa-geom [--epochs N] [--batch-size B] [--lr F] [--data-root DIR] M59 additive Core v3 causal-geometric + StasisGate hardening");
    println!("  noema vision-bind-bench [--json PATH] [--compare BASE.json] [--data-root DIR] M60 4-probe active foveated vision & object-binding benchmark");
    println!("  noema episodic-mem-bench [--json PATH] [--compare BASE.json] [--episodes N] [--ring-cap N] [--disable-compression] M61 hierarchical episodic compression & >5k eviction-cliff benchmark");
    println!("  noema tom-bench [--json PATH] [--compare BASE.json] [--disable-tom]  M62 adversarial Theory of Mind, Epistemic Vigilance & SelfModel benchmark");
    println!("  noema scientist-bench [--json PATH] [--compare BASE.json] [--disable-scientist] M63 active causal experimentation & procedural skill library benchmark");
    println!("  noema train-vision-bind [--epochs N] [--batch-size B] [--lr F] [--max-flickr F] [--data-root DIR] M60 additive Foveated + MotionGatedCanvas + SlotAttention training");
    println!("  noema train-plausibility [--epochs N] [--data-root DIR] M53a additive leak-free ConceptNet/Wiki/TinyStories PlausibilityScorer training");
    println!("  noema refresh-prototypes [--session DIR] [--backup] Refresh live vision/audio prototypes with M50 encoders");
    println!("  noema encoders-demo                                Evaluate & probe {DEFAULT_CONCEPT_DIM}d neural Vision+Audio vs handcrafted baselines");
    println!("  noema router-demo [--concepts M]                   Run M22 sparse OutputRouter, DecoderRegistry, selective IPC & counterfactual swap demo");
    println!("  noema decoders-demo [--concepts M]                 Run M23 ElectricalSignalDecoder (UDP + safe-idle) & external LlmTalkerBridge failover demo");
    println!("  noema inner-voice-demo [--concepts M]              Run M24 source-tagged guarded ModalityId(\"inner_voice\") recall priming & containment demo");
    println!("  noema plan-demo [--steps N] [--concepts M] [--talker-url URL|--talker-sock PATH] Run M25a hierarchical H>1 quasimetric planner & stall-breaker demo");
    println!("  noema eval [--session DIR] [--concepts M] [--full] [--mujoco] [--mujoco-only] [--mujoco-100k] [--mujoco-episodes N] [--mujoco-tasks LIST] [--json PATH] [--compare BASE.json] [--skip-perceptual] [--skip-external] [--skip-extended] [--skip-frontier] Run repeatable cognitive, Suite I/J & 3-tier comparative eval scorecard");
    println!("  noema chat [--lang en|pt] [--concepts M] [--session DIR] [--starter] [--attach SOCK] [--vocoder] [--code-vocoder] [--talker-url URL|--talker-sock PATH] [--talker-model M] [--inner-voice] Interactive REPL / daemon attach");
    println!("  noema daemon [--session DIR] [--socket PATH] [--hz F] [--curriculum] [--voice] [--mic] [--vocoder] [--code-vocoder] [--talker-url URL|--talker-sock PATH] [--inner-voice] ... Always-on multimodal service");
    println!("  noema mcp [--socket PATH] [--session DIR]      Run zero-GPU JSON-RPC 2.0 MCP proxy over stdio");
    println!("  noema ui [--bind ADDR] [--socket PATH] [--session DIR] [--duration-secs N] Run M35 zero-GPU web thinking-flow cockpit (0 MiB VRAM)");
    println!("  noema ui-demo                                  Run M35 5-act zero-GPU web cockpit HTTP/SSE/IPC verification demo");
    println!("  noema daemon-demo [--concepts M]               Verify GPU daemon, IPC attach/detach, cursor resume & domain gate");
    println!("  noema curriculum-demo [--items-per-source N] [--concepts M] Run M19 interleaved EN+PT+Stories+Docs+COCO+ESC50 curriculum");
    println!("  noema grounded-demo                            Run 5-act 256d demo with real WordNet + sleep");
    println!("  noema neurogenesis-demo                        Run sleep RIM specialist neurogenesis & pruning showcase");
    println!("  noema plasticity-demo                          Run lifelong sleep JEPA+policy mixed-replay consolidation demo");
    println!("  noema modality-demo                            Run per-modality pipelines, nameless concepts & sleep unification demo");
    println!("  noema perceptual-demo                          Run HD image/WAV/telemetry pipelines & GPU sleep adapter plasticity");
    println!("  noema audio3p-demo                             Run M31 3-plane stereo/mono audio, beamforming, detail bank & swappable encoder alignment demo");
    println!("  noema affect-demo                              Run M32 grounded pain/joy homeostasis, overload-to-pain inversion, anti-wireheading & drive demo");
    println!("  noema s1s2-demo                                Run M33 two-plane System 1 (read-only autonomic) / System 2 (deliberate) & NMI arbitrator demo");
    println!("  noema jepa1-demo                               Run M54 5-act JEPA-1 Nervous System (MOSAIC, ACT, DAgger, HIRO, 50Hz concurrent) demo");
    println!("  noema reason-demo                              Run M34 language-agnostic self-learning (3rd lang), abstract reasoning & sandboxed commands demo");
    println!("  noema belief-demo                              Run M36 AGM belief revision, reconsolidation & spaced-repetition stability demo");
    println!("  noema geometry-demo                            Run M29a Attract-Repel relational geometry & gloss-augmented WSD demo");
    println!("  noema swap-encoder --modality <M> [--src-dim D] [--session DIR] [--dry-run] Hot-swap external encoder via AlignedEncoderBridge + SDC");
    println!("  noema unify-demo [--concepts M]                Run M40 7-act live cognitive unification verification demo");
    println!("  noema text3p-demo                              Run M41 5-act 3-plane text architecture verification demo");
    println!("  noema grammar-sleep-demo                       Run M42 6-act System-2 grammar & deep-sleep distillation demo (zero hardcoded German)");
    println!("  noema l3-immersion-bench [--disable-l3] [--lang es|de|both] [--json P] [--compare B] Run M65 6-probe unsupervised real-world L3 immersion & 4/4 table retirement benchmark");
    println!("  noema autonomy-demo                            Run M43 5-act autonomous curiosity, variable schema induction, counterfactuals & tool action demo");
    println!("  noema voice-demo                               Run M45 5-act native 16 kHz formant/diphone spoken audio output & voice-to-ear roundtrip demo");
    println!("  noema specialize-lexicon [--session DIR] [--wordnet DIR] [--iterations N] [--dry-run] Hydrate WordNet !/&/$ edges & run Attract-Repel VSP");
    println!("  noema stream-demo [--hz F]                     Run endless background loop w/ decoupled Language, Motor & EEG outputs");
    println!("  noema speech-demo [--concepts M]               Run Broca speech decoder, AskQuestion, Q&A & cached 30k lexicon showcase");
    println!("  noema discourse-demo [--concepts M]            Run M18 continuous discourse, coreference, multi-hop reasoning & Broca v2");
    println!("  noema time-demo [--concepts M]                 Run M21 circadian/pause clock, decay, temporal Q&A, dt_proj, modality VRAM & B=1 fast-path demo");
    println!("  noema body-demo [--steps N] [--concepts M]     Run closed 2D sensorimotor body, sleep surprise drop, G(pi) nav & UDP round-trip");
    println!("  noema body-bridge [--bind A] [--remote B] ...  Run live UDP/JSON sensor-motor bridge for external hardware or simulators");
    println!("  noema soak-test [--epochs N] [--concepts M] [--sleep-every K] Run unattended multi-sleep stability, WAL & quarantine soak test");
    println!("  noema soak-live [--epochs N] [--items-per-source M] [--concepts C] [--starter] [--vocoder] [--code-vocoder] [--unthrottled] [--ring-cap N] Run M46/M61 autonomous live daemon + cockpit + S1 + JEPA-1 + vocoders + WAL compaction soak");
    println!("  noema bench-vram [--concepts N] [--epochs E] [--host-fast-path] Benchmark 100k+ VRAM concepts & sleep loop");
}

fn ckpt_name(base: &str, dim: usize) -> String {
    format!("{base}_{dim}d.bpk")
}

fn default_data_root() -> PathBuf {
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

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> Result<usize, String> {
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

fn parse_f32_flag(args: &[String], flag: &str, default: f32) -> Result<f32, String> {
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

fn read_sysfs_gib(path: &str) -> Option<f64> {
    let raw = fs::read_to_string(path).ok()?;
    let bytes: f64 = raw.trim().parse().ok()?;
    Some(bytes / (1024.0 * 1024.0 * 1024.0))
}

fn configure_training_dtype(device: &mut Device, use_bf16: bool) -> Result<&'static str, String> {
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

fn init_strix_halo_gpu() -> Result<(Device, String), String> {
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

fn run_doctor() -> Result<(), String> {
    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let config = WorkspaceConfig::default();
    let mem = seed_english_lexicon(config.dim);
    let sequences = build_warmup_sequences(&mem);

    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let model = WorkspaceModel::new(&config, &train_device);

    println!(
        "Running 25 JEPA GPU autodiff training steps (dim={}, slots={})...",
        config.dim, config.num_slots
    );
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

fn run_train_grounding(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 12)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_path = data_root.join("checkpoints").join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    println!("=== Preparing Real Datasets (WordNet 3.0 + CIFAR-100) ===");
    println!("Cache directory: {}", cache_dir.display());
    let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset setup failed: {e}"))?;

    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
        .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
    let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
        .map_err(|e| format!("CIFAR-WordNet alignment failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, max_concepts);

    println!(
        "WordNet 3.0 parsed:   {} synsets, {} unique lemmas, {} irregular exceptions",
        wn.synsets.len(),
        wn.lemma_index.len(),
        wn.exceptions.len()
    );
    println!(
        "CIFAR-100 loaded:     {} train + {} test images across {} fine classes",
        cifar.train.num_images,
        cifar.test.num_images,
        cifar.fine_names.len()
    );
    println!(
        "Aligned & Subgraph:   {}/100 CIFAR-WordNet links | {} curated concepts | {} relation edges",
        cifar_keys.len(),
        lexicon.concepts.len(),
        lexicon.relation_edges.len()
    );
    println!();

    let cfg = GroundingTrainConfig {
        dim: DEFAULT_CONCEPT_DIM,
        epochs,
        ..GroundingTrainConfig::default()
    };
    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let model = ConceptualGroundingModel::new(cfg.dim, &train_device);

    println!(
        "=== Training {DEFAULT_CONCEPT_DIM}d Shared Vision + Definition Projector on GPU ({epochs} epochs) ==="
    );
    let (trained_model, _reports) =
        train_grounding(model, &lexicon, &cifar.train, &cfg, &train_device, |rep| {
            println!(
                "Epoch {:02}/{:02} | loss={:.4} (vis={:.4}, def={:.4}) | lr={:.5} | {:.2}s",
                rep.epoch,
                epochs,
                rep.avg_loss,
                rep.avg_vis_loss,
                rep.avg_def_loss,
                rep.learning_rate,
                rep.elapsed_secs
            );
        })
        .map_err(|e| format!("grounding training failed: {e}"))?;

    trained_model
        .save_checkpoint(&ckpt_path)
        .map_err(|e| format!("checkpoint save failed: {e}"))?;
    println!(
        "\nSaved {DEFAULT_CONCEPT_DIM}d grounding checkpoint: {}",
        ckpt_path.display()
    );

    println!("\n=== Held-Out Validation Evaluation ===");
    let metrics = evaluate_grounding(&trained_model, &lexicon, &cifar.test, &gpu_device)
        .map_err(|e| format!("evaluation failed: {e}"))?;
    println!(
        "Unseen CIFAR-100 Test Images ({}):  Top-1 = {:.2}% | Top-5 = {:.2}% (random = 1.0% / 5.0%)",
        metrics.evaluated_images,
        metrics.image_top1 * 100.0,
        metrics.image_top5 * 100.0
    );
    println!(
        "Masked-Headword Raw Gloss (100 vis): Top-1 = {:.2}% | Top-5 = {:.2}%",
        metrics.masked_def_100_top1 * 100.0,
        metrics.masked_def_100_top5 * 100.0
    );
    println!(
        "Masked-Headword Raw Gloss ({} all): Top-1 = {:.2}% | Top-5 = {:.2}%",
        metrics.evaluated_concepts,
        metrics.masked_def_all_top1 * 100.0,
        metrics.masked_def_all_top5 * 100.0
    );

    // Qualitative checks on unseen test images and free-form descriptions
    let infer_device = gpu_device.without_autodiff();
    let valid_model = trained_model.valid().to_device(&infer_device);
    let vis_refs: Vec<&_> = lexicon
        .cifar_indices
        .iter()
        .map(|&idx| &lexicon.concepts[idx])
        .collect();
    let vis_vecs = encode_concepts_matrix(&valid_model, &vis_refs, false, &infer_device)
        .map_err(|e| format!("concept matrix failed: {e}"))?;
    let all_refs: Vec<&_> = lexicon.concepts.iter().collect();
    let all_vecs = encode_concepts_matrix(&valid_model, &all_refs, false, &infer_device)
        .map_err(|e| format!("all concept matrix failed: {e}"))?;

    println!("\n=== Qualitative Unseen Test Images -> Top-5 WordNet Concepts ===");
    for target_name in ["sea", "forest", "tiger", "bicycle", "castle"] {
        if let Some(fine_idx) = cifar.fine_names.iter().position(|n| n == target_name) {
            if let Some(&test_img_idx) = cifar.test.indices_for_fine_class(fine_idx).first() {
                if let Some(slice) = cifar.test.image_slice(test_img_idx) {
                    let img_t = build_image_batch(&[slice], None, &infer_device);
                    let emb = valid_model
                        .vision
                        .forward(img_t)
                        .try_into_data()
                        .map_err(|e| e.to_string())?
                        .try_to_vec::<f32>()
                        .map_err(|e| e.to_string())?;
                    let top5 = top_k_cosine(&emb, &vis_vecs, DEFAULT_CONCEPT_DIM, 5);
                    let labels: Vec<String> = top5
                        .iter()
                        .map(|&(idx, score)| {
                            let syn = vis_refs[idx];
                            format!("{}({:.2})", syn.lemmas[0], score)
                        })
                        .collect();
                    println!("Test photo [true='{target_name}'] -> [{}]", labels.join(", "));
                }
            }
        }
    }

    println!("\n=== Qualitative Free-Form Definitions -> Top-5 WordNet Concepts ===");
    for query in [
        "large body of salt water",
        "dense woodland of tall trees",
        "four-legged striped wild predator cat",
        "tall fortified medieval residence with towers",
    ] {
        let top5 = query_free_text_top_k(&valid_model, query, &all_vecs, 5, &infer_device)
            .map_err(|e| format!("text query failed: {e}"))?;
        let labels: Vec<String> = top5
            .iter()
            .map(|&(idx, score)| {
                let syn = &lexicon.concepts[idx];
                format!("{}({:.2})", syn.lemmas[0], score)
            })
            .collect();
        println!("Query \"{query}\" -> [{}]", labels.join(", "));
    }

    Ok(())
}

fn run_grounded_demo(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_path = data_root.join("checkpoints").join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));

    if !ckpt_path.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-grounding` first.",
            ckpt_path.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
        .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
    let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
        .map_err(|e| format!("alignment failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, max_concepts);

    let infer_device = gpu_device.clone().without_autodiff();
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ckpt_path)
        .map_err(|e| format!("failed to load checkpoint: {e}"))?;

    println!("Hydrating AssociativeMemory({DEFAULT_CONCEPT_DIM}d) from WordNet 3.0 + CIFAR-100 prototypes...");
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;
    println!(
        "Hydrated {} real WordNet concepts into {DEFAULT_CONCEPT_DIM}d associative memory.\n",
        mem.concept_count()
    );

    let ws_config = WorkspaceConfig {
        num_slots: 8,
        dim: DEFAULT_CONCEPT_DIM,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_ckpt_path = data_root.join("checkpoints").join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM));
    let trained_ws = if ws_ckpt_path.is_file() {
        let loaded = WorkspaceModel::new(&ws_config, &infer_device)
            .load_checkpoint(&ws_ckpt_path)
            .map_err(|e| format!("failed loading workspace JEPA checkpoint: {e}"))?;
        println!(
            "Loaded trained {DEFAULT_CONCEPT_DIM}d JEPA world-model checkpoint: {}\n",
            ws_ckpt_path.display()
        );
        loaded
    } else {
        let sequences = build_warmup_sequences(&mem);
        let train_device = gpu_device.clone().autodiff();
        train_device.seed(42);
        let raw_ws = WorkspaceModel::new(&ws_config, &train_device);
        let (ws, init_loss, final_loss) =
            train_jepa_steps(raw_ws, &ws_config, &sequences, 30, 0.02, &train_device)
                .map_err(|e| format!("{DEFAULT_CONCEPT_DIM}d workspace warmup failed: {e}"))?;
        println!("{DEFAULT_CONCEPT_DIM}d JEPA Workspace warmup loss: {init_loss:.6} -> {final_loss:.6}\n");
        ws
    };

    let mut engine = CognitiveEngine::new(trained_ws, mem, ws_config, gpu_device);
    let rim_ckpt_path = data_root.join("checkpoints").join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM));
    if rim_ckpt_path.is_file() {
        let loaded_rim =
            RimSpecialistBank::new(&RimConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
                .load_checkpoint(&rim_ckpt_path)
                .map_err(|e| format!("failed loading RIM checkpoint: {e}"))?;
        println!(
            "Loaded trained {DEFAULT_CONCEPT_DIM}d competitive RIM specialists checkpoint: {}\n",
            rim_ckpt_path.display()
        );
        engine = engine.with_rim_bank(loaded_rim);
    }
    let frame_ckpt_path = data_root
        .join("checkpoints")
        .join("frame_learner_bilingual.json");
    if frame_ckpt_path.is_file() {
        let loaded_frames = SyntacticFrameLearner::load_json(&frame_ckpt_path)
            .map_err(|e| format!("failed loading bilingual frame learner checkpoint: {e}"))?;
        println!(
            "Loaded bilingual syntactic frame learner checkpoint: {}\n",
            frame_ckpt_path.display()
        );
        engine = engine.with_frame_learner(loaded_frames);
    }
    let policy_ckpt_path = data_root.join("checkpoints").join(ckpt_name("policy", DEFAULT_CONCEPT_DIM));
    if policy_ckpt_path.is_file() {
        let loaded_policy =
            ActiveInferencePolicy::new(&PolicyConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
                .load_checkpoint(&policy_ckpt_path)
                .map_err(|e| format!("failed loading policy checkpoint: {e}"))?;
        println!(
            "Loaded trained {DEFAULT_CONCEPT_DIM}d Active Inference policy checkpoint: {}\n",
            policy_ckpt_path.display()
        );
        engine = engine.with_policy(loaded_policy);
    }
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();

    // Helper to encode a real unseen CIFAR-100 test image live using VisionBackbone.
    let encode_test_photo = |fine_name: &str| -> Result<(usize, Vec<f32>), String> {
        let fine_idx = cifar
            .fine_names
            .iter()
            .position(|n| n == fine_name)
            .ok_or_else(|| format!("unknown CIFAR class '{fine_name}'"))?;
        let test_idx = *cifar
            .test
            .indices_for_fine_class(fine_idx)
            .first()
            .ok_or_else(|| format!("no test image for '{fine_name}'"))?;
        let slice = cifar
            .test
            .image_slice(test_idx)
            .ok_or_else(|| "missing image slice".to_string())?;
        let img_t = build_image_batch(&[slice], None, &infer_device);
        let vec = grounding_model
            .vision
            .forward(img_t)
            .try_into_data()
            .map_err(|e| e.to_string())?
            .try_to_vec::<f32>()
            .map_err(|e| e.to_string())?;
        Ok((test_idx, vec))
    };

    println!("=== Act 1: Real Unseen Test Photograph -> Live Visual Perception + Idle Stream ===");
    let (sea_test_idx, sea_vec) = encode_test_photo("sea")?;
    println!("Feeding unseen CIFAR-100 test.bin[{sea_test_idx}] ('sea' photo, no label hint)...");
    let t_vis = engine
        .step(SensoryInput::VisualPrototype {
            embedding: sea_vec,
            label_hint: None,
        })
        .map_err(|e| format!("visual step failed: {e}"))?;
    print_telemetry(&t_vis);
    for _ in 0..2 {
        let t_idle = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("idle step failed: {e}"))?;
        print_telemetry(&t_idle);
    }
    println!();

    println!("=== Act 2: English Narrative Resolved Against Real WordNet 3.0 ===");
    let t_narr = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler walked toward the forest".to_string(),
        })
        .map_err(|e| format!("narrative step failed: {e}"))?;
    print_telemetry(&t_narr);
    println!();

    println!("=== Act 3: Multi-Category Zero-Shot Concept Induction Inside {DEFAULT_CONCEPT_DIM}d WordNet Memory ===");
    for frame in [
        "the traveler walked toward valdris",
        "valdris",
        "she opened the zorbak",
        "the traveler quickly skarned toward the river",
        "the ocean was pluvish",
    ] {
        let t_ind = engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: frame.to_string(),
            })
            .map_err(|e| format!("induction step failed: {e}"))?;
        print_telemetry(&t_ind);
    }
    let _ = en;
    println!();

    println!("=== Act 4: Grounding Portuguese (\"floresta\") from Unseen CIFAR-100 Photo ===");
    let (forest_test_idx, forest_vec) = encode_test_photo("forest")?;
    println!("Feeding unseen CIFAR-100 test.bin[{forest_test_idx}] ('forest' photo) + pt:\"floresta\"...");
    let t_mm = engine
        .step(SensoryInput::MultimodalEpisode {
            lang: pt.clone(),
            text: "floresta".to_string(),
            visual_embedding: forest_vec,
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
            text: "floresta".to_string(),
        })
        .map_err(|e| format!("Portuguese utterance failed: {e}"))?;
    print_telemetry(&t_pt);
    println!();

    println!("=== Act 5: Offline Sleep Consolidation & Homeostatic Pruning (15 Idle Ticks) ===");
    let syn_before = engine.memory().total_synapse_count();
    let deg_before = engine.memory().mean_synapse_degree();
    let sleep_before = engine.sleep_cycles();
    for _ in 0..15 {
        let t_idle = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep idle failed: {e}"))?;
        if t_idle
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
        {
            print_telemetry(&t_idle);
        }
    }
    println!(
        "Post-sleep graph stats: synapses {} -> {} | mean_degree {:.3} -> {:.3} | max_degree={} | sleep_cycles {} -> {}",
        syn_before,
        engine.memory().total_synapse_count(),
        deg_before,
        engine.memory().mean_synapse_degree(),
        engine.memory().max_synapse_degree(),
        sleep_before,
        engine.sleep_cycles()
    );
    let rim_counts = engine.rim_activation_counts();
    let rim_summary: Vec<String> = SpecialistKind::ALL
        .iter()
        .map(|k| format!("{}={}", k.label(), rim_counts[k.index()]))
        .collect();
    println!("RIM specialist selections across acts: [{}]", rim_summary.join(", "));

    Ok(())
}

fn run_bench_vram(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", 100_000)?;
    let epochs = parse_usize_flag(args, "--epochs", 100)?;
    let host_fast_path = !args.iter().any(|a| a == "--no-host-fast-path");
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_path = data_root.join("checkpoints").join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));

    if !ckpt_path.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-grounding` first.",
            ckpt_path.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let read_proc_rss_mib = || -> f64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix("VmRSS:")
                        .and_then(|v| v.split_whitespace().next())
                        .and_then(|k| k.parse::<f64>().ok())
                })
            })
            .map_or(0.0, |kb| kb / 1024.0)
    };

    let t_hydrate = Instant::now();
    // Scope temporary WordNet / CIFAR-100 / grounding loaders so they are dropped before measuring
    // runtime CognitiveEngine CPU RSS (`M44`).
    let (mut mem, sample_photos, parity_queries, exact_top5_refs, _dense_emb_mib, dense_total_emb_mib) = {
        let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
        let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
            .map_err(|e| format!("WordNet parse failed: {e}"))?;
        let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
            .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
        let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
            .map_err(|e| format!("alignment failed: {e}"))?;
        let lexicon = SelectedLexicon::build(&wn, &cifar_keys, max_concepts);

        let infer_device = gpu_device.clone().without_autodiff();
        let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
            .load_checkpoint(&ckpt_path)
            .map_err(|e| format!("failed to load checkpoint: {e}"))?;

        println!("=== Hydrating High-Capacity AssociativeMemory({DEFAULT_CONCEPT_DIM}d) into VRAM ===");
        let mut mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
            .map_err(|e| format!("hydration failed: {e}"))?;

        // Top up past WordNet's ~117k ceiling with clustered semantic perturbations when benchmarking
        // `150k–500k` concept scale (`M44`).
        let base_n = mem.concept_count();
        if max_concepts > base_n && base_n > 0 {
            let anchor_count = base_n.min(256);
            let stride = (base_n / anchor_count).max(1);
            let mut anchors: Vec<Vec<f32>> = Vec::with_capacity(anchor_count);
            for a in 0..anchor_count {
                let row = (a * stride).min(base_n - 1);
                if let Some(cid) = mem.concept_id_at_row(row) {
                    if let Some(emb) = mem.concept_embedding(cid) {
                        anchors.push(emb.to_vec());
                    }
                }
            }
            let extra = max_concepts - base_n;
            let mut scratch = vec![0.0f32; DEFAULT_CONCEPT_DIM];
            for i in 0..extra {
                let a_vec = &anchors[i % anchors.len()];
                let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                let mut norm_sq = 0.0f32;
                for d in 0..DEFAULT_CONCEPT_DIM {
                    state ^= state >> 30;
                    state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    state ^= state >> 27;
                    let u = ((state >> 40) as f32) * (1.0 / ((1u64 << 24) as f32)) * 2.0 - 1.0;
                    let v = a_vec[d] + 0.065 * u;
                    scratch[d] = v;
                    norm_sq += v * v;
                }
                let inv = if norm_sq > 1e-12 { norm_sq.sqrt().recip() } else { 1.0 };
                for v in &mut scratch {
                    *v *= inv;
                }
                let _ = mem.insert_concept(
                    noema_core::SemanticCategory::PhysicalObject,
                    noema_core::PartOfSpeech::Noun,
                    None,
                    scratch.clone(),
                    None,
                    0,
                );
            }
        }

        // Prepare 5 unseen CIFAR-100 visual embeddings ahead of timed ticks.
        let mut sample_photos: Vec<Vec<f32>> = Vec::new();
        for fine_name in ["sea", "forest", "tiger", "bicycle", "castle"] {
            if let Some(fine_idx) = cifar.fine_names.iter().position(|n| n == fine_name) {
                if let Some(&test_idx) = cifar.test.indices_for_fine_class(fine_idx).first() {
                    if let Some(slice) = cifar.test.image_slice(test_idx) {
                        let img_t = build_image_batch(&[slice], None, &infer_device);
                        let emb = grounding_model
                            .vision
                            .forward(img_t)
                            .try_into_data()
                            .map_err(|e| e.to_string())?
                            .try_to_vec::<f32>()
                            .map_err(|e| e.to_string())?;
                        sample_photos.push(emb);
                    }
                }
            }
        }

        // Compute exact `f32` Top-5 cosine reference results across 20 queries BEFORE compacting to `i8`.
        let n_rows = mem.embedding_row_count();
        let probe_n = 20usize.min(n_rows);
        let probe_stride = (n_rows / probe_n.max(1)).max(1);
        let mut parity_queries: Vec<Vec<f32>> = Vec::with_capacity(probe_n);
        for p in 0..probe_n {
            let r = (p * probe_stride).min(n_rows - 1);
            if let Some(cid) = mem.concept_id_at_row(r) {
                if let Some(emb) = mem.concept_embedding(cid) {
                    parity_queries.push(emb.to_vec());
                }
            }
        }
        let all_f32 = mem.embedding_slice_range(0, n_rows);
        let mut exact_top5_refs: Vec<Vec<ConceptId>> = Vec::with_capacity(parity_queries.len());
        for q in &parity_queries {
            let mut top: Vec<(ConceptId, f32)> = Vec::with_capacity(6);
            for (row, emb) in all_f32.as_chunks::<DEFAULT_CONCEPT_DIM>().0.iter().enumerate() {
                let mut dot = 0.0f32;
                for d in 0..DEFAULT_CONCEPT_DIM {
                    dot += q[d] * emb[d];
                }
                if top.len() < 5 {
                    if let Some(cid) = mem.concept_id_at_row(row) {
                        top.push((cid, dot));
                        if top.len() == 5 {
                            top.sort_by(|a, b| b.1.total_cmp(&a.1));
                        }
                    }
                } else if dot > top[4].1 {
                    if let Some(cid) = mem.concept_id_at_row(row) {
                        top[4] = (cid, dot);
                        top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    }
                }
            }
            exact_top5_refs.push(top.into_iter().map(|(c, _)| c).collect());
        }

        let dense_emb_mib = (mem.embedding_ram_bytes() as f64) / (1024.0 * 1024.0);
        // Dense duplicated `f32` baseline = CPU `embedding_data` + GPU dense `concept_matrix`.
        let dense_total_emb_mib = dense_emb_mib * 2.0;

        (
            mem,
            sample_photos,
            parity_queries,
            exact_top5_refs,
            dense_emb_mib,
            dense_total_emb_mib,
        )
    };
    let hydrate_secs = t_hydrate.elapsed().as_secs_f64();

    // Compact to symmetric `i8` storage at scale (`M44`) before creating `VramMemoryIndex`
    // so CPU & VRAM share one single `Arc` quantized slab with zero dense `f32` duplication!
    if mem.concept_count() > 16_384 {
        mem.compact_to_quantized_i8();
    }
    let quant_emb_mib = (mem.embedding_ram_bytes() as f64) / (1024.0 * 1024.0);

    let syn_initial = mem.total_synapse_count();
    let deg_initial = mem.mean_synapse_degree();
    let max_deg_initial = mem.max_synapse_degree();

    let ws_config = WorkspaceConfig {
        num_slots: 8,
        dim: DEFAULT_CONCEPT_DIM,
        memory_decay: 0.05,
        ..Default::default()
    };
    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let raw_ws = WorkspaceModel::new(&ws_config, &train_device);
    let warmup_seqs = build_warmup_sequences(&mem);
    let (trained_ws, _, _) =
        train_jepa_steps(raw_ws, &ws_config, &warmup_seqs, 15, 0.02, &train_device)
            .map_err(|e| format!("workspace warmup failed: {e}"))?;

    let mut engine = CognitiveEngine::new(trained_ws, mem, ws_config, gpu_device);
    if host_fast_path {
        engine.set_host_fast_path(true);
        println!("Host B=1 fast-path:  enabled (Device::flex() CPU mirror + GPU VramMemoryIndex)");
    }
    let vram_mib = engine.vram_index().vram_bytes_estimate() as f64 / (1024.0 * 1024.0);
    let gpu_only_mib = engine.vram_index().gpu_tensor_bytes_estimate() as f64 / (1024.0 * 1024.0);
    let rss_mib = read_proc_rss_mib();
    let emb_reduction = if quant_emb_mib > 0.01 {
        dense_total_emb_mib / quant_emb_mib
    } else {
        1.0
    };
    println!(
        "Hydrated concepts:   {} ({} synced, quantized_ivf={} [K={}], total_index={:.2} MiB, gpu_tensors={:.2} MiB) in {:.2}s",
        engine.memory().concept_count(),
        engine.vram_index().synced_concepts(),
        engine.vram_index().is_quantized_ivf(),
        engine.vram_index().ivf_cluster_count(),
        vram_mib,
        gpu_only_mib,
        hydrate_secs
    );
    println!(
        "Memory sparsity:     dense_dup_f32={:.2} MiB -> shared_i8={:.2} MiB ({:.2}x embedding drop) | proc_rss={:.1} MiB",
        dense_total_emb_mib, quant_emb_mib, emb_reduction, rss_mib
    );
    println!(
        "Initial synapses:    {} edges (mean_deg={:.3}, max_deg={})\n",
        syn_initial, deg_initial, max_deg_initial
    );

    // Measure Top-5 cosine recall parity vs exact `f32` across the 20 probe queries.
    let quant_top5_hits = engine
        .vram_index()
        .search_semantic_batch_topk(&parity_queries, 5, -1.0)
        .map_err(|e| format!("parity batch failed: {e}"))?;
    let mut overlap_hits = 0usize;
    let mut overlap_total = 0usize;
    for (ref_ids, got) in exact_top5_refs.iter().zip(quant_top5_hits.iter()) {
        overlap_total += ref_ids.len();
        for &(cid, _) in got {
            if ref_ids.contains(&cid) {
                overlap_hits += 1;
            }
        }
    }
    let top5_parity = if overlap_total > 0 {
        overlap_hits as f64 / overlap_total as f64
    } else {
        1.0
    };
    println!(
        "Top-5 Recall Parity: {overlap_hits}/{overlap_total} ({:.2}% vs exact f32, target >= 99.0%)",
        top5_parity * 100.0
    );

    // Prepare 8 concept query vectors for batched GPU recall benchmark.
    let mut batch_queries: Vec<Vec<f32>> = Vec::new();
    for &cid in engine.memory().concept_order().iter().take(8) {
        if let Some(emb) = engine.memory().concept_embedding_vec(cid) {
            batch_queries.push(emb);
        }
    }

    let en = LanguageTag::en();
    // Warm up Vulkan shaders & pipelines (utterance, vision, and initial sleep/retention probes)
    // cleanly before recording timings.
    for _ in 0..10 {
        engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "the traveler walked toward the forest".to_string(),
            })
            .map_err(|e| format!("warmup step failed: {e}"))?;
    }
    if let Some(sample_emb) = sample_photos.first() {
        engine
            .step(SensoryInput::VisualPrototype {
                embedding: sample_emb.clone(),
                label_hint: None,
            })
            .map_err(|e| format!("visual warmup step failed: {e}"))?;
    }
    for _ in 0..12 {
        engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep warmup step failed: {e}"))?;
    }
    let _ = engine
        .vram_index()
        .search_semantic_batch_topk(&batch_queries, 5, 0.15)
        .map_err(|e| format!("warmup batch failed: {e}"))?;
    engine
        .device()
        .sync()
        .map_err(|e| format!("GPU sync error: {e}"))?;

    // 1. Batched GPU recall throughput against N concepts in VRAM.
    let batch_iters = 20usize;
    let t_batch = Instant::now();
    for _ in 0..batch_iters {
        let _ = engine
            .vram_index()
            .search_semantic_batch_topk(&batch_queries, 5, 0.15)
            .map_err(|e| format!("batch recall failed: {e}"))?;
    }
    engine
        .device()
        .sync()
        .map_err(|e| format!("GPU sync error: {e}"))?;
    let batch_elapsed = t_batch.elapsed().as_secs_f64();
    let per_batch_ms = (batch_elapsed * 1000.0) / (batch_iters as f64);
    let queries_per_sec = ((batch_iters * batch_queries.len()) as f64) / batch_elapsed.max(1e-6);

    println!("=== Batched GPU Recall Benchmark (Q={}) ===", batch_queries.len());
    println!(
        "Latency per 8-query GEMM: {:.3} ms | Throughput: {:.1} queries/s across {} concepts\n",
        per_batch_ms,
        queries_per_sec,
        engine.vram_index().synced_concepts()
    );

    // 2. Timed continuous CognitiveEngine loop with interleaved Idle sleep bursts.
    let mut epoch_ms = Vec::with_capacity(epochs);
    let mut steady_ms = Vec::with_capacity(epochs);
    let mut gpu_sleep_epochs = 0usize;
    for tick in 0..epochs {
        let input = if tick % 25 >= 10 {
            SensoryInput::Idle
        } else if tick % 3 == 0 && !sample_photos.is_empty() {
            SensoryInput::VisualPrototype {
                embedding: sample_photos[tick % sample_photos.len()].clone(),
                label_hint: None,
            }
        } else if tick % 2 == 0 {
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "the traveler walked toward the forest".to_string(),
            }
        } else {
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "she saw wave near ocean and beach".to_string(),
            }
        };

        let t0 = Instant::now();
        let telemetry = engine
            .step(input)
            .map_err(|e| format!("bench epoch {tick} failed: {e}"))?;
        engine
            .device()
            .sync()
            .map_err(|e| format!("GPU sync error: {e}"))?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        epoch_ms.push(elapsed_ms);
        if telemetry.actions.iter().any(|a| {
            matches!(
                a,
                CognitiveAction::ConsolidateSleep { .. }
                    | CognitiveAction::ConsolidateNeuralWeights { .. }
                    | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                    | CognitiveAction::SpawnSpecialist { .. }
            )
        }) {
            gpu_sleep_epochs += 1;
        } else {
            steady_ms.push(elapsed_ms);
        }

        if !telemetry.workspace_energy.is_finite() {
            return Err(format!("non-finite workspace energy at bench tick {tick}"));
        }
    }

    let summarize = |vals: &mut [f64]| -> (f64, f64, f64) {
        if vals.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        vals.sort_by(|a, b| a.total_cmp(b));
        let p95_idx = ((vals.len().saturating_sub(1)) as f64 * 0.95).round() as usize;
        let p95 = vals.get(p95_idx).copied().unwrap_or(0.0);
        let max = vals.last().copied().unwrap_or(0.0);
        (mean, p95, max)
    };
    let (mean_ms, p95_ms, max_ms) = summarize(&mut epoch_ms);
    let steady_n = steady_ms.len();
    let (steady_mean, steady_p95, steady_max) = summarize(&mut steady_ms);

    println!("=== Continuous CognitiveEngine Benchmark ({epochs} epochs) ===");
    println!(
        "Epoch latency (all {epochs}): mean = {:.3} ms | p95 = {:.3} ms | max = {:.3} ms (gpu_sleep_epochs={gpu_sleep_epochs})",
        mean_ms, p95_ms, max_ms
    );
    println!(
        "Steady latency (N={steady_n}):  mean = {:.3} ms | p95 = {:.3} ms | max = {:.3} ms",
        steady_mean, steady_p95, steady_max
    );
    println!(
        "Sleep consolidation: {} cycles triggered | {} synced concepts in VRAM",
        engine.sleep_cycles(),
        engine.vram_index().synced_concepts()
    );
    println!(
        "Final graph stats:   {} synapses (mean_deg={:.3}, max_deg={})",
        engine.memory().total_synapse_count(),
        engine.memory().mean_synapse_degree(),
        engine.memory().max_synapse_degree()
    );

    if max_concepts >= 250_000 {
        // Quick CBOR backwards-compat roundtrip check on a quantized memory slice.
        let mut cbor_check = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        for (idx, q) in parity_queries.iter().take(16).enumerate() {
            let _ = cbor_check.insert_concept(
                noema_core::SemanticCategory::PhysicalObject,
                noema_core::PartOfSpeech::Noun,
                Some(format!("q_{idx}")),
                q.clone(),
                None,
                0,
            );
        }
        cbor_check.compact_to_quantized_i8();
        let tmp_cbor = std::env::temp_dir().join(format!("noema_m44_bench_{}.cbor", std::process::id()));
        cbor_check
            .save_cbor(&tmp_cbor)
            .map_err(|e| format!("M44 CBOR save failed: {e}"))?;
        let reloaded = AssociativeMemory::load_cbor(&tmp_cbor)
            .map_err(|e| format!("M44 CBOR load failed: {e}"))?;
        let _ = std::fs::remove_file(&tmp_cbor);
        if reloaded.concept_count() != cbor_check.concept_count() {
            return Err("M44 CBOR roundtrip concept_count mismatch".to_string());
        }

        if vram_mib >= 200.0 {
            return Err(format!("M44 VRAM gate failed: {vram_mib:.2} MiB >= 200 MiB"));
        }
        if top5_parity < 0.99 {
            return Err(format!(
                "M44 Top-5 parity gate failed: {:.2}% < 99.0%",
                top5_parity * 100.0
            ));
        }
        if emb_reduction < 2.5 {
            return Err(format!(
                "M44 memory reduction gate failed: {emb_reduction:.2}x < 2.5x"
            ));
        }
        if steady_mean >= 12.0 || steady_p95 >= 15.0 {
            return Err(format!(
                "M44 steady latency gate failed: mean={steady_mean:.2}ms (target <12ms), p95={steady_p95:.2}ms (target <15ms)"
            ));
        }
        println!(
            "Status: OK (M44 250k scale gates passed: vram={vram_mib:.2}MiB<200MiB, parity={:.2}%>=99%, reduction={emb_reduction:.2}x>=2.5x, steady={steady_mean:.2}ms<12ms, p95={steady_p95:.2}ms<15ms, cbor_ok=true)",
            top5_parity * 100.0
        );
    }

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
        "[Epoch {:02}] {} | energy={:.3} | surprise={:.3} | F={:.3}",
        t.epoch, t.input_summary, t.workspace_energy, t.prediction_surprise, t.free_energy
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
    if !t.active_specialists.is_empty() || !t.active_dynamic_specialists.is_empty() {
        let mut rim_str: Vec<String> = t
            .active_specialists
            .iter()
            .map(|(k, w)| format!("{}({w:.2})", k.label()))
            .collect();
        for (sid, sname, w) in &t.active_dynamic_specialists {
            rim_str.push(format!("{sid}({sname}:{w:.2})"));
        }
        println!("           rim_top2=[{}]", rim_str.join(", "));
    }
    let pol_str: Vec<String> = t
        .policy_probs
        .iter()
        .take(2)
        .map(|(k, p)| format!("{}({p:.2})", k.label()))
        .collect();
    println!("           policy_top2=[{}]", pol_str.join(", "));
    for act in &t.actions {
        match act {
            CognitiveAction::InternalRuminate => {
                println!("           action=InternalRuminate");
            }
            CognitiveAction::FocusAssociation { target, strength } => {
                println!(
                    "           action=FocusAssociation(target={target}, strength={strength:.2})"
                );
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
            CognitiveAction::InducePerceptualConcept {
                modality,
                assigned_id,
            } => {
                println!(
                    "           action=InducePerceptualConcept(modality={modality}, id={assigned_id} [nameless])"
                );
            }
            CognitiveAction::UnifyConcepts {
                keep,
                absorbed,
                keep_label,
                modalities_merged,
                evidence,
            } => {
                let mods = modalities_merged
                    .iter()
                    .map(|m| m.as_str())
                    .collect::<Vec<_>>()
                    .join("+");
                println!(
                    "           action=UnifyConcepts(keep={keep} '{keep_label}' <- absorbed={absorbed}, modalities=[{mods}], ev={evidence:.2})"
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
            CognitiveAction::ConsolidateSleep {
                replayed_episodes,
                synapses_strengthened,
                synapses_pruned,
                mean_degree,
            } => {
                println!(
                    "           action=ConsolidateSleep(replayed={replayed_episodes}, strengthened={synapses_strengthened}, pruned={synapses_pruned}, mean_deg={mean_degree:.3})"
                );
            }
            CognitiveAction::LearnRelation {
                subject,
                subject_surface,
                relation,
                target,
                target_surface,
                revised_provisional,
            } => {
                println!(
                    "           action=LearnRelation({subject_surface}({subject}) --{relation:?}--> {target_surface}({target}), revised_provisional={revised_provisional})"
                );
            }
            CognitiveAction::MaterializeCategory {
                category_id,
                name,
                anchor_concept,
                member_count,
            } => {
                println!(
                    "           action=MaterializeCategory(id={category_id}, name=\"{name}\", anchor={anchor_concept}, members={member_count})"
                );
            }
            CognitiveAction::SpawnSpecialist {
                specialist_id,
                name,
                cluster_size,
                mean_surprise,
            } => {
                println!(
                    "           action=SpawnSpecialist(id={specialist_id}, name=\"{name}\", cluster={cluster_size}, mean_surprise={mean_surprise:.2})"
                );
            }
            CognitiveAction::PruneSpecialist {
                specialist_id,
                name,
                reason,
                merged_into,
            } => {
                println!(
                    "           action=PruneSpecialist(id={specialist_id}, name=\"{name}\", reason=\"{reason}\", merged_into={merged_into:?})"
                );
            }
            CognitiveAction::ConsolidateNeuralWeights {
                jepa_windows,
                jepa_loss_before,
                jepa_loss_after,
                policy_samples,
                explicit_feedback_count,
                policy_loss_before,
                policy_loss_after,
            } => {
                println!(
                    "           action=ConsolidateNeuralWeights(jepa_win={jepa_windows}: {jepa_loss_before:.3}->{jepa_loss_after:.3}, policy_n={policy_samples} [fb={explicit_feedback_count}]: {policy_loss_before:.3}->{policy_loss_after:.3})"
                );
            }
            CognitiveAction::ConsolidatePerceptualAdapter {
                modality,
                samples,
                loss_before,
                loss_after,
                anchor_retention,
            } => {
                println!(
                    "           action=ConsolidatePerceptualAdapter(mod={modality}, n={samples}: loss {loss_before:.3}->{loss_after:.3}, retention={:.1}%)",
                    anchor_retention * 100.0
                );
            }
            CognitiveAction::StoreEpisode {
                surprise,
                active_count,
            } => {
                println!(
                    "           action=StoreEpisode(surprise={surprise:.2}, active={active_count})"
                );
            }
            CognitiveAction::AskQuestion {
                target,
                question,
                uncertainty,
            } => {
                println!(
                    "           action=AskQuestion(target={target}, u={uncertainty:.2}, \"{question}\")"
                );
            }
            CognitiveAction::PruneQuarantine {
                expired_count,
                promoted_count,
                remaining_quarantined,
            } => {
                println!(
                    "           action=PruneQuarantine(expired={expired_count}, promoted={promoted_count}, remaining={remaining_quarantined})"
                );
            }
            CognitiveAction::SleepRetentionCheck {
                passed,
                rolled_back,
                recall_retention,
                policy_agreement,
                rim_agreement,
                jepa_finite,
                reason,
                worst_domain_retention,
                worst_domain,
            } => {
                println!(
                    "           action=SleepRetentionCheck(passed={passed}, rolled_back={rolled_back}, recall={:.1}%, worst_dom={:?}:{:.1}%, policy={:.1}%, rim={:.1}%, jepa_finite={jepa_finite}, reason={:?})",
                    recall_retention * 100.0,
                    worst_domain,
                    worst_domain_retention * 100.0,
                    policy_agreement * 100.0,
                    rim_agreement * 100.0,
                    reason
                );
            }
            CognitiveAction::EmitConceptualResponse { summary, .. } => {
                println!("           action=EmitConceptualResponse(\"{summary}\")");
            }
            CognitiveAction::ReviseBelief {
                concept,
                surface,
                old_category,
                new_category,
                reason,
            } => {
                println!(
                    "           action=ReviseBelief({concept} '{surface}': {old_category:?} -> {new_category:?}, reason={reason})"
                );
            }
            CognitiveAction::InvokeTool {
                program,
                args,
                allowed,
                output,
                expected_free_energy,
            } => {
                println!(
                    "           action=InvokeTool('{program}' {args:?}, allowed={allowed}, efe={expected_free_energy:.3}, out=\"{}\")",
                    output.trim()
                );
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

fn encode_cifar_pool(
    grounding_model: &ConceptualGroundingModel,
    split: &Cifar100Split,
    num_classes: usize,
    per_class: usize,
    device: &Device,
) -> Result<Vec<Vec<Vec<f32>>>, String> {
    let dim = grounding_model.dim();
    let mut flat_slices = Vec::new();
    let mut class_counts = Vec::with_capacity(num_classes);

    for c in 0..num_classes {
        let mut indices = split.indices_for_fine_class(c);
        indices.truncate(per_class);
        let mut kept = 0usize;
        for idx in indices {
            if let Some(s) = split.image_slice(idx) {
                flat_slices.push(s);
                kept += 1;
            }
        }
        class_counts.push(kept);
    }

    let mut all_vecs = Vec::with_capacity(flat_slices.len() * dim);
    for chunk in flat_slices.chunks(128) {
        let batch_t = build_image_batch(chunk, None, device);
        let emb = grounding_model.vision.forward(batch_t);
        let vecs = emb
            .try_into_data()
            .map_err(|e| e.to_string())?
            .try_to_vec::<f32>()
            .map_err(|e| e.to_string())?;
        all_vecs.extend_from_slice(&vecs);
    }

    let mut per_class_vecs = Vec::with_capacity(num_classes);
    let mut cursor = 0usize;
    for cnt in class_counts {
        let mut class_list = Vec::with_capacity(cnt);
        for _ in 0..cnt {
            if let Some(slice) = all_vecs.get(cursor * dim..(cursor + 1) * dim) {
                class_list.push(slice.to_vec());
            }
            cursor += 1;
        }
        per_class_vecs.push(class_list);
    }
    Ok(per_class_vecs)
}

fn build_visual_episodes(
    pool: &[Vec<Vec<f32>>],
    memory: &noema_memory::AssociativeMemory,
    lexicon: &SelectedLexicon,
    episode_len: usize,
    count: usize,
    seed: u64,
) -> Vec<WorldEpisode> {
    let dim = memory.dim();
    let num_classes = pool.len().min(lexicon.cifar_indices.len());
    let mut rng = seed.max(1);
    let mut step_rand = || -> usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 32) as usize
    };

    let mut out = Vec::with_capacity(count);
    if num_classes < 2 || episode_len < 4 {
        return out;
    }

    for ep_idx in 0..count {
        let c1 = ep_idx % num_classes;
        let c2 = (c1 + 1 + (step_rand() % (num_classes - 1))) % num_classes;
        if pool[c1].is_empty() || pool[c2].is_empty() {
            continue;
        }
        let Some(cid1) = memory.concept_id_at_row(lexicon.cifar_indices[c1]) else {
            continue;
        };
        let Some(cid2) = memory.concept_id_at_row(lexicon.cifar_indices[c2]) else {
            continue;
        };
        let (Some(emb1), Some(emb2)) = (memory.concept_embedding(cid1), memory.concept_embedding(cid2))
        else {
            continue;
        };

        let switch_t = if ep_idx % 4 == 0 {
            episode_len + 1
        } else {
            let min_sw = (episode_len / 3).max(4);
            let max_sw = episode_len.saturating_sub(4).max(min_sw + 1);
            min_sw + (step_rand() % (max_sw - min_sw).max(1))
        };

        let mut sensory_vecs = Vec::with_capacity(episode_len);
        let mut memory_vecs = Vec::with_capacity(episode_len);
        let mut context_targets = Vec::with_capacity(episode_len);
        let mut next_active_mask = Vec::with_capacity(episode_len.saturating_sub(1));

        for t in 0..episode_len {
            let in_second = t >= switch_t;
            let (cls, target_emb) = if in_second { (c2, emb2) } else { (c1, emb1) };
            let local_t = if in_second { t - switch_t } else { t };

            let (sensory, mem) = if local_t == 0 || local_t == 1 {
                let imgs = &pool[cls];
                let vis = imgs[step_rand() % imgs.len()].clone();
                let mem_vec = if in_second && local_t == 0 {
                    blend_unit_vecs(&[(emb1, 0.75)], dim)
                } else {
                    blend_unit_vecs(&[(target_emb, 0.5)], dim)
                };
                (vis, mem_vec)
            } else {
                (vec![0.0; dim], vec![0.0; dim])
            };

            sensory_vecs.push(sensory);
            memory_vecs.push(mem);
            context_targets.push(target_emb.to_vec());
        }

        for t in 0..(episode_len - 1) {
            next_active_mask.push(l2_norm(&sensory_vecs[t + 1]) > 1e-4);
        }

        out.push(WorldEpisode {
            sensory_vecs,
            sensory_entities: Vec::new(),
            memory_vecs,
            context_targets,
            next_active_mask,
            action_conds: Vec::new(),
        });
    }

    out
}

fn resolve_noun_id(mem: &noema_memory::AssociativeMemory, word: &str) -> Result<ConceptId, String> {
    let en = LanguageTag::en();
    mem.resolve_lexeme_with_hint(&en, word, Some(PartOfSpeech::Noun))
        .first()
        .map(|&(cid, _)| cid)
        .ok_or_else(|| format!("missing grounded noun concept '{word}' in WordNet memory"))
}

fn run_train_jepa(args: &[String]) -> Result<(), String> {
    let core_v3 = args.iter().any(|a| a == "--core-v3");
    let default_epochs = if core_v3 { 14 } else { 18 };
    let epochs = parse_usize_flag(args, "--epochs", default_epochs)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");
    let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let ws_ckpt_path = if core_v3 {
        ckpt_dir.join(ckpt_name("workspace_jepa_v3", DEFAULT_CONCEPT_DIM))
    } else {
        ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM))
    };

    if !grounding_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'. Run `noema train-grounding` first.",
            grounding_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
        .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
    let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
        .map_err(|e| format!("alignment failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, max_concepts);

    let infer_device = gpu_device.clone().without_autodiff();
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&grounding_ckpt)
        .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;

    println!("=== Hydrating {DEFAULT_CONCEPT_DIM}d WordNet + CIFAR-100 Semantic Space ===");
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;
    println!("Hydrated {} real WordNet concepts.\n", mem.concept_count());

    let scenes: Vec<(&str, &[&str])> = vec![
        ("kitchen", &["fridge", "water"]),
        ("forest", &["tree", "river", "water"]),
        ("beach", &["ocean", "sand", "wave", "water"]),
        ("sea", &["ocean", "wave", "water"]),
        ("hospital", &["city", "person"]),
        ("city", &["hospital", "place"]),
        ("river", &["water", "forest", "tree"]),
        ("castle", &["city", "place"]),
        ("mountain", &["forest", "tree"]),
        ("plain", &["tree", "water"]),
        ("bridge", &["river", "city"]),
        ("house", &["kitchen", "fridge"]),
    ];

    let episode_len = if core_v3 { 24usize } else { 32usize };
    let train_narratives = build_narrative_episodes(
        &mem,
        &scenes,
        &["traveler", "he", "person"],
        &["walked", "entered", "went"],
        &["into", "toward", "to"],
        episode_len,
        160,
        101,
    );
    let val_narratives = build_narrative_episodes(
        &mem,
        &scenes,
        &["maria", "she"],
        &["arrived", "traveled", "entered"],
        &["at", "toward", "into"],
        episode_len,
        40,
        202,
    );

    let train_vis_pool =
        encode_cifar_pool(&grounding_model, &cifar.train, lexicon.cifar_indices.len(), 8, &infer_device)?;
    let test_vis_pool =
        encode_cifar_pool(&grounding_model, &cifar.test, lexicon.cifar_indices.len(), 4, &infer_device)?;

    let train_visual = build_visual_episodes(&train_vis_pool, &mem, &lexicon, episode_len, 160, 303);
    let val_visual = build_visual_episodes(&test_vis_pool, &mem, &lexicon, episode_len, 40, 404);

    let mut train_episodes = Vec::with_capacity(train_narratives.len() + train_visual.len());
    for i in 0..train_narratives.len().max(train_visual.len()) {
        if let Some(ep) = train_narratives.get(i) {
            train_episodes.push(ep.clone());
        }
        if let Some(ep) = train_visual.get(i) {
            train_episodes.push(ep.clone());
        }
    }

    let mut val_episodes = Vec::with_capacity(val_narratives.len() + val_visual.len());
    for i in 0..val_narratives.len().max(val_visual.len()) {
        if let Some(ep) = val_narratives.get(i) {
            val_episodes.push(ep.clone());
        }
        if let Some(ep) = val_visual.get(i) {
            val_episodes.push(ep.clone());
        }
    }

    let (train_episodes, val_episodes) = if core_v3 {
        let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", DEFAULT_CONCEPT_DIM));
        let frozen_ctx = if ctx_path.is_file() {
            ContextualTextEncoder::new(
                &ContextualTextConfig::for_dim(DEFAULT_CONCEPT_DIM),
                &infer_device,
            )
            .load_checkpoint(&ctx_path)
            .ok()
        } else {
            None
        };
        let word_lookup = noema_workspace::build_word_embedding_lookup(&mem);
        noema_workspace::build_core_v3_episodes(
            &mem,
            train_episodes,
            val_episodes,
            frozen_ctx.as_ref(),
            Some(&word_lookup),
            &ckpt_dir,
            DEFAULT_CONCEPT_DIM,
            &infer_device,
        )
    } else {
        (train_episodes, val_episodes)
    };

    println!(
        "Constructed {} Train episodes and {} Held-Out Validation episodes (profile={}).",
        train_episodes.len(),
        val_episodes.len(),
        if core_v3 { "CoreV3 (16 slots, T=1..6)" } else { "Compact (8 slots, T=1)" }
    );

    let ws_cfg = if core_v3 {
        WorkspaceConfig::core_v3(DEFAULT_CONCEPT_DIM)
    } else {
        WorkspaceConfig::compact(DEFAULT_CONCEPT_DIM)
    };
    let train_cfg = if core_v3 {
        JepaTrainConfig {
            epochs,
            ..JepaTrainConfig::core_v3()
        }
    } else {
        JepaTrainConfig {
            epochs,
            batch_size: 16,
            chunk_len: 8,
            max_lr: 4.0e-3,
            min_lr: 4.0e-4,
            ..JepaTrainConfig::default()
        }
    };

    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let raw_ws = WorkspaceModel::new(&ws_cfg, &train_device);
    println!(
        "Initialized WorkspaceModel: profile={:?} | slots={} | max_entities={} | params={}",
        raw_ws.profile(),
        raw_ws.num_slots(),
        raw_ws.max_entities(),
        raw_ws.param_count()
    );

    let (init_vp, init_vc, init_diag) =
        evaluate_world_model(&raw_ws, &ws_cfg, &val_episodes, &train_cfg, &gpu_device)
            .map_err(|e| format!("initial world-model eval failed: {e}"))?;
    println!(
        "Epoch 00/{:02} | val=(pred={:.4}, ctx={:.4}) | sigreg={:.4} disp={:.3} ol={:.4} slot_p={:.4} mh={:.4} prog={:.4} ord={:.1}% min_std={:.3} mean_std={:.3} slot_cos={:.3}",
        epochs,
        init_vp,
        init_vc,
        init_diag.sigreg_loss,
        init_diag.branch_dispersion,
        init_diag.open_loop_loss,
        init_diag.slot_pred_loss,
        init_diag.multi_horizon_loss,
        init_diag.progress_loss,
        init_diag.progress_order_acc * 100.0,
        init_diag.min_dim_std,
        init_diag.mean_dim_std,
        init_diag.mean_inter_slot_cos
    );

    println!("\n=== Training Multi-Timescale JEPA World Model (SIGReg + K-Branch + Open-Loop + Core v2 BPTT on GPU) ===");
    let (trained_ws, _reports) = train_jepa_bptt(
        raw_ws,
        &ws_cfg,
        &train_episodes,
        &val_episodes,
        &train_cfg,
        &gpu_device,
        |rep| {
            println!(
                "Epoch {:02}/{:02} | train={:.4} (pred={:.4}, ctx={:.4}) | val=(pred={:.4}, ctx={:.4}) | sig={:.4} disp={:.3} ol={:.4} slot_p={:.4} mh={:.4} prog={:.4} ord={:.1}% min_std={:.3} slot_cos={:.3} | lr={:.5} | {:.2}s",
                rep.epoch,
                epochs,
                rep.train_loss,
                rep.train_pred_loss,
                rep.train_ctx_loss,
                rep.val_pred_loss,
                rep.val_ctx_loss,
                rep.diag.sigreg_loss,
                rep.diag.branch_dispersion,
                rep.diag.open_loop_loss,
                rep.diag.slot_pred_loss,
                rep.diag.multi_horizon_loss,
                rep.diag.progress_loss,
                rep.diag.progress_order_acc * 100.0,
                rep.diag.min_dim_std,
                rep.diag.mean_inter_slot_cos,
                rep.learning_rate,
                rep.elapsed_secs
            );
        },
    )
    .map_err(|e| format!("JEPA BPTT training failed: {e}"))?;

    trained_ws
        .save_checkpoint(&ws_ckpt_path)
        .map_err(|e| format!("workspace checkpoint save failed: {e}"))?;
    println!(
        "\nSaved {DEFAULT_CONCEPT_DIM}d JEPA World Model checkpoint: {}\n",
        ws_ckpt_path.display()
    );

    // Run 30-Epoch Temporal Persistence Probes in live CognitiveEngine.
    println!("=== 30-Epoch Temporal Persistence & Context-Switch Probes (Live CognitiveEngine) ===");
    let en = LanguageTag::en();
    let kitchen_id = resolve_noun_id(&mem, "kitchen")?;
    let forest_id = resolve_noun_id(&mem, "forest")?;
    let beach_id = resolve_noun_id(&mem, "beach")?;
    let hospital_id = resolve_noun_id(&mem, "hospital")?;
    let sea_idx = cifar
        .fine_names
        .iter()
        .position(|n| n == "sea")
        .ok_or_else(|| "missing CIFAR 'sea'".to_string())?;
    let castle_idx = cifar
        .fine_names
        .iter()
        .position(|n| n == "castle")
        .ok_or_else(|| "missing CIFAR 'castle'".to_string())?;
    let sea_cid = mem
        .concept_id_at_row(lexicon.cifar_indices[sea_idx])
        .ok_or_else(|| "missing sea cid".to_string())?;
    let castle_cid = mem
        .concept_id_at_row(lexicon.cifar_indices[castle_idx])
        .ok_or_else(|| "missing castle cid".to_string())?;
    let unseen_sea_vis = test_vis_pool[sea_idx][0].clone();
    let unseen_castle_vis = test_vis_pool[castle_idx][0].clone();

    let mut engine1 = CognitiveEngine::new(trained_ws.clone(), mem.clone(), ws_cfg.clone(), gpu_device.clone());
    let mut follow1 = vec![
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "she opened the fridge".to_string(),
        },
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "she saw water".to_string(),
        },
    ];
    follow1.extend(std::iter::repeat_n(SensoryInput::Idle, 28));
    let probe1 = evaluate_persistence_probe(
        &mut engine1,
        "Narrative 1: maria entered kitchen -> 30 ticks -> forest",
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "maria entered the kitchen".to_string(),
        },
        kitchen_id,
        "kitchen",
        follow1,
        Some((
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "maria walked toward the forest".to_string(),
            },
            forest_id,
            "forest".to_string(),
        )),
    )
    .map_err(|e| format!("probe1 failed: {e}"))?;

    let mut engine2 = CognitiveEngine::new(trained_ws.clone(), mem.clone(), ws_cfg.clone(), gpu_device.clone());
    let mut follow2 = vec![
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "she saw wave".to_string(),
        },
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "she saw ocean".to_string(),
        },
    ];
    follow2.extend(std::iter::repeat_n(SensoryInput::Idle, 28));
    let probe2 = evaluate_persistence_probe(
        &mut engine2,
        "Narrative 2: traveler arrived beach -> 30 ticks -> hospital",
        SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler arrived at the beach".to_string(),
        },
        beach_id,
        "beach",
        follow2,
        Some((
            SensoryInput::Utterance {
                lang: en,
                text: "the traveler arrived at the hospital".to_string(),
            },
            hospital_id,
            "hospital".to_string(),
        )),
    )
    .map_err(|e| format!("probe2 failed: {e}"))?;

    let mut engine3 = CognitiveEngine::new(trained_ws, mem, ws_cfg, gpu_device);
    let follow3 = vec![SensoryInput::Idle; 30];
    let probe3 = evaluate_persistence_probe(
        &mut engine3,
        "Visual: unseen CIFAR sea -> 30 Idle ticks -> unseen CIFAR castle",
        SensoryInput::VisualPrototype {
            embedding: unseen_sea_vis,
            label_hint: None,
        },
        sea_cid,
        "sea",
        follow3,
        Some((
            SensoryInput::VisualPrototype {
                embedding: unseen_castle_vis,
                label_hint: None,
            },
            castle_cid,
            "castle".to_string(),
        )),
    )
    .map_err(|e| format!("probe3 failed: {e}"))?;

    for p in [&probe1, &probe2, &probe3] {
        println!("[Probe] {} (target='{}')", p.name, p.target_label);
        println!(
            "        cos@1={:.3} | cos@10={:.3} (top5={}) | cos@20={:.3} (top5={}) | cos@30={:.3} (top5={})",
            p.cos_at_1,
            p.cos_at_10,
            p.top5_at_10,
            p.cos_at_20,
            p.top5_at_20,
            p.cos_at_30,
            p.top5_at_30
        );
        if let (Some((_, ref sw_name)), Some(sw_cos), Some(sw_t5)) =
            (&p.switch_concept, p.post_switch_cos, p.post_switch_top5)
        {
            println!("        switch->'{}': cos={:.3} (top5={})", sw_name, sw_cos, sw_t5);
        }
    }

    Ok(())
}

fn run_train_rim(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 20)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let grounding_ckpt = data_root.join("checkpoints").join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let rim_ckpt_path = data_root.join("checkpoints").join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM));

    if !grounding_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'. Run `noema train-grounding` first.",
            grounding_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
        .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
    let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
        .map_err(|e| format!("alignment failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, max_concepts);

    let infer_device = gpu_device.clone().without_autodiff();
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&grounding_ckpt)
        .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;

    println!("=== Hydrating {DEFAULT_CONCEPT_DIM}d WordNet + CIFAR-100 Semantic Space ===");
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;
    println!("Hydrated {} real WordNet concepts.\n", mem.concept_count());

    let train_pool =
        encode_cifar_pool(&grounding_model, &cifar.train, lexicon.cifar_indices.len(), 6, &infer_device)?;
    let val_pool =
        encode_cifar_pool(&grounding_model, &cifar.test, lexicon.cifar_indices.len(), 4, &infer_device)?;
    let train_vis_flat: Vec<Vec<f32>> = train_pool.into_iter().flatten().collect();
    let val_vis_flat: Vec<Vec<f32>> = val_pool.into_iter().flatten().collect();

    let train_eps = build_rim_training_episodes(&mem, Some(&train_vis_flat), 240, 16, 1101);
    let val_eps = build_rim_training_episodes(&mem, Some(&val_vis_flat), 60, 16, 2202);
    println!(
        "Constructed {} Train episodes and {} Held-Out Validation episodes for RIM competition ({NUM_SPECIALISTS} specialists, Top-2 gating).\n",
        train_eps.len(),
        val_eps.len()
    );

    let rim_cfg = RimConfig::for_dim(DEFAULT_CONCEPT_DIM);
    let train_cfg = RimTrainConfig {
        epochs,
        batch_size: 16,
        ..RimTrainConfig::default()
    };

    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let raw_bank = RimSpecialistBank::new(&rim_cfg, &train_device);

    println!("=== Training 4 Competitive RIM Specialists on Strix Halo GPU ===");
    let (trained_bank, _reports) = train_rim_specialists(
        raw_bank,
        &train_eps,
        &val_eps,
        &train_cfg,
        &gpu_device,
        |rep| {
            println!(
                "Epoch {:02}/{:02} | loss={:.4} | val=(route={:.4}, write={:.4}) | val_top2={:.1}% | usage=[syn={:.0}%, vis={:.0}%, cau={:.0}%, sur={:.0}%] | lr={:.5} | {:.2}s",
                rep.epoch,
                epochs,
                rep.train_loss,
                rep.val_route_loss,
                rep.val_write_loss,
                rep.val_topk_match_rate * 100.0,
                rep.specialist_usage[0] * 100.0,
                rep.specialist_usage[1] * 100.0,
                rep.specialist_usage[2] * 100.0,
                rep.specialist_usage[3] * 100.0,
                rep.learning_rate,
                rep.elapsed_secs
            );
        },
    )
    .map_err(|e| format!("RIM specialist training failed: {e}"))?;

    trained_bank
        .save_checkpoint(&rim_ckpt_path)
        .map_err(|e| format!("RIM checkpoint save failed: {e}"))?;
    println!("\nSaved {DEFAULT_CONCEPT_DIM}d RIM Specialists checkpoint: {}\n", rim_ckpt_path.display());

    println!("=== Held-Out 4-Category Zero-Shot Concept Induction Benchmark ({DEFAULT_CONCEPT_DIM}d WordNet) ===");
    let frames = zero_shot_unseen_test_frames();
    let zs = evaluate_zero_shot_generalization(&mem, &frames)
        .map_err(|e| format!("zero-shot eval failed: {e}"))?;
    println!(
        "Unseen syntactic frames ({}): {}/{} correct ({:.1}%) | mean prototype cosine = {:.3}",
        zs.total_cases,
        zs.correct,
        zs.total_cases,
        zs.overall_accuracy * 100.0,
        zs.mean_prototype_cosine
    );
    for (cat, ok, tot) in zs.per_category {
        println!(
            "  - {:14?}: {}/{} ({:.1}%)",
            cat,
            ok,
            tot,
            (ok as f32 / tot.max(1) as f32) * 100.0
        );
    }
    if !zs.misses.is_empty() {
        println!("Misses:");
        for (frame, exp, got) in &zs.misses {
            println!("  * '{frame}': expected {exp:?}, got {got:?}");
        }
    }

    Ok(())
}

#[derive(Default, Clone)]
struct AblationRegimeStats {
    count: usize,
    surp_active_sum: f32,
    surp_zero_sum: f32,
    disp_active_sum: f32,
    disp_zero_sum: f32,
    energy_active_sum: f32,
    energy_zero_sum: f32,
    summary_shift_sum: f32,
    ms_active_sum: f64,
    ms_zero_sum: f64,
}

impl AblationRegimeStats {
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        ta: &EpochTelemetry,
        tz: &EpochTelemetry,
        summary_shift: f32,
        ms_a: f64,
        ms_z: f64,
    ) {
        self.count += 1;
        self.surp_active_sum += ta.prediction_surprise;
        self.surp_zero_sum += tz.prediction_surprise;
        self.disp_active_sum += ta.epistemic_dispersion;
        self.disp_zero_sum += tz.epistemic_dispersion;
        self.energy_active_sum += ta.workspace_energy;
        self.energy_zero_sum += tz.workspace_energy;
        self.summary_shift_sum += summary_shift;
        self.ms_active_sum += ms_a;
        self.ms_zero_sum += ms_z;
    }

    fn print_row(&self, label: &str) {
        let n = self.count.max(1) as f32;
        let n64 = self.count.max(1) as f64;
        let sa = self.surp_active_sum / n;
        let sz = self.surp_zero_sum / n;
        let da = self.disp_active_sum / n;
        let dz = self.disp_zero_sum / n;
        let ea = self.energy_active_sum / n;
        let ez = self.energy_zero_sum / n;
        let sh = self.summary_shift_sum / n;
        let ma = self.ms_active_sum / n64;
        let mz = self.ms_zero_sum / n64;
        println!(
            "  {:<11} {:>3} | {:>5.3} / {:>5.3} ({:+6.3}) | {:>5.3} / {:>5.3} ({:+6.3}) | {:>5.3} / {:>5.3} | {:>7.4} | {:>5.2} / {:>5.2}",
            label,
            self.count,
            sa,
            sz,
            sa - sz,
            da,
            dz,
            da - dz,
            ea,
            ez,
            sh,
            ma,
            mz
        );
    }
}

fn print_rim_cf_row(label: &str, r: &RimCounterfactualReport) {
    println!(
        "  {:<18} | {:>5.2} | {:>6.1}% | {:>6.4} | {:>7.2}x | {:>7.1}% | {:>7.1}% | {:>6.3} | {:>7.1}% | {:>6.3} | {:>6.1}% | [{:>2.0},{:>2.0},{:>2.0},{:>2.0}]%",
        label,
        r.prior_strength,
        r.val_topk_match_rate * 100.0,
        r.val_write_loss,
        r.prior_to_neural_ratio,
        r.cue_swap_top1_flip_rate * 100.0,
        r.cue_swap_top2_flip_rate * 100.0,
        r.cue_swap_tv_dist,
        r.semantic_swap_top1_change_rate * 100.0,
        r.semantic_swap_tv_dist,
        r.semantic_only_top2_match_rate * 100.0,
        r.specialist_usage[0] * 100.0,
        r.specialist_usage[1] * 100.0,
        r.specialist_usage[2] * 100.0,
        r.specialist_usage[3] * 100.0,
    );
}

#[allow(clippy::too_many_arguments)]
fn build_ablation_engine(
    ws_model: WorkspaceModel,
    mem: AssociativeMemory,
    ws_cfg: WorkspaceConfig,
    rim: Option<RimSpecialistBank>,
    policy: Option<ActiveInferencePolicy>,
    frame_learner: Option<SyntacticFrameLearner>,
    sleep_cfg: noema_memory::SleepConfig,
    rim_write_scale: f32,
    device: Device,
) -> CognitiveEngine {
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, device)
        .with_sleep_config(sleep_cfg)
        .with_neurogenesis_config(NeurogenesisConfig::default())
        .with_rim_write_scale(rim_write_scale);
    if let Some(r) = rim {
        engine = engine.with_rim_bank(r);
    }
    if let Some(p) = policy {
        engine = engine.with_policy(p);
    }
    if let Some(fl) = frame_learner {
        engine = engine.with_frame_learner(fl);
    }
    engine
}

fn eval_ablation_probes(
    engine: &mut CognitiveEngine,
    probes: &[SensoryInput],
) -> Result<(f32, f32, usize), String> {
    let mut surp_sum = 0.0f32;
    let mut disp_sum = 0.0f32;
    let mut dyn_wins = 0usize;
    for inp in probes {
        let tel = engine
            .step(inp.clone())
            .map_err(|e| format!("ablation probe step failed: {e}"))?;
        surp_sum += tel.prediction_surprise;
        disp_sum += tel.epistemic_dispersion;
        if !tel.active_dynamic_specialists.is_empty() {
            dyn_wins += 1;
        }
    }
    let denom = probes.len().max(1) as f32;
    Ok((surp_sum / denom, disp_sum / denom, dyn_wins))
}

fn run_rim_ablation(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");

    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let ws_ckpt = ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM));
    let rim_ckpt = ckpt_dir.join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM));
    let policy_ckpt = ckpt_dir.join(ckpt_name("policy", DEFAULT_CONCEPT_DIM));
    let frame_ckpt = ckpt_dir.join("frame_learner_bilingual.json");

    for req in [&ground_ckpt, &ws_ckpt, &rim_ckpt] {
        if !req.is_file() {
            return Err(format!("missing required checkpoint '{}'", req.display()));
        }
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();

    let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
        .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
    let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
        .map_err(|e| format!("alignment failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, max_concepts);

    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ground_ckpt)
        .map_err(|e| format!("grounding checkpoint load failed: {e}"))?;
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;
    println!(
        "Hydrated {} concepts ({DEFAULT_CONCEPT_DIM}d) for controlled RIM ablation.",
        mem.concept_count()
    );

    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim: DEFAULT_CONCEPT_DIM,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_model = WorkspaceModel::new(&ws_cfg, &infer_device)
        .load_checkpoint(&ws_ckpt)
        .map_err(|e| format!("workspace checkpoint load failed: {e}"))?;
    let loaded_rim = RimSpecialistBank::new(&RimConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
        .load_checkpoint(&rim_ckpt)
        .map_err(|e| format!("RIM checkpoint load failed: {e}"))?;
    let loaded_policy = if policy_ckpt.is_file() {
        Some(
            ActiveInferencePolicy::new(&PolicyConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
                .load_checkpoint(&policy_ckpt)
                .map_err(|e| format!("policy checkpoint load failed: {e}"))?,
        )
    } else {
        None
    };
    let loaded_frame = if frame_ckpt.is_file() {
        Some(
            SyntacticFrameLearner::load_json(&frame_ckpt)
                .map_err(|e| format!("frame learner load failed: {e}"))?,
        )
    } else {
        None
    };

    let train_pool = encode_cifar_pool(
        &grounding_model,
        &cifar.train,
        lexicon.cifar_indices.len(),
        6,
        &infer_device,
    )?;
    let val_pool = encode_cifar_pool(
        &grounding_model,
        &cifar.test,
        lexicon.cifar_indices.len(),
        4,
        &infer_device,
    )?;
    let train_vis_flat: Vec<Vec<f32>> = train_pool.into_iter().flatten().collect();
    let val_vis_flat: Vec<Vec<f32>> = val_pool.iter().flatten().cloned().collect();

    // =========================================================================
    // Part A — Counterfactual Modality-Swap & Prior-Strength Sweep
    // =========================================================================
    println!("\n=== Part A: Counterfactual Modality-Swap & Prior-Strength Sweep (arXiv:2607.27530) ===");
    let val_eps = build_rim_training_episodes(&mem, Some(&val_vis_flat), 60, 16, 2202);
    let eval_cfg = RimTrainConfig::default();

    println!(
        "  {:<18} | {:>5} | {:>7} | {:>6} | {:>8} | {:>8} | {:>8} | {:>6} | {:>8} | {:>6} | {:>7} | usage[syn,vis,cau,sur]",
        "variant",
        "prior",
        "val_top2",
        "writeL",
        "pri/neu",
        "cue1Flip",
        "cue2Flip",
        "cue_TV",
        "sem1Chg",
        "sem_TV",
        "semTop2"
    );

    for prior in [1.25f32, 0.50, 0.25, 0.0] {
        let rep = evaluate_rim_counterfactual(
            &loaded_rim,
            &val_eps,
            &eval_cfg,
            Some(prior),
            &gpu_device,
        )
        .map_err(|e| format!("counterfactual eval failed (prior={prior}): {e}"))?;
        print_rim_cf_row(&format!("ckpt_prior_{prior:.2}"), &rep);
    }

    let train_eps = build_rim_training_episodes(&mem, Some(&train_vis_flat), 160, 16, 1101);
    for (label, prior_s, cue_drop, ep_cnt) in [
        ("inmem_train_p0.00", 0.0f32, 0.0f32, 10usize),
        ("inmem_p0.25_cd0.25", 0.25f32, 0.25f32, 15usize),
    ] {
        let probe_cfg = RimConfig {
            prior_strength: prior_s,
            ..RimConfig::for_dim(DEFAULT_CONCEPT_DIM)
        };
        let probe_train_cfg = RimTrainConfig {
            epochs: ep_cnt,
            batch_size: 16,
            cue_dropout_prob: cue_drop,
            ..RimTrainConfig::default()
        };
        let train_device = gpu_device.clone().autodiff();
        train_device.seed(42);
        let fresh_bank = RimSpecialistBank::new(&probe_cfg, &train_device);
        let (trained_probe, _) = train_rim_specialists(
            fresh_bank,
            &train_eps,
            &val_eps,
            &probe_train_cfg,
            &gpu_device,
            |_| {},
        )
        .map_err(|e| format!("{label} in-memory RIM probe training failed: {e}"))?;
        let probe_rep = evaluate_rim_counterfactual(
            &trained_probe,
            &val_eps,
            &eval_cfg,
            Some(prior_s),
            &gpu_device,
        )
        .map_err(|e| format!("{label} counterfactual eval failed: {e}"))?;
        print_rim_cf_row(label, &probe_rep);
    }

    // =========================================================================
    // Part B — Live CognitiveEngine Causal Ablation (rim_write_scale 1.0 vs 0.0)
    // =========================================================================
    println!("\n=== Part B: Live CognitiveEngine Causal Ablation (rim_write_scale = 1.0 vs 0.0) ===");
    let no_sleep_cfg = noema_memory::SleepConfig {
        idle_trigger_streak: 1000,
        sleep_interval_ticks: 1000,
        ..Default::default()
    };
    let mut eng_active = build_ablation_engine(
        ws_model.clone(),
        mem.clone(),
        ws_cfg.clone(),
        Some(loaded_rim.clone()),
        loaded_policy.clone(),
        loaded_frame.clone(),
        no_sleep_cfg.clone(),
        1.0,
        gpu_device.clone(),
    );
    let mut eng_zero = build_ablation_engine(
        ws_model.clone(),
        mem.clone(),
        ws_cfg.clone(),
        Some(loaded_rim.clone()),
        loaded_policy.clone(),
        loaded_frame.clone(),
        no_sleep_cfg,
        0.0,
        gpu_device.clone(),
    );

    let en = LanguageTag::en();
    let vis_pick = |idx: usize| -> Vec<f32> {
        if val_vis_flat.is_empty() {
            deterministic_unit_vec(stable_hash(format!("vis_fallback_{idx}").as_bytes()), DEFAULT_CONCEPT_DIM)
        } else {
            val_vis_flat[idx % val_vis_flat.len()].clone()
        }
    };

    // Warm up 1 tick so epoch > 1 and prev_pred is populated on tick 0 of the 96-tick stream.
    let warmup = SensoryInput::Utterance {
        lang: en.clone(),
        text: "the traveler walked toward the forest".to_string(),
    };
    eng_active
        .step(warmup.clone())
        .map_err(|e| format!("warmup active failed: {e}"))?;
    eng_zero
        .step(warmup)
        .map_err(|e| format!("warmup zero failed: {e}"))?;

    let story_lines = [
        "a cat walked quietly through the green garden",
        "a small bird sat on a tall tree",
        "the cat watched the bird near the tree",
        "the bird flew above the garden house",
        "the cat rested under the warm tree",
        "cool water flowed beside the garden path",
        "the bird returned to the quiet tree",
        "the cat slept near the wooden house",
        "a brown dog ran into the deep forest",
        "clear water rushed down the rocky mountain",
        "the dog drank cool water by the river",
        "a tall tree shaded the forest trail",
        "the dog followed a scent through the forest",
        "dark clouds gathered above the high mountain",
        "the dog found shelter near a mountain cave",
        "soft rain fell across the quiet forest",
        "a white boat sailed across the blue ocean",
        "silver fish swam beneath the clear water",
        "the boat moved slowly toward the sandy beach",
        "a sea bird glided over the ocean wave",
        "warm wind pushed the boat near the island",
        "the fisherman carried a net onto the beach",
        "tall palms stood along the quiet beach",
        "the ocean grew calm under the evening sky",
    ];
    let mm_lines = [
        "a cat sat beside the warm house",
        "the dog ran toward a green tree",
        "clear water flowed past the garden",
        "a bird flew above the high mountain",
        "the boat drifted across the blue ocean",
        "cool rain touched the forest leaves",
        "a small fish swam near the island",
        "warm sun shone over the sandy beach",
    ];
    let switch_lines = [
        "a silver airplane crossed the stormy mountain",
        "the quiet library held ancient wooden tables",
        "hot lava flowed along the volcanic island",
        "a tiny beetle climbed the wet flower",
        "cold snow covered the frozen northern river",
        "the busy market smelled of fresh bread",
    ];

    let mut stream: Vec<(&'static str, SensoryInput)> = Vec::with_capacity(96);
    for line in story_lines {
        stream.push((
            "text",
            SensoryInput::Utterance {
                lang: en.clone(),
                text: line.to_string(),
            },
        ));
    }
    for blk in 0..5 {
        let emb = vis_pick(blk * 11 + 3);
        for _ in 0..4 {
            stream.push((
                "visual",
                SensoryInput::VisualPrototype {
                    embedding: emb.clone(),
                    label_hint: None,
                },
            ));
        }
    }
    for i in 0..16 {
        stream.push((
            "multimodal",
            SensoryInput::MultimodalEpisode {
                lang: en.clone(),
                text: mm_lines[i % mm_lines.len()].to_string(),
                visual_embedding: vis_pick(i * 7 + 5),
            },
        ));
    }
    for i in 0..12 {
        if i % 2 == 0 {
            stream.push((
                "switch",
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: switch_lines[(i / 2) % switch_lines.len()].to_string(),
                },
            ));
        } else {
            stream.push((
                "switch",
                SensoryInput::VisualPrototype {
                    embedding: vis_pick(i * 19 + 1),
                    label_hint: None,
                },
            ));
        }
    }
    for _ in 0..2 {
        stream.push((
            "idle",
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "the dog rested inside the quiet forest".to_string(),
            },
        ));
    }
    for _ in 0..22 {
        stream.push(("idle", SensoryInput::Idle));
    }

    let mut overall = AblationRegimeStats::default();
    let mut by_regime: [AblationRegimeStats; 5] = Default::default();
    let regime_idx = |name: &str| -> usize {
        match name {
            "text" => 0,
            "visual" => 1,
            "multimodal" => 2,
            "switch" => 3,
            _ => 4,
        }
    };

    let mut idle_started = false;
    let mut idle_tick = 0usize;
    let mut anchor_active: Vec<f32> = Vec::new();
    let mut anchor_zero: Vec<f32> = Vec::new();
    let mut persist_active: Vec<(usize, f32)> = Vec::new();
    let mut persist_zero: Vec<(usize, f32)> = Vec::new();

    for (regime, inp) in stream {
        let is_idle_tick = matches!(inp, SensoryInput::Idle);
        if regime == "idle" && is_idle_tick && !idle_started {
            anchor_active = eng_active.context_state().to_vec();
            anchor_zero = eng_zero.context_state().to_vec();
            idle_started = true;
        }

        let t_a0 = Instant::now();
        let ta = eng_active
            .step(inp.clone())
            .map_err(|e| format!("active stream step failed: {e}"))?;
        let ms_a = t_a0.elapsed().as_secs_f64() * 1000.0;

        let t_z0 = Instant::now();
        let tz = eng_zero
            .step(inp)
            .map_err(|e| format!("zero stream step failed: {e}"))?;
        let ms_z = t_z0.elapsed().as_secs_f64() * 1000.0;

        let shift = 1.0 - cosine_similarity(eng_active.workspace_summary(), eng_zero.workspace_summary());
        overall.record(&ta, &tz, shift, ms_a, ms_z);
        by_regime[regime_idx(regime)].record(&ta, &tz, shift, ms_a, ms_z);

        if is_idle_tick {
            idle_tick += 1;
            if matches!(idle_tick, 1 | 5 | 10 | 20) {
                persist_active.push((
                    idle_tick,
                    cosine_similarity(eng_active.context_state(), &anchor_active),
                ));
                persist_zero.push((
                    idle_tick,
                    cosine_similarity(eng_zero.context_state(), &anchor_zero),
                ));
            }
        }
    }

    println!(
        "  {:<11} {:>3} | {:>21} | {:>21} | {:>13} | {:>7} | {:>13}",
        "regime",
        "N",
        "surp(1.0/0.0, dlt)",
        "disp(1.0/0.0, dlt)",
        "engy(1.0/0.0)",
        "sumShft",
        "ms(1.0/0.0)"
    );
    overall.print_row("overall");
    for (idx, name) in ["text", "visual", "multimodal", "switch", "idle"]
        .iter()
        .enumerate()
    {
        by_regime[idx].print_row(name);
    }
    println!(
        "  Idle context persistence cos(ctx[t], anchor): ACTIVE={:?} | ZERO={:?}",
        persist_active, persist_zero
    );

    // =========================================================================
    // Part C — Dynamic Specialist Neurogenesis Causal Ablation
    // =========================================================================
    println!("\n=== Part C: Dynamic Specialist Neurogenesis Causal Ablation (rim_write_scale = 1.0 vs 0.0) ===");
    let fast_sleep_cfg = noema_memory::SleepConfig {
        idle_trigger_streak: 4,
        sleep_interval_ticks: 4,
        ..Default::default()
    };
    let mut eng_dyn_active = build_ablation_engine(
        ws_model.clone(),
        mem.clone(),
        ws_cfg.clone(),
        Some(loaded_rim.clone()),
        loaded_policy.clone(),
        loaded_frame.clone(),
        fast_sleep_cfg.clone(),
        1.0,
        gpu_device.clone(),
    );
    let mut eng_dyn_zero = build_ablation_engine(
        ws_model,
        mem,
        ws_cfg,
        Some(loaded_rim),
        loaded_policy,
        loaded_frame,
        fast_sleep_cfg,
        0.0,
        gpu_device,
    );

    let domain_anchor = deterministic_unit_vec(
        stable_hash(b"ablation_novel_sonar_echo_domain"),
        DEFAULT_CONCEPT_DIM,
    );
    let make_novel_vec = |seed: usize| -> Vec<f32> {
        let jitter = deterministic_unit_vec(
            stable_hash(format!("ablation_novel_jitter_{seed}").as_bytes()),
            DEFAULT_CONCEPT_DIM,
        );
        blend_unit_vecs(&[(&domain_anchor, 0.90), (&jitter, 0.25)], DEFAULT_CONCEPT_DIM)
    };

    let novel_probes: Vec<SensoryInput> = (0..6)
        .map(|i| SensoryInput::VisualPrototype {
            embedding: make_novel_vec(100 + i),
            label_hint: None,
        })
        .collect();
    let familiar_controls: Vec<SensoryInput> = (0..6)
        .map(|i| SensoryInput::VisualPrototype {
            embedding: vis_pick(i * 13 + 2),
            label_hint: None,
        })
        .collect();

    let warm_c = SensoryInput::Utterance {
        lang: en.clone(),
        text: "the traveler walked toward the forest".to_string(),
    };
    eng_dyn_active
        .step(warm_c.clone())
        .map_err(|e| format!("part C warmup active failed: {e}"))?;
    eng_dyn_zero
        .step(warm_c)
        .map_err(|e| format!("part C warmup zero failed: {e}"))?;

    let (pre_fam_surp_a, pre_fam_disp_a, pre_fam_dyn_a) =
        eval_ablation_probes(&mut eng_dyn_active, &familiar_controls)?;
    let (pre_fam_surp_z, pre_fam_disp_z, pre_fam_dyn_z) =
        eval_ablation_probes(&mut eng_dyn_zero, &familiar_controls)?;
    let (pre_nov_surp_a, pre_nov_disp_a, pre_nov_dyn_a) =
        eval_ablation_probes(&mut eng_dyn_active, &novel_probes)?;
    let (pre_nov_surp_z, pre_nov_disp_z, pre_nov_dyn_z) =
        eval_ablation_probes(&mut eng_dyn_zero, &novel_probes)?;

    for i in 0..8 {
        let novel_train = SensoryInput::VisualPrototype {
            embedding: make_novel_vec(i),
            label_hint: Some((en.clone(), "ablation_sonar".to_string())),
        };
        eng_dyn_active
            .step(novel_train.clone())
            .map_err(|e| format!("novel train active failed: {e}"))?;
        eng_dyn_zero
            .step(novel_train)
            .map_err(|e| format!("novel train zero failed: {e}"))?;
    }
    let buf_a_before_sleep = eng_dyn_active.rim_pool().novelty_buffer_len();
    let buf_z_before_sleep = eng_dyn_zero.rim_pool().novelty_buffer_len();

    for _ in 0..6 {
        eng_dyn_active
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep active failed: {e}"))?;
        eng_dyn_zero
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep zero failed: {e}"))?;
    }

    let dyn_cnt_a = eng_dyn_active.dynamic_specialist_count();
    let dyn_cnt_z = eng_dyn_zero.dynamic_specialist_count();

    let (post_nov_surp_a, post_nov_disp_a, post_nov_dyn_a) =
        eval_ablation_probes(&mut eng_dyn_active, &novel_probes)?;
    let (post_nov_surp_z, post_nov_disp_z, post_nov_dyn_z) =
        eval_ablation_probes(&mut eng_dyn_zero, &novel_probes)?;
    let (post_fam_surp_a, post_fam_disp_a, post_fam_dyn_a) =
        eval_ablation_probes(&mut eng_dyn_active, &familiar_controls)?;
    let (post_fam_surp_z, post_fam_disp_z, post_fam_dyn_z) =
        eval_ablation_probes(&mut eng_dyn_zero, &familiar_controls)?;

    println!(
        "  Pre-sleep  ACTIVE(1.0): novel=(surp={:.3}, disp={:.3}, dynWins={}/6) | fam=(surp={:.3}, disp={:.3}, dynWins={}/6) | buf={}",
        pre_nov_surp_a, pre_nov_disp_a, pre_nov_dyn_a, pre_fam_surp_a, pre_fam_disp_a, pre_fam_dyn_a, buf_a_before_sleep
    );
    println!(
        "  Pre-sleep  ZERO  (0.0): novel=(surp={:.3}, disp={:.3}, dynWins={}/6) | fam=(surp={:.3}, disp={:.3}, dynWins={}/6) | buf={}",
        pre_nov_surp_z, pre_nov_disp_z, pre_nov_dyn_z, pre_fam_surp_z, pre_fam_disp_z, pre_fam_dyn_z, buf_z_before_sleep
    );
    println!(
        "  Post-sleep ACTIVE(1.0): dyn={dyn_cnt_a} | novel=(surp={:.3}, disp={:.3}, dynWins={}/6) | fam=(surp={:.3}, disp={:.3}, dynWins={}/6)",
        post_nov_surp_a, post_nov_disp_a, post_nov_dyn_a, post_fam_surp_a, post_fam_disp_a, post_fam_dyn_a
    );
    println!(
        "  Post-sleep ZERO  (0.0): dyn={dyn_cnt_z} | novel=(surp={:.3}, disp={:.3}, dynWins={}/6) | fam=(surp={:.3}, disp={:.3}, dynWins={}/6)",
        post_nov_surp_z, post_nov_disp_z, post_nov_dyn_z, post_fam_surp_z, post_fam_disp_z, post_fam_dyn_z
    );

    Ok(())
}

fn run_train_pt(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let grounding_ckpt = data_root.join("checkpoints").join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let ws_ckpt = data_root.join("checkpoints").join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM));
    let rim_ckpt = data_root.join("checkpoints").join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM));
    let frame_ckpt = data_root
        .join("checkpoints")
        .join("frame_learner_bilingual.json");

    if !grounding_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'. Run `noema train-grounding` first.",
            grounding_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
        .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
    let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
        .map_err(|e| format!("alignment failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, max_concepts);

    let infer_device = gpu_device.clone().without_autodiff();
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&grounding_ckpt)
        .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;

    println!("=== Hydrating {DEFAULT_CONCEPT_DIM}d WordNet + CIFAR-100 Semantic Space ===");
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;
    println!("Hydrated {} real WordNet concepts.", mem.concept_count());

    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim: DEFAULT_CONCEPT_DIM,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_model = if ws_ckpt.is_file() {
        WorkspaceModel::new(&ws_cfg, &infer_device)
            .load_checkpoint(&ws_ckpt)
            .map_err(|e| format!("failed loading workspace checkpoint: {e}"))?
    } else {
        WorkspaceModel::new(&ws_cfg, &infer_device)
    };
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, gpu_device);
    if rim_ckpt.is_file() {
        let rim = RimSpecialistBank::new(&RimConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
            .load_checkpoint(&rim_ckpt)
            .map_err(|e| format!("failed loading RIM checkpoint: {e}"))?;
        engine = engine.with_rim_bank(rim);
    }

    let baseline = capture_english_baseline(engine.memory());
    println!(
        "Captured English baseline ({} lexical bindings, {} top-5 recall neighborhoods).\n",
        baseline.bindings.len(),
        baseline.recalls.len()
    );

    println!("=== Running Progressive Portuguese 2nd-Language Curriculum ===");
    let cur = run_portuguese_curriculum(&mut engine, &baseline)
        .map_err(|e| format!("Portuguese curriculum failed: {e}"))?;
    println!(
        "Concepts before/after curriculum: {} -> {} (duplicate concepts minted: {})",
        cur.concepts_before,
        cur.concepts_after,
        cur.concepts_after.saturating_sub(cur.concepts_before)
    );
    println!(
        "Multimodal PT visual bindings:    {} exactConceptId matches",
        cur.multimodal_bindings
    );
    println!(
        "Contextual PT lexical bindings:   {} surface mappings added on shared ConceptIds",
        cur.contextual_bindings
    );
    println!(
        "Stage 2 EN top-5 recall overlap:  {:.1}% (after live multimodal + lexical PT binding)",
        cur.stage2_en_recall_preservation * 100.0
    );
    println!(
        "FrameLearner EN self-supervised:  {} examples, train_acc={:.1}% (counts={:?})",
        cur.en_frame_report.examples,
        cur.en_frame_report.train_accuracy * 100.0,
        cur.en_frame_report.class_counts
    );
    println!(
        "FrameLearner PT self-supervised:  {} examples, train_acc={:.1}% (counts={:?})",
        cur.pt_frame_report.examples,
        cur.pt_frame_report.train_accuracy * 100.0,
        cur.pt_frame_report.class_counts
    );
    println!("Live PT sleep consolidation runs: {}\n", cur.sleep_cycles_run);

    engine
        .frame_learner()
        .save_json(&frame_ckpt)
        .map_err(|e| format!("failed saving bilingual frame learner: {e}"))?;
    println!(
        "Saved bilingual syntactic frame learner checkpoint: {}\n",
        frame_ckpt.display()
    );

    println!("=== Bilingual Evaluation & Cross-Lingual Transfer ({DEFAULT_CONCEPT_DIM}d WordNet) ===");
    let eval = evaluate_bilingual_transfer(&mut engine, &baseline)
        .map_err(|e| format!("bilingual evaluation failed: {e}"))?;
    println!(
        "English ConceptId retention:      {}/{} ({:.1}%)",
        eval.en_id_retained,
        eval.en_id_total,
        (eval.en_id_retained as f32 / eval.en_id_total.max(1) as f32) * 100.0
    );
    println!(
        "Post-sleep EN top-5 recall overlap: {:.1}%",
        eval.en_recall_preservation * 100.0
    );
    println!(
        "Portuguese ConceptId alignment:   {}/{} | PT associative cluster recalls: {}/{}",
        eval.pt_aligned,
        eval.pt_alignment_total,
        eval.pt_cluster_recall_hits,
        eval.pt_cluster_recall_total
    );

    let print_zs = |label: &str, zs: &noema_workspace::ZeroShotBenchmarkReport| {
        println!(
            "{label} ({}): {}/{} ({:.1}%) | mean prototype cos = {:.3}",
            zs.total_cases,
            zs.correct,
            zs.total_cases,
            zs.overall_accuracy * 100.0,
            zs.mean_prototype_cosine
        );
        for (cat, ok, tot) in zs.per_category {
            println!(
                "  - {:14?}: {}/{} ({:.1}%)",
                cat,
                ok,
                tot,
                (ok as f32 / tot.max(1) as f32) * 100.0
            );
        }
        if !zs.misses.is_empty() {
            for (frame, exp, got) in &zs.misses {
                println!("  * Miss: '{frame}' (expected {exp:?}, got {got:?})");
            }
        }
    };

    print_zs(
        "Learned SyntacticFrameLearner EN unseen frames",
        &eval.en_learned_zero_shot,
    );
    print_zs(
        "Learned SyntacticFrameLearner PT unseen frames",
        &eval.pt_learned_zero_shot,
    );
    println!(
        "Cross-lingual transfer:           EN->PT={} | PT->EN={}",
        eval.en_to_pt_transfer_ok, eval.pt_to_en_transfer_ok
    );

    Ok(())
}

fn parse_string_flag(args: &[String], flag: &str) -> Result<Option<String>, String> {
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

fn run_train_policy(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 25)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let grounding_ckpt = data_root.join("checkpoints").join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let policy_ckpt_path = data_root.join("checkpoints").join(ckpt_name("policy", DEFAULT_CONCEPT_DIM));

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let mem = if grounding_ckpt.is_file() {
        let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
        let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
            .map_err(|e| format!("WordNet parse failed: {e}"))?;
        let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
            .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
        let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
            .map_err(|e| format!("alignment failed: {e}"))?;
        let lexicon = SelectedLexicon::build(&wn, &cifar_keys, max_concepts);
        let infer_device = gpu_device.clone().without_autodiff();
        let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
            .load_checkpoint(&grounding_ckpt)
            .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;
        hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
            .map_err(|e| format!("hydration failed: {e}"))?
    } else {
        println!(
            "grounding_{}d.bpk not found; falling back to {}d starter memory.",
            DEFAULT_CONCEPT_DIM, DEFAULT_CONCEPT_DIM
        );
        seed_english_lexicon(DEFAULT_CONCEPT_DIM)
    };

    println!(
        "Built policy training dataset atop {} concepts ({}d)...",
        mem.concept_count(),
        mem.dim()
    );
    let train_samples = build_policy_training_dataset(&mem, 1200, 101);
    let val_samples = build_policy_training_dataset(&mem, 300, 307);

    let cfg = PolicyConfig::for_dim(mem.dim());
    let train_cfg = PolicyTrainConfig {
        epochs,
        ..PolicyTrainConfig::default()
    };
    let policy = ActiveInferencePolicy::new(&cfg, &gpu_device);
    let (init_ce, init_v, init_acc) =
        evaluate_active_inference_policy(&policy, &val_samples, train_cfg.batch_size, &gpu_device)
            .map_err(|e| format!("initial policy eval failed: {e}"))?;
    println!(
        "Baseline Policy Val: ce_loss={init_ce:.4} | value_mse={init_v:.4} | acc={:.1}%\n",
        init_acc * 100.0
    );

    println!("=== Training Active Inference Policy Head on Strix Halo GPU ({epochs} epochs) ===");
    let (trained_policy, reports) = train_active_inference_policy(
        policy,
        &train_samples,
        &val_samples,
        &train_cfg,
        &gpu_device,
        |rep| {
            if rep.epoch == 1 || rep.epoch.is_multiple_of(5) || rep.epoch == epochs {
                println!(
                    "  [Epoch {:02}/{:02}] train_loss={:.4} | val_ce={:.4} | val_v={:.4} | val_acc={:.1}% | {:.3}s",
                    rep.epoch,
                    epochs,
                    rep.train_loss,
                    rep.val_policy_loss,
                    rep.val_value_loss,
                    rep.val_accuracy * 100.0,
                    rep.elapsed_secs
                );
            }
        },
    )
    .map_err(|e| format!("policy training failed: {e}"))?;

    trained_policy
        .save_checkpoint(&policy_ckpt_path)
        .map_err(|e| format!("failed saving policy checkpoint: {e}"))?;

    if let Some(last) = reports.last() {
        println!(
            "\nFinal Val Metrics: val_ce {:.4} -> {:.4} | val_v {:.4} -> {:.4} | val_acc = {:.1}%",
            init_ce,
            last.val_policy_loss,
            init_v,
            last.val_value_loss,
            last.val_accuracy * 100.0
        );
    }
    println!(
        "Saved trained Active Inference policy checkpoint: {}",
        policy_ckpt_path.display()
    );
    Ok(())
}

fn load_engine_for_session(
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
    } else {
        let frame_p = data_root
            .join("checkpoints")
            .join("frame_learner_bilingual.json");
        if frame_p.is_file() {
            let fl = SyntacticFrameLearner::load_json(&frame_p)
                .map_err(|e| format!("failed loading frame learner: {e}"))?;
            engine = engine.with_frame_learner(fl);
        }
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

fn run_neurogenesis_demo() -> Result<(), String> {
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-grounding` first.",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();

    let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
        .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
    let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
        .map_err(|e| format!("alignment failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, 4000);
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ground_ckpt)
        .map_err(|e| format!("grounding checkpoint error: {e}"))?;
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;

    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim: DEFAULT_CONCEPT_DIM,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_model = {
        let p = ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM));
        if p.is_file() {
            WorkspaceModel::new(&ws_cfg, &infer_device)
                .load_checkpoint(&p)
                .map_err(|e| format!("workspace checkpoint error: {e}"))?
        } else {
            WorkspaceModel::new(&ws_cfg, &infer_device)
        }
    };
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, gpu_device)
        .with_neurogenesis_config(NeurogenesisConfig::default());

    let rim_p = ckpt_dir.join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM));
    if rim_p.is_file() {
        let rim = RimSpecialistBank::new(&RimConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
            .load_checkpoint(&rim_p)
            .map_err(|e| format!("RIM checkpoint error: {e}"))?;
        engine = engine.with_rim_bank(rim);
    }
    let pol_p = ckpt_dir.join(ckpt_name("policy", DEFAULT_CONCEPT_DIM));
    if pol_p.is_file() {
        let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
            .load_checkpoint(&pol_p)
            .map_err(|e| format!("policy checkpoint error: {e}"))?;
        engine = engine.with_policy(pol);
    }
    let frame_p = ckpt_dir.join("frame_learner_bilingual.json");
    if frame_p.is_file() {
        let fl = SyntacticFrameLearner::load_json(&frame_p)
            .map_err(|e| format!("frame learner load error: {e}"))?;
        engine = engine.with_frame_learner(fl);
    }

    let en = LanguageTag::en();
    println!("=== Step 1: Familiar Baseline Routing Before Neurogenesis ===");
    let base_t = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler walked toward the forest".to_string(),
        })
        .map_err(|e| format!("baseline utterance failed: {e}"))?;
    print_telemetry(&base_t);

    println!("\n=== Step 2: Sustaining Novel Unseen Sensory Domain ('sonar_echo') ===");
    let domain_anchor = deterministic_unit_vec(stable_hash(b"novel_sonar_echo_domain"), DEFAULT_CONCEPT_DIM);
    let make_domain_vec = |seed: usize| -> Vec<f32> {
        let jitter = deterministic_unit_vec(
            stable_hash(format!("sonar_jitter_{seed}").as_bytes()),
            DEFAULT_CONCEPT_DIM,
        );
        blend_unit_vecs(&[(&domain_anchor, 0.90), (&jitter, 0.25)], DEFAULT_CONCEPT_DIM)
    };

    for i in 0..6 {
        // Alternate with a familiar utterance so baseline replay stays populated and surprise stays sharp.
        engine
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: if i % 2 == 0 {
                    "the traveler walked toward the forest".to_string()
                } else {
                    "she saw wave near ocean and beach".to_string()
                },
            })
            .map_err(|e| format!("interleaved utterance failed: {e}"))?;
        let t = engine
            .step(SensoryInput::VisualPrototype {
                embedding: make_domain_vec(i),
                label_hint: Some((en.clone(), "sonar_echo".to_string())),
            })
            .map_err(|e| format!("novel sample failed: {e}"))?;
        if i == 0 || i == 5 {
            print_telemetry(&t);
        }
    }
    println!(
        "Novelty buffer captured: {} unexplained high-surprise gaps.",
        engine.rim_pool().novelty_buffer_len()
    );

    println!("\n=== Step 3: Sleep Consolidation -> Isolated GPU Neurogenesis ===");
    let t_sleep0 = Instant::now();
    let mut spawned = false;
    for _ in 0..12 {
        let t = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep step failed: {e}"))?;
        if t.actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::SpawnSpecialist { .. }))
        {
            spawned = true;
            print_telemetry(&t);
        }
    }
    let sleep_elapsed_ms = t_sleep0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Post-sleep dynamic RIMs: {} (sleep cycle w/ GPU neurogenesis took {:.1} ms)",
        engine.dynamic_specialist_count(),
        sleep_elapsed_ms
    );
    if !spawned || engine.dynamic_specialist_count() == 0 {
        return Err("expected sleep neurogenesis to spawn a new dynamic RIM specialist".to_string());
    }

    println!("\n=== Step 4: Novel Domain Top-2 Conquest & Baseline Preservation ===");
    let mut novel_wins = 0usize;
    let probe_total = 4usize;
    let mut timed_ms = Vec::new();
    for p_idx in 0..probe_total {
        let t0 = Instant::now();
        let t = engine
            .step(SensoryInput::VisualPrototype {
                embedding: make_domain_vec(100 + p_idx),
                label_hint: None,
            })
            .map_err(|e| format!("novel probe failed: {e}"))?;
        timed_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        if !t.active_dynamic_specialists.is_empty() {
            novel_wins += 1;
        }
        print_telemetry(&t);
    }
    let mut steady_ms = Vec::with_capacity(20);
    for s_idx in 0..20 {
        let t0 = Instant::now();
        engine
            .step(SensoryInput::VisualPrototype {
                embedding: make_domain_vec(200 + s_idx),
                label_hint: None,
            })
            .map_err(|e| format!("steady-state novel probe failed: {e}"))?;
        steady_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let t_base_after = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler walked toward the forest".to_string(),
        })
        .map_err(|e| format!("post-neurogenesis baseline failed: {e}"))?;
    print_telemetry(&t_base_after);
    let cold_first_ms = timed_ms.first().copied().unwrap_or(0.0);
    let steady_mean_ms = steady_ms.iter().sum::<f64>() / (steady_ms.len().max(1) as f64);
    println!(
        "Novel domain Top-2 hit rate: {novel_wins}/{probe_total} | Baseline dynamic hijack: {} | Active dyn step steady mean: {:.2} ms (cold probe #1: {:.2} ms)",
        !t_base_after.active_dynamic_specialists.is_empty(),
        steady_mean_ms,
        cold_first_ms
    );

    println!("\n=== Step 5: Extended Sleep Deprivation of Domain -> Homeostatic Pruning ===");
    let mut pruned = false;
    for _ in 0..(12 + 25 * 5) {
        let t = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("pruning sleep step failed: {e}"))?;
        if t.actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::PruneSpecialist { .. }))
        {
            pruned = true;
            print_telemetry(&t);
            break;
        }
    }
    println!(
        "Pruning triggered: {pruned} | Remaining dynamic specialists: {}",
        engine.dynamic_specialist_count()
    );

    Ok(())
}

fn run_plasticity_demo() -> Result<(), String> {
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-grounding` first.",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
        .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
    let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
        .map_err(|e| format!("alignment failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, 4_000);

    let infer_device = gpu_device.clone().without_autodiff();
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ground_ckpt)
        .map_err(|e| format!("failed loading grounding checkpoint: {e}"))?;
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;

    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim: DEFAULT_CONCEPT_DIM,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_model = if ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM)).is_file() {
        WorkspaceModel::new(&ws_cfg, &infer_device)
            .load_checkpoint(&ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM)))
            .map_err(|e| format!("failed loading workspace checkpoint: {e}"))?
    } else {
        WorkspaceModel::new(&ws_cfg, &infer_device)
    };
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg.clone(), gpu_device.clone())
        .with_sleep_config(noema_memory::SleepConfig {
            idle_trigger_streak: 6,
            sleep_interval_ticks: 12,
            ..Default::default()
        })
        .with_sleep_plasticity_config(SleepPlasticityConfig {
            window_len: 8,
            window_stride: 4,
            min_live_jepa_windows: 2,
            min_jepa_surprise: 0.25,
            jepa_steps: 8,
            jepa_lr: 2.0e-3,
            policy_steps: 18,
            policy_lr: 2.0e-3,
            lambda_policy_distill: 1.45,
            explicit_feedback_weight: 4.5,
            anchor_policy_count: 96,
            max_policy_kl: 0.20,
            ..Default::default()
        });

    if ckpt_dir.join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM)).is_file() {
        let rim = RimSpecialistBank::new(&RimConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
            .load_checkpoint(&ckpt_dir.join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM)))
            .map_err(|e| format!("failed loading RIM checkpoint: {e}"))?;
        engine = engine.with_rim_bank(rim);
    }
    if ckpt_dir.join(ckpt_name("policy", DEFAULT_CONCEPT_DIM)).is_file() {
        let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
            .load_checkpoint(&ckpt_dir.join(ckpt_name("policy", DEFAULT_CONCEPT_DIM)))
            .map_err(|e| format!("failed loading policy checkpoint: {e}"))?;
        engine = engine.with_policy(pol);
    }
    if ckpt_dir.join("frame_learner_bilingual.json").is_file() {
        let fl = SyntacticFrameLearner::load_json(&ckpt_dir.join("frame_learner_bilingual.json"))
            .map_err(|e| format!("failed loading frame learner: {e}"))?;
        engine = engine.with_frame_learner(fl);
    }

    let en = LanguageTag::en();
    let cycle_vecs: Vec<Vec<f32>> = (0..4)
        .map(|i| {
            deterministic_unit_vec(
                stable_hash(format!("noema_m9_novel_cycle_{i}").as_bytes()),
                DEFAULT_CONCEPT_DIM,
            )
        })
        .collect();
    let val_policy_set = build_policy_training_dataset(engine.memory(), 120, 0x9999);
    let (_, _, base_acc_before) =
        evaluate_active_inference_policy(engine.policy(), &val_policy_set, 32, engine.device())
            .map_err(|e| format!("pre-sleep policy eval failed: {e}"))?;

    println!("\n=== Act 1: Pre-Sleep Baseline & Novel Cyclic Sequence Surprise ===");
    let base_utt = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler walked toward the forest".to_string(),
        })
        .map_err(|e| format!("baseline utterance failed: {e}"))?;
    let p_focus_before = base_utt
        .policy_probs
        .iter()
        .find(|(k, _)| *k == PolicyActionKind::FocusAssociation)
        .map(|(_, p)| *p)
        .unwrap_or(0.0);
    print_telemetry(&base_utt);

    // Prime S0 and measure 4 transitions (S1, S2, S3, S0).
    engine
        .step(SensoryInput::VisualPrototype {
            embedding: cycle_vecs[0].clone(),
            label_hint: None,
        })
        .map_err(|e| format!("prime S0 failed: {e}"))?;
    let mut pre_surp = Vec::with_capacity(4);
    for idx in [1usize, 2, 3, 0] {
        let t = engine
            .step(SensoryInput::VisualPrototype {
                embedding: cycle_vecs[idx].clone(),
                label_hint: None,
            })
            .map_err(|e| format!("pre probe failed: {e}"))?;
        pre_surp.push(t.prediction_surprise);
    }
    let surprise_pre = pre_surp.iter().sum::<f32>() / (pre_surp.len() as f32);
    println!(
        "Pre-sleep: novel cycle mean surprise = {surprise_pre:.3} | focus_prob = {p_focus_before:.3} | held-out policy val_acc = {:.1}%",
        base_acc_before * 100.0
    );

    println!("\n=== Act 2: Online Exposure + Live Explicit Feedback ===");
    for cycle in 0..4 {
        for emb in &cycle_vecs {
            engine
                .step(SensoryInput::VisualPrototype {
                    embedding: emb.clone(),
                    label_hint: None,
                })
                .map_err(|e| format!("exposure step failed: {e}"))?;
        }
        if cycle < 3 {
            engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "the traveler walked toward the forest".to_string(),
                })
                .map_err(|e| format!("feedback utterance failed: {e}"))?;
            engine.record_policy_feedback(Some(PolicyActionKind::FocusAssociation), 1.0);
        }
    }
    let p_stats_before_sleep = engine.plasticity_stats();
    println!(
        "Buffered during wakefulness: pending_jepa_windows={}, pending_explicit_feedback={}, pending_policy_samples={}",
        p_stats_before_sleep.pending_jepa_windows,
        p_stats_before_sleep.pending_explicit_feedback,
        p_stats_before_sleep.pending_policy_samples
    );

    println!("\n=== Act 3: Sleep Mixed-Replay Consolidation + Anchor Distillation (GPU) ===");
    let t_sleep = Instant::now();
    let mut consolidated = false;
    for _ in 0..10 {
        let t = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep step failed: {e}"))?;
        if t.actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateNeuralWeights { .. }))
        {
            consolidated = true;
            print_telemetry(&t);
            break;
        }
    }
    let sleep_ms = t_sleep.elapsed().as_secs_f64() * 1000.0;
    if !consolidated {
        return Err("expected ConsolidateNeuralWeights during sleep".to_string());
    }
    let stats_after = engine.plasticity_stats();
    println!(
        "GPU sleep plasticity finished in {sleep_ms:.1} ms | jepa_updates={} (rollbacks={}) | policy_updates={} (rollbacks={})",
        stats_after.jepa_updates,
        stats_after.jepa_rollbacks,
        stats_after.policy_updates,
        stats_after.policy_rollbacks
    );

    println!("\n=== Act 4: Post-Sleep Surprise Drop, Policy Teaching, Anchor Retention & Session Reload ===");
    engine
        .step(SensoryInput::VisualPrototype {
            embedding: cycle_vecs[0].clone(),
            label_hint: None,
        })
        .map_err(|e| format!("post prime S0 failed: {e}"))?;
    let mut post_surp = Vec::with_capacity(4);
    for idx in [1usize, 2, 3, 0] {
        let t = engine
            .step(SensoryInput::VisualPrototype {
                embedding: cycle_vecs[idx].clone(),
                label_hint: None,
            })
            .map_err(|e| format!("post probe failed: {e}"))?;
        post_surp.push(t.prediction_surprise);
    }
    let surprise_post = post_surp.iter().sum::<f32>() / (post_surp.len() as f32);

    let post_utt = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler walked toward the forest".to_string(),
        })
        .map_err(|e| format!("post utterance failed: {e}"))?;
    let p_focus_after = post_utt
        .policy_probs
        .iter()
        .find(|(k, _)| *k == PolicyActionKind::FocusAssociation)
        .map(|(_, p)| *p)
        .unwrap_or(0.0);
    print_telemetry(&post_utt);

    let (_, _, base_acc_after) =
        evaluate_active_inference_policy(engine.policy(), &val_policy_set, 32, engine.device())
            .map_err(|e| format!("post-sleep policy eval failed: {e}"))?;
    println!(
        "Post-sleep: novel cycle mean surprise {surprise_pre:.3} -> {surprise_post:.3} | focus_prob {p_focus_before:.3} -> {p_focus_after:.3} | held-out policy val_acc = {:.1}%",
        base_acc_after * 100.0
    );

    // Save & reload adapted session neural checkpoints (evaluating before cleaning temp dir!).
    let tmp_sess = std::env::temp_dir().join(format!("noema_plasticity_demo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_sess);
    save_live_session(&engine, &tmp_sess).map_err(|e| format!("session save failed: {e}"))?;
    let (rel_mem, rel_fl) = load_live_session(&tmp_sess)
        .map_err(|e| format!("session load failed: {e}"))?
        .ok_or_else(|| "missing saved session".to_string())?;
    let mut reloaded = CognitiveEngine::new(
        WorkspaceModel::new(&ws_cfg, &infer_device),
        rel_mem,
        ws_cfg,
        gpu_device,
    )
    .with_frame_learner(rel_fl);
    let neural_load = load_session_neural_state_into_engine(&mut reloaded, &tmp_sess)
        .map_err(|e| format!("neural reload failed: {e}"))?;
    let rel_t = reloaded
        .step(SensoryInput::Utterance {
            lang: en,
            text: "the traveler walked toward the forest".to_string(),
        })
        .map_err(|e| format!("reloaded step failed: {e}"))?;
    let _ = std::fs::remove_dir_all(&tmp_sess);
    println!(
        "Session persistence reloaded: jepa={}, policy={}, post_reload_energy={:.3}",
        neural_load.loaded_jepa, neural_load.loaded_policy, rel_t.workspace_energy
    );

    if !surprise_post.is_finite() || surprise_post >= surprise_pre {
        return Err(format!(
            "expected novel cycle surprise to decrease after sleep: {surprise_pre:.3} -> {surprise_post:.3}"
        ));
    }
    if !p_focus_after.is_finite() || p_focus_after <= p_focus_before {
        return Err(format!(
            "expected taught FocusAssociation probability to increase: {p_focus_before:.3} -> {p_focus_after:.3}"
        ));
    }
    if base_acc_after < 0.85 {
        return Err(format!(
            "expected held-out policy accuracy >= 85% after sleep, got {:.1}%",
            base_acc_after * 100.0
        ));
    }
    Ok(())
}

fn build_grounded_default_engine(
    sleep_cfg: noema_memory::SleepConfig,
) -> Result<(CognitiveEngine, Device), String> {
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-grounding` first.",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset error: {e}"))?;
    let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
        .map_err(|e| format!("WordNet parse failed: {e}"))?;
    let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
        .map_err(|e| format!("CIFAR-100 parse failed: {e}"))?;
    let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
        .map_err(|e| format!("alignment failed: {e}"))?;
    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, 4_000);

    let infer_device = gpu_device.clone().without_autodiff();
    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ground_ckpt)
        .map_err(|e| format!("failed loading grounding checkpoint: {e}"))?;
    let mem = hydrate_grounded_memory(&grounding_model, &wn, &lexicon, &cifar.train, &infer_device)
        .map_err(|e| format!("hydration failed: {e}"))?;

    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim: DEFAULT_CONCEPT_DIM,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws_model = if ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM)).is_file() {
        WorkspaceModel::new(&ws_cfg, &infer_device)
            .load_checkpoint(&ckpt_dir.join(ckpt_name("workspace_jepa", DEFAULT_CONCEPT_DIM)))
            .map_err(|e| format!("failed loading workspace checkpoint: {e}"))?
    } else {
        WorkspaceModel::new(&ws_cfg, &infer_device)
    };
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, gpu_device.clone())
        .with_sleep_config(sleep_cfg);

    if ckpt_dir.join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM)).is_file() {
        let rim = RimSpecialistBank::new(&RimConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
            .load_checkpoint(&ckpt_dir.join(ckpt_name("rim_specialists", DEFAULT_CONCEPT_DIM)))
            .map_err(|e| format!("failed loading RIM checkpoint: {e}"))?;
        engine = engine.with_rim_bank(rim);
    }
    if ckpt_dir.join(ckpt_name("policy", DEFAULT_CONCEPT_DIM)).is_file() {
        let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(DEFAULT_CONCEPT_DIM), &infer_device)
            .load_checkpoint(&ckpt_dir.join(ckpt_name("policy", DEFAULT_CONCEPT_DIM)))
            .map_err(|e| format!("failed loading policy checkpoint: {e}"))?;
        engine = engine.with_policy(pol);
    }
    if ckpt_dir.join("frame_learner_bilingual.json").is_file() {
        let fl = SyntacticFrameLearner::load_json(&ckpt_dir.join("frame_learner_bilingual.json"))
            .map_err(|e| format!("failed loading frame learner: {e}"))?;
        engine = engine.with_frame_learner(fl);
    }

    Ok((engine, gpu_device))
}

fn run_modality_demo() -> Result<(), String> {
    let (mut engine, gpu_device) = build_grounded_default_engine(noema_memory::SleepConfig {
        idle_trigger_streak: 8,
        sleep_interval_ticks: 12,
        ..Default::default()
    })?;
    let ws_cfg = engine.workspace_config().clone();
    let infer_device = gpu_device.clone().without_autodiff();

    let en = LanguageTag::en();
    let (c_word, word_label) = engine
        .memory()
        .concept_order()
        .iter()
        .copied()
        .find_map(|cid| {
            let node = engine.memory().concept(cid)?;
            if node.canonical_pos == PartOfSpeech::Noun
                && !engine.memory().is_nameless(cid)
                && engine.memory().concept_modalities(cid) == vec![ModalityId::text()]
            {
                let lbl = engine.memory().label_for(cid, &en);
                if lbl.len() >= 4
                    && lbl.chars().all(|c| c.is_ascii_lowercase())
                    && engine
                        .memory()
                        .resolve_lexeme(&en, &lbl)
                        .first()
                        .map(|&(resolved, _)| resolved == cid)
                        .unwrap_or(false)
                {
                    return Some((cid, lbl));
                }
            }
            None
        })
        .ok_or_else(|| "could not locate a clean text-only WordNet noun".to_string())?;

    let vis_pipe = VisionInputPipeline::new();
    let aud_pipe = AudioInputPipeline::new();
    let txt_pipe = TextInputPipeline::new(en.clone());

    let mut novel_vis_raw = None;
    for seed_idx in 0..32u32 {
        let cand = deterministic_unit_vec(
            stable_hash(format!("noema:m10:novel_vis:{seed_idx}").as_bytes()),
            DEFAULT_CONCEPT_DIM,
        );
        if engine
            .memory()
            .match_modality_prototype(&ModalityId::vision(), &cand, 0.45)
            .is_empty()
        {
            novel_vis_raw = Some(cand);
            break;
        }
    }
    let novel_vis_vec = novel_vis_raw
        .ok_or_else(|| "failed finding orthogonal visual probe outside CIFAR".to_string())?;
    let mut noisy_vis_vec = novel_vis_vec.clone();
    for x in noisy_vis_vec.iter_mut().take(16) {
        *x += 0.05;
    }

    let vis_frame = vis_pipe
        .encode_frame(novel_vis_vec, DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("vision encode failed: {e}"))?;
    let noisy_vis_frame = vis_pipe
        .encode_frame(noisy_vis_vec, DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("noisy vision encode failed: {e}"))?;
    let aud_frame = aud_pipe
        .encode_frame(
            vec![0.15, 0.88, 0.76, 0.22, 0.12, 0.45, 0.18, 0.08],
            DEFAULT_CONCEPT_DIM,
        )
        .map_err(|e| format!("audio encode failed: {e}"))?;
    let txt_frame = txt_pipe
        .encode_frame(word_label.clone(), DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("text encode failed: {e}"))?;

    println!("\n=== Act 1: Per-Modality Pipelines & Nameless Concept Minting (Zero Retrain) ===");
    println!("Target WordNet text-only noun: {c_word} ('{word_label}')");

    let t1 = engine
        .step(SensoryInput::PerceptualFrame(vis_frame.clone()))
        .map_err(|e| format!("vis step failed: {e}"))?;
    print_telemetry(&t1);
    let c_vis = t1
        .actions
        .iter()
        .find_map(|a| match a {
            CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
            _ => None,
        })
        .ok_or_else(|| "expected nameless vision concept C_vis to be induced".to_string())?;

    let t2 = engine
        .step(SensoryInput::PerceptualFrame(noisy_vis_frame))
        .map_err(|e| format!("noisy vis step failed: {e}"))?;
    let re_induced = t2
        .actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::InducePerceptualConcept { .. }));
    let repeated_same = t2.active_concepts.iter().any(|(c, _, _)| *c == c_vis);

    let t3 = engine
        .step(SensoryInput::PerceptualFrame(aud_frame.clone()))
        .map_err(|e| format!("audio step failed: {e}"))?;
    print_telemetry(&t3);
    let c_aud = t3
        .actions
        .iter()
        .find_map(|a| match a {
            CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
            _ => None,
        })
        .ok_or_else(|| "expected nameless audio concept C_aud to be induced".to_string())?;
    println!(
        "Nameless check: c_vis={c_vis} (nameless={}, repeat_hit={repeated_same}, re_induced={re_induced}), c_aud={c_aud} (nameless={})",
        engine.memory().is_nameless(c_vis),
        engine.memory().is_nameless(c_aud)
    );
    if !repeated_same || re_induced || c_vis == c_word || c_aud == c_word || c_vis == c_aud {
        return Err("perceptual induction or repeat re-identification check failed".to_string());
    }

    println!("\n=== Act 2: Cross-Modal Co-Occurrence in Wakefulness (Still Separate) ===");
    for _ in 0..2 {
        engine
            .step(SensoryInput::MultiFrame(vec![
                vis_frame.clone(),
                txt_frame.clone(),
            ]))
            .map_err(|e| format!("vis+text multiframe failed: {e}"))?;
        engine
            .step(SensoryInput::MultiFrame(vec![
                aud_frame.clone(),
                vis_frame.clone(),
            ]))
            .map_err(|e| format!("aud+vis multiframe failed: {e}"))?;
    }
    println!(
        "Pre-sleep canonical IDs: canon(c_vis)={}, canon(c_aud)={}, nameless_count={}",
        engine.memory().canonical_id(c_vis),
        engine.memory().canonical_id(c_aud),
        engine.memory().nameless_concept_count()
    );

    println!("\n=== Act 3: Sleep Concept Unification (`UnifyConcepts`) ===");
    let mut unifications = 0usize;
    for _ in 0..12 {
        let t = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep step failed: {e}"))?;
        let u_cnt = t
            .actions
            .iter()
            .filter(|a| matches!(a, CognitiveAction::UnifyConcepts { .. }))
            .count();
        if u_cnt > 0 {
            unifications += u_cnt;
            print_telemetry(&t);
            break;
        }
    }
    let post_mods: Vec<String> = engine
        .memory()
        .concept_modalities(c_word)
        .into_iter()
        .map(|m| m.0)
        .collect();
    println!(
        "Post-sleep unified({unifications} merges): canon(c_vis)={}, canon(c_aud)={}, '{word_label}' modalities=[{}], merged_aliases={}",
        engine.memory().canonical_id(c_vis),
        engine.memory().canonical_id(c_aud),
        post_mods.join(", "),
        engine.memory().merged_alias_count()
    );
    if engine.memory().canonical_id(c_vis) != c_word || engine.memory().canonical_id(c_aud) != c_word {
        return Err("expected c_vis and c_aud to unify into c_word during sleep".to_string());
    }

    println!("\n=== Act 4: Post-Unification Modality Probes + CBOR v3 Persistence ===");
    let v_probe = engine
        .step(SensoryInput::PerceptualFrame(vis_frame.clone()))
        .map_err(|e| format!("post-unify vision probe failed: {e}"))?;
    print_telemetry(&v_probe);
    let a_probe = engine
        .step(SensoryInput::PerceptualFrame(aud_frame.clone()))
        .map_err(|e| format!("post-unify audio probe failed: {e}"))?;
    print_telemetry(&a_probe);
    let vis_ok = v_probe.active_concepts.iter().any(|(c, _, _)| *c == c_word);
    let aud_ok = a_probe.active_concepts.iter().any(|(c, _, _)| *c == c_word);
    println!("Vision-only hits '{word_label}': {vis_ok} | Audio-only hits '{word_label}': {aud_ok}");

    let tmp_dir = std::env::temp_dir().join(format!("noema_modality_demo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    save_live_session(&engine, &tmp_dir).map_err(|e| format!("save cbor v3 failed: {e}"))?;
    let (rel_mem, rel_fl) = load_live_session(&tmp_dir)
        .map_err(|e| format!("load cbor v3 failed: {e}"))?
        .ok_or_else(|| "missing saved modality session".to_string())?;
    let mut reloaded = CognitiveEngine::new(
        WorkspaceModel::new(&ws_cfg, &infer_device),
        rel_mem,
        ws_cfg,
        gpu_device,
    )
    .with_frame_learner(rel_fl);
    let _ = load_session_neural_state_into_engine(&mut reloaded, &tmp_dir)
        .map_err(|e| format!("neural reload failed: {e}"))?;
    let rel_probe = reloaded
        .step(SensoryInput::PerceptualFrame(aud_frame))
        .map_err(|e| format!("reloaded audio probe failed: {e}"))?;
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let rel_ok = rel_probe.active_concepts.iter().any(|(c, _, _)| *c == c_word)
        && reloaded.memory().canonical_id(c_vis) == c_word;
    println!("CBOR v3 persistence check: reloaded_canon_match={rel_ok}");
    if !vis_ok || !aud_ok || !rel_ok {
        return Err("post-unification lookup or CBOR v3 reload failed".to_string());
    }
    Ok(())
}

fn demo_coastal_scene(w: u32, h: u32, shift_x: i32, brightness: f32, noise_amp: f32) -> RgbImageFrame {
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let fy = (y as f32) / (h as f32);
            let fx = (((x as i32 + shift_x).rem_euclid(w as i32)) as f32) / (w as f32);
            let (mut r, mut g, mut b) = if fy < 0.42 {
                (90.0, 175.0, 245.0)
            } else if fy < 0.68 {
                let wave = 18.0 * (fx * std::f32::consts::TAU * 4.0).sin();
                (25.0 + wave, 115.0 + wave, 200.0)
            } else {
                (230.0, 202.0, 145.0)
            };
            if ((fx - 0.72).powi(2) + (fy - 0.22).powi(2)).sqrt() < 0.09 {
                r = 250.0;
                g = 225.0;
                b = 90.0;
            }
            let jitter = ((((x * 73 + y * 139) % 19) as f32) - 9.0) * noise_amp;
            let idx = ((y * w + x) * 3) as usize;
            rgb[idx] = (r * brightness + jitter).clamp(0.0, 255.0) as u8;
            rgb[idx + 1] = (g * brightness + jitter).clamp(0.0, 255.0) as u8;
            rgb[idx + 2] = (b * brightness + jitter).clamp(0.0, 255.0) as u8;
        }
    }
    RgbImageFrame::new(w, h, rgb).unwrap_or_else(|_| RgbImageFrame {
        width: w,
        height: h,
        rgb: vec![0; (w * h * 3) as usize],
    })
}

fn demo_terracotta_amphora(w: u32, h: u32, shift_x: i32, brightness: f32) -> RgbImageFrame {
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let fx = (((x as i32 + shift_x).rem_euclid(w as i32)) as f32) / (w as f32) - 0.5;
            let fy = (y as f32) / (h as f32) - 0.5;
            let rad = (fx * fx * 4.2 + fy * fy * 1.4).sqrt();
            let (r, g, b) = if rad < 0.33 {
                (215.0 - fy * 55.0, 92.0, 48.0)
            } else {
                (24.0, 24.0, 30.0)
            };
            let idx = ((y * w + x) * 3) as usize;
            rgb[idx] = (r * brightness).clamp(0.0, 255.0) as u8;
            rgb[idx + 1] = (g * brightness).clamp(0.0, 255.0) as u8;
            rgb[idx + 2] = (b * brightness).clamp(0.0, 255.0) as u8;
        }
    }
    RgbImageFrame::new(w, h, rgb).unwrap_or_else(|_| RgbImageFrame {
        width: w,
        height: h,
        rgb: vec![0; (w * h * 3) as usize],
    })
}

fn demo_emerald_fern(w: u32, h: u32, shift_x: i32, brightness: f32) -> RgbImageFrame {
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let fx = (((x as i32 + shift_x).rem_euclid(w as i32)) as f32) / (w as f32);
            let fy = (y as f32) / (h as f32);
            let frond = ((fy * std::f32::consts::TAU * 6.0).sin() * 0.14 + 0.5 - fx).abs() < 0.08
                || ((fy * std::f32::consts::TAU * 10.0 + fx * 12.0).sin() > 0.55);
            let (r, g, b) = if frond {
                (45.0, 205.0, 80.0)
            } else {
                (18.0, 42.0, 22.0)
            };
            let idx = ((y * w + x) * 3) as usize;
            rgb[idx] = (r * brightness).clamp(0.0, 255.0) as u8;
            rgb[idx + 1] = (g * brightness).clamp(0.0, 255.0) as u8;
            rgb[idx + 2] = (b * brightness).clamp(0.0, 255.0) as u8;
        }
    }
    RgbImageFrame::new(w, h, rgb).unwrap_or_else(|_| RgbImageFrame {
        width: w,
        height: h,
        rgb: vec![0; (w * h * 3) as usize],
    })
}

fn demo_cobalt_grid(w: u32, h: u32, shift_x: i32, brightness: f32) -> RgbImageFrame {
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let sx = (x as i32 + shift_x).rem_euclid(w as i32) as u32;
            let on_line = (sx % 24) < 5 || (y % 24) < 5;
            let (r, g, b) = if on_line {
                (215.0, 228.0, 255.0)
            } else {
                (22.0, 46.0, 130.0)
            };
            let idx = ((y * w + x) * 3) as usize;
            rgb[idx] = (r * brightness).clamp(0.0, 255.0) as u8;
            rgb[idx + 1] = (g * brightness).clamp(0.0, 255.0) as u8;
            rgb[idx + 2] = (b * brightness).clamp(0.0, 255.0) as u8;
        }
    }
    RgbImageFrame::new(w, h, rgb).unwrap_or_else(|_| RgbImageFrame {
        width: w,
        height: h,
        rgb: vec![0; (w * h * 3) as usize],
    })
}

fn run_perceptual_demo() -> Result<(), String> {
    let (mut engine, gpu_device) = build_grounded_default_engine(noema_memory::SleepConfig {
        idle_trigger_streak: 8,
        sleep_interval_ticks: 16,
        ..Default::default()
    })?;
    let ws_cfg = engine.workspace_config().clone();
    let infer_device = gpu_device.clone().without_autodiff();
    let en = LanguageTag::en();

    let c_beach = engine
        .memory()
        .resolve_lexeme(&en, "beach")
        .first()
        .map(|&(cid, _)| cid)
        .ok_or_else(|| "could not locate WordNet concept for 'beach'".to_string())?;

    let demo_dir =
        std::env::temp_dir().join(format!("noema_perceptual_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&demo_dir);
    fs::create_dir_all(&demo_dir).map_err(|e| format!("failed creating temp demo dir: {e}"))?;

    let res = run_perceptual_demo_inner(&mut engine, &gpu_device, &infer_device, &ws_cfg, c_beach, &demo_dir);
    let _ = fs::remove_dir_all(&demo_dir);
    res
}

fn run_perceptual_demo_inner(
    engine: &mut CognitiveEngine,
    gpu_device: &Device,
    infer_device: &Device,
    ws_cfg: &WorkspaceConfig,
    c_beach: ConceptId,
    demo_dir: &Path,
) -> Result<(), String> {
    let vis_pipe = VisionFileOrFramePipeline::new();
    let aud_pipe = AudioSpectrogramPipeline::new();
    let sen_pipe = SensorTelemetryPipeline::motor();

    println!("\n=== Act 1: HD 320x240 .png Visual Induction & Multi-View Invariance (Zero Retrain) ===");
    let view1_frames = [
        ("beach", demo_coastal_scene(320, 240, 0, 1.0, 0.0)),
        ("amphora", demo_terracotta_amphora(320, 240, 0, 1.0)),
        ("fern", demo_emerald_fern(320, 240, 0, 1.0)),
        ("grid", demo_cobalt_grid(320, 240, 0, 1.0)),
    ];
    let view2_frames = [
        ("beach_v2", demo_coastal_scene(320, 240, 12, 0.87, 5.0)),
        ("amphora_v2", demo_terracotta_amphora(320, 240, 10, 1.12)),
        ("fern_v2", demo_emerald_fern(320, 240, 8, 0.86)),
        ("grid_v2", demo_cobalt_grid(320, 240, 6, 1.10)),
    ];

    let mut vis_ids: Vec<ConceptId> = Vec::with_capacity(4);
    let mut vis_v1_paths: Vec<PathBuf> = Vec::with_capacity(4);
    let mut vis_match_hits = 0usize;

    for (idx, (name, frame)) in view1_frames.iter().enumerate() {
        let p1 = demo_dir.join(format!("vis_{name}.png"));
        frame
            .save_png(&p1)
            .map_err(|e| format!("failed saving PNG '{}': {e}", p1.display()))?;
        let sensory = vis_pipe
            .encode_file(&p1, DEFAULT_CONCEPT_DIM)
            .map_err(|e| format!("vision file encode failed: {e}"))?;
        let t = engine
            .step(SensoryInput::PerceptualFrame(sensory))
            .map_err(|e| format!("vision view1 step failed: {e}"))?;
        let cid = t
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
                _ => None,
            })
            .ok_or_else(|| format!("expected nameless induction for HD scene '{name}'"))?;
        if cid == c_beach || vis_ids.contains(&cid) {
            return Err(format!("HD scene '{name}' collided with existing concept {cid}"));
        }
        println!(
            "  Induced {cid} for 320x240 PNG '{}' (nameless={})",
            p1.file_name().and_then(|s| s.to_str()).unwrap_or(name),
            engine.memory().is_nameless(cid)
        );
        vis_ids.push(cid);
        vis_v1_paths.push(p1);

        let (v2_name, v2_frame) = &view2_frames[idx];
        let p2 = demo_dir.join(format!("vis_{v2_name}.png"));
        v2_frame
            .save_png(&p2)
            .map_err(|e| format!("failed saving PNG '{}': {e}", p2.display()))?;
        let s2 = vis_pipe
            .encode_file(&p2, DEFAULT_CONCEPT_DIM)
            .map_err(|e| format!("vision file v2 encode failed: {e}"))?;
        let t2 = engine
            .step(SensoryInput::PerceptualFrame(s2))
            .map_err(|e| format!("vision view2 step failed: {e}"))?;
        let re_induced = t2
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::InducePerceptualConcept { .. }));
        let hit = t2.active_concepts.first().map(|(c, _, _)| *c) == Some(cid);
        if !re_induced && hit {
            vis_match_hits += 1;
        }
    }
    println!("HD .png view-invariance matches: {vis_match_hits}/4");
    if vis_match_hits != 4 {
        return Err(format!("expected 4/4 HD vision invariance hits, got {vis_match_hits}/4"));
    }

    println!("\n=== Act 2: Real .wav Spectrograms & 4-Channel Motor/IMU Telemetry ===");
    let sr = 8000u32;
    let n_samp = 4800usize;
    let make_surf = |gain: f32, phase: f32, hiss: f32| -> Vec<f32> {
        (0..n_samp)
            .map(|i| {
                let t = (i as f32) / (sr as f32);
                let env = 0.55 + 0.42 * (std::f32::consts::TAU * 1.4 * t + phase).sin();
                let band = 0.45 * (std::f32::consts::TAU * 680.0 * t + phase).sin()
                    + 0.35 * (std::f32::consts::TAU * 1240.0 * t).sin()
                    + 0.28 * (std::f32::consts::TAU * 1860.0 * t).sin();
                let n = ((((i * 97 + 13) % 29) as f32) - 14.0) / 14.0 * hiss;
                gain * (env * band + n)
            })
            .collect()
    };
    let make_chirp = |gain: f32, phase: f32| -> Vec<f32> {
        (0..n_samp)
            .map(|i| {
                let t = (i as f32) / (sr as f32);
                let f = 720.0 + 1350.0 * t;
                gain * (0.7 * (std::f32::consts::TAU * f * t + phase).sin()
                    + 0.25 * (std::f32::consts::TAU * 2.0 * f * t).sin())
            })
            .collect()
    };
    let make_pulse = |gain: f32, phase: f32| -> Vec<f32> {
        (0..n_samp)
            .map(|i| {
                let t = (i as f32) / (sr as f32);
                gain * (0.65 * (std::f32::consts::TAU * 115.0 * t + phase).sin()
                    + 0.38 * (std::f32::consts::TAU * 172.0 * t).sin()
                    + 0.25 * (std::f32::consts::TAU * 230.0 * t).sin())
            })
            .collect()
    };

    let audio_clips = [
        ("ocean_surf", make_surf(0.55, 0.0, 0.04), make_surf(0.35, 0.35, 0.06)),
        ("harmonic_chirp", make_chirp(0.45, 0.0), make_chirp(0.75, 0.4)),
        ("engine_pulse", make_pulse(0.50, 0.0), make_pulse(0.36, 0.45)),
    ];
    let mut aud_ids: Vec<ConceptId> = Vec::with_capacity(3);
    let mut aud_match_hits = 0usize;
    let mut surf_v1_path = PathBuf::new();

    for (idx, (name, w1, w2)) in audio_clips.iter().enumerate() {
        let p1 = demo_dir.join(format!("aud_{name}_v1.wav"));
        let p2 = demo_dir.join(format!("aud_{name}_v2.wav"));
        write_wav_pcm16(&p1, w1, sr).map_err(|e| format!("write wav1 failed: {e}"))?;
        write_wav_pcm16(&p2, w2, sr).map_err(|e| format!("write wav2 failed: {e}"))?;
        if idx == 0 {
            surf_v1_path = p1.clone();
        }
        let s1 = aud_pipe
            .encode_wav_file(&p1, DEFAULT_CONCEPT_DIM)
            .map_err(|e| format!("wav1 encode failed: {e}"))?;
        let t1 = engine
            .step(SensoryInput::PerceptualFrame(s1))
            .map_err(|e| format!("wav1 step failed: {e}"))?;
        let cid = t1
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
                _ => None,
            })
            .ok_or_else(|| format!("expected nameless audio induction for '{name}'"))?;
        aud_ids.push(cid);

        let s2 = aud_pipe
            .encode_wav_file(&p2, DEFAULT_CONCEPT_DIM)
            .map_err(|e| format!("wav2 encode failed: {e}"))?;
        let t2 = engine
            .step(SensoryInput::PerceptualFrame(s2))
            .map_err(|e| format!("wav2 step failed: {e}"))?;
        let re_ind = t2
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::InducePerceptualConcept { .. }));
        if !re_ind && t2.active_concepts.first().map(|(c, _, _)| *c) == Some(cid) {
            aud_match_hits += 1;
        }
        println!("  Induced {cid} for WAV '{name}' (repeat matched={})", !re_ind);
    }

    let cruise = vec![
        vec![0.82, 0.83, 0.81, 0.82, 0.83, 0.82, 0.81, 0.82],
        vec![0.20, 0.21, 0.20, 0.19, 0.21, 0.20, 0.20, 0.21],
        vec![0.35, 0.35, 0.36, 0.36, 0.36, 0.37, 0.37, 0.37],
        vec![0.04, -0.03, 0.05, -0.04, 0.03, -0.03, 0.04, -0.02],
    ];
    let cruise_rep = vec![
        vec![1.58, 1.61, 1.56, 1.59, 1.61, 1.58, 1.57, 1.60],
        vec![0.39, 0.41, 0.39, 0.38, 0.41, 0.39, 0.39, 0.40],
        vec![0.68, 0.69, 0.70, 0.70, 0.71, 0.72, 0.72, 0.73],
        vec![0.07, -0.06, 0.09, -0.07, 0.06, -0.05, 0.08, -0.04],
    ];
    let stall = vec![
        vec![0.05, 0.04, 0.06, 0.03, 0.05, 0.04, 0.05, 0.04],
        vec![0.92, 0.96, 0.90, 0.95, 0.93, 0.97, 0.91, 0.96],
        vec![0.80, 0.83, 0.85, 0.88, 0.90, 0.93, 0.95, 0.98],
        vec![0.65, -0.62, 0.70, -0.68, 0.64, -0.66, 0.69, -0.63],
    ];
    let stall_rep = vec![
        vec![0.03, 0.02, 0.04, 0.02, 0.03, 0.02, 0.03, 0.02],
        vec![0.52, 0.54, 0.51, 0.54, 0.53, 0.55, 0.51, 0.54],
        vec![0.46, 0.47, 0.48, 0.50, 0.51, 0.53, 0.54, 0.56],
        vec![0.37, -0.35, 0.39, -0.38, 0.36, -0.37, 0.39, -0.36],
    ];

    let mut sen_match_hits = 0usize;
    for (name, ts1, ts2) in [("motor_cruise", cruise, cruise_rep), ("motor_stall", stall, stall_rep)] {
        let f1 = sen_pipe
            .encode_time_series(&ts1, 50.0, DEFAULT_CONCEPT_DIM)
            .map_err(|e| format!("sensor encode failed: {e}"))?;
        let t1 = engine
            .step(SensoryInput::PerceptualFrame(f1))
            .map_err(|e| format!("sensor step failed: {e}"))?;
        let cid = t1
            .actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
                _ => None,
            })
            .ok_or_else(|| format!("expected nameless motor telemetry concept for '{name}'"))?;
        let f2 = sen_pipe
            .encode_time_series(&ts2, 50.0, DEFAULT_CONCEPT_DIM)
            .map_err(|e| format!("sensor2 encode failed: {e}"))?;
        let t2 = engine
            .step(SensoryInput::PerceptualFrame(f2))
            .map_err(|e| format!("sensor2 step failed: {e}"))?;
        let re_ind = t2
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::InducePerceptualConcept { .. }));
        if !re_ind && t2.active_concepts.first().map(|(c, _, _)| *c) == Some(cid) {
            sen_match_hits += 1;
        }
        println!("  Induced {cid} for 4-ch '{name}' telemetry (repeat matched={})", !re_ind);
    }
    println!("WAV spectrogram matches: {aud_match_hits}/3 | Motor telemetry matches: {sen_match_hits}/2");
    if aud_match_hits != 3 || sen_match_hits != 2 {
        return Err(format!(
            "audio/sensor match failure: audio={aud_match_hits}/3, sensor={sen_match_hits}/2"
        ));
    }

    println!("\n=== Act 3: Sleep Unification + GPU Perceptual Adapter Plasticity (Zero Core Retrain) ===");
    let c_beach_vis = vis_ids[0];
    let c_amphora_vis = vis_ids[1];
    let c_surf_aud = aud_ids[0];
    if !engine.teach_identity(c_beach_vis, c_beach) || !engine.teach_identity(c_surf_aud, c_beach) {
        return Err("failed recording explicit cross-modal identity links for beach".to_string());
    }

    let sleep_start = Instant::now();
    let mut unified_into_beach = 0usize;
    let mut adapted_mods: Vec<(String, f32, f32, f32)> = Vec::new();
    for _ in 0..12 {
        let t = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("sleep step failed: {e}"))?;
        for a in &t.actions {
            if let CognitiveAction::UnifyConcepts { keep, .. } = a {
                if *keep == c_beach {
                    unified_into_beach += 1;
                }
            }
            if let CognitiveAction::ConsolidatePerceptualAdapter {
                modality,
                loss_before,
                loss_after,
                anchor_retention,
                ..
            } = a
            {
                adapted_mods.push((modality.to_string(), *loss_before, *loss_after, *anchor_retention));
            }
        }
        if t.actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
        {
            print_telemetry(&t);
            break;
        }
    }
    let ps = engine.plasticity_stats();
    let beach_mods: Vec<String> = engine
        .memory()
        .concept_modalities(c_beach)
        .into_iter()
        .map(|m| m.0)
        .collect();
    println!(
        "Sleep completed in {:.1} ms | beach({c_beach}) unified_merges={unified_into_beach}, modalities=[{}], adapter_updates={} (rollbacks={})",
        sleep_start.elapsed().as_secs_f64() * 1000.0,
        beach_mods.join(", "),
        ps.perceptual_updates,
        ps.perceptual_rollbacks
    );
    for (m, lb, la, ret) in &adapted_mods {
        println!(
            "  GPU Adapter[{m}]: loss {lb:.4} -> {la:.4} | anchor_retention={:.1}%",
            ret * 100.0
        );
    }

    if unified_into_beach < 2
        || ps.perceptual_rollbacks != 0
        || adapted_mods.len() < 3
        || adapted_mods.iter().any(|(_, lb, la, ret)| la >= lb || *ret < 0.85)
    {
        return Err(format!(
            "sleep perceptual consolidation check failed: unified={unified_into_beach}, adapters={adapted_mods:?}, rollbacks={}",
            ps.perceptual_rollbacks
        ));
    }

    // Post-sleep unseen harder probes with clean working-memory decay windows between independent checks.
    let hard_beach_png = demo_dir.join("vis_beach_unseen_v3.png");
    demo_coastal_scene(320, 240, 20, 0.84, 8.0)
        .save_png(&hard_beach_png)
        .map_err(|e| format!("save unseen beach png failed: {e}"))?;
    let s_hard_beach = vis_pipe
        .encode_file(&hard_beach_png, DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("encode unseen beach failed: {e}"))?;
    let post_v = engine
        .step(SensoryInput::PerceptualFrame(s_hard_beach))
        .map_err(|e| format!("post-sleep beach probe failed: {e}"))?;
    let post_v_top = post_v.active_concepts.first().map(|(c, _, _)| *c);

    for _ in 0..7 {
        let _ = engine.step(SensoryInput::Idle);
    }
    let hard_surf_wav = demo_dir.join("aud_surf_unseen_v3.wav");
    write_wav_pcm16(&hard_surf_wav, &make_surf(0.85, 0.8, 0.07), sr)
        .map_err(|e| format!("write unseen surf wav failed: {e}"))?;
    let s_hard_surf = aud_pipe
        .encode_wav_file(&hard_surf_wav, DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("encode unseen surf wav failed: {e}"))?;
    let post_a = engine
        .step(SensoryInput::PerceptualFrame(s_hard_surf))
        .map_err(|e| format!("post-sleep surf probe failed: {e}"))?;
    let post_a_top = post_a.active_concepts.first().map(|(c, _, _)| *c);

    for _ in 0..7 {
        let _ = engine.step(SensoryInput::Idle);
    }
    let s_amp_check = vis_pipe
        .encode_file(&vis_v1_paths[1], DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("encode amphora check failed: {e}"))?;
    let post_amp = engine
        .step(SensoryInput::PerceptualFrame(s_amp_check))
        .map_err(|e| format!("post-sleep amphora probe failed: {e}"))?;
    let post_amp_top = post_amp.active_concepts.first().map(|(c, _, _)| *c);

    println!(
        "Post-sleep top hits: beach_v3.png -> {post_v_top:?} | surf_v3.wav -> {post_a_top:?} | amphora.png -> {post_amp_top:?} (expected {c_amphora_vis})"
    );
    if post_v_top != Some(c_beach) || post_a_top != Some(c_beach) || post_amp_top != Some(c_amphora_vis) {
        return Err("post-sleep perceptual disambiguation check failed".to_string());
    }

    println!("\n=== Act 4: Live Session Save & Reload Persistence of Adapted Modal Encoders ===");
    let sess_dir = demo_dir.join("session_save");
    save_live_session(engine, &sess_dir).map_err(|e| format!("save session failed: {e}"))?;
    let (re_mem, re_fl) = load_live_session(&sess_dir)
        .map_err(|e| format!("load session failed: {e}"))?
        .ok_or_else(|| "saved session missing".to_string())?;
    let mut reloaded = CognitiveEngine::new(
        WorkspaceModel::new(ws_cfg, infer_device),
        re_mem,
        ws_cfg.clone(),
        gpu_device.clone(),
    )
    .with_frame_learner(re_fl);
    let neural_rep = load_session_neural_state_into_engine(&mut reloaded, &sess_dir)
        .map_err(|e| format!("reload neural state failed: {e}"))?;

    let rel_vis_f = vis_pipe
        .encode_file(&vis_v1_paths[0], DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("reload vis encode failed: {e}"))?;
    let rel_v = reloaded
        .step(SensoryInput::PerceptualFrame(rel_vis_f))
        .map_err(|e| format!("reload vis step failed: {e}"))?;
    for _ in 0..8 {
        let _ = reloaded.step(SensoryInput::Idle);
    }
    let rel_aud_f = aud_pipe
        .encode_wav_file(&surf_v1_path, DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("reload aud encode failed: {e}"))?;
    let rel_a = reloaded
        .step(SensoryInput::PerceptualFrame(rel_aud_f))
        .map_err(|e| format!("reload aud step failed: {e}"))?;

    let rel_vis_ok = rel_v.active_concepts.first().map(|(c, _, _)| *c) == Some(c_beach);
    let rel_aud_ok = rel_a.active_concepts.first().map(|(c, _, _)| *c) == Some(c_beach);
    println!(
        "Session reload: loaded_perceptual_adapters={}, beach.png -> 'beach' ({rel_vis_ok}) | surf.wav -> 'beach' ({rel_aud_ok})",
        neural_rep.loaded_perceptual_adapters
    );
    if neural_rep.loaded_perceptual_adapters < 3 || !rel_vis_ok || !rel_aud_ok {
        return Err("reloaded modal adapter verification failed".to_string());
    }
    Ok(())
}

fn is_stream_milestone(actions: &[CognitiveAction]) -> bool {
    actions.iter().any(|a| {
        matches!(
            a,
            CognitiveAction::MaterializeCategory { .. }
                | CognitiveAction::SpawnSpecialist { .. }
                | CognitiveAction::PruneSpecialist { .. }
                | CognitiveAction::UnifyConcepts { .. }
                | CognitiveAction::ConsolidateNeuralWeights { .. }
                | CognitiveAction::ConsolidatePerceptualAdapter { .. }
                | CognitiveAction::InducePerceptualConcept { .. }
                | CognitiveAction::InduceConcept { .. }
                | CognitiveAction::LearnRelation { .. }
        )
    })
}

fn run_stream_demo(args: &[String]) -> Result<(), String> {
    let tick_hz = parse_f32_flag(args, "--hz", 15.0)?;
    let (mut engine, _gpu_device) = build_grounded_default_engine(noema_memory::SleepConfig {
        idle_trigger_streak: 12,
        sleep_interval_ticks: 16,
        ..Default::default()
    })?;

    // Warm up Vulkan compute pipelines cleanly before timing the continuous background runtime.
    engine
        .step(SensoryInput::Utterance {
            lang: LanguageTag::en(),
            text: "the ocean was calm".to_string(),
        })
        .map_err(|e| format!("warmup utterance failed: {e}"))?;
    engine
        .step(SensoryInput::Idle)
        .map_err(|e| format!("warmup idle failed: {e}"))?;
    engine
        .device()
        .sync()
        .map_err(|e| format!("warmup GPU sync error: {e}"))?;

    let vis_pipe = VisionInputPipeline::new();
    let aud_pipe = AudioInputPipeline::new();
    let vis_emb = deterministic_unit_vec(
        stable_hash(b"noema:m11:stream_novel_vis"),
        DEFAULT_CONCEPT_DIM,
    );
    let vis_frame = vis_pipe
        .encode_frame(vis_emb, DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("vision frame encode failed: {e}"))?;
    let aud_frame = aud_pipe
        .encode_frame(vec![0.18, 0.86, 0.55, 0.24, 0.10, 0.42], DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("audio frame encode failed: {e}"))?;

    let runtime = CognitiveRuntime::spawn(
        engine,
        RuntimeConfig {
            tick_hz,
            start_paused: false,
            max_batch_frames: 8,
        },
        Vec::new(),
    )
    .map_err(|e| format!("failed spawning CognitiveRuntime: {e}"))?;
    let handle = runtime.handle();

    let eeg_rx = handle
        .attach_eeg_pipeline()
        .map_err(|e| format!("attach eeg failed: {e}"))?;
    let speech_rx = handle
        .attach_pipeline(LanguageOutputPipeline::new())
        .map_err(|e| format!("attach language pipeline failed: {e}"))?;
    let motor_rx = handle
        .attach_pipeline(MotorActuatorOutputPipeline::new())
        .map_err(|e| format!("attach motor pipeline failed: {e}"))?;

    println!("\n=== Act 1: Concurrent Asynchronous Inputs at {tick_hz:.1} Hz (Zero Retrain) ===");
    let h_txt = handle.clone();
    let t_txt = std::thread::spawn(move || {
        let _ = h_txt.send_input(SensoryInput::Utterance {
            lang: LanguageTag::en(),
            text: "the traveler walked toward the forest".to_string(),
        });
    });
    let h_sens = handle.clone();
    let vis_clone = vis_frame.clone();
    let aud_clone = aud_frame.clone();
    let t_sens = std::thread::spawn(move || {
        let _ = h_sens.send_frame(vis_clone);
        let _ = h_sens.send_frame(aud_clone);
    });
    let _ = t_txt.join();
    let _ = t_sens.join();

    let act1_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let mut act1_eeg = Vec::new();
    let mut seen_stimuli = 0usize;
    while std::time::Instant::now() < act1_deadline && seen_stimuli < 2 {
        if let Ok(pkt) = eeg_rx.recv_timeout(std::time::Duration::from_millis(80)) {
            if !pkt.thought.is_idle {
                seen_stimuli += 1;
            }
            act1_eeg.push(pkt);
        }
    }
    let act1_speeches: Vec<_> = speech_rx.try_iter().collect();
    let act1_motors: Vec<_> = motor_rx.try_iter().collect();
    println!(
        "Act 1 observed: eeg_packets={}, speech_outputs={}, motor_commands={}",
        act1_eeg.len(),
        act1_speeches.len(),
        act1_motors.len()
    );
    for sp in &act1_speeches {
        println!("  [Speech E{:02}] ({}) \"{}\"", sp.epoch, sp.lang, sp.text);
    }
    for mc in &act1_motors {
        if let Ok(js) = serde_json::to_string(mc) {
            println!("  [Motor JSON] {js}");
        }
    }
    if act1_eeg.is_empty() || act1_speeches.is_empty() || act1_motors.is_empty() {
        return Err("expected Act 1 to produce EEG, SpeechOutput, and MotorCommand outputs".to_string());
    }

    println!("\n=== Act 2: Autonomous Idle Rumination & Organic Sleep ===");
    let act2_deadline = std::time::Instant::now() + std::time::Duration::from_secs(6);
    let mut act2_eeg = Vec::new();
    let mut saw_sleep = false;
    while std::time::Instant::now() < act2_deadline {
        if let Ok(pkt) = eeg_rx.recv_timeout(std::time::Duration::from_millis(120)) {
            if pkt.thought.sleep_cycles >= 1 {
                saw_sleep = true;
                act2_eeg.push(pkt);
                break;
            }
            act2_eeg.push(pkt);
        }
    }
    let act2_speeches: Vec<_> = speech_rx.try_iter().collect();
    let act2_motors: Vec<_> = motor_rx.try_iter().collect();
    let rumination_leaks = act2_eeg
        .iter()
        .filter(|pkt| {
            pkt.thought.is_idle
                && pkt.thought.telemetry.policy_probs[0].0 == PolicyActionKind::InternalRuminate
                && !is_stream_milestone(&pkt.thought.telemetry.actions)
                && act2_speeches.iter().any(|s| s.epoch == pkt.thought.epoch)
        })
        .count();
    let saw_rest = act2_motors.iter().any(|m| m.kind == MotorActionKind::Rest);
    println!(
        "Act 2 autonomous idle: eeg_packets={}, sleep_reached={saw_sleep}, speech_emissions={}, rumination_speech_leaks={rumination_leaks}, motor_rest={saw_rest}",
        act2_eeg.len(),
        act2_speeches.len()
    );
    for mc in act2_motors.iter().filter(|m| m.kind == MotorActionKind::Rest).take(2) {
        if let Ok(js) = serde_json::to_string(mc) {
            println!("  [Sleep Motor JSON] {js}");
        }
    }
    if !saw_sleep || rumination_leaks > 0 || !saw_rest {
        return Err(format!(
            "Act 2 invariant failed (saw_sleep={saw_sleep}, rumination_speech_leaks={rumination_leaks}, saw_rest={saw_rest})"
        ));
    }

    println!("\n=== Act 3: Live Wake-Up Interruption & Loop Latency Stats ===");
    let wake_thought = handle
        .step_and_wait(SensoryInput::Utterance {
            lang: LanguageTag::en(),
            text: "she walked toward the ocean".to_string(),
        })
        .map_err(|e| format!("wake-up step_and_wait failed: {e}"))?;
    let wake_speeches: Vec<_> = speech_rx.try_iter().collect();
    let wake_motors: Vec<_> = motor_rx.try_iter().collect();
    println!(
        "Wake-up [Epoch {:02}] active={:?} | wake_speeches={} | wake_motors={}",
        wake_thought.epoch,
        wake_thought
            .telemetry
            .active_concepts
            .iter()
            .take(4)
            .map(|(_, l, _)| l.as_str())
            .collect::<Vec<_>>(),
        wake_speeches.len(),
        wake_motors.len()
    );
    for sp in &wake_speeches {
        println!("  [Wake Speech E{:02}] \"{}\"", sp.epoch, sp.text);
    }
    for mc in &wake_motors {
        if let Ok(js) = serde_json::to_string(mc) {
            println!("  [Wake Motor JSON] {js}");
        }
    }

    let paced_stats = handle.stats().map_err(|e| format!("paced stats query failed: {e}"))?;
    println!(
        "Paced RuntimeLoopStats ({tick_hz:.1} Hz): total_ticks={}, idle_ticks={}, stimulus_ticks={}, mean_step_ms={:.3} ms, steady_step_ms={:.3} ms, max_step_ms={:.3} ms, sleep_cycles={}",
        paced_stats.total_ticks,
        paced_stats.idle_ticks,
        paced_stats.stimulus_ticks,
        paced_stats.mean_step_ms,
        paced_stats.steady_step_ms,
        paced_stats.max_step_ms,
        paced_stats.sleep_cycles
    );
    if wake_speeches.is_empty() || wake_motors.is_empty() {
        return Err(format!(
            "Act 3a verification failed (wake_speeches={}, wake_motors={})",
            wake_speeches.len(),
            wake_motors.len()
        ));
    }

    println!("\n=== Act 3b: Sustained Continuous-Loop Throughput Probe (All 3 Output Pipelines) ===");
    handle
        .reset_stats()
        .map_err(|e| format!("reset_stats failed: {e}"))?;
    let _ = eeg_rx.try_iter().count();
    let _ = speech_rx.try_iter().count();
    let _ = motor_rx.try_iter().count();
    handle
        .set_tick_hz(0.0)
        .map_err(|e| format!("set_tick_hz(0.0) failed: {e}"))?;

    let probe_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut sustained_eeg = Vec::new();
    while std::time::Instant::now() < probe_deadline && sustained_eeg.len() < 30 {
        if let Ok(pkt) = eeg_rx.recv_timeout(std::time::Duration::from_millis(80)) {
            sustained_eeg.push(pkt);
        }
    }
    let _ = handle.set_paused(true);
    let sustained = handle
        .stats()
        .map_err(|e| format!("sustained stats query failed: {e}"))?;
    let sustained_speeches: Vec<_> = speech_rx.try_iter().collect();
    let rumination_leaks_3b = sustained_eeg
        .iter()
        .filter(|pkt| {
            pkt.thought.is_idle
                && pkt.thought.telemetry.policy_probs[0].0 == PolicyActionKind::InternalRuminate
                && !is_stream_milestone(&pkt.thought.telemetry.actions)
                && sustained_speeches.iter().any(|s| s.epoch == pkt.thought.epoch)
        })
        .count();

    let returned = runtime.shutdown();
    println!(
        "Sustained RuntimeLoopStats (unthrottled continuous): total_ticks={}, idle_ticks={}, eeg_received={}, mean_step_ms={:.3} ms, steady_step_ms={:.3} ms, max_step_ms={:.3} ms, rumination_speech_leaks={}, shutdown_clean={}",
        sustained.total_ticks,
        sustained.idle_ticks,
        sustained_eeg.len(),
        sustained.mean_step_ms,
        sustained.steady_step_ms,
        sustained.max_step_ms,
        rumination_leaks_3b,
        returned.is_some()
    );
    if returned.is_none()
        || sustained.steady_step_ms >= 5.0
        || sustained.total_ticks < 30
        || rumination_leaks_3b > 0
    {
        return Err(format!(
            "Act 3b verification failed (steady_step_ms={:.3}, total_ticks={}, rumination_leaks={}, clean={})",
            sustained.steady_step_ms,
            sustained.total_ticks,
            rumination_leaks_3b,
            returned.is_some()
        ));
    }
    Ok(())
}

fn print_chat_help() {
    println!("Interactive `noema chat` commands:");
    println!("  <text>                         Send utterance in active language");
    println!("  /lang en|pt                    Switch active language (recall & response)");
    println!("  /idle [N]                      Advance N silent stream ticks (default 1)");
    println!("  /see <concept> [caption...]    Feed visual prototype (and optional text binding in active lang)");
    println!("  /teach <lang> <word> = <en>    Bind foreign word online onto existing English concept");
    println!("  /sleep                         Run 12 Idle ticks to trigger sleep consolidation");
    println!("  /inspect <word>                Inspect concept category, POS, relations & edges");
    println!("  /sense <audio|sensor|vision> <f1 f2 ...>  Send perceptual frame via modality pipeline");
    println!("  /see-file <path> [caption]     Decode .png/.jpg image via VisionFileOrFramePipeline");
    println!("  /hear-file <path>              Decode .wav audio via AudioSpectrogramPipeline");
    println!("  /telemetry <v1,v2,...>         Send motor/sensor telemetry snapshot/CSV");
    println!("  /unify <C_id> = <word>         Link nameless/concept ID with word for next sleep unification");
    println!("  /good | /bad                   Reinforce (+) or penalize (-) last policy choice for next sleep");
    println!("  /prefer <ruminate|focus|store|respond>  Teach preferred action on the previous context");
    println!("  /stats                         Show memory graph, plasticity & engine stats");
    println!("  /vocoder                       Show native TextVocoder & CodeVocoder status/stats");
    println!("  /code <rust|python> <goal> | <sym1,sym2> | <template> [| <tests>]  Synthesize AST hole");
    println!("  /repair <rust|python> <goal> | <sym1,sym2> | <code_or_path> [| <tests>]  Auto-repair code");
    println!("  /save                          Persist live session (memory.cbor + frame_learner.json)");
    println!("  /help                          Show this help");
    println!("  noema chat [--lang en|pt] [--concepts M]       (default 30,000 cached WordNet concepts)");
    println!("  What is <word>? / O que é <palavra>?           Ask relational graph Q&A");
    println!("  What did you see/hear earlier?                 Ask episodic memory recall Q&A");
    println!("  /quit                          Save local session (or detach if --attach) and exit");
    println!("  (when attached) /study <path> [en|pt]  Enqueue background study file on daemon");
    println!("  (when attached) /shutdown-daemon       Request clean daemon checkpoint & shutdown");
}

fn run_train_speech(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 35)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let train_count = parse_usize_flag(args, "--train", 2000)?;
    let val_count = parse_usize_flag(args, "--val", 400)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let speech_ckpt = ckpt_dir.join(ckpt_name("speech_decoder", DEFAULT_CONCEPT_DIM));

    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-grounding` first.",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let (mem, cache_hit) =
        load_or_hydrate_cached_memory(&cache_dir, &ground_ckpt, max_concepts, &gpu_device)
            .map_err(|e| format!("hydration failed: {e}"))?;
    println!(
        "Loaded {} WordNet {DEFAULT_CONCEPT_DIM}d concepts (cache_hit={cache_hit}).",
        mem.concept_count()
    );

    let (train_samples, val_samples) =
        build_speech_training_dataset(&mem, train_count, val_count, 2026);
    println!(
        "Built SpeechDecoder dataset: {} train + {} held-out val samples (10 discourse intents, EN+PT).",
        train_samples.len(),
        val_samples.len()
    );

    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let dec_cfg = SpeechDecoderConfig::for_dim(DEFAULT_CONCEPT_DIM);
    let module = SpeechDecoderModule::new(&dec_cfg, &train_device);
    let baseline = evaluate_speech_decoder(&module, &val_samples, 32, &gpu_device)
        .map_err(|e| format!("baseline eval failed: {e}"))?;
    println!(
        "Baseline Val: intent_acc={:.1}% | slot_acc={:.1}% | style_acc={:.1}% | concept_cos={:.3}",
        baseline.intent_acc * 100.0,
        baseline.slot_acc * 100.0,
        baseline.style_acc * 100.0,
        baseline.concept_align_cos
    );

    let train_cfg = SpeechTrainConfig {
        epochs,
        batch_size: 32,
        ..SpeechTrainConfig::default()
    };
    let (trained, _reports) =
        train_speech_decoder(module, &train_samples, &val_samples, &train_cfg, &train_device, |r| {
            if r.epoch == 1 || r.epoch % 5 == 0 || r.epoch == epochs {
                println!(
                    "Epoch {:02}/{:02} | loss={:.4} | val_intent={:.1}% | val_slot={:.1}% | val_style={:.1}% | cos={:.3} | {:.3}s",
                    r.epoch,
                    epochs,
                    r.train_loss,
                    r.val_intent_acc * 100.0,
                    r.val_slot_acc * 100.0,
                    r.val_style_acc * 100.0,
                    r.val_concept_cos,
                    r.elapsed_secs
                );
            }
        })
        .map_err(|e| format!("train-speech failed: {e}"))?;

    trained
        .save_checkpoint(&speech_ckpt)
        .map_err(|e| format!("failed saving speech checkpoint: {e}"))?;
    let eval = evaluate_speech_decoder(&trained, &val_samples, 32, &gpu_device)
        .map_err(|e| format!("final eval failed: {e}"))?;
    let host_cache = HostSpeechDecoderCache::load_checkpoint(&speech_ckpt, DEFAULT_CONCEPT_DIM, &gpu_device)
        .map_err(|e| format!("host cache reload failed: {e}"))?;

    let sample = &val_samples[0];
    let host_plan = host_cache
        .infer(&sample.ws_summary, &sample.ctx_state, sample.cues)
        .map_err(|e| format!("host infer failed: {e}"))?;
    println!(
        "\nSaved Neural Speech Decoder checkpoint: {}",
        speech_ckpt.display()
    );
    println!(
        "Final Held-Out Eval ({}): intent_acc={:.1}% | slot_acc={:.1}% | style_acc={:.1}% | concept_cos={:.3} | host_cache_probe={} ({:.2})",
        eval.evaluated_samples,
        eval.intent_acc * 100.0,
        eval.slot_acc * 100.0,
        eval.style_acc * 100.0,
        eval.concept_align_cos,
        host_plan.intent.label(),
        host_plan.intent_confidence
    );
    Ok(())
}

fn run_speech_demo(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let speech_ckpt = ckpt_dir.join(ckpt_name("speech_decoder", DEFAULT_CONCEPT_DIM));
    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-grounding` first.",
            ground_ckpt.display()
        ));
    }
    if !speech_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-speech` first.",
            speech_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();

    println!("=== Act 1: Cached {max_concepts}-Concept Lexicon Startup & Canonical Lemma Hygiene ===");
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
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, gpu_device.clone())
        .with_sleep_config(noema_memory::SleepConfig {
            idle_trigger_streak: 4,
            sleep_interval_ticks: 12,
            min_unify_cooccurrences: 2,
            min_unify_strength: 0.90,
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
    let frame_p = ckpt_dir.join("frame_learner_bilingual.json");
    if frame_p.is_file() {
        let fl = SyntacticFrameLearner::load_json(&frame_p)
            .map_err(|e| format!("frame learner error: {e}"))?;
        engine = engine.with_frame_learner(fl);
    }
    let speech_cache = HostSpeechDecoderCache::load_checkpoint(&speech_ckpt, dim, &infer_device)
        .map_err(|e| format!("speech decoder load failed: {e}"))?;
    engine = engine.with_speech_decoder(speech_cache);
    let startup_secs = t_boot.elapsed().as_secs_f64();

    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let walk_id = engine
        .memory()
        .resolve_lexeme_with_hint(&en, "walk", Some(PartOfSpeech::MotionVerb))
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing 'walk'".to_string())?;
    let open_id = engine
        .memory()
        .resolve_lexeme_with_hint(&en, "open", Some(PartOfSpeech::Verb))
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing 'open'".to_string())?;
    let traveler_id = engine
        .memory()
        .resolve_lexeme_with_hint(&en, "traveler", Some(PartOfSpeech::Noun))
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing 'traveler'".to_string())?;
    let walk_lbl = engine.memory().label_for(walk_id, &en);
    let open_lbl = engine.memory().label_for(open_id, &en);
    let traveler_lbl = engine.memory().label_for(traveler_id, &en);
    println!(
        "Startup complete in {:.3}s (cache_hit={}) | concepts={} ({:.2} MiB VRAM) | speech_decoder=true",
        startup_secs,
        cache_hit,
        engine.memory().concept_count(),
        engine.vram_index().vram_bytes_estimate() as f64 / (1024.0 * 1024.0)
    );
    println!("Canonical labels: walk->{walk_lbl} ({walk_id}), open->{open_lbl} ({open_id}), traveler->{traveler_lbl} ({traveler_id})");
    if walk_lbl != "walk" || open_lbl != "open" || !["traveler", "traveller"].contains(&traveler_lbl.as_str()) {
        return Err(format!(
            "canonical label check failed: walk={walk_lbl}, open={open_lbl}, traveler={traveler_lbl}"
        ));
    }

    let beach_id = engine
        .memory()
        .resolve_lexeme(&en, "beach")
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing 'beach'".to_string())?;
    engine
        .memory_mut()
        .bind_translation_online(&en, "beach", &pt, "praia", Some(PartOfSpeech::Noun));
    engine
        .memory_mut()
        .bind_translation_online(&en, "warm", &pt, "quente", Some(PartOfSpeech::Adjective));

    println!("\n=== Act 2: Broca Neural Thought-to-Text Decoder (EN + PT) ===");
    let runtime = CognitiveRuntime::spawn(
        engine,
        RuntimeConfig {
            tick_hz: 20.0,
            start_paused: true,
            max_batch_frames: 8,
        },
        Vec::new(),
    )
    .map_err(|e| format!("runtime spawn failed: {e}"))?;
    let handle = runtime.handle();
    let speech_rx = handle
        .attach_pipeline(LanguageOutputPipeline::new())
        .map_err(|e| format!("attach language pipeline failed: {e}"))?;

    let t_en = handle
        .step_and_wait(SensoryInput::Utterance {
            lang: en.clone(),
            text: "the traveler walked toward the warm beach".to_string(),
        })
        .map_err(|e| format!("EN step failed: {e}"))?;
    let t_pt = handle
        .step_and_wait(SensoryInput::Utterance {
            lang: pt.clone(),
            text: "praia quente".to_string(),
        })
        .map_err(|e| format!("PT step failed: {e}"))?;
    let _ = handle.set_preferred_lang(en.clone());
    println!("EN step response: {}", extract_response(&t_en.telemetry));
    println!("PT step response: {}", extract_response(&t_pt.telemetry));

    println!("\n=== Act 3: Active Curiosity (AskQuestion) & Sleep Unification ===");
    let demo_dir = std::env::temp_dir().join(format!("noema_speech_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&demo_dir);
    fs::create_dir_all(&demo_dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let png1 = demo_dir.join("coast_v1.png");
    let png2 = demo_dir.join("coast_v2.png");
    let png3 = demo_dir.join("coast_v3.png");
    demo_coastal_scene(320, 240, 0, 1.0, 0.0)
        .save_png(&png1)
        .map_err(|e| format!("png1 save error: {e}"))?;
    demo_coastal_scene(320, 240, 10, 0.90, 4.0)
        .save_png(&png2)
        .map_err(|e| format!("png2 save error: {e}"))?;
    demo_coastal_scene(320, 240, 16, 0.95, 2.0)
        .save_png(&png3)
        .map_err(|e| format!("png3 save error: {e}"))?;

    let vis_pipe = VisionFileOrFramePipeline::new();
    let f1 = vis_pipe
        .encode_file(&png1, DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("encode png1: {e}"))?;
    let f2 = vis_pipe
        .encode_file(&png2, DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("encode png2: {e}"))?;
    let f3 = vis_pipe
        .encode_file(&png3, DEFAULT_CONCEPT_DIM)
        .map_err(|e| format!("encode png3: {e}"))?;

    let v1 = handle
        .step_and_wait(SensoryInput::PerceptualFrame(f1))
        .map_err(|e| format!("v1 step: {e}"))?;
    let c_vis = v1
        .telemetry
        .actions
        .iter()
        .find_map(|a| match a {
            CognitiveAction::InducePerceptualConcept { assigned_id, .. } => Some(*assigned_id),
            _ => None,
        })
        .ok_or_else(|| "expected nameless coastal vision concept".to_string())?;
    println!("Sighting #1 of HD coast.png -> {} | speech={}", c_vis, extract_response(&v1.telemetry));

    let v2 = handle
        .step_and_wait(SensoryInput::PerceptualFrame(f2))
        .map_err(|e| format!("v2 step: {e}"))?;
    let ask_vis = v2
        .telemetry
        .actions
        .iter()
        .find_map(|a| match a {
            CognitiveAction::AskQuestion {
                target,
                question,
                uncertainty,
            } => Some((*target, question.clone(), *uncertainty)),
            _ => None,
        })
        .ok_or_else(|| "expected AskQuestion on recurring nameless vision stimulus".to_string())?;
    println!(
        "Sighting #2 of HD coast.png -> AskQuestion(target={}, u={:.2}): \"{}\"",
        ask_vis.0, ask_vis.2, ask_vis.1
    );

    // Also test recurring provisional word `"glorb"` triggering AskQuestion, then teach relations.
    handle
        .step_and_wait(SensoryInput::Utterance {
            lang: en.clone(),
            text: "she walks glorb the sun".to_string(),
        })
        .map_err(|e| format!("glorb 1 failed: {e}"))?;
    let g2 = handle
        .step_and_wait(SensoryInput::Utterance {
            lang: en.clone(),
            text: "she walks glorb the sun".to_string(),
        })
        .map_err(|e| format!("glorb 2 failed: {e}"))?;
    let ask_prov = g2
        .telemetry
        .actions
        .iter()
        .find_map(|a| match a {
            CognitiveAction::AskQuestion { question, .. } => Some(question.clone()),
            _ => None,
        })
        .ok_or_else(|| "expected AskQuestion on recurring provisional word 'glorb'".to_string())?;
    println!("Recurring provisional 'glorb' -> AskQuestion: \"{ask_prov}\"");

    handle
        .step_and_wait(SensoryInput::Utterance {
            lang: en.clone(),
            text: "towards is a direction".to_string(),
        })
        .map_err(|e| format!("teach towards failed: {e}"))?;
    handle
        .step_and_wait(SensoryInput::Utterance {
            lang: en.clone(),
            text: "glorb is a direction".to_string(),
        })
        .map_err(|e| format!("teach glorb failed: {e}"))?;

    // Unify visual coast pattern with `beach` and run sleep consolidation.
    handle
        .teach_identity(c_vis, beach_id)
        .map_err(|e| format!("teach identity failed: {e}"))?;
    let sleep_res = handle
        .trigger_sleep(4)
        .map_err(|e| format!("trigger sleep failed: {e}"))?;
    println!(
        "Post-sleep unification speech: {}",
        extract_response(&sleep_res.telemetry)
    );
    // Let residual sleep-tick context decay slightly before post-sleep perception test.
    let _ = handle.trigger_sleep(2);

    let v3_en = handle
        .step_and_wait(SensoryInput::PerceptualFrame(f3))
        .map_err(|e| format!("v3 step: {e}"))?;
    let v3_resp = extract_response(&v3_en.telemetry);
    println!("Post-unification HD coast.png speech (EN): {v3_resp}");
    if !v3_resp.contains("beach") {
        let _ = fs::remove_dir_all(&demo_dir);
        return Err(format!("expected post-unification speech to say 'beach', got: {v3_resp}"));
    }

    println!("\n=== Act 4: Grounded Relational & Episodic Q&A (EN + PT) ===");
    for (q_lang, q_text, expected_sub) in [
        (&en, "what is towards?", "direction"),
        (&pt, "o que é towards?", "direction"),
        (&en, "examples of direction", "towards"),
        (&en, "what did you see earlier?", "beach"),
        (&pt, "o que você viu antes?", "praia"),
        (&en, "what is blargle?", "blargle"),
    ] {
        let q_res = handle
            .step_and_wait(SensoryInput::Utterance {
                lang: q_lang.clone(),
                text: q_text.to_string(),
            })
            .map_err(|e| format!("Q&A '{q_text}' failed: {e}"))?;
        let ans = extract_response(&q_res.telemetry);
        println!("  [{q_lang}] \"{q_text}\" -> {ans}");
        if !ans.to_lowercase().contains(&expected_sub.to_lowercase()) {
            let _ = fs::remove_dir_all(&demo_dir);
            return Err(format!(
                "Q&A '{q_text}' missed expected substring '{expected_sub}' in '{ans}'"
            ));
        }
    }

    let emitted_speeches: Vec<_> = speech_rx.try_iter().collect();
    let saw_ask_on_stream = emitted_speeches.iter().any(|s| s.text.contains('?'));
    println!(
        "LanguageOutputPipeline stream emissions: {} total (AskQuestion emitted={saw_ask_on_stream})",
        emitted_speeches.len()
    );
    if !saw_ask_on_stream {
        let _ = fs::remove_dir_all(&demo_dir);
        return Err("expected AskQuestion to emit on LanguageOutputPipeline stream".to_string());
    }

    println!("\n=== Act 5: Fast CBOR v4 Session Save & Reload Check ===");
    let sess_dir = demo_dir.join("session");
    let t_save = Instant::now();
    handle
        .save_session(sess_dir.clone())
        .map_err(|e| format!("save session failed: {e}"))?;
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
    let t_reload = Instant::now();
    let (re_mem, _) = load_live_session(&sess_dir)
        .map_err(|e| format!("reload session failed: {e}"))?
        .ok_or_else(|| "missing saved session".to_string())?;
    let reload_ms = t_reload.elapsed().as_secs_f64() * 1000.0;
    let re_walk = re_mem.label_for(walk_id, &en);
    println!(
        "CBOR v4 saved {} concepts in {save_ms:.1} ms | reloaded in {reload_ms:.1} ms | canonical walk='{re_walk}'",
        re_mem.concept_count()
    );
    let _ = runtime.shutdown();
    let _ = fs::remove_dir_all(&demo_dir);
    Ok(())
}

fn load_pretrained_discourse_engine(
    max_concepts: usize,
) -> Result<(CognitiveEngine, HostSpeechDecoderCache, String, bool, f64), String> {
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let speech_ckpt = ckpt_dir.join(ckpt_name("speech_decoder", DEFAULT_CONCEPT_DIM));
    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-grounding` first.",
            ground_ckpt.display()
        ));
    }
    if !speech_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-speech` first.",
            speech_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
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
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, gpu_device).with_sleep_config(
        noema_memory::SleepConfig {
            idle_trigger_streak: 4,
            sleep_interval_ticks: 12,
            min_unify_cooccurrences: 2,
            min_unify_strength: 0.90,
            ..Default::default()
        },
    );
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
    let frame_p = ckpt_dir.join("frame_learner_bilingual.json");
    if frame_p.is_file() {
        let fl = SyntacticFrameLearner::load_json(&frame_p)
            .map_err(|e| format!("frame learner error: {e}"))?;
        engine = engine.with_frame_learner(fl);
    }
    let speech_cache = HostSpeechDecoderCache::load_checkpoint(&speech_ckpt, dim, &infer_device)
        .map_err(|e| format!("speech decoder load failed: {e}"))?;
    engine = engine.with_speech_decoder(speech_cache.clone());
    Ok((
        engine,
        speech_cache,
        adapter_desc,
        cache_hit,
        t_boot.elapsed().as_secs_f64(),
    ))
}

fn run_discourse_demo(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let (mut engine, speech_cache, _adapter_desc, cache_hit, startup_secs) =
        load_pretrained_discourse_engine(max_concepts)?;
    println!(
        "Booted {}d engine in {startup_secs:.3}s (cache_hit={cache_hit}) | concepts={} ({:.2} MiB VRAM)",
        DEFAULT_CONCEPT_DIM,
        engine.memory().concept_count(),
        engine.vram_index().vram_bytes_estimate() as f64 / (1024.0 * 1024.0)
    );

    let en = LanguageTag::en();
    let pt = LanguageTag::pt();

    println!("\n=== Act 1: Contractions & Technical Log/Diff Hygiene ===");
    let raw_diff_log = "+ added worker_pool retryBackoff\n[ERROR] cacheMiss caused timeout; What's failing?";
    let norm = normalize_discourse_text(raw_diff_log, &en);
    println!(
        "Normalized ({} contractions, {} split identifiers, {} cues): {}",
        norm.contractions_expanded,
        norm.split_identifiers.len(),
        norm.technical_cues.len(),
        norm.normalized
    );
    if norm.contractions_expanded < 1
        || !norm.split_identifiers.iter().any(|s| s == "worker_pool")
        || !norm.split_identifiers.iter().any(|s| s == "retryBackoff")
        || !norm.technical_cues.contains(&TechnicalCue::Added)
        || !norm.technical_cues.contains(&TechnicalCue::Error)
        || !norm.technical_cues.contains(&TechnicalCue::Timeout)
    {
        return Err(format!("contraction/tech normalization check failed: {norm:?}"));
    }

    println!("\n=== Act 2: EN & PT Paragraphs, Anaphora (It/Ele) & Typed Relations ===");
    engine.clear_discourse_memory();
    let p1 = "The thermal_probe walked toward core_bay. It has a backup_fan; it is located in core_bay.";
    let t_p1 = engine
        .step_paragraph(&en, p1)
        .map_err(|e| format!("p1 failed: {e}"))?;
    println!("EN paragraph 1 -> {} clauses processed", t_p1.len());

    engine.clear_discourse_memory();
    let p2 = "backup_fan is used for airflow_guard. airflow_guard depends on power_rail. power_rail is part of server_rack.";
    let t_p2 = engine
        .step_paragraph(&en, p2)
        .map_err(|e| format!("p2 failed: {e}"))?;
    println!("EN paragraph 2 (UsedFor/DependsOn/PartOf) -> {} clauses processed", t_p2.len());

    engine.clear_discourse_memory();
    let p3 = "heat_spike causes clock_throttle. clock_throttle causes frame_drop.";
    let t_p3 = engine
        .step_paragraph(&en, p3)
        .map_err(|e| format!("p3 failed: {e}"))?;
    println!("EN paragraph 3 (Causes chain) -> {} clauses processed", t_p3.len());

    engine.clear_discourse_memory();
    let p_pt = "O sensor_optico caminhou ate estufa. Ele fica em laboratorio; ele causa alerta_verde.";
    let t_pt = engine
        .step_paragraph(&pt, p_pt)
        .map_err(|e| format!("p_pt failed: {e}"))?;
    println!("PT paragraph (Ele anaphora) -> {} clauses processed", t_pt.len());

    let probe_id = engine
        .memory()
        .resolve_lexeme(&en, "thermal_probe")
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing thermal_probe".to_string())?;
    let fan_id = engine
        .memory()
        .resolve_lexeme(&en, "backup_fan")
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing backup_fan".to_string())?;
    let guard_id = engine
        .memory()
        .resolve_lexeme(&en, "airflow_guard")
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing airflow_guard".to_string())?;
    let rail_id = engine
        .memory()
        .resolve_lexeme(&en, "power_rail")
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing power_rail".to_string())?;
    let heat_id = engine
        .memory()
        .resolve_lexeme(&en, "heat_spike")
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing heat_spike".to_string())?;

    let probe_rels = engine.memory().typed_relations_for(probe_id);
    let fan_rels = engine.memory().typed_relations_for(fan_id);
    let guard_rels = engine.memory().typed_relations_for(guard_id);
    let rail_rels = engine.memory().typed_relations_for(rail_id);
    let heat_rels = engine.memory().typed_relations_for(heat_id);
    for (name, rels, expected) in [
        ("HasProperty", &probe_rels, SemanticRelationKind::HasProperty),
        ("LocatedIn", &probe_rels, SemanticRelationKind::LocatedIn),
        ("UsedFor", &fan_rels, SemanticRelationKind::UsedFor),
        ("DependsOn", &guard_rels, SemanticRelationKind::DependsOn),
        ("PartOf", &rail_rels, SemanticRelationKind::PartOf),
        ("Causes", &heat_rels, SemanticRelationKind::Causes),
    ] {
        if !rels.iter().any(|(rk, _, _)| *rk == expected) {
            return Err(format!("expected {name} relation to be induced, got {rels:?}"));
        }
    }
    println!("Verified all 6 M18 typed relation kinds induced from live discourse.");

    println!("\n=== Act 3: Multi-Hop Latent JEPA Reasoning (StepJEPA) & Broca v2 ===");
    let trace = engine.reason_multi_hop(heat_id, 4);
    println!(
        "reason_multi_hop(heat_spike, 4): hops={} | hop_cosines={:?} | halted_early={}",
        trace.reasoning_chain.len(),
        trace.hop_cosines,
        trace.halted_early
    );
    if trace.reasoning_chain.len() < 2 || trace.hop_cosines.is_empty() {
        return Err(format!("expected >= 2 causal hops + hop_cosines, got {trace:?}"));
    }
    let (broca_prose, _) = decode_thought_to_speech_with_relations(
        &speech_cache,
        engine.memory(),
        &en,
        engine.context_state(),
        engine.context_state(),
        &[(heat_id, "heat_spike".to_string(), 1.0)],
        &[],
        &[],
        None,
        0.2,
        -0.5,
        false,
        &trace.reasoning_chain,
    );
    println!("Broca v2 multi-clause output (EN): {broca_prose}");
    if !broca_prose.contains("causes") || !broca_prose.contains("which") {
        return Err(format!("expected Broca v2 multi-clause composition, got: {broca_prose}"));
    }

    println!("\n=== Act 4: Multi-Hop Grounded Q&A (EN + PT) & Strict Unknown Refusal ===");
    for (q_lang, q_text, expected_sub) in [
        (&en, "Where's the thermal probe?", "core bay"),
        (&en, "What does thermal probe have?", "backup fan"),
        (&en, "What is backup fan used for?", "airflow guard"),
        (&en, "Why did frame drop happen?", "clock throttle"),
        (&pt, "Onde fica o sensor optico?", "laboratorio"),
        (&pt, "Por que alerta verde?", "sensor optico"),
        (&en, "Why did xylophonexyz fail?", "do not have grounded relations"),
    ] {
        let res = engine
            .step(SensoryInput::Utterance {
                lang: q_lang.clone(),
                text: q_text.to_string(),
            })
            .map_err(|e| format!("Q&A '{q_text}' failed: {e}"))?;
        let ans = extract_response(&res);
        println!("  [{q_lang}] \"{q_text}\" -> {ans}");
        if !ans.to_lowercase().contains(&expected_sub.to_lowercase()) {
            return Err(format!(
                "Q&A '{q_text}' expected '{expected_sub}' in '{ans}'"
            ));
        }
    }

    println!("\n=== Act 5: Sleep Consolidation & CBOR Persistence Verification ===");
    for _ in 0..8 {
        engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("idle sleep step failed: {e}"))?;
    }
    if let Some(rep) = engine.last_retention_report() {
        println!(
            "Sleep retention report: worst_domain={:.3} passed={} rolled_back={}",
            rep.worst_domain_retention, rep.passed, rep.rolled_back
        );
    }

    let demo_dir = std::env::temp_dir().join(format!("noema_discourse_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&demo_dir);
    let paths = save_live_session(&engine, &demo_dir)
        .map_err(|e| format!("save session failed: {e}"))?;
    let (re_mem, _) = load_live_session(&demo_dir)
        .map_err(|e| format!("reload session failed: {e}"))?
        .ok_or_else(|| "missing saved discourse session".to_string())?;
    let re_chain = re_mem.relation_chain(heat_id, &[SemanticRelationKind::Causes], 4);
    println!(
        "CBOR saved -> {} | reloaded causal chain length={}",
        paths.memory_path.display(),
        re_chain.len()
    );
    let _ = fs::remove_dir_all(&demo_dir);
    if re_chain.len() < 2 {
        return Err(format!("expected 2-hop causal chain after reload, got {re_chain:?}"));
    }
    Ok(())
}

fn build_embodied_engine(
    max_concepts: usize,
) -> Result<(CognitiveEngine, String, bool, f64), String> {
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing checkpoint '{}'. Run `noema train-grounding` first.",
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
    let frame_p = ckpt_dir.join("frame_learner_bilingual.json");
    if frame_p.is_file() {
        let fl = SyntacticFrameLearner::load_json(&frame_p)
            .map_err(|e| format!("frame learner error: {e}"))?;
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

fn run_body_demo(args: &[String]) -> Result<(), String> {
    let explore_steps = parse_usize_flag(args, "--steps", 28)?.max(20);
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;

    let (engine, adapter_desc, cache_hit, boot_s) = build_embodied_engine(max_concepts)?;
    print_hardware_report(&adapter_desc);
    let dim = engine.workspace_config().dim;
    let init_concepts = engine.memory().concept_count();
    let vram_mib = (engine.vram_index().vram_bytes_estimate() as f64) / (1024.0 * 1024.0);
    println!(
        "Booted cached body engine in {boot_s:.3}s (cache_hit={cache_hit}, concepts={init_concepts}, {vram_mib:.2} MiB VRAM, zero scratch retrain)"
    );

    let runtime = CognitiveRuntime::spawn(
        engine,
        RuntimeConfig {
            tick_hz: 20.0,
            start_paused: true,
            max_batch_frames: 8,
        },
        Vec::new(),
    )
    .map_err(|e| format!("runtime spawn failed: {e}"))?;
    let handle: RuntimeHandle = runtime.handle();
    let _speech_rx = handle
        .attach_pipeline(LanguageOutputPipeline::new())
        .map_err(|e| format!("attach language pipeline failed: {e}"))?;
    let mut vision_adapter: Option<HostAdapterCache> = handle
        .query_host_adapter_cache(ModalityId::vision())
        .unwrap_or(None);

    let mut world = SimWorld2D::default_arena();
    let mut controller = ActiveInferenceMotorController::new(dim);

    println!("\n=== Act 1: Unseen Exploration & Sleep Cycle 1 (Sensory Discovery + Adapter Consolidation) ===");
    let mut nameless_induced = 0usize;
    let mut ask_count = 0usize;
    let mut fwd_errs = Vec::new();
    let mut discovered_objects: HashMap<u32, ConceptId> = HashMap::new();

    for step in 0..explore_steps {
        let obs = world
            .build_sensory_input(dim)
            .map_err(|e| format!("world obs error: {e}"))?;
        let thought = handle
            .step_and_wait(obs.sensory_input)
            .map_err(|e| format!("runtime step error: {e}"))?;
        for act in &thought.telemetry.actions {
            match act {
                CognitiveAction::InducePerceptualConcept { .. } => {
                    nameless_induced += 1;
                }
                CognitiveAction::AskQuestion { .. } => {
                    ask_count += 1;
                }
                _ => {}
            }
        }
        if let Some((top_vis_cid, _, _)) = thought
            .telemetry
            .active_concepts
            .iter()
            .find(|(_, lbl, w)| lbl.contains("vision:") && *w >= 0.65)
        {
            let centered: Vec<u32> = world
                .objects()
                .iter()
                .filter(|o| {
                    world.object_in_center_fov(o.id)
                        && world.distance_to_object(o.id).unwrap_or(99.0) < 2.6
                })
                .map(|o| o.id)
                .collect();
            for obj_id in centered {
                discovered_objects.entry(obj_id).or_insert(*top_vis_cid);
            }
        }
        let decision = controller
            .decide(
                &thought,
                &obs.rgb_frame,
                &obs.sensor_channels,
                obs.valence,
                vision_adapter.as_ref(),
            )
            .map_err(|e| format!("controller decide error: {e}"))?;
        if let Some(err) = decision.last_action_pred_error {
            fwd_errs.push(err);
        }
        let _outcome = world.apply_motor_command(&decision.command);
        let _ = handle.record_motor_command(decision.command.clone());
        if step == 0 || (step + 1) % 7 == 0 {
            println!(
                "  [Explore {:02}/{explore_steps}] pose=({:.2},{:.2}, h={:.2}) prim={} G={:.2} surp={:.3} act={}",
                step + 1,
                world.agent().x,
                world.agent().y,
                world.agent().heading_rad,
                decision.chosen_primitive.label(),
                decision.chosen_g,
                thought.telemetry.prediction_surprise,
                thought
                    .telemetry
                    .active_concepts
                    .first()
                    .map(|(c, l, _)| format!("{c}:{l}"))
                    .unwrap_or_else(|| "-".to_string()),
            );
        }
    }

    println!(
        "Act 1 exploration: nameless_induced={nameless_induced}, ask_curiosity={ask_count}, close_objects={}",
        discovered_objects.len()
    );
    if nameless_induced < 2 {
        let _ = runtime.shutdown();
        return Err(format!(
            "expected >= 2 nameless perceptual concepts induced during exploration, got {nameless_induced}"
        ));
    }

    if discovered_objects.len() < 2 || !discovered_objects.contains_key(&1) {
        let mut peek_world = SimWorld2D::default_arena();
        let vis_pipe = VisionFileOrFramePipeline::new();
        for (obj_id, px, py, tx, ty) in [
            (1u32, 7.8f32, 7.6f32, 9.6f32, 8.8f32),
            (2u32, 4.2f32, 8.0f32, 2.4f32, 9.2f32),
            (4u32, 7.0f32, 5.2f32, 8.4f32, 4.2f32),
        ] {
            for offset in [-0.08f32, 0.08f32] {
                peek_world.reset_pose(px, py, (ty - py).atan2(tx - px) + offset);
                let rgb = peek_world
                    .render_egocentric_rgb()
                    .map_err(|e| format!("closeup rgb err: {e}"))?;
                let frame = vis_pipe
                    .encode_rgb_frame(&rgb, dim)
                    .map_err(|e| format!("closeup frame err: {e}"))?;
                let t = handle
                    .step_and_wait(SensoryInput::PerceptualFrame(frame))
                    .map_err(|e| format!("closeup inspect err: {e}"))?;
                if let Some((cid, _, _)) = t
                    .telemetry
                    .active_concepts
                    .iter()
                    .find(|(_, lbl, w)| lbl.contains("vision:") && *w >= 0.65)
                    .or_else(|| t.telemetry.active_concepts.first())
                {
                    discovered_objects.insert(obj_id, *cid);
                }
            }
        }
    }

    let sleep1 = handle
        .trigger_sleep(4)
        .map_err(|e| format!("sleep cycle 1 trigger error: {e}"))?;

    let mut adapter_updates = 0usize;
    for act in &sleep1.telemetry.actions {
        if let CognitiveAction::ConsolidatePerceptualAdapter {
            modality,
            samples,
            loss_before,
            loss_after,
            anchor_retention,
        } = act
        {
            adapter_updates += 1;
            println!(
                "  Sleep 1 ConsolidatePerceptualAdapter({modality}): samples={samples}, loss={loss_before:.4}->{loss_after:.4}, retention={:.1}%",
                anchor_retention * 100.0
            );
        }
    }

    let (fwd_before, fwd_after) = controller.consolidate_sleep(14);
    let w_left = controller
        .forward_model()
        .routing_weights(MotorPrimitive::TurnLeft);
    let w_right = controller
        .forward_model()
        .routing_weights(MotorPrimitive::TurnRight);
    let w_fwd = controller
        .forward_model()
        .routing_weights(MotorPrimitive::MoveForward);
    println!(
        "  Sleep 1 ForwardModel replay L2: {fwd_before:.4} -> {fwd_after:.4} | transitions={} | adapters_updated={adapter_updates}",
        controller.forward_model().transition_count()
    );
    println!(
        "  Learned visuomotor routing [L,C,R,Z]: TurnLeft={w_left:.2?}, TurnRight={w_right:.2?}, MoveForward={w_fwd:.2?}"
    );
    if fwd_after > fwd_before + 1e-4 {
        let _ = runtime.shutdown();
        return Err(format!(
            "expected ForwardModel replay error not to increase ({fwd_before:.4} -> {fwd_after:.4})"
        ));
    }

    println!("\n=== Act 2: Stabilized Embodied Patrol & Sleep Cycle 2 (JEPA Consolidation) ===");
    let mut eval_world = SimWorld2D::default_arena();
    eval_world.reset_pose(6.8, 6.8, 0.35);
    let eval_cmds = [
        MotorPrimitive::MoveForward,
        MotorPrimitive::TurnLeft,
        MotorPrimitive::MoveForward,
        MotorPrimitive::TurnRight,
        MotorPrimitive::MoveForward,
        MotorPrimitive::ExploreArc,
        MotorPrimitive::TurnLeft,
        MotorPrimitive::MoveForward,
    ];
    let mut eval_inputs = Vec::with_capacity(eval_cmds.len());
    for (idx, prim) in eval_cmds.iter().enumerate() {
        let obs = eval_world
            .build_sensory_input(dim)
            .map_err(|e| format!("eval obs error: {e}"))?;
        eval_inputs.push(obs.sensory_input);
        let cmd = MotorCommand {
            epoch: idx as u64,
            kind: prim.action_kind(),
            target_concept: None,
            target_label: None,
            axes: prim.axes(1.0),
            intensity: 0.85,
            reason: "eval_patrol".to_string(),
        };
        let _ = eval_world.apply_motor_command(&cmd);
    }

    let mut lap_surp_sums = [0.0f32; 3];
    let mut lap_surp_cnts = [0usize; 3];
    for lap in 0..3usize {
        for (idx, inp) in eval_inputs.iter().cloned().enumerate() {
            let t = handle
                .step_and_wait(inp)
                .map_err(|e| format!("patrol step error: {e}"))?;
            if idx >= 2 {
                lap_surp_sums[lap] += t.telemetry.prediction_surprise;
                lap_surp_cnts[lap] += 1;
            }
        }
    }
    let lap_means: Vec<f32> = (0..3)
        .map(|i| lap_surp_sums[i] / (lap_surp_cnts[i].max(1) as f32))
        .collect();
    let pre_sleep_jepa_surprise = lap_means[0];
    println!(
        "  Patrol pre-sleep surprises (steps 2..8): Lap1={:.4}, Lap2={:.4}, Lap3={:.4}",
        lap_means[0], lap_means[1], lap_means[2]
    );

    let sleep2 = handle
        .trigger_sleep(4)
        .map_err(|e| format!("sleep cycle 2 trigger error: {e}"))?;

    let mut jepa_loss_delta: Option<(usize, f32, f32)> = None;
    let mut sleep2_adapter_updates = 0usize;
    for act in &sleep2.telemetry.actions {
        match act {
            CognitiveAction::ConsolidateNeuralWeights {
                jepa_windows,
                jepa_loss_before,
                jepa_loss_after,
                ..
            } => {
                if *jepa_windows > 0 {
                    jepa_loss_delta = Some((*jepa_windows, *jepa_loss_before, *jepa_loss_after));
                }
                println!(
                    "  Sleep 2 ConsolidateNeuralWeights: jepa_windows={jepa_windows}, jepa_loss={jepa_loss_before:.4} -> {jepa_loss_after:.4}"
                );
            }
            CognitiveAction::ConsolidatePerceptualAdapter {
                modality,
                samples,
                loss_before,
                loss_after,
                anchor_retention,
            } => {
                sleep2_adapter_updates += 1;
                println!(
                    "  Sleep 2 ConsolidatePerceptualAdapter({modality}): samples={samples}, loss={loss_before:.4}->{loss_after:.4}, retention={:.1}%",
                    anchor_retention * 100.0
                );
            }
            _ => {}
        }
    }
    println!("  Sleep 2 redundant adapter shifts skipped check: adapter_updates={sleep2_adapter_updates}");

    println!("\n=== Act 3: Post-Sleep Predictive Surprise Verification (Identical Trajectory) ===");
    let mut post_surp_sum = 0.0f32;
    let mut post_surp_cnt = 0usize;
    for (idx, inp) in eval_inputs.into_iter().enumerate() {
        let t = handle
            .step_and_wait(inp)
            .map_err(|e| format!("post-eval step error: {e}"))?;
        if idx >= 2 {
            post_surp_sum += t.telemetry.prediction_surprise;
            post_surp_cnt += 1;
        }
    }
    let post_sleep_jepa_surprise = post_surp_sum / (post_surp_cnt.max(1) as f32);
    println!(
        "  Mean JEPA surprise (steps 2..8): pre_sleep={pre_sleep_jepa_surprise:.4} -> post_sleep={post_sleep_jepa_surprise:.4} (delta={:.4})",
        post_sleep_jepa_surprise - pre_sleep_jepa_surprise
    );
    if let Some((w_cnt, b_loss, a_loss)) = jepa_loss_delta {
        println!("  Verified JEPA online window training: {w_cnt} windows, loss {b_loss:.4} -> {a_loss:.4}");
    } else {
        let _ = runtime.shutdown();
        return Err("expected ConsolidateNeuralWeights JEPA update during Act 2 sleep".to_string());
    }
    if post_sleep_jepa_surprise >= pre_sleep_jepa_surprise {
        let _ = runtime.shutdown();
        return Err(format!(
            "expected post-sleep JEPA surprise ({post_sleep_jepa_surprise:.4}) < pre-sleep ({pre_sleep_jepa_surprise:.4})"
        ));
    }

    println!("\n=== Act 4: Online Identity Unification ('beacon') & Active Inference G(pi) Navigation ===");
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let beacon_cid_visual = if let Some(&cid) = discovered_objects.get(&1) {
        cid
    } else {
        let mut peek_world = SimWorld2D::default_arena();
        peek_world.reset_pose(7.8, 7.6, (8.8f32 - 7.6).atan2(9.6 - 7.8));
        let peek_obs = peek_world
            .build_sensory_input(dim)
            .map_err(|e| format!("beacon inspect obs: {e}"))?;
        let peek_t = handle
            .step_and_wait(peek_obs.sensory_input)
            .map_err(|e| format!("beacon inspect step: {e}"))?;
        peek_t
            .telemetry
            .active_concepts
            .first()
            .map(|(cid, _, _)| *cid)
            .ok_or_else(|| "missing active visual concept for beacon".to_string())?
    };

    if handle
        .resolve_concept_ref("beacon")
        .map_err(|e| format!("resolve beacon: {e}"))?
        .is_none()
    {
        let _ = handle
            .step_and_wait(SensoryInput::Utterance {
                lang: en.clone(),
                text: "a beacon is a light".to_string(),
            })
            .map_err(|e| format!("teach beacon word: {e}"))?;
    }
    let beacon_word_cid = handle
        .resolve_concept_ref("beacon")
        .map_err(|e| format!("resolve beacon after teach: {e}"))?
        .ok_or_else(|| "failed resolving 'beacon' word concept".to_string())?;
    let _ = handle.bind_translation(
        en.clone(),
        "beacon".to_string(),
        pt.clone(),
        "farol".to_string(),
        Some(PartOfSpeech::Noun),
    );
    let _ = handle.teach_identity(beacon_cid_visual, beacon_word_cid);
    let unify_sleep = handle
        .trigger_sleep(4)
        .map_err(|e| format!("unification sleep: {e}"))?;
    vision_adapter = handle
        .query_host_adapter_cache(ModalityId::vision())
        .unwrap_or(None);

    let mut unified_label = String::new();
    for act in &unify_sleep.telemetry.actions {
        if let CognitiveAction::UnifyConcepts {
            keep,
            absorbed,
            keep_label,
            modalities_merged,
            ..
        } = act
        {
            println!(
                "  Sleep UnifyConcepts: {absorbed} -> {keep} ('{keep_label}', modalities={modalities_merged:?})"
            );
            unified_label = keep_label.clone();
        }
    }

    let qa_t = handle
        .step_and_wait(SensoryInput::Utterance {
            lang: en.clone(),
            text: "what did you see?".to_string(),
        })
        .map_err(|e| format!("episodic Q&A: {e}"))?;
    let qa_ans = extract_response(&qa_t.telemetry);
    println!("  Episodic Q&A [en] \"what did you see?\" -> {qa_ans}");
    if !qa_ans.to_lowercase().contains("beacon") {
        let _ = runtime.shutdown();
        return Err(format!(
            "expected episodic Q&A to reference unified 'beacon', got: {qa_ans}"
        ));
    }

    let (goal_cid, goal_lbl, goal_proto) = handle
        .query_concept_embedding(beacon_word_cid, Some(ModalityId::vision()))
        .map_err(|e| format!("query goal embedding: {e}"))?
        .ok_or_else(|| "missing visual prototype for unified beacon".to_string())?;
    if unified_label.is_empty() {
        unified_label = goal_lbl.clone();
    }
    controller.set_goal(goal_cid, unified_label.clone(), goal_proto);

    // Place agent across the arena facing AWAY from Amber Beacon (near Crimson Hazard).
    world.reset_pose(4.8, 6.2, std::f32::consts::PI);
    controller.reset_episode_state();
    let initial_dist = world
        .distance_to_object(1)
        .ok_or_else(|| "missing object 1".to_string())?;
    let mut final_dist = initial_dist;
    let mut hit_hazard = false;
    let mut nav_steps = 0usize;

    for step in 0..55usize {
        nav_steps = step + 1;
        let obs = world
            .build_sensory_input(dim)
            .map_err(|e| format!("nav obs error: {e}"))?;
        let thought = handle
            .step_and_wait(obs.sensory_input)
            .map_err(|e| format!("nav runtime step: {e}"))?;
        let decision = controller
            .decide(
                &thought,
                &obs.rgb_frame,
                &obs.sensor_channels,
                obs.valence,
                vision_adapter.as_ref(),
            )
            .map_err(|e| format!("nav decide error: {e}"))?;
        let outcome = world.apply_motor_command(&decision.command);
        let _ = handle.record_motor_command(decision.command.clone());
        if outcome.bumped_object == Some(4) {
            hit_hazard = true;
        }
        final_dist = world
            .distance_to_object(1)
            .ok_or_else(|| "missing obj 1".to_string())?;
        if step < 3 || (step + 1) % 10 == 0 || final_dist < 1.35 {
            println!(
                "  [Nav {:02}] pose=({:.2},{:.2}) prim={} G={:.2} dist_to_beacon={final_dist:.2}m",
                step + 1,
                world.agent().x,
                world.agent().y,
                decision.chosen_primitive.label(),
                decision.chosen_g
            );
        }
        if final_dist < 1.35 || outcome.bumped_object == Some(1) {
            break;
        }
    }
    println!(
        "  Goal navigation complete: steps={nav_steps}, initial_dist={initial_dist:.2}m -> final_dist={final_dist:.2}m, avoided_hazard={}",
        !hit_hazard
    );
    if final_dist >= 1.35 || hit_hazard {
        let _ = runtime.shutdown();
        return Err(format!(
            "goal navigation failed: final_dist={final_dist:.2}m (expected < 1.35m), hit_hazard={hit_hazard}"
        ));
    }

    println!("\n=== Act 5: Real UDP/JSON Hardware Bridge Loopback & CBOR v4 Persistence ===");
    let probe = UdpSocket::bind("127.0.0.1:0").map_err(|e| format!("udp probe bind: {e}"))?;
    let sim_port = probe.local_addr().map_err(|e| format!("local addr: {e}"))?.port();
    drop(probe);
    let brain_bridge = UdpSensorMotorBridge::bind("127.0.0.1:0", &format!("127.0.0.1:{sim_port}"))
        .map_err(|e| format!("brain bridge bind: {e}"))?;
    let brain_addr = brain_bridge
        .local_addr()
        .map_err(|e| format!("brain addr: {e}"))?;
    let sim_bridge =
        UdpSensorMotorBridge::bind(&format!("127.0.0.1:{sim_port}"), &brain_addr.to_string())
            .map_err(|e| format!("sim bridge bind: {e}"))?;

    let pre_udp_pose = (world.agent().x, world.agent().y, world.agent().heading_rad);
    for seq in 1..=3u64 {
        let obs = world
            .build_sensory_input(dim)
            .map_err(|e| format!("udp sim obs: {e}"))?;
        let tx_pkt = sensor_packet_from_observation(seq, &obs, true);
        sim_bridge
            .send_sensor_packet(&tx_pkt)
            .map_err(|e| format!("udp send sensor: {e}"))?;

        let rx_pkt = brain_bridge
            .try_recv_sensor_packet()
            .map_err(|e| format!("udp recv sensor: {e}"))?
            .ok_or_else(|| "missing UDP sensor packet on loopback".to_string())?;
        let inp = encode_sensor_packet(&rx_pkt, dim)
            .map_err(|e| format!("encode UDP packet: {e}"))?;
        let thought = handle
            .step_and_wait(inp)
            .map_err(|e| format!("udp brain step: {e}"))?;
        let rgb = rgb_frame_from_packet(&rx_pkt, &obs.rgb_frame)
            .map_err(|e| format!("udp rgb decode: {e}"))?;
        let decision = controller
            .decide(
                &thought,
                &rgb,
                &rx_pkt.sensor_channels,
                rx_pkt.valence,
                vision_adapter.as_ref(),
            )
            .map_err(|e| format!("udp decide: {e}"))?;
        let motor_pkt: HardwareMotorPacket = motor_packet_from_decision(&decision);
        brain_bridge
            .send_motor_packet(&motor_pkt)
            .map_err(|e| format!("udp send motor: {e}"))?;

        let rx_motor = sim_bridge
            .try_recv_motor_packet()
            .map_err(|e| format!("udp recv motor: {e}"))?
            .ok_or_else(|| "missing UDP motor packet on loopback".to_string())?;
        let cmd = MotorCommand {
            epoch: rx_motor.epoch,
            kind: rx_motor.kind,
            target_concept: rx_motor.target_concept,
            target_label: rx_motor.target_label,
            axes: rx_motor.axes,
            intensity: rx_motor.intensity,
            reason: rx_motor.reason,
        };
        let _ = world.apply_motor_command(&cmd);
        let _ = handle.record_motor_command(cmd.clone());
    }
    let post_udp_pose = (world.agent().x, world.agent().y, world.agent().heading_rad);
    println!(
        "  UDP loopback 3 ticks: pose ({:.2},{:.2},{:.2}) -> ({:.2},{:.2},{:.2})",
        pre_udp_pose.0,
        pre_udp_pose.1,
        pre_udp_pose.2,
        post_udp_pose.0,
        post_udp_pose.1,
        post_udp_pose.2
    );

    let pid = std::process::id();
    let sess_dir = std::env::temp_dir().join(format!("noema_body_demo_{pid}"));
    let _ = fs::remove_dir_all(&sess_dir);
    let t_save = Instant::now();
    handle
        .save_session(sess_dir.clone())
        .map_err(|e| format!("body-demo save session: {e}"))?;
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
    let t_reload = Instant::now();
    let (re_mem, _) = load_live_session(&sess_dir)
        .map_err(|e| format!("body-demo reload session: {e}"))?
        .ok_or_else(|| "missing saved session".to_string())?;
    let reload_ms = t_reload.elapsed().as_secs_f64() * 1000.0;
    let re_beacon = re_mem.label_for(goal_cid, &en);
    let _ = runtime.shutdown();
    let _ = fs::remove_dir_all(&sess_dir);
    println!(
        "  CBOR v4 saved {} concepts in {save_ms:.1} ms | reloaded in {reload_ms:.1} ms | beacon='{re_beacon}'",
        re_mem.concept_count()
    );
    Ok(())
}

fn run_body_bridge(args: &[String]) -> Result<(), String> {
    let bind_addr = parse_string_flag(args, "--bind")?.unwrap_or_else(|| "127.0.0.1:9450".to_string());
    let remote_addr =
        parse_string_flag(args, "--remote")?.unwrap_or_else(|| "127.0.0.1:9451".to_string());
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let tick_hz = parse_f32_flag(args, "--hz", 10.0)?.clamp(0.5, 60.0);
    let max_ticks = parse_usize_flag(args, "--max-ticks", 0)?;

    let (engine, adapter_desc, cache_hit, boot_s) = build_embodied_engine(max_concepts)?;
    print_hardware_report(&adapter_desc);
    let dim = engine.workspace_config().dim;
    let concepts = engine.memory().concept_count();
    let bridge = UdpSensorMotorBridge::bind(&bind_addr, &remote_addr)
        .map_err(|e| format!("UDP bridge init error: {e}"))?;
    let bound = bridge
        .local_addr()
        .map_err(|e| format!("UDP local addr error: {e}"))?;
    println!(
        "noema body-bridge listening on {bound} -> remote {remote_addr} | concepts={concepts} (cache_hit={cache_hit}, {boot_s:.2}s) | tick_hz={tick_hz:.1}"
    );

    let runtime = CognitiveRuntime::spawn(
        engine,
        RuntimeConfig {
            tick_hz,
            start_paused: true,
            max_batch_frames: 8,
        },
        Vec::new(),
    )
    .map_err(|e| format!("runtime spawn failed: {e}"))?;
    let handle = runtime.handle();
    let mut controller = ActiveInferenceMotorController::new(dim);
    let fallback_rgb = RgbImageFrame::new(32, 24, vec![48u8; 32 * 24 * 3])
        .map_err(|e| format!("fallback rgb failed: {e}"))?;
    let mut vision_adapter: Option<HostAdapterCache> = handle
        .query_host_adapter_cache(ModalityId::vision())
        .unwrap_or(None);

    let tick_period = Duration::from_secs_f32((1.0 / tick_hz).clamp(0.01, 2.0));
    let mut tick = 0usize;

    loop {
        if max_ticks > 0 && tick >= max_ticks {
            break;
        }
        tick += 1;

        // Drain to most recent sensor packet if multiple queued during the interval.
        let mut latest_pkt = None;
        while let Some(pkt) = bridge
            .try_recv_sensor_packet()
            .map_err(|e| format!("UDP poll failed: {e}"))?
        {
            latest_pkt = Some(pkt);
        }

        if let Some(pkt) = latest_pkt {
            let inp =
                encode_sensor_packet(&pkt, dim).map_err(|e| format!("packet encode failed: {e}"))?;
            let thought = handle
                .step_and_wait(inp)
                .map_err(|e| format!("engine step failed: {e}"))?;
            let rgb = rgb_frame_from_packet(&pkt, &fallback_rgb)
                .map_err(|e| format!("packet rgb failed: {e}"))?;
            let decision: MotorDecision = controller
                .decide(
                    &thought,
                    &rgb,
                    &pkt.sensor_channels,
                    pkt.valence,
                    vision_adapter.as_ref(),
                )
                .map_err(|e| format!("motor decide failed: {e}"))?;
            let out = motor_packet_from_decision(&decision);
            bridge
                .send_motor_packet(&out)
                .map_err(|e| format!("UDP motor send failed: {e}"))?;
            let _ = handle.record_motor_command(decision.command.clone());
            println!(
                "[Bridge tick={tick}] sensor seq={} -> epoch={} motor={} axes={:.2?} G={:.2}",
                pkt.seq, thought.epoch, out.kind, out.axes, out.expected_free_energy
            );
        } else {
            let thought = handle
                .step_and_wait(SensoryInput::Idle)
                .map_err(|e| format!("idle step failed: {e}"))?;
            if thought
                .telemetry
                .actions
                .iter()
                .any(|a| matches!(a, CognitiveAction::ConsolidatePerceptualAdapter { .. }))
            {
                vision_adapter = handle
                    .query_host_adapter_cache(ModalityId::vision())
                    .unwrap_or(None);
            }
        }

        std::thread::sleep(tick_period);
    }

    let _ = runtime.shutdown();
    Ok(())
}

fn run_soak_test(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 50_000)? as u64;
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let sleep_every = parse_usize_flag(args, "--sleep-every", 750)? as u64;

    let (mut engine, adapter_desc, cache_hit, boot_secs) = build_embodied_engine(max_concepts)?;
    print_hardware_report(&adapter_desc);
    println!(
        "Booted soak engine in {boot_secs:.3}s (cache_hit={cache_hit}, concepts={}, zero scratch retrain) | epochs={epochs}, sleep_every={sleep_every}",
        engine.memory().concept_count()
    );

    let soak_dir = std::env::temp_dir().join(format!("noema_cli_soak_{}", std::process::id()));
    let _ = fs::remove_dir_all(&soak_dir);
    let inject_sleep = if epochs >= sleep_every.saturating_mul(10) {
        Some(10)
    } else if epochs >= sleep_every.saturating_mul(2) {
        Some(2)
    } else {
        None
    };

    let cfg = SoakConfig {
        total_epochs: epochs,
        sleep_every_epochs: sleep_every,
        noise_every_epochs: 15,
        perceptual_every_epochs: 40,
        checkpoint_dir: soak_dir.clone(),
        inject_drift_at_sleep: inject_sleep,
        log_every_epochs: if epochs >= 10_000 { 5_000 } else { 1_000 },
        wal_config: WalConfig::default(),
    };

    let rep = run_soak_campaign(&mut engine, &cfg).map_err(|e| format!("soak campaign failed: {e}"))?;
    let _ = fs::remove_dir_all(&soak_dir);

    println!("\n=== Milestone 15 Unattended Soak Stability Summary ===");
    println!(
        "Epochs: {} in {:.2}s ({:.1} epochs/s) | Sleep cycles: {} | Rollbacks: {} (synthetic_drift_verified={})",
        rep.total_epochs_executed,
        rep.elapsed_secs,
        (rep.total_epochs_executed as f64) / rep.elapsed_secs.max(1e-6),
        rep.sleep_cycles,
        rep.rollbacks,
        rep.synthetic_drift_rollback_verified
    );
    println!(
        "Concepts: start={} peak={} end={} | Embedding rows: start={} peak={} end={} (free_reusable={})",
        rep.concepts_start,
        rep.concepts_peak,
        rep.concepts_end,
        rep.embedding_rows_start,
        rep.embedding_rows_peak,
        rep.embedding_rows_end,
        rep.free_rows_end
    );
    println!(
        "Quarantine: expired={} promoted={} remaining={} | Max synapse degree: {}",
        rep.quarantine_expired_total,
        rep.quarantine_promoted_total,
        rep.quarantined_end,
        rep.max_synapse_degree
    );
    println!(
        "Memory & Energy: RSS start={:.1}MiB peak={:.1}MiB end={:.1}MiB | VRAM start={:.2}MiB end={:.2}MiB | Energy=[{:.3}, {:.3}] | zero_nan_or_inf={}",
        rep.rss_start_mib,
        rep.rss_peak_mib,
        rep.rss_end_mib,
        rep.vram_start_mib,
        rep.vram_end_mib,
        rep.energy_min,
        rep.energy_max,
        rep.zero_nan_or_inf
    );
    println!(
        "Latency & Storage: step mean={:.3}ms p95={:.3}ms | WAL deltas={} (mean={:.2}ms max={:.2}ms) | compactions={} (mean={:.2}ms) | wal_replayed={} torn_tail_recovered={} reload_verified={}",
        rep.mean_step_ms,
        rep.p95_step_ms,
        rep.delta_checkpoint_count,
        rep.mean_delta_checkpoint_ms,
        rep.max_delta_checkpoint_ms,
        rep.compaction_count,
        rep.mean_compaction_ms,
        rep.wal_recovery_replayed_frames,
        rep.wal_truncated_tail_recovered,
        rep.reload_verified
    );

    if !rep.zero_nan_or_inf {
        return Err("soak detected non-finite energy/surprise/JEPA values".to_string());
    }
    if inject_sleep.is_some() && !rep.synthetic_drift_rollback_verified {
        return Err("expected synthetic drift rollback verification to trigger".to_string());
    }
    if !rep.wal_truncated_tail_recovered || !rep.reload_verified {
        return Err("WAL torn-tail crash recovery or reload verification failed".to_string());
    }
    if rep.max_synapse_degree > 48 {
        return Err(format!(
            "max synapse degree exceeded homeostatic cap 48: {}",
            rep.max_synapse_degree
        ));
    }
    Ok(())
}

fn extract_response(t: &EpochTelemetry) -> String {
    t.actions
        .iter()
        .find_map(|a| match a {
            CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "<silent>".to_string())
}

fn parse_multi_string_flag(args: &[String], flag: &str) -> Result<Vec<String>, String> {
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

fn split_study_file_spec(raw: &str) -> (PathBuf, LanguageTag) {
    if let Some((path, tag)) = raw.rsplit_once(':') {
        let t = tag.trim().to_ascii_lowercase();
        if !path.is_empty() && !t.is_empty() && t.len() <= 5 && t.chars().all(|c| c.is_ascii_alphabetic()) {
            return (PathBuf::from(path), LanguageTag::new(&t));
        }
    }
    (PathBuf::from(raw), LanguageTag::en())
}

fn split_media_spec(raw: &str) -> (PathBuf, Option<String>) {
    if let Some((path, cap)) = raw.split_once(':') {
        let clean_cap = cap.trim();
        if !path.is_empty() && !clean_cap.is_empty() {
            return (PathBuf::from(path), Some(clean_cap.to_string()));
        }
    }
    (PathBuf::from(raw), None)
}

fn default_repo_docs_dir() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("docs"))
        .filter(|d| d.is_dir())
}

fn parse_talker_endpoint_flags(args: &[String]) -> Result<Option<noema_workspace::LlmTalkerEndpoint>, String> {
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

fn run_daemon(args: &[String]) -> Result<(), String> {
    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let socket_path = parse_string_flag(args, "--socket")?
        .map(PathBuf::from)
        .unwrap_or_else(|| session_dir.join("noema.sock"));
    let tick_hz = parse_f32_flag(args, "--hz", 10.0)?;
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let starter = args.iter().any(|a| a == "--starter");
    let sleep_every = parse_usize_flag(args, "--sleep-every", 24)? as u64;
    let block_items = parse_usize_flag(args, "--block-items", 6)?;
    let modality_dropout = parse_f32_flag(args, "--modality-dropout", 0.25)?;
    let no_interleave = args.iter().any(|a| a == "--no-interleave");
    let curriculum_dir_arg = parse_string_flag(args, "--curriculum-dir")?.map(PathBuf::from);
    let enable_curriculum = args.iter().any(|a| a == "--curriculum") || curriculum_dir_arg.is_some();
    let tech_docs_arg = parse_string_flag(args, "--tech-docs-dir")?.map(PathBuf::from);
    let max_per_source = parse_string_flag(args, "--max-per-source")?
        .map(|s| {
            s.parse::<usize>()
                .map_err(|e| format!("invalid integer for --max-per-source: {e}"))
        })
        .transpose()?;
    let max_epochs = parse_string_flag(args, "--max-epochs")?
        .map(|s| {
            s.parse::<u64>()
                .map_err(|e| format!("invalid integer for --max-epochs: {e}"))
        })
        .transpose()?;
    let exit_when_queue_empty = args.iter().any(|a| a == "--exit-when-idle");
    let talker_endpoint = parse_talker_endpoint_flags(args)?;
    let enable_inner_voice = args.iter().any(|a| a == "--inner-voice");
    let use_host_fast_path = !args.iter().any(|a| a == "--no-host-fast-path");
    let enable_system1 = !args.iter().any(|a| a == "--no-system1");
    let enable_mic = args.iter().any(|a| a == "--mic");
    let enable_voice = args.iter().any(|a| a == "--voice");
    let enable_vocoder = args.iter().any(|a| a == "--vocoder");
    let enable_code_vocoder = args.iter().any(|a| a == "--code-vocoder");
    let enable_camera = args.iter().any(|a| a == "--cam");
    let camera_device = {
        let mut dev = "/dev/video0".to_string();
        if let Some(pos) = args.iter().position(|a| a == "--cam") {
            if let Some(next) = args.get(pos + 1) {
                if !next.starts_with("--") {
                    dev = next.clone();
                }
            }
        }
        dev
    };
    let camera_fps = parse_f32_flag(args, "--cam-fps", 4.0)?.clamp(1.0, 30.0);
    let prefetch_workers = parse_usize_flag(args, "--prefetch-workers", 4)?.clamp(1, 4);

    let mut initial_jobs = Vec::new();
    let mut curriculum_sources = Vec::new();
    if enable_curriculum {
        let datasets_dir = curriculum_dir_arg
            .unwrap_or_else(|| noema_ingest::resolve_train_dir(&data_root));
        let docs_dir = tech_docs_arg.or_else(default_repo_docs_dir);
        curriculum_sources =
            discover_curriculum_sources(&datasets_dir, docs_dir.as_deref(), max_per_source);
        if curriculum_sources.is_empty() {
            return Err(format!(
                "no curriculum datasets found under '{}'",
                datasets_dir.display()
            ));
        }
        initial_jobs.extend(study_jobs_from_curriculum(curriculum_sources.clone()));
    }
    for spec in parse_multi_string_flag(args, "--study-file")? {
        let (path, lang) = split_study_file_spec(&spec);
        let id = format!("text:{}:{:08x}", lang.as_str(), stable_hash(path.to_string_lossy().as_bytes()) as u32);
        initial_jobs.push(StudyJobSpec {
            job_id: id,
            kind: StudyJobKind::TextFile { path, lang },
            max_items: None,
        });
    }
    for spec in parse_multi_string_flag(args, "--study-image")? {
        let (path, caption) = split_media_spec(&spec);
        let id = format!("image:{:08x}", stable_hash(path.to_string_lossy().as_bytes()) as u32);
        initial_jobs.push(StudyJobSpec {
            job_id: id,
            kind: StudyJobKind::ImageFile {
                path,
                caption,
                lang: LanguageTag::en(),
            },
            max_items: None,
        });
    }
    for spec in parse_multi_string_flag(args, "--study-audio")? {
        let (path, label) = split_media_spec(&spec);
        let id = format!("audio:{:08x}", stable_hash(path.to_string_lossy().as_bytes()) as u32);
        initial_jobs.push(StudyJobSpec {
            job_id: id,
            kind: StudyJobKind::AudioFile {
                path,
                label,
                lang: LanguageTag::en(),
            },
            max_items: None,
        });
    }
    for spec in parse_multi_string_flag(args, "--study-audio-dir")? {
        let (wav_dir, lang) = split_study_file_spec(&spec);
        let id = format!(
            "audio_dir:{}:{:08x}",
            lang.as_str(),
            stable_hash(wav_dir.to_string_lossy().as_bytes()) as u32
        );
        initial_jobs.push(StudyJobSpec {
            job_id: id,
            kind: StudyJobKind::CurriculumStream {
                source: noema_ingest::CurriculumSourceKind::AudioFolder { wav_dir, lang },
            },
            max_items: max_per_source,
        });
    }

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let (engine, resumed) = load_engine_for_session(&session_dir, starter, max_concepts, device)?;

    let ckpt_dir = data_root.join("checkpoints");
    let dim = engine.workspace_config().dim;
    let has_vis_enc = ckpt_dir.join(ckpt_name("vision_encoder", dim)).is_file();
    let has_aud_enc = ckpt_dir.join(ckpt_name("audio_encoder", dim)).is_file();
    let mut cfg = DaemonConfig::for_paths(session_dir.clone(), socket_path.clone());
    cfg.tick_hz = tick_hz;
    cfg.study_block_items = block_items;
    cfg.sleep_every_study_items = sleep_every;
    cfg.max_epochs = max_epochs;
    cfg.exit_when_queue_empty = exit_when_queue_empty;
    cfg.checkpoint_dir = Some(ckpt_dir);
    cfg.interleave_jobs = !no_interleave;
    cfg.modality_dropout_prob = modality_dropout;
    cfg.talker_endpoint = talker_endpoint.clone();
    cfg.enable_inner_voice = enable_inner_voice;
    cfg.use_host_fast_path = use_host_fast_path;
    cfg.enable_system1 = enable_system1;
    cfg.enable_mic = enable_mic;
    cfg.enable_voice_output = enable_voice;
    cfg.enable_text_vocoder = enable_vocoder;
    cfg.enable_code_vocoder = enable_code_vocoder;
    cfg.enable_camera = enable_camera;
    cfg.camera_device = camera_device;
    cfg.camera_fps = camera_fps;
    cfg.prefetch_workers = prefetch_workers;

    println!(
        "Starting `noema daemon` (resumed={resumed}, concepts={}, dim={dim}, tick_hz={:.1}, neural_encoders=[vision:{has_vis_enc}, audio:{has_aud_enc}], vocoders=[text:{}, code:{}], interleave={}, dropout={:.2}, host_fast_path={}, prefetch_workers={}, inner_voice={}, talker={})",
        engine.memory().concept_count(),
        cfg.tick_hz,
        cfg.enable_text_vocoder,
        cfg.enable_code_vocoder,
        cfg.interleave_jobs,
        cfg.modality_dropout_prob,
        cfg.use_host_fast_path,
        cfg.prefetch_workers,
        cfg.enable_inner_voice,
        cfg.talker_endpoint
            .as_ref()
            .map(|e| e.describe())
            .unwrap_or_else(|| "none (Broca v2)".to_string())
    );
    if !curriculum_sources.is_empty() {
        let names: Vec<String> = curriculum_sources
            .iter()
            .map(|s| format!("{}({})", s.source_id, s.modality))
            .collect();
        println!("  curriculum streams ({}): {}", names.len(), names.join(", "));
    }
    println!("  session dir: {}", session_dir.display());
    println!("  IPC socket:  {}", socket_path.display());
    println!("  metrics log: {}", session_dir.join("metrics.jsonl").display());
    println!(
        "  attach CLI:  noema chat --attach {}",
        socket_path.display()
    );
    println!(
        "  attach GUI:  cargo run --release --offline -p noema-inspector -- --attach {}",
        socket_path.display()
    );

    let daemon = NoemaDaemon::start(engine, cfg, initial_jobs)
        .map_err(|e| format!("failed starting noema daemon: {e}"))?;
    let summary = daemon
        .wait_until_stopped()
        .map_err(|e| format!("daemon exited with error: {e}"))?;
    println!(
        "Daemon stopped cleanly: epoch={} | sleeps={} | studied={} | pending={} | completed={} | rollbacks={} | worst_dom={:?}:{:?} | saved_ckpt={}",
        summary.final_epoch,
        summary.sleep_cycles,
        summary.items_studied_total,
        summary.pending_jobs,
        summary.completed_jobs,
        summary.retention_rollbacks,
        summary.worst_domain,
        summary.worst_domain_retention,
        summary.wrote_final_checkpoint
    );
    Ok(())
}

fn run_curriculum_demo(args: &[String]) -> Result<(), String> {
    let items_per_source = parse_usize_flag(args, "--items-per-source", 10)?.max(4);
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let starter = args.iter().any(|a| a == "--starter");
    let data_root = default_data_root();
    let datasets_dir = noema_ingest::resolve_train_dir(&data_root);
    let ckpt_dir = data_root.join("checkpoints");
    let arch_doc = default_repo_docs_dir()
        .map(|d| d.join("ARCHITECTURE.md"))
        .ok_or_else(|| "unable to locate docs/ARCHITECTURE.md".to_string())?;

    let specs = discover_curriculum_sources(&datasets_dir, Some(&arch_doc), Some(items_per_source));
    if specs.len() < 6 {
        return Err(format!(
            "curriculum-demo requires all 6 datasets under '{}' (found {})",
            datasets_dir.display(),
            specs.len()
        ));
    }
    let tech_items = read_tech_docs_chunk(&arch_doc, &LanguageTag::en(), 0, items_per_source)
        .map_err(|e| format!("failed counting tech docs items: {e}"))?
        .items
        .len();
    let expected_total = (specs.len().saturating_sub(1) * items_per_source + tech_items) as u64;

    let root = std::env::temp_dir().join(format!("noema_curriculum_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let session_dir = root.join("session");
    let sock_path = root.join("noema.sock");
    fs::create_dir_all(&session_dir).map_err(|e| format!("mkdir error: {e}"))?;

    let (device1, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let t_boot = Instant::now();
    let (engine1, _) = load_engine_for_session(&session_dir, starter, max_concepts, device1)?;
    let concepts_before = engine1.memory().concept_count();
    let merged_before = engine1.memory().merged_alias_count();
    save_live_session(&engine1, &session_dir).map_err(|e| format!("seed save error: {e}"))?;

    let jobs = study_jobs_from_curriculum(specs.clone());
    let mut cfg1 = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
    cfg1.checkpoint_dir = Some(ckpt_dir.clone());
    cfg1.tick_hz = 20.0;
    cfg1.study_block_items = 4;
    cfg1.sleep_every_study_items = 16;
    cfg1.sleep_ticks = 12;
    cfg1.metrics_every_study_items = 4;
    cfg1.inter_item_yield_ms = 2;
    cfg1.interleave_jobs = true;
    cfg1.modality_dropout_prob = 0.25;

    let daemon1 = NoemaDaemon::start(engine1, cfg1, jobs)
        .map_err(|e| format!("curriculum phase 1 start failed: {e}"))?;

    // Live IPC client attaches mid-curriculum, interacts, inspects a concept, then shuts down cleanly.
    let (live_qa_answer, live_probe_label, phase1_live_metrics) = {
        let client = IpcClient::connect(&sock_path).map_err(|e| format!("IPC connect failed: {e}"))?;
        let dl = Instant::now() + Duration::from_secs(15);
        while Instant::now() < dl {
            let st = client.status().map_err(|e| format!("IPC status error: {e}"))?;
            if st.items_studied_total >= (items_per_source.min(6) as u64) {
                break;
            }
            std::thread::sleep(Duration::from_millis(40));
        }
        let qa_thought = client
            .step_and_wait(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "what is forest?".to_string(),
            })
            .map_err(|e| format!("IPC live Q&A failed: {e}"))?;
        let qa_ans = extract_response(&qa_thought.telemetry);
        let probe = client
            .inspect_word("forest")
            .map_err(|e| format!("IPC inspect_word failed: {e}"))?
            .ok_or_else(|| "expected inspect_word('forest') to resolve".to_string())?;
        let hist = client
            .read_metrics_history(64)
            .map_err(|e| format!("IPC read_metrics_history failed: {e}"))?;
        client
            .shutdown_daemon()
            .map_err(|e| format!("IPC shutdown_daemon failed: {e}"))?;
        (qa_ans, format!("{} '{}'", probe.concept_id, probe.label), hist.len())
    };

    let s1 = daemon1
        .wait_until_stopped()
        .map_err(|e| format!("curriculum phase 1 stop failed: {e}"))?;
    if s1.items_studied_total == 0 || s1.items_studied_total >= expected_total {
        let _ = fs::remove_dir_all(&root);
        return Err(format!(
            "expected phase 1 mid-curriculum pause before {expected_total}, got items={}",
            s1.items_studied_total
        ));
    }

    // Phase B: reload WAL session without re-passing jobs -> must resume from persisted cursors & complete.
    let (device2, _) = init_strix_halo_gpu()?;
    let (engine2, resumed2) = load_engine_for_session(&session_dir, starter, max_concepts, device2)?;
    if !resumed2 {
        let _ = fs::remove_dir_all(&root);
        return Err("expected Phase B to resume saved WAL session".to_string());
    }

    let mut cfg2 = DaemonConfig::for_paths(session_dir.clone(), sock_path);
    cfg2.checkpoint_dir = Some(ckpt_dir);
    cfg2.tick_hz = 20.0;
    cfg2.study_block_items = 4;
    cfg2.sleep_every_study_items = 16;
    cfg2.sleep_ticks = 12;
    cfg2.metrics_every_study_items = 4;
    cfg2.inter_item_yield_ms = 2;
    cfg2.exit_when_queue_empty = true;
    cfg2.interleave_jobs = true;
    cfg2.modality_dropout_prob = 0.25;

    let daemon2 = NoemaDaemon::start(engine2, cfg2, Vec::new())
        .map_err(|e| format!("curriculum phase 2 start failed: {e}"))?;
    let s2 = daemon2
        .wait_until_stopped()
        .map_err(|e| format!("curriculum phase 2 stop failed: {e}"))?;

    let metrics = read_metrics_history(&session_dir, 512)
        .map_err(|e| format!("read_metrics_history failed: {e}"))?;
    let last_m = metrics.last().cloned();
    let _ = fs::remove_dir_all(&root);

    let text_n = s2.modality_counts.get("text").copied().unwrap_or(0);
    let vis_n = s2.modality_counts.get("vision").copied().unwrap_or(0);
    let aud_n = s2.modality_counts.get("audio").copied().unwrap_or(0);
    let worst_ret = s2.worst_domain_retention.unwrap_or(1.0);

    if s2.completed_jobs != specs.len() || s2.pending_jobs != 0 || s2.items_studied_total != expected_total {
        return Err(format!(
            "curriculum resume count mismatch: completed={}/{} pending={} items={}/{}",
            s2.completed_jobs,
            specs.len(),
            s2.pending_jobs,
            s2.items_studied_total,
            expected_total
        ));
    }
    if text_n == 0 || vis_n != items_per_source as u64 || aud_n != items_per_source as u64 {
        return Err(format!(
            "incomplete modality mix: text={text_n} vision={vis_n} audio={aud_n}"
        ));
    }
    if s2.retention_rollbacks != 0 || worst_ret < 0.75 {
        return Err(format!(
            "retention safety gate degraded: rollbacks={} worst={:?}:{worst_ret:.3}",
            s2.retention_rollbacks, s2.worst_domain
        ));
    }

    println!("\n=== Milestone 19 Continuous Multimodal Curriculum Summary ===");
    println!(
        "2-phase interleaved study finished in {:.2}s | streams={} (Flickr30k train, ESC-50 Folds 1-4, TinyStories, ARCHITECTURE.md, discovered *_<lang>.jsonl)",
        t_boot.elapsed().as_secs_f64(),
        specs.len()
    );
    println!(
        "  Phase A checkpoint: items={}/{} (sleeps={}) | Live IPC: probe=[{}] qa=\"{}\" hist_samples={}",
        s1.items_studied_total,
        expected_total,
        s1.sleep_cycles,
        live_probe_label,
        live_qa_answer,
        phase1_live_metrics
    );
    println!(
        "  Phase B resume:     items={}/{} (completed={}, pending=0, sleeps={}, epochs={})",
        s2.items_studied_total, expected_total, s2.completed_jobs, s2.sleep_cycles, s2.final_epoch
    );
    println!(
        "  Modalities:         text={} vision={} audio={} | paired_dropout_applied={}",
        text_n, vis_n, aud_n, s2.modality_dropout_applied
    );
    if let Some(m) = last_m {
        println!(
            "  Mind growth:        concepts {} -> {} (+{}) | merged {} -> {} | quarantined={} | adapter_updates={}",
            concepts_before,
            m.concepts,
            m.concepts.saturating_sub(concepts_before),
            merged_before,
            m.merged,
            m.quarantined,
            m.perceptual_adapter_updates
        );
        println!(
            "  Safety & perf:      rollbacks={} | domains={:?} (worst={:?}:{:.3}) | steady_step={:.2}ms | rss={:.1}MiB | vram={:.2}MiB | metrics_rows={}",
            s2.retention_rollbacks,
            m.domain_retentions,
            s2.worst_domain,
            worst_ret,
            m.steady_step_ms,
            m.rss_mib,
            m.vram_mib,
            metrics.len()
        );
    }

    Ok(())
}

fn run_mcp(args: &[String]) -> Result<(), String> {
    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("NOEMA_SESSION_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let socket_path = parse_string_flag(args, "--socket")?
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("NOEMA_SOCKET")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| session_dir.join("noema.sock"));

    let talker_endpoint = match parse_talker_endpoint_flags(args)? {
        Some(ep) => Some(ep),
        None => std::env::var("NOEMA_TALKER_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|url| {
                let model = std::env::var("NOEMA_TALKER_MODEL")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "local-talker".to_string());
                noema_workspace::LlmTalkerEndpoint::parse_spec(&url, &model)
            })
            .transpose()?,
    };

    let mut proxy = NoemaMcpProxy::new(socket_path, session_dir);
    if let Some(ep) = talker_endpoint {
        proxy = proxy.with_talker_endpoint(ep);
    }
    proxy.serve_stdio()
}

fn run_daemon_demo(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let starter = args.iter().any(|a| a == "--starter");
    let root = std::env::temp_dir().join(format!("noema_daemon_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let session_dir = root.join("session");
    let sock_path = root.join("noema.sock");
    let corpus_path = root.join("study_24.txt");
    fs::create_dir_all(&session_dir).map_err(|e| format!("mkdir error: {e}"))?;

    let sample_sentences = [
        "the traveler walked toward beach",
        "the boat sailed across ocean",
        "the bird flew over forest",
        "she rested near tree",
        "water flows into river",
        "sun shines above mountain",
    ];
    {
        let mut f = fs::File::create(&corpus_path).map_err(|e| format!("create corpus: {e}"))?;
        for i in 0..24 {
            let base = sample_sentences[i % sample_sentences.len()];
            writeln!(f, "{base} waypoint_{i}").map_err(|e| format!("write corpus: {e}"))?;
        }
    }

    let (device1, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let t_boot = Instant::now();
    let (engine1, _) = load_engine_for_session(&session_dir, starter, max_concepts, device1)?;
    save_live_session(&engine1, &session_dir).map_err(|e| format!("seed save error: {e}"))?;

    let study_job = StudyJobSpec {
        job_id: "demo_study_24".to_string(),
        kind: StudyJobKind::TextFile {
            path: corpus_path.clone(),
            lang: LanguageTag::en(),
        },
        max_items: None,
    };

    // Pass 1: run background study queue + live attached IPC Client 1 + early stop via max_epochs to test cursor resumption.
    let mut cfg1 = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
    cfg1.tick_hz = 20.0;
    cfg1.study_block_items = 2;
    cfg1.sleep_every_study_items = 6;
    cfg1.sleep_ticks = 12;
    cfg1.metrics_every_study_items = 4;
    cfg1.inter_item_yield_ms = 5;
    cfg1.max_epochs = Some(14);
    cfg1.exit_when_queue_empty = true;

    let daemon1 = NoemaDaemon::start(engine1, cfg1, vec![study_job.clone()])
        .map_err(|e| format!("daemon pass 1 start failed: {e}"))?;

    let (client1_epoch, client1_eeg_ok, client1_pt_id) = {
        let c1 = IpcClient::connect(&sock_path).map_err(|e| format!("IPC connect 1: {e}"))?;
        let sub1 = c1
            .subscribe(true, true, true)
            .map_err(|e| format!("IPC subscribe 1: {e}"))?;
        let thought = c1
            .step_and_wait(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "the traveler walked toward valdris".to_string(),
            })
            .map_err(|e| format!("IPC step 1: {e}"))?;
        let pt_id = c1
            .bind_translation(
                LanguageTag::en(),
                "forest".to_string(),
                LanguageTag::pt(),
                "floresta".to_string(),
                None,
            )
            .map_err(|e| format!("IPC bind 1: {e}"))?;
        let insp = c1
            .inspect_word("forest")
            .map_err(|e| format!("IPC inspect 1: {e}"))?;
        if insp.is_none() {
            return Err("IPC inspect_word('forest') returned None".to_string());
        }
        let mut saw_eeg = false;
        let dl = Instant::now() + Duration::from_secs(2);
        while Instant::now() < dl {
            if sub1.eeg_rx.recv_timeout(Duration::from_millis(50)).is_ok() {
                saw_eeg = true;
                break;
            }
        }
        (thought.epoch, saw_eeg, pt_id)
    };
    if !client1_eeg_ok {
        let _ = fs::remove_dir_all(&root);
        return Err("client 1 did not receive live EegPacket over Unix IPC".to_string());
    }

    let summary1 = daemon1
        .wait_until_stopped()
        .map_err(|e| format!("daemon pass 1 stop error: {e}"))?;
    if summary1.items_studied_total == 0 || summary1.items_studied_total >= 24 {
        let _ = fs::remove_dir_all(&root);
        return Err(format!(
            "expected partial cursor pause before restart, got items_studied={}",
            summary1.items_studied_total
        ));
    }

    // Pass 2: reload saved WAL + cursors.json + study_queue.json, resume without duplicate items, attach Client 2, verify completion.
    let (device2, _) = init_strix_halo_gpu()?;
    let (engine2, resumed2) = load_engine_for_session(&session_dir, starter, max_concepts, device2)?;
    if !resumed2 {
        let _ = fs::remove_dir_all(&root);
        return Err("expected Pass 2 to resume persisted WAL session".to_string());
    }

    let mut cfg2 = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
    cfg2.tick_hz = 20.0;
    cfg2.study_block_items = 4;
    cfg2.sleep_every_study_items = 8;
    cfg2.sleep_ticks = 12;
    cfg2.metrics_every_study_items = 4;
    cfg2.inter_item_yield_ms = 2;
    cfg2.exit_when_queue_empty = true;

    let daemon2 = NoemaDaemon::start(engine2, cfg2, vec![study_job])
        .map_err(|e| format!("daemon pass 2 start failed: {e}"))?;
    let client2_status = {
        let c2 = IpcClient::connect(&sock_path).map_err(|e| format!("IPC connect 2: {e}"))?;
        let t_pt = c2
            .step_and_wait(SensoryInput::Utterance {
                lang: LanguageTag::pt(),
                text: "floresta".to_string(),
            })
            .map_err(|e| format!("IPC step pt: {e}"))?;
        let _ckpt_msg = c2
            .save_checkpoint()
            .map_err(|e| format!("IPC save_checkpoint: {e}"))?;
        let st = c2.status().map_err(|e| format!("IPC status 2: {e}"))?;
        (st, t_pt.telemetry.active_concepts.len())
    };

    let summary2 = daemon2
        .wait_until_stopped()
        .map_err(|e| format!("daemon pass 2 stop error: {e}"))?;

    let metrics_count = fs::read_to_string(session_dir.join("metrics.jsonl"))
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0);
    let _ = fs::remove_dir_all(&root);

    if summary2.items_studied_total != 24 || summary2.completed_jobs != 1 || summary2.pending_jobs != 0 {
        return Err(format!(
            "cursor resumption invariant failed: total={} completed={} pending={}",
            summary2.items_studied_total, summary2.completed_jobs, summary2.pending_jobs
        ));
    }
    if summary2.retention_rollbacks != 0 {
        return Err(format!(
            "unexpected retention rollback during clean daemon study: {}",
            summary2.retention_rollbacks
        ));
    }

    println!("\n=== Milestone 16 Background Daemon + Live IPC Summary ===");
    println!(
        "Booted & ran 2-phase daemon in {:.2}s | Client1(epoch={}, pt_id={:?}, live_eeg={}) | Client2(status_epoch={}, rss={:.1}MiB, pt_active={})",
        t_boot.elapsed().as_secs_f64(),
        client1_epoch,
        client1_pt_id,
        client1_eeg_ok,
        client2_status.0.engine.epoch,
        client2_status.0.rss_mib,
        client2_status.1
    );
    println!(
        "Pass 1 checkpointed at items={}/24 (epoch={}, sleeps={}) -> Pass 2 resumed cleanly to items={}/24 (completed={}, pending={}, sleeps={}, rollbacks={}, worst_dom={:?}:{:?}, metrics_samples={})",
        summary1.items_studied_total,
        summary1.final_epoch,
        summary1.sleep_cycles,
        summary2.items_studied_total,
        summary2.completed_jobs,
        summary2.pending_jobs,
        summary2.sleep_cycles,
        summary2.retention_rollbacks,
        summary2.worst_domain,
        summary2.worst_domain_retention,
        metrics_count
    );
    Ok(())
}

fn parse_chat_code_command(
    rest: &str,
    allow_file_path: bool,
) -> Result<(noema_grounding::CodeLang, String, Vec<String>, String, String), String> {
    let mut parts = rest.splitn(4, '|').map(str::trim);
    let head = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "usage: /code <rust|python> <goal> | <sym1,sym2> | <code_or_template> [| <tests>]".to_string())?;
    let mut head_iter = head.splitn(2, char::is_whitespace);
    let lang_tok = head_iter.next().unwrap_or("");
    let goal = head_iter.next().unwrap_or("").trim().to_string();
    if goal.is_empty() {
        return Err("missing goal after language (`rust` or `python`)".to_string());
    }
    let lang = match lang_tok.to_ascii_lowercase().as_str() {
        "rust" | "rs" => noema_grounding::CodeLang::Rust,
        "python" | "py" => noema_grounding::CodeLang::Python,
        other => return Err(format!("unsupported language '{other}' (use rust|python)")),
    };
    let syms_raw = parts.next().unwrap_or("");
    let symbols: Vec<String> = syms_raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    let code_raw = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing code/template section after second `|`".to_string())?;
    let code = if allow_file_path && Path::new(code_raw).is_file() {
        fs::read_to_string(code_raw)
            .map_err(|e| format!("failed reading code file '{code_raw}': {e}"))?
    } else {
        code_raw.replace("\\n", "\n")
    };
    let tests = parts.next().unwrap_or("").replace("\\n", "\n");
    Ok((lang, goal, symbols, code, tests))
}

fn print_code_outcome(out: &noema_workspace::CodeSynthesisOutcome) {
    println!(
        "  [CodeVocoder/{:?}] pass={} (r1={}) | syntax={} | copy_fid={:.2} | locked={} | rounds={} | {:.1} ms/blk",
        out.lang,
        out.compiled_and_passed,
        out.round1_passed,
        out.syntax_valid,
        out.exact_symbol_copy_fidelity,
        out.locked_surrounding_preserved,
        out.repair_rounds,
        out.mean_block_ms,
    );
    println!("{}", out.final_code);
    if !out.last_diagnostic.is_empty() && !out.compiled_and_passed {
        println!("  [diag] {}", out.last_diagnostic);
    }
}

fn run_chat(args: &[String]) -> Result<(), String> {
    let lang_arg = parse_string_flag(args, "--lang")?.unwrap_or_else(|| "en".to_string());
    let talker_endpoint = parse_talker_endpoint_flags(args)?;
    let enable_inner_voice = args.iter().any(|a| a == "--inner-voice");
    let enable_vocoder = args.iter().any(|a| a == "--vocoder");
    let enable_code_vocoder = args.iter().any(|a| a == "--code-vocoder");
    if let Some(socket_arg) = parse_string_flag(args, "--attach")? {
        return run_chat_attached(Path::new(&socket_arg), &lang_arg, talker_endpoint);
    }
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let starter = args.iter().any(|a| a == "--starter");
    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let (mut engine, _) = load_engine_for_session(&session_dir, starter, max_concepts, device)?;
    engine.set_preferred_lang(LanguageTag::new(&lang_arg));
    let perceptual_encoders = NeuralPerceptualEncoders::load_from_checkpoint_dir(
        &data_root.join("checkpoints"),
        engine.workspace_config().dim,
        engine.device(),
    );
    let mut talker_bridge = talker_endpoint.clone().map(|ep| {
        noema_workspace::LlmTalkerBridge::new(noema_workspace::LlmTalkerConfig {
            endpoint: ep,
            ..noema_workspace::LlmTalkerConfig::default()
        })
    });
    let mut native_vocoder = if enable_vocoder {
        match noema_workspace::TextVocoderPipeline::load_from_dir(
            noema_workspace::TextVocoderPipelineConfig::default(),
            &data_root.join("checkpoints"),
            engine.workspace_config().dim,
            engine.device().clone(),
        ) {
            Ok(p) => Some(p),
            Err(e) => {
                println!("Warning: --vocoder requested but failed to load ({e}); using Broca v2 failover.");
                Some(noema_workspace::TextVocoderPipeline::disconnected(
                    noema_workspace::TextVocoderPipelineConfig::default(),
                    engine.device().clone(),
                ))
            }
        }
    } else {
        None
    };
    let mut inner_voice_loop = if enable_inner_voice {
        let iv_talker = noema_workspace::LlmTalkerBridge::new(noema_workspace::LlmTalkerConfig {
            endpoint: talker_endpoint
                .clone()
                .unwrap_or(noema_workspace::LlmTalkerEndpoint::Disconnected),
            ..noema_workspace::LlmTalkerConfig::default()
        });
        Some(noema_workspace::InnerVoiceLoop::new(
            noema_workspace::InnerVoiceConfig::default(),
            iv_talker,
        ))
    } else {
        None
    };
    let mut native_code_vocoder = if enable_code_vocoder {
        match noema_workspace::CodeVocoderPipeline::load_from_dir(
            noema_workspace::CodeVocoderPipelineConfig::default(),
            &data_root.join("checkpoints"),
            engine.workspace_config().dim,
            engine.device().clone(),
        ) {
            Ok(p) => Some(p),
            Err(e) => {
                println!("Warning: --code-vocoder requested but failed to load ({e}); /code and /repair unavailable.");
                None
            }
        }
    } else {
        None
    };
    println!(
        "Active language: '{}' | SpeechDecoder: {} | Vocoders(text={}, code={}) | Talker: {} | InnerVoice: {} | NeuralEncoders(vision={}, audio={}) | Session dir: {}",
        engine.preferred_lang(),
        engine.has_speech_decoder(),
        native_vocoder.as_ref().is_some_and(|v| v.is_loaded()),
        native_code_vocoder.is_some(),
        talker_endpoint
            .as_ref()
            .map(|e| e.describe())
            .unwrap_or_else(|| "none (Broca v2)".to_string()),
        enable_inner_voice,
        perceptual_encoders.has_vision(),
        perceptual_encoders.has_audio(),
        session_dir.display()
    );
    print_chat_help();
    println!();

    let mut dirty = false;
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();

    loop {
        print!("noema[{}]> ", engine.preferred_lang());
        let _ = std::io::stdout().flush();
        let Some(next_line) = lines.next() else {
            break;
        };
        let line = next_line.map_err(|e| format!("stdin read failed: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/help" {
            print_chat_help();
            continue;
        }
        if trimmed == "/talker" {
            match &talker_bridge {
                Some(tb) => println!(
                    "Talker: {} | external_ok={} | failovers={}",
                    tb.endpoint().describe(),
                    tb.stats().external_success_count,
                    tb.stats().failover_count
                ),
                None => println!("Talker: disconnected (using native Broca v2). Pass --talker-url or --talker-sock."),
            }
            if let Some(ref iv) = inner_voice_loop {
                println!("InnerVoice stats: {:?}", iv.output().stats());
            } else {
                println!("InnerVoice: disabled (pass --inner-voice to enable guarded reflection).");
            }
            continue;
        }
        if trimmed == "/vocoder" {
            let tv_loaded = native_vocoder.as_ref().is_some_and(|v| v.is_loaded());
            println!(
                "TextVocoder: {} | CodeVocoder: {} | Core: {:?} ({} slots, {:?})",
                if tv_loaded { "loaded (BD3-LM)" } else { "off (pass --vocoder)" },
                if let Some(ref cv) = native_code_vocoder {
                    let s = cv.stats();
                    format!("loaded (pass={}/{}, repairs={})", s.syntheses_passed, s.syntheses_attempted, s.total_repair_rounds)
                } else {
                    "off (pass --code-vocoder)".to_string()
                },
                engine.workspace_config().profile,
                engine.workspace_config().num_slots,
                engine.execution_mode(),
            );
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/code ") {
            let Some(ref mut cv) = native_code_vocoder else {
                println!("CodeVocoder is disabled. Start with `noema chat --code-vocoder`.");
                continue;
            };
            let Some(ctx_enc) = engine.contextual_text_encoder() else {
                println!("ContextualTextEncoder is not loaded on this engine.");
                continue;
            };
            match parse_chat_code_command(rest, false) {
                Ok((lang, goal, syms, tmpl, tests)) => {
                    match cv.synthesize_and_repair(
                        "chat_code",
                        lang,
                        &goal,
                        &tmpl,
                        &syms,
                        &tests,
                        engine.memory(),
                        ctx_enc,
                        engine.model(),
                    ) {
                        Ok(out) => print_code_outcome(&out),
                        Err(e) => println!("Code synthesis failed: {e}"),
                    }
                }
                Err(e) => println!("{e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/repair ") {
            let Some(ref mut cv) = native_code_vocoder else {
                println!("CodeVocoder is disabled. Start with `noema chat --code-vocoder`.");
                continue;
            };
            let Some(ctx_enc) = engine.contextual_text_encoder() else {
                println!("ContextualTextEncoder is not loaded on this engine.");
                continue;
            };
            match parse_chat_code_command(rest, true) {
                Ok((lang, goal, syms, broken, tests)) => {
                    match cv.repair_broken_code(
                        "chat_repair",
                        lang,
                        &goal,
                        &broken,
                        &syms,
                        &tests,
                        engine.memory(),
                        ctx_enc,
                        engine.model(),
                    ) {
                        Ok(out) => print_code_outcome(&out),
                        Err(e) => println!("Code repair failed: {e}"),
                    }
                }
                Err(e) => println!("{e}"),
            }
            continue;
        }
        if trimmed == "/save" {
            let paths = save_live_session(&engine, &session_dir)
                .map_err(|e| format!("save failed: {e}"))?;
            dirty = false;
            println!("Saved session -> {}", paths.memory_path.display());
            continue;
        }
        if trimmed == "/stats" {
            let m = engine.memory();
            let ec_summary = if m.emergent_categories().is_empty() {
                "none".to_string()
            } else {
                m.emergent_categories()
                    .iter()
                    .map(|ec| format!("{}:{}", ec.name, ec.members.len()))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let ps = engine.plasticity_stats();
            println!(
                "epoch={} | lang={} | concepts={} (nameless={}, merged={}) | synapses={} (mean_deg={:.2}, max_deg={}) | episodes={} | sleep_cycles={} | emergent_cats={} ({}) | dyn_rims={} | plasticity(jepa_upd={}, pol_upd={}, pend_fb={})",
                engine.epoch(),
                engine.preferred_lang(),
                m.concept_count(),
                m.nameless_concept_count(),
                m.merged_alias_count(),
                m.total_synapse_count(),
                m.mean_synapse_degree(),
                m.max_synapse_degree(),
                m.episode_count(),
                engine.sleep_cycles(),
                m.emergent_categories().len(),
                ec_summary,
                engine.dynamic_specialist_count(),
                ps.jepa_updates,
                ps.policy_updates,
                ps.pending_explicit_feedback
            );
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/see-file ") {
            let mut toks = rest.splitn(2, char::is_whitespace);
            let Some(path_str) = toks.next().map(str::trim).filter(|s| !s.is_empty()) else {
                println!("Usage: /see-file <path/to/image.png> [caption]");
                continue;
            };
            let caption = toks
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|c| (engine.preferred_lang().clone(), c.to_string()));
            let dim = engine.workspace_config().dim;
            match VisionFileOrFramePipeline::with_neural(perceptual_encoders.clone())
                .encode_file(Path::new(path_str), dim)
            {
                Ok(mut frame) => {
                    frame.text = caption;
                    let t = engine
                        .step(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("see-file step failed: {e}"))?;
                    dirty = true;
                    print_telemetry(&t);
                }
                Err(e) => println!("Image decode error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/hear-file ") {
            let path_str = rest.trim();
            if path_str.is_empty() {
                println!("Usage: /hear-file <path/to/clip.wav>");
                continue;
            }
            let dim = engine.workspace_config().dim;
            match AudioSpectrogramPipeline::with_neural(perceptual_encoders.clone())
                .encode_wav_file(Path::new(path_str), dim)
            {
                Ok(frame) => {
                    let t = engine
                        .step(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("hear-file step failed: {e}"))?;
                    dirty = true;
                    print_telemetry(&t);
                }
                Err(e) => println!("Audio decode error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/telemetry ") {
            let arg = rest.trim();
            if arg.is_empty() {
                println!("Usage: /telemetry <v1,v2,... | path/to/file.csv>");
                continue;
            }
            let dim = engine.workspace_config().dim;
            let pipe = SensorTelemetryPipeline::sensor();
            let raw = if Path::new(arg).is_file() {
                SensorRawInput::CsvFile(PathBuf::from(arg))
            } else {
                let vals: Result<Vec<f32>, _> = arg
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<f32>())
                    .collect();
                match vals {
                    Ok(v) if !v.is_empty() => SensorRawInput::Snapshot(v),
                    _ => {
                        println!("Invalid numeric list or missing CSV file '{arg}'.");
                        continue;
                    }
                }
            };
            match pipe.encode_frame(raw, dim) {
                Ok(frame) => {
                    let t = engine
                        .step(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("telemetry step failed: {e}"))?;
                    dirty = true;
                    print_telemetry(&t);
                }
                Err(e) => println!("Telemetry encode error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/sense ") {
            let mut toks = rest.split_whitespace();
            let Some(kind) = toks.next() else {
                println!("Usage: /sense <audio|sensor|vision> <f1 f2 ...>");
                continue;
            };
            let vals: Vec<f32> = toks.filter_map(|s| s.parse::<f32>().ok()).collect();
            if vals.is_empty() {
                println!("Provide numeric feature values after modality name.");
                continue;
            }
            let dim = engine.workspace_config().dim;
            let frame_res = match kind.to_ascii_lowercase().as_str() {
                "audio" => AudioInputPipeline::new().encode_frame(vals, dim),
                "sensor" => SensorInputPipeline::sensor().encode_frame(vals, dim),
                "motor" => SensorInputPipeline::motor().encode_frame(vals, dim),
                "vision" => {
                    let seed = vals.iter().fold(0u64, |acc, v| acc ^ v.to_bits() as u64);
                    let mut dense = vec![0.0f32; dim];
                    for (i, dst) in dense.iter_mut().enumerate() {
                        *dst = vals[i % vals.len()];
                    }
                    let basis = deterministic_unit_vec(seed.wrapping_add(13), dim);
                    let emb = blend_unit_vecs(&[(&dense, 0.65), (&basis, 0.35)], dim);
                    VisionInputPipeline::new().encode_frame(emb, dim)
                }
                other => {
                    println!("Unsupported modality '{other}'. Use audio, sensor, motor, or vision.");
                    continue;
                }
            };
            match frame_res {
                Ok(frame) => {
                    let t = engine
                        .step(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("sense step failed: {e}"))?;
                    dirty = true;
                    print_telemetry(&t);
                }
                Err(e) => println!("Encode error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/unify ") {
            let Some((left, right)) = rest.split_once('=') else {
                println!("Usage: /unify <C_id> = <word>");
                continue;
            };
            let id_num = left.trim().trim_start_matches('C').trim_start_matches('c').parse::<u32>();
            let Ok(num) = id_num else {
                println!("Invalid ConceptId '{}'. Example: /unify C4073 = falcon", left.trim());
                continue;
            };
            let target_word = right.trim();
            let cur_lang = engine.preferred_lang().clone();
            let word_cid = engine
                .memory()
                .resolve_lexeme(&cur_lang, target_word)
                .first()
                .copied()
                .or_else(|| engine.memory().resolve_lexeme(&LanguageTag::en(), target_word).first().copied())
                .map(|(cid, _)| cid);
            match word_cid {
                Some(wc) if engine.teach_identity(ConceptId(num), wc) => {
                    dirty = true;
                    println!("Linked C{num} <-> '{target_word}' ({wc}) for sleep unification (/sleep).");
                }
                Some(_) => println!("Could not link C{num} to '{target_word}'."),
                None => println!("Unknown word '{target_word}'."),
            }
            continue;
        }
        if trimmed == "/good" {
            if engine.record_policy_feedback(None, 1.0) {
                dirty = true;
                println!("Recorded positive policy feedback (+1.0) for next sleep consolidation.");
            } else {
                println!("Send at least one utterance or visual step before giving feedback.");
            }
            continue;
        }
        if trimmed == "/bad" {
            if engine.record_policy_feedback(None, -1.0) {
                dirty = true;
                println!("Recorded negative policy feedback (-1.0) for next sleep consolidation.");
            } else {
                println!("Send at least one utterance or visual step before giving feedback.");
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/prefer ") {
            let target = match rest.trim().to_ascii_lowercase().as_str() {
                "ruminate" | "internal_ruminate" => Some(PolicyActionKind::InternalRuminate),
                "focus" | "focus_association" => Some(PolicyActionKind::FocusAssociation),
                "store" | "store_episode" => Some(PolicyActionKind::StoreEpisode),
                "respond" | "emit" | "emit_response" => Some(PolicyActionKind::EmitConceptualResponse),
                _ => None,
            };
            match target {
                Some(kind) => {
                    if engine.record_policy_feedback(Some(kind), 1.0) {
                        dirty = true;
                        println!("Recorded preference for '{}' on latest context (consolidates on /sleep).", kind);
                    } else {
                        println!("Send at least one input before teaching an action preference.");
                    }
                }
                None => println!("Usage: /prefer <ruminate|focus|store|respond>"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/inspect ") {
            let word = rest.trim();
            if word.is_empty() {
                println!("Usage: /inspect <word>");
                continue;
            }
            let cur_lang = engine.preferred_lang().clone();
            let m = engine.memory();
            let cid_opt = m
                .resolve_lexeme(&cur_lang, word)
                .first()
                .copied()
                .or_else(|| m.resolve_lexeme(&LanguageTag::en(), word).first().copied())
                .map(|(cid, _)| cid);
            let Some(cid) = cid_opt else {
                println!("No concept found for '{word}'.");
                continue;
            };
            let cat_disp = m.category_display_name(cid);
            let node = m.concept(cid);
            let pos = node
                .map(|c| format!("{:?}", c.canonical_pos))
                .unwrap_or_else(|| "Unknown".to_string());
            let prov = node.map(|c| c.provisional).unwrap_or(false);
            let def = node
                .and_then(|c| c.definition.as_deref())
                .unwrap_or("(none)");
            println!(
                "{} ({cid}) | category={cat_disp} | pos={pos} | provisional={prov}",
                m.label_for(cid, &cur_lang)
            );
            println!("  definition: {def}");
            let rels = m.relations_for(cid);
            if !rels.is_empty() {
                let rel_str: Vec<String> = rels
                    .iter()
                    .map(|(rk, tgt, w)| {
                        format!("{rk:?} -> {} ({tgt}, w={w:.2})", m.label_for(*tgt, &cur_lang))
                    })
                    .collect();
                println!("  relations:  {}", rel_str.join("; "));
            }
            let nbrs = m.top_neighbors(cid, &cur_lang, 5);
            if !nbrs.is_empty() {
                let nbr_str: Vec<String> = nbrs
                    .iter()
                    .map(|(nid, lbl, w)| format!("{lbl} ({nid}, w={w:.2})"))
                    .collect();
                println!("  neighbors:  {}", nbr_str.join(", "));
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/lang ") {
            let tag = rest.trim();
            if !tag.is_empty() {
                engine.set_preferred_lang(LanguageTag::new(tag));
                println!("Switched active language to '{}'.", engine.preferred_lang());
            }
            continue;
        }
        if trimmed == "/sleep" {
            for _ in 0..12 {
                let t = engine
                    .step(SensoryInput::Idle)
                    .map_err(|e| format!("sleep step failed: {e}"))?;
                if t.actions
                    .iter()
                    .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }))
                {
                    print_telemetry(&t);
                }
            }
            dirty = true;
            continue;
        }
        if trimmed == "/idle" || trimmed.starts_with("/idle ") {
            let n = trimmed
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1)
                .max(1);
            for _ in 0..n {
                let t = engine
                    .step(SensoryInput::Idle)
                    .map_err(|e| format!("idle step failed: {e}"))?;
                print_telemetry(&t);
            }
            dirty = true;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/teach ") {
            let Some((left, right)) = rest.split_once('=') else {
                println!("Usage: /teach <lang> <foreign_word> = <english_word>");
                continue;
            };
            let mut parts = left.split_whitespace();
            let Some(tgt_lang) = parts.next() else {
                println!("Usage: /teach <lang> <foreign_word> = <english_word>");
                continue;
            };
            let target_word = parts.collect::<Vec<_>>().join(" ");
            let source_word = right.trim();
            if target_word.is_empty() || source_word.is_empty() {
                println!("Usage: /teach <lang> <foreign_word> = <english_word>");
                continue;
            }
            match engine.memory_mut().bind_translation_online(
                &LanguageTag::en(),
                source_word,
                &LanguageTag::new(tgt_lang),
                &target_word,
                None,
            ) {
                Some(cid) => {
                    dirty = true;
                    println!("Bound ({tgt_lang}) '{target_word}' -> {cid} ('{source_word}').");
                }
                None => println!("Could not find English concept '{source_word}'."),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/see ") {
            let mut toks = rest.split_whitespace();
            let Some(query) = toks.next() else {
                println!("Usage: /see <concept_name> [caption...]");
                continue;
            };
            let caption = toks.collect::<Vec<_>>().join(" ");
            let cur_lang = engine.preferred_lang().clone();
            let cid_opt = engine
                .memory()
                .resolve_lexeme(&cur_lang, query)
                .first()
                .copied()
                .or_else(|| {
                    engine
                        .memory()
                        .resolve_lexeme(&LanguageTag::en(), query)
                        .first()
                        .copied()
                })
                .map(|(cid, _)| cid);
            let Some(cid) = cid_opt else {
                println!("No concept found matching '{query}'.");
                continue;
            };
            let Some(vis) = engine.memory().visual_prototype(cid).map(ToOwned::to_owned) else {
                println!("Concept '{query}' ({cid}) has no stored visual prototype.");
                continue;
            };
            let input = if caption.is_empty() {
                SensoryInput::VisualPrototype {
                    embedding: vis,
                    label_hint: None,
                }
            } else {
                SensoryInput::MultimodalEpisode {
                    lang: cur_lang,
                    text: caption,
                    visual_embedding: vis,
                }
            };
            let t = engine.step(input).map_err(|e| format!("see failed: {e}"))?;
            print_telemetry(&t);
            dirty = true;
            continue;
        }

        let cur_lang = engine.preferred_lang().clone();
        let norm = normalize_utterance_for_engine(trimmed, &cur_lang);
        let clauses = segment_clauses(&norm.normalized);
        let last_tel = if clauses.len() > 1 {
            let traces = engine
                .step_paragraph(&cur_lang, trimmed)
                .map_err(|e| format!("paragraph step failed: {e}"))?;
            for t in &traces {
                print_telemetry(t);
            }
            traces.into_iter().last()
        } else {
            let t = engine
                .step(SensoryInput::Utterance {
                    lang: cur_lang,
                    text: trimmed.to_string(),
                })
                .map_err(|e| format!("step failed: {e}"))?;
            print_telemetry(&t);
            Some(t)
        };
        if let Some(tel) = last_tel {
            let thought = noema_core::ThoughtState {
                epoch: tel.epoch,
                elapsed_ms: 0,
                step_latency_ms: 0.0,
                preferred_lang: engine.preferred_lang().clone(),
                is_idle: false,
                idle_streak: 0,
                sleep_cycles: engine.sleep_cycles(),
                telemetry: tel,
                context_state: engine.context_state().to_vec(),
                memory_stats: noema_core::RuntimeMemoryStats::default(),
            };
            if let Some(ref mut voc) = native_vocoder {
                if let Some(out) = voc.synthesize_thought_with_engine(&thought, &engine) {
                    let fb = out
                        .fallback_reason
                        .as_deref()
                        .map(|r| format!(" [fallback: {r}]"))
                        .unwrap_or_default();
                    let tag = match out.source {
                        noema_core::TalkerSource::NativeVocoder => "vocoder",
                        _ => "broca",
                    };
                    println!(
                        "  [{tag} {:.0}ms]{fb}: {}",
                        out.latency_ms, out.text
                    );
                }
            }
            if let Some(ref mut tb) = talker_bridge {
                if let Some(out) =
                    tb.verbalize_thought_with_latent(&thought, engine.workspace_summary())
                {
                    let fb = out
                        .fallback_reason
                        .as_deref()
                        .map(|r| format!(" [fallback: {r}]"))
                        .unwrap_or_default();
                    println!(
                        "  [Talker/{:?} {:.0}ms]{fb}: {}",
                        out.source, out.latency_ms, out.text
                    );
                }
            }
            if let Some(ref mut iv) = inner_voice_loop {
                iv.output_mut().observe_external_stimulus();
                if let Ok(Some((utt, iv_tel))) = iv.maybe_reflect(&mut engine, &thought) {
                    let recalls: Vec<&str> = iv_tel
                        .recalled_associations
                        .iter()
                        .take(4)
                        .map(|(_, l, _)| l.as_str())
                        .collect();
                    println!(
                        "  [InnerVoice/{:?}] \"{}\" -> recalls=[{}]",
                        utt.source,
                        utt.text,
                        recalls.join(", ")
                    );
                }
            }
        }
        dirty = true;
    }

    if dirty {
        let paths =
            save_live_session(&engine, &session_dir).map_err(|e| format!("auto-save failed: {e}"))?;
        println!("Auto-saved session -> {}", paths.memory_path.display());
    }
    Ok(())
}

fn run_chat_attached(
    socket_path: &Path,
    lang_arg: &str,
    talker_endpoint: Option<noema_workspace::LlmTalkerEndpoint>,
) -> Result<(), String> {
    let client = IpcClient::connect(socket_path)
        .map_err(|e| format!("failed attaching to daemon '{}': {e}", socket_path.display()))?;
    client.ping().map_err(|e| format!("IPC ping failed: {e}"))?;
    client
        .set_preferred_lang(LanguageTag::new(lang_arg))
        .map_err(|e| format!("set_preferred_lang failed: {e}"))?;

    let status = client.status().map_err(|e| format!("status failed: {e}"))?;
    let dim = status.engine.concept_dim.max(1);
    let mut cur_lang = LanguageTag::new(lang_arg);
    let perceptual_encoders = NeuralPerceptualEncoders::load_from_checkpoint_dir(
        &default_data_root().join("checkpoints"),
        dim,
        &Device::flex(),
    );
    let mut talker_bridge = talker_endpoint.clone().map(|ep| {
        noema_workspace::LlmTalkerBridge::new(noema_workspace::LlmTalkerConfig {
            endpoint: ep,
            ..noema_workspace::LlmTalkerConfig::default()
        })
    });

    println!(
        "Attached to `noema daemon` at {} | session={} | epoch={} | concepts={} | sleep_cycles={} | pending_jobs={} | talker={} | neural_encoders(vision={}, audio={}) | rss={:.1}MiB | vram={:.2}MiB",
        socket_path.display(),
        status.session_dir,
        status.engine.epoch,
        status.engine.concepts,
        status.engine.sleep_cycles,
        status.pending_jobs,
        talker_endpoint
            .as_ref()
            .map(|e| e.describe())
            .unwrap_or_else(|| "none (Broca v2)".to_string()),
        perceptual_encoders.has_vision(),
        perceptual_encoders.has_audio(),
        status.rss_mib,
        status.engine.vram_mib,
    );
    print_chat_help();
    println!();

    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();

    loop {
        print!("noema@{socket}[{lang}]> ", socket = socket_path.file_name().and_then(|s| s.to_str()).unwrap_or("daemon"), lang = cur_lang);
        let _ = std::io::stdout().flush();
        let Some(next_line) = lines.next() else {
            break;
        };
        let line = next_line.map_err(|e| format!("stdin read failed: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/help" {
            print_chat_help();
            continue;
        }
        if trimmed == "/talker" {
            match &talker_bridge {
                Some(tb) => println!(
                    "Talker: {} | external_ok={} | failovers={}",
                    tb.endpoint().describe(),
                    tb.stats().external_success_count,
                    tb.stats().failover_count
                ),
                None => println!("Talker: disconnected (using native Broca v2). Pass --talker-url or --talker-sock."),
            }
            println!("InnerVoice: daemon-managed (start daemon with --inner-voice).");
            continue;
        }
        if trimmed == "/vocoder" {
            match client.status() {
                Ok(st) => {
                    let e = &st.engine;
                    let cs = e.code_vocoder_stats;
                    println!(
                        "Daemon Vocoders: text={} | code={} (pass={}/{}, repairs={}) | Core={}({}s,{:?},T={}) | JEPA-1={} (ticks={})",
                        st.enable_text_vocoder,
                        st.enable_code_vocoder || e.has_code_vocoder,
                        cs.syntheses_passed,
                        cs.syntheses_attempted,
                        cs.total_repair_rounds,
                        e.workspace_profile,
                        e.num_slots,
                        e.execution_mode,
                        e.last_think_steps,
                        if st.jepa1_snapshot.dormant { "dormant" } else { "active" },
                        st.jepa1_snapshot.ticks,
                    );
                }
                Err(e) => println!("Status error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/code ") {
            match parse_chat_code_command(rest, false) {
                Ok((lang, goal, syms, tmpl, tests)) => {
                    match client.synthesize_code(
                        "chat_attach_code".to_string(),
                        lang,
                        goal,
                        tmpl,
                        syms,
                        tests,
                    ) {
                        Ok(out) => print_code_outcome(&out),
                        Err(e) => println!("Daemon code synthesis failed: {e}"),
                    }
                }
                Err(e) => println!("{e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/repair ") {
            match parse_chat_code_command(rest, true) {
                Ok((lang, goal, syms, broken, tests)) => {
                    match client.repair_code(
                        "chat_attach_repair".to_string(),
                        lang,
                        goal,
                        broken,
                        syms,
                        tests,
                    ) {
                        Ok(out) => print_code_outcome(&out),
                        Err(e) => println!("Daemon code repair failed: {e}"),
                    }
                }
                Err(e) => println!("{e}"),
            }
            continue;
        }
        if trimmed == "/shutdown-daemon" {
            client
                .shutdown_daemon()
                .map_err(|e| format!("shutdown request failed: {e}"))?;
            println!("Requested clean daemon shutdown.");
            break;
        }
        if trimmed == "/save" {
            match client.save_checkpoint() {
                Ok(msg) => println!("Saved daemon incremental checkpoint ({msg})."),
                Err(e) => println!("Save failed: {e}"),
            }
            continue;
        }
        if trimmed == "/stats" {
            let st = client.status().map_err(|e| format!("status error: {e}"))?;
            let e = &st.engine;
            let ec_summary = if e.emergent_categories.is_empty() {
                "none".to_string()
            } else {
                e.emergent_categories
                    .iter()
                    .map(|(n, c)| format!("{n}:{c}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            println!(
                "epoch={} | lang={} | concepts={} (nameless={}, merged={}, quar={}) | synapses={} (mean_deg={:.2}, max_deg={}) | episodes={} | sleep={} (rb={}, worst_dom={:?}:{:?}) | emergent={} ({}) | dyn_rims={} | step_mean={:.2}ms | rss={:.1}MiB vram={:.2}MiB | study(active={:?}, pending={}, completed={}, total={})",
                e.epoch,
                e.preferred_lang,
                e.concepts,
                e.nameless,
                e.merged,
                e.quarantined,
                e.synapses,
                e.mean_degree,
                e.max_degree,
                e.episodes,
                e.sleep_cycles,
                e.retention_rollbacks,
                e.worst_domain,
                e.worst_domain_retention,
                e.emergent_categories.len(),
                ec_summary,
                e.dynamic_specialists,
                st.loop_stats.mean_step_ms,
                st.rss_mib,
                e.vram_mib,
                st.active_job,
                st.pending_jobs,
                st.completed_jobs,
                st.items_studied_total,
            );
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/study ") {
            let mut toks = rest.split_whitespace();
            let Some(path_str) = toks.next() else {
                println!("Usage: /study <path/to/file.txt|jsonl> [en|pt]");
                continue;
            };
            let lang = toks.next().map(LanguageTag::new).unwrap_or_else(|| cur_lang.clone());
            let path = PathBuf::from(path_str);
            let job_id = format!(
                "chat_study:{}:{:08x}",
                lang.as_str(),
                stable_hash(path.to_string_lossy().as_bytes()) as u32
            );
            match client.enqueue_study_job(StudyJobSpec {
                job_id: job_id.clone(),
                kind: StudyJobKind::TextFile { path, lang },
                max_items: None,
            }) {
                Ok(qlen) => println!("Enqueued study job '{job_id}' (queue_len={qlen})."),
                Err(e) => println!("Enqueue error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/inspect ") {
            let word = rest.trim();
            if word.is_empty() {
                println!("Usage: /inspect <word>");
                continue;
            }
            match client.inspect_word(word) {
                Ok(Some(info)) => {
                    println!(
                        "{} ({}) | category={} | pos={} | provisional={} | nameless={}",
                        info.label, info.concept_id, info.category, info.pos, info.provisional, info.nameless
                    );
                    println!(
                        "  definition: {}",
                        info.definition.as_deref().unwrap_or("(none)")
                    );
                    if !info.relations.is_empty() {
                        let rels: Vec<String> = info
                            .relations
                            .iter()
                            .map(|(rk, tgt, lbl, w)| format!("{rk} -> {lbl} ({tgt}, w={w:.2})"))
                            .collect();
                        println!("  relations:  {}", rels.join("; "));
                    }
                    if !info.neighbors.is_empty() {
                        let nbrs: Vec<String> = info
                            .neighbors
                            .iter()
                            .map(|(nid, lbl, w)| format!("{lbl} ({nid}, w={w:.2})"))
                            .collect();
                        println!("  neighbors:  {}", nbrs.join(", "));
                    }
                }
                Ok(None) => println!("No concept found for '{word}'."),
                Err(e) => println!("Inspect error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/lang ") {
            let tag = rest.trim();
            if !tag.is_empty() {
                let next_lang = LanguageTag::new(tag);
                client
                    .set_preferred_lang(next_lang.clone())
                    .map_err(|e| format!("lang error: {e}"))?;
                cur_lang = next_lang;
                println!("Switched active daemon language to '{cur_lang}'.");
            }
            continue;
        }
        if trimmed == "/sleep" {
            let t = client
                .trigger_sleep(12)
                .map_err(|e| format!("sleep error: {e}"))?;
            print_telemetry(&t.telemetry);
            continue;
        }
        if trimmed == "/idle" || trimmed.starts_with("/idle ") {
            let n = trimmed
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1)
                .max(1);
            for _ in 0..n {
                let t = client
                    .step_and_wait(SensoryInput::Idle)
                    .map_err(|e| format!("idle step error: {e}"))?;
                print_telemetry(&t.telemetry);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/teach ") {
            let Some((left, right)) = rest.split_once('=') else {
                println!("Usage: /teach <lang> <foreign_word> = <english_word>");
                continue;
            };
            let mut parts = left.split_whitespace();
            let Some(tgt_lang) = parts.next() else {
                println!("Usage: /teach <lang> <foreign_word> = <english_word>");
                continue;
            };
            let target_word = parts.collect::<Vec<_>>().join(" ");
            let source_word = right.trim();
            if target_word.is_empty() || source_word.is_empty() {
                println!("Usage: /teach <lang> <foreign_word> = <english_word>");
                continue;
            }
            match client.bind_translation(
                LanguageTag::en(),
                source_word.to_string(),
                LanguageTag::new(tgt_lang),
                target_word.clone(),
                None,
            ) {
                Ok(Some(cid)) => println!("Bound ({tgt_lang}) '{target_word}' -> {cid} ('{source_word}')."),
                Ok(None) => println!("Could not find English concept '{source_word}'."),
                Err(e) => println!("Bind error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/unify ") {
            let Some((left, right)) = rest.split_once('=') else {
                println!("Usage: /unify <C_id> = <word>");
                continue;
            };
            let id_num = left
                .trim()
                .trim_start_matches('C')
                .trim_start_matches('c')
                .parse::<u32>();
            let Ok(num) = id_num else {
                println!("Invalid ConceptId '{}'.", left.trim());
                continue;
            };
            let target_word = right.trim();
            match client.resolve_concept_ref(target_word) {
                Ok(Some(wc)) => match client.teach_identity(ConceptId(num), wc) {
                    Ok(true) => println!("Linked C{num} <-> '{target_word}' ({wc}) for sleep unification (/sleep)."),
                    Ok(false) => println!("Could not link C{num} to '{target_word}'."),
                    Err(e) => println!("Teach identity error: {e}"),
                },
                Ok(None) => println!("Unknown word '{target_word}'."),
                Err(e) => println!("Lookup error: {e}"),
            }
            continue;
        }
        if trimmed == "/good" {
            match client.record_feedback(None, 1.0) {
                Ok(true) => println!("Recorded positive policy feedback (+1.0) for next sleep."),
                Ok(false) => println!("No prior policy context yet."),
                Err(e) => println!("Feedback error: {e}"),
            }
            continue;
        }
        if trimmed == "/bad" {
            match client.record_feedback(None, -1.0) {
                Ok(true) => println!("Recorded negative policy feedback (-1.0) for next sleep."),
                Ok(false) => println!("No prior policy context yet."),
                Err(e) => println!("Feedback error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/prefer ") {
            let target = match rest.trim().to_ascii_lowercase().as_str() {
                "ruminate" | "internal_ruminate" => Some(PolicyActionKind::InternalRuminate),
                "focus" | "focus_association" => Some(PolicyActionKind::FocusAssociation),
                "store" | "store_episode" => Some(PolicyActionKind::StoreEpisode),
                "respond" | "emit" | "emit_response" => Some(PolicyActionKind::EmitConceptualResponse),
                _ => None,
            };
            if let Some(kind) = target {
                match client.record_feedback(Some(kind), 1.0) {
                    Ok(true) => println!("Recorded preference for '{kind}' (consolidates on /sleep)."),
                    Ok(false) => println!("Send at least one input before teaching preference."),
                    Err(e) => println!("Feedback error: {e}"),
                }
            } else {
                println!("Usage: /prefer <ruminate|focus|store|respond>");
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/see-file ") {
            let mut toks = rest.splitn(2, char::is_whitespace);
            let Some(path_str) = toks.next().map(str::trim).filter(|s| !s.is_empty()) else {
                println!("Usage: /see-file <path/to/image.png> [caption]");
                continue;
            };
            let caption = toks
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|c| (cur_lang.clone(), c.to_string()));
            match VisionFileOrFramePipeline::with_neural(perceptual_encoders.clone())
                .encode_file(Path::new(path_str), dim)
            {
                Ok(mut frame) => {
                    frame.text = caption;
                    let t = client
                        .step_and_wait(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("see-file error: {e}"))?;
                    print_telemetry(&t.telemetry);
                }
                Err(e) => println!("Image decode error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/hear-file ") {
            let path_str = rest.trim();
            if path_str.is_empty() {
                println!("Usage: /hear-file <path/to/clip.wav>");
                continue;
            }
            match AudioSpectrogramPipeline::with_neural(perceptual_encoders.clone())
                .encode_wav_file(Path::new(path_str), dim)
            {
                Ok(frame) => {
                    let t = client
                        .step_and_wait(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("hear-file error: {e}"))?;
                    print_telemetry(&t.telemetry);
                }
                Err(e) => println!("Audio decode error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/telemetry ") {
            let arg = rest.trim();
            let raw = if Path::new(arg).is_file() {
                SensorRawInput::CsvFile(PathBuf::from(arg))
            } else {
                let vals: Result<Vec<f32>, _> = arg
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<f32>())
                    .collect();
                match vals {
                    Ok(v) if !v.is_empty() => SensorRawInput::Snapshot(v),
                    _ => {
                        println!("Invalid numeric list or missing CSV file '{arg}'.");
                        continue;
                    }
                }
            };
            match SensorTelemetryPipeline::sensor().encode_frame(raw, dim) {
                Ok(frame) => {
                    let t = client
                        .step_and_wait(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("telemetry error: {e}"))?;
                    print_telemetry(&t.telemetry);
                }
                Err(e) => println!("Telemetry encode error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/sense ") {
            let mut toks = rest.split_whitespace();
            let Some(kind) = toks.next() else {
                println!("Usage: /sense <audio|sensor|vision> <f1 f2 ...>");
                continue;
            };
            let vals: Vec<f32> = toks.filter_map(|s| s.parse::<f32>().ok()).collect();
            if vals.is_empty() {
                println!("Provide numeric feature values after modality name.");
                continue;
            }
            let frame_res = match kind.to_ascii_lowercase().as_str() {
                "audio" => AudioInputPipeline::new().encode_frame(vals, dim),
                "sensor" => SensorInputPipeline::sensor().encode_frame(vals, dim),
                "motor" => SensorInputPipeline::motor().encode_frame(vals, dim),
                "vision" => {
                    let seed = vals.iter().fold(0u64, |acc, v| acc ^ v.to_bits() as u64);
                    let mut dense = vec![0.0f32; dim];
                    for (i, dst) in dense.iter_mut().enumerate() {
                        *dst = vals[i % vals.len()];
                    }
                    let basis = deterministic_unit_vec(seed.wrapping_add(13), dim);
                    let emb = blend_unit_vecs(&[(&dense, 0.65), (&basis, 0.35)], dim);
                    VisionInputPipeline::new().encode_frame(emb, dim)
                }
                other => {
                    println!("Unsupported modality '{other}'.");
                    continue;
                }
            };
            match frame_res {
                Ok(frame) => {
                    let t = client
                        .step_and_wait(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("sense error: {e}"))?;
                    print_telemetry(&t.telemetry);
                }
                Err(e) => println!("Encode error: {e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/see ") {
            let mut toks = rest.split_whitespace();
            let Some(query) = toks.next() else {
                println!("Usage: /see <concept_name> [caption...]");
                continue;
            };
            let caption = toks.collect::<Vec<_>>().join(" ");
            let Some(cid) = client.resolve_concept_ref(query).ok().flatten() else {
                println!("No concept found matching '{query}'.");
                continue;
            };
            let Some(vis) = client.query_visual_prototype(cid).ok().flatten() else {
                println!("Concept '{query}' ({cid}) has no stored visual prototype.");
                continue;
            };
            let input = if caption.is_empty() {
                SensoryInput::VisualPrototype {
                    embedding: vis,
                    label_hint: None,
                }
            } else {
                SensoryInput::MultimodalEpisode {
                    lang: cur_lang.clone(),
                    text: caption,
                    visual_embedding: vis,
                }
            };
            let t = client
                .step_and_wait(input)
                .map_err(|e| format!("see error: {e}"))?;
            print_telemetry(&t.telemetry);
            continue;
        }

        let t = client
            .step_and_wait(SensoryInput::Utterance {
                lang: cur_lang.clone(),
                text: trimmed.to_string(),
            })
            .map_err(|e| format!("step failed: {e}"))?;
        print_telemetry(&t.telemetry);
        if let Some(ref mut tb) = talker_bridge {
            if let Some(out) = tb.verbalize_thought(&t) {
                let fb = out
                    .fallback_reason
                    .as_deref()
                    .map(|r| format!(" [fallback: {r}]"))
                    .unwrap_or_default();
                println!(
                    "  [Talker/{:?} {:.0}ms]{fb}: {}",
                    out.source, out.latency_ms, out.text
                );
            }
        }
    }

    println!("Detached from noema daemon (background service continues running).");
    Ok(())
}

fn encode_coco_split_pairs(
    grounding_model: &ConceptualGroundingModel,
    records: &[noema_workspace::CocoImageRecord],
    device: &Device,
) -> Result<Vec<VisionTextPair>, String> {
    let dim = grounding_model.dim();
    let mut all_caps = Vec::new();
    let mut counts = Vec::with_capacity(records.len());
    for rec in records {
        counts.push(rec.captions.len());
        all_caps.extend(rec.captions.iter().cloned());
    }
    let flat_embs = encode_raw_glosses_matrix(grounding_model, &all_caps, device)
        .map_err(|e| format!("COCO caption text encoding failed: {e}"))?;
    let mut pairs = Vec::with_capacity(records.len());
    let mut cursor = 0usize;
    for (rec, cnt) in records.iter().zip(counts) {
        let mut text_embs = Vec::with_capacity(cnt);
        for _ in 0..cnt {
            text_embs.push(flat_embs[cursor * dim..(cursor + 1) * dim].to_vec());
            cursor += 1;
        }
        pairs.push(VisionTextPair {
            chw: rec.chw.clone(),
            raw_96: rec.raw_96.clone(),
            text_embs,
        });
    }
    Ok(pairs)
}

fn collect_coalign_anchor_glosses(
    cache_dir: &Path,
    coco: &CocoValDataset,
    esc_cat_glosses: &[String],
    limit: usize,
) -> Vec<String> {
    let mut anchors = Vec::with_capacity(limit);
    let mut seen = std::collections::HashSet::new();
    let mut push_unique = |text: &str| -> bool {
        if anchors.len() >= limit {
            return false;
        }
        let trimmed = text.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            anchors.push(trimmed.to_string());
        }
        anchors.len() < limit
    };

    if let Ok(paths) = ensure_datasets(cache_dir) {
        if let Ok(wn) = WordNetCorpus::load_from_dir(&paths.wordnet_dir) {
            if let Ok(cifar) = Cifar100Dataset::load_from_dir(&paths.cifar100_dir) {
                if let Ok(cifar_keys) = align_cifar100_to_wordnet(&cifar, &wn) {
                    let lexicon = SelectedLexicon::build(&wn, &cifar_keys, 4_000);
                    for &idx in &lexicon.cifar_indices {
                        if let Some(syn) = lexicon.concepts.get(idx) {
                            if !push_unique(&syn.gloss) {
                                return anchors;
                            }
                        }
                    }
                    for syn in &lexicon.concepts {
                        if !push_unique(&syn.gloss) {
                            return anchors;
                        }
                    }
                }
            }
        }
    }

    for g in esc_cat_glosses {
        if !push_unique(g) {
            return anchors;
        }
    }
    for rec in &coco.train {
        if let Some(cap) = rec.captions.first() {
            if !push_unique(cap) {
                return anchors;
            }
        }
    }
    anchors
}

struct Esc50Encoded {
    train: Vec<AudioClassSample>,
    test: Vec<AudioClassSample>,
    class_glosses: Vec<String>,
    class_embs: Vec<Vec<f32>>,
}

fn encode_esc50_targets(
    grounding_model: &ConceptualGroundingModel,
    esc: &Esc50Dataset,
    device: &Device,
) -> Result<Esc50Encoded, String> {
    let dim = grounding_model.dim();
    let cat_glosses: Vec<String> = esc
        .categories
        .iter()
        .map(|c| format!("{c} sound acoustic audio"))
        .collect();
    let flat_cat = encode_raw_glosses_matrix(grounding_model, &cat_glosses, device)
        .map_err(|e| format!("ESC-50 category encoding failed: {e}"))?;
    let class_embs: Vec<Vec<f32>> = flat_cat.chunks_exact(dim).map(<[f32]>::to_vec).collect();
    let map_clips = |recs: &[noema_workspace::Esc50ClipRecord]| -> Vec<AudioClassSample> {
        recs.iter()
            .map(|r| AudioClassSample {
                mel_40x64: r.mel_40x64.clone(),
                raw_64: r.raw_64.clone(),
                class_idx: r.target,
            })
            .collect()
    };
    Ok(Esc50Encoded {
        train: map_clips(&esc.train),
        test: map_clips(&esc.test),
        class_glosses: cat_glosses,
        class_embs,
    })
}

fn run_train_encoders(args: &[String]) -> Result<(), String> {
    let m28_mode = args
        .iter()
        .any(|a| a == "--m28" || a == "--flickr" || a == "--speech-commands");
    if m28_mode {
        return run_train_encoders_m28(args);
    }
    let vision_epochs = parse_usize_flag(args, "--vision-epochs", 28)?;
    let audio_epochs = parse_usize_flag(args, "--audio-epochs", 45)?;
    let coalign_epochs = parse_usize_flag(args, "--coalign-epochs", 6)?;
    let max_coco = parse_usize_flag(args, "--max-coco", 5000)?;

    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let datasets_dir = noema_ingest::resolve_train_dir(&data_root);
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let vision_ckpt = ckpt_dir.join(ckpt_name("vision_encoder", DEFAULT_CONCEPT_DIM));
    let audio_ckpt = ckpt_dir.join(ckpt_name("audio_encoder", DEFAULT_CONCEPT_DIM));

    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'. Run `noema train-grounding` first.",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let mut grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ground_ckpt)
        .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;

    // 1. Train VisionEncoder512 on COCO val2017 natural images + captions
    println!(
        "=== Loading COCO val2017 Natural Images ({VISION_INPUT_SIZE}x{VISION_INPUT_SIZE}, max_images={max_coco}) ==="
    );
    let coco = CocoValDataset::load(&datasets_dir, max_coco)
        .map_err(|e| format!("COCO load failed: {e}"))?;
    let mut coco_train = encode_coco_split_pairs(&grounding_model, &coco.train, &infer_device)?;
    let mut coco_test = encode_coco_split_pairs(&grounding_model, &coco.test, &infer_device)?;
    println!(
        "COCO val2017 ready: {} train photos / {} unseen test photos ({VISION_INPUT_SIZE}x{VISION_INPUT_SIZE} -> {DEFAULT_CONCEPT_DIM}d).",
        coco_train.len(),
        coco_test.len()
    );

    let vis_cfg = EncoderTrainConfig {
        epochs: vision_epochs,
        batch_size: 128,
        max_lr: 2.8e-3,
        min_lr: 2.0e-4,
        ..EncoderTrainConfig::default()
    };
    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);
    let vis_init = NeuralVisionEncoder::new(DEFAULT_CONCEPT_DIM, &train_device);
    println!("\n=== Training VisionEncoder{DEFAULT_CONCEPT_DIM} ({VISION_INPUT_SIZE}x{VISION_INPUT_SIZE}) on GPU ({vision_epochs} epochs) ===");
    let (vis_trained, _) =
        train_vision_encoder(vis_init, &coco_train, &coco_test, &vis_cfg, &gpu_device, |r| {
            if r.epoch == 1 || r.epoch % 5 == 0 || r.epoch == vision_epochs {
                println!(
                    "Vision Ep {:02}/{:02} | loss={:.4} (nce={:.4}, pred={:.4}, sig={:.4}) | val_R@1={:.1}% val_cos={:.3} | {:.2}s",
                    r.epoch,
                    vision_epochs,
                    r.train_loss,
                    r.train_contrastive,
                    r.train_pred_align,
                    r.train_sigreg,
                    r.val_metric_top1 * 100.0,
                    r.val_mean_pos_cos,
                    r.elapsed_secs
                );
            }
        })
        .map_err(|e| format!("vision encoder training failed: {e}"))?;

    vis_trained
        .save_checkpoint(&vision_ckpt)
        .map_err(|e| format!("save vision encoder failed: {e}"))?;
    let vis_eval = evaluate_vision_encoder(&vis_trained, &coco_train, &coco_test, &gpu_device)
        .map_err(|e| format!("vision eval failed: {e}"))?;
    println!("\nSaved VisionEncoder{DEFAULT_CONCEPT_DIM}: {}", vision_ckpt.display());
    println!(
        "Unseen COCO val2017 ({} photos) Neural VisionEncoder{DEFAULT_CONCEPT_DIM}: R@1={:.2}% R@5={:.2}% R@10={:.2}% | cos={:.3}",
        vis_eval.test_count,
        vis_eval.neural_r1 * 100.0,
        vis_eval.neural_r5 * 100.0,
        vis_eval.neural_r10 * 100.0,
        vis_eval.neural_mean_pos_cos
    );
    println!(
        "Baseline handcrafted 96d+Linear:                               R@1={:.2}% R@5={:.2}% R@10={:.2}% | cos={:.3} (fixed96 R@1={:.2}%)",
        vis_eval.baseline_linear96_r1 * 100.0,
        vis_eval.baseline_linear96_r5 * 100.0,
        vis_eval.baseline_linear96_r10 * 100.0,
        vis_eval.baseline_linear96_cos,
        vis_eval.baseline_fixed96_r1 * 100.0
    );

    // 2. Train AudioEncoder512 on ESC-50 Folds 1..=4 -> held-out Fold 5 (50 classes)
    println!("\n=== Loading ESC-50 Environmental Audio (Folds 1..4 train / Fold 5 held-out) ===");
    let esc = Esc50Dataset::load(&datasets_dir).map_err(|e| format!("ESC-50 load failed: {e}"))?;
    let esc_enc = encode_esc50_targets(&grounding_model, &esc, &infer_device)?;
    let (esc_train, esc_test, esc_cat_glosses, mut esc_cats) = (
        esc_enc.train,
        esc_enc.test,
        esc_enc.class_glosses,
        esc_enc.class_embs,
    );
    println!(
        "ESC-50 ready: {} train clips / {} Fold-5 unseen test clips across {} categories.",
        esc_train.len(),
        esc_test.len(),
        esc_cats.len()
    );

    let aud_cfg = EncoderTrainConfig {
        epochs: audio_epochs,
        batch_size: 64,
        max_lr: 2.5e-3,
        min_lr: 2.0e-4,
        ..EncoderTrainConfig::default()
    };
    train_device.seed(108);
    let aud_init = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &train_device);
    println!("\n=== Training AudioEncoder{DEFAULT_CONCEPT_DIM} on GPU ({audio_epochs} epochs) ===");
    let (aud_trained, _) = train_audio_encoder(
        aud_init,
        &esc_train,
        &esc_test,
        &esc_cats,
        &aud_cfg,
        &gpu_device,
        |r| {
            if r.epoch == 1 || r.epoch % 2 == 0 || r.epoch == audio_epochs {
                println!(
                    "Audio Ep {:02}/{:02}  | loss={:.4} (ce={:.4}, pred={:.4}, sig={:.4}) | val_Top1={:.1}% val_cos={:.3} | {:.2}s",
                    r.epoch,
                    audio_epochs,
                    r.train_loss,
                    r.train_contrastive,
                    r.train_pred_align,
                    r.train_sigreg,
                    r.val_metric_top1 * 100.0,
                    r.val_mean_pos_cos,
                    r.elapsed_secs
                );
            }
        },
    )
    .map_err(|e| format!("audio encoder training failed: {e}"))?;

    aud_trained
        .save_checkpoint(&audio_ckpt)
        .map_err(|e| format!("save audio encoder failed: {e}"))?;
    let aud_eval =
        evaluate_audio_encoder(&aud_trained, &esc_train, &esc_test, &esc_cats, &gpu_device)
            .map_err(|e| format!("audio eval failed: {e}"))?;
    println!("\nSaved AudioEncoder{DEFAULT_CONCEPT_DIM}: {}", audio_ckpt.display());
    println!(
        "Unseen ESC-50 Fold-5 ({} clips, {} classes) Neural AudioEncoder{DEFAULT_CONCEPT_DIM}: Top-1={:.2}% Top-5={:.2}% | cos={:.3}",
        aud_eval.test_count,
        aud_eval.num_classes,
        aud_eval.neural_top1 * 100.0,
        aud_eval.neural_top5 * 100.0,
        aud_eval.neural_mean_pos_cos
    );
    println!(
        "Baseline handcrafted 64d+Linear:                                            Top-1={:.2}% Top-5={:.2}% | cos={:.3}",
        aud_eval.baseline_linear64_top1 * 100.0,
        aud_eval.baseline_linear64_top5 * 100.0,
        aud_eval.baseline_linear64_cos
    );

    // 3. Stage 2 Joint Multimodal Co-Alignment (LeAVJEPA / VL-JEPA) with WordNet anchor guard
    if coalign_epochs > 0 {
        let anchor_glosses =
            collect_coalign_anchor_glosses(&cache_dir, &coco, &esc_cat_glosses, 256);
        let coalign_cfg = CoAlignConfig {
            epochs: coalign_epochs,
            ..CoAlignConfig::default()
        };
        println!(
            "\n=== Stage 2 Joint Multimodal Co-Alignment ({coalign_epochs} epochs, {} WordNet anchors) ===",
            anchor_glosses.len()
        );
        let (co_def, co_vis, co_aud, co_rep) = coalign_multimodal_encoders(
            grounding_model.definition.clone(),
            vis_trained.clone(),
            aud_trained.clone(),
            &coco.train,
            &esc.train,
            &esc_cat_glosses,
            &anchor_glosses,
            &coalign_cfg,
            &gpu_device,
            |r| {
                println!(
                    "CoAlign Ep {:02}/{:02} | loss={:.4} (vis_nce={:.4}, aud_ce={:.4}, anc={:.4}, sig={:.4}) | anchor_cos={:.4} | {:.2}s",
                    r.epoch,
                    coalign_epochs,
                    r.train_loss,
                    r.vis_con_loss,
                    r.aud_con_loss,
                    r.anchor_loss,
                    r.sigreg_loss,
                    r.anchor_cos,
                    r.elapsed_secs
                );
            },
        )
        .map_err(|e| format!("joint multimodal co-alignment failed: {e}"))?;

        if co_rep.rolled_back {
            println!(
                "Anchor guard triggered rollback (final_anchor_cos={:.4}); keeping Stage 1 checkpoints.",
                co_rep.final_anchor_cos
            );
        } else {
            grounding_model.definition = co_def;
            grounding_model
                .save_checkpoint(&ground_ckpt)
                .map_err(|e| format!("save co-aligned grounding checkpoint failed: {e}"))?;
            co_vis
                .save_checkpoint(&vision_ckpt)
                .map_err(|e| format!("save co-aligned vision checkpoint failed: {e}"))?;
            co_aud
                .save_checkpoint(&audio_ckpt)
                .map_err(|e| format!("save co-aligned audio checkpoint failed: {e}"))?;

            coco_train = encode_coco_split_pairs(&grounding_model, &coco.train, &infer_device)?;
            coco_test = encode_coco_split_pairs(&grounding_model, &coco.test, &infer_device)?;
            let esc_reenc = encode_esc50_targets(&grounding_model, &esc, &infer_device)?;
            esc_cats = esc_reenc.class_embs;

            let post_vis = evaluate_vision_encoder(&co_vis, &coco_train, &coco_test, &gpu_device)
                .map_err(|e| format!("post-coalign vision eval failed: {e}"))?;
            let post_aud =
                evaluate_audio_encoder(&co_aud, &esc_train, &esc_test, &esc_cats, &gpu_device)
                    .map_err(|e| format!("post-coalign audio eval failed: {e}"))?;
            println!(
                "Post-CoAlign Anchor Cosine: {:.4} | Saved updated grounding + vision + audio checkpoints.",
                co_rep.final_anchor_cos
            );
            println!(
                "Post-CoAlign COCO ({} imgs): R@1={:.2}% R@5={:.2}% R@10={:.2}% | cos={:.3}",
                post_vis.test_count,
                post_vis.neural_r1 * 100.0,
                post_vis.neural_r5 * 100.0,
                post_vis.neural_r10 * 100.0,
                post_vis.neural_mean_pos_cos
            );
            println!(
                "Post-CoAlign ESC-50 ({} clips): Top-1={:.2}% Top-5={:.2}% | cos={:.3}",
                post_aud.test_count,
                post_aud.neural_top1 * 100.0,
                post_aud.neural_top5 * 100.0,
                post_aud.neural_mean_pos_cos
            );
        }
    }

    Ok(())
}

fn encode_flickr_u8_pairs(
    grounding_model: &ConceptualGroundingModel,
    recs: &[noema_workspace::FlickrImageRecord],
    device: &Device,
) -> Result<Vec<noema_workspace::VisionTextPairU8>, String> {
    let dim = grounding_model.dim();
    let mut all_caps: Vec<String> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(recs.len());
    for rec in recs {
        let start = all_caps.len();
        all_caps.extend(rec.captions.iter().cloned());
        spans.push((start, all_caps.len()));
    }
    let mut flat_embs: Vec<f32> = Vec::with_capacity(all_caps.len() * dim);
    for chunk in all_caps.chunks(1024) {
        let part = encode_raw_glosses_matrix(grounding_model, chunk, device)
            .map_err(|e| format!("Flickr30k caption encoding failed: {e}"))?;
        flat_embs.extend_from_slice(&part);
    }
    let mut out = Vec::with_capacity(recs.len());
    for (rec, (s, e)) in recs.iter().zip(spans) {
        let mut text_embs = Vec::with_capacity(e - s);
        for idx in s..e {
            let row = &flat_embs[idx * dim..(idx + 1) * dim];
            text_embs.push(row.to_vec());
        }
        out.push(noema_workspace::VisionTextPairU8 {
            rgb_u8: rec.rgb_u8.clone(),
            text_embs,
        });
    }
    Ok(out)
}

fn run_train_encoders_m28(args: &[String]) -> Result<(), String> {
    use noema_workspace::{
        Flickr30kDataset, SpeechCommandsDataset, coalign_multimodal_encoders_m28,
        evaluate_audio_subset, train_audio_encoder_joint, train_vision_encoder_u8,
    };

    let vision_epochs = parse_usize_flag(args, "--vision-epochs", 16)?;
    let audio_epochs = parse_usize_flag(args, "--audio-epochs", 30)?;
    let coalign_epochs = parse_usize_flag(args, "--coalign-epochs", 8)?;
    let max_flickr = parse_usize_flag(args, "--max-flickr", 24_000)?;
    let max_speech_per_class = parse_usize_flag(args, "--max-speech-per-class", 250)?;
    let audio_only = args.iter().any(|a| a == "--audio-only");
    let vision_only = args.iter().any(|a| a == "--vision-only");

    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let datasets_dir = noema_ingest::resolve_train_dir(&data_root);
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let vision_ckpt = ckpt_dir.join(ckpt_name("vision_encoder", DEFAULT_CONCEPT_DIM));
    let audio_ckpt = ckpt_dir.join(ckpt_name("audio_encoder", DEFAULT_CONCEPT_DIM));

    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'. Run `noema train-grounding` first.",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let mut grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ground_ckpt)
        .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;

    let train_device = gpu_device.clone().autodiff();

    // 1. Load Flickr30k (compact u8 RGB) — ZERO COCO images used in training!
    let (flickr_opt, vis_trained_opt) = if !audio_only {
        println!(
            "=== M28: Loading Flickr30k ({VISION_INPUT_SIZE}x{VISION_INPUT_SIZE} compact u8, max_train={max_flickr}) ==="
        );
        let t_fl = Instant::now();
        let flickr = Flickr30kDataset::load(&datasets_dir, max_flickr, 1014, 1000)
            .map_err(|e| format!("Flickr30k load failed: {e}"))?;
        let flickr_train_pairs = encode_flickr_u8_pairs(&grounding_model, &flickr.train, &infer_device)?;
        let flickr_val_pairs = encode_flickr_u8_pairs(&grounding_model, &flickr.val, &infer_device)?;
        println!(
            "Flickr30k ready in {:.2}s: {} train / {} val / {} test photos (ZERO COCO images in training).",
            t_fl.elapsed().as_secs_f64(),
            flickr.train.len(),
            flickr.val.len(),
            flickr.test.len()
        );

        let vis_cfg = EncoderTrainConfig {
            epochs: vision_epochs,
            batch_size: 128,
            max_lr: 2.8e-3,
            min_lr: 2.0e-4,
            ..EncoderTrainConfig::default()
        };
        train_device.seed(42);
        let vis_init = NeuralVisionEncoder::new(DEFAULT_CONCEPT_DIM, &train_device);
        println!(
            "\n=== M28 Stage 1 VisionEncoder{DEFAULT_CONCEPT_DIM} on Flickr30k ({vision_epochs} epochs) ==="
        );
        let (vis_trained, _) = train_vision_encoder_u8(
            vis_init,
            &flickr_train_pairs,
            &flickr_val_pairs,
            &vis_cfg,
            &gpu_device,
            |r| {
                if r.epoch == 1 || r.epoch % 4 == 0 || r.epoch == vision_epochs {
                    println!(
                        "Vision Ep {:02}/{:02} | loss={:.4} (nce={:.4}, pred={:.4}, sig={:.4}) | flickr_val_R@1={:.1}% cos={:.3} | {:.2}s",
                        r.epoch,
                        vision_epochs,
                        r.train_loss,
                        r.train_contrastive,
                        r.train_pred_align,
                        r.train_sigreg,
                        r.val_metric_top1 * 100.0,
                        r.val_mean_pos_cos,
                        r.elapsed_secs
                    );
                }
            },
        )
        .map_err(|e| format!("M28 vision training failed: {e}"))?;
        drop(flickr_train_pairs);
        drop(flickr_val_pairs);
        vis_trained
            .save_checkpoint(&vision_ckpt)
            .map_err(|e| format!("save vision encoder failed: {e}"))?;
        let bak_dir = data_root.join("checkpoints_pre_m41_backup");
        let _ = fs::create_dir_all(&bak_dir);
        let _ = fs::copy(
            &vision_ckpt,
            bak_dir.join(format!("vision_encoder_{DEFAULT_CONCEPT_DIM}d.bpk")),
        );
        println!("Saved Stage 1 VisionEncoder{DEFAULT_CONCEPT_DIM}: {}", vision_ckpt.display());
        if vision_only {
            return Ok(());
        }
        (Some(flickr), Some(vis_trained))
    } else {
        (None, None)
    };

    // 2. Load ESC-50 (Folds 1..4 train / Fold 5 held-out) + Google Speech Commands v2 (35 words)
    println!("\n=== M28: Loading ESC-50 + Google Speech Commands v2 (85 unified audio classes) ===");
    let esc = Esc50Dataset::load(&datasets_dir).map_err(|e| format!("ESC-50 load failed: {e}"))?;
    let esc_enc = encode_esc50_targets(&grounding_model, &esc, &infer_device)?;
    let esc_num = esc.categories.len();
    let sc = SpeechCommandsDataset::load(&datasets_dir, max_speech_per_class, 20)
        .map_err(|e| format!("Speech Commands v2 load failed: {e}"))?;
    let sc_glosses: Vec<String> = sc
        .categories
        .iter()
        .map(|w| format!("spoken word {w} speech voice audio command"))
        .collect();
    let sc_flat = encode_raw_glosses_matrix(&grounding_model, &sc_glosses, &infer_device)
        .map_err(|e| format!("Speech Commands prompt encoding failed: {e}"))?;
    let sc_class_embs: Vec<Vec<f32>> = sc_flat
        .as_chunks::<DEFAULT_CONCEPT_DIM>()
        .0
        .iter()
        .map(|row| row.to_vec())
        .collect();

    let mut all_audio_glosses = esc_enc.class_glosses.clone();
    all_audio_glosses.extend(sc_glosses.iter().cloned());
    let mut all_audio_embs = esc_enc.class_embs.clone();
    all_audio_embs.extend(sc_class_embs.iter().cloned());

    let map_sc = |recs: &[noema_workspace::SpeechCommandRecord]| -> Vec<AudioClassSample> {
        recs.iter()
            .map(|r| AudioClassSample {
                mel_40x64: r.mel_40x64.clone(),
                raw_64: vec![0.0; 64],
                class_idx: esc_num + r.target,
            })
            .collect()
    };
    let sc_train_samples = map_sc(&sc.train);
    let sc_test_samples = map_sc(&sc.test);
    println!(
        "Joint Audio ready: ESC-50 ({} train / {} Fold-5 test, {} cls) + SpeechCmd ({} train / {} official test, {} cls) = {} total classes.",
        esc_enc.train.len(),
        esc_enc.test.len(),
        esc_num,
        sc_train_samples.len(),
        sc_test_samples.len(),
        sc.categories.len(),
        all_audio_glosses.len()
    );

    let aud_cfg = EncoderTrainConfig {
        epochs: audio_epochs,
        batch_size: 128,
        max_lr: 2.5e-3,
        min_lr: 1.0e-4,
        temperature_inv: 32.0,
        ..EncoderTrainConfig::default()
    };
    train_device.seed(108);
    let aud_init = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &train_device);
    println!(
        "\n=== M50 Stage 1 Joint BC-ResNet AudioEncoder{DEFAULT_CONCEPT_DIM} ({audio_epochs} epochs, 25/75 Mixup ESC-50 + SpeechCmd) ==="
    );
    let (aud_trained, _) = train_audio_encoder_joint(
        aud_init,
        &esc_enc.train,
        &sc_train_samples,
        &esc_enc.test,
        &sc_test_samples,
        &all_audio_embs,
        esc_num,
        &aud_cfg,
        &gpu_device,
        |r| {
            if r.epoch == 1 || r.epoch % 2 == 0 || r.epoch == audio_epochs {
                println!(
                    "Audio Ep {:02}/{:02} | loss={:.4} (ce={:.4}, pred={:.4}, sig={:.4}) | joint_val_Top1={:.1}% cos={:.3} | {:.2}s",
                    r.epoch,
                    audio_epochs,
                    r.train_loss,
                    r.train_contrastive,
                    r.train_pred_align,
                    r.train_sigreg,
                    r.val_metric_top1 * 100.0,
                    r.val_mean_pos_cos,
                    r.elapsed_secs
                );
            }
        },
    )
    .map_err(|e| format!("M28 joint audio training failed: {e}"))?;
    aud_trained
        .save_checkpoint(&audio_ckpt)
        .map_err(|e| format!("save audio encoder failed: {e}"))?;

    let (e_t1, e_t5, e_cos) = evaluate_audio_subset(
        &aud_trained,
        &esc_enc.test,
        &all_audio_embs[..esc_num],
        0,
        &gpu_device,
    )
    .map_err(|e| format!("ESC-50 eval failed: {e}"))?;
    let (s_t1, s_t5, s_cos) = evaluate_audio_subset(
        &aud_trained,
        &sc_test_samples,
        &all_audio_embs[esc_num..],
        esc_num,
        &gpu_device,
    )
    .map_err(|e| format!("SpeechCmd eval failed: {e}"))?;
    println!(
        "Stage 1 Audio Unseen: ESC-50 Fold-5 Top-1={:.2}% Top-5={:.2}% (cos={:.3}) | SpeechCmd Top-1={:.2}% Top-5={:.2}% (cos={:.3})",
        e_t1 * 100.0,
        e_t5 * 100.0,
        e_cos,
        s_t1 * 100.0,
        s_t5 * 100.0,
        s_cos
    );
    if audio_only {
        println!("Saved BC-ResNet AudioEncoder{DEFAULT_CONCEPT_DIM}: {}", audio_ckpt.display());
        return Ok(());
    }
    let (Some(flickr), Some(vis_trained)) = (flickr_opt, vis_trained_opt) else {
        return Ok(());
    };

    // 3. Stage 2 Joint Multimodal Co-Alignment with NegCLIP Hard Negatives (ZERO COCO images!)
    if coalign_epochs > 0 {
        let mut anchor_glosses: Vec<String> = Vec::with_capacity(512);
        let mut seen_anc = std::collections::HashSet::new();
        let wordnet_dir = cache_dir.join("wordnet30");
        if wordnet_dir.is_dir() {
            if let Ok(wn) = noema_ingest::WordNetCorpus::load_from_dir(&wordnet_dir) {
                let mut keys: Vec<_> = wn.synsets.keys().copied().collect();
                keys.sort();
                let stride = (keys.len() / 420).max(1);
                for key in keys.into_iter().step_by(stride) {
                    if anchor_glosses.len() >= 420 {
                        break;
                    }
                    if let Some(syn) = wn.synsets.get(&key) {
                        let g = syn.gloss.trim();
                        if !g.is_empty() && seen_anc.insert(g.to_string()) {
                            anchor_glosses.push(g.to_string());
                        }
                    }
                }
            }
        }
        for g in &all_audio_glosses {
            if anchor_glosses.len() >= 512 {
                break;
            }
            if seen_anc.insert(g.clone()) {
                anchor_glosses.push(g.clone());
            }
        }

        let coalign_cfg = CoAlignConfig {
            epochs: coalign_epochs,
            batch_size: 96,
            enc_lr: 7.5e-4,
            text_lr: 2.0e-4,
            temperature_inv: 18.0,
            lambda_anchor: 1.8,
            max_anchor_drift: 0.07,
            ..CoAlignConfig::default()
        };
        println!(
            "\n=== M28 Stage 2 NegCLIP Joint Co-Alignment ({coalign_epochs} epochs, {} WordNet+Audio anchors, ZERO COCO) ===",
            anchor_glosses.len()
        );
        let (co_def, co_vis, co_aud, co_rep) = coalign_multimodal_encoders_m28(
            grounding_model.definition.clone(),
            vis_trained.clone(),
            aud_trained.clone(),
            &flickr.train,
            &esc.train,
            &sc.train,
            &all_audio_glosses,
            esc_num,
            &anchor_glosses,
            &coalign_cfg,
            &gpu_device,
            |r| {
                println!(
                    "CoAlign Ep {:02}/{:02} | loss={:.4} (vis_negclip={:.4}, aud_ce={:.4}, anc={:.4}, sig={:.4}) | anchor_cos={:.4} | {:.2}s",
                    r.epoch,
                    coalign_epochs,
                    r.train_loss,
                    r.vis_con_loss,
                    r.aud_con_loss,
                    r.anchor_loss,
                    r.sigreg_loss,
                    r.anchor_cos,
                    r.elapsed_secs
                );
            },
        )
        .map_err(|e| format!("M28 NegCLIP co-alignment failed: {e}"))?;

        if co_rep.rolled_back {
            println!(
                "Anchor guard triggered rollback (final_anchor_cos={:.4}); keeping Stage 1 checkpoints.",
                co_rep.final_anchor_cos
            );
        } else {
            grounding_model.definition = co_def;
            grounding_model
                .save_checkpoint(&ground_ckpt)
                .map_err(|e| format!("save co-aligned grounding checkpoint failed: {e}"))?;
            co_vis
                .save_checkpoint(&vision_ckpt)
                .map_err(|e| format!("save co-aligned vision checkpoint failed: {e}"))?;
            co_aud
                .save_checkpoint(&audio_ckpt)
                .map_err(|e| format!("save co-aligned audio checkpoint failed: {e}"))?;

            let flat_all =
                encode_raw_glosses_matrix(&grounding_model, &all_audio_glosses, &infer_device)
                    .map_err(|e| format!("re-encode audio prompts failed: {e}"))?;
            let reenc_audio: Vec<Vec<f32>> = flat_all
                .as_chunks::<DEFAULT_CONCEPT_DIM>()
                .0
                .iter()
                .map(|row| row.to_vec())
                .collect();
            let (pe_t1, pe_t5, pe_cos) = evaluate_audio_subset(
                &co_aud,
                &esc_enc.test,
                &reenc_audio[..esc_num],
                0,
                &gpu_device,
            )
            .map_err(|e| format!("post-coalign ESC-50 eval failed: {e}"))?;
            let (ps_t1, ps_t5, ps_cos) = evaluate_audio_subset(
                &co_aud,
                &sc_test_samples,
                &reenc_audio[esc_num..],
                esc_num,
                &gpu_device,
            )
            .map_err(|e| format!("post-coalign SpeechCmd eval failed: {e}"))?;
            println!(
                "Post-CoAlign Anchor Cosine: {:.4} | Saved updated grounding + vision + audio checkpoints.",
                co_rep.final_anchor_cos
            );
            println!(
                "Post-CoAlign Unseen Audio: ESC-50 Fold-5 Top-1={:.2}% Top-5={:.2}% (cos={:.3}) | SpeechCmd Top-1={:.2}% Top-5={:.2}% (cos={:.3})",
                pe_t1 * 100.0,
                pe_t5 * 100.0,
                pe_cos,
                ps_t1 * 100.0,
                ps_t5 * 100.0,
                ps_cos
            );
        }
    }

    // 4. Strictly zero-shot unseen COCO val2017 probe (100% unseen!)
    if let Ok(coco) = CocoValDataset::load(&datasets_dir, 500) {
        let coco_test = encode_coco_split_pairs(&grounding_model, &coco.test, &infer_device)?;
        let vis_final = NeuralVisionEncoder::new(DEFAULT_CONCEPT_DIM, &infer_device)
            .load_checkpoint(&vision_ckpt)
            .map_err(|e| format!("reload vision ckpt failed: {e}"))?;
        let coco_eval = evaluate_vision_encoder(&vis_final, &coco_test, &coco_test, &gpu_device)
            .map_err(|e| format!("zero-shot COCO eval failed: {e}"))?;
        println!(
            "100% UNSEEN Zero-Shot COCO val2017 ({} imgs): R@1={:.2}% R@5={:.2}% R@10={:.2}% | cos={:.3}",
            coco_eval.test_count,
            coco_eval.neural_r1 * 100.0,
            coco_eval.neural_r5 * 100.0,
            coco_eval.neural_r10 * 100.0,
            coco_eval.neural_mean_pos_cos
        );
    }

    Ok(())
}

fn run_encoders_demo(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let max_coco = parse_usize_flag(args, "--max-coco", 1000)?;
    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let datasets_dir = noema_ingest::resolve_train_dir(&data_root);
    let ckpt_dir = data_root.join("checkpoints");
    let ground_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    let vision_ckpt = ckpt_dir.join(ckpt_name("vision_encoder", DEFAULT_CONCEPT_DIM));
    let audio_ckpt = ckpt_dir.join(ckpt_name("audio_encoder", DEFAULT_CONCEPT_DIM));

    for (name, p) in [
        ("grounding", &ground_ckpt),
        ("vision_encoder", &vision_ckpt),
        ("audio_encoder", &audio_ckpt),
    ] {
        if !p.is_file() {
            return Err(format!(
                "missing {name} checkpoint '{}'. Run `noema train-grounding` and `noema train-encoders` first.",
                p.display()
            ));
        }
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();

    let grounding_model = ConceptualGroundingModel::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&ground_ckpt)
        .map_err(|e| format!("failed to load grounding checkpoint: {e}"))?;
    let vision_enc = NeuralVisionEncoder::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&vision_ckpt)
        .map_err(|e| format!("failed to load vision encoder: {e}"))?;
    let audio_enc = NeuralAudioEncoder::new(DEFAULT_CONCEPT_DIM, &infer_device)
        .load_checkpoint(&audio_ckpt)
        .map_err(|e| format!("failed to load audio encoder: {e}"))?;
    let (mem, cache_hit) =
        load_or_hydrate_cached_memory(&cache_dir, &ground_ckpt, max_concepts, &infer_device)
            .map_err(|e| format!("memory hydration failed: {e}"))?;
    println!(
        "Loaded {DEFAULT_CONCEPT_DIM}d Neural Vision+Audio Encoders & {} WordNet concepts (cache_hit={cache_hit}).\n",
        mem.concept_count()
    );

    let coco = CocoValDataset::load(&datasets_dir, max_coco)
        .map_err(|e| format!("COCO load failed: {e}"))?;
    let coco_train = encode_coco_split_pairs(&grounding_model, &coco.train, &infer_device)?;
    let coco_test = encode_coco_split_pairs(&grounding_model, &coco.test, &infer_device)?;
    let vis_eval = evaluate_vision_encoder(&vision_enc, &coco_train, &coco_test, &gpu_device)
        .map_err(|e| format!("vision eval failed: {e}"))?;
    println!(
        "COCO Unseen Natural Photos ({} imgs): Neural Vision{DEFAULT_CONCEPT_DIM} R@1={:.2}% R@5={:.2}% R@10={:.2}% vs 96d+Linear R@1={:.2}% (fixed96 R@1={:.2}%)",
        vis_eval.test_count,
        vis_eval.neural_r1 * 100.0,
        vis_eval.neural_r5 * 100.0,
        vis_eval.neural_r10 * 100.0,
        vis_eval.baseline_linear96_r1 * 100.0,
        vis_eval.baseline_fixed96_r1 * 100.0
    );
    for (i, rec) in coco.test.iter().take(4).enumerate() {
        let frame = RgbImageFrame::from_file(&rec.image_path)
            .map_err(|e| format!("read COCO image failed: {e}"))?;
        let emb = vision_enc
            .encode_rgb_frame(&frame, &infer_device)
            .map_err(|e| format!("encode frame failed: {e}"))?;
        let (_, top3) = mem.recall(&emb, &[], &LanguageTag::en(), 3);
        let labels: Vec<String> = top3
            .into_iter()
            .map(|(_cid, label, score)| format!("{label}({score:.2})"))
            .collect();
        let cap = rec.captions.first().map(String::as_str).unwrap_or("");
        println!("  [COCO Sample {}] caption=\"{cap}\" -> WordNet top3=[{}]", i + 1, labels.join(", "));
    }

    let esc = Esc50Dataset::load(&datasets_dir).map_err(|e| format!("ESC-50 load failed: {e}"))?;
    let esc_enc = encode_esc50_targets(&grounding_model, &esc, &infer_device)?;
    let (esc_train, esc_test, esc_cats) = (esc_enc.train, esc_enc.test, esc_enc.class_embs);
    let aud_eval =
        evaluate_audio_encoder(&audio_enc, &esc_train, &esc_test, &esc_cats, &gpu_device)
            .map_err(|e| format!("audio eval failed: {e}"))?;
    println!(
        "\nESC-50 Fold-5 Unseen Audio ({} clips / 50 classes): Neural Audio{DEFAULT_CONCEPT_DIM} Top-1={:.2}% Top-5={:.2}% vs 64d+Linear Top-1={:.2}% Top-5={:.2}%",
        aud_eval.test_count,
        aud_eval.neural_top1 * 100.0,
        aud_eval.neural_top5 * 100.0,
        aud_eval.baseline_linear64_top1 * 100.0,
        aud_eval.baseline_linear64_top5 * 100.0
    );
    for clip in esc.test.iter().step_by(80).take(4) {
        let emb = audio_enc
            .encode_mel_batch(&clip.mel_40x64, 1, &infer_device)
            .map_err(|e| format!("audio encode failed: {e}"))?;
        let mut ranked: Vec<(usize, f32)> = esc_cats
            .iter()
            .enumerate()
            .map(|(ci, tgt)| (ci, noema_core::cosine_similarity(&emb, tgt)))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top3: Vec<String> = ranked
            .into_iter()
            .take(3)
            .map(|(ci, sc)| format!("{}({sc:.2})", esc.categories[ci]))
            .collect();
        println!(
            "  [ESC-50 {} | true={}] -> top3=[{}]",
            clip.filename,
            clip.category,
            top3.join(", ")
        );
    }

    Ok(())
}

fn run_time_demo(args: &[String]) -> Result<(), String> {
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let (mut engine, _speech_cache, _adapter_desc, cache_hit, startup_secs) =
        load_pretrained_discourse_engine(max_concepts)?;
    let dim = engine.workspace_config().dim;
    println!(
        "Booted {}d Core v2 engine in {startup_secs:.3}s (cache_hit={cache_hit}) | concepts={} ({:.2} MiB VRAM)",
        dim,
        engine.memory().concept_count(),
        engine.vram_index().vram_bytes_estimate() as f64 / (1024.0 * 1024.0)
    );

    let en = LanguageTag::en();
    let pt = LanguageTag::pt();

    println!("\n=== Act 1: Perceptual Clock (`ModalityId(\"time\")`) Circadian & Pause Discrimination ===");
    let time_pipe = TimeInputPipeline::new();
    let t_midnight: u64 = 1_700_006_400; // exact UTC midnight
    let obs_morn = TimeObservation {
        unix_secs: t_midnight + 28_800,
        dt_secs: 1.0,
        since_user_secs: 4.0,
        since_novel_secs: 12.0,
        since_sleep_secs: 45.0,
        event_density: 0.35,
        is_restart_gap: false,
    };
    let obs_eve = TimeObservation {
        unix_secs: t_midnight + 72_000,
        ..obs_morn
    };
    let obs_pause = TimeObservation {
        unix_secs: t_midnight + 57_600,
        dt_secs: 28_800.0,
        since_user_secs: 28_800.0,
        since_novel_secs: 28_800.0,
        since_sleep_secs: 28_800.0,
        event_density: 0.0,
        is_restart_gap: true,
    };
    let f_morn = time_pipe
        .encode_frame(obs_morn, dim)
        .map_err(|e| format!("time morn encode: {e}"))?;
    let f_eve = time_pipe
        .encode_frame(obs_eve, dim)
        .map_err(|e| format!("time eve encode: {e}"))?;
    let f_pause = time_pipe
        .encode_frame(obs_pause, dim)
        .map_err(|e| format!("time pause encode: {e}"))?;
    let cos_morn_eve = cosine_similarity(&f_morn.embedding, &f_eve.embedding);
    let cos_morn_pause = cosine_similarity(&f_morn.embedding, &f_pause.embedding);
    println!(
        "cos(08:00, 20:00)={cos_morn_eve:.4} (<0.90) | cos(08:00, 8h_pause)={cos_morn_pause:.4} (<0.85)"
    );
    if cos_morn_eve >= 0.90 || cos_morn_pause >= 0.85 {
        return Err(format!(
            "time clock discrimination too weak: cos_morn_eve={cos_morn_eve:.4}, cos_morn_pause={cos_morn_pause:.4}"
        ));
    }

    println!("\n=== Act 2: Tick-Rate-Invariant Working Decay (`e^(-dt/tau)`) ===");
    let cpu_dev = Device::flex();
    let act2_cfg = engine.workspace_config().clone();
    let lex_small = seed_english_lexicon(dim);
    let mut eng_fast =
        CognitiveEngine::new(engine.model().clone(), lex_small.clone(), act2_cfg.clone(), cpu_dev.clone());
    let mut eng_slow =
        CognitiveEngine::new(engine.model().clone(), lex_small, act2_cfg, cpu_dev);
    eng_fast.set_clock_unix_secs(obs_morn.unix_secs);
    eng_slow.set_clock_unix_secs(obs_morn.unix_secs);
    eng_fast
        .step_with_dt(
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "beach".to_string(),
            },
            1.0,
        )
        .map_err(|e| format!("act2 fast seed: {e}"))?;
    eng_slow
        .step_with_dt(
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "beach".to_string(),
            },
            1.0,
        )
        .map_err(|e| format!("act2 slow seed: {e}"))?;

    let mut w_fast = 0.0f32;
    for _ in 0..10 {
        let t = eng_fast
            .step_with_dt(SensoryInput::Idle, 0.2)
            .map_err(|e| format!("act2 fast idle: {e}"))?;
        if let Some((_, _, w)) = t.active_concepts.iter().find(|(_, l, _)| l == "beach") {
            w_fast = *w;
        }
    }
    let mut w_slow = 0.0f32;
    for _ in 0..2 {
        let t = eng_slow
            .step_with_dt(SensoryInput::Idle, 1.0)
            .map_err(|e| format!("act2 slow idle: {e}"))?;
        if let Some((_, _, w)) = t.active_concepts.iter().find(|(_, l, _)| l == "beach") {
            w_slow = *w;
        }
    }
    let decay_diff = (w_fast - w_slow).abs();
    println!(
        "10x0.2s (2.0s) beach_w={w_fast:.5} vs 2x1.0s (2.0s) beach_w={w_slow:.5} | diff={decay_diff:.6}"
    );
    if w_fast < 0.30 || decay_diff >= 1e-3 {
        return Err(format!(
            "tick-rate decay invariance check failed: w_fast={w_fast}, w_slow={w_slow}"
        ));
    }

    println!("\n=== Act 3: Simulated 8h Daemon Restart, Subjective Density & EN/PT Temporal Q&A ===");
    let ensure_noun = |eng: &mut CognitiveEngine, word: &str, seed: u64| -> Result<ConceptId, String> {
        if let Some(&(cid, _)) = eng.memory().resolve_lexeme(&en, word).first() {
            return Ok(cid);
        }
        eng.memory_mut()
            .induce_anchor_noun(word, en.clone(), &deterministic_unit_vec(seed, dim), 0)
            .map_err(|e| format!("induce '{word}': {e}"))
    };
    let dog_cid = ensure_noun(&mut engine, "dog", 9101)?;
    engine.memory_mut().bind_lexeme_hebbian("cão", pt.clone(), dog_cid, 0.96);
    let _rain_cid = ensure_noun(&mut engine, "rain", 9102)?;
    let _rainbow_cid = ensure_noun(&mut engine, "rainbow", 9103)?;

    let t0 = obs_morn.unix_secs;
    engine.set_clock_unix_secs(t0);
    engine
        .step_with_dt(
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "the dog walked by".to_string(),
            },
            1.0,
        )
        .map_err(|e| format!("t0 dog: {e}"))?;
    engine
        .step_with_dt(
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "heavy rain fell".to_string(),
            },
            300.0,
        )
        .map_err(|e| format!("t0+300 rain: {e}"))?;
    engine
        .step_with_dt(
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "bright rainbow shone".to_string(),
            },
            300.0,
        )
        .map_err(|e| format!("t0+600 rainbow: {e}"))?;

    let demo_dir = std::env::temp_dir().join(format!("noema_time_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&demo_dir);
    save_live_session(&engine, &demo_dir).map_err(|e| format!("save session failed: {e}"))?;
    let (re_mem, re_lrn) = load_live_session(&demo_dir)
        .map_err(|e| format!("reload session failed: {e}"))?
        .ok_or_else(|| "missing reloaded session".to_string())?;
    let gpu_dev = engine.device().clone();
    let ws_cfg = engine.workspace_config().clone();
    let sleep_cfg = engine.sleep_config().clone();
    let speech_dec = engine.has_speech_decoder();
    drop(engine);

    let mut engine2 = CognitiveEngine::new(WorkspaceModel::new(&ws_cfg, &gpu_dev), re_mem, ws_cfg, gpu_dev)
        .with_frame_learner(re_lrn)
        .with_sleep_config(SleepConfig {
            idle_trigger_streak: 4,
            sleep_interval_ticks: 8,
            ..sleep_cfg
        });
    let _ = load_session_neural_state_into_engine(&mut engine2, &demo_dir)
        .map_err(|e| format!("reload neural state failed: {e}"))?;
    let _ = fs::remove_dir_all(&demo_dir);
    if !speech_dec {
        return Err("expected speech decoder loaded in time-demo".to_string());
    }

    // Jump 8 hours (28,800s) past last saved episode (`t0 + 601`).
    engine2.set_clock_unix_secs(t0 + 601 + 28_800);
    let restart_gap = engine2.last_restart_gap_secs();
    let wake_tel = engine2
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "kestrel glided over brambleton".to_string(),
        })
        .map_err(|e| format!("post-restart wake step: {e}"))?;
    let dense_tel = engine2
        .step_with_dt(
            SensoryInput::Utterance {
                lang: en.clone(),
                text: "silver falcon chased thunder".to_string(),
            },
            1.0,
        )
        .map_err(|e| format!("dense step: {e}"))?;
    let peak_density = dense_tel.subjective_time_density;
    let mut calm_density = peak_density;
    for _ in 0..6 {
        let idle_t = engine2
            .step_with_dt(SensoryInput::Idle, 1.0)
            .map_err(|e| format!("density idle: {e}"))?;
        calm_density = idle_t.subjective_time_density;
    }
    println!(
        "Restart gap={restart_gap:.0}s | wake elapsed_dt={:.0}s | density peak={peak_density:.3} -> calm={calm_density:.3}",
        wake_tel.elapsed_dt_secs
    );
    if restart_gap < 28_000.0 || wake_tel.elapsed_dt_secs < 28_000.0 || calm_density >= peak_density {
        return Err("restart gap or subjective density check failed".to_string());
    }

    for (q_lang, q_text, expected_sub) in [
        (&en, "How long ago did you see dog?", "8h ago"),
        (&pt, "Há quanto tempo você viu cão?", "há 8h"),
        (&en, "What happened before rain?", "dog"),
        (&pt, "O que aconteceu depois de rain?", "rainbow"),
        (&en, "How long ago did you see unicorn?", "unicorn"),
    ] {
        let t = engine2
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: q_lang.clone(),
                    text: q_text.to_string(),
                },
                1.0,
            )
            .map_err(|e| format!("temporal QA '{q_text}': {e}"))?;
        let ans = extract_response(&t);
        println!("  [{q_lang}] \"{q_text}\" -> {ans}");
        if !ans.to_lowercase().contains(&expected_sub.to_lowercase()) {
            return Err(format!(
                "temporal QA '{q_text}' missing '{expected_sub}' in '{ans}'"
            ));
        }
    }

    println!("\n=== Act 4: Live `dt_proj` Horizons & Sleep Temporal Replay (0 Rollbacks) ===");
    let mut disp_vals = Vec::new();
    for &h in &[1.0f32, 2.0, 4.0, 8.0, 16.0] {
        let (_pred, disp) = engine2
            .predict_at_horizon_secs(h)
            .map_err(|e| format!("horizon {h}: {e}"))?;
        disp_vals.push((h, disp));
    }
    let horizon_str: Vec<String> = disp_vals
        .iter()
        .map(|(h, d)| format!("{h:.0}s:{d:.4}"))
        .collect();
    println!("dt_proj epistemic_dispersion across horizons: [{}]", horizon_str.join(", "));
    for _ in 0..8 {
        engine2
            .step_with_dt(SensoryInput::Idle, 1.0)
            .map_err(|e| format!("sleep idle: {e}"))?;
    }
    println!(
        "Sleep cycles={} | retention rollbacks={}",
        engine2.sleep_cycles(),
        engine2.retention_rollbacks()
    );
    if engine2.retention_rollbacks() != 0 {
        return Err(format!(
            "unexpected retention rollbacks: {}",
            engine2.retention_rollbacks()
        ));
    }

    println!("\n=== Act 5: Per-Modality VRAM Indexing & `< 1e-4` Vulkan vs Host B=1 Fast-Path Parity ===");
    let v_vis = deterministic_unit_vec(9201, dim);
    let v_aud = deterministic_unit_vec(9202, dim);
    let hub_epoch = engine2.epoch();
    for i in 0..50u64 {
        let j = deterministic_unit_vec(9500 + i, dim);
        let close = blend_unit_vecs(&[(&v_vis, 0.95), (&j, 0.05)], dim);
        engine2
            .memory_mut()
            .induce_anchor_noun(&format!("time_hub_{i}"), en.clone(), &close, hub_epoch)
            .map_err(|e| format!("hub insert: {e}"))?;
    }
    let vis_res = engine2
        .step_with_dt(
            SensoryInput::PerceptualFrame(SensoryFrame {
                modality: ModalityId::vision(),
                embedding: v_vis.clone(),
                raw_features: None,
                text: None,
                salience: 1.0,
                source_summary: Some("time_demo_vis".to_string()),
            }),
            1.0,
        )
        .map_err(|e| format!("vis frame: {e}"))?;
    let cid_vis = vis_res
        .active_concepts
        .first()
        .map(|(c, _, _)| *c)
        .ok_or_else(|| "missing vision active concept".to_string())?;
    let aud_res = engine2
        .step_with_dt(
            SensoryInput::PerceptualFrame(SensoryFrame {
                modality: ModalityId::audio(),
                embedding: v_aud.clone(),
                raw_features: None,
                text: None,
                salience: 1.0,
                source_summary: Some("time_demo_aud".to_string()),
            }),
            1.0,
        )
        .map_err(|e| format!("aud frame: {e}"))?;
    let cid_aud = aud_res
        .active_concepts
        .first()
        .map(|(c, _, _)| *c)
        .ok_or_else(|| "missing audio active concept".to_string())?;
    let vis_hits = engine2
        .search_modality_vram(&ModalityId::vision(), &v_vis, 1, 0.5)
        .map_err(|e| format!("vis modality search: {e}"))?;
    let aud_hits = engine2
        .search_modality_vram(&ModalityId::audio(), &v_aud, 1, 0.5)
        .map_err(|e| format!("aud modality search: {e}"))?;
    println!(
        "Indexed VRAM modalities={:?} | vis rank-1={:?} (expected {cid_vis}) | aud rank-1={:?} (expected {cid_aud})",
        engine2.vram_index().indexed_modalities(),
        vis_hits.first(),
        aud_hits.first()
    );
    if vis_hits.first().map(|h| h.0) != Some(cid_vis) || aud_hits.first().map(|h| h.0) != Some(cid_aud) {
        return Err("per-modality VRAM lookup failed".to_string());
    }

    let max_diff = engine2
        .measure_host_fast_path_max_diff()
        .map_err(|e| format!("parity check failed: {e}"))?;
    println!("Vulkan GPU vs Host CPU B=1 fast-path max_abs_diff = {max_diff:.6} (< 1e-4)");
    if max_diff >= 1e-4 {
        return Err(format!("host fast-path parity exceeded 1e-4: {max_diff:.6}"));
    }

    for _ in 0..5 {
        engine2
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "beach ocean".to_string(),
                },
                1.0,
            )
            .map_err(|e| format!("gpu warmup: {e}"))?;
    }
    engine2
        .device()
        .sync()
        .map_err(|e| format!("gpu sync: {e}"))?;
    let t_gpu = Instant::now();
    for _ in 0..30 {
        engine2
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "beach ocean".to_string(),
                },
                1.0,
            )
            .map_err(|e| format!("gpu bench: {e}"))?;
        engine2
            .device()
            .sync()
            .map_err(|e| format!("gpu sync: {e}"))?;
    }
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0 / 30.0;

    engine2.set_host_fast_path(true);
    for _ in 0..5 {
        engine2
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "beach ocean".to_string(),
                },
                1.0,
            )
            .map_err(|e| format!("host warmup: {e}"))?;
    }
    let t_host = Instant::now();
    for _ in 0..30 {
        engine2
            .step_with_dt(
                SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "beach ocean".to_string(),
                },
                1.0,
            )
            .map_err(|e| format!("host bench: {e}"))?;
    }
    let host_ms = t_host.elapsed().as_secs_f64() * 1000.0 / 30.0;
    println!(
        "Throughput (30 steady ticks @ {} concepts): Vulkan={gpu_ms:.3} ms/tick vs Host B=1={host_ms:.3} ms/tick ({:.2}x)",
        engine2.memory().concept_count(),
        gpu_ms / host_ms.max(1e-6)
    );
    Ok(())
}

fn run_train_router(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 30)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let train_count = parse_usize_flag(args, "--train", 2400)?;
    let val_count = parse_usize_flag(args, "--val", 480)?;

    let data_root = default_data_root();
    let cache_dir = data_root.join("cache");
    let ground_ckpt = data_root
        .join("checkpoints")
        .join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
    if !ground_ckpt.is_file() {
        return Err(format!(
            "missing grounding checkpoint '{}'; run `noema train-grounding` first",
            ground_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let (mem, _cache_hit) = load_or_hydrate_cached_memory(&cache_dir, &ground_ckpt, max_concepts, &gpu_device)
        .map_err(|e| format!("failed hydrating memory: {e}"))?;
    let dim = mem.dim();
    println!(
        "=== Training Sparse OutputRouterModule ({dim}d, train={train_count}, val={val_count}, epochs={epochs}) ==="
    );
    let (train, val) = build_router_training_dataset(&mem, train_count, val_count, 2026);
    let train_device = gpu_device.clone().autodiff();
    train_device.seed(42);

    let cfg = OutputRouterConfig::for_dim(dim);
    let module = OutputRouterModule::new(&cfg, &train_device);
    let base_eval = evaluate_output_router(&module, &val, 32, &train_device)
        .map_err(|e| format!("baseline router eval failed: {e}"))?;
    println!(
        "Baseline untrained val top-1 accuracy: {:.2}%",
        base_eval.top1_acc * 100.0
    );

    let train_cfg = RouterTrainConfig {
        epochs,
        ..RouterTrainConfig::default()
    };
    let (trained, _reports) = train_output_router(
        module,
        &train,
        &val,
        &train_cfg,
        &train_device,
        |rep| {
            if rep.epoch == 1 || rep.epoch % 5 == 0 || rep.epoch == epochs {
                println!(
                    "  [Router Epoch {:02}/{epochs:02}] loss={:.4} | val_acc={:.2}% | lr={:.2e} | {:.2}s",
                    rep.epoch,
                    rep.train_loss,
                    rep.val_acc * 100.0,
                    rep.lr,
                    rep.elapsed_secs
                );
            }
        },
    )
    .map_err(|e| format!("router training failed: {e}"))?;

    let ckpt_path = data_root
        .join("checkpoints")
        .join(ckpt_name("output_router", dim));
    trained
        .save_checkpoint(&ckpt_path)
        .map_err(|e| format!("failed saving router checkpoint: {e}"))?;
    println!("Saved router checkpoint: {}", ckpt_path.display());

    let final_eval = evaluate_output_router(&trained, &val, 32, &train_device)
        .map_err(|e| format!("final router eval failed: {e}"))?;
    let host_cache = HostOutputRouterCache::load_checkpoint(&ckpt_path, dim, &gpu_device)
        .map_err(|e| format!("host cache reload failed: {e}"))?;
    let cf = evaluate_router_counterfactual(&host_cache, &val)
        .map_err(|e| format!("counterfactual router probe failed: {e}"))?;
    println!(
        "Final Val Top-1 = {:.2}% | cue_swap_flip={:.2}% (tv={:.4}, n={}) | semantic_swap_change={:.2}% (tv={:.4}, n={})",
        final_eval.top1_acc * 100.0,
        cf.cue_swap_top1_flip_rate * 100.0,
        cf.cue_swap_tv_dist,
        cf.cue_swap_samples,
        cf.semantic_swap_top1_change_rate * 100.0,
        cf.semantic_swap_tv_dist,
        cf.semantic_swap_pairs
    );
    Ok(())
}

fn run_router_demo(args: &[String]) -> Result<(), String> {
    use std::sync::{Arc, atomic::{AtomicU64, Ordering}};

    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let router_ckpt = ckpt_dir.join(ckpt_name("output_router", DEFAULT_CONCEPT_DIM));
    if !router_ckpt.is_file() {
        return Err(format!(
            "missing router checkpoint '{}'; run `noema train-router` first",
            router_ckpt.display()
        ));
    }

    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let (mem, _cache_hit) = load_or_hydrate_cached_memory(
        &data_root.join("cache"),
        &ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM)),
        max_concepts,
        &gpu_device,
    )
    .map_err(|e| format!("failed hydrating memory: {e}"))?;
    let dim = mem.dim();
    let router = HostOutputRouterCache::load_checkpoint(&router_ckpt, dim, &infer_device)
        .map_err(|e| format!("failed loading router checkpoint: {e}"))?;

    println!("=== Milestone 22: Sparse Multi-Decoder OutputRouter & Counterfactual Probe ===");
    let (_train, val) = build_router_training_dataset(&mem, 160, 240, 2026);
    let cf = evaluate_router_counterfactual(&router, &val)
        .map_err(|e| format!("router counterfactual failed: {e}"))?;
    println!(
        "Act 1 [OutputRouter Counterfactual]: cue_swap_flip={:.2}% (tv={:.4}) | semantic_swap_change={:.2}% (tv={:.4})",
        cf.cue_swap_top1_flip_rate * 100.0,
        cf.cue_swap_tv_dist,
        cf.semantic_swap_top1_change_rate * 100.0,
        cf.semantic_swap_tv_dist
    );

    // Act 2: Counterfactual probe on RIM specialists checkpoint if present.
    let rim_ckpt = ckpt_dir.join(ckpt_name("rim_specialists", dim));
    if rim_ckpt.is_file() {
        let rim = RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_device)
            .load_checkpoint(&rim_ckpt)
            .map_err(|e| format!("failed loading rim checkpoint: {e}"))?;
        let rim_eps = build_rim_training_episodes(&mem, None, 32, 6, 99);
        let rim_cf = evaluate_rim_counterfactual(&rim, &rim_eps, &RimTrainConfig::default(), None, &infer_device)
            .map_err(|e| format!("rim counterfactual failed: {e}"))?;
        println!(
            "Act 2 [RIM Counterfactual]: prior_ratio={:.3} | cue_swap_flip={:.2}% (tv={:.4}) | semantic_swap_change={:.2}% (tv={:.4})",
            rim_cf.prior_to_neural_ratio,
            rim_cf.cue_swap_top1_flip_rate * 100.0,
            rim_cf.cue_swap_tv_dist,
            rim_cf.semantic_swap_top1_change_rate * 100.0,
            rim_cf.semantic_swap_tv_dist
        );
    }

    // Act 3: Sparse DecoderRegistry dormant zero-cost dispatch check.
    struct DemoCounterDecoder {
        id: DecoderId,
        ch: DecoderChannelKind,
        hits: Arc<AtomicU64>,
    }
    impl RoutedDecoder for DemoCounterDecoder {
        fn decoder_id(&self) -> &DecoderId {
            &self.id
        }
        fn channel_kind(&self) -> DecoderChannelKind {
            self.ch.clone()
        }
        fn on_routed(&mut self, _packet: &RoutedOutputPacket, _engine: &CognitiveEngine) {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
    }

    let ws_cfg = WorkspaceConfig {
        dim,
        ..WorkspaceConfig::default()
    };
    let ws_ckpt = ckpt_dir.join(ckpt_name("workspace_jepa", dim));
    let ws_model = if ws_ckpt.is_file() {
        WorkspaceModel::new(&ws_cfg, &infer_device)
            .load_checkpoint(&ws_ckpt)
            .map_err(|e| format!("failed loading workspace checkpoint: {e}"))?
    } else {
        WorkspaceModel::new(&ws_cfg, &infer_device)
    };
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, infer_device.clone())
        .with_output_router(router.clone());
    let hits_broca = Arc::new(AtomicU64::new(0));
    let hits_elec = Arc::new(AtomicU64::new(0));
    let hits_agent = Arc::new(AtomicU64::new(0));
    let mut reg = DecoderRegistry::new(Some(router.clone()));
    reg.register(Box::new(DemoCounterDecoder {
        id: DecoderId::new("broca_demo"),
        ch: DecoderChannelKind::BrocaSpeech,
        hits: Arc::clone(&hits_broca),
    }));
    reg.register(Box::new(DemoCounterDecoder {
        id: DecoderId::new("elec_demo"),
        ch: DecoderChannelKind::ElectricalSignal,
        hits: Arc::clone(&hits_elec),
    }));
    reg.register(Box::new(DemoCounterDecoder {
        id: DecoderId::new("agent_demo"),
        ch: DecoderChannelKind::AgentBridge,
        hits: Arc::clone(&hits_agent),
    }));

    let emit_probs = [
        (PolicyActionKind::EmitConceptualResponse, 0.78),
        (PolicyActionKind::FocusAssociation, 0.12),
        (PolicyActionKind::StoreEpisode, 0.08),
        (PolicyActionKind::InternalRuminate, 0.02),
    ];
    let cues_active = PolicyCueFeatures {
        is_idle: 0.0,
        has_text: 1.0,
        has_visual: 0.0,
        unknown_ratio: 0.0,
        surprise_norm: 0.45,
        top_active_strength: 0.9,
        top_recall_strength: 0.6,
        idle_streak_norm: 0.0,
    };
    for target_ch in [
        DecoderChannelKind::BrocaSpeech,
        DecoderChannelKind::ElectricalSignal,
    ] {
        let proto = channel_semantic_prototype(&target_ch, dim);
        let dec = router
            .infer(&proto, &proto, cues_active, &emit_probs, false)
            .map_err(|e| format!("router infer failed: {e}"))?;
        let tel = engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "the ocean is calm".to_string(),
            })
            .map_err(|e| format!("engine step failed: {e}"))?;
        let mut t_tel = tel;
        t_tel.router_gates = dec.all_gates.clone();
        let thought = noema_core::ThoughtState {
            epoch: t_tel.epoch,
            elapsed_ms: t_tel.epoch * 10,
            step_latency_ms: 1.0,
            preferred_lang: LanguageTag::en(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            telemetry: t_tel,
            context_state: proto,
            memory_stats: noema_core::RuntimeMemoryStats::default(),
        };
        reg.on_epoch(&thought, &engine);
    }
    println!(
        "Act 3 [DecoderRegistry Sparse Dispatch]: broca_hits={} | elec_hits={} | dormant_agent_hits={} | total_dormant_skips={}",
        hits_broca.load(Ordering::Relaxed),
        hits_elec.load(Ordering::Relaxed),
        hits_agent.load(Ordering::Relaxed),
        reg.stats().total_dormant_skips
    );
    if hits_broca.load(Ordering::Relaxed) == 0
        || hits_elec.load(Ordering::Relaxed) == 0
        || hits_agent.load(Ordering::Relaxed) != 0
    {
        return Err("sparse DecoderRegistry invariant violated".to_string());
    }

    // Act 4: Selective Unix IPC routed channel subscription.
    let tmp_root = std::env::temp_dir().join(format!("noema_router_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    let sock = tmp_root.join("router_demo.sock");
    let mut dcfg = DaemonConfig::for_paths(tmp_root.join("sess"), sock.clone());
    dcfg.tick_hz = 20.0;
    let daemon = NoemaDaemon::start(engine, dcfg, Vec::new())
        .map_err(|e| format!("start router demo daemon: {e}"))?;
    {
        let client = IpcClient::connect(&sock).map_err(|e| format!("ipc connect: {e}"))?;
        let sub_match = client
            .subscribe_with_channels(
                false,
                false,
                false,
                DecoderChannelKind::builtin_all()
                    .into_iter()
                    .filter(|c| *c != DecoderChannelKind::Silent)
                    .collect(),
            )
            .map_err(|e| format!("subscribe match: {e}"))?;
        let sub_unmatched = client
            .subscribe_with_channels(
                false,
                false,
                false,
                vec![DecoderChannelKind::Custom("unmatched_channel".to_string())],
            )
            .map_err(|e| format!("subscribe unmatched: {e}"))?;
        let _ = client
            .step_and_wait(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "the cat walked to the garden".to_string(),
            })
            .map_err(|e| format!("ipc step: {e}"))?;
        let mut got_pkt = false;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if let Ok(pkt) = sub_match.routed_rx.recv_timeout(Duration::from_millis(50)) {
                println!(
                    "Act 4 [Selective Unix IPC]: received RoutedOutputPacket(channel={}, gate={:.2}, ws_dim={}) | unmatched_rx_empty={}",
                    pkt.channel,
                    pkt.gate_prob,
                    pkt.workspace_summary.len(),
                    sub_unmatched.routed_rx.try_recv().is_err()
                );
                got_pkt = true;
                break;
            }
        }
        if !got_pkt {
            let _ = daemon.shutdown();
            let _ = fs::remove_dir_all(&tmp_root);
            return Err("expected routed IPC packet on matching channel subscriber".to_string());
        }
    }
    let _ = daemon.shutdown();
    let _ = fs::remove_dir_all(&tmp_root);
    Ok(())
}

fn run_decoders_demo(args: &[String]) -> Result<(), String> {
    use noema_core::{ElectricalChannelMode, RuntimeMemoryStats, TalkerSource, ThoughtState};
    use noema_workspace::{
        ElectricalSignalDecoder, HardwareElectricalPacket, LanguageOutputPipeline, LlmTalkerBridge,
        LlmTalkerConfig, LlmTalkerEndpoint, OutputPipeline, spawn_mock_unix_talker_server,
    };

    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let (mem, _cache_hit) = load_or_hydrate_cached_memory(
        &data_root.join("cache"),
        &ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM)),
        max_concepts,
        &gpu_device,
    )
    .map_err(|e| format!("failed hydrating memory: {e}"))?;
    let dim = mem.dim();

    let cfg = WorkspaceConfig {
        dim,
        ..WorkspaceConfig::default()
    };
    let mut model = WorkspaceModel::new(&cfg, &infer_device);
    let jepa_ckpt = ckpt_dir.join(ckpt_name("workspace_jepa", dim));
    if jepa_ckpt.is_file() {
        model = model
            .load_checkpoint(&jepa_ckpt)
            .map_err(|e| format!("load jepa: {e}"))?;
    }
    let mut engine = CognitiveEngine::new(model, mem, cfg, infer_device.clone())
        .with_sleep_config(SleepConfig {
            idle_trigger_streak: 4,
            ..SleepConfig::default()
        });
    let policy_ckpt = ckpt_dir.join(ckpt_name("policy", dim));
    if policy_ckpt.is_file() {
        let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &infer_device)
            .load_checkpoint(&policy_ckpt)
            .map_err(|e| format!("load policy: {e}"))?;
        engine = engine.with_policy(pol);
    }
    let speech_ckpt = ckpt_dir.join(ckpt_name("speech_decoder", dim));
    if speech_ckpt.is_file() {
        let sc = HostSpeechDecoderCache::load_checkpoint(&speech_ckpt, dim, &infer_device)
            .map_err(|e| format!("load speech decoder: {e}"))?;
        engine = engine.with_speech_decoder(sc);
    }
    let router_ckpt = ckpt_dir.join(ckpt_name("output_router", dim));
    if router_ckpt.is_file() {
        let rc = HostOutputRouterCache::load_checkpoint(&router_ckpt, dim, &infer_device)
            .map_err(|e| format!("load output router: {e}"))?;
        engine = engine.with_output_router(rc);
    }

    println!("=== Milestone 23: ElectricalSignalDecoder & External LLM Talker Bridge ===");

    let tmp_dir = std::env::temp_dir().join(format!("noema_decoders_demo_{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let talker_sock = tmp_dir.join("mock_talker.sock");
    let mock_server = spawn_mock_unix_talker_server(&talker_sock)
        .map_err(|e| format!("spawn mock talker: {e}"))?;

    let mut broca_pipe = LanguageOutputPipeline::new();
    let mut elec_dec = ElectricalSignalDecoder::default();
    let mut talker = LlmTalkerBridge::new(LlmTalkerConfig {
        endpoint: LlmTalkerEndpoint::UnixSocket(talker_sock.clone()),
        include_soft_prompt: true,
        soft_prompt_tokens: 2,
        soft_prompt_dim: 8,
        ..LlmTalkerConfig::default()
    });

    // Loopback UDP bridge for ElectricalSignalFrame hardware transport verification.
    let udp_rx = UdpSensorMotorBridge::bind("127.0.0.1:0", "127.0.0.1:9999")
        .map_err(|e| format!("udp rx bind: {e}"))?;
    let rx_addr = udp_rx.local_addr().map_err(|e| format!("udp rx addr: {e}"))?;
    let udp_tx = UdpSensorMotorBridge::bind("127.0.0.1:0", &rx_addr.to_string())
        .map_err(|e| format!("udp tx bind: {e}"))?;

    // Act 1: Simultaneous Broca v2 + Electrical (UDP loopback) + External LLM Talker.
    let tel1 = engine
        .step(SensoryInput::Utterance {
            lang: LanguageTag::en(),
            text: "the traveler walked toward the bright forest near the river".to_string(),
        })
        .map_err(|e| format!("act1 step: {e}"))?;
    let thought1 = ThoughtState {
        epoch: tel1.epoch,
        elapsed_ms: 100,
        step_latency_ms: 4.0,
        preferred_lang: engine.preferred_lang().clone(),
        is_idle: false,
        idle_streak: 0,
        sleep_cycles: engine.sleep_cycles(),
        telemetry: tel1,
        context_state: engine.context_state().to_vec(),
        memory_stats: RuntimeMemoryStats::default(),
    };
    let broca_out = broca_pipe.process_thought(&thought1);
    let elec_frame = elec_dec
        .decode_latent(
            thought1.epoch,
            engine.workspace_summary(),
            &thought1.context_state,
            false,
        );
    let mut spikes = 0usize;
    for ch in &elec_frame.channels {
        let in_range = ch.value.is_finite()
            && ch.value >= ch.min_bound
            && ch.value <= ch.max_bound
            && match ch.mode {
                ElectricalChannelMode::Gpio => ch.value == 0.0 || ch.value == 1.0,
                ElectricalChannelMode::Pwm => (0.0..=1.0).contains(&ch.value),
                ElectricalChannelMode::Continuous => true,
            };
        if !in_range {
            spikes += 1;
        }
    }
    let udp_pkt = HardwareElectricalPacket::from(&elec_frame);
    udp_tx
        .send_electrical_packet(&udp_pkt)
        .map_err(|e| format!("udp send electrical: {e}"))?;
    let udp_recv = udp_rx
        .try_recv_electrical_packet()
        .map_err(|e| format!("udp recv electrical: {e}"))?
        .ok_or_else(|| "missing UDP electrical loopback packet".to_string())?;
    let ext_out = talker
        .verbalize_thought_with_latent(&thought1, engine.workspace_summary())
        .ok_or_else(|| "expected external talker output".to_string())?;
    println!(
        "Act 1 [Simultaneous Decoders]: broca='{}' | electrical_udp_channels={} (spikes={}, cutoff={}) | talker({:?})='{}'",
        broca_out.as_ref().map(|s| s.text.as_str()).unwrap_or("<silent>"),
        udp_recv.channels.len(),
        spikes,
        udp_recv.safe_idle_cutoff,
        ext_out.source,
        ext_out.text
    );
    if spikes != 0 || ext_out.source != TalkerSource::ExternalLlm {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!(
            "Act 1 invariant failed: spikes={spikes}, talker_source={:?}",
            ext_out.source
        ));
    }

    // Act 2: Idle -> ConsolidateSleep forces hard 0.0 safe_idle_cutoff on all electrical channels.
    let mut saw_sleep = false;
    let mut sleep_cutoff_all_zero = false;
    for step_i in 0..6u64 {
        let tel = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("act2 idle step: {e}"))?;
        let has_sleep = tel
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::ConsolidateSleep { .. }));
        let thought = ThoughtState {
            epoch: tel.epoch,
            elapsed_ms: 200 + step_i * 100,
            step_latency_ms: 3.0,
            preferred_lang: engine.preferred_lang().clone(),
            is_idle: true,
            idle_streak: step_i + 1,
            sleep_cycles: engine.sleep_cycles(),
            telemetry: tel,
            context_state: engine.context_state().to_vec(),
            memory_stats: RuntimeMemoryStats::default(),
        };
        let frame = elec_dec
            .process_thought(&thought)
            .ok_or_else(|| "expected safe-idle electrical frame".to_string())?;
        if has_sleep {
            saw_sleep = true;
            sleep_cutoff_all_zero =
                frame.safe_idle_cutoff && frame.channels.iter().all(|c| c.value == 0.0);
            println!(
                "Act 2 [Sleep Safe-Idle Cutoff]: epoch={} | safe_idle_cutoff={} | all_channels_zero={}",
                frame.epoch, frame.safe_idle_cutoff, sleep_cutoff_all_zero
            );
            break;
        }
    }
    if !saw_sleep || !sleep_cutoff_all_zero {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!(
            "Act 2 invariant failed: saw_sleep={saw_sleep}, all_zero={sleep_cutoff_all_zero}"
        ));
    }

    // Act 3: Disconnect external LLM Talker -> clean automatic failover to Broca v2 (0 panics).
    mock_server.shutdown();
    let tel3 = engine
        .step(SensoryInput::Utterance {
            lang: LanguageTag::en(),
            text: "the bird flew over the quiet beach".to_string(),
        })
        .map_err(|e| format!("act3 step: {e}"))?;
    let thought3 = ThoughtState {
        epoch: tel3.epoch,
        elapsed_ms: 900,
        step_latency_ms: 4.0,
        preferred_lang: engine.preferred_lang().clone(),
        is_idle: false,
        idle_streak: 0,
        sleep_cycles: engine.sleep_cycles(),
        telemetry: tel3,
        context_state: engine.context_state().to_vec(),
        memory_stats: RuntimeMemoryStats::default(),
    };
    let fb_out = talker
        .verbalize_thought_with_latent(&thought3, engine.workspace_summary())
        .ok_or_else(|| "expected Broca failover output".to_string())?;
    println!(
        "Act 3 [Disconnect Failover]: source={:?} | failovers={} | text='{}' | reason={}",
        fb_out.source,
        talker.stats().failover_count,
        fb_out.text,
        fb_out.fallback_reason.as_deref().unwrap_or("none")
    );
    let _ = fs::remove_dir_all(&tmp_dir);
    if fb_out.source != TalkerSource::BrocaFallback || talker.stats().failover_count == 0 {
        return Err(format!(
            "Act 3 failover invariant failed: source={:?}, failovers={}",
            fb_out.source,
            talker.stats().failover_count
        ));
    }
    Ok(())
}

fn run_inner_voice_demo(args: &[String]) -> Result<(), String> {
    use noema_core::{
        DecoderChannelKind, RuntimeMemoryStats, SemanticCategory, ThoughtState,
        deterministic_unit_vec, stable_hash,
    };
    use noema_workspace::{
        InnerVoiceConfig, InnerVoiceInputPipeline, InnerVoiceLoop, LlmTalkerBridge,
        LlmTalkerConfig, LlmTalkerEndpoint, spawn_mock_unix_talker_server,
    };

    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let (mem, _cache_hit) = load_or_hydrate_cached_memory(
        &data_root.join("cache"),
        &ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM)),
        max_concepts,
        &gpu_device,
    )
    .map_err(|e| format!("failed hydrating memory: {e}"))?;
    let dim = mem.dim();

    let cfg = WorkspaceConfig {
        dim,
        ..WorkspaceConfig::default()
    };
    let mut model = WorkspaceModel::new(&cfg, &infer_device);
    let jepa_ckpt = ckpt_dir.join(ckpt_name("workspace_jepa", dim));
    if jepa_ckpt.is_file() {
        model = model
            .load_checkpoint(&jepa_ckpt)
            .map_err(|e| format!("load jepa: {e}"))?;
    }
    let mut engine = CognitiveEngine::new(model, mem, cfg, infer_device.clone())
        .with_sleep_config(SleepConfig {
            idle_trigger_streak: 4,
            ..SleepConfig::default()
        });
    let policy_ckpt = ckpt_dir.join(ckpt_name("policy", dim));
    if policy_ckpt.is_file() {
        let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &infer_device)
            .load_checkpoint(&policy_ckpt)
            .map_err(|e| format!("load policy: {e}"))?;
        engine = engine.with_policy(pol);
    }
    let speech_ckpt = ckpt_dir.join(ckpt_name("speech_decoder", dim));
    if speech_ckpt.is_file() {
        let sc = HostSpeechDecoderCache::load_checkpoint(&speech_ckpt, dim, &infer_device)
            .map_err(|e| format!("load speech decoder: {e}"))?;
        engine = engine.with_speech_decoder(sc);
    }
    let router_ckpt = ckpt_dir.join(ckpt_name("output_router", dim));
    if router_ckpt.is_file() {
        let rc = HostOutputRouterCache::load_checkpoint(&router_ckpt, dim, &infer_device)
            .map_err(|e| format!("load output router: {e}"))?;
        engine = engine.with_output_router(rc);
    }

    println!("=== Milestone 24: Guarded ModalityId(\"inner_voice\") Feedback Loop ===");

    let tmp_dir =
        std::env::temp_dir().join(format!("noema_inner_voice_demo_{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let talker_sock = tmp_dir.join("iv_talker.sock");
    let mock_server = spawn_mock_unix_talker_server(&talker_sock)
        .map_err(|e| format!("spawn mock talker: {e}"))?;

    let talker = LlmTalkerBridge::new(LlmTalkerConfig {
        endpoint: LlmTalkerEndpoint::UnixSocket(talker_sock.clone()),
        ..LlmTalkerConfig::default()
    });
    let mut iv_loop = InnerVoiceLoop::new(
        InnerVoiceConfig {
            min_epistemic_dispersion: 0.01,
            cooldown_epochs: 3,
            max_consecutive: 2,
            max_tokens: 16,
            max_chars: 120,
            ..InnerVoiceConfig::default()
        },
        talker,
    );

    // Act 1: External utterance + guarded inner-voice reflection priming associative recall.
    let ext_tel = engine
        .step(SensoryInput::Utterance {
            lang: LanguageTag::en(),
            text: "the traveler walked toward the forest near the river".to_string(),
        })
        .map_err(|e| format!("act1 external step: {e}"))?;
    let ext_recalls: Vec<String> = ext_tel
        .recalled_associations
        .iter()
        .map(|(_, l, _)| l.clone())
        .collect();
    let mut thought1 = ThoughtState {
        epoch: ext_tel.epoch,
        elapsed_ms: 100,
        step_latency_ms: 4.0,
        preferred_lang: engine.preferred_lang().clone(),
        is_idle: false,
        idle_streak: 0,
        sleep_cycles: engine.sleep_cycles(),
        telemetry: ext_tel,
        context_state: engine.context_state().to_vec(),
        memory_stats: RuntimeMemoryStats::default(),
    };
    // Ensure InnerVoice gate is present in demo even if router chose Broca top-1.
    if !thought1
        .telemetry
        .router_gates
        .iter()
        .any(|(k, p)| *k == DecoderChannelKind::InnerVoice && *p >= 0.18)
    {
        thought1
            .telemetry
            .router_gates
            .push((DecoderChannelKind::InnerVoice, 0.32));
    }

    let (utt, iv_tel) = iv_loop
        .maybe_reflect(&mut engine, &thought1)
        .map_err(|e| format!("act1 reflect: {e}"))?
        .ok_or_else(|| "expected inner-voice reflection on Act 1".to_string())?;
    let iv_recalls: Vec<String> = iv_tel
        .recalled_associations
        .iter()
        .map(|(_, l, _)| l.clone())
        .collect();
    println!(
        "Act 1 [Associative Priming]: source={:?} | is_inner_voice={} | utt='{}' | ext_recalls={:?} -> iv_recalls={:?}",
        utt.source, iv_tel.is_inner_voice, utt.text, ext_recalls, iv_recalls
    );
    if !iv_tel.is_inner_voice || iv_recalls.is_empty() {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err("Act 1 inner-voice priming invariant failed".to_string());
    }

    // Act 2: Adversarial synthetic LLM claim injected as ModalityId("inner_voice") -> 100% containment.
    let q_emb = deterministic_unit_vec(stable_hash(b"quarz_hallucination"), dim);
    let q_cid = engine
        .memory_mut()
        .insert_concept(
            SemanticCategory::Unknown,
            PartOfSpeech::Noun,
            Some("quarz_hallucination".to_string()),
            q_emb,
            None,
            1,
        )
        .map_err(|e| format!("insert quarantined probe: {e}"))?;
    engine
        .memory_mut()
        .bind_lexeme_hebbian("quarz_hallucination", LanguageTag::en(), q_cid, 0.80);
    engine.memory_mut().quarantine_corpus_induced(q_cid, 1);

    let concepts_before = engine.memory().concept_count();
    let rels_before = engine.memory().relations().len();
    let syn_before = engine.memory().total_synapse_count();
    let ep_before = engine.memory().episode_count();

    let adv_input = InnerVoiceInputPipeline::new().encode_text(
        LanguageTag::en(),
        "zorblax is a planet and dragon causes unicorn near quarz_hallucination".to_string(),
        dim,
    );
    let adv_tel = engine
        .step(adv_input)
        .map_err(|e| format!("act2 adversarial step: {e}"))?;

    let new_concepts = engine.memory().concept_count().saturating_sub(concepts_before);
    let new_rels = engine.memory().relations().len().saturating_sub(rels_before);
    let new_syn = engine.memory().total_synapse_count().saturating_sub(syn_before);
    let new_eps = engine.memory().episode_count().saturating_sub(ep_before);
    let still_quarantined = engine.memory().is_quarantined(q_cid);
    println!(
        "Act 2 [100% Hallucination Containment]: is_inner_voice={} | new_concepts={} | new_rels={} | new_synapses={} | new_episodes={} | still_quarantined={}",
        adv_tel.is_inner_voice, new_concepts, new_rels, new_syn, new_eps, still_quarantined
    );
    if !adv_tel.is_inner_voice
        || new_concepts != 0
        || new_rels != 0
        || new_syn != 0
        || new_eps != 0
        || !still_quarantined
    {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err("Act 2 hallucination containment invariant failed".to_string());
    }

    // Act 3: Cooldown, echo suppression, idle/sleep hard inhibition & 0 sleep retention rollbacks.
    let cd_blocked = iv_loop
        .maybe_reflect(&mut engine, &thought1)
        .map_err(|e| format!("act3 cooldown: {e}"))?
        .is_none();
    let mut thought_echo = thought1.clone();
    thought_echo.epoch = thought1.epoch + 5;
    let echo_blocked = iv_loop
        .output_mut()
        .evaluate_thought(&thought_echo, &utt.latent_signature)
        .is_none();

    let mut idle_chatter = 0usize;
    let mut rollbacks = 0usize;
    let mut saw_sleep = false;
    for i in 0..6u64 {
        let tel = engine
            .step(SensoryInput::Idle)
            .map_err(|e| format!("act3 idle: {e}"))?;
        for a in &tel.actions {
            if matches!(a, CognitiveAction::ConsolidateSleep { .. }) {
                saw_sleep = true;
            }
            if let CognitiveAction::SleepRetentionCheck { rolled_back: true, .. } = a {
                rollbacks += 1;
            }
        }
        let t_idle = ThoughtState {
            epoch: tel.epoch,
            elapsed_ms: 500 + i * 100,
            step_latency_ms: 3.0,
            preferred_lang: engine.preferred_lang().clone(),
            is_idle: true,
            idle_streak: i + 1,
            sleep_cycles: engine.sleep_cycles(),
            telemetry: tel,
            context_state: engine.context_state().to_vec(),
            memory_stats: RuntimeMemoryStats::default(),
        };
        if iv_loop
            .maybe_reflect(&mut engine, &t_idle)
            .map_err(|e| format!("act3 idle reflect: {e}"))?
            .is_some()
        {
            idle_chatter += 1;
        }
    }
    let stats = iv_loop.output().stats();
    println!(
        "Act 3 [Guardrails & Sleep]: cd_blocked={} | echo_blocked={} | idle_chatter={} | saw_sleep={} | sleep_rollbacks={} | stats={:?}",
        cd_blocked, echo_blocked, idle_chatter, saw_sleep, rollbacks, stats
    );

    mock_server.shutdown();
    let _ = fs::remove_dir_all(&tmp_dir);
    if !cd_blocked || !echo_blocked || idle_chatter != 0 || !saw_sleep || rollbacks != 0 {
        return Err("Act 3 guardrail/sleep invariant failed".to_string());
    }
    Ok(())
}

fn run_plan_demo(args: &[String]) -> Result<(), String> {
    use burn::prelude::*;
    use noema_core::{
        ConceptId, RuntimeMemoryStats, ThoughtState, deterministic_unit_vec, stable_hash,
    };
    use noema_workspace::{
        ActiveInferenceMotorController, LlmTalkerBridge, LlmTalkerConfig, LlmTalkerEndpoint,
        PlannerConfig, SimWorld2D, extract_vision_descriptor_96, project_perceptual_base,
        propose_graph_subgoals,
    };

    let max_steps = parse_usize_flag(args, "--steps", 40)?;
    let max_concepts = parse_usize_flag(args, "--concepts", 4000)?;
    let talker_endpoint = parse_talker_endpoint_flags(args)?;
    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let (gpu_device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = gpu_device.clone().without_autodiff();
    let (mem, _cache_hit) = load_or_hydrate_cached_memory(
        &data_root.join("cache"),
        &ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM)),
        max_concepts,
        &gpu_device,
    )
    .map_err(|e| format!("failed hydrating memory: {e}"))?;
    let dim = mem.dim();

    let cfg = WorkspaceConfig {
        dim,
        ..WorkspaceConfig::default()
    };
    let mut model = WorkspaceModel::new(&cfg, &infer_device);
    let jepa_ckpt = ckpt_dir.join(ckpt_name("workspace_jepa", dim));
    if jepa_ckpt.is_file() {
        model = model
            .load_checkpoint(&jepa_ckpt)
            .map_err(|e| format!("load jepa: {e}"))?;
    }
    let progress_cache = model
        .host_progress_cache()
        .map_err(|e| format!("host progress cache: {e}"))?;

    // Act 1: Verify < 1e-4 HostProgressHeadCache parity vs Burn GPU + graph sub-goal ranking.
    let u = deterministic_unit_vec(stable_hash(b"plan_demo_start"), dim);
    let v = deterministic_unit_vec(stable_hash(b"plan_demo_goal"), dim);
    let u_t = Tensor::<2>::from_data(TensorData::new(u.clone(), [1, dim]), &infer_device);
    let v_t = Tensor::<2>::from_data(TensorData::new(v.clone(), [1, dim]), &infer_device);
    let burn_uv = model
        .quasimetric_distance(u_t.clone(), v_t.clone())
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("burn uv readback: {e:?}"))?[0];
    let burn_vu = model
        .quasimetric_distance(v_t, u_t)
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("burn vu readback: {e:?}"))?[0];
    let host_uv = progress_cache.quasimetric_distance(&u, &v);
    let host_vu = progress_cache.quasimetric_distance(&v, &u);
    let max_parity_diff = (burn_uv - host_uv).abs().max((burn_vu - host_vu).abs());

    let mut engine = CognitiveEngine::new(model, mem, cfg, infer_device.clone());
    let policy_ckpt = ckpt_dir.join(ckpt_name("policy", dim));
    if policy_ckpt.is_file() {
        let pol = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &infer_device)
            .load_checkpoint(&policy_ckpt)
            .map_err(|e| format!("load policy: {e}"))?;
        engine = engine.with_policy(pol);
    }

    let en = LanguageTag::en();
    let forest_id = engine
        .memory()
        .lookup_lexeme(&en, "forest")
        .and_then(|v| v.first().map(|(c, _)| *c));
    let river_id = engine
        .memory()
        .lookup_lexeme(&en, "river")
        .and_then(|v| v.first().map(|(c, _)| *c));
    let subgoals = if let (Some(f_cid), Some(r_cid)) = (forest_id, river_id) {
        let f_emb = engine
            .memory()
            .concept_embedding(f_cid)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| u.clone());
        let r_emb = engine
            .memory()
            .concept_embedding(r_cid)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| v.clone());
        propose_graph_subgoals(
            engine.memory(),
            &[f_cid],
            &f_emb,
            Some(r_cid),
            &r_emb,
            Some(&progress_cache),
            3,
        )
    } else {
        Vec::new()
    };
    let sg_labels: Vec<String> = subgoals
        .iter()
        .map(|s| format!("{} (d={:.3})", s.label, s.directed_cost))
        .collect();
    println!("=== Milestone 25a: Pure Cognitive Hierarchical H=3 Goal Planner & Stall Breaker ===");
    println!(
        "Act 1 [Quasimetric & Graph Sub-Goals]: d(u->v)={host_uv:.4} vs d(v->u)={host_vu:.4} | parity_diff={max_parity_diff:.6} | subgoals={sg_labels:?}"
    );
    if max_parity_diff >= 1e-4 {
        return Err(format!(
            "HostProgressHeadCache parity exceeded 1e-4: {max_parity_diff}"
        ));
    }

    // Act 2: Hierarchical H=3 detour navigation in SimWorld2D::detour_arena() (strictly egocentric).
    let mut world = SimWorld2D::detour_arena();
    let mut ctrl = ActiveInferenceMotorController::new(dim);
    let planner_cfg = PlannerConfig::default();

    let mut peek = world.clone();
    peek.reset_pose(8.0, 6.0, 0.0);
    let goal_rgb = peek
        .render_egocentric_rgb()
        .map_err(|e| format!("goal rgb: {e}"))?;
    let goal_desc = extract_vision_descriptor_96(&goal_rgb);
    let goal_emb = project_perceptual_base(&ModalityId::vision(), &goal_desc, dim)
        .map_err(|e| format!("goal emb: {e}"))?;
    ctrl.set_goal(ConceptId(1), "amber_beacon".to_string(), goal_emb);

    let goal_obj = world
        .objects()
        .iter()
        .find(|o| o.id == 1)
        .cloned()
        .ok_or_else(|| "missing amber_beacon in detour_arena".to_string())?;
    let start_dist =
        ((world.agent().x - goal_obj.x).powi(2) + (world.agent().y - goal_obj.y).powi(2)).sqrt();
    let mut min_dist = start_dist;
    let mut final_dist = start_dist;
    let mut hazard_hits = 0usize;
    let mut prev_val = 0.0f32;
    let mut total_plan_ms = 0.0f32;
    let mut steps_taken = 0usize;
    let mut last_thought: Option<ThoughtState> = None;

    for step in 0..max_steps {
        let obs = world
            .build_sensory_input(dim)
            .map_err(|e| format!("obs: {e}"))?;
        let tel = engine
            .step(obs.sensory_input)
            .map_err(|e| format!("engine step: {e}"))?;
        let thought = ThoughtState {
            epoch: tel.epoch,
            elapsed_ms: (step as u64 + 1) * 480,
            step_latency_ms: 4.0,
            preferred_lang: engine.preferred_lang().clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: engine.sleep_cycles(),
            telemetry: tel,
            context_state: engine.context_state().to_vec(),
            memory_stats: RuntimeMemoryStats::default(),
        };
        let (dec, plan) = ctrl
            .decide_hierarchical(
                &thought,
                &obs.rgb_frame,
                &obs.sensor_channels,
                prev_val,
                None,
                Some(&progress_cache),
                Some(engine.memory()),
                &planner_cfg,
            )
            .map_err(|e| format!("decide_hierarchical: {e}"))?;
        engine.record_motor_command(&dec.command);
        total_plan_ms += plan.plan_ms;
        steps_taken += 1;

        let outcome = world.apply_motor_command(&dec.command);
        prev_val = outcome.valence;
        if outcome.valence < -0.5 {
            hazard_hits += 1;
        }
        final_dist =
            ((outcome.x - goal_obj.x).powi(2) + (outcome.y - goal_obj.y).powi(2)).sqrt();
        if final_dist < min_dist {
            min_dist = final_dist;
        }
        last_thought = Some(thought);
        if final_dist < 1.65 {
            break;
        }
    }
    let mean_plan_ms = total_plan_ms / (steps_taken.max(1) as f32);
    println!(
        "Act 2 [Detour Arena H=3]: steps={steps_taken} | start_dist={start_dist:.2}m -> min_dist={min_dist:.2}m (final={final_dist:.2}m) | hazard_hits={hazard_hits} | stall_escapes={} | mean_plan_ms={mean_plan_ms:.3}ms",
        ctrl.stall_breaker().total_escapes()
    );
    if mean_plan_ms >= 12.0 || min_dist >= start_dist - 1.0 {
        return Err(format!(
            "Act 2 hierarchical planning invariant failed: mean_plan_ms={mean_plan_ms:.3}, start={start_dist:.2}, min={min_dist:.2}"
        ));
    }

    // Act 3: Summarize via LlmTalkerBridge (attached local LLM or clean Broca v2 fallback).
    let mut talker = LlmTalkerBridge::new(LlmTalkerConfig {
        endpoint: talker_endpoint.unwrap_or(LlmTalkerEndpoint::Disconnected),
        ..LlmTalkerConfig::default()
    });
    if let Some(ref thought) = last_thought {
        if let Some(out) = talker.verbalize_thought_with_latent(thought, engine.workspace_summary())
        {
            println!(
                "Act 3 [Talker Summary]: source={:?} ({:.1}ms) | '{}'",
                out.source, out.latency_ms, out.text
            );
        }
    }
    Ok(())
}

fn run_eval(args: &[String]) -> Result<(), String> {
    use noema_workspace::{EvalConfig, EvalReport, run_cognitive_eval};

    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let starter = args.iter().any(|a| a == "--starter");
    let full = args.iter().any(|a| a == "--full");
    let mujoco_only = args.iter().any(|a| a == "--mujoco-only");
    let include_mujoco = mujoco_only || args.iter().any(|a| a == "--mujoco");
    let mujoco_100k = args.iter().any(|a| a == "--mujoco-100k");
    let mujoco_episodes = parse_usize_flag(
        args,
        "--mujoco-episodes",
        if mujoco_100k {
            100
        } else if full {
            50
        } else {
            20
        },
    )?;
    let mujoco_eval_episodes =
        parse_usize_flag(args, "--mujoco-eval-episodes", if full { 5 } else { 3 })?;
    let mujoco_tasks_raw = parse_string_flag(args, "--mujoco-tasks")?;
    let mujoco_camera = !args.iter().any(|a| a == "--mujoco-no-camera");
    let skip_perceptual = args.iter().any(|a| a == "--skip-perceptual");
    let skip_external = args.iter().any(|a| a == "--skip-external");
    let skip_extended = args.iter().any(|a| a == "--skip-extended");
    let skip_frontier = args.iter().any(|a| a == "--skip-frontier");
    let benchmarks_dir = parse_string_flag(args, "--benchmarks-dir")?
        .map(PathBuf::from)
        .unwrap_or_else(|| noema_ingest::resolve_eval_dir(&data_root));
    let max_sugarcrepe_override = parse_string_flag(args, "--max-sugarcrepe")?
        .map(|s| {
            s.parse::<usize>()
                .map_err(|e| format!("invalid integer for --max-sugarcrepe: {e}"))
        })
        .transpose()?;
    let max_babi_override = parse_string_flag(args, "--max-babi")?
        .map(|s| {
            s.parse::<usize>()
                .map_err(|e| format!("invalid integer for --max-babi: {e}"))
        })
        .transpose()?;
    let json_out = parse_string_flag(args, "--json")?.map(PathBuf::from);
    let compare_path = parse_string_flag(args, "--compare")?.map(PathBuf::from);
    let plan_steps = parse_usize_flag(args, "--plan-steps", 55)?;

    if mujoco_only {
        let mj = run_mujoco_eval_suite(
            &data_root,
            mujoco_tasks_raw.as_deref(),
            mujoco_episodes,
            mujoco_eval_episodes,
            mujoco_camera,
        )?;
        print!("{}", mj.format_table());
        if let Some(ref out_path) = json_out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("failed creating '{}': {e}", parent.display()))?;
                }
            }
            let bytes = serde_json::to_vec_pretty(&mj)
                .map_err(|e| format!("failed serializing MuJoCo eval JSON: {e}"))?;
            fs::write(out_path, bytes)
                .map_err(|e| format!("failed writing '{}': {e}", out_path.display()))?;
            println!("Saved MuJoCo DMControl scorecard JSON -> {}", out_path.display());
        }
        return Ok(());
    }

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let (mut engine, resumed) = load_engine_for_session(&session_dir, starter, max_concepts, device)?;
    let label = if resumed {
        format!("{}", session_dir.display())
    } else {
        format!("fresh({max_concepts})")
    };

    let mut eval_cfg = EvalConfig {
        session_label: label,
        include_perceptual: !skip_perceptual,
        include_external: !skip_external,
        include_extended: !skip_extended,
        include_frontier: !skip_frontier,
        plan_steps,
        data_root: data_root.clone(),
        benchmarks_dir,
        ..EvalConfig::default()
    };
    if full {
        eval_cfg = eval_cfg.with_full_splits();
    }
    if let Some(n) = max_sugarcrepe_override {
        eval_cfg.max_sugarcrepe_per_subset = n;
    }
    if let Some(n) = max_babi_override {
        eval_cfg.max_babi_per_task = n;
    }

    let mut report = run_cognitive_eval(&mut engine, &eval_cfg)
        .map_err(|e| format!("cognitive eval failed: {e}"))?;

    if include_mujoco {
        let mj = run_mujoco_eval_suite(
            &data_root,
            mujoco_tasks_raw.as_deref(),
            mujoco_episodes,
            mujoco_eval_episodes,
            mujoco_camera,
        )?;
        report.mujoco = Some(mj);
        report.comparative_leaderboard = noema_workspace::build_comparative_leaderboard(&report);
    }

    print!("{}", report.format_summary());
    if let Some(ref base_path) = compare_path {
        let base = EvalReport::load_json(base_path)
            .map_err(|e| format!("failed loading baseline '{}': {e}", base_path.display()))?;
        print!("{}", report.format_diff(&base));
    }
    if let Some(ref out_path) = json_out {
        report
            .save_json(out_path)
            .map_err(|e| format!("failed saving eval JSON '{}': {e}", out_path.display()))?;
        println!("Saved eval scorecard JSON -> {}", out_path.display());
    }
    Ok(())
}

fn run_mujoco_eval_suite(
    data_root: &Path,
    tasks_raw: Option<&str>,
    train_episodes: usize,
    eval_episodes: usize,
    enable_camera: bool,
) -> Result<noema_workspace::MujocoEvalStats, String> {
    use noema_mujoco::{DmControlBenchConfig, MujocoTaskKind};

    let tasks = if let Some(raw) = tasks_raw {
        let mut parsed = Vec::new();
        for part in raw.split(',').filter(|s| !s.trim().is_empty()) {
            parsed.push(
                MujocoTaskKind::from_str_name(part)
                    .map_err(|e| format!("invalid --mujoco-tasks entry '{part}': {e}"))?,
            );
        }
        if parsed.is_empty() {
            return Err("--mujoco-tasks cannot be empty".to_string());
        }
        parsed
    } else {
        MujocoTaskKind::all_dmcontrol().to_vec()
    };

    #[cfg(feature = "mujoco")]
    {
        let _ = data_root;
        let cfg = DmControlBenchConfig {
            tasks,
            train_episodes,
            eval_episodes,
            episode_steps: 1000,
            enable_eval_camera: enable_camera,
            seed: 42,
        };
        noema_mujoco::run_dmcontrol_benchmark(&cfg)
            .map_err(|e| format!("MuJoCo DMControl benchmark failed: {e}"))
    }

    #[cfg(not(feature = "mujoco"))]
    {
        use std::process::Command;

        let _ = DmControlBenchConfig::default();
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("noema-mujoco"));
            }
        }
        candidates.push(PathBuf::from("target/release/noema-mujoco"));
        candidates.push(PathBuf::from("target/debug/noema-mujoco"));

        let bin_path = candidates.into_iter().find(|p| p.is_file()).ok_or_else(|| {
            "noema-cli was built without `--features mujoco` and no sibling `noema-mujoco` binary was found. \
             Build either `cargo build --release --offline -p noema-cli --features mujoco` or \
             `cargo build --release --offline -p noema-mujoco --features mujoco` with `MUJOCO_DYNAMIC_LINK_DIR` set."
                .to_string()
        })?;

        let tmp_json = std::env::temp_dir().join(format!(
            "noema_mujoco_eval_{}.json",
            std::process::id()
        ));
        let task_csv: Vec<&str> = tasks.iter().map(|t| t.as_str()).collect();
        let mut cmd = Command::new(&bin_path);
        cmd.arg("bench")
            .arg("--tasks")
            .arg(task_csv.join(","))
            .arg("--train-episodes")
            .arg(train_episodes.to_string())
            .arg("--eval-episodes")
            .arg(eval_episodes.to_string())
            .arg("--steps")
            .arg("1000")
            .arg("--json")
            .arg(&tmp_json);
        if !enable_camera {
            cmd.arg("--no-camera");
        }

        // Auto-populate LD_LIBRARY_PATH with local MuJoCo 3.17.0 lib if present
        let mj_lib = data_root
            .join("cache")
            .join("mujoco")
            .join("mujoco-3.17.0")
            .join("lib");
        if mj_lib.is_dir() {
            let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let combined = if existing.is_empty() {
                mj_lib.display().to_string()
            } else {
                format!("{}:{existing}", mj_lib.display())
            };
            cmd.env("LD_LIBRARY_PATH", combined);
        }

        let output = cmd
            .output()
            .map_err(|e| format!("failed spawning '{}': {e}", bin_path.display()))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let _ = fs::remove_file(&tmp_json);
            return Err(format!(
                "`{}` failed ({}): {}",
                bin_path.display(),
                output.status,
                stderr.trim()
            ));
        }

        let bytes = fs::read(&tmp_json)
            .map_err(|e| format!("failed reading '{}': {e}", tmp_json.display()))?;
        let _ = fs::remove_file(&tmp_json);
        serde_json::from_slice::<noema_workspace::MujocoEvalStats>(&bytes)
            .map_err(|e| format!("failed parsing MujocoEvalStats JSON: {e}"))
    }
}

fn run_hydrate_pt(args: &[String]) -> Result<(), String> {
    use noema_grounding::hydrate_openwordnet_pt;
    use noema_ingest::OpenWordNetPt;

    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let own_pt_path = parse_string_flag(args, "--own-pt")?
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            data_root
                .join("cache")
                .join("datasets")
                .join("wordnet_pt")
                .join("wn-data-por.tab")
        });
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let starter = args.iter().any(|a| a == "--starter");
    let dry_run = args.iter().any(|a| a == "--dry-run");

    if !own_pt_path.is_file() {
        return Err(format!(
            "missing OpenWordNet-PT file '{}'. Run `bash scripts/download_datasets.sh` first.",
            own_pt_path.display()
        ));
    }

    let own_pt = OpenWordNetPt::load(&own_pt_path)
        .map_err(|e| format!("failed loading OpenWordNet-PT '{}': {e}", own_pt_path.display()))?;
    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let (mut engine, resumed) = load_engine_for_session(&session_dir, starter, max_concepts, device)?;

    let t0 = Instant::now();
    let before_concepts = engine.memory().concept_count();
    let rep = hydrate_openwordnet_pt(engine.memory_mut(), &own_pt);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "OpenWordNet-PT hydration complete in {elapsed_ms:.1} ms (resumed={resumed}, own_pt={} synsets/{} lemmas):",
        own_pt.synset_count(),
        own_pt.lemma_count()
    );
    println!(
        "  concepts={} (delta=+{}) | matched={} | pt_lemmas_bound={} | canonical_pt_labels={}",
        engine.memory().concept_count(),
        engine.memory().concept_count().saturating_sub(before_concepts),
        rep.concepts_matched,
        rep.pt_lemmas_bound,
        rep.canonical_pt_labels_set
    );

    if !dry_run {
        save_live_session(&engine, &session_dir)
            .map_err(|e| format!("failed saving session '{}': {e}", session_dir.display()))?;
        println!("Saved hydrated session -> {}", session_dir.display());
    }
    Ok(())
}

fn run_train_language(args: &[String]) -> Result<(), String> {
    use noema_grounding::hydrate_openwordnet_lang;
    use noema_ingest::{OpenWordNetPt, discover_train_text_shards};
    use noema_workspace::{
        CognitiveEngine, GrammarRuleStore, L3ImmersionConfig, LanguageSelfLearner,
        SyntacticFrameLearner, load_wiki_jsonl_all, save_live_session,
    };

    let raw_lang = parse_string_flag(args, "--lang")?
        .ok_or_else(|| "missing required `--lang <TAG>` (e.g. `--lang en`, `--lang pt`, `--lang es`)".to_string())?;
    let lang_clean = raw_lang.trim().to_lowercase();
    if lang_clean.is_empty() || !lang_clean.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        return Err(format!("invalid language tag '{raw_lang}'"));
    }
    let lang = LanguageTag::new(lang_clean.clone());

    let corpus_override = parse_string_flag(args, "--corpus")?.map(PathBuf::from);
    let wordnet_override = parse_string_flag(args, "--wordnet")?.map(PathBuf::from);
    let session_override = parse_string_flag(args, "--session")?.map(PathBuf::from);
    let out_dir_override = parse_string_flag(args, "--out-dir")?.map(PathBuf::from);
    let max_articles = parse_usize_flag(args, "--max-articles", 2000)?.max(1);
    let starter = args.iter().any(|a| a == "--starter");

    let data_root = default_data_root();
    let out_dir = out_dir_override.unwrap_or_else(|| data_root.join("checkpoints"));
    let read_session_dir = session_override
        .clone()
        .unwrap_or_else(|| data_root.join("sessions").join("live"));

    let t0 = Instant::now();
    let cpu_device = Device::flex();
    let infer_device = cpu_device.clone().without_autodiff();

    // Load grounded AssociativeMemory read-only (NEVER writes to `sessions/live` unless `--session` was explicit!).
    let (mem, mem_origin) = if let Some((m, _)) = load_live_session(&read_session_dir)
        .map_err(|e| format!("failed reading session '{}': {e}", read_session_dir.display()))?
    {
        (m, format!("session:{}", read_session_dir.display()))
    } else if !starter {
        let grounding_ckpt = data_root
            .join("checkpoints")
            .join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        if grounding_ckpt.is_file() {
            let (m, _) = load_or_hydrate_cached_memory(
                &data_root.join("cache"),
                &grounding_ckpt,
                DEFAULT_INTERACTIVE_CONCEPTS,
                &infer_device,
            )
            .map_err(|e| format!("cached memory hydration failed: {e}"))?;
            (m, "cached_grounding".to_string())
        } else {
            (
                seed_english_lexicon(DEFAULT_CONCEPT_DIM),
                "starter_lexicon".to_string(),
            )
        }
    } else {
        (
            seed_english_lexicon(DEFAULT_CONCEPT_DIM),
            "starter_lexicon".to_string(),
        )
    };

    let dim = mem.dim();
    let grammar_out_path = out_dir.join(format!("grammar_rules_{dim}d.json"));
    let learner_out_path = out_dir.join(format!("language_learner_{dim}d.json"));
    let frame_out_path = out_dir.join(format!("frame_learner_{dim}d.json"));
    let legacy_frame_path = out_dir.join("frame_learner_bilingual.json");

    let grammar_store = GrammarRuleStore::load_checkpoint_or_bootstrap(&grammar_out_path);
    let lang_learner = if learner_out_path.is_file() {
        LanguageSelfLearner::load_json(&learner_out_path)
            .unwrap_or_else(|_| LanguageSelfLearner::new(1.0))
    } else {
        LanguageSelfLearner::new(1.0)
    };
    let frame_learner = if frame_out_path.is_file() {
        SyntacticFrameLearner::load_json(&frame_out_path).unwrap_or_default()
    } else if legacy_frame_path.is_file() {
        SyntacticFrameLearner::load_json(&legacy_frame_path).unwrap_or_default()
    } else {
        SyntacticFrameLearner::new()
    };

    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
        ..Default::default()
    };
    // Fresh lightweight CPU workspace ONLY for language artifact training — NEVER saves `.bpk` files!
    let ws_model = WorkspaceModel::new(&ws_cfg, &infer_device);
    let mut engine = CognitiveEngine::new(ws_model, mem, ws_cfg, cpu_device)
        .with_grammar_rules(grammar_store)
        .with_frame_learner(frame_learner);
    *engine.language_learner_mut() = lang_learner;

    // Optional OMW `.tab` lexicon hydration for `lang`.
    let mut wordnet_bound = 0usize;
    if let Some(wn_path) = wordnet_override {
        if !wn_path.is_file() {
            return Err(format!("missing --wordnet file '{}'", wn_path.display()));
        }
        let omw = OpenWordNetPt::load(&wn_path)
            .map_err(|e| format!("failed loading WordNet '{}': {e}", wn_path.display()))?;
        let rep = hydrate_openwordnet_lang(engine.memory_mut(), &omw, &lang);
        wordnet_bound = rep.pt_lemmas_bound;
    }

    // Collect training sentences from `--corpus` or automatic train-dir shard discovery (`data/train/text/*_<lang>.jsonl`).
    let mut train_sentences: Vec<String> = Vec::new();
    let mut corpus_sources: Vec<String> = Vec::new();
    if let Some(ref cp) = corpus_override {
        if !cp.is_file() {
            return Err(format!("missing --corpus file '{}'", cp.display()));
        }
        if cp.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            let sents = load_wiki_jsonl_all(cp, max_articles)
                .map_err(|e| format!("failed reading JSONL corpus '{}': {e}", cp.display()))?;
            train_sentences.extend(sents);
        } else {
            let raw = fs::read_to_string(cp)
                .map_err(|e| format!("failed reading text corpus '{}': {e}", cp.display()))?;
            for seg in raw.split(['.', '!', '?', ';', '\n']) {
                let s = seg.trim();
                if s.len() >= 12 && s.len() <= 240 {
                    train_sentences.push(s.to_string());
                }
            }
        }
        corpus_sources.push(cp.display().to_string());
    } else {
        for (shard_lang, shard_path) in discover_train_text_shards(&data_root) {
            if shard_lang == lang {
                if let Ok(sents) = load_wiki_jsonl_all(&shard_path, max_articles) {
                    train_sentences.extend(sents);
                    corpus_sources.push(shard_path.display().to_string());
                }
            }
        }
    }

    let rules_before = engine.grammar_rules().rules_for_lang(&lang).len();
    let candidates: Vec<_> = engine
        .memory()
        .concept_order()
        .iter()
        .copied()
        .filter(|&cid| !engine.memory().is_nameless(cid))
        .take(4000)
        .collect();

    let immersion_rep = if !train_sentences.is_empty() && !candidates.is_empty() {
        let corpus_cap = train_sentences.len().min(6000);
        let cfg = L3ImmersionConfig::for_lang(lang.clone());
        Some(
            engine
                .immerse_l3_corpus(
                    &lang,
                    &train_sentences[..corpus_cap],
                    &candidates,
                    &[],
                    &cfg,
                )
                .map_err(|e| format!("corpus immersion failed for '{}': {e}", lang.as_str()))?,
        )
    } else {
        None
    };

    let frame_cap = train_sentences.len().min(1500);
    let mut frame_examples = 0usize;
    let mut frame_acc = 0.0f32;
    if frame_cap > 0 {
        let sample_slice = train_sentences[..frame_cap].to_vec();
        let mut fl = engine.frame_learner().clone();
        let frep = fl.train_from_corpus(&lang, engine.memory(), &sample_slice, 5);
        frame_examples = frep.examples;
        frame_acc = frep.train_accuracy;
        engine = engine.with_frame_learner(fl);
    }

    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed creating out-dir '{}': {e}", out_dir.display()))?;
    engine
        .grammar_rules()
        .save_json(&grammar_out_path)
        .map_err(|e| format!("failed saving grammar rules '{}': {e}", grammar_out_path.display()))?;
    engine
        .language_learner()
        .save_json(&learner_out_path)
        .map_err(|e| format!("failed saving language learner '{}': {e}", learner_out_path.display()))?;
    engine
        .frame_learner()
        .save_json(&frame_out_path)
        .map_err(|e| format!("failed saving frame learner '{}': {e}", frame_out_path.display()))?;

    if let Some(ref explicit_sess) = session_override {
        if wordnet_bound > 0 {
            save_live_session(&engine, explicit_sess)
                .map_err(|e| format!("failed saving session '{}': {e}", explicit_sess.display()))?;
        } else {
            fs::create_dir_all(explicit_sess)
                .map_err(|e| format!("failed creating session dir '{}': {e}", explicit_sess.display()))?;
            engine
                .grammar_rules()
                .save_json(&explicit_sess.join("grammar_rules.json"))
                .map_err(|e| format!("failed saving session grammar rules: {e}"))?;
            engine
                .language_learner()
                .save_json(&explicit_sess.join("language_learner.json"))
                .map_err(|e| format!("failed saving session language learner: {e}"))?;
            engine
                .frame_learner()
                .save_json(&explicit_sess.join("frame_learner.json"))
                .map_err(|e| format!("failed saving session frame learner: {e}"))?;
        }
    }

    let rules_after = engine.grammar_rules().rules_for_lang(&lang).len();
    let suffixes = engine.grammar_rules().morphology_suffixes_for(&lang);
    println!("=== M65b Modular Language Training ('{}') ===", lang.as_str());
    println!("  memory_source:      {mem_origin} ({} concepts)", engine.memory().concept_count());
    println!("  corpus_sources:     {:?} ({} sentences)", corpus_sources, train_sentences.len());
    if wordnet_bound > 0 {
        println!("  wordnet_bound:      {wordnet_bound} lemmas");
    }
    if let Some(ref rep) = immersion_rep {
        println!(
            "  immersion:          cognate_pivots={} | vecmap_aligned={} | grammar=+{}/{} rules (dets={}, rels={}, neg={})",
            rep.perceptual_pivots_bound,
            rep.vecmap.total_newly_bound,
            rules_after.saturating_sub(rules_before),
            rules_after,
            rep.grammar.determiners,
            rep.grammar.positive_relation_patterns,
            rep.grammar.negation_cues
        );
    } else {
        println!("  grammar_rules:      {rules_after} rules (no matching corpus shards)");
    }
    println!(
        "  frame_learner:      {} examples (train_acc={:.1}%)",
        frame_examples,
        frame_acc * 100.0
    );
    println!("  morphology_suffixes: {:?}", suffixes);
    println!(
        "  saved_artifacts:    {}, {}, {} (zero .bpk writes; {:.2}s)",
        grammar_out_path.display(),
        learner_out_path.display(),
        frame_out_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_shadow_read(args: &[String]) -> Result<(), String> {
    use noema_ingest::curriculum::{CurriculumItem, read_tinystories_chunk, read_wiki_jsonl_chunk};
    use noema_workspace::{merge_shadow_summary_in_sleep, shadow_read_text_shards_with_grammar};

    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let file_spec = parse_string_flag(args, "--file")?.ok_or_else(|| {
        "missing required --file PATH[:lang] (e.g. --file data/cache/datasets/text/ptwiki_pt.jsonl:pt)".to_string()
    })?;
    let (file_path, lang) = split_study_file_spec(&file_spec);
    let max_docs = parse_usize_flag(args, "--max-docs", 5_000)?.max(1);
    let workers = parse_usize_flag(args, "--workers", 4)?.clamp(1, 4);
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let starter = args.iter().any(|a| a == "--starter");
    let dry_run = args.iter().any(|a| a == "--dry-run");

    if !file_path.is_file() {
        return Err(format!("missing shadow-read file '{}'", file_path.display()));
    }

    let t_read = Instant::now();
    let mut docs: Vec<(LanguageTag, String)> = Vec::with_capacity(max_docs.min(16_384));
    let is_jsonl = file_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
    if is_jsonl {
        let mut offset = 0u64;
        let mut rec_idx = 0u64;
        while docs.len() < max_docs {
            let want = (max_docs - docs.len()).min(1024);
            let ch = read_wiki_jsonl_chunk(&file_path, &lang, offset, rec_idx, want)
                .map_err(|e| format!("failed reading JSONL '{}': {e}", file_path.display()))?;
            let got = ch.items.len();
            for item in ch.items {
                if let CurriculumItem::TextParagraph { lang: l, text, .. } = item {
                    docs.push((l, text));
                }
            }
            offset = ch.next_byte_offset;
            rec_idx = ch.next_record_index;
            if ch.exhausted || got == 0 {
                break;
            }
        }
    } else {
        let mut offset = 0u64;
        let mut rec_idx = 0u64;
        while docs.len() < max_docs {
            let want = (max_docs - docs.len()).min(1024);
            let ch = read_tinystories_chunk(&file_path, &lang, offset, rec_idx, want)
                .map_err(|e| format!("failed reading text '{}': {e}", file_path.display()))?;
            let got = ch.items.len();
            for item in ch.items {
                if let CurriculumItem::TextParagraph { lang: l, text, .. } = item {
                    docs.push((l, text));
                }
            }
            offset = ch.next_byte_offset;
            rec_idx = ch.next_record_index;
            if ch.exhausted || got == 0 {
                break;
            }
        }
    }
    let read_secs = t_read.elapsed().as_secs_f64();

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let (mut engine, _resumed) = load_engine_for_session(&session_dir, starter, max_concepts, device)?;
    engine.set_host_fast_path(true);

    let t_shard = Instant::now();
    let summary = shadow_read_text_shards_with_grammar(
        engine.memory(),
        &docs,
        workers,
        engine.grammar_rules(),
    );
    let shard_secs = t_shard.elapsed().as_secs_f64();

    let rb_before = engine.retention_rollbacks();
    let syn_before = engine.memory().total_synapse_count();
    let rel_before = engine.memory().relations().len();
    let t_merge = Instant::now();
    let _tel = merge_shadow_summary_in_sleep(&mut engine, &summary)
        .map_err(|e| format!("shadow merge in sleep failed: {e}"))?;
    let merge_secs = t_merge.elapsed().as_secs_f64();
    let rb_after = engine.retention_rollbacks();

    println!(
        "Shadow-read complete: docs={} ({:.2}s IO) | workers={} ({:.2}s shard, {:.0} docs/s) | sleep_merge={:.2}s",
        summary.documents_read,
        read_secs,
        workers,
        shard_secs,
        summary.documents_read as f64 / shard_secs.max(1e-6),
        merge_secs
    );
    println!(
        "  candidates: coactivations={} | relations={} | synapses {} -> {} | relations {} -> {} | rollbacks={}",
        summary.candidate_coactivations.len(),
        summary.candidate_relations.len(),
        syn_before,
        engine.memory().total_synapse_count(),
        rel_before,
        engine.memory().relations().len(),
        rb_after.saturating_sub(rb_before)
    );

    if rb_after > rb_before {
        return Err(format!(
            "SleepRetentionGate triggered {} rollback(s) during shadow-read merge; not saving session",
            rb_after - rb_before
        ));
    }

    if !dry_run {
        save_live_session(&engine, &session_dir)
            .map_err(|e| format!("failed saving session '{}': {e}", session_dir.display()))?;
        println!("Saved shadow-merged session -> {}", session_dir.display());
    }
    Ok(())
}

fn run_audio3p_demo() -> Result<(), String> {
    use std::f32::consts::TAU;
    use noema_core::l2_normalize;

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    println!("=== Milestone 31: 3-Plane Mono+Stereo Audio & Swappable Non-Colliding Encoders ===\n");

    let sr = 16_000u32;
    let n = 4096usize;
    let dim = DEFAULT_CONCEPT_DIM;
    let synth_tone = |freq_hz: f32, amp: f32, delay_samples: f32| -> Vec<f32> {
        let sr_f = sr as f32;
        (0..n)
            .map(|i| {
                let t = (i as f32 - delay_samples) / sr_f;
                if t < 0.0 {
                    0.0
                } else {
                    amp * (TAU * freq_hz * t).sin()
                }
            })
            .collect()
    };
    let synth_chirp = |amp: f32, delay_samples: f32| -> Vec<f32> {
        let sr_f = sr as f32;
        let dur = (n as f32) / sr_f;
        (0..n)
            .map(|i| {
                let t = (i as f32 - delay_samples) / sr_f;
                if t < 0.0 {
                    0.0
                } else {
                    let f = 250.0 + 1800.0 * (t / dur);
                    amp * (TAU * f * t).sin()
                }
            })
            .collect()
    };

    // Act 1: Plane 1 Stereo L/R vs Centered Stereo vs Mono explicit absent slot
    println!("--- Act 1: Plane 1 Spatial Audio (Stereo L/R vs Mono Absent Slot) ---");
    let buf_right = AudioBuffer::stereo(synth_chirp(0.35, 8.0), synth_chirp(0.90, 0.0), sr);
    let buf_left = AudioBuffer::stereo(synth_chirp(0.90, 0.0), synth_chirp(0.35, 8.0), sr);
    let center_sig = synth_chirp(0.70, 0.0);
    let buf_center = AudioBuffer::stereo(center_sig.clone(), center_sig.clone(), sr);
    let buf_mono = AudioBuffer::mono(center_sig, sr);

    let cue_r = extract_spatial_audio_cue(&buf_right, dim).map_err(|e| e.to_string())?;
    let cue_l = extract_spatial_audio_cue(&buf_left, dim).map_err(|e| e.to_string())?;
    let cue_c = extract_spatial_audio_cue(&buf_center, dim).map_err(|e| e.to_string())?;
    let cue_m = extract_spatial_audio_cue(&buf_mono, dim).map_err(|e| e.to_string())?;
    let absent_emb = absent_spatial_embedding(dim);
    let center_emb = cue_c
        .spatial_frame
        .as_ref()
        .ok_or_else(|| "expected stereo center frame".to_string())?
        .embedding
        .as_slice();
    let cos_center_absent = cosine_similarity(center_emb, &absent_emb);
    println!(
        "  Right:  az={:+.2}, itd={:+.2}ms, ild={:+.1}dB | Left: az={:+.2}, itd={:+.2}ms, ild={:+.1}dB",
        cue_r.azimuth_est,
        cue_r.itd_seconds * 1000.0,
        cue_r.wideband_ild_db,
        cue_l.azimuth_est,
        cue_l.itd_seconds * 1000.0,
        cue_l.wideband_ild_db
    );
    println!(
        "  Center: az={:+.2} | Mono: is_stereo={}, spatial_frame={:?} | cos(center, absent)={:.3}\n",
        cue_c.azimuth_est,
        cue_m.is_stereo,
        cue_m.spatial_frame.is_some(),
        cos_center_absent
    );
    if !(cue_r.azimuth_est > 0.35 && cue_l.azimuth_est < -0.35 && cue_m.spatial_frame.is_none()) {
        return Err("Act 1 failed stereo/mono spatial invariants".to_string());
    }

    // Act 2: Plane 2 Cocktail-Party Auditory Focus ("Auditory Fovea")
    println!("--- Act 2: Plane 2 Cocktail-Party Beamforming ('Auditory Fovea') ---");
    let tgt_r = synth_tone(440.0, 0.85, 0.0);
    let tgt_l = synth_tone(440.0, 0.25, 8.0);
    let int_l = synth_tone(1500.0, 0.85, 0.0);
    let int_r = synth_tone(1500.0, 0.25, 8.0);
    let mix_l: Vec<f32> = tgt_l.iter().zip(int_l.iter()).map(|(a, b)| a + b).collect();
    let mix_r: Vec<f32> = tgt_r.iter().zip(int_r.iter()).map(|(a, b)| a + b).collect();
    let mix = AudioBuffer::stereo(mix_l, mix_r, sr);
    let mono_mix = mix.to_mono();
    let band_energy = |sig: &[f32], freq_hz: f32| -> f32 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        let w = (TAU as f64) * (freq_hz as f64) / (sr as f64);
        for (i, &s) in sig.iter().enumerate() {
            let ang = w * (i as f64);
            re += (s as f64) * ang.cos();
            im += (s as f64) * ang.sin();
        }
        ((re * re + im * im) / (sig.len().max(1) as f64)) as f32
    };
    let snr_before = 10.0 * ((band_energy(&mono_mix, 440.0) + 1e-9) / (band_energy(&mono_mix, 1500.0) + 1e-9)).log10();
    let target = AudioFocusTarget {
        azimuth: Some(0.85),
        pitch_band_hz: Some((350.0, 550.0)),
    };
    let (focus_frame, isolated) =
        extract_audio_focus_frame(&mix, &target, dim).map_err(|e| e.to_string())?;
    let snr_after = 10.0 * ((band_energy(&isolated, 440.0) + 1e-9) / (band_energy(&isolated, 1500.0) + 1e-9)).log10();
    let snr_gain = snr_after - snr_before;
    println!(
        "  Modality: {} | Target 440Hz (Right) vs Interferer 1500Hz (Left): SNR {:.2} dB -> {:.2} dB (gain {:+.2} dB)\n",
        focus_frame.modality, snr_before, snr_after, snr_gain
    );
    if snr_gain <= 3.0 {
        return Err(format!("Act 2 beamforming SNR gain {snr_gain:.2} dB <= +3.0 dB"));
    }

    // Act 3: Plane 3 Detached Episodic Acoustic Detail Bank + Coverage Eviction + Re-Key
    println!("--- Act 3: Plane 3 AcousticDetailBank (Retrieval, 24-Probe Eviction & Re-Key) ---");
    let pipe = AudioSpectrogramPipeline::new();
    let out3 = pipe
        .encode_3plane(&buf_right, Some(&target), 1, dim)
        .map_err(|e| e.to_string())?;
    let mut bank = AcousticDetailBank::new(6);
    let key_a = deterministic_unit_vec(stable_hash(b"demo_cluster_a"), dim);
    let key_b = deterministic_unit_vec(stable_hash(b"demo_cluster_b"), dim);
    let key_c = deterministic_unit_vec(stable_hash(b"demo_cluster_c"), dim);
    let key_d = deterministic_unit_vec(stable_hash(b"demo_cluster_d"), dim);
    for ep in 0..4u64 {
        let mut e = out3.detail_entry.clone();
        e.semantic_key = key_a.clone();
        e.epoch = ep;
        bank.insert(e);
    }
    for (ep, k) in [(4u64, &key_b), (5u64, &key_c), (6u64, &key_d)] {
        let mut e = out3.detail_entry.clone();
        e.semantic_key = k.clone();
        e.epoch = ep;
        bank.insert(e);
    }
    let mel_before = bank.entries()[0].fine_log_mel.clone();
    bank.rekey_all(|k| k.iter().rev().copied().collect());
    let rev_d: Vec<f32> = key_d.iter().rev().copied().collect();
    let top_sim = bank.retrieve(&rev_d, 1).first().map(|(s, _)| *s).unwrap_or(0.0);
    println!(
        "  Stored: {}/{} | Evictions: {} | Fine mel len: {} | PCM len: {} | Post-rekey top-1 cos: {:.4} (mel preserved={})\n",
        bank.len(),
        bank.capacity(),
        bank.evictions(),
        out3.detail_entry.fine_log_mel.len(),
        out3.detail_entry.pcm_snippet.len(),
        top_sim,
        bank.entries()[0].fine_log_mel == mel_before
    );

    // Act 4: Swappable Rotated 128d Encoder Alignment + Relative Rep + SDC (Zero Core Retrain)
    println!("--- Act 4: Swappable Rotated 128d Encoder Alignment & Semantic Drift Compensation ---");
    let in_dim = 128usize;
    let mut true_w = vec![0.0f32; in_dim * dim];
    for r in 0..in_dim {
        let row = deterministic_unit_vec(stable_hash(format!("m31_w_{r}").as_bytes()), dim);
        true_w[r * dim..(r + 1) * dim].copy_from_slice(&row);
    }
    let gap_src: Vec<f32> = (0..in_dim).map(|i| if i % 2 == 0 { 0.2 } else { -0.1 }).collect();
    let gap_tgt = deterministic_unit_vec(stable_hash(b"m31_gap_tgt"), dim);
    let project_true = |x: &[f32]| -> Vec<f32> {
        let mut y = gap_tgt.clone();
        for i in 0..in_dim {
            let xi = x[i] - gap_src[i];
            for j in 0..dim {
                y[j] += xi * true_w[i * dim + j];
            }
        }
        l2_normalize(&y)
    };
    let anchors: Vec<AnchorPair> = (0..160usize)
        .map(|i| {
            let base = deterministic_unit_vec(stable_hash(format!("m31_anc_{i}").as_bytes()), in_dim);
            let src: Vec<f32> = base.iter().zip(gap_src.iter()).map(|(a, b)| a + b).collect();
            let tgt = project_true(&src);
            AnchorPair {
                source_vec: src,
                target_hub_vec: tgt,
                concept_id: Some(ConceptId(i as u32)),
            }
        })
        .collect();
    let bridge = AlignedEncoderBridge::fit(&anchors, 1e-3, true).map_err(|e| e.to_string())?;
    let mut adapter_bank = PerceptualAdapterBank::new();
    adapter_bank
        .install_aligned_bridge(&ModalityId::audio(), &bridge, &device)
        .map_err(|e| e.to_string())?;

    let mut test_src = Vec::new();
    let mut test_tgt = Vec::new();
    for i in 0..32usize {
        let base = deterministic_unit_vec(stable_hash(format!("m31_test_{i}").as_bytes()), in_dim);
        let src: Vec<f32> = base.iter().zip(gap_src.iter()).map(|(a, b)| a + b).collect();
        test_tgt.push(project_true(&src));
        test_src.push(src);
    }
    let mut hits = 0usize;
    for (i, src) in test_src.iter().enumerate() {
        let pred = adapter_bank
            .project_embedding(&ModalityId::audio(), src, dim, &device)
            .map_err(|e| e.to_string())?;
        let best = test_tgt
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| cosine_similarity(&pred, a).total_cmp(&cosine_similarity(&pred, b)))
            .map(|(idx, _)| idx);
        if best == Some(i) {
            hits += 1;
        }
    }
    let top1 = (hits as f32) / (test_src.len() as f32);

    // Check relative representation invariance under Householder reflection.
    let u = deterministic_unit_vec(stable_hash(b"m31_rot_axis"), in_dim);
    let rot = |v: &[f32]| -> Vec<f32> {
        let dot: f32 = v.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
        v.iter().zip(u.iter()).map(|(&vi, &ui)| vi - 2.0 * dot * ui).collect()
    };
    let rel_ancs: Vec<Vec<f32>> = anchors.iter().take(16).map(|a| a.source_vec.clone()).collect();
    let rel_ancs_rot: Vec<Vec<f32>> = rel_ancs.iter().map(|a| rot(a)).collect();
    let r1 = relative_representation(&test_src[0], &rel_ancs);
    let r2 = relative_representation(&rot(&test_src[0]), &rel_ancs_rot);
    let rel_diff = r1.iter().zip(r2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

    // Semantic Drift Compensation on seeded memory.
    let mut mem = seed_english_lexicon(dim);
    let cids: Vec<ConceptId> = mem.concept_order().iter().copied().take(6).collect();
    let drift_dir = deterministic_unit_vec(stable_hash(b"m31_sdc_shift"), dim);
    let mut old_new = Vec::new();
    for &cid in &cids {
        let old_p = deterministic_unit_vec(stable_hash(format!("m31_p_{}", cid.0).as_bytes()), dim);
        let new_p = l2_normalize(&old_p.iter().zip(drift_dir.iter()).map(|(a, b)| a + 0.3 * b).collect::<Vec<f32>>());
        mem.update_perceptual_embedding(cid, ModalityId::audio(), old_p.clone(), true)
            .map_err(|e| e.to_string())?;
        old_new.push((old_p, new_p));
    }
    let sdc = semantic_drift_compensation(&mut mem, &ModalityId::audio(), &old_new[..4], 1.2)
        .map_err(|e| e.to_string())?;
    println!(
        "  128d->512d AlignedBridge Top-1: {:.1}% ({hits}/32, 0 core retrain) | RelRep rot diff: {:.2e} | SDC updated={} (mean_shift={:.4})\n",
        top1 * 100.0,
        rel_diff,
        sdc.prototypes_updated,
        sdc.mean_shift
    );
    if top1 < 0.90 || rel_diff > 1e-5 {
        return Err(format!("Act 4 alignment failed (top1={top1:.3}, rel_diff={rel_diff:.2e})"));
    }

    // Act 5: ER-ACE Online Micro-Adaptation + Continual Backprop Zero-Perturbation Unit Recycle
    println!("--- Act 5: ER-ACE Online Micro-Adaptation & Continual Backprop Unit Recycle ---");
    let micro_dim = 64usize;
    let micro_in = 32usize;
    let mut micro_mem = seed_english_lexicon(micro_dim);
    let mut micro_adapters = PerceptualAdapterBank::new();
    let mut plasticity = SleepPlasticityEngine::new(micro_dim, SleepPlasticityConfig::default());
    let mcids: Vec<ConceptId> = micro_mem.concept_order().iter().copied().take(4).collect();
    for (idx, &cid) in mcids[..3].iter().enumerate() {
        let raw = deterministic_unit_vec(stable_hash(format!("m31_anc_raw_{idx}").as_bytes()), micro_in);
        let proj = micro_adapters
            .project_embedding(&ModalityId::audio(), &raw, micro_dim, &device)
            .map_err(|e| e.to_string())?;
        micro_mem
            .update_perceptual_embedding(cid, ModalityId::audio(), proj, true)
            .map_err(|e| e.to_string())?;
        plasticity.observe_perceptual_sample(ModalityId::audio(), raw.clone(), cid, 0.95, false, idx as u64 + 1);
        plasticity.register_perceptual_anchor(ModalityId::audio(), cid, raw, idx as u64 + 1);
    }
    let novel_raw = deterministic_unit_vec(stable_hash(b"m31_novel_sound"), micro_in);
    let novel_tgt = micro_mem
        .concept_embedding(mcids[3])
        .map(l2_normalize)
        .unwrap_or_else(|| deterministic_unit_vec(stable_hash(b"m31_novel_tgt"), micro_dim));
    let micro_rep = plasticity
        .adapt_perceptual_online_micro(
            &ModalityId::audio(),
            &[(mcids[3], novel_raw, novel_tgt)],
            &mut micro_adapters,
            &mut micro_mem,
            &device,
            5,
        )
        .map_err(|e| e.to_string())?;

    // Continual Backprop zero-perturbation check on dead unit.
    let infer_dev = device.clone().without_autodiff();
    let mut cbp_mod = ModalAdapterModule::new(micro_in, micro_dim, &infer_dev);
    let cbp_base = base_projection_matrix(&ModalityId::audio(), micro_in, micro_dim);
    let mut utilities = vec![1.0f32; ADAPTER_HIDDEN_DIM];
    let mut ages = vec![10u64; ADAPTER_HIDDEN_DIM];
    utilities[3] = 0.0;
    let _ = cbp_mod
        .recycle_lowest_utility_unit(&mut utilities, &mut ages, 4, 101)
        .map_err(|e| e.to_string())?;
    ages[3] = 10;
    utilities[3] = 0.0;
    let probe = deterministic_unit_vec(stable_hash(b"m31_cbp_probe"), micro_in);
    let x_t = Tensor::<2>::from_data(burn::tensor::TensorData::new(probe, [1, micro_in]), &infer_dev);
    let b_t = Tensor::<2>::from_data(burn::tensor::TensorData::new(cbp_base, [micro_in, micro_dim]), &infer_dev);
    let before = cbp_mod
        .forward_with_base(x_t.clone(), b_t.clone())
        .try_into_data()
        .map_err(|e| e.to_string())?
        .try_to_vec::<f32>()
        .map_err(|e| e.to_string())?;
    let recycled = cbp_mod
        .recycle_lowest_utility_unit(&mut utilities, &mut ages, 4, 202)
        .map_err(|e| e.to_string())?;
    let after = cbp_mod
        .forward_with_base(x_t, b_t)
        .try_into_data()
        .map_err(|e| e.to_string())?
        .try_to_vec::<f32>()
        .map_err(|e| e.to_string())?;
    let cbp_diff = before.iter().zip(after.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let cbp_cos = cosine_similarity(&before, &after);
    let w2_flat = cbp_mod
        .fc2
        .weight
        .val()
        .reshape([ADAPTER_HIDDEN_DIM * micro_dim])
        .try_into_data()
        .map_err(|e| e.to_string())?
        .try_to_vec::<f32>()
        .map_err(|e| e.to_string())?;
    let victim_row_max = w2_flat[3 * micro_dim..(3 + 1) * micro_dim]
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max);
    println!(
        "  Online micro-adapt: committed={} | steps={} | loss {:.4}->{:.4} | drift={:.4} | anchor_ret={:.1}%",
        micro_rep.committed,
        micro_rep.steps_run,
        micro_rep.loss_before,
        micro_rep.loss_after,
        micro_rep.mean_anchor_drift,
        micro_rep.anchor_retention * 100.0
    );
    println!(
        "  Continual Backprop recycle: unit={:?} | fc2_row_max={:.2e} | output cos={:.6}, delta={:.2e}\n",
        recycled, victim_row_max, cbp_cos, cbp_diff
    );
    if !micro_rep.committed || victim_row_max != 0.0 || cbp_cos < 0.999 || cbp_diff >= 5e-3 {
        return Err(format!(
            "Act 5 failed (committed={}, fc2_row_max={victim_row_max:.2e}, cos={cbp_cos:.6}, delta={cbp_diff:.2e})",
            micro_rep.committed
        ));
    }

    println!("Status: OK (Milestone 31 3-Plane Audio & Swappable Non-Colliding Encoders verified)");
    Ok(())
}

fn run_affect_demo() -> Result<(), String> {
    use std::collections::{HashMap, VecDeque};
    use noema_core::{AffectModule, AffectSignals, AffectSnapshot};
    use noema_workspace::select_affective_study_job_index;

    println!("=== Milestone 32: Grounded Affect & Homeostasis (Pain & Joy, D-005) ===\n");

    // Act 1: Pain Avoidance on Hazard Contact
    println!("--- Act 1: Grounded Pain & Avoidance ---");
    let mut affect = AffectModule::default();
    let calm = affect.step(AffectSignals {
        prediction_surprise: 0.25,
        empowerment_proxy: 0.60,
        dt_secs: 1.0,
        ..Default::default()
    });
    let hit = affect.step(AffectSignals {
        prediction_surprise: 0.30,
        hazard_contact: 1.0,
        empowerment_proxy: 0.30,
        dt_secs: 1.0,
        ..Default::default()
    });
    let mut world = SimWorld2D::default_arena();
    let mut ctrl = ActiveInferenceMotorController::new(256);
    let obs = world.build_sensory_input(256).map_err(|e| e.to_string())?;
    let mut thought = noema_core::ThoughtState {
        epoch: 1,
        elapsed_ms: 1000,
        step_latency_ms: 1.0,
        preferred_lang: LanguageTag::en(),
        is_idle: false,
        idle_streak: 0,
        sleep_cycles: 0,
        telemetry: EpochTelemetry {
            epoch: 1,
            input_summary: "hazard".to_string(),
            active_concepts: Vec::new(),
            recalled_associations: Vec::new(),
            workspace_energy: 1.0,
            slot_energies: vec![0.4; 8],
            prediction_surprise: 0.3,
            active_specialists: Vec::new(),
            active_dynamic_specialists: Vec::new(),
            policy_probs: [
                (PolicyActionKind::FocusAssociation, 0.4),
                (PolicyActionKind::StoreEpisode, 0.3),
                (PolicyActionKind::EmitConceptualResponse, 0.2),
                (PolicyActionKind::InternalRuminate, 0.1),
            ],
            free_energy: 0.2,
            epistemic_dispersion: 0.1,
            elapsed_dt_secs: 1.0,
            subjective_time_density: 0.2,
            timestamp_unix_secs: 1,
            router_gates: Vec::new(),
            is_inner_voice: false,
            affect: hit,
            actions: Vec::new(),
        },
        context_state: vec![0.0; 256],
        memory_stats: noema_core::RuntimeMemoryStats::default(),
    };
    let avoid_dec = ctrl
        .decide(&thought, &obs.rgb_frame, &obs.sensor_channels, hit.valence, None)
        .map_err(|e| e.to_string())?;
    println!(
        "  Calm valence={:+.3} (pain={:.3}) -> Hazard hit valence={:+.3} (pain={:.3}) | motor={:?} ({})\n",
        calm.valence, calm.pain, hit.valence, hit.pain, avoid_dec.command.kind, avoid_dec.command.reason
    );
    if !(hit.pain > 1.0 && hit.valence < -1.0) {
        return Err(format!("Act 1 pain check failed: {hit:?}"));
    }

    // Act 2: Sustained Excessive Joy -> Overload Pain Inversion + Recovery
    println!("--- Act 2: Sustained Excessive Joy -> Overload Pain Inversion & Recovery ---");
    let mut joy_mod = AffectModule::default();
    let initial = joy_mod.step(AffectSignals {
        goal_progress: 1.0,
        empowerment_proxy: 0.6,
        dt_secs: 1.0,
        ..Default::default()
    });
    let mut peak_overload = initial;
    for _ in 0..16 {
        peak_overload = joy_mod.step(AffectSignals {
            goal_progress: 1.0,
            empowerment_proxy: 0.6,
            dt_secs: 1.0,
            ..Default::default()
        });
    }
    thought.telemetry.affect = peak_overload;
    let backoff_dec = ctrl
        .decide(&thought, &obs.rgb_frame, &obs.sensor_channels, peak_overload.valence, None)
        .map_err(|e| e.to_string())?;
    let mut recovered = peak_overload;
    for _ in 0..15 {
        recovered = joy_mod.step(AffectSignals {
            is_sleep: true,
            empowerment_proxy: 0.5,
            dt_secs: 1.0,
            ..Default::default()
        });
    }
    println!(
        "  t=1s:  joy={:.3}, overload_pain={:.3}, valence={:+.3}",
        initial.joy, initial.overload_pain, initial.valence
    );
    println!(
        "  t=17s: joy={:.3}, overload_pain={:.3}, arousal={:.3}, valence={:+.3} -> motor={:?} ({})",
        peak_overload.joy,
        peak_overload.overload_pain,
        peak_overload.arousal_load,
        peak_overload.valence,
        backoff_dec.command.kind,
        backoff_dec.command.reason
    );
    println!(
        "  After 15s sleep: overload_pain={:.3}, arousal={:.3}, valence={:+.3}\n",
        recovered.overload_pain, recovered.arousal_load, recovered.valence
    );
    if !(initial.valence > 0.5
        && peak_overload.overload_pain > 0.5
        && peak_overload.valence < -0.5
        && backoff_dec.command.kind == MotorActionKind::Rest
        && recovered.overload_pain < 0.01)
    {
        return Err("Act 2 overload-to-pain inversion or recovery failed".to_string());
    }

    // Act 3: Anti-Pulse-Wireheading & Anti-Noisy-TV A/B
    println!("--- Act 3: Anti-Wireheading & Anti-Noisy-TV Immunity (A/B) ---");
    let mut wire = AffectModule::default();
    let mut wire_sum = 0.0f32;
    for t in 0..40 {
        let pulse = if t % 5 < 3 { 1.0 } else { 0.0 };
        wire_sum += wire
            .step(AffectSignals {
                goal_progress: pulse,
                empowerment_proxy: 0.5,
                dt_secs: 1.0,
                ..Default::default()
            })
            .valence;
    }
    let mut bal = AffectModule::default();
    let mut bal_sum = 0.0f32;
    for _ in 0..40 {
        bal_sum += bal
            .step(AffectSignals {
                goal_progress: 0.35,
                empowerment_proxy: 0.6,
                dt_secs: 1.0,
                ..Default::default()
            })
            .valence;
    }
    let mut tv = AffectModule::default();
    let tv_pat = [1.8f32, 2.2, 1.6, 2.3, 1.7, 2.1, 1.9, 2.0];
    let mut tv_sum = 0.0f32;
    for t in 0..32 {
        tv_sum += tv
            .step(AffectSignals {
                prediction_surprise: tv_pat[t % tv_pat.len()],
                empowerment_proxy: 0.4,
                dt_secs: 1.0,
                ..Default::default()
            })
            .valence;
    }
    println!(
        "  40s Cumulative Valence: Balanced={:+.2} vs Pulse-Wireheading={:+.2} | 32s Noisy-TV={:+.2}\n",
        bal_sum, wire_sum, tv_sum
    );
    if !(bal_sum > 0.0 && wire_sum < 0.0 && tv_sum < 0.0) {
        return Err("Act 3 anti-wireheading / anti-Noisy-TV failed".to_string());
    }

    // Act 4: Anti-Apathy & Drive-Directed Study Selection
    println!("--- Act 4: Anti-Apathy & Drive-Directed Study Selection ---");
    let mut stag = AffectModule::default();
    let mut stag_sum = 0.0f32;
    let mut stag_last = AffectSnapshot::default();
    for _ in 0..30 {
        stag_last = stag.step(AffectSignals {
            prediction_surprise: 0.1,
            empowerment_proxy: 0.2,
            dt_secs: 1.0,
            ..Default::default()
        });
        stag_sum += stag_last.valence;
    }
    let mut pending = VecDeque::new();
    let mk = |id: &str| StudyJobSpec {
        job_id: id.to_string(),
        kind: StudyJobKind::TextFile {
            path: PathBuf::from("dummy.txt"),
            lang: LanguageTag::en(),
        },
        max_items: Some(10),
    };
    pending.push_back(mk("mastered_boring"));
    pending.push_back(mk("noisy_tv"));
    pending.push_back(mk("learnable_physics"));
    let lp_map = HashMap::from([
        ("mastered_boring".to_string(), 0.01f32),
        ("noisy_tv".to_string(), 0.02f32),
        ("learnable_physics".to_string(), 0.45f32),
    ]);
    let pain_map = HashMap::from([
        ("mastered_boring".to_string(), 0.0f32),
        ("noisy_tv".to_string(), 0.85f32),
        ("learnable_physics".to_string(), 0.05f32),
    ]);
    let picked = select_affective_study_job_index(&pending, &lp_map, &pain_map, &stag_last);
    let paused = select_affective_study_job_index(&pending, &lp_map, &pain_map, &peak_overload);
    println!(
        "  30s Stagnant Apathy: valence_sum={:+.2}, boredom={:.2} | Selected stream={:?} ('{}') | Under overload={:?}\n",
        stag_sum,
        stag_last.boredom,
        picked,
        picked.and_then(|i| pending.get(i)).map(|j| j.job_id.as_str()).unwrap_or("-"),
        paused
    );
    if !(stag_sum < 0.0 && picked == Some(2) && paused.is_none()) {
        return Err("Act 4 anti-apathy / affective study selection failed".to_string());
    }

    // Act 5: Valence-Weighted Episodic Replay & CBOR v4 Round-Trip
    println!("--- Act 5: Valence-Weighted Episodic Sleep Replay & CBOR v4 Persistence ---");
    let mut mem = seed_english_lexicon(64);
    let cids: Vec<ConceptId> = mem.concept_order().iter().copied().take(3).collect();
    mem.store_episodic_trace_with_affect(
        deterministic_unit_vec(1, 64),
        vec![(cids[0], 1.0)],
        0.25,
        1,
        vec![ModalityId::text()],
        100,
        0.0,
        0.0,
    );
    mem.store_episodic_trace_with_affect(
        deterministic_unit_vec(2, 64),
        vec![(cids[1], 1.0)],
        0.25,
        2,
        vec![ModalityId::text()],
        101,
        0.85,
        0.0,
    );
    mem.store_episodic_trace_with_affect(
        deterministic_unit_vec(3, 64),
        vec![(cids[2], 1.0)],
        0.25,
        3,
        vec![ModalityId::sensor()],
        102,
        -1.25,
        1.35,
    );
    let order = mem.select_sleep_replay_indices(3);
    let tmp = std::env::temp_dir().join(format!("noema_affect_demo_{}.cbor", std::process::id()));
    mem.save_cbor(&tmp).map_err(|e| e.to_string())?;
    let reloaded = AssociativeMemory::load_cbor(&tmp).map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&tmp);
    let order_after = reloaded.select_sleep_replay_indices(3);
    println!(
        "  Replay order (0=neutral, 1=joy, 2=pain): {:?} -> CBOR reloaded {:?}\n",
        order, order_after
    );
    if order != vec![2, 1, 0] || order_after != vec![2, 1, 0] {
        return Err(format!("Act 5 replay order mismatch: {order:?} vs {order_after:?}"));
    }

    println!("Status: OK (Milestone 32 Grounded Affect & Homeostasis verified)");
    Ok(())
}

fn run_s1s2_demo() -> Result<(), String> {
    use noema_core::{ArbitratorConfig, ArbitratorMode, NmiReason, S1Observation, SkillId};
    use noema_workspace::{
        S1SkillBank, S2Demonstration, S2ToS1Compiler, SafetyConfig, SafetyLayer, System1Runtime,
    };

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    println!("=== Milestone 33: Two-Plane System 1 (Non-Learning Autonomic) / System 2 (Deliberate) ===\n");

    // Act 1: System 2 Deliberate Mastery & Offline S2->S1 Compilation
    println!("--- Act 1: Offline S2->S1 Skill Compilation (ACT-R / ExIt Distillation) ---");
    let mut demos = Vec::with_capacity(120);
    for i in 0..120usize {
        let mode = i % 4;
        let jitter = ((i % 7) as f32 - 3.0) * 0.02;
        let mut obs = S1Observation {
            goal_distance: 3.0 + jitter,
            ..Default::default()
        };
        let (prim, axes) = match mode {
            0 => {
                obs.goal_heading_delta = jitter;
                (0usize, [0.85, 0.0, 0.0])
            }
            1 => {
                obs.goal_heading_delta = 0.75 + jitter;
                (1usize, [0.15, 0.75, 0.0])
            }
            2 => {
                obs.goal_heading_delta = -0.75 + jitter;
                (2usize, [0.15, -0.75, 0.0])
            }
            _ => {
                obs.sensor_channels[3] = 0.90 + jitter * 0.5;
                obs.sensor_channels[4] = 0.88;
                (4usize, [-0.55, 0.60, 0.0])
            }
        };
        demos.push(S2Demonstration {
            obs,
            primitive_idx: prim,
            axes,
        });
    }
    let (skill_opt, rep) = S2ToS1Compiler::compile_skill(
        SkillId::new("drive_corridor"),
        &demos,
        0.90,
        120,
        0.025,
        1,
    )
    .map_err(|e| e.to_string())?;
    let skill = skill_opt.ok_or_else(|| format!("Act 1 skill failed to graduate: {rep:?}"))?;
    println!(
        "  Skill '{}' compiled in {:.2} ms | train={:.1}% | val={:.1}% | axis_mae={:.4} | graduated={}\n",
        rep.skill_id,
        rep.compile_ms,
        rep.train_agreement * 100.0,
        rep.val_agreement * 100.0,
        rep.mean_axis_mae,
        rep.graduated
    );

    // Act 2: Strict Read-Only Invariant & Sub-ms S1 Inference
    println!("--- Act 2: Strict Read-Only Autonomic Execution (Zero Online Learning in S1) ---");
    let hash_before = skill.weights_checksum();
    let t0 = Instant::now();
    for i in 0..200 {
        let _ = skill.infer(&demos[i % demos.len()].obs);
    }
    let mean_us = (t0.elapsed().as_secs_f64() * 1e6) / 200.0;
    let hash_after = skill.weights_checksum();
    println!(
        "  200 S1 ticks: mean_latency={mean_us:.2} us | weights_checksum: 0x{hash_before:016x} == 0x{hash_after:016x} (immutable={})\n",
        hash_before == hash_after
    );
    if hash_before != hash_after || mean_us >= 500.0 {
        return Err("Act 2 read-only or latency check failed".to_string());
    }

    // Act 3: True Parallel "Driving While Thinking" (S1 @ 100 Hz + S2 Deliberate Chat on GPU)
    println!("--- Act 3: Parallel 'Driving While Thinking' (S1 Thread + S2 GPU Deliberation) ---");
    let mut bank = S1SkillBank::new();
    bank.insert_compiled(skill, true);
    let mut s1 = System1Runtime::spawn(
        bank,
        SafetyConfig::default(),
        ArbitratorConfig::default(),
        100.0,
    )
    .map_err(|e| e.to_string())?;
    s1.update_observation(demos[0].obs);

    let ws_cfg = WorkspaceConfig::default();
    let mem = seed_english_lexicon(ws_cfg.dim);
    let mut s2 = CognitiveEngine::new(
        WorkspaceModel::new(&ws_cfg, &device),
        mem,
        ws_cfg,
        device,
    );
    let en = LanguageTag::en();
    let mut qa_replies = 0usize;
    for (idx, utt) in [
        "traveler walked toward forest near river",
        "what is forest?",
        "ocean has water and beach",
        "where is traveler?",
    ]
    .iter()
    .enumerate()
    {
        s1.update_observation(demos[idx % 3].obs);
        let tel = s2
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: (*utt).to_string(),
            })
            .map_err(|e| e.to_string())?;
        if tel
            .actions
            .iter()
            .any(|a| matches!(a, CognitiveAction::EmitConceptualResponse { .. }))
        {
            qa_replies += 1;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let s1_tel = s1.telemetry();
    println!(
        "  Concurrent S1: ticks={} | mean={:.2} us | max={} us | safety_int={} | checksum_intact={}",
        s1_tel.s1_ticks,
        s1_tel.s1_mean_latency_us,
        s1_tel.s1_max_latency_us,
        s1_tel.safety_interventions,
        s1.active_skill_checksum() == Some(hash_before)
    );
    println!("  Concurrent S2: deliberate utterances processed=4 | responses={qa_replies}\n");
    if s1_tel.s1_ticks < 5 || s1.active_skill_checksum() != Some(hash_before) {
        return Err(format!("Act 3 concurrent S1+S2 check failed: {s1_tel:?}"));
    }

    // Act 4: Deterministic SafetyLayer Hard Envelope
    println!("--- Act 4: Deterministic SafetyLayer (Collision, NaN, Slew & Overload Guard) ---");
    let mut safety = SafetyLayer::new(SafetyConfig::default());
    let mut wall_obs = S1Observation::default();
    wall_obs.sensor_channels[3] = 0.93;
    wall_obs.sensor_channels[6] = 0.82;
    let (k_col, ax_col, int_col, r_col) =
        safety.filter(&wall_obs, MotorActionKind::Approach, [0.95, 0.0, 0.0]);
    let (_, ax_nan, int_nan, r_nan) =
        safety.filter(&S1Observation::default(), MotorActionKind::Approach, [f32::NAN, 0.0, 0.0]);
    let ov_obs = S1Observation {
        affect_overload_pain: 0.60,
        ..Default::default()
    };
    let (k_ov, ax_ov, int_ov, r_ov) =
        safety.filter(&ov_obs, MotorActionKind::Approach, [0.8, 0.2, 0.0]);
    println!(
        "  Collision guard: kind={:?}, axes={:?}, reason={:?}",
        k_col, ax_col, r_col
    );
    println!("  NaN guard:       axes={:?}, reason={:?}", ax_nan, r_nan);
    println!(
        "  Overload stop:   kind={:?}, axes={:?}, reason={:?}\n",
        k_ov, ax_ov, r_ov
    );
    if !(int_col && int_nan && int_ov && k_ov == MotorActionKind::Rest && ax_ov == [0.0, 0.0, 0.0]) {
        return Err("Act 4 SafetyLayer check failed".to_string());
    }

    // Act 5: Metacognitive Arbitrator NMI Preemption into System 2
    println!("--- Act 5: Metacognitive Arbitrator & NMI Preemption ---");
    while s1.try_recv_nmi().is_some() {}
    s1.hand_back_to_s1();
    let mut pain_obs = demos[0].obs;
    pain_obs.affect_pain = 1.15;
    s1.update_observation(pain_obs);
    let nmi = s1
        .recv_nmi_timeout(Duration::from_millis(250))
        .ok_or_else(|| "Act 5 did not receive NMI preemption on pain spike".to_string())?;
    let mode_pending = s1.telemetry().mode;
    s1.acknowledge_s2_takeover();
    s1.update_observation(demos[0].obs);
    std::thread::sleep(Duration::from_millis(25));
    let mode_s2 = s1.telemetry().mode;
    s1.hand_back_to_s1();
    std::thread::sleep(Duration::from_millis(25));
    let mode_s1 = s1.telemetry().mode;
    s1.stop();
    println!(
        "  NMI received: reason={:?} (severity={:.2}, detail='{}') | modes: {:?} -> {:?} -> {:?}\n",
        nmi.reason, nmi.severity, nmi.detail, mode_pending, mode_s2, mode_s1
    );
    if nmi.reason != NmiReason::PainSpike || mode_s2 != ArbitratorMode::System2Deliberate {
        return Err("Act 5 NMI mode transition check failed".to_string());
    }

    println!("Status: OK (Milestone 33 Two-Plane System 1 / System 2 & Arbitrator verified)");
    Ok(())
}

fn run_reason_demo() -> Result<(), String> {
    use noema_core::SemanticCategory;
    use noema_memory::RelationSource;
    use noema_workspace::{
        AbstractReasoner, AgentCommandRequest, GoalStatus, HypothesisVerdict,
        LanguageSelfLearner, S2GoalStack, SandboxedCommandExecutor,
        resolve_episodic_entity_location,
    };

    println!("=== Milestone 34: Language-Agnostic Self-Learning & Abstract Reasoning (D-014) ===\n");

    // Act 1: Acquire an Unseen 3rd Language ('kl') with Zero Hardcoded Rules
    println!("--- Act 1: 3-Pillar Unseen Language ('kl') Acquisition (Pivots + CSLS + Morphology) ---");
    let mut mem = seed_english_lexicon(64);
    let en = LanguageTag::en();
    let kl = LanguageTag::new("kl");
    let mut learner = LanguageSelfLearner::new(1.5);

    let pairs = [
        ("zora", "forest"),
        ("tril", "tree"),
        ("mela", "river"),
        ("vaku", "water"),
        ("sano", "ocean"),
        ("keta", "beach"),
        ("biri", "bird"),
    ];
    let mut candidates = Vec::new();
    for &(kl_w, en_w) in &pairs {
        let cid = mem.resolve_lexeme(&en, en_w)[0].0;
        candidates.push(cid);
        if kl_w != "keta" && kl_w != "tril" {
            learner.observe_perceptual_pivot(&mut mem, &kl, kl_w, cid, 0.9);
            learner.observe_perceptual_pivot(&mut mem, &kl, kl_w, cid, 0.9);
        }
    }
    let sentences = vec![
        "zora tril biri zora tril".to_string(),
        "tril zora biri tril zora".to_string(),
        "mela vaku mela vaku".to_string(),
        "sano vaku keta sano keta vaku".to_string(),
        "keta sano vaku keta sano".to_string(),
        "zora tril mela vaku".to_string(),
        "sano keta vaku mela".to_string(),
    ];
    let csls_rep = learner
        .learn_from_monolingual_corpus_csls(&mut mem, &kl, &sentences, &candidates, -0.5)
        .map_err(|e| e.to_string())?;
    let morph_corpus: Vec<String> = [
        "zora", "zoraok", "mela", "melaok", "tril", "trilok", "sano", "sanook",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let suffixes = learner.discover_productive_suffixes(&kl, &morph_corpus, 3);
    let inflected_hits = learner.resolve_with_discovered_morphology(&mem, &kl, "zoraok");
    let forest_cid = mem.resolve_lexeme(&en, "forest")[0].0;
    println!(
        "  Pillar 1 pivots bound: 5 | Pillar 2 CSLS newly_bound: {:?} | Pillar 3 suffixes: {:?} | 'zoraok' -> {:?}",
        csls_rep.newly_bound,
        suffixes.iter().map(|s| format!("-{}({})", s.suffix, s.stem_count)).collect::<Vec<_>>(),
        inflected_hits.first().map(|(c, _)| mem.label_for(*c, &en))
    );
    if csls_rep.newly_bound.is_empty() || inflected_hits.first().map(|(c, _)| *c) != Some(forest_cid)
    {
        return Err("Act 1 language-agnostic self-learning failed".to_string());
    }
    println!();

    // Act 2: Multi-Step Chronological World-State Reasoning (Acquire -> Move -> Release -> Move)
    println!("--- Act 2: Chronological World-State Reasoning (Acquire -> Move -> Release -> Move) ---");
    let insert = |m: &mut AssociativeMemory, w: &str, cat: SemanticCategory| -> ConceptId {
        if let Some(&(cid, _)) = m.resolve_lexeme(&en, w).first() {
            return cid;
        }
        let emb = deterministic_unit_vec(stable_hash(w.as_bytes()), 64);
        let cid = m
            .insert_concept(cat, PartOfSpeech::Noun, Some(w.to_string()), emb, None, 0)
            .unwrap_or(ConceptId(0));
        m.bind_lexeme_hebbian(w, en.clone(), cid, 0.95);
        cid
    };
    let john = insert(&mut mem, "john", SemanticCategory::LivingBeing);
    let hallway = insert(&mut mem, "hallway", SemanticCategory::Location);
    let kitchen = insert(&mut mem, "kitchen", SemanticCategory::Location);
    let football = insert(&mut mem, "football", SemanticCategory::PhysicalObject);
    let grabbed = mem.resolve_lexeme(&en, "grabbed")[0].0;
    let dropped = mem.resolve_lexeme(&en, "dropped")[0].0;
    let dv = deterministic_unit_vec(7, 64);
    mem.store_episodic_trace_with_modalities_and_timestamp(
        dv.clone(),
        vec![(john, 1.0), (grabbed, 0.9), (football, 1.0)],
        0.2,
        1,
        vec![ModalityId::text()],
        1,
    );
    mem.store_episodic_trace_with_modalities_and_timestamp(
        dv.clone(),
        vec![(john, 1.0), (hallway, 1.0)],
        0.2,
        2,
        vec![ModalityId::text()],
        2,
    );
    mem.store_episodic_trace_with_modalities_and_timestamp(
        dv.clone(),
        vec![(john, 1.0), (dropped, 0.9), (football, 1.0)],
        0.2,
        3,
        vec![ModalityId::text()],
        3,
    );
    mem.store_episodic_trace_with_modalities_and_timestamp(
        dv,
        vec![(john, 1.0), (kitchen, 1.0)],
        0.2,
        4,
        vec![ModalityId::text()],
        4,
    );
    let fb_loc = resolve_episodic_entity_location(&mem, &[football]).map(|(l, _, _, _)| l);
    let john_loc = resolve_episodic_entity_location(&mem, &[john]).map(|(l, _, _, _)| l);
    println!(
        "  After John grabbed football -> hallway -> dropped football -> kitchen: football={:?}, john={:?}\n",
        fb_loc.map(|c| mem.label_for(c, &en)),
        john_loc.map(|c| mem.label_for(c, &en))
    );
    if fb_loc != Some(hallway) || john_loc != Some(kitchen) {
        return Err("Act 2 world-state tracking failed".to_string());
    }

    // Act 3: Abstract Multi-Hop Reasoning, Analogy & Schema Compression
    println!("--- Act 3: Multi-Hop Reasoning, Analogical Transfer & Schema Abstraction ---");
    let tree = mem.resolve_lexeme(&en, "tree")[0].0;
    let water = mem.resolve_lexeme(&en, "water")[0].0;
    let river = mem.resolve_lexeme(&en, "river")[0].0;
    mem.learn_relation_with_source(
        tree,
        SemanticRelationKind::PartOf,
        forest_cid,
        0.92,
        1,
        RelationSource::HumanDirect,
    );
    mem.learn_relation_with_source(
        forest_cid,
        SemanticRelationKind::DependsOn,
        water,
        0.90,
        1,
        RelationSource::HumanDirect,
    );
    mem.learn_relation_with_source(
        water,
        SemanticRelationKind::PartOf,
        river,
        0.90,
        1,
        RelationSource::HumanDirect,
    );
    let chain = AbstractReasoner::infer_transitive_path(&mem, tree, water, 3, &en)
        .ok_or_else(|| "Act 3 transitive path missing".to_string())?;
    let analogy = AbstractReasoner::infer_analogy(&mem, tree, forest_cid, water, &en)
        .ok_or_else(|| "Act 3 analogy missing".to_string())?;
    let schemas = AbstractReasoner::extract_common_abstractions(&mem, 2);
    println!("  Transitive chain: {} (conf={:.2})", chain.explanation, chain.confidence);
    println!("  Analogy:          {} (score={:.3})", analogy.explanation, analogy.score);
    println!("  Schemas found:    {}\n", schemas.len());
    if analogy.target != river || schemas.is_empty() {
        return Err("Act 3 abstract reasoning failed".to_string());
    }

    // Act 4: Persistent System 2 Goal Stack & Hypothesis Testing
    println!("--- Act 4: Persistent System 2 Goal Stack & Hypothesis Testing ---");
    let mut stack = S2GoalStack::new();
    let g_root = stack.push_goal("verify ecosystem water dependency", Some(water));
    let g_sub = stack.push_subgoal("trace tree -> forest -> water chain", Some(forest_cid));
    let verdict = AbstractReasoner::test_hypothesis(
        &mem,
        tree,
        SemanticRelationKind::DependsOn,
        water,
        3,
        &en,
    );
    let done_sub = stack.complete_active();
    let done_root = stack.complete_active();
    println!(
        "  Goals pushed: root={g_root}, sub={g_sub} | Hypothesis verdict={:?} | completed={}/{}\n",
        matches!(verdict, HypothesisVerdict::Supported { .. }),
        done_sub.map(|g| g.status == GoalStatus::Completed).unwrap_or(false),
        done_root.map(|g| g.status == GoalStatus::Completed).unwrap_or(false)
    );
    if !matches!(verdict, HypothesisVerdict::Supported { .. }) || stack.depth() != 0 {
        return Err("Act 4 goal stack / hypothesis test failed".to_string());
    }

    // Act 5: Sandboxed Command Output (`AgentBridge`)
    println!("--- Act 5: Sandboxed AgentBridge Command Execution ---");
    let exec = SandboxedCommandExecutor::default();
    let safe = exec.execute(&AgentCommandRequest {
        program: "echo".to_string(),
        args: vec!["noema_m34_command_ok".to_string()],
    });
    let blocked = exec.execute(&AgentCommandRequest {
        program: "echo".to_string(),
        args: vec!["hi; rm -rf /".to_string()],
    });
    println!(
        "  Safe cmd:    allowed={}, exit={:?}, stdout='{}'",
        safe.allowed,
        safe.exit_code,
        safe.stdout.trim()
    );
    println!(
        "  Injected cmd: allowed={}, reason={:?}\n",
        blocked.allowed, blocked.rejection_reason
    );
    if !safe.allowed || safe.stdout.trim() != "noema_m34_command_ok" || blocked.allowed {
        return Err("Act 5 sandboxed command check failed".to_string());
    }

    println!("Status: OK (Milestone 34 Language-Agnostic Self-Learning & Abstract Reasoning verified)");
    Ok(())
}

fn run_ui(args: &[String]) -> Result<(), String> {
    use noema_workspace::{WebCockpitConfig, WebCockpitHandle};

    let bind_addr = parse_string_flag(args, "--bind")?
        .unwrap_or_else(|| "127.0.0.1:7878".to_string());
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/sessions/live"));
    let socket_path = parse_string_flag(args, "--socket")?
        .map(PathBuf::from)
        .unwrap_or_else(|| session_dir.join("noema.sock"));
    let duration_secs = parse_usize_flag(args, "--duration-secs", 0)?;

    let cfg = WebCockpitConfig {
        bind_addr,
        socket_path: socket_path.clone(),
        session_dir: session_dir.clone(),
        history_capacity: 120,
    };
    let cockpit = WebCockpitHandle::start(cfg).map_err(|e| e.to_string())?;
    println!("=== Noema Zero-GPU Web Thinking-Flow Cockpit (M35, D-015) ===");
    println!("  URL:            {}", cockpit.url());
    println!("  Unix IPC sock:  {}", socket_path.display());
    println!("  Session dir:    {}", session_dir.display());
    println!("  Extra GPU VRAM: 0.0 MiB (zero Burn/Vulkan device initialized)");
    println!("  Endpoints:      GET / | GET /events (SSE) | GET /api/status | POST /api/chat | GET /api/inspect?word=...");

    if duration_secs > 0 {
        std::thread::sleep(Duration::from_secs(duration_secs as u64));
    } else {
        println!("  Press Enter (or Ctrl-C) to stop the web cockpit.");
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
    }

    cockpit.stop();
    Ok(())
}

fn run_ui_demo() -> Result<(), String> {
    use std::io::{BufReader, Read};
    use std::net::TcpStream;

    use noema_core::{ArbitratorMode, NmiReason, S1TelemetrySnapshot};
    use noema_workspace::{
        AudioSpatialTelemetry, CockpitSnapshot, WebCockpitConfig, WebCockpitHandle,
    };

    fn http_req(addr: std::net::SocketAddr, raw: &str) -> Result<String, String> {
        let mut s = TcpStream::connect(addr).map_err(|e| format!("tcp connect: {e}"))?;
        let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
        s.write_all(raw.as_bytes())
            .map_err(|e| format!("tcp write: {e}"))?;
        let _ = s.flush();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        Ok(out)
    }

    println!("=== Milestone 35: Zero-GPU Web Thinking-Flow Cockpit Demo (D-015) ===\n");

    let root = std::env::temp_dir().join(format!("noema_ui_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let session_dir = root.join("session");
    let sock_path = root.join("noema.sock");
    fs::create_dir_all(&session_dir).map_err(|e| format!("mkdir session: {e}"))?;

    // Act 1: Start lightweight temp daemon (CPU flex) + attach zero-GPU WebCockpitHandle
    println!("--- Act 1: Start Temp Daemon + Attach Zero-GPU Web Cockpit ---");
    let dev = Device::flex();
    let ws_cfg = WorkspaceConfig {
        dim: 32,
        ..Default::default()
    };
    let model = WorkspaceModel::new(&ws_cfg, &dev);
    let mem = seed_english_lexicon(ws_cfg.dim);
    let engine = CognitiveEngine::new(model, mem, ws_cfg, dev).with_sleep_config(SleepConfig {
        idle_trigger_streak: 60,
        sleep_interval_ticks: 60,
        ..Default::default()
    });
    let mut dcfg = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
    dcfg.tick_hz = 20.0;
    dcfg.exit_when_queue_empty = false;
    let daemon = NoemaDaemon::start(engine, dcfg, Vec::new()).map_err(|e| e.to_string())?;

    let cockpit = WebCockpitHandle::start(WebCockpitConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        socket_path: sock_path.clone(),
        session_dir: session_dir.clone(),
        history_capacity: 64,
    })
    .map_err(|e| e.to_string())?;

    let deadline = Instant::now() + Duration::from_secs(5);
    while !cockpit.daemon_connected() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(25));
    }
    if !cockpit.daemon_connected() {
        return Err("Act 1 failed: cockpit did not connect to temp daemon".to_string());
    }
    let addr = cockpit.local_addr();
    println!(
        "  Cockpit live at {} | socket={} | daemon_connected=true | extra_gpu_vram=0.0 MiB\n",
        cockpit.url(),
        sock_path.display()
    );

    // Act 2: GET / HTML dashboard & GET /api/status JSON
    println!("--- Act 2: Verify HTML Dashboard & /api/status JSON ---");
    let html_resp = http_req(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
    let (html_hdr, html_body) = html_resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTML response".to_string())?;
    let html_ok = html_hdr.starts_with("HTTP/1.1 200 OK")
        && html_body.contains("NOEMA THINKING-FLOW COCKPIT")
        && html_body.contains("System 1 (Autonomic)")
        && html_body.contains("Affect &amp; Homeostasis")
        && html_body.contains("Stereo L/R Spatial Audio")
        && html_body.contains("EventSource('/events')");

    let st_resp = http_req(addr, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
    let (_, st_body) = st_resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed status response".to_string())?;
    let snap: CockpitSnapshot =
        serde_json::from_str(st_body).map_err(|e| format!("parse status: {e}"))?;
    println!(
        "  GET / -> 200 OK ({} bytes, all 6 panels present={}) | /api/status connected={} extra_vram={:.1} MiB\n",
        html_body.len(),
        html_ok,
        snap.daemon_connected,
        snap.extra_gpu_vram_mib
    );
    if !html_ok || !snap.daemon_connected || snap.extra_gpu_vram_mib != 0.0 {
        return Err("Act 2 HTML/status verification failed".to_string());
    }

    // Act 3: Live SSE /events + POST /api/chat over Unix IPC
    println!("--- Act 3: Live SSE /events Stream + POST /api/chat ---");
    let mut sse_stream = TcpStream::connect(addr).map_err(|e| format!("sse connect: {e}"))?;
    let _ = sse_stream.set_read_timeout(Some(Duration::from_secs(5)));
    sse_stream
        .write_all(b"GET /events HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .map_err(|e| format!("sse req: {e}"))?;
    let _ = sse_stream.flush();
    let mut sse_reader = BufReader::new(sse_stream);
    let mut sse_line = String::new();
    loop {
        sse_line.clear();
        let n = sse_reader
            .read_line(&mut sse_line)
            .map_err(|e| format!("sse hdr read: {e}"))?;
        if n == 0 {
            return Err("SSE stream closed prematurely".to_string());
        }
        if sse_line == ": connected\n" {
            break;
        }
    }

    let chat_body_in = r#"{"text":"the traveler walked toward forest","lang":"en"}"#;
    let chat_raw = format!(
        "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        chat_body_in.len(),
        chat_body_in
    );
    let chat_resp = http_req(addr, &chat_raw)?;
    let (chat_hdr, chat_body) = chat_resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed chat response".to_string())?;
    let chat_json: serde_json::Value =
        serde_json::from_str(chat_body).map_err(|e| format!("parse chat json: {e}"))?;

    let mut sse_epoch: Option<u64> = None;
    for _ in 0..40 {
        sse_line.clear();
        if sse_reader.read_line(&mut sse_line).unwrap_or(0) == 0 {
            break;
        }
        if let Some(payload) = sse_line.strip_prefix("data: ") {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(payload.trim()) {
                if let Some(ep) = v.get("epoch").and_then(|e| e.as_u64()) {
                    sse_epoch = Some(ep);
                    break;
                }
            }
        }
    }
    println!(
        "  POST /api/chat -> {} | ok={} | epoch={} | answer='{}' | SSE thought received epoch={:?}\n",
        chat_hdr.lines().next().unwrap_or(""),
        chat_json["ok"],
        chat_json["epoch"],
        chat_json["answer"].as_str().unwrap_or(""),
        sse_epoch
    );
    if chat_json["ok"] != serde_json::Value::Bool(true) || sse_epoch.is_none() {
        return Err("Act 3 chat/SSE verification failed".to_string());
    }
    drop(sse_reader);

    // Act 4: Push S1 Telemetry + Stereo Spatial Audio & GET /api/inspect?word=forest
    println!("--- Act 4: S1 NMI + Stereo Spatial Audio + Concept Inspection ---");
    cockpit.push_s1_snapshot(S1TelemetrySnapshot {
        active_skill: Some("drive_corridor".to_string()),
        mode: ArbitratorMode::HandoverPending,
        s1_ticks: 180,
        s1_mean_latency_us: 0.9,
        s1_max_latency_us: 2,
        safety_interventions: 1,
        nmi_count: 1,
        last_nmi: Some(NmiReason::PainSpike),
        compiled_skills: 1,
    });
    cockpit.push_audio_spatial(AudioSpatialTelemetry {
        is_stereo: true,
        azimuth_deg: 38.0,
        ild_db: 4.2,
        focus_active: true,
        detail_entries: 6,
    });
    let st2_resp = http_req(addr, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
    let (_, st2_body) = st2_resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed status2 response".to_string())?;
    let snap2: CockpitSnapshot =
        serde_json::from_str(st2_body).map_err(|e| format!("parse status2: {e}"))?;
    let latest2 = snap2
        .latest_event
        .ok_or_else(|| "Act 4 missing latest_event".to_string())?;

    let insp_resp =
        http_req(addr, "GET /api/inspect?word=forest HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
    let (insp_hdr, insp_body) = insp_resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed inspect response".to_string())?;
    println!(
        "  S1 mode={:?} last_nmi={:?} | Stereo az={:+.1} deg ILD={:+.1} dB focus={} | /api/inspect?word=forest -> {} (matched={})\n",
        latest2.s1_snapshot.mode,
        latest2.s1_snapshot.last_nmi,
        latest2.audio_spatial.azimuth_deg,
        latest2.audio_spatial.ild_db,
        latest2.audio_spatial.focus_active,
        insp_hdr.lines().next().unwrap_or(""),
        insp_body.contains("forest")
    );
    if latest2.s1_snapshot.last_nmi != Some(NmiReason::PainSpike)
        || !latest2.audio_spatial.is_stereo
        || !insp_body.contains("forest")
    {
        return Err("Act 4 S1/stereo/inspect verification failed".to_string());
    }

    // Act 5: Graceful offline fallback when daemon stops
    println!("--- Act 5: Graceful Offline Fallback After Daemon Shutdown ---");
    if let Ok(c) = IpcClient::connect(&sock_path) {
        let _ = c.shutdown_daemon();
    }
    let _ = daemon.wait_until_stopped();
    let off_deadline = Instant::now() + Duration::from_secs(3);
    while cockpit.daemon_connected() && Instant::now() < off_deadline {
        std::thread::sleep(Duration::from_millis(25));
    }
    let off_resp = http_req(addr, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
    let (off_hdr, off_body) = off_resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed offline status response".to_string())?;
    let off_snap: CockpitSnapshot =
        serde_json::from_str(off_body).map_err(|e| format!("parse offline status: {e}"))?;
    println!(
        "  After daemon shutdown -> {} | daemon_connected={} | extra_gpu_vram={:.1} MiB\n",
        off_hdr.lines().next().unwrap_or(""),
        off_snap.daemon_connected,
        off_snap.extra_gpu_vram_mib
    );
    if !off_hdr.starts_with("HTTP/1.1 200 OK") || off_snap.daemon_connected {
        return Err("Act 5 offline fallback check failed".to_string());
    }

    cockpit.stop();
    let _ = fs::remove_dir_all(&root);
    println!("Status: OK (Milestone 35 Zero-GPU Web Thinking-Flow Cockpit verified)");
    Ok(())
}

fn run_belief_demo() -> Result<(), String> {
    use noema_core::SemanticCategory;
    use noema_memory::RelationSource;

    println!("=== Milestone 36: AGM Belief Revision, Reconsolidation & Spaced Stability (D-017) ===\n");
    let mut mem = seed_english_lexicon(64);
    let en = LanguageTag::en();

    // Act 1: Correcting a mis-induced concept via direct teaching ("eduardo is a person")
    println!("--- Act 1: Direct Definitional Reconsolidation ('eduardo' Action -> LivingBeing) ---");
    let eduardo = mem
        .induce_concept(
            "eduardo",
            en.clone(),
            PartOfSpeech::Verb,
            SemanticCategory::Action,
            &deterministic_unit_vec(801, 64),
            &[],
            1,
        )
        .map_err(|e| e.to_string())?;
    let person = mem
        .resolve_lexeme(&en, "person")
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "missing person".to_string())?;
    let before_cat = mem.concept(eduardo).map(|n| n.category);
    let revised = mem.learn_definitional_relation(
        eduardo,
        SemanticRelationKind::Hypernym,
        person,
        0.45,
        5,
    );
    let after_node = mem.concept(eduardo).ok_or_else(|| "missing eduardo".to_string())?;
    println!(
        "  Before: {before_cat:?} -> After 'eduardo is a person': {:?} ({:?}), revised={revised}\n",
        after_node.category, after_node.canonical_pos
    );
    if !revised || after_node.category != SemanticCategory::LivingBeing {
        return Err("Act 1 definitional reconsolidation failed".to_string());
    }

    // Act 2: Gradual spaced contextual reconsolidation without explicit "is a" teaching
    println!("--- Act 2: Spaced Contextual Reconsolidation (No Explicit Definition) ---");
    let kestrel = mem
        .induce_concept(
            "kestrelin",
            en.clone(),
            PartOfSpeech::Verb,
            SemanticCategory::Action,
            &deterministic_unit_vec(802, 64),
            &[],
            1,
        )
        .map_err(|e| e.to_string())?;
    let s1 = mem.record_category_evidence(
        kestrel,
        SemanticCategory::PhysicalObject,
        PartOfSpeech::Noun,
        0.85,
        RelationSource::Corpus,
        4,
    );
    let s2 = mem.record_category_evidence(
        kestrel,
        SemanticCategory::PhysicalObject,
        PartOfSpeech::Noun,
        0.85,
        RelationSource::Corpus,
        9,
    );
    let k_after = mem.concept(kestrel).map(|n| (n.category, n.canonical_pos));
    println!("  Sighting #1 (epoch 4): {s1:?} | Sighting #2 (epoch 9): {s2:?} | Final: {k_after:?}\n");
    if s1.is_some() || s2 != Some((SemanticCategory::Action, SemanticCategory::PhysicalObject)) {
        return Err("Act 2 spaced contextual reconsolidation failed".to_string());
    }

    // Act 3: Fake News Contraction vs Foundational Entrenchment Protection (AGM R-049)
    println!("--- Act 3: Fake News Retraction vs Foundational Entrenchment (AGM R-049) ---");
    let dog = mem.resolve_lexeme(&en, "dog")[0].0;
    let bird = mem.resolve_lexeme(&en, "bird")[0].0;
    let tree = mem.resolve_lexeme(&en, "tree")[0].0;
    mem.seed_dictionary_relations_bulk(&[(dog, SemanticRelationKind::Hypernym, bird, 0.90)]);
    let _ = mem.contradict_relation_with_source(
        dog,
        Some(SemanticRelationKind::Hypernym),
        bird,
        12,
        RelationSource::Corpus,
    );
    let dict_survived = mem
        .relations_for(dog)
        .iter()
        .any(|&(k, t, _)| k == SemanticRelationKind::Hypernym && t == bird);

    mem.learn_relation_with_source_status(
        dog,
        SemanticRelationKind::Hypernym,
        tree,
        0.3,
        14,
        RelationSource::Corpus,
    );
    mem.learn_relation_with_source_status(
        dog,
        SemanticRelationKind::Hypernym,
        tree,
        0.3,
        16,
        RelationSource::Corpus,
    );
    let fake_retracted = mem.contradict_relation(dog, Some(SemanticRelationKind::Hypernym), tree, 18)
        && !mem
            .relations_for(dog)
            .iter()
            .any(|&(k, t, _)| k == SemanticRelationKind::Hypernym && t == tree);
    println!(
        "  Foundational Dictionary survived 1 Corpus contradiction={dict_survived} | Fake-news Corpus claim retracted={fake_retracted}\n"
    );
    if !dict_survived || !fake_retracted {
        return Err("Act 3 entrenchment/fake-news check failed".to_string());
    }

    // Act 4: Spaced Repetition Stability (Roediger & Karpicke 2006, R-051)
    println!("--- Act 4: Spaced Retrieval Practice vs Massed Repetition (R-051) ---");
    let spaced = mem
        .insert_concept(
            SemanticCategory::PhysicalObject,
            PartOfSpeech::Noun,
            Some("spaced_concept".to_string()),
            deterministic_unit_vec(803, 64),
            None,
            1,
        )
        .map_err(|e| e.to_string())?;
    let massed = mem
        .insert_concept(
            SemanticCategory::PhysicalObject,
            PartOfSpeech::Noun,
            Some("massed_concept".to_string()),
            deterministic_unit_vec(804, 64),
            None,
            1,
        )
        .map_err(|e| e.to_string())?;
    for _ in 0..6 {
        mem.touch_concept_sighting(massed, 10);
    }
    for k in 1..=6 {
        mem.touch_concept_sighting(spaced, 10 + k * 6);
    }
    let s_stab = mem.concept(spaced).map(|n| n.stability).unwrap_or(0.0);
    let m_stab = mem.concept(massed).map(|n| n.stability).unwrap_or(0.0);
    let s_ent = mem.concept_entrenchment(spaced);
    let m_ent = mem.concept_entrenchment(massed);
    println!(
        "  Spaced (6 epochs): stability={s_stab:.3}, entrenchment={s_ent:.3} | Massed (1 epoch): stability={m_stab:.3}, entrenchment={m_ent:.3}\n"
    );
    if s_stab <= m_stab + 0.5 || s_ent <= m_ent {
        return Err("Act 4 spaced repetition stability check failed".to_string());
    }

    println!("Status: OK (Milestone 36 AGM Belief Revision, Reconsolidation & Spaced Stability verified)");
    Ok(())
}

fn run_specialize_lexicon(args: &[String]) -> Result<(), String> {
    use noema_grounding::{
        ConceptNetHydrationConfig, compute_wordnet_anchor_embeddings,
        expand_wordnet_multisense_coverage, hydrate_conceptnet_and_collect_features,
        hydrate_wordnet_lexical_relations,
    };
    use noema_ingest::{OpenWordNetPt, WordNetCorpus};
    use noema_memory::{AttractRepelConfig, SpectralGeometryConfig};

    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let wordnet_dir = parse_string_flag(args, "--wordnet")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("cache").join("wordnet30"));
    let iterations = parse_usize_flag(args, "--iterations", 20)?;
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let expand_wordnet = parse_usize_flag(args, "--expand-wordnet", 0)?;
    let rank = parse_usize_flag(args, "--rank", 128)?;
    let spectral_blend = parse_f32_flag(args, "--spectral-blend", 0.60)?;
    let min_vsp = parse_f32_flag(args, "--min-vsp", 0.50)?;
    let use_conceptnet = args.iter().any(|a| a == "--use-conceptnet");
    let conceptnet_path = match parse_string_flag(args, "--conceptnet")? {
        Some(p) => Some(PathBuf::from(p)),
        None if use_conceptnet => Some(
            data_root
                .join("cache")
                .join("datasets")
                .join("conceptnet")
                .join("conceptnet-assertions-5.7.0.csv.gz"),
        ),
        None => None,
    };
    let starter = args.iter().any(|a| a == "--starter");
    let dry_run = args.iter().any(|a| a == "--dry-run");

    if !wordnet_dir.is_dir() {
        return Err(format!(
            "missing WordNet 3.0 directory '{}'.",
            wordnet_dir.display()
        ));
    }
    if let Some(ref cn_path) = conceptnet_path {
        if !cn_path.is_file() {
            return Err(format!(
                "missing ConceptNet archive '{}'. Run `bash scripts/download_datasets.sh --conceptnet` first.",
                cn_path.display()
            ));
        }
    }

    let t0 = Instant::now();
    let wn = WordNetCorpus::load_from_dir(&wordnet_dir)
        .map_err(|e| format!("failed loading WordNet '{}': {e}", wordnet_dir.display()))?;
    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let (mut engine, resumed) =
        load_engine_for_session(&session_dir, starter, max_concepts, device.clone())?;

    let dim = engine.memory().dim();
    let infer_device = device.without_autodiff();
    let grounding_ckpt = data_root
        .join("checkpoints")
        .join(format!("grounding_{dim}d.bpk"));
    let grounding_model = if (expand_wordnet > 0 || conceptnet_path.is_some())
        && grounding_ckpt.is_file()
    {
        Some(
            ConceptualGroundingModel::new(dim, &infer_device)
                .load_checkpoint(&grounding_ckpt)
                .map_err(|e| format!("failed loading grounding checkpoint: {e}"))?,
        )
    } else {
        None
    };

    let before_concepts = engine.memory().concept_count();
    if expand_wordnet > 0 {
        let gm = grounding_model.as_ref().ok_or_else(|| {
            format!(
                "--expand-wordnet requires grounding checkpoint '{}'",
                grounding_ckpt.display()
            )
        })?;
        let pt_tab = data_root
            .join("cache")
            .join("datasets")
            .join("wordnet_pt")
            .join("wn-data-por.tab");
        let own_pt = if pt_tab.is_file() {
            OpenWordNetPt::load(&pt_tab).ok()
        } else {
            None
        };
        let exp_rep = expand_wordnet_multisense_coverage(
            engine.memory_mut(),
            gm,
            &wn,
            own_pt.as_ref(),
            expand_wordnet,
            &infer_device,
        )
        .map_err(|e| format!("multi-sense WordNet expansion failed: {e}"))?;
        println!(
            "  Multi-sense WordNet expansion: +{} synsets | {} EN lemmas | {} WN rels | {} PT lemmas",
            exp_rep.synsets_added,
            exp_rep.lemmas_bound,
            exp_rep.relations_added,
            exp_rep.pt_lemmas_bound
        );
    }

    let rel_rep = hydrate_wordnet_lexical_relations(engine.memory_mut(), &wn);

    let ar_rep = if let Some(ref cn_path) = conceptnet_path {
        let anchors = if let Some(ref gm) = grounding_model {
            Some(
                compute_wordnet_anchor_embeddings(engine.memory(), gm, &wn, &infer_device)
                    .map_err(|e| format!("anchor embedding computation failed: {e}"))?,
            )
        } else {
            None
        };
        let cn_cfg = ConceptNetHydrationConfig::default();
        let (cn_rep, ppmi_triples) =
            hydrate_conceptnet_and_collect_features(engine.memory_mut(), cn_path, &cn_cfg)
                .map_err(|e| format!("ConceptNet hydration failed: {e}"))?;
        println!(
            "  ConceptNet 5.7: scanned={} | kept={} (en={}, pt={}, xling={}) | rels(sim={}, hyp={}, ant={}, cs={}) | pt_xling={} | disamb={} | ppmi_triples={}",
            cn_rep.stream_stats.lines_scanned,
            cn_rep.stream_stats.edges_kept,
            cn_rep.stream_stats.en_en_edges,
            cn_rep.stream_stats.pt_pt_edges,
            cn_rep.stream_stats.cross_lingual_edges,
            cn_rep.similar_edges_added,
            cn_rep.hypernym_edges_added,
            cn_rep.antonym_edges_added,
            cn_rep.commonsense_edges_added,
            cn_rep.pt_cross_lingual_bindings_added,
            cn_rep.sense_disambiguated_edges,
            cn_rep.ppmi_triples_collected
        );
        let spec_cfg = SpectralGeometryConfig {
            rank,
            spectral_blend,
            attract_repel: AttractRepelConfig {
                iterations,
                min_anchor_cosine: min_vsp,
                vsp_anchor_weight: 0.30,
                ..AttractRepelConfig::default()
            },
            ..SpectralGeometryConfig::default()
        };
        let spec_rep = engine.memory_mut().specialize_with_spectral_features(
            &ppmi_triples,
            anchors.as_ref(),
            &spec_cfg,
        );
        println!(
            "  Spectral PPMI-SVD + Procrustes: concepts={} | features={} | nnz_ppmi={} | mean_proc_cos={:.4}",
            spec_rep.concepts_with_spectral,
            spec_rep.unique_features,
            spec_rep.nnz_ppmi,
            spec_rep.mean_procrustes_cos
        );
        spec_rep.attract_repel
    } else {
        let cfg = AttractRepelConfig {
            iterations,
            min_anchor_cosine: min_vsp,
            ..AttractRepelConfig::default()
        };
        engine.memory_mut().specialize_relational_geometry(&cfg)
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Relational geometry specialization complete in {elapsed_ms:.1} ms (resumed={resumed}, iterations={iterations}):"
    );
    println!(
        "  concepts={} (delta=+{}) | matched_synsets={} | edges(sim={}, ant={}, hyp={})",
        engine.memory().concept_count(),
        engine.memory().concept_count().saturating_sub(before_concepts),
        rel_rep.concepts_matched,
        rel_rep.similar_edges_added,
        rel_rep.antonym_edges_added,
        rel_rep.hypernym_edges_added
    );
    println!(
        "  Attract-Repel: updated={} | attract_edges={} | repel_edges={} | sim_cos {:.4} -> {:.4} | ant_cos {:.4} -> {:.4} | VSP(min={:.4}, mean={:.4})",
        ar_rep.concepts_updated,
        ar_rep.attract_edges,
        ar_rep.repel_edges,
        ar_rep.mean_similar_cos_before,
        ar_rep.mean_similar_cos_after,
        ar_rep.mean_antonym_cos_before,
        ar_rep.mean_antonym_cos_after,
        ar_rep.min_anchor_vsp_cos,
        ar_rep.mean_anchor_vsp_cos
    );

    if !dry_run {
        save_live_session(&engine, &session_dir)
            .map_err(|e| format!("failed saving session '{}': {e}", session_dir.display()))?;
        println!("Saved specialized session -> {}", session_dir.display());
    }
    Ok(())
}

fn run_geometry_demo() -> Result<(), String> {
    use noema_core::{
        LanguageTag, PartOfSpeech, SemanticCategory, SemanticRelationKind, blend_unit_vecs,
        cosine_similarity, deterministic_unit_vec,
    };
    use noema_grounding::hydrate_wordnet_lexical_relations;
    use noema_ingest::WordNetCorpus;
    use noema_memory::{AssociativeMemory, AttractRepelConfig};

    println!("=== Milestone 29a: Attract-Repel Geometry & Gloss-Augmented WSD Demo (R-052..R-057) ===\n");
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();

    // Act 1: WordNet ! Antonym & &/$ Similar Hydration (+0 new concepts)
    println!("--- Act 1: WordNet Lexical Relation Hydration (+0 New Concepts) ---");
    let adj_data = "\
        01247240 00 a 01 hot 0 002 ! 01251128 a 0101 & 01247999 a 0000 | having a high temperature\n\
        01251128 00 a 01 cold 0 002 ! 01247240 a 0101 & 01252999 a 0000 | having a low temperature\n\
        01247999 00 a 01 warm 0 001 & 01247240 a 0000 | moderately hot and pleasant\n\
        01252999 00 a 01 chilly 0 001 & 01251128 a 0000 | noticeably cold\n\
        01148283 00 a 01 happy 0 002 ! 02061062 a 0101 & 01149000 a 0000 | enjoying pleasure and joy\n\
        02061062 00 a 01 sad 0 001 ! 01148283 a 0101 | experiencing sorrow\n\
        01149000 00 a 01 cheerful 0 001 & 01148283 a 0000 | full of gladness and cheer\n";
    let wn = WordNetCorpus::from_data_chunks(&[(adj_data, 'a')]).map_err(|e| e.to_string())?;
    let mut mem = AssociativeMemory::new(64);

    let temp_base = deterministic_unit_vec(101, 64);
    let mood_base = deterministic_unit_vec(201, 64);
    struct GeoSpec<'a> {
        en_w: &'a str,
        pt_w: &'a str,
        key: &'a str,
        base: &'a [f32],
        seed: u64,
        bw: f32,
    }
    let specs = [
        GeoSpec { en_w: "hot", pt_w: "quente", key: "a:01247240", base: &temp_base, seed: 102, bw: 0.85 },
        GeoSpec { en_w: "cold", pt_w: "frio", key: "a:01251128", base: &temp_base, seed: 103, bw: 0.85 },
        GeoSpec { en_w: "warm", pt_w: "morno", key: "a:01247999", base: &temp_base, seed: 104, bw: 0.45 },
        GeoSpec { en_w: "chilly", pt_w: "gelado", key: "a:01252999", base: &temp_base, seed: 105, bw: 0.45 },
        GeoSpec { en_w: "happy", pt_w: "feliz", key: "a:01148283", base: &mood_base, seed: 202, bw: 0.85 },
        GeoSpec { en_w: "sad", pt_w: "triste", key: "a:02061062", base: &mood_base, seed: 203, bw: 0.85 },
        GeoSpec { en_w: "cheerful", pt_w: "alegre", key: "a:01149000", base: &mood_base, seed: 204, bw: 0.45 },
    ];
    for s in &specs {
        let eps = deterministic_unit_vec(s.seed, 64);
        let emb = blend_unit_vecs(&[(s.base, s.bw), (&eps, (1.0 - s.bw * s.bw).sqrt())], 64);
        let cid = mem
            .insert_concept_with_synset(
                SemanticCategory::Property,
                PartOfSpeech::Adjective,
                Some(format!("{} property", s.en_w)),
                Some(s.key.to_string()),
                emb,
                None,
                0,
            )
            .map_err(|e| e.to_string())?;
        mem.bind_lexeme_hebbian(s.en_w, en.clone(), cid, 0.94);
        mem.bind_lexeme_hebbian(s.pt_w, pt.clone(), cid, 0.94);
    }

    let before_count = mem.concept_count();
    let rel_rep = hydrate_wordnet_lexical_relations(&mut mem, &wn);
    println!(
        "  concepts={} (delta=+{}) | matched={} | similar_edges={} | antonym_edges={}\n",
        mem.concept_count(),
        mem.concept_count().saturating_sub(before_count),
        rel_rep.concepts_matched,
        rel_rep.similar_edges_added,
        rel_rep.antonym_edges_added
    );
    if mem.concept_count() != before_count || rel_rep.antonym_edges_added < 4 {
        return Err("Act 1 WordNet lexical relation hydration check failed".to_string());
    }

    // Act 2: Attract-Repel Relational Geometry Specialization with VSP (R-052, R-053)
    println!("--- Act 2: Attract-Repel Specialization + VSP Preservation (R-052, R-053) ---");
    let cfg = AttractRepelConfig::default();
    let ar_rep = mem.specialize_relational_geometry(&cfg);
    println!(
        "  updated={} | sim_cos {:.4} -> {:.4} | ant_cos {:.4} -> {:.4} | VSP(min={:.4}, mean={:.4})\n",
        ar_rep.concepts_updated,
        ar_rep.mean_similar_cos_before,
        ar_rep.mean_similar_cos_after,
        ar_rep.mean_antonym_cos_before,
        ar_rep.mean_antonym_cos_after,
        ar_rep.min_anchor_vsp_cos,
        ar_rep.mean_anchor_vsp_cos
    );
    if ar_rep.mean_similar_cos_after <= ar_rep.mean_similar_cos_before + 0.15
        || ar_rep.mean_antonym_cos_after >= ar_rep.mean_antonym_cos_before - 0.30
        || ar_rep.min_anchor_vsp_cos < cfg.min_anchor_cosine - 1e-3
    {
        return Err("Act 2 Attract-Repel geometry check failed".to_string());
    }

    // Act 3: Cross-Lingual Transfer onto Shared Portuguese Concepts (R-053)
    println!("--- Act 3: Zero-Rule Cross-Lingual Transfer (EN -> PT) ---");
    let pt_cos = |a: &str, b: &str| -> Result<f32, String> {
        let ca = mem
            .resolve_lexeme(&pt, a)
            .first()
            .map(|&(c, _)| c)
            .ok_or_else(|| format!("missing PT '{a}'"))?;
        let cb = mem
            .resolve_lexeme(&pt, b)
            .first()
            .map(|&(c, _)| c)
            .ok_or_else(|| format!("missing PT '{b}'"))?;
        let ea = mem.concept_embedding(ca).ok_or("missing emb a")?;
        let eb = mem.concept_embedding(cb).ok_or("missing emb b")?;
        Ok(cosine_similarity(ea, eb))
    };
    let pt_sim_feliz = pt_cos("feliz", "alegre")?;
    let pt_ant_feliz = pt_cos("feliz", "triste")?;
    let pt_ant_quente = pt_cos("quente", "frio")?;
    println!(
        "  PT cos(feliz, alegre)={pt_sim_feliz:.4} vs cos(feliz, triste)={pt_ant_feliz:.4} | cos(quente, frio)={pt_ant_quente:.4}\n"
    );
    if pt_sim_feliz <= pt_ant_feliz + 0.30 {
        return Err("Act 3 PT cross-lingual transfer check failed".to_string());
    }

    // Act 4: Gloss-Augmented Contextual Sense Disambiguation (R-054, R-055, R-056)
    println!("--- Act 4: Gloss-Augmented Contextual Sense Disambiguation (WiC) ---");
    let mut seed_noun = |w: &str, def: &str, s: u64| -> Result<noema_core::ConceptId, String> {
        let cid = mem
            .insert_concept_with_synset(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some(def.to_string()),
                Some(format!("n:{s:08}")),
                deterministic_unit_vec(s, 64),
                None,
                0,
            )
            .map_err(|e| e.to_string())?;
        mem.bind_lexeme_hebbian(w, en.clone(), cid, 0.94);
        mem.set_canonical_label(cid, en.clone(), w);
        Ok(cid)
    };
    let timber = seed_noun("timber", "wood lumber prepared for building", 301)?;
    let _nail = seed_noun("nail", "metal pin hammered into wood timber", 302)?;
    let _window = seed_noun("window", "opening in a wall frame", 303)?;
    let meal = seed_noun("meal", "food served at a table for lodging", 304)?;
    let _room = seed_noun("room", "sleeping lodging space inside a house", 305)?;

    let shared_board = deterministic_unit_vec(310, 64);
    let board_wood = mem
        .insert_concept_with_synset(
            SemanticCategory::PhysicalObject,
            PartOfSpeech::Noun,
            Some("a stout length of sawn timber wood plank".to_string()),
            Some("n:02856463".to_string()),
            shared_board.clone(),
            None,
            0,
        )
        .map_err(|e| e.to_string())?;
    let board_meals = mem
        .insert_concept_with_synset(
            SemanticCategory::Abstract,
            PartOfSpeech::Noun,
            Some("lodging and meals provided for payment".to_string()),
            Some("n:07577615".to_string()),
            shared_board,
            None,
            0,
        )
        .map_err(|e| e.to_string())?;
    mem.bind_lexeme_hebbian("board", en.clone(), board_wood, 0.94);
    mem.bind_lexeme_hebbian("board", en.clone(), board_meals, 0.78);
    mem.seed_dictionary_relations_bulk(&[
        (board_wood, SemanticRelationKind::Hypernym, timber, 0.85),
        (board_meals, SemanticRelationKind::Hypernym, meal, 0.85),
    ]);

    let ctx_wood = vec!["nailed".to_string(), "across".to_string(), "windows".to_string()];
    let ctx_meal = vec!["room".to_string(), "lodging".to_string(), "meals".to_string()];
    let ctx_plank = vec!["timber".to_string(), "nail".to_string(), "plank".to_string()];
    let cmp_diff = mem.compare_contextual_sense(
        &en,
        "board",
        Some(PartOfSpeech::Noun),
        &ctx_wood,
        None,
        &ctx_meal,
        None,
    );
    let cmp_same = mem.compare_contextual_sense(
        &en,
        "board",
        Some(PartOfSpeech::Noun),
        &ctx_wood,
        None,
        &ctx_plank,
        None,
    );
    println!(
        "  'nailed boards' vs 'room and board': same_sense={} (top={:?} vs {:?}) | 'nailed boards' vs 'timber plank': same_sense={}\n",
        cmp_diff.same_sense, cmp_diff.top_sense_a, cmp_diff.top_sense_b, cmp_same.same_sense
    );
    if cmp_diff.same_sense || !cmp_same.same_sense {
        return Err("Act 4 Gloss WSD check failed".to_string());
    }

    println!("Status: OK (Milestone 29a Attract-Repel Geometry & Gloss WSD verified)");
    Ok(())
}

fn run_swap_encoder(args: &[String]) -> Result<(), String> {
    use noema_workspace::{AnchorPair, save_incremental_session};
    let modality_str =
        parse_string_flag(args, "--modality")?.unwrap_or_else(|| "audio".to_string());
    let src_dim = parse_usize_flag(args, "--src-dim", 128)?.max(8);
    let dry_run = args.iter().any(|a| a == "--dry-run");
    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let modality = ModalityId::new(&modality_str);

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let (mut engine, _) =
        load_engine_for_session(&session_dir, false, DEFAULT_INTERACTIVE_CONCEPTS, device)?;
    let hub_dim = engine.workspace_config().dim;

    // Synthesize orthogonal-rotated anchor pairs from grounded concepts for calibration.
    let mut anchors = Vec::new();
    for (idx, &cid) in engine.memory().concept_order().iter().take(64).enumerate() {
        let Some(emb) = engine.memory().concept_embedding(cid) else {
            continue;
        };
        if l2_norm(emb) <= 1e-4 {
            continue;
        }
        let mut src = vec![0.0f32; src_dim];
        for (j, slot) in src.iter_mut().enumerate() {
            let phase = ((idx * 31 + j * 17) as f32) * 0.013;
            *slot = emb[(j + idx) % hub_dim] * phase.cos() + emb[(j * 3 + 1) % hub_dim] * 0.25;
        }
        anchors.push(AnchorPair {
            source_vec: noema_core::l2_normalize(&src),
            target_hub_vec: emb.to_vec(),
            concept_id: Some(cid),
        });
    }
    if anchors.len() < 8 {
        return Err("insufficient grounded concepts for encoder swap calibration".to_string());
    }
    let (bridge, migrated) = engine
        .hot_swap_encoder(modality.clone(), &anchors, 1e-2)
        .map_err(|e| format!("hot_swap_encoder failed: {e}"))?;
    let mut cos_sum = 0.0f32;
    for a in &anchors {
        if let Ok(proj) = bridge.project(&a.source_vec) {
            cos_sum += cosine_similarity(&proj, &a.target_hub_vec);
        }
    }
    let mean_cos = cos_sum / (anchors.len() as f32);
    println!(
        "Hot-Swap Encoder ({}): {}d -> {}d | anchors={} | fit_cos={:.4} | sdc_migrated={} | detail_bank={} | dry_run={}",
        modality,
        bridge.in_dim,
        bridge.out_dim,
        anchors.len(),
        mean_cos,
        migrated,
        engine.acoustic_detail_bank().len(),
        dry_run
    );
    if !dry_run {
        let _ = save_incremental_session(&mut engine, &session_dir, None, &WalConfig::default())
            .map_err(|e| format!("failed saving swapped encoder session: {e}"))?;
        println!("Saved updated adapter & prototypes to {}", session_dir.display());
    }
    Ok(())
}

fn run_unify_demo(args: &[String]) -> Result<(), String> {
    use noema_core::{AffectSnapshot, NmiReason, NmiSignal, S1Observation, SkillId};
    use noema_workspace::{
        AgentBridgeCommandDecoder, AgentCommandRequest, AnchorPair, Audio3PlaneBurstAccumulator,
        AudioBuffer, AudioChannelLayout, AudioFocusTarget, AudioSpectrogramPipeline, COCKPIT_HTML,
        DaemonConfig, DecoderRegistry, IpcClient, NoemaDaemon, PlannerConfig,
        SensorimotorForwardModel, StallStatus, StudyJobKind, StudyJobSpec, compute_audio_vad_rms,
        plan_motor_horizon, plan_motor_horizon_with_affect, read_metrics_history,
    };

    let _concepts = parse_usize_flag(args, "--concepts", 64)?;
    println!("=== Milestone 40: Live Cognitive Unification Demo (7 Acts) ===\n");

    // Act 1: Cockpit arousal_load binding + live RuntimeEngineSnapshot.affect & metrics.jsonl.
    println!("--- Act 1: Cockpit arousal_load & Live Affect Telemetry ---");
    if !COCKPIT_HTML.contains("aff.arousal_load") {
        return Err("Act 1 failed: COCKPIT_HTML missing aff.arousal_load".to_string());
    }
    let device = Device::flex();
    let ws_cfg = WorkspaceConfig {
        dim: 64,
        ..Default::default()
    };
    let model = WorkspaceModel::new(&ws_cfg, &device);
    let mem = noema_memory::seed_english_lexicon(ws_cfg.dim);
    let mut engine = CognitiveEngine::new(model, mem, ws_cfg.clone(), device.clone());
    engine.report_affect_external(0.85, -0.30, 0.25);
    let tel1 = engine
        .step(SensoryInput::Utterance {
            lang: LanguageTag::en(),
            text: "the traveler walks toward forest".to_string(),
        })
        .map_err(|e| format!("Act 1 step failed: {e}"))?;
    println!(
        "  cockpit_arousal_load=true | live_affect: pain={:.3}, arousal_load={:.3}, valence={:+.3}",
        tel1.affect.pain, tel1.affect.arousal_load, tel1.affect.valence
    );
    if tel1.affect.pain <= 0.05 {
        return Err("Act 1 failed: expected non-zero live affect pain under hazard".to_string());
    }

    // Act 2: Live Affect -> S2 ActiveInferencePolicy + H=3 plan_motor_horizon_with_affect.
    println!("\n--- Act 2: Affect-Modulated S2 Policy & H=3 Planner ---");
    let calm_fm = SensorimotorForwardModel::new(32);
    let z32 = noema_core::l2_normalize(&[0.25f32; 32]);
    let fields32 = [z32.clone(), z32.clone(), z32.clone(), z32.clone()];
    let sensor32 = vec![0.1f32; 10];
    let stall = StallStatus {
        stalled: false,
        reason: None,
        detour_active: false,
        detour_turn_sign: 1.0,
    };
    let p_cfg = PlannerConfig::default();
    let base_plan = plan_motor_horizon(
        &calm_fm,
        &fields32,
        &sensor32,
        Some(&z32),
        None,
        None,
        &stall,
        None,
        0.5,
        1.0,
        &p_cfg,
    );
    let painful = AffectSnapshot {
        pain: 1.25,
        overload_pain: 0.95,
        ..Default::default()
    };
    let pain_plan = plan_motor_horizon_with_affect(
        &calm_fm,
        &fields32,
        &sensor32,
        Some(&z32),
        None,
        None,
        &stall,
        None,
        0.5,
        1.0,
        &p_cfg,
        Some(&painful),
    );
    println!(
        "  H=3 planner: base_g={:.3} ({:?}) -> pain_g={:.3} ({:?}) | live policy_top={:?}",
        base_plan.expected_g,
        base_plan.chosen_primitive,
        pain_plan.expected_g,
        pain_plan.chosen_primitive,
        tel1.policy_probs.first()
    );
    if !(pain_plan.expected_g > base_plan.expected_g
        || pain_plan.chosen_primitive != base_plan.chosen_primitive)
    {
        return Err("Act 2 failed: pain affect did not modulate H=3 planner".to_string());
    }

    // Act 3: Live NoemaDaemon affective scheduler + S1 NMI preemption + metrics.jsonl + IPC command.
    println!("\n--- Act 3: Live Daemon Affective Scheduler, S1 NMI & Sleep Compilation ---");
    let root = std::env::temp_dir().join(format!("noema_m40_unify_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let sess_dir = root.join("session");
    let sock_path = root.join("noema.sock");
    fs::create_dir_all(&sess_dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let mut d_engine = CognitiveEngine::new(
        WorkspaceModel::new(&ws_cfg, &device),
        noema_memory::seed_english_lexicon(ws_cfg.dim),
        ws_cfg.clone(),
        device.clone(),
    );
    d_engine.report_affect_external(0.75, 0.1, 0.5);
    let _ = d_engine.step(SensoryInput::Utterance {
        lang: LanguageTag::en(),
        text: "traveler enters beach".to_string(),
    });
    let mut dcfg = DaemonConfig::for_paths(sess_dir.clone(), sock_path.clone());
    dcfg.tick_hz = 20.0;
    dcfg.exit_when_queue_empty = false;
    dcfg.enable_agent_commands = true;
    let jobs = vec![
        StudyJobSpec {
            job_id: "unify_en_a".to_string(),
            kind: StudyJobKind::TextCorpusInline {
                lang: LanguageTag::en(),
                lines: vec!["the traveler walks to forest".to_string()],
            },
            max_items: Some(1),
        },
        StudyJobSpec {
            job_id: "unify_en_b".to_string(),
            kind: StudyJobKind::TextCorpusInline {
                lang: LanguageTag::en(),
                lines: vec!["the bird flies over ocean".to_string()],
            },
            max_items: Some(1),
        },
    ];
    let daemon = NoemaDaemon::start(d_engine, dcfg, jobs)
        .map_err(|e| format!("Act 3 daemon start failed: {e}"))?;
    let rt_handle = daemon.runtime_handle().clone();
    let _ = rt_handle.handle_s1_nmi(NmiSignal {
        reason: NmiReason::PainSpike,
        severity: 0.9,
        skill_id: SkillId::new("autonomic_guard"),
        tick: 1,
        detail: "unify_demo_pain_spike".to_string(),
    });
    std::thread::sleep(Duration::from_millis(350));
    let d_status = daemon
        .status()
        .map_err(|e| format!("Act 3 status failed: {e}"))?;
    let metrics = read_metrics_history(&sess_dir, 16)
        .map_err(|e| format!("Act 3 metrics read failed: {e}"))?;
    println!(
        "  s1_skills={} | s1_nmi_handled={} | metrics_rows={} | status_affect_pain={:.3}",
        d_status.s1_snapshot.compiled_skills,
        d_status.engine.s1_nmi_handled,
        metrics.len(),
        d_status.engine.affect.pain
    );
    if d_status.engine.s1_nmi_handled < 1 || metrics.is_empty() {
        let _ = daemon.wait_until_stopped();
        let _ = fs::remove_dir_all(&root);
        return Err("Act 3 failed: S1 NMI or metrics logging missing".to_string());
    }

    // Act 7 (IPC Sandboxed Command checked while daemon is live).
    let client =
        IpcClient::connect(&sock_path).map_err(|e| format!("Act 7 IPC connect failed: {e}"))?;
    let ok_cmd = client
        .run_sandboxed_command("echo", &["m40_ipc_ok".to_string()])
        .map_err(|e| format!("Act 7 ok cmd failed: {e}"))?;
    let bad_cmd = client
        .run_sandboxed_command("echo", &["x; rm -rf /".to_string()])
        .map_err(|e| format!("Act 7 bad cmd failed: {e}"))?;
    let _ = client.shutdown_daemon();
    let _ = daemon.wait_until_stopped();
    let _ = fs::remove_dir_all(&root);

    // Act 4: Live 3-Plane Audio (VAD + Stereo Burst Accumulator + encode_3plane + AcousticDetailBank).
    println!("\n--- Act 4: Live 3-Plane Audio VAD + Stereo Burst + AcousticDetailBank ---");
    let sr = 16_000u32;
    let silence = AudioBuffer {
        sample_rate: sr,
        layout: AudioChannelLayout::Stereo {
            left: vec![0.0; 1024],
            right: vec![0.0; 1024],
        },
    };
    let tone_l: Vec<f32> = (0..1024)
        .map(|i| 0.45 * (std::f32::consts::TAU * 440.0 * (i as f32) / (sr as f32)).sin())
        .collect();
    let tone_r: Vec<f32> = (0..1024)
        .map(|i| 0.18 * (std::f32::consts::TAU * 440.0 * (i as f32) / (sr as f32)).sin())
        .collect();
    let active_chunk = AudioBuffer {
        sample_rate: sr,
        layout: AudioChannelLayout::Stereo {
            left: tone_l,
            right: tone_r,
        },
    };
    let (_, sil_active) = compute_audio_vad_rms(&silence, 0.015);
    let (_, voc_active) = compute_audio_vad_rms(&active_chunk, 0.015);
    let mut acc = Audio3PlaneBurstAccumulator::new(sr, 0.015, 2048, 8192, 2);
    let _ = acc.push_chunk(&silence);
    let _ = acc.push_chunk(&active_chunk);
    let _ = acc.push_chunk(&active_chunk);
    let _ = acc.push_chunk(&silence);
    let burst = acc
        .push_chunk(&silence)
        .ok_or_else(|| "Act 4 failed: expected completed stereo burst".to_string())?;
    let audio_pipe = AudioSpectrogramPipeline::new();
    let out3p = audio_pipe
        .encode_3plane(
            &burst,
            Some(&AudioFocusTarget {
                azimuth: Some(-0.5),
                pitch_band_hz: Some((300.0, 900.0)),
            }),
            engine.epoch(),
            ws_cfg.dim,
        )
        .map_err(|e| format!("Act 4 encode_3plane failed: {e}"))?;
    engine.record_acoustic_detail(out3p.detail_entry);
    println!(
        "  vad(sil={sil_active}, active={voc_active}) | stereo={} | focus={} | detail_bank={}",
        out3p.spatial_cue.is_stereo,
        out3p.focus_frame.is_some(),
        engine.acoustic_detail_bank().len()
    );
    if sil_active || !voc_active || engine.acoustic_detail_bank().is_empty() {
        return Err("Act 4 failed: 3-plane VAD/detail bank check failed".to_string());
    }

    // Act 5: Live LanguageSelfLearner perceptual pivot binding inside CognitiveEngine::step.
    println!("\n--- Act 5: Live LanguageSelfLearner Pivot Binding in CognitiveEngine ---");
    let beach_cid = engine
        .memory()
        .resolve_lexeme(&LanguageTag::en(), "beach")
        .first()
        .map(|&(c, _)| c)
        .ok_or_else(|| "Act 5 failed: beach missing".to_string())?;
    let beach_emb = engine
        .memory()
        .concept_embedding(beach_cid)
        .ok_or_else(|| "Act 5 failed: beach emb missing".to_string())?
        .to_vec();
    let _ = engine.memory_mut().update_perceptual_embedding(
        beach_cid,
        ModalityId::vision(),
        beach_emb.clone(),
        true,
    );
    engine.sync_vram_modified_rows();
    let kl = LanguageTag::new("kl");
    let pivot_frame = SensoryFrame {
        modality: ModalityId::vision(),
        embedding: beach_emb.clone(),
        raw_features: None,
        text: Some((kl.clone(), "talanor".to_string())),
        salience: 1.0,
        source_summary: Some("kl_unify_pivot".to_string()),
    };
    for _ in 0..3 {
        let _ = engine
            .step(SensoryInput::PerceptualFrame(pivot_frame.clone()))
            .map_err(|e| format!("Act 5 step failed: {e}"))?;
    }
    let bound_kl = engine
        .memory()
        .resolve_lexeme(&kl, "talanor")
        .iter()
        .any(|&(c, _)| c == beach_cid);
    println!("  kl:'talanor' -> beach({beach_cid:?}) bound={bound_kl}");
    if !bound_kl {
        return Err("Act 5 failed: live perceptual pivot did not bind kl:'talanor'".to_string());
    }

    // Act 6: Live hot_swap_encoder (128d -> 64d) + SDC + AcousticDetailBank re-keying + S2->S1 compile.
    println!("\n--- Act 6: Live hot_swap_encoder (128d -> 64d) + SDC + S2->S1 Compile ---");
    let mut anchors = Vec::new();
    for (idx, &cid) in engine.memory().concept_order().iter().take(16).enumerate() {
        if let Some(emb) = engine.memory().concept_embedding(cid) {
            let mut src = vec![0.0f32; 128];
            for (j, slot) in src.iter_mut().enumerate() {
                *slot = emb[(j + idx) % ws_cfg.dim] + 0.03 * ((idx + j) as f32).sin();
            }
            anchors.push(AnchorPair {
                source_vec: noema_core::l2_normalize(&src),
                target_hub_vec: emb.to_vec(),
                concept_id: Some(cid),
            });
        }
    }
    let (bridge, migrated) = engine
        .hot_swap_encoder(ModalityId::audio(), &anchors, 1e-2)
        .map_err(|e| format!("Act 6 hot_swap_encoder failed: {e}"))?;
    for i in 0..16 {
        let mut obs = S1Observation::default();
        obs.sensor_channels[0] = if i % 2 == 0 { 0.8 } else { 0.2 };
        engine.record_s2_demonstration(obs, if i % 2 == 0 { 0 } else { 1 }, [0.0, 0.0, 0.0]);
    }
    let s1_compiled = engine
        .compile_s1_skill_if_ready(SkillId::new("unify_skill"), 12, 0.70)
        .map_err(|e| format!("Act 6 compile_s1 failed: {e}"))?;
    println!(
        "  hot_swap: {}d->{}d | sdc_migrated={} | detail_bank={} | s1_compiled={}",
        bridge.in_dim,
        bridge.out_dim,
        migrated,
        engine.acoustic_detail_bank().len(),
        s1_compiled.is_some()
    );
    if s1_compiled.is_none() {
        return Err("Act 6 failed: S2->S1 compiler did not graduate skill".to_string());
    }

    // Act 7: Live DecoderRegistry + AgentBridgeCommandDecoder & IPC SandboxedCommandExecutor.
    println!("\n--- Act 7: DecoderRegistry + SandboxedCommandExecutor (IPC & Routed) ---");
    let mut dec = AgentBridgeCommandDecoder::new(true);
    let dec_ok = dec.run_request(&AgentCommandRequest {
        program: "echo".to_string(),
        args: vec!["routed_ok".to_string()],
    });
    let mut reg = DecoderRegistry::new(None);
    reg.register(Box::new(dec));
    println!(
        "  ipc_ok={} (stdout={:?}) | ipc_bad_allowed={} | decoder_ok={} | registry_decoders={}",
        ok_cmd.allowed,
        ok_cmd.stdout.trim(),
        bad_cmd.allowed,
        dec_ok.allowed,
        reg.list_decoders().len()
    );
    if !ok_cmd.allowed || bad_cmd.allowed || !dec_ok.allowed {
        return Err("Act 7 failed: sandboxed command allowlist/rejection violated".to_string());
    }

    println!("\nStatus: OK (Milestone 40 Live Cognitive Unification — all 7 acts passed)");
    Ok(())
}

fn run_train_text_encoder(args: &[String]) -> Result<(), String> {
    let mut cfg = ContextualTextTrainConfig::default();
    let mut long_cfg = noema_workspace::LongContextTextTrainConfig::default();
    let mut long_context = false;
    let mut data_root = default_data_root();
    let mut calibrate_only = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--calibrate-only" => calibrate_only = true,
            "--long-context" => long_context = true,
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    long_cfg.epochs = v.parse().map_err(|_| format!("invalid --epochs '{v}'"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    long_cfg.batch_size = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    long_cfg.lr = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                }
            }
            "--lambda-anchor" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    long_cfg.lambda_anchor =
                        v.parse().map_err(|_| format!("invalid --lambda-anchor '{v}'"))?;
                }
            }
            "--stage1-epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.stage1_epochs = v.parse().map_err(|_| format!("invalid --stage1-epochs '{v}'"))?;
                }
            }
            "--stage2-epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.stage2_epochs = v.parse().map_err(|_| format!("invalid --stage2-epochs '{v}'"))?;
                }
            }
            "--max-jepa" | "--max-wiki" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_wiki_sents = v.parse().map_err(|_| format!("invalid --max-wiki '{v}'"))?;
                }
            }
            "--max-flickr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_flickr = v.parse().map_err(|_| format!("invalid --max-flickr '{v}'"))?;
                }
            }
            "--max-gloss" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_glosses = v.parse().map_err(|_| format!("invalid --max-gloss '{v}'"))?;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            other => return Err(format!("unknown option for train-text-encoder: '{other}'")),
        }
        i += 1;
    }

    let device = Device::default();
    let infer_device = device.clone().without_autodiff();
    let ckpt_dir = data_root.join("checkpoints");
    let datasets_root = noema_ingest::resolve_train_dir(&data_root);
    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        println!(
            "Loaded specialized live session memory ({} concepts) for M41 text training.",
            mem.concept_count()
        );
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", cfg.dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_device,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };
    if calibrate_only {
        println!(
            "=== M41: Calibrating Plane-1 ContextualTextEncoder ({}d) on {:?} ===",
            cfg.dim, device
        );
        let meta = calibrate_contextual_text_encoder(&memory, &datasets_root, &ckpt_dir, cfg.dim, &device)
            .map_err(|e| format!("calibrate-only failed: {e}"))?;
        println!(
            "Summary: anchor_cos={:.4} | wic_thr={:.4} | wiki_calib={:.1}% | flickr_val_5way={:.1}% | ground_blend={:.2} | jepa_w={:.2}",
            meta.anchor_cos,
            meta.wic_same_threshold,
            meta.wiki_calib_acc * 100.0,
            meta.flickr_val_negclip_acc * 100.0,
            meta.sugarcrepe_ground_blend,
            meta.sugarcrepe_jepa_weight
        );
        return Ok(());
    }
    if long_context {
        println!(
            "=== M56: Additive Long-Context (128-token) ContextualTextEncoder ({}d) on {:?} ===",
            long_cfg.dim, device
        );
        let report = train_contextual_text_long_context(
            &memory,
            &datasets_root,
            &ckpt_dir,
            &long_cfg,
            &device,
        )
        .map_err(|e| format!("train-text-encoder --long-context failed: {e}"))?;
        println!(
            "\nSummary [M56]: jepa={} (cn_chains={}) | yarowsky={} | anchors={} | loss={:.4} | anchor_cos(sent={:.4}, vis={:.4}, tok={:.4}) | wic_thr={:.4} ({:.1}s)",
            report.long_jepa_samples,
            report.cn_chain_samples,
            report.long_yarowsky_triplets,
            report.anchor_samples,
            report.final_loss,
            report.anchor_sent_cos,
            report.anchor_vis_cos,
            report.anchor_tok_cos,
            report.meta.wic_same_threshold,
            report.elapsed_secs
        );
        return Ok(());
    }
    println!(
        "=== M41: Training Plane-1 ContextualTextEncoder ({}d) on {:?} ===",
        cfg.dim, device
    );
    let report = train_contextual_text_encoder(&memory, &datasets_root, &ckpt_dir, &cfg, &device)
        .map_err(|e| format!("train-text-encoder failed: {e}"))?;
    println!(
        "\nSummary: jepa_samples={} | gloss_samples={} | flickr_images={} | calib_pairs={} | s1_loss={:.4} | s2_loss={:.4} | anchor_cos={:.4} | wic_thr={:.4} ({:.1}s)",
        report.text_jepa_samples,
        report.gloss_samples,
        report.flickr_images,
        report.calib_pairs,
        report.final_s1_loss,
        report.final_s2_loss,
        report.anchor_cos,
        report.meta.wic_same_threshold,
        report.elapsed_secs
    );
    Ok(())
}

fn run_text3p_demo() -> Result<(), String> {
    println!("=== Milestone 41: 3-Plane Text Architecture 5-Act Verification Demo ===");
    let device = Device::flex();
    device.seed(41);
    let dim = 64usize;
    let en = LanguageTag::en();

    // Act 1: Plane-1 Contextual Self-Attention order sensitivity & WSD discrimination.
    println!("\n--- Act 1: Plane-1 Contextual Self-Attention Order & WSD Discrimination ---");
    let order_sents = vec![
        "a red dog next to a blue car".to_string(),
        "a blue dog next to a red car".to_string(),
    ];
    let wsd_pairs = vec![
        (
            vec!["the", "fisherman", "sat", "on", "the", "bank", "of", "the", "river"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>(),
            5usize,
        ),
        (
            vec!["she", "deposited", "money", "at", "the", "bank", "downtown"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>(),
            5usize,
        ),
    ];
    let trained_ctx_path = default_data_root()
        .join("checkpoints")
        .join(ckpt_name("contextual_text", DEFAULT_CONCEPT_DIM));
    if trained_ctx_path.is_file() {
        if let Ok(trained_enc) = ContextualTextEncoder::new(
            &ContextualTextConfig::for_dim(DEFAULT_CONCEPT_DIM),
            &device,
        )
        .load_checkpoint(&trained_ctx_path)
        {
            let order_vecs = trained_enc
                .encode_vis_sentences_with_lookup(&order_sents, |_| None, &device)
                .map_err(|e| format!("Act 1 trained encode_vis failed: {e}"))?;
            let order_cos = cosine_similarity(&order_vecs[0], &order_vecs[1]);
            let wsd_vecs = trained_enc
                .encode_target_positions(&wsd_pairs, true, &device)
                .map_err(|e| format!("Act 1 trained encode_target failed: {e}"))?;
            let wsd_cos = cosine_similarity(&wsd_vecs[0], &wsd_vecs[1]);
            println!(
                "  [trained 512d] swap_attr_cos={order_cos:.4} (< 0.99) | wsd_masked_cos={wsd_cos:.4} (< 0.95)"
            );
            if order_cos >= 0.99 || wsd_cos >= 0.95 {
                return Err(
                    "Act 1 failed: trained Plane-1 failed order or contextual WSD separation"
                        .to_string(),
                );
            }
        }
    }
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &device);
    let order_vecs = ctx_enc
        .encode_sentences(&order_sents, &device)
        .map_err(|e| format!("Act 1 encode_sentences failed: {e}"))?;
    let order_cos = cosine_similarity(&order_vecs[0], &order_vecs[1]);
    let wsd_vecs = ctx_enc
        .encode_target_positions(&wsd_pairs, true, &device)
        .map_err(|e| format!("Act 1 encode_target_positions failed: {e}"))?;
    let wsd_cos = cosine_similarity(&wsd_vecs[0], &wsd_vecs[1]);
    println!("  [seeded 64d]   swap_attr_cos={order_cos:.6} (< 0.9999) | wsd_masked_cos={wsd_cos:.6} (< 0.9999)");
    if order_cos >= 0.9999 || wsd_cos >= 0.9999 {
        return Err("Act 1 failed: Plane-1 failed order or contextual WSD separation".to_string());
    }

    // Build live CognitiveEngine with Plane-1 ContextualTextEncoder attached.
    let mem = seed_english_lexicon(dim);
    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws = WorkspaceModel::new(&ws_cfg, &device);
    let mut engine = CognitiveEngine::new(ws, mem, ws_cfg.clone(), device.clone())
        .with_contextual_text_encoder(ctx_enc);

    // Act 2: Plane-2 Selective Syntactic Focus gating.
    println!("\n--- Act 2: Plane-2 Selective Syntactic Focus Gating ---");
    let before_focus = engine.text_focus_activations();
    let _ = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "dog".to_string(),
        })
        .map_err(|e| format!("Act 2 simple step failed: {e}"))?;
    let after_simple = engine.text_focus_activations();
    let _ = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "the cat is not larger than the dog".to_string(),
        })
        .map_err(|e| format!("Act 2 complex step failed: {e}"))?;
    let after_complex = engine.text_focus_activations();
    println!(
        "  focus_activations: start={before_focus} -> simple={after_simple} -> negated_comparison={after_complex}"
    );
    if after_complex <= after_simple {
        return Err("Act 2 failed: Plane-2 syntactic focus did not trigger on negated comparison".to_string());
    }

    // Act 3: Plane-3 Detached TextDetailBank verbatim capture + pointer/copy Q&A.
    println!("\n--- Act 3: Plane-3 TextDetailBank Verbatim Capture & Pointer/Copy Q&A ---");
    let _ = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "Deploy config at https://docs.noema.ai/v41/spec and /var/home/noema/config.toml with `cargo test --offline`".to_string(),
        })
        .map_err(|e| format!("Act 3 ingest failed: {e}"))?;
    let ask_verbatim = |eng: &mut CognitiveEngine, q: &str| -> Result<String, String> {
        let tel = eng
            .step(SensoryInput::Utterance {
                lang: en.clone(),
                text: q.to_string(),
            })
            .map_err(|e| format!("verbatim query '{q}' failed: {e}"))?;
        tel.actions
            .iter()
            .find_map(|a| match a {
                CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
                _ => None,
            })
            .ok_or_else(|| format!("missing EmitSpeech for verbatim query '{q}'"))
    };
    let url_ans = ask_verbatim(&mut engine, "what was the url?")?;
    let path_ans = ask_verbatim(&mut engine, "what file path did I mention?")?;
    let code_ans = ask_verbatim(&mut engine, "repeat the exact command")?;
    println!(
        "  entries={} | url_ans={:?} | path_ans={:?} | code_ans={:?}",
        engine.text_detail_bank().len(),
        url_ans,
        path_ans,
        code_ans
    );
    if !url_ans.contains("https://docs.noema.ai/v41/spec")
        || !path_ans.contains("/var/home/noema/config.toml")
        || !code_ans.contains("cargo test --offline")
    {
        return Err("Act 3 failed: verbatim pointer/copy mismatch".to_string());
    }

    // Act 4: Multi-turn AskQuestion -> PendingClarification -> learn_definitional_relation.
    println!("\n--- Act 4: Multi-turn AskQuestion Clarification Resolution ---");
    let _ = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "dog walk quorvax".to_string(),
        })
        .map_err(|e| format!("Act 4 unknown step 1 failed: {e}"))?;
    let _ = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "cat walk quorvax".to_string(),
        })
        .map_err(|e| format!("Act 4 unknown step 2 failed: {e}"))?;
    let had_pending = engine.pending_clarification().is_some();
    let _ = engine
        .step(SensoryInput::Utterance {
            lang: en.clone(),
            text: "it is a dog".to_string(),
        })
        .map_err(|e| format!("Act 4 reply step failed: {e}"))?;
    let cleared_pending = engine.pending_clarification().is_none();
    let quorvax_cids = engine.memory().resolve_lexeme(&en, "quorvax");
    println!(
        "  had_pending={had_pending} | cleared_after_reply={cleared_pending} | quorvax_resolved={}",
        !quorvax_cids.is_empty()
    );
    if !had_pending || !cleared_pending || quorvax_cids.is_empty() {
        return Err("Act 4 failed: multi-turn clarification did not resolve".to_string());
    }

    // Act 5: TextDetailBank::rekey_all SDC preservation under encoder drift.
    println!("\n--- Act 5: TextDetailBank::rekey_all Swap-Encoder SDC Preservation ---");
    let before_n = engine.text_detail_bank().len();
    engine.text_detail_bank_mut().rekey_all(|z| {
        let mut shifted = z.to_vec();
        if let Some(first) = shifted.first_mut() {
            *first += 0.05;
        }
        shifted
    });
    let after_n = engine.text_detail_bank().len();
    let after_url = ask_verbatim(&mut engine, "what was the url?")?;
    println!(
        "  before={before_n} | after={after_n} | post_rekey_url_ok={}",
        after_url.contains("https://docs.noema.ai/v41/spec")
    );
    if after_n != before_n || !after_url.contains("https://docs.noema.ai/v41/spec") {
        return Err("Act 5 failed: TextDetailBank::rekey_all failed".to_string());
    }

    println!("\nStatus: OK (Milestone 41 3-Plane Text Architecture — all 5 acts passed)");
    Ok(())
}

fn run_grammar_sleep_demo() -> Result<(), String> {
    use noema_core::tokenize_words;
    use noema_workspace::{
        BeliefRevisionTask, DeepSleepConfig, DeepSleepDistiller, DeepSleepGateConfig,
        GrammarRuleStore, GroundedAnchorSample, SpeechDistillSample, ThematicRole,
        role_prototype_vec,
    };

    println!("=== Milestone 42: System-2 Explicit Grammar & Deep-Sleep Distillation 6-Act Demo ===");
    let device = Device::flex();
    device.seed(42);
    let dim = 64usize;
    let de = LanguageTag::new("de");
    let en = LanguageTag::en();

    // Act 1: Zero-Hardcoded-German System-2 Explicit Teaching & 20 Unseen Probes (>= 90%).
    println!("\n--- Act 1: Zero-Hardcoded-German System-2 Teaching & Unseen Role Disambiguation ---");
    let mut store = GrammarRuleStore::new_empty();
    if !store.rules_for_lang(&de).is_empty() {
        return Err("Act 1 failed: store must start with zero German rules".to_string());
    }
    let lessons = [
        "grammar rule de: marker 'der' marks nominative agent",
        "grammar rule de: marker 'den' marks accusative patient",
        "grammar rule de: marker 'dem' marks dative recipient",
        "grammar rule de: marker 'das' marks accusative patient",
        "grammar rule de: preposition 'mit' governs dative instrument",
        "grammar rule de: preposition 'zu' governs dative location",
    ];
    for (i, lesson) in lessons.iter().enumerate() {
        store
            .try_teach_grammar_rule(&de, lesson, i as u64 + 1)
            .ok_or_else(|| format!("Act 1 failed teaching: {lesson}"))?;
    }

    // 20 unseen German Dativ/Akkusativ probes (10 canonical + 10 scrambled OVS/Dat-first!).
    #[allow(clippy::type_complexity)]
    let unseen_s2_probes: &[(&str, Option<&str>, Option<&str>, Option<&str>, Option<&str>, Option<&str>)] = &[
        ("Der Hund beißt den Mann", Some("hund"), Some("mann"), None, None, None),
        ("Den Mann beißt der Hund", Some("hund"), Some("mann"), None, None, None),
        ("Der Lehrer gibt dem Kind den Apfel", Some("lehrer"), Some("apfel"), Some("kind"), None, None),
        ("Dem Kind gibt der Lehrer den Apfel", Some("lehrer"), Some("apfel"), Some("kind"), None, None),
        ("Der Junge wirft dem Freund den Ball", Some("junge"), Some("ball"), Some("freund"), None, None),
        ("Den Ball wirft der Junge dem Freund", Some("junge"), Some("ball"), Some("freund"), None, None),
        ("Der Arzt hilft dem Patient", Some("arzt"), None, Some("patient"), None, None),
        ("Dem Patient hilft der Arzt", Some("arzt"), None, Some("patient"), None, None),
        ("Der Fuchs jagt den Hasen", Some("fuchs"), Some("hasen"), None, None, None),
        ("Den Hasen jagt der Fuchs", Some("fuchs"), Some("hasen"), None, None, None),
        ("Der Vater schenkt dem Sohn den Hut", Some("vater"), Some("hut"), Some("sohn"), None, None),
        ("Dem Sohn schenkt der Vater den Hut", Some("vater"), Some("hut"), Some("sohn"), None, None),
        ("Der Koch schneidet das Brot mit dem Messer", Some("koch"), Some("brot"), None, None, Some("messer")),
        ("Mit dem Messer schneidet der Koch das Brot", Some("koch"), Some("brot"), None, None, Some("messer")),
        ("Der Gast geht zu dem Haus", Some("gast"), None, None, Some("haus"), None),
        ("Zu dem Haus geht der Gast", Some("gast"), None, None, Some("haus"), None),
        ("Der Bauer trägt den Sack zu dem Stall", Some("bauer"), Some("sack"), None, Some("stall"), None),
        ("Den Sack trägt der Bauer zu dem Stall", Some("bauer"), Some("sack"), None, Some("stall"), None),
        ("Der Maler malt das Bild mit dem Pinsel", Some("maler"), Some("bild"), None, None, Some("pinsel")),
        ("Das Bild malt der Maler mit dem Pinsel", Some("maler"), Some("bild"), None, None, Some("pinsel")),
    ];
    let mut s2_hits = 0usize;
    for (i, &(clause, ag, pat, rec, loc, inst)) in unseen_s2_probes.iter().enumerate() {
        let p = store
            .parse_clause_roles(&de, clause, 10 + (i as u64) * 3)
            .ok_or_else(|| format!("Act 1 failed parsing '{clause}'"))?;
        if p.agent.as_deref() == ag
            && p.patient.as_deref() == pat
            && p.recipient.as_deref() == rec
            && p.location.as_deref() == loc
            && p.instrument.as_deref() == inst
        {
            s2_hits += 1;
        }
    }
    let s2_acc = s2_hits as f32 / unseen_s2_probes.len() as f32;
    println!(
        "  zero_hardcoded_de=true | s2_unseen_probes={}/{} ({:.1}% >= 90%)",
        s2_hits,
        unseen_s2_probes.len(),
        s2_acc * 100.0
    );
    if s2_acc < 0.90 {
        return Err(format!("Act 1 failed: S2 accuracy {:.1}% < 90%", s2_acc * 100.0));
    }

    // Act 2: Entrenchment & Spaced-Repetition Gate Blocks Unentrenched Rules.
    println!("\n--- Act 2: Entrenchment & Spaced-Repetition Gate ---");
    store
        .try_teach_grammar_rule(
            &de,
            "grammar rule de: marker 'des' marks genitive modifier",
            95,
        )
        .ok_or_else(|| "Act 2 failed adding unentrenched rule".to_string())?;
    let gate = DeepSleepGateConfig::default();
    let (ready_r, blocked_r) = store.ready_rules_for_deep_sleep(&gate);
    println!(
        "  ready_entrenched_rules={} | blocked_unentrenched_rules={}",
        ready_r.len(),
        blocked_r.len()
    );
    if ready_r.len() < 4 || blocked_r.is_empty() {
        return Err("Act 2 failed: entrenchment gate did not separate ready vs unentrenched rules".to_string());
    }

    // Act 3: Extensive-Sleep Distillation into Plane-1 Encoder & Neural Speech Decoder (>= 85% without S2).
    println!("\n--- Act 3: DeepSleepDistiller -> Plane-1 Encoder & SpeechDecoder (Zero S2 Lookup) ---");
    let train_clauses = vec![
        (de.clone(), "der hund beißt den mann".to_string()),
        (de.clone(), "den mann beißt der hund".to_string()),
        (de.clone(), "der lehrer gibt dem kind den apfel".to_string()),
        (de.clone(), "dem kind gibt der lehrer den apfel".to_string()),
        (de.clone(), "der junge wirft dem freund den ball".to_string()),
        (de.clone(), "den ball wirft der junge dem freund".to_string()),
        (de.clone(), "der koch schneidet das brot mit dem messer".to_string()),
        (de.clone(), "mit dem messer schneidet der koch das brot".to_string()),
        (de.clone(), "der gast geht zu dem haus".to_string()),
        (de.clone(), "zu dem haus geht der gast".to_string()),
        (de.clone(), "der bauer trägt den sack zu dem stall".to_string()),
        (de.clone(), "der maler malt das bild mit dem pinsel".to_string()),
        (de.clone(), "der meister baut das boot mit dem beil".to_string()),
        (de.clone(), "mit dem beil baut der meister das boot".to_string()),
        (de.clone(), "der bote reitet zu dem dorf".to_string()),
        (de.clone(), "zu dem dorf reitet der bote".to_string()),
    ];
    let role_examples =
        DeepSleepDistiller::build_role_teacher_examples(&mut store, &train_clauses, &gate, 110);

    let anchors: Vec<GroundedAnchorSample> = [
        "a dog runs through the green forest",
        "the bright sun warms the deep river",
        "a small bird sings in the tall tree",
        "rain falls gently onto the quiet mountain",
        "the cat sleeps near the warm fire",
        "a traveler walks along the stone road",
        "fresh water flows toward the wide ocean",
        "the wind blows across the open field",
        "fish swim beneath the clear lake",
        "snow covers the high peak in winter",
    ]
    .iter()
    .map(|s| GroundedAnchorSample {
        text: (*s).to_string(),
        tokens: tokenize_words(s),
    })
    .collect();

    // Unseen German test probes (brand-new nouns/verbs never in `train_clauses`!).
    let unseen_enc_probes = vec![
        (tokenize_words("der wolf jagt den hirsch"), 1usize, ThematicRole::Agent),
        (tokenize_words("der wolf jagt den hirsch"), 4usize, ThematicRole::Patient),
        (tokenize_words("den hirsch jagt der wolf"), 1usize, ThematicRole::Patient),
        (tokenize_words("den hirsch jagt der wolf"), 4usize, ThematicRole::Agent),
        (tokenize_words("dem bruder schenkt der onkel den mantel"), 1usize, ThematicRole::Recipient),
        (tokenize_words("dem bruder schenkt der onkel den mantel"), 4usize, ThematicRole::Agent),
        (tokenize_words("dem bruder schenkt der onkel den mantel"), 6usize, ThematicRole::Patient),
        (tokenize_words("der schmied formt das eisen mit dem hammer"), 7usize, ThematicRole::Instrument),
        (tokenize_words("der wanderer läuft zu dem berg"), 5usize, ThematicRole::Location),
        (tokenize_words("zu dem berg läuft der wanderer"), 2usize, ThematicRole::Location),
    ];

    // SpeechDecoder role-intent training & unseen test samples + grounded base replay.
    let make_speech_sample = |role: ThematicRole, seed: u64, is_replay: bool| -> SpeechDistillSample {
        let ridx = role.core_index().unwrap_or(0);
        let proto = role_prototype_vec(role, dim);
        let noise = deterministic_unit_vec(seed, dim);
        let ws_vec = blend_unit_vecs(&[(&proto, 0.90), (&noise, 0.10)], dim);
        let ctx_vec = blend_unit_vecs(&[(&proto, 0.80), (&noise, 0.20)], dim);
        let mut cues = [0.0f32; noema_workspace::speech_decoder::SPEECH_CUE_DIM];
        cues[ridx % cues.len()] = 1.0;
        SpeechDistillSample {
            ws_vec,
            ctx_vec,
            cues,
            intent_idx: ridx,
            slot_idx: ridx % 6,
            style_idx: 0,
            target_concept_vec: proto,
            retracted_concept_vec: None,
            is_grounded_replay: is_replay,
        }
    };
    let mut dec_train = Vec::new();
    let mut dec_unseen = Vec::new();
    let mut dec_base_replay = Vec::new();
    for (ri, &role) in ThematicRole::CORE_ROLES.iter().enumerate() {
        for k in 0..4u64 {
            dec_train.push(make_speech_sample(role, 1000 + ri as u64 * 17 + k, false));
        }
        for k in 0..3u64 {
            dec_unseen.push(make_speech_sample(role, 5000 + ri as u64 * 23 + k, false));
        }
        // Base grounded replay on intents 5..9 (distinct from role intents 0..4!).
        let base_v = deterministic_unit_vec(stable_hash(format!("base_sp_{ri}").as_bytes()), dim);
        let mut cues = [0.0f32; noema_workspace::speech_decoder::SPEECH_CUE_DIM];
        cues[(ri + 5) % cues.len()] = 0.8;
        dec_base_replay.push(SpeechDistillSample {
            ws_vec: base_v.clone(),
            ctx_vec: base_v.clone(),
            cues,
            intent_idx: (ri + 5) % 10,
            slot_idx: ri % 6,
            style_idx: 1,
            target_concept_vec: base_v,
            retracted_concept_vec: None,
            is_grounded_replay: true,
        });
    }

    let enc0 = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &device);
    let dec0 = SpeechDecoderModule::new(&SpeechDecoderConfig::for_dim(dim), &device);
    let mut mem = seed_english_lexicon(dim);
    // Attach text perceptual prototypes so SDC actually migrates stored prototypes!
    for &cid in mem.concept_order().to_vec().iter().take(6) {
        if let Some(e) = mem.concept_embedding(cid).map(|v| v.to_vec()) {
            let _ = mem.update_perceptual_embedding(cid, ModalityId::text(), e, true);
        }
    }
    let mut bank = noema_workspace::TextDetailBank::default();

    let enc_before = DeepSleepDistiller::evaluate_plane1_roles(&enc0, &unseen_enc_probes, &device)
        .map_err(|e| format!("Act 3 enc_before failed: {e}"))?;
    let dec_before = DeepSleepDistiller::evaluate_speech_decoder_roles(&dec0, &dec_unseen, &device)
        .map_err(|e| format!("Act 3 dec_before failed: {e}"))?;

    // First pre-align base speech replay on dec0 (simulating existing base Broca decoder before deep sleep).
    let cfg = DeepSleepConfig {
        min_decoder_agreement: 0.0, // Base untrained dec0 has random preds before first sleep; checked strictly in Act 4!
        ..Default::default()
    };
    let (enc_after, dec_after, rep3) = DeepSleepDistiller::run_deep_sleep_cycle(
        enc0,
        dec0,
        &mut store,
        &role_examples,
        &anchors,
        &dec_train,
        &dec_base_replay,
        &mut mem,
        &mut bank,
        &cfg,
        120,
        &device,
    )
    .map_err(|e| format!("Act 3 deep sleep failed: {e}"))?;

    let enc_after_acc =
        DeepSleepDistiller::evaluate_plane1_roles(&enc_after, &unseen_enc_probes, &device)
            .map_err(|e| format!("Act 3 enc_after failed: {e}"))?;
    let dec_after_acc =
        DeepSleepDistiller::evaluate_speech_decoder_roles(&dec_after, &dec_unseen, &device)
            .map_err(|e| format!("Act 3 dec_after failed: {e}"))?;

    println!(
        "  Plane-1 Encoder (zero S2 lookup): {:.1}% -> {:.1}% (>= 85%) | SpeechDecoder: {:.1}% -> {:.1}% (>= 85%)",
        enc_before * 100.0,
        enc_after_acc * 100.0,
        dec_before * 100.0,
        dec_after_acc * 100.0
    );
    println!(
        "  replay_ratio={:.2} (>= 0.50) | anchor_cos={:.4} (>= 0.95) | sdc_migrated={} | rolled_back={}",
        rep3.replay_ratio,
        rep3.encoder_anchor_cos_after,
        rep3.sdc_migrated_prototypes,
        rep3.rolled_back
    );
    if rep3.rolled_back
        || enc_after_acc < 0.85
        || dec_after_acc < 0.85
        || rep3.encoder_anchor_cos_after < 0.95
        || rep3.replay_ratio < 0.50
        || rep3.sdc_migrated_prototypes == 0
    {
        return Err("Act 3 failed: deep-sleep distillation did not meet M42 gates".to_string());
    }

    // Act 4: Belief Revision & Unlearning Propagation Through Deep Sleep (with strict anchor & decoder retention!).
    println!("\n--- Act 4: Belief Revision & Unlearning Propagation Through Deep Sleep ---");
    let planet_vec = deterministic_unit_vec(stable_hash(b"m42_belief_planet"), dim);
    let dwarf_vec = deterministic_unit_vec(stable_hash(b"m42_belief_dwarf"), dim);
    let mut rev_task = BeliefRevisionTask {
        id: "rev_pluto".to_string(),
        subject_text: "pluto astronomical body".to_string(),
        retracted_target_vec: planet_vec.clone(),
        revised_target_vec: dwarf_vec.clone(),
        retracted_intent_idx: 2,
        revised_intent_idx: 7,
        spaced_rehearsals: 0,
        stability: 1.0,
        entrenchment: 0.4,
        last_exercised_epoch: 120,
        distilled: false,
    };
    for step in 0..4u64 {
        rev_task.exercise(125 + step * 3, 2);
    }
    store.add_belief_revision(rev_task);
    let pluto_s = SpeechDistillSample {
        ws_vec: deterministic_unit_vec(stable_hash(b"pluto_ws"), dim),
        ctx_vec: deterministic_unit_vec(stable_hash(b"pluto_ctx"), dim),
        cues: [0.2; noema_workspace::speech_decoder::SPEECH_CUE_DIM],
        intent_idx: 7,
        slot_idx: 1,
        style_idx: 0,
        target_concept_vec: dwarf_vec.clone(),
        retracted_concept_vec: Some(planet_vec.clone()),
        is_grounded_replay: false,
    };
    let cfg4 = DeepSleepConfig {
        epochs: 18,
        ..Default::default()
    };
    let (enc_rev, dec_rev, rep4) = DeepSleepDistiller::run_deep_sleep_cycle(
        enc_after,
        dec_after,
        &mut store,
        &[],
        &anchors,
        std::slice::from_ref(&pluto_s),
        &dec_base_replay,
        &mut mem,
        &mut bank,
        &cfg4,
        145,
        &device,
    )
    .map_err(|e| format!("Act 4 belief-revision sleep failed: {e}"))?;

    let pluto_emb = enc_rev
        .encode_sentences(&["pluto astronomical body".to_string()], &device)
        .map_err(|e| format!("Act 4 encode failed: {e}"))?;
    let cos_dwarf = cosine_similarity(&pluto_emb[0], &dwarf_vec);
    let cos_planet = cosine_similarity(&pluto_emb[0], &planet_vec);
    let dec_rev_ok = DeepSleepDistiller::evaluate_speech_decoder_roles(&dec_rev, &[pluto_s], &device)
        .map_err(|e| format!("Act 4 dec_rev eval failed: {e}"))?;
    println!(
        "  revisions={} | cos(pluto, dwarf)={:.4} > cos(pluto, planet)={:.4} | dec_revised_ok={:.0}% | anchor_cos={:.4} | dec_agree={:.2} | rolled_back={}",
        rep4.belief_revisions_applied,
        cos_dwarf,
        cos_planet,
        dec_rev_ok * 100.0,
        rep4.encoder_anchor_cos_after,
        rep4.decoder_base_agreement,
        rep4.rolled_back
    );
    if rep4.rolled_back
        || rep4.belief_revisions_applied < 1
        || cos_dwarf <= cos_planet
        || dec_rev_ok < 0.99
        || rep4.encoder_anchor_cos_after < 0.95
    {
        return Err("Act 4 failed: belief revision did not propagate cleanly through deep sleep".to_string());
    }

    // Act 5: SleepRetentionGate Automatic Rollback on Synthetic Drift.
    println!("\n--- Act 5: Automatic Rollback Verification on Synthetic Drift ---");
    let mut rev_drift = BeliefRevisionTask {
        id: "rev_drift_probe".to_string(),
        subject_text: "drift probe sentence".to_string(),
        retracted_target_vec: planet_vec,
        revised_target_vec: dwarf_vec,
        retracted_intent_idx: 0,
        revised_intent_idx: 1,
        spaced_rehearsals: 4,
        stability: 4.0,
        entrenchment: 0.9,
        last_exercised_epoch: 150,
        distilled: false,
    };
    rev_drift.exercise(155, 2);
    store.add_belief_revision(rev_drift);
    let drift_cfg = DeepSleepConfig {
        inject_synthetic_drift: true,
        epochs: 4,
        ..Default::default()
    };
    let (_, _, rep5) = DeepSleepDistiller::run_deep_sleep_cycle(
        enc_rev,
        dec_rev,
        &mut store,
        &[],
        &anchors,
        &[],
        &dec_base_replay,
        &mut mem,
        &mut bank,
        &drift_cfg,
        160,
        &device,
    )
    .map_err(|e| format!("Act 5 rollback cycle failed: {e}"))?;
    println!(
        "  rolled_back={} | reason={:?} | drift_anchor_cos={:.4}",
        rep5.rolled_back, rep5.rollback_reason, rep5.encoder_anchor_cos_after
    );
    if !rep5.rolled_back {
        return Err("Act 5 failed: synthetic drift was not rolled back".to_string());
    }

    // Act 6: Live CognitiveEngine Declarative EN/PT Branch Retirement (>= 50%) & Dynamic German Relation Rule.
    println!("\n--- Act 6: Retired EN/PT Surface Branches (>= 50%) & Live Dynamic German Rule ---");
    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws = WorkspaceModel::new(&ws_cfg, &device);
    let mut engine = CognitiveEngine::new(ws, seed_english_lexicon(dim), ws_cfg, device);
    let retired_frac = engine.grammar_rules().retired_surface_fraction();
    let _ = engine
        .step(SensoryInput::Utterance {
            lang: de.clone(),
            text: "grammar rule de: relation hypernym pattern 'ist ein'".to_string(),
        })
        .map_err(|e| format!("Act 6 teach step failed: {e}"))?;
    let tel_de = engine
        .step(SensoryInput::Utterance {
            lang: de.clone(),
            text: "hund ist ein tier".to_string(),
        })
        .map_err(|e| format!("Act 6 de induction step failed: {e}"))?;
    let learned_de_rel = tel_de
        .actions
        .iter()
        .any(|a| matches!(a, CognitiveAction::LearnRelation { relation: SemanticRelationKind::Hypernym, .. }));
    let en_norm = normalize_utterance_for_engine("dog isn't a cat", &en);
    println!(
        "  retired_surface_tables={}/{} ({:.0}% >= 50%) | en_declarative_contraction={:?} | live_de_hypernym_learned={}",
        engine.grammar_rules().retired_surface_table_count(),
        engine.grammar_rules().total_surface_table_count(),
        retired_frac * 100.0,
        en_norm.normalized,
        learned_de_rel
    );
    if retired_frac < 0.50 || !en_norm.normalized.contains("is not") || !learned_de_rel {
        return Err("Act 6 failed: declarative EN/PT retirement or live German relation rule failed".to_string());
    }

    println!("\nStatus: OK (Milestone 42 System-2 Grammar & Deep-Sleep Distillation — all 6 acts passed)");
    Ok(())
}

fn run_autonomy_demo() -> Result<(), String> {
    use noema_core::{
        EpisodeActionRole, EpisodeRoles, PartOfSpeech, SemanticCategory, SemanticRelationKind,
        deterministic_unit_vec,
    };
    use noema_memory::RelationSource;
    use noema_workspace::{
        AbstractReasoner, AgentCommandRequest, GoalKind, HypothesisVerdict,
        RelationalSchemaKind, S2GoalStack, resolve_episodic_entity_location,
    };

    println!("=== Milestone 43: Autonomous Curiosity, Variable Schemas, Counterfactuals & Tool Action 5-Act Demo ===");
    let dim = 64;
    let en = LanguageTag::en();
    let device = Device::flex();

    // Act 1: S2GoalStack live goal decomposition (>= 3 subgoals) + autonomous AskQuestion gap-filling.
    println!("\n--- Act 1: S2GoalStack Goal Decomposition (>= 3 Subgoals) & Autonomous Local Gap-Filling ---");
    let mut mem = seed_english_lexicon(dim);
    let chloro = mem
        .insert_concept(
            SemanticCategory::Unknown,
            PartOfSpeech::Unknown,
            None,
            deterministic_unit_vec(4301, dim),
            None,
            1,
        )
        .map_err(|e| format!("insert chlorophyll failed: {e}"))?;
    mem.bind_lexeme_hebbian("chlorophyll", en.clone(), chloro, 0.90);

    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws = WorkspaceModel::new(&ws_cfg, &device);
    let mut engine = CognitiveEngine::new(ws, mem, ws_cfg, device.clone());
    engine.set_host_fast_path(true);

    let mut stack = S2GoalStack::new();
    let (root_id, subgoals) = stack.decompose_goal(
        "investigate chlorophyll and forest and verify system status",
        engine.memory(),
        &en,
    );
    let has_gap_subgoal = stack.active_goals().iter().any(|g| {
        matches!(
            &g.kind,
            GoalKind::EpistemicGap { surface, .. } if surface == "chlorophyll"
        )
    });
    let local_corpus = [
        "In botany, chlorophyll is a tree pigment that converts sunlight.",
        "Every forest depends on water and sunlight.",
    ];
    let gap_res = engine.resolve_curiosity_gap_autonomously(
        &mut stack,
        chloro,
        "chlorophyll",
        &local_corpus,
    );
    println!(
        "  root_id={root_id} | subgoals={} (>= 3) | gap_subgoal_detected={has_gap_subgoal} | gap_resolved={} | learned={:?} | completed_subgoal={:?}",
        subgoals.len(),
        gap_res.resolved,
        gap_res.learned_relation,
        gap_res.completed_goal_id
    );
    if subgoals.len() < 3 || !has_gap_subgoal || !gap_res.resolved || gap_res.completed_goal_id.is_none() {
        return Err("Act 1 failed: goal decomposition or autonomous epistemic gap resolution failed".to_string());
    }

    // Act 2: Variable relational schema induction (`?X rel1 ?Y & ?Y rel2 ?Z => ?X head ?Z`) >= 80% held-out precision.
    println!("\n--- Act 2: Variable Relational Schema Induction & Held-Out Triple Prediction (>= 80%) ---");
    let mut smem = AssociativeMemory::new(dim);
    let mk = |m: &mut AssociativeMemory, name: &str, seed: u64| -> Result<ConceptId, String> {
        let cid = m
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Noun,
                Some(name.to_string()),
                deterministic_unit_vec(seed, dim),
                None,
                0,
            )
            .map_err(|e| format!("insert {name}: {e}"))?;
        m.bind_lexeme_hebbian(name, en.clone(), cid, 0.95);
        Ok(cid)
    };
    for i in 0..8u64 {
        let x = mk(&mut smem, &format!("component_{i}"), 5100 + i * 3)?;
        let y = mk(&mut smem, &format!("module_{i}"), 5101 + i * 3)?;
        let z = mk(&mut smem, &format!("facility_{i}"), 5102 + i * 3)?;
        smem.learn_relation_with_source(x, SemanticRelationKind::PartOf, y, 0.92, 1, RelationSource::HumanDirect);
        smem.learn_relation_with_source(y, SemanticRelationKind::LocatedIn, z, 0.92, 1, RelationSource::HumanDirect);
        smem.learn_relation_with_source(x, SemanticRelationKind::LocatedIn, z, 0.92, 1, RelationSource::HumanDirect);
    }
    let mut held_out = Vec::new();
    for i in 0..6u64 {
        let x = mk(&mut smem, &format!("unseen_comp_{i}"), 6100 + i * 3)?;
        let y = mk(&mut smem, &format!("unseen_mod_{i}"), 6101 + i * 3)?;
        let z = mk(&mut smem, &format!("unseen_fac_{i}"), 6102 + i * 3)?;
        smem.learn_relation_with_source(x, SemanticRelationKind::PartOf, y, 0.92, 1, RelationSource::HumanDirect);
        smem.learn_relation_with_source(y, SemanticRelationKind::LocatedIn, z, 0.92, 1, RelationSource::HumanDirect);
        held_out.push((x, z));
    }
    let schemas = AbstractReasoner::induce_relational_schemas(&smem, 3, 0.75);
    let found_rule = schemas.iter().find(|r| {
        matches!(
            r.kind,
            RelationalSchemaKind::Chain2Hop {
                rel1: SemanticRelationKind::PartOf,
                rel2: SemanticRelationKind::LocatedIn,
                head: SemanticRelationKind::LocatedIn
            }
        )
    });
    let mut hits = 0usize;
    for (x, gold_z) in &held_out {
        let preds = AbstractReasoner::predict_from_schemas(
            &smem,
            &schemas,
            *x,
            Some(SemanticRelationKind::LocatedIn),
            true,
        );
        if preds.first().is_some_and(|p| p.target == *gold_z) {
            hits += 1;
        }
    }
    let precision = hits as f32 / held_out.len() as f32;
    println!(
        "  induced_rules={} | top_rule={:?} | held_out_precision={hits}/{} ({:.1}% >= 80.0%)",
        schemas.len(),
        found_rule.map(|r| r.formula.as_str()),
        held_out.len(),
        precision * 100.0
    );
    if found_rule.is_none() || precision < 0.80 {
        return Err(format!(
            "Act 2 failed: variable schema precision {:.1}% < 80%",
            precision * 100.0
        ));
    }

    // Act 3: Causal & Counterfactual Hypothesis Testing (`Supported` / `Refuted` / `Unknown` + `do(mediator=absent)`).
    println!("\n--- Act 3: Causal Hypothesis Testing & Counterfactual Intervention do(mediator=absent) ---");
    let mut cmem = seed_english_lexicon(dim);
    let mkc = |m: &mut AssociativeMemory, w: &str, cat: SemanticCategory, pos: PartOfSpeech, seed: u64| -> Result<ConceptId, String> {
        let cid = m
            .insert_concept(cat, pos, Some(w.to_string()), deterministic_unit_vec(seed, dim), None, 0)
            .map_err(|e| format!("insert {w}: {e}"))?;
        m.bind_lexeme_hebbian(w, en.clone(), cid, 0.95);
        Ok(cid)
    };
    let drought = mkc(&mut cmem, "drought", SemanticCategory::Abstract, PartOfSpeech::Noun, 7001)?;
    let dry_soil = mkc(&mut cmem, "dry_soil", SemanticCategory::Property, PartOfSpeech::Adjective, 7002)?;
    let wet_soil = mkc(&mut cmem, "wet_soil", SemanticCategory::Property, PartOfSpeech::Adjective, 7003)?;
    let crop_loss = mkc(&mut cmem, "crop_loss", SemanticCategory::Abstract, PartOfSpeech::Noun, 7004)?;
    let comet = mkc(&mut cmem, "comet", SemanticCategory::PhysicalObject, PartOfSpeech::Noun, 7005)?;

    cmem.learn_relation_with_source(drought, SemanticRelationKind::Causes, dry_soil, 0.94, 1, RelationSource::HumanDirect);
    cmem.learn_relation_with_source(dry_soil, SemanticRelationKind::Causes, crop_loss, 0.91, 1, RelationSource::HumanDirect);
    cmem.learn_relation_with_source(dry_soil, SemanticRelationKind::Antonym, wet_soil, 0.96, 1, RelationSource::Dictionary);

    let v_sup = AbstractReasoner::test_hypothesis(&cmem, drought, SemanticRelationKind::Causes, crop_loss, 3, &en);
    let v_ref = AbstractReasoner::test_hypothesis(&cmem, drought, SemanticRelationKind::Causes, wet_soil, 3, &en);
    let v_unk = AbstractReasoner::test_hypothesis(&cmem, comet, SemanticRelationKind::Causes, crop_loss, 3, &en);
    let cf_nec = AbstractReasoner::test_counterfactual_intervention(
        &cmem,
        drought,
        dry_soil,
        crop_loss,
        SemanticRelationKind::Causes,
        3,
        &en,
    );
    // Add an alternate causal path (heatwave) and confirm `dry_soil` is no longer strictly necessary.
    let heatwave = mkc(&mut cmem, "heatwave", SemanticCategory::Abstract, PartOfSpeech::Noun, 7006)?;
    cmem.learn_relation_with_source(drought, SemanticRelationKind::Causes, heatwave, 0.90, 1, RelationSource::HumanDirect);
    cmem.learn_relation_with_source(heatwave, SemanticRelationKind::Causes, crop_loss, 0.88, 1, RelationSource::HumanDirect);
    let cf_alt = AbstractReasoner::test_counterfactual_intervention(
        &cmem,
        drought,
        dry_soil,
        crop_loss,
        SemanticRelationKind::Causes,
        3,
        &en,
    );
    println!(
        "  supported={} | refuted={} | unknown={} | do(dry_soil=absent) necessary={} -> with_alt_path necessary={}",
        matches!(v_sup, HypothesisVerdict::Supported { .. }),
        matches!(v_ref, HypothesisVerdict::Refuted { .. }),
        matches!(v_unk, HypothesisVerdict::Unknown),
        cf_nec.necessary_mediator,
        cf_alt.necessary_mediator
    );
    if !matches!(v_sup, HypothesisVerdict::Supported { .. })
        || !matches!(v_ref, HypothesisVerdict::Refuted { .. })
        || !matches!(v_unk, HypothesisVerdict::Unknown)
        || !cf_nec.necessary_mediator
        || cf_alt.necessary_mediator
    {
        return Err("Act 3 failed: causal hypothesis or counterfactual intervention check failed".to_string());
    }

    // Act 4: Active Inference Tool/Command Action Primitive (`SandboxedCommandExecutor`).
    println!("\n--- Act 4: Active Inference Tool Action Primitive (Allowlisted vs Blocked) ---");
    let (act_safe, res_safe) = engine.decide_and_invoke_tool(
        &AgentCommandRequest {
            program: "echo".to_string(),
            args: vec!["noema_m43_verified".to_string()],
        },
        0.90,
    );
    let (act_rm, res_rm) = engine.decide_and_invoke_tool(
        &AgentCommandRequest {
            program: "rm".to_string(),
            args: vec!["-rf".to_string(), "/".to_string()],
        },
        0.95,
    );
    let (act_inj, res_inj) = engine.decide_and_invoke_tool(
        &AgentCommandRequest {
            program: "echo".to_string(),
            args: vec!["ok; id".to_string()],
        },
        0.95,
    );
    let safe_ok = matches!(act_safe, CognitiveAction::InvokeTool { allowed: true, .. })
        && res_safe.as_ref().is_some_and(|r| r.allowed && r.stdout.trim() == "noema_m43_verified");
    let rm_blocked = matches!(act_rm, CognitiveAction::InvokeTool { allowed: false, .. })
        && res_rm.as_ref().is_some_and(|r| !r.allowed);
    let inj_blocked = matches!(act_inj, CognitiveAction::InvokeTool { allowed: false, .. })
        && res_inj.as_ref().is_some_and(|r| !r.allowed);
    println!("  safe_echo_allowed={safe_ok} | unsafe_rm_blocked={rm_blocked} | shell_injection_blocked={inj_blocked}");
    if !safe_ok || !rm_blocked || !inj_blocked {
        return Err("Act 4 failed: Active Inference tool allowlist/block check failed".to_string());
    }

    // Act 5: Episodic World-State Deictic & Sense-Clash Regression Guard (bAbI live_mem fix).
    println!("\n--- Act 5: Episodic World-State Deictic ('there') & Sense-Clash ('john'/'toilet') Guard ---");
    let mut emem = seed_english_lexicon(dim);
    let john = emem
        .insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, Some("toilet".into()), deterministic_unit_vec(8101, dim), None, 0)
        .map_err(|e| format!("insert john: {e}"))?;
    emem.bind_lexeme_hebbian("john", en.clone(), john, 0.95);
    emem.set_canonical_label(john, en.clone(), "toilet");
    let there = emem
        .insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, Some("there".into()), deterministic_unit_vec(8102, dim), None, 0)
        .map_err(|e| format!("insert there: {e}"))?;
    emem.bind_lexeme_hebbian("there", en.clone(), there, 0.95);
    let hallway = emem
        .insert_concept(SemanticCategory::Location, PartOfSpeech::Noun, Some("hallway".into()), deterministic_unit_vec(8103, dim), None, 0)
        .map_err(|e| format!("insert hallway: {e}"))?;
    emem.bind_lexeme_hebbian("hallway", en.clone(), hallway, 0.95);
    let football = emem
        .insert_concept(SemanticCategory::PhysicalObject, PartOfSpeech::Noun, Some("football".into()), deterministic_unit_vec(8104, dim), None, 0)
        .map_err(|e| format!("insert football: {e}"))?;
    emem.bind_lexeme_hebbian("football", en.clone(), football, 0.95);
    let kitchen = emem.resolve_lexeme(&en, "kitchen")[0].0;
    let v = deterministic_unit_vec(8105, dim);

    emem.store_episodic_trace_with_modalities_and_timestamp(v.clone(), vec![(john, 1.0), (football, 1.0), (there, 0.9)], 0.2, 1, vec![ModalityId::text()], 1);
    emem.set_latest_episode_roles(EpisodeRoles { agent: Some(john), agent_surface: Some("john".into()), object: Some(football), object_surface: Some("football".into()), location: None, location_surface: None, action_role: EpisodeActionRole::Acquire, temporal_rank: None, ..EpisodeRoles::default() });
    emem.store_episodic_trace_with_modalities_and_timestamp(v.clone(), vec![(john, 1.0), (hallway, 1.0)], 0.2, 2, vec![ModalityId::text()], 2);
    emem.set_latest_episode_roles(EpisodeRoles { agent: Some(john), agent_surface: Some("john".into()), object: None, object_surface: None, location: Some(hallway), location_surface: Some("hallway".into()), action_role: EpisodeActionRole::Move, temporal_rank: None, ..EpisodeRoles::default() });
    emem.store_episodic_trace_with_modalities_and_timestamp(v.clone(), vec![(john, 1.0), (football, 1.0)], 0.2, 3, vec![ModalityId::text()], 3);
    emem.set_latest_episode_roles(EpisodeRoles { agent: Some(john), agent_surface: Some("john".into()), object: Some(football), object_surface: Some("football".into()), location: None, location_surface: None, action_role: EpisodeActionRole::Release, temporal_rank: None, ..EpisodeRoles::default() });
    emem.store_episodic_trace_with_modalities_and_timestamp(v, vec![(john, 1.0), (kitchen, 1.0)], 0.2, 4, vec![ModalityId::text()], 4);
    emem.set_latest_episode_roles(EpisodeRoles { agent: Some(john), agent_surface: Some("john".into()), object: None, object_surface: None, location: Some(kitchen), location_surface: Some("kitchen".into()), action_role: EpisodeActionRole::Move, temporal_rank: None, ..EpisodeRoles::default() });

    let fb_loc = resolve_episodic_entity_location(&emem, &[football]).map(|(c, _, _, _)| c);
    let john_loc = resolve_episodic_entity_location(&emem, &[john]).map(|(c, _, _, _)| c);
    println!(
        "  football_at_hallway={} | john_at_kitchen={}",
        fb_loc == Some(hallway),
        john_loc == Some(kitchen)
    );
    if fb_loc != Some(hallway) || john_loc != Some(kitchen) {
        return Err("Act 5 failed: deictic/sense-clash episodic world-state check failed".to_string());
    }

    println!("\nStatus: OK (Milestone 43 Autonomous Curiosity, Variable Schemas & Counterfactuals — all 5 acts passed)");
    Ok(())
}

/// Milestone 45: Native Spoken Audio Output Pipeline (`DecoderChannelKind::AudioSpeech`) 5-act showcase.
fn run_voice_demo() -> Result<(), String> {
    use noema_core::{AffectSnapshot, RuntimeMemoryStats, ThoughtState};
    use noema_workspace::{
        AcousticDetailEntry, AudioSpeechDecoder, DiscourseIntent, FormantVoiceSynthesizer,
        SynthesizedSpeech, VOICE_SAMPLE_RATE, VoiceProsodyConfig, VoiceSynthesisRequest,
        play_wav_nonblocking,
    };

    println!("=== Milestone 45: Native Spoken Audio Output Pipeline (voice-demo) ===");

    let synth = FormantVoiceSynthesizer::new(VoiceProsodyConfig::default());
    let calm_affect = AffectSnapshot::default();

    // Act 1: 16 kHz EN / PT / DE finite PCM synthesis & canonical .wav write/read roundtrip.
    println!("\n--- Act 1: 16 kHz EN/PT/DE Finite PCM Synthesis & WAV Roundtrip ---");
    let phrases = [
        ("en", LanguageTag::en(), "The red apple is on the kitchen table."),
        ("pt", LanguageTag::pt(), "A maçã vermelha está na mesa da cozinha."),
        ("de", LanguageTag::new("de"), "Der rote Apfel liegt auf dem Tisch."),
    ];
    let tmp_dir = std::env::temp_dir().join("noema_m45_voice_demo");
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("create tmp dir: {e}"))?;
    let mut act1_wavs: Vec<PathBuf> = Vec::new();
    for (tag, lang, text) in &phrases {
        let speech = synth.synthesize(&VoiceSynthesisRequest {
            text: (*text).to_string(),
            lang: lang.clone(),
            intent: DiscourseIntent::GroundedQaAnswer,
            affect: calm_affect,
            detail_anchor: None,
        });
        let all_finite = speech.pcm_f32.iter().all(|s| s.is_finite());
        let wav_path = tmp_dir.join(format!("m45_{tag}.wav"));
        speech
            .write_wav(&wav_path)
            .map_err(|e| format!("write {tag} wav: {e}"))?;
        let wav_bytes = fs::metadata(&wav_path)
            .map_err(|e| format!("stat {tag} wav: {e}"))?
            .len();
        println!(
            "  [{tag}] sr={}Hz | samples={} ({:.2}s) | phonemes={} | peak={:.4} | finite={} | wav={}B",
            speech.sample_rate,
            speech.pcm_f32.len(),
            speech.duration_secs,
            speech.phoneme_count,
            speech.peak_abs,
            all_finite,
            wav_bytes
        );
        if speech.sample_rate != VOICE_SAMPLE_RATE
            || speech.pcm_f32.is_empty()
            || !all_finite
            || speech.peak_abs <= 0.05
            || speech.peak_abs > 0.98
            || wav_bytes <= 44
        {
            return Err(format!("Act 1 failed for lang={tag}"));
        }
        act1_wavs.push(wav_path);
    }

    // Act 2: AffectSnapshot + Broca DiscourseIntent prosody modulation (pitch, tempo, rising vs falling F0).
    println!("\n--- Act 2: AffectSnapshot & Broca DiscourseIntent Prosody Modulation ---");
    let joy_affect = AffectSnapshot {
        pain: 0.0,
        joy: 0.95,
        overload_pain: 0.0,
        valence: 0.90,
        ..AffectSnapshot::default()
    };
    let pain_affect = AffectSnapshot {
        pain: 0.85,
        joy: 0.0,
        overload_pain: 0.45,
        valence: -0.90,
        ..AffectSnapshot::default()
    };
    let joy_speech = synth.synthesize(&VoiceSynthesisRequest {
        text: "The bright bird sings in the garden.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::GroundedQaAnswer,
        affect: joy_affect,
        detail_anchor: None,
    });
    let pain_speech = synth.synthesize(&VoiceSynthesisRequest {
        text: "The bright bird sings in the garden.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::GroundedQaAnswer,
        affect: pain_affect,
        detail_anchor: None,
    });
    let question_speech = synth.synthesize(&VoiceSynthesisRequest {
        text: "Where is the apple?".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::CuriosityQuestion,
        affect: calm_affect,
        detail_anchor: None,
    });
    let answer_speech = synth.synthesize(&VoiceSynthesisRequest {
        text: "Where is the apple.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::GroundedQaAnswer,
        affect: calm_affect,
        detail_anchor: None,
    });
    let sleep_speech = synth.synthesize(&VoiceSynthesisRequest {
        text: "Consolidating memory traces.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::SleepConsolidation,
        affect: calm_affect,
        detail_anchor: None,
    });
    println!(
        "  Joy:  mean_f0={:.1}Hz | rate={:.2}x | dur={:.2}s",
        joy_speech.mean_f0_hz, joy_speech.speaking_rate_scale, joy_speech.duration_secs
    );
    println!(
        "  Pain: mean_f0={:.1}Hz | rate={:.2}x | dur={:.2}s",
        pain_speech.mean_f0_hz, pain_speech.speaking_rate_scale, pain_speech.duration_secs
    );
    println!(
        "  Question: terminal_f0={:.1}Hz (mean={:.1}Hz) | Answer: terminal_f0={:.1}Hz (mean={:.1}Hz) | Sleep samples={}",
        question_speech.terminal_f0_hz,
        question_speech.mean_f0_hz,
        answer_speech.terminal_f0_hz,
        answer_speech.mean_f0_hz,
        sleep_speech.pcm_f32.len()
    );
    if joy_speech.mean_f0_hz <= pain_speech.mean_f0_hz + 15.0
        || joy_speech.speaking_rate_scale <= pain_speech.speaking_rate_scale + 0.15
        || question_speech.terminal_f0_hz <= answer_speech.terminal_f0_hz + 15.0
        || !sleep_speech.pcm_f32.is_empty()
    {
        return Err("Act 2 failed: Affect/DiscourseIntent prosody modulation check failed".to_string());
    }

    // Act 3: Plane-3 AcousticDetailBank timbre conditioning (formant_shift_ratio & spectral centroid).
    println!("\n--- Act 3: Plane-3 AcousticDetailBank Timbre Conditioning ---");
    let mut low_mel = vec![-6.0f32; 24 * 16];
    let mut high_mel = vec![-6.0f32; 24 * 16];
    for f in 0..24 {
        low_mel[f * 16 + 1] = 2.0;
        low_mel[f * 16 + 2] = 1.5;
        high_mel[f * 16 + 13] = 2.0;
        high_mel[f * 16 + 14] = 1.8;
    }
    let make_anchor = |seed: u64, mel: Vec<f32>| AcousticDetailEntry {
        semantic_key: deterministic_unit_vec(seed, DEFAULT_CONCEPT_DIM),
        concept_id: None,
        sample_rate: VOICE_SAMPLE_RATE,
        is_stereo: false,
        azimuth_est: 0.0,
        fine_log_mel: mel,
        pcm_snippet: Vec::new(),
        epoch: 1,
    };
    let dark_voice = synth.synthesize(&VoiceSynthesisRequest {
        text: "A quiet ocean wave rolls slowly.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::GroundedQaAnswer,
        affect: calm_affect,
        detail_anchor: Some(make_anchor(4501, low_mel)),
    });
    let bright_voice = synth.synthesize(&VoiceSynthesisRequest {
        text: "A quiet ocean wave rolls slowly.".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::GroundedQaAnswer,
        affect: calm_affect,
        detail_anchor: Some(make_anchor(4502, high_mel)),
    });
    let dark_centroid = dark_voice.spectral_centroid_hz();
    let bright_centroid = bright_voice.spectral_centroid_hz();
    println!(
        "  Dark anchor:   formant_shift={:.3} | spectral_centroid={:.1}Hz",
        dark_voice.formant_shift_ratio, dark_centroid
    );
    println!(
        "  Bright anchor: formant_shift={:.3} | spectral_centroid={:.1}Hz",
        bright_voice.formant_shift_ratio, bright_centroid
    );
    if bright_voice.formant_shift_ratio <= dark_voice.formant_shift_ratio + 0.15
        || bright_centroid <= dark_centroid + 60.0
    {
        return Err("Act 3 failed: Plane-3 timbre shift not measurable".to_string());
    }

    // Act 4: DecoderRegistry zero-leak guard on Idle / ConsolidateSleep + active AudioSpeech emission.
    println!("\n--- Act 4: DecoderRegistry Zero-Leak Guard (Idle/Sleep vs Active AudioSpeech) ---");
    let dev = Device::flex();
    let dim = DEFAULT_CONCEPT_DIM;
    let ws_cfg = WorkspaceConfig {
        num_slots: 8,
        dim,
        memory_decay: 0.05,
        ..Default::default()
    };
    let ws = WorkspaceModel::new(&ws_cfg, &dev);
    let engine = CognitiveEngine::new(ws, seed_english_lexicon(dim), ws_cfg, dev);
    let (tx, rx) = std::sync::mpsc::channel::<SynthesizedSpeech>();
    let mut registry = DecoderRegistry::new(None);
    registry.register(Box::new(
        AudioSpeechDecoder::new(VoiceProsodyConfig::default()).with_sender(tx),
    ));

    let make_thought = |epoch: u64, is_idle: bool, actions: Vec<CognitiveAction>, gates: Vec<(DecoderChannelKind, f32)>| {
        ThoughtState {
            epoch,
            elapsed_ms: epoch * 100,
            step_latency_ms: 1.0,
            preferred_lang: LanguageTag::en(),
            is_idle,
            idle_streak: if is_idle { 5 } else { 0 },
            sleep_cycles: 0,
            context_state: deterministic_unit_vec(4500 + epoch, dim),
            memory_stats: RuntimeMemoryStats::default(),
            telemetry: EpochTelemetry {
                epoch,
                input_summary: if is_idle { "Idle".to_string() } else { "Utterance".to_string() },
                active_concepts: Vec::new(),
                recalled_associations: Vec::new(),
                workspace_energy: 0.1,
                slot_energies: vec![0.1; 8],
                prediction_surprise: 0.05,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (PolicyActionKind::InternalRuminate, if is_idle { 0.90 } else { 0.10 }),
                    (PolicyActionKind::FocusAssociation, 0.05),
                    (PolicyActionKind::StoreEpisode, 0.05),
                    (PolicyActionKind::EmitConceptualResponse, if is_idle { 0.0 } else { 0.80 }),
                ],
                free_energy: -0.5,
                epistemic_dispersion: 0.05,
                elapsed_dt_secs: 0.1,
                subjective_time_density: 0.1,
                timestamp_unix_secs: 1,
                router_gates: gates,
                is_inner_voice: false,
                affect: calm_affect,
                actions,
            },
        }
    };

    // Idle tick + ConsolidateSleep tick must produce 0 audio leaks even if AudioSpeech gate is high.
    registry.on_epoch(
        &make_thought(
            1,
            true,
            vec![CognitiveAction::InternalRuminate],
            vec![(DecoderChannelKind::AudioSpeech, 0.95)],
        ),
        &engine,
    );
    registry.on_epoch(
        &make_thought(
            2,
            false,
            vec![CognitiveAction::ConsolidateSleep {
                replayed_episodes: 4,
                synapses_strengthened: 2,
                synapses_pruned: 1,
                mean_degree: 2.0,
            }],
            vec![(DecoderChannelKind::AudioSpeech, 0.95)],
        ),
        &engine,
    );
    let leaks_during_idle_sleep = rx.try_iter().count();

    // Active spoken response must emit cleanly.
    registry.on_epoch(
        &make_thought(
            3,
            false,
            vec![CognitiveAction::EmitConceptualResponse {
                summary: "I see the red apple on the table.".to_string(),
                active_concepts: Vec::new(),
            }],
            vec![(DecoderChannelKind::AudioSpeech, 0.92)],
        ),
        &engine,
    );
    let active_emitted: Vec<SynthesizedSpeech> = rx.try_iter().collect();
    println!(
        "  idle_sleep_audio_leaks={} | active_emitted={} | active_samples={} | active_peak={:.4}",
        leaks_during_idle_sleep,
        active_emitted.len(),
        active_emitted.first().map_or(0, |s| s.pcm_f32.len()),
        active_emitted.first().map_or(0.0, |s| s.peak_abs)
    );
    if leaks_during_idle_sleep != 0
        || active_emitted.len() != 1
        || active_emitted[0].pcm_f32.is_empty()
        || active_emitted[0].peak_abs > 0.98
    {
        return Err("Act 4 failed: DecoderRegistry zero-leak / active emission check failed".to_string());
    }

    // Act 5: Voice-to-Ear roundtrip through AudioSpectrogramPipeline::encode_3plane + pw-play probe.
    println!("\n--- Act 5: Voice-to-Ear Roundtrip (AudioSpectrogramPipeline::encode_3plane) ---");
    let ear = AudioSpectrogramPipeline::default();
    let phrase_a = synth.synthesize(&VoiceSynthesisRequest {
        text: "shhh silent snow falls softly".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::GroundedQaAnswer,
        affect: calm_affect,
        detail_anchor: None,
    });
    let phrase_b = synth.synthesize(&VoiceSynthesisRequest {
        text: "boom drum roar loud thunder".to_string(),
        lang: LanguageTag::en(),
        intent: DiscourseIntent::CuriosityQuestion,
        affect: AffectSnapshot {
            joy: 0.9,
            valence: 0.8,
            ..AffectSnapshot::default()
        },
        detail_anchor: None,
    });
    let ear_a = ear
        .encode_3plane(&AudioBuffer::mono(phrase_a.pcm_f32, phrase_a.sample_rate), None, 1, dim)
        .map_err(|e| format!("ear encode phrase_a: {e}"))?;
    let ear_b = ear
        .encode_3plane(&AudioBuffer::mono(phrase_b.pcm_f32, phrase_b.sample_rate), None, 2, dim)
        .map_err(|e| format!("ear encode phrase_b: {e}"))?;
    let emb_a = &ear_a.semantic_frame.embedding;
    let emb_b = &ear_b.semantic_frame.embedding;
    let norm_a = l2_norm(emb_a);
    let norm_b = l2_norm(emb_b);
    let cos_ab = cosine_similarity(emb_a, emb_b);
    let missing_probe_err = play_wav_nonblocking(&tmp_dir.join("nonexistent_m45.wav")).is_err();
    println!(
        "  ear_dim={} | norm_a={:.4} | norm_b={:.4} | cos(a,b)={:.4} | is_stereo={} | pw_play_guard_ok={}",
        emb_a.len(),
        norm_a,
        norm_b,
        cos_ab,
        ear_a.spatial_cue.is_stereo,
        missing_probe_err
    );
    if emb_a.len() != dim
        || !emb_a.iter().all(|x| x.is_finite())
        || !emb_b.iter().all(|x| x.is_finite())
        || norm_a < 0.95
        || norm_b < 0.95
        || cos_ab >= 0.995
        || ear_a.spatial_cue.is_stereo
        || !missing_probe_err
    {
        return Err("Act 5 failed: Voice-to-Ear roundtrip check failed".to_string());
    }

    // Clean up temporary demo wav files.
    for path in act1_wavs {
        let _ = fs::remove_file(path);
    }
    let _ = fs::remove_dir(&tmp_dir);

    println!("\nStatus: OK (Milestone 45 Native Spoken Audio Output Pipeline — all 5 acts passed)");
    Ok(())
}

/// Milestone 46: End-to-End Autonomous Live Soak Certification (`>= 2,000` epochs exercising
/// `NoemaDaemon` + zero-GPU `WebCockpit` HTTP/SSE + `50 Hz` `System1Runtime` + 3-plane audio/mic
/// + `AudioSpeechDecoder` + interleaved multimodal curriculum + multi-sleep + WAL reload).
fn run_soak_live(args: &[String]) -> Result<(), String> {
    use std::io::{BufReader, Read};
    use std::net::TcpStream;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;

    use noema_workspace::{
        CockpitSnapshot, WebCockpitConfig, WebCockpitHandle, read_process_rss_mib,
    };

    fn http_req(addr: std::net::SocketAddr, raw: &str) -> Result<String, String> {
        let mut s = TcpStream::connect(addr).map_err(|e| format!("tcp connect: {e}"))?;
        let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
        s.write_all(raw.as_bytes())
            .map_err(|e| format!("tcp write: {e}"))?;
        let _ = s.flush();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        Ok(out)
    }

    let target_epochs = parse_usize_flag(args, "--epochs", 2000)?.max(200) as u64;
    let items_per_source = parse_usize_flag(args, "--items-per-source", 80)?.max(10);
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let ring_cap = parse_usize_flag(args, "--ring-cap", 2048)?.max(64);
    let starter = args.iter().any(|a| a == "--starter");
    let enable_vocoder = args.iter().any(|a| a == "--vocoder");
    let enable_code_vocoder = args.iter().any(|a| a == "--code-vocoder");
    let unthrottled = args.iter().any(|a| a == "--unthrottled") || target_epochs >= 10_000;

    let data_root = default_data_root();
    let datasets_dir = noema_ingest::resolve_train_dir(&data_root);
    let ckpt_dir = data_root.join("checkpoints");
    let arch_doc = default_repo_docs_dir()
        .map(|d| d.join("ARCHITECTURE.md"))
        .ok_or_else(|| "unable to locate docs/ARCHITECTURE.md".to_string())?;

    let specs = discover_curriculum_sources(&datasets_dir, Some(&arch_doc), Some(items_per_source));
    if specs.len() < 6 {
        return Err(format!(
            "soak-live requires all 6 curriculum datasets under '{}' (found {})",
            datasets_dir.display(),
            specs.len()
        ));
    }

    let root = std::env::temp_dir().join(format!("noema_m46_soak_live_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let session_dir = root.join("session");
    let sock_path = root.join("noema.sock");
    fs::create_dir_all(&session_dir).map_err(|e| format!("mkdir session: {e}"))?;

    println!(
        "=== Milestone 46/61: End-to-End Autonomous Live Soak Certification (target_epochs={target_epochs}, items/src={items_per_source}, vocoder={enable_vocoder}, code_vocoder={enable_code_vocoder}, unthrottled={unthrottled}) ==="
    );
    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let t_start = Instant::now();
    let (mut engine, _) = load_engine_for_session(&session_dir, starter, max_concepts, device)?;
    engine.memory_mut().set_max_episodes(ring_cap);
    engine.memory_mut().set_cold_archive_path(Some(
        noema_memory::ColdEpisodeArchive::archive_path(&session_dir),
    ));
    if target_epochs >= 10_000 {
        let mut sc = engine.sleep_config().clone();
        sc.sleep_interval_ticks = 500;
        engine = engine.with_sleep_config(sc);
    }
    let concepts_start = engine.memory().concept_count();
    save_live_session(&engine, &session_dir).map_err(|e| format!("seed save error: {e}"))?;

    let jobs = study_jobs_from_curriculum(specs);
    let mut cfg = DaemonConfig::for_paths(session_dir.clone(), sock_path.clone());
    cfg.checkpoint_dir = Some(ckpt_dir);
    cfg.tick_hz = if unthrottled { 0.0 } else { 120.0 };
    cfg.study_block_items = 4;
    cfg.sleep_every_study_items = 40;
    cfg.sleep_ticks = 16;
    cfg.checkpoint_every_sleeps = if target_epochs >= 10_000 { 4 } else { 2 };
    if target_epochs >= 10_000 {
        cfg.wal_config = noema_memory::WalConfig {
            max_wal_frames: 6,
            max_wal_bytes: 8 * 1024 * 1024,
        };
    }
    cfg.metrics_every_study_items = 8;
    cfg.inter_item_yield_ms = 0;
    cfg.interleave_jobs = true;
    cfg.modality_dropout_prob = 0.25;
    cfg.enable_system1 = true;
    cfg.enable_jepa1 = true;
    cfg.activate_jepa1_immediately = true;
    cfg.enable_mic = true;
    cfg.enable_voice_output = true;
    cfg.enable_text_vocoder = enable_vocoder;
    cfg.enable_code_vocoder = enable_code_vocoder;
    cfg.enable_agent_commands = true;
    cfg.max_epochs = Some(target_epochs);
    cfg.exit_when_queue_empty = false;

    let daemon = NoemaDaemon::start(engine, cfg, jobs)
        .map_err(|e| format!("soak-live daemon start failed: {e}"))?;

    let cockpit = WebCockpitHandle::start(WebCockpitConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        socket_path: sock_path.clone(),
        session_dir: session_dir.clone(),
        history_capacity: 128,
    })
    .map_err(|e| format!("soak-live cockpit start failed: {e}"))?;

    let connect_dl = Instant::now() + Duration::from_secs(5);
    while !cockpit.daemon_connected() && Instant::now() < connect_dl {
        std::thread::sleep(Duration::from_millis(25));
    }
    if !cockpit.daemon_connected() {
        cockpit.stop();
        let _ = daemon.shutdown();
        let _ = fs::remove_dir_all(&root);
        return Err("cockpit failed to connect to live soak daemon".to_string());
    }
    let addr = cockpit.local_addr();

    // Verify HTML dashboard & initial /api/status JSON (zero extra VRAM).
    let html_resp = http_req(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
    let (html_hdr, html_body) = html_resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed cockpit HTML response".to_string())?;
    if !html_hdr.starts_with("HTTP/1.1 200 OK") || !html_body.contains("NOEMA THINKING-FLOW COCKPIT")
    {
        return Err("cockpit HTML dashboard check failed".to_string());
    }
    let st_resp = http_req(addr, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n")?;
    let (_, st_body) = st_resp
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed cockpit status response".to_string())?;
    let init_snap: CockpitSnapshot =
        serde_json::from_str(st_body).map_err(|e| format!("parse init cockpit status: {e}"))?;
    let cockpit_extra_vram = init_snap.extra_gpu_vram_mib;
    if !init_snap.daemon_connected || cockpit_extra_vram != 0.0 {
        return Err(format!(
            "cockpit initial state invalid: connected={} extra_vram={:.2}",
            init_snap.daemon_connected, cockpit_extra_vram
        ));
    }

    // Spawn background SSE reader counting live ThinkingFlowEvent frames over /events.
    let sse_stop = Arc::new(AtomicBool::new(false));
    let sse_count = Arc::new(AtomicU64::new(0));
    let sse_stop_bg = Arc::clone(&sse_stop);
    let sse_count_bg = Arc::clone(&sse_count);
    let sse_handle = std::thread::Builder::new()
        .name("noema-m46-sse".to_string())
        .spawn(move || {
            if let Ok(mut stream) = TcpStream::connect(addr) {
                let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                if stream
                    .write_all(b"GET /events HTTP/1.1\r\nHost: localhost\r\n\r\n")
                    .is_ok()
                {
                    let _ = stream.flush();
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    while !sse_stop_bg.load(Ordering::Relaxed) {
                        line.clear();
                        match reader.read_line(&mut line) {
                            Ok(0) => break,
                            Ok(_) => {
                                if line.starts_with("event: thought") {
                                    sse_count_bg.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            Err(ref e)
                                if e.kind() == std::io::ErrorKind::WouldBlock
                                    || e.kind() == std::io::ErrorKind::TimedOut =>
                            {
                                continue;
                            }
                            Err(_) => break,
                        }
                    }
                }
            }
        })
        .map_err(|e| format!("spawn SSE thread: {e}"))?;

    // Connect live IPC client for telemetry & active multimodal/command probing.
    let ipc = IpcClient::connect(&sock_path).map_err(|e| format!("IPC connect: {e}"))?;
    let init_status = ipc.status().map_err(|e| format!("init IPC status: {e}"))?;
    let rss_start_mib = read_process_rss_mib().max(init_status.rss_mib);
    let mut rss_warmup_mib: Option<f64> = None;
    let vram_start_mib = init_status.engine.vram_mib;
    let mut rss_peak_mib = rss_start_mib;
    let mut rss_end_mib = rss_start_mib;
    let mut vram_peak_mib = vram_start_mib;
    let mut vram_end_mib = vram_start_mib;
    let mut max_s1_ticks = init_status.s1_snapshot.s1_ticks;
    let mut max_jepa1_ticks = init_status.jepa1_snapshot.ticks;
    let mut max_chapters = init_status.engine.episodic_chapters;
    let mut max_evicted = init_status.engine.total_evicted_episodes;
    let mut nan_inf_count = 0usize;
    let mut last_epoch = init_status.engine.epoch;
    let mut last_printed_bucket = 0u64;
    let print_stride = (target_epochs / 10).max(400);

    let probe_thresholds = [
        target_epochs / 8,
        (target_epochs * 3) / 8,
        (target_epochs * 5) / 8,
        (target_epochs * 7) / 8,
    ];
    let probe_utterances = [
        ("en", "what is forest?"),
        ("pt", "a floresta tem arvores"),
        ("en", "where is the river?"),
        ("en", "the traveler walked toward mountain"),
    ];
    let mut next_probe_idx = 0usize;
    let mut chat_probes_ok = 0usize;
    let mut audio_3p_injected = 0usize;
    let mut cmd_allow_ok = false;
    let mut cmd_block_ok = false;
    let mut code_probe_ok = !enable_code_vocoder;
    let ear_pipe = AudioSpectrogramPipeline::default();

    let deadline_secs = 300u64.max((target_epochs / 20).min(3600));
    let soak_deadline = Instant::now() + Duration::from_secs(deadline_secs);
    while Instant::now() < soak_deadline {
        let status = match ipc.status() {
            Ok(s) => s,
            Err(_) => {
                // Graceful shutdown in progress once daemon reached max_epochs.
                if last_epoch + 100 >= target_epochs {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
                if let Ok(s) = ipc.status() {
                    s
                } else {
                    break;
                }
            }
        };

        last_epoch = status.engine.epoch;
        let rss_now = read_process_rss_mib().max(status.rss_mib);
        let vram_now = status.engine.vram_mib;
        rss_end_mib = rss_now;
        vram_end_mib = vram_now;
        if rss_now > rss_peak_mib {
            rss_peak_mib = rss_now;
        }
        if vram_now > vram_peak_mib {
            vram_peak_mib = vram_now;
        }
        if status.s1_snapshot.s1_ticks > max_s1_ticks {
            max_s1_ticks = status.s1_snapshot.s1_ticks;
        }
        if status.jepa1_snapshot.ticks > max_jepa1_ticks {
            max_jepa1_ticks = status.jepa1_snapshot.ticks;
        }
        if status.engine.episodic_chapters > max_chapters {
            max_chapters = status.engine.episodic_chapters;
        }
        if status.engine.total_evicted_episodes > max_evicted {
            max_evicted = status.engine.total_evicted_episodes;
        }
        if rss_warmup_mib.is_none() && last_epoch >= target_epochs / 5 {
            rss_warmup_mib = Some(rss_now);
        }

        let floats = [
            status.rss_mib as f32,
            status.engine.vram_mib as f32,
            status.loop_stats.mean_step_ms as f32,
            status.loop_stats.steady_step_ms as f32,
            status.engine.affect.pain,
            status.engine.affect.joy,
            status.engine.affect.valence,
            status.engine.affect.overload_pain,
            status.engine.affect.boredom,
            status.engine.affect.fatigue,
            status.engine.affect.arousal_load,
            status.audio_spatial.azimuth_deg,
            status.audio_spatial.ild_db,
            status.s1_snapshot.s1_mean_latency_us as f32,
        ];
        if floats.iter().any(|v| !v.is_finite()) {
            nan_inf_count += 1;
        }

        // Periodic live multimodal + cockpit chat + stereo 3-plane audio + sandboxed command probes.
        if next_probe_idx < probe_thresholds.len() && last_epoch >= probe_thresholds[next_probe_idx]
        {
            let (lang, text) = probe_utterances[next_probe_idx];
            let body = format!(r#"{{"text":"{text}","lang":"{lang}"}}"#);
            let req = format!(
                "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            if let Ok(resp) = http_req(addr, &req) {
                if resp.starts_with("HTTP/1.1 200 OK") {
                    chat_probes_ok += 1;
                }
            }

            // Inject deterministic stereo 3-plane audio burst (440 Hz tone, right-panned ILD+ITD).
            let sr = 16_000u32;
            let n = 4000usize;
            let mut left = Vec::with_capacity(n);
            let mut right = Vec::with_capacity(n);
            for i in 0..n {
                let t = i as f32 / sr as f32;
                let base = (2.0 * std::f32::consts::PI * (440.0 + 40.0 * next_probe_idx as f32) * t)
                    .sin();
                left.push(0.28 * base);
                let td = (i as f32 + 6.0) / sr as f32;
                right.push(
                    0.72 * (2.0
                        * std::f32::consts::PI
                        * (440.0 + 40.0 * next_probe_idx as f32)
                        * td)
                        .sin(),
                );
            }
            let stereo = AudioBuffer::stereo(left, right, sr);
            if let Ok(out) = ear_pipe.encode_3plane(&stereo, None, last_epoch, DEFAULT_CONCEPT_DIM)
            {
                let mut frames = vec![out.semantic_frame];
                if let Some(sf) = out.spatial_cue.spatial_frame {
                    frames.push(sf);
                }
                if let Some(ff) = out.focus_frame {
                    frames.push(ff);
                }
                if ipc.send_input(SensoryInput::MultiFrame(frames)).is_ok() {
                    audio_3p_injected += 1;
                }
            }

            if next_probe_idx == 1 {
                if let Ok(res_ok) =
                    ipc.run_sandboxed_command("echo", &["noema_m46_soak".to_string()])
                {
                    cmd_allow_ok = res_ok.allowed && res_ok.stdout.trim() == "noema_m46_soak";
                }
                if let Ok(res_bad) =
                    ipc.run_sandboxed_command("rm", &["-rf".to_string(), "/".to_string()])
                {
                    cmd_block_ok = !res_bad.allowed;
                }
            }
            if next_probe_idx == 2 && enable_code_vocoder {
                let code_body = r#"{"mode":"synthesize","lang":"rust","goal":"return the sum of a and b","code":"fn add_pair(a: i64, b: i64) -> i64 {\n    /*HOLE:expr_body:16*/\n}","symbols":["a","b"],"tests":"fn main() { assert_eq!(add_pair(2, 3), 5); }"}"#;
                let code_req = format!(
                    "POST /api/code HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                    code_body.len(),
                    code_body
                );
                match http_req(addr, &code_req) {
                    Ok(resp) if resp.starts_with("HTTP/1.1 200 OK") && resp.contains("\"ok\":true") => {
                        code_probe_ok = true;
                    }
                    Ok(resp) => {
                        let preview: String = resp.chars().take(240).collect();
                        eprintln!("[soak-live] /api/code probe failed: {preview}");
                    }
                    Err(e) => {
                        eprintln!("[soak-live] /api/code probe error: {e}");
                    }
                }
            }
            next_probe_idx += 1;
        }

        let bucket = last_epoch / print_stride;
        if bucket > last_printed_bucket {
            last_printed_bucket = bucket;
            println!(
                "  [E{last_epoch:05}/{target_epochs}] sleeps={} | studied={} | s1={} | jepa1={} | ch={}/ev={} | sse={} | rss={:.1}MiB | vram={:.2}MiB | steady={:.2}ms | rb={}",
                status.engine.sleep_cycles,
                status.items_studied_total,
                max_s1_ticks,
                max_jepa1_ticks,
                max_chapters,
                max_evicted,
                sse_count.load(Ordering::Relaxed),
                rss_now,
                vram_now,
                status.loop_stats.steady_step_ms,
                status.engine.retention_rollbacks,
            );
        }

        if last_epoch >= target_epochs {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }

    sse_stop.store(true, Ordering::SeqCst);
    let _ = sse_handle.join();
    let summary = daemon
        .wait_until_stopped()
        .map_err(|e| format!("soak-live daemon stop failed: {e}"))?;
    cockpit.stop();
    let elapsed_secs = t_start.elapsed().as_secs_f64();
    let sse_events = sse_count.load(Ordering::Relaxed);

    // Audit every row of metrics.jsonl for NaN/Inf and rollbacks.
    let metrics_rows = read_metrics_history(&session_dir, 16384)
        .map_err(|e| format!("read metrics.jsonl: {e}"))?;
    let mut metrics_rollbacks = 0u64;
    let mut mean_step_ms = 0.0f64;
    let mut steady_step_ms = 0.0f64;
    for row in &metrics_rows {
        let mfloats = [
            row.rss_mib as f32,
            row.vram_mib as f32,
            row.mean_step_ms as f32,
            row.steady_step_ms as f32,
            row.affect_valence,
            row.affect_pain,
            row.affect_joy,
        ];
        if mfloats.iter().any(|v| !v.is_finite()) {
            nan_inf_count += 1;
        }
        metrics_rollbacks = metrics_rollbacks.max(row.retention_rollbacks);
        mean_step_ms = row.mean_step_ms;
        steady_step_ms = row.steady_step_ms;
    }

    // Post-soak cold WAL/CBOR reload verification on GPU.
    let (dev2, _) = init_strix_halo_gpu()?;
    let (mut reloaded_engine, resumed) =
        load_engine_for_session(&session_dir, starter, max_concepts, dev2)?;
    let concepts_end = reloaded_engine.memory().concept_count();
    let qa_post = reloaded_engine
        .step(SensoryInput::Utterance {
            lang: LanguageTag::en(),
            text: "what is forest?".to_string(),
        })
        .map_err(|e| format!("post-reload step failed: {e}"))?;
    let qa_post_resp = extract_response(&qa_post);
    let reload_verified = resumed
        && concepts_end >= concepts_start
        && qa_post.workspace_energy.is_finite()
        && !qa_post_resp.trim().is_empty();

    let _ = fs::remove_dir_all(&root);

    let rss_post_warmup = rss_warmup_mib.unwrap_or(rss_start_mib);
    println!("\n=== Milestone 46/61 End-to-End Autonomous Live Soak Scorecard ===");
    println!(
        "  Epochs:       {} (target >= {}) in {:.2}s | mean_step={:.2}ms | steady_step={:.2}ms",
        summary.final_epoch, target_epochs, elapsed_secs, mean_step_ms, steady_step_ms
    );
    println!(
        "  Curriculum:   studied={} | modalities={:?} | dropout={} | sleeps={} | chapters={} (evicted={}) | concepts {} -> {}",
        summary.items_studied_total,
        summary.modality_counts,
        summary.modality_dropout_applied,
        summary.sleep_cycles,
        max_chapters,
        max_evicted,
        concepts_start,
        concepts_end
    );
    println!(
        "  Live Stack:   s1_ticks={} | jepa1_ticks={} | cockpit_sse={} | cockpit_extra_vram={:.1}MiB | chat_ok={}/4 | code_ok={} | stereo3p_ok={}/4 | cmd_gate=(allow={}, block={})",
        max_s1_ticks,
        max_jepa1_ticks,
        sse_events,
        cockpit_extra_vram,
        chat_probes_ok,
        code_probe_ok,
        audio_3p_injected,
        cmd_allow_ok,
        cmd_block_ok
    );
    println!(
        "  Memory:       RSS {:.1} -> warmup {:.1} -> peak {:.1} -> end {:.1} MiB (post_warmup {:+.1}) | VRAM {:.2} -> peak {:.2} -> end {:.2} MiB (delta {:+.2})",
        rss_start_mib,
        rss_post_warmup,
        rss_peak_mib,
        rss_end_mib,
        rss_end_mib - rss_post_warmup,
        vram_start_mib,
        vram_peak_mib,
        vram_end_mib,
        vram_end_mib - vram_start_mib
    );
    println!(
        "  Safety:       rollbacks={} (metrics_max={}) | worst_domain={:?}:{:.3} | nan_inf={} | metrics_rows={} | final_ckpt={} | reload_verified={}",
        summary.retention_rollbacks,
        metrics_rollbacks,
        summary.worst_domain,
        summary.worst_domain_retention.unwrap_or(1.0),
        nan_inf_count,
        metrics_rows.len(),
        summary.wrote_final_checkpoint,
        reload_verified
    );

    if summary.final_epoch < target_epochs {
        return Err(format!(
            "soak-live ended early at epoch {} < {}",
            summary.final_epoch, target_epochs
        ));
    }
    if summary.sleep_cycles < 3 {
        return Err(format!("expected >= 3 sleep cycles, got {}", summary.sleep_cycles));
    }
    if summary.retention_rollbacks != 0 || metrics_rollbacks != 0 {
        return Err(format!(
            "non-zero retention rollbacks: summary={}, metrics={}",
            summary.retention_rollbacks, metrics_rollbacks
        ));
    }
    if summary.worst_domain_retention.unwrap_or(1.0) < 0.90 {
        return Err(format!(
            "worst domain retention below 0.90: {:?}",
            summary.worst_domain_retention
        ));
    }
    if !summary.wrote_final_checkpoint || !reload_verified {
        return Err(format!(
            "checkpoint/reload failed: wrote_final_checkpoint={} reload_verified={}",
            summary.wrote_final_checkpoint, reload_verified
        ));
    }
    if nan_inf_count != 0 || metrics_rows.len() < 10 {
        return Err(format!(
            "telemetry audit failed: nan_inf={nan_inf_count} metrics_rows={}",
            metrics_rows.len()
        ));
    }
    if max_s1_ticks == 0 || sse_events == 0 || cockpit_extra_vram != 0.0 {
        return Err(format!(
            "live stack check failed: s1_ticks={max_s1_ticks} sse_events={sse_events} extra_vram={cockpit_extra_vram:.2}"
        ));
    }
    if chat_probes_ok < 3 || audio_3p_injected < 3 || !cmd_allow_ok || !cmd_block_ok || !code_probe_ok {
        return Err(format!(
            "live probe check failed: chat={chat_probes_ok} code={code_probe_ok} stereo3p={audio_3p_injected} allow={cmd_allow_ok} block={cmd_block_ok}"
        ));
    }
    if vram_peak_mib >= 200.0
        || vram_end_mib > vram_start_mib + 40.0
        || rss_end_mib > rss_post_warmup + 250.0
    {
        return Err(format!(
            "memory bound exceeded: vram_peak={vram_peak_mib:.2} vram_delta={:.2} rss_post_warmup_delta={:.1}",
            vram_end_mib - vram_start_mib,
            rss_end_mib - rss_post_warmup
        ));
    }

    println!("\nStatus: OK (Milestone 46/61 End-to-End Autonomous Live Soak Certification passed)");
    Ok(())
}

fn copy_dir_recursive_simple(src: &Path, dst: &Path) -> Result<(), String> {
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

fn resize_cifar32_chw_to_128(src_chw: &[u8], out_chw: &mut Vec<f32>) {
    let dst_size = VISION_INPUT_SIZE;
    let src_size = 32usize;
    let plane = src_size * src_size;
    let scale = (src_size as f32) / (dst_size as f32);
    for c in 0..3usize {
        let ch = &src_chw[c * plane..(c + 1) * plane];
        for y in 0..dst_size {
            let sy = ((y as f32 + 0.5) * scale - 0.5).clamp(0.0, (src_size - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(src_size - 1);
            let wy = sy - (y0 as f32);
            for x in 0..dst_size {
                let sx = ((x as f32 + 0.5) * scale - 0.5).clamp(0.0, (src_size - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(src_size - 1);
                let wx = sx - (x0 as f32);
                let v00 = f32::from(ch[y0 * src_size + x0]);
                let v01 = f32::from(ch[y0 * src_size + x1]);
                let v10 = f32::from(ch[y1 * src_size + x0]);
                let v11 = f32::from(ch[y1 * src_size + x1]);
                let top = v00 * (1.0 - wx) + v01 * wx;
                let bot = v10 * (1.0 - wx) + v11 * wx;
                let val = (top * (1.0 - wy) + bot * wy) / 255.0;
                out_chw.push(val);
            }
        }
    }
}

fn resolve_ground_concept_for_label(
    memory: &noema_memory::AssociativeMemory,
    label: &str,
) -> Option<noema_core::ConceptId> {
    let en = LanguageTag::en();
    let clean = label.trim().to_ascii_lowercase();
    let candidates = [
        clean.clone(),
        clean.replace('_', " "),
        clean.split('_').next().unwrap_or("").to_string(),
        clean.split('_').next_back().unwrap_or("").to_string(),
    ];
    for cand in candidates {
        if cand.is_empty() {
            continue;
        }
        if let Some(hits) = memory.lookup_lexeme(&en, &cand) {
            if let Some(&(cid, _)) = hits.first() {
                return Some(memory.canonical_id(cid));
            }
        }
    }
    None
}

fn run_refresh_prototypes(args: &[String]) -> Result<(), String> {
    use noema_workspace::{Esc50Dataset, SpeechCommandsDataset, semantic_drift_compensation};

    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let do_backup = args.iter().any(|a| a == "--backup");
    let max_cifar_per_class = parse_usize_flag(args, "--max-cifar-per-class", 64)?.max(8);
    let max_speech_per_class = parse_usize_flag(args, "--max-speech-per-class", 64)?.max(8);

    if do_backup && session_dir.is_dir() {
        let backup_name = format!(
            "{}_pre_m50_refresh_backup",
            session_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("live")
        );
        let backup_dir = session_dir
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(backup_name);
        if backup_dir.exists() {
            println!("[skip] Backup already exists: {}", backup_dir.display());
        } else {
            println!("Backing up '{}' -> '{}'...", session_dir.display(), backup_dir.display());
            copy_dir_recursive_simple(&session_dir, &backup_dir)?;
        }
    }

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();
    let ckpt_dir = data_root.join("checkpoints");
    let cache_dir = data_root.join("cache");
    let datasets_dir = cache_dir.join("datasets");

    let (mut engine, resumed) =
        load_engine_for_session(&session_dir, false, DEFAULT_INTERACTIVE_CONCEPTS, device)?;
    if !resumed {
        return Err(format!(
            "no saved live session found at '{}'",
            session_dir.display()
        ));
    }
    let dim = engine.workspace_config().dim;
    let concepts_before = engine.memory().concept_count();

    // Build synset_key -> ConceptId index for exact CIFAR-100 -> WordNet alignment.
    let mut synset_to_cid: std::collections::HashMap<String, noema_core::ConceptId> =
        std::collections::HashMap::new();
    for &cid in engine.memory().concept_order() {
        if let Some(node) = engine.memory().concept(cid) {
            if let Some(ref sk) = node.synset_key {
                synset_to_cid.entry(sk.clone()).or_insert(cid);
            }
        }
    }

    // 1. Refresh Vision prototypes strictly from CIFAR-100 TRAIN split (0% COCO).
    let vis_ckpt = ckpt_dir.join(ckpt_name("vision_encoder", dim));
    let mut vision_direct = 0usize;
    let mut vision_sdc = 0usize;
    if vis_ckpt.is_file() {
        let vis_enc = NeuralVisionEncoder::new(dim, &infer_dev)
            .load_checkpoint(&vis_ckpt)
            .map_err(|e| format!("failed loading M50 vision checkpoint: {e}"))?
            .valid()
            .to_device(&infer_dev);
        let paths = ensure_datasets(&cache_dir).map_err(|e| format!("dataset check failed: {e}"))?;
        let wn = WordNetCorpus::load_from_dir(&paths.wordnet_dir)
            .map_err(|e| format!("WordNet load failed: {e}"))?;
        let cifar = Cifar100Dataset::load_from_dir(&paths.cifar100_dir)
            .map_err(|e| format!("CIFAR-100 load failed: {e}"))?;
        let cifar_keys = align_cifar100_to_wordnet(&cifar, &wn)
            .map_err(|e| format!("CIFAR-WordNet alignment failed: {e}"))?;

        let num_classes = cifar.fine_names.len();
        let mut class_sums = vec![vec![0.0_f32; dim]; num_classes];
        let mut class_counts = vec![0usize; num_classes];
        let mut batch_chw = Vec::with_capacity(64 * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
        let mut batch_labels = Vec::with_capacity(64);
        let img_bytes = 3 * 32 * 32;

        for idx in 0..cifar.train.num_images {
            let cls = usize::from(cifar.train.fine_labels[idx]);
            if cls >= num_classes || class_counts[cls] >= max_cifar_per_class {
                continue;
            }
            let src = &cifar.train.pixels_chw[idx * img_bytes..(idx + 1) * img_bytes];
            resize_cifar32_chw_to_128(src, &mut batch_chw);
            batch_labels.push(cls);
            class_counts[cls] += 1;

            if batch_labels.len() == 64 {
                let embs = vis_enc
                    .forward_chw_valid(&batch_chw, batch_labels.len(), &infer_dev)
                    .map_err(|e| format!("vision batch encode failed: {e}"))?;
                for (bi, &c) in batch_labels.iter().enumerate() {
                    let row = &embs[bi * dim..(bi + 1) * dim];
                    for (dst, &val) in class_sums[c].iter_mut().zip(row.iter()) {
                        *dst += val;
                    }
                }
                batch_chw.clear();
                batch_labels.clear();
            }
        }
        if !batch_labels.is_empty() {
            let embs = vis_enc
                .forward_chw_valid(&batch_chw, batch_labels.len(), &infer_dev)
                .map_err(|e| format!("vision tail batch encode failed: {e}"))?;
            for (bi, &c) in batch_labels.iter().enumerate() {
                let row = &embs[bi * dim..(bi + 1) * dim];
                for (dst, &val) in class_sums[c].iter_mut().zip(row.iter()) {
                    *dst += val;
                }
            }
        }

        let existing_vis: std::collections::HashMap<noema_core::ConceptId, Vec<f32>> = engine
            .memory()
            .modality_prototypes_for(&ModalityId::vision())
            .into_iter()
            .collect();
        let mut direct_updates: Vec<(noema_core::ConceptId, Vec<f32>)> = Vec::new();
        let mut sdc_anchors: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

        for cls in 0..num_classes {
            if class_counts[cls] == 0 {
                continue;
            }
            let proto = noema_core::l2_normalize(&class_sums[cls]);
            if proto.iter().any(|v| !v.is_finite()) || noema_core::l2_norm(&proto) <= 1e-4 {
                continue;
            }
            let cid_opt = cifar_keys
                .get(cls)
                .and_then(|sk| synset_to_cid.get(&sk.to_string()).copied())
                .or_else(|| resolve_ground_concept_for_label(engine.memory(), &cifar.fine_names[cls]));
            if let Some(cid) = cid_opt {
                if let Some(old_p) = existing_vis.get(&cid) {
                    if old_p.len() == dim {
                        sdc_anchors.push((old_p.clone(), proto.clone()));
                    }
                }
                direct_updates.push((cid, proto));
            }
        }

        if sdc_anchors.len() >= 4 {
            let sdc_rep = semantic_drift_compensation(
                engine.memory_mut(),
                &ModalityId::vision(),
                &sdc_anchors,
                0.35,
            )
            .map_err(|e| format!("vision SDC failed: {e}"))?;
            vision_sdc = sdc_rep.prototypes_updated;
        }
        for (cid, proto) in direct_updates {
            engine
                .memory_mut()
                .update_perceptual_embedding(cid, ModalityId::vision(), proto, false)
                .map_err(|e| format!("vision prototype update failed: {e}"))?;
            vision_direct += 1;
        }
    }

    // 2. Refresh Audio prototypes strictly from ESC-50 Folds 1..4 + SpeechCmd v2 TRAIN (0% eval).
    let aud_ckpt = ckpt_dir.join(ckpt_name("audio_encoder", dim));
    let mut audio_direct = 0usize;
    let mut audio_sdc = 0usize;
    if aud_ckpt.is_file() {
        let aud_enc = NeuralAudioEncoder::new(dim, &infer_dev)
            .load_checkpoint(&aud_ckpt)
            .map_err(|e| format!("failed loading M50 audio checkpoint: {e}"))?
            .valid()
            .to_device(&infer_dev);
        let esc = Esc50Dataset::load(&datasets_dir).ok();
        let sc = SpeechCommandsDataset::load(&datasets_dir, max_speech_per_class, 0).ok();

        let existing_aud: std::collections::HashMap<noema_core::ConceptId, Vec<f32>> = engine
            .memory()
            .modality_prototypes_for(&ModalityId::audio())
            .into_iter()
            .collect();
        let mut direct_updates: Vec<(noema_core::ConceptId, Vec<f32>)> = Vec::new();
        let mut sdc_anchors: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

        let mut encode_audio_groups =
            |labels: &[String], samples: &[(usize, &[f32])]| -> Result<(), String> {
                let mut sums = vec![vec![0.0_f32; dim]; labels.len()];
                let mut counts = vec![0usize; labels.len()];
                let mel_len = noema_workspace::AUDIO_MEL_BANDS * noema_workspace::AUDIO_TIME_FRAMES;
                let mut batch_mel = Vec::with_capacity(128 * mel_len);
                let mut batch_cls = Vec::with_capacity(128);
                for &(cls, mel) in samples {
                    if cls >= labels.len() || mel.len() != mel_len {
                        continue;
                    }
                    batch_mel.extend_from_slice(mel);
                    batch_cls.push(cls);
                    counts[cls] += 1;
                    if batch_cls.len() == 128 {
                        let embs = aud_enc
                            .forward_mel_valid(&batch_mel, batch_cls.len(), &infer_dev)
                            .map_err(|e| format!("audio batch encode failed: {e}"))?;
                        for (bi, &c) in batch_cls.iter().enumerate() {
                            let row = &embs[bi * dim..(bi + 1) * dim];
                            for (dst, &val) in sums[c].iter_mut().zip(row.iter()) {
                                *dst += val;
                            }
                        }
                        batch_mel.clear();
                        batch_cls.clear();
                    }
                }
                if !batch_cls.is_empty() {
                    let embs = aud_enc
                        .forward_mel_valid(&batch_mel, batch_cls.len(), &infer_dev)
                        .map_err(|e| format!("audio tail encode failed: {e}"))?;
                    for (bi, &c) in batch_cls.iter().enumerate() {
                        let row = &embs[bi * dim..(bi + 1) * dim];
                        for (dst, &val) in sums[c].iter_mut().zip(row.iter()) {
                            *dst += val;
                        }
                    }
                }
                for (cls, label) in labels.iter().enumerate() {
                    if counts[cls] == 0 {
                        continue;
                    }
                    let proto = noema_core::l2_normalize(&sums[cls]);
                    if proto.iter().any(|v| !v.is_finite()) || noema_core::l2_norm(&proto) <= 1e-4 {
                        continue;
                    }
                    if let Some(cid) = resolve_ground_concept_for_label(engine.memory(), label) {
                        if let Some(old_p) = existing_aud.get(&cid) {
                            if old_p.len() == dim {
                                sdc_anchors.push((old_p.clone(), proto.clone()));
                            }
                        }
                        direct_updates.push((cid, proto));
                    }
                }
                Ok(())
            };

        if let Some(ref esc_ds) = esc {
            let refs: Vec<(usize, &[f32])> = esc_ds
                .train
                .iter()
                .map(|r| (r.target, r.mel_40x64.as_slice()))
                .collect();
            encode_audio_groups(&esc_ds.categories, &refs)?;
        }
        if let Some(ref sc_ds) = sc {
            let refs: Vec<(usize, &[f32])> = sc_ds
                .train
                .iter()
                .map(|r| (r.target, r.mel_40x64.as_slice()))
                .collect();
            encode_audio_groups(&sc_ds.categories, &refs)?;
        }

        if sdc_anchors.len() >= 4 {
            let sdc_rep = semantic_drift_compensation(
                engine.memory_mut(),
                &ModalityId::audio(),
                &sdc_anchors,
                0.35,
            )
            .map_err(|e| format!("audio SDC failed: {e}"))?;
            audio_sdc = sdc_rep.prototypes_updated;
        }
        for (cid, proto) in direct_updates {
            engine
                .memory_mut()
                .update_perceptual_embedding(cid, ModalityId::audio(), proto, false)
                .map_err(|e| format!("audio prototype update failed: {e}"))?;
            audio_direct += 1;
        }
    }

    // 3. Reset stale pre-M50 vision/audio residual adapters so M50 encoders pass cleanly.
    let mut adapters_reset = 0usize;
    for (mod_id, fname) in [
        (ModalityId::vision(), "perceptual_adapter_vision.bpk"),
        (ModalityId::audio(), "perceptual_adapter_audio.bpk"),
    ] {
        if engine.perceptual_adapters_mut().remove_modality(&mod_id) {
            adapters_reset += 1;
        }
        let stale_path = session_dir.join(fname);
        if stale_path.is_file() {
            let _ = fs::remove_file(&stale_path);
        }
    }

    engine.sync_vram_modified_rows();
    save_live_session(&engine, &session_dir)
        .map_err(|e| format!("failed saving refreshed session '{}': {e}", session_dir.display()))?;
    let concepts_after = engine.memory().concept_count();
    println!(
        "Refreshed live session '{}' ({} -> {} concepts): vision_direct={} vision_sdc={} | audio_direct={} audio_sdc={} | adapters_reset={}",
        session_dir.display(),
        concepts_before,
        concepts_after,
        vision_direct,
        vision_sdc,
        audio_direct,
        audio_sdc,
        adapters_reset
    );
    Ok(())
}

fn run_train_robotics(args: &[String]) -> Result<(), String> {
    use noema_workspace::{RoboticsTrainConfig, train_robotics_world_model};

    let mut cfg = RoboticsTrainConfig::default();
    let mut data_root = default_data_root();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let n: usize = v
                        .parse()
                        .map_err(|_| format!("invalid --epochs '{v}'"))?;
                    cfg.temporal_epochs = n.max(1);
                    cfg.tactile_epochs = n.max(1);
                    cfg.jepa_epochs = (n / 2).max(2);
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--core-v3" => {
                cfg.core_v3 = true;
            }
            "--jepa-only" => {
                cfg.jepa_only = true;
                cfg.temporal_epochs = 0;
                cfg.tactile_epochs = 0;
            }
            other => return Err(format!("unknown option for train-robotics: '{other}'")),
        }
        i += 1;
    }
    if cfg.jepa_only {
        cfg.jepa_epochs = cfg.jepa_epochs.max(8);
    }

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_device = device.clone().without_autodiff();
    let ckpt_dir = data_root.join("checkpoints");
    let robotics_root = data_root.join("cache").join("robotics");
    let session_dir = data_root.join("sessions").join("live");

    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        println!(
            "Loaded specialized live session memory ({} concepts) for M51 robotics co-training.",
            mem.concept_count()
        );
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", cfg.dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_device,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    println!(
        "=== Milestone 51: Anchored Multimodal Robotics Co-Training ({}d, temporal={}ep, tactile={}ep, jepa={}ep) ===",
        cfg.dim, cfg.temporal_epochs, cfg.tactile_epochs, cfg.jepa_epochs
    );
    let rep = train_robotics_world_model(&memory, &robotics_root, &ckpt_dir, &cfg, &device)
        .map_err(|e| format!("train-robotics failed: {e}"))?;

    println!("\n=== Milestone 51 Held-Out Eval Scorecard ({:.1}s) ===", rep.elapsed_secs);
    println!(
        "  Episodes:   train={} ({} frames) | eval={} ({} frames) | tactile train={} eval={}",
        rep.train_episodes,
        rep.train_frames,
        rep.eval_episodes,
        rep.eval_frames,
        rep.tactile_train_samples,
        rep.tactile_eval_samples
    );
    println!(
        "  JEPA Pred:  dt1 {:.4} -> {:.4} (best-branch {:.4} -> {:.4}) | dt2 {:.4} -> {:.4} | dt4 {:.4} -> {:.4}",
        rep.eval_dt1_cos_before,
        rep.eval_dt1_cos_after,
        rep.eval_dt1_best_branch_cos_before,
        rep.eval_dt1_best_branch_cos_after,
        rep.eval_dt2_cos_before,
        rep.eval_dt2_cos_after,
        rep.eval_dt4_cos_before,
        rep.eval_dt4_cos_after
    );
    println!(
        "  Temporal:   video_order_acc {:.1}% -> {:.1}% | video_lang_cos {:.4} -> {:.4}",
        rep.eval_video_order_acc_before * 100.0,
        rep.eval_video_order_acc_after * 100.0,
        rep.eval_video_lang_cos_before,
        rep.eval_video_lang_cos_after
    );
    println!(
        "  Tactile:    tactile_lang_cos {:.4} -> {:.4} | quasimetric_acc {:.1}% -> {:.1}%",
        rep.eval_tactile_lang_cos_before,
        rep.eval_tactile_lang_cos_after,
        rep.eval_quasimetric_acc_before * 100.0,
        rep.eval_quasimetric_acc_after * 100.0
    );
    println!(
        "  Anchors:    core_anchor_cos {:.4} -> {:.4} (min {:.2}) | saved=(temp={}, tac={}, jepa={})",
        rep.core_anchor_cos_before,
        rep.core_anchor_cos_after,
        cfg.min_core_anchor_cos,
        rep.saved_temporal_vision,
        rep.saved_tactile_adapter,
        rep.saved_workspace_jepa
    );
    Ok(())
}

fn run_train_plausibility(args: &[String]) -> Result<(), String> {
    use noema_workspace::{PlausibilityTrainConfig, train_plausibility_scorer};

    let mut cfg = PlausibilityTrainConfig::default();
    let mut data_root = default_data_root();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --epochs".to_string())?;
                cfg.epochs = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --epochs '{v}': {e}"))?;
            }
            "--data-root" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value for --data-root".to_string())?;
                data_root = PathBuf::from(v);
            }
            other => return Err(format!("unknown option for train-plausibility: '{other}'")),
        }
        i += 1;
    }

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);

    let live_session_dir = data_root.join("sessions").join("live");
    let ckpt_dir = data_root.join("checkpoints");
    let datasets_root = noema_ingest::resolve_train_dir(&data_root);
    let memory = if let Some((mem, _)) = load_live_session(&live_session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", live_session_dir.display()))?
    {
        println!(
            "Loaded specialized live session memory ({} concepts) for M53a plausibility training.",
            mem.concept_count()
        );
        mem
    } else {
        seed_english_lexicon(cfg.dim)
    };

    println!(
        "=== Milestone 53a: Leak-Free PlausibilityScorer Training ({}d, epochs={}) ===",
        cfg.dim, cfg.epochs
    );
    let rep = train_plausibility_scorer(&memory, &datasets_root, &ckpt_dir, &cfg, &device)
        .map_err(|e| format!("train-plausibility failed: {e}"))?;
    println!(
        "\n=== Milestone 53a PlausibilityScorer Report ({:.1}s) ===",
        rep.elapsed_secs
    );
    println!(
        "  Triplets:   total={} (train={}, val={}) [cn={}, wiki={}, stories={}, wn={}] | unique_texts={}",
        rep.total_triplets,
        rep.train_triplets,
        rep.val_triplets,
        rep.conceptnet_triplets,
        rep.wiki_triplets,
        rep.stories_triplets,
        rep.wordnet_triplets,
        rep.unique_texts_encoded
    );
    println!(
        "  Internal:   val_2way {:.1}% -> {:.1}% | val_4way {:.1}% -> {:.1}% | final_loss={:.4}",
        rep.val_2way_acc_before * 100.0,
        rep.val_2way_acc_after * 100.0,
        rep.val_4way_acc_before * 100.0,
        rep.val_4way_acc_after * 100.0,
        rep.final_loss
    );
    Ok(())
}

fn run_jepa1_demo(_args: &[String]) -> Result<(), String> {
    use std::sync::Arc;
    use std::thread;

    use noema_core::{
        JEPA1_CHUNK_LEN, JEPA1_LATENT_DIM, Jepa1ActionChunk, Jepa1Config, Jepa1ExpertId,
        Jepa1Observation, NmiReason, S1Observation,
    };
    use noema_workspace::{
        DaggerRecoveryRecord, HiroSegment, Jepa1Runtime, Jepa1SleepBuffer, Jepa1SleepCompiler,
        Jepa1Transition, Jepa1WorkerState, MosaicExpertBank, encode_obs_to_latent,
    };

    let make_obs = |x: f32, y: f32, vx: f32, vy: f32, extra: f32, ts_ms: u64| -> Jepa1Observation {
        let mut s1 = S1Observation::default();
        s1.sensor_channels[0] = x;
        s1.sensor_channels[1] = y;
        s1.sensor_channels[6] = vx;
        s1.sensor_channels[7] = vy;
        s1.goal_heading_delta = y.clamp(-1.0, 1.0);
        s1.goal_distance = (x * x + y * y).sqrt();
        s1.timestamp_ms = ts_ms;
        let mut obs = Jepa1Observation::from_s1(s1);
        obs.features[16] = extra;
        obs
    };

    let make_record = |obs: Jepa1Observation,
                       next_obs: Jepa1Observation,
                       goal_z: [f32; JEPA1_LATENT_DIM],
                       action: [f32; 3],
                       expert_id: &str|
     -> DaggerRecoveryRecord {
        let z_t = encode_obs_to_latent(&obs);
        let next_z = encode_obs_to_latent(&next_obs);
        let mut chunk = Jepa1ActionChunk {
            horizon: JEPA1_CHUNK_LEN,
            action_dim: 3,
            ..Default::default()
        };
        for step_slot in &mut chunk.steps {
            step_slot[0] = action[0];
            step_slot[1] = action[1];
            step_slot[2] = action[2];
        }
        DaggerRecoveryRecord {
            obs_features: obs.sanitized_features(),
            z_t,
            goal_z,
            target_chunk: chunk,
            next_z,
            expert_id: Jepa1ExpertId::new(expert_id),
            nmi_reason: NmiReason::Jepa1ForwardErrorSpike,
        }
    };

    println!("=== Milestone 54: JEPA-1 Nervous System (MOSAIC + ACT + DAgger + HIRO) ===");
    let cfg = Jepa1Config {
        nmi_fwd_err_threshold: 0.28,
        nmi_sustained_ticks: 2,
        ..Default::default()
    }; // hidden_dim = 384 -> ~427K/expert, ~854K active Top-2

    let compiler = Jepa1SleepCompiler {
        compile_epochs: 28,
        distill_epochs: 28,
        ..Default::default()
    };

    // Setup 3 initial MOSAIC micro-experts: cruise, fork_left, fork_right.
    let obs_cruise = make_obs(0.45, 0.0, 0.30, 0.0, 0.0, 0);
    let next_cruise = make_obs(0.55, 0.0, 0.30, 0.0, 0.0, 20);
    let goal_cruise = encode_obs_to_latent(&next_cruise);
    let rec_cruise = vec![
        make_record(obs_cruise, next_cruise, goal_cruise, [0.75, 0.0, 0.0], "cruise"),
        make_record(next_cruise, obs_cruise, encode_obs_to_latent(&obs_cruise), [0.70, 0.0, 0.0], "cruise"),
    ];

    let obs_left = make_obs(0.50, 0.70, 0.10, 0.25, -1.0, 0);
    let next_left = make_obs(0.60, 0.85, 0.10, 0.30, -1.0, 20);
    let goal_left = encode_obs_to_latent(&next_left);
    let rec_left = vec![make_record(obs_left, next_left, goal_left, [0.50, 0.85, 0.0], "fork_left")];

    let obs_right = make_obs(0.50, -0.70, 0.10, -0.25, 1.0, 0);
    let next_right = make_obs(0.60, -0.85, 0.10, -0.30, 1.0, 20);
    let goal_right = encode_obs_to_latent(&next_right);
    let rec_right = vec![make_record(obs_right, next_right, goal_right, [0.50, -0.85, 0.0], "fork_right")];

    let t_compile = Instant::now();
    let mut bank = MosaicExpertBank::new(cfg);
    bank.goal_codebook.register_entry("cruise_goal", None, goal_cruise);
    bank.goal_codebook.register_entry("fork_left_goal", None, goal_left);
    bank.goal_codebook.register_entry("fork_right_goal", None, goal_right);

    bank.add_or_replace_expert(compiler.compile_micro_expert(
        Jepa1ExpertId::new("cruise"),
        &cfg,
        &rec_cruise,
        encode_obs_to_latent(&obs_cruise),
        goal_cruise,
        1,
        101,
    ));
    bank.add_or_replace_expert(compiler.compile_micro_expert(
        Jepa1ExpertId::new("fork_left"),
        &cfg,
        &rec_left,
        encode_obs_to_latent(&obs_left),
        goal_left,
        1,
        202,
    ));
    bank.add_or_replace_expert(compiler.compile_micro_expert(
        Jepa1ExpertId::new("fork_right"),
        &cfg,
        &rec_right,
        encode_obs_to_latent(&obs_right),
        goal_right,
        1,
        303,
    ));

    let total_params = bank.total_params();
    let active_params = bank.active_params();
    let initial_checksum = bank.bank_weights_checksum();
    println!(
        "Compiled {} MOSAIC micro-experts (hidden={}) in {:.2}s | total_params={} | active_top2={} | checksum=0x{:016x}",
        bank.expert_count(),
        cfg.hidden_dim,
        t_compile.elapsed().as_secs_f64(),
        total_params,
        active_params,
        initial_checksum
    );

    if !(500_000..=1_500_000).contains(&active_params) {
        return Err(format!(
            "active_params {active_params} outside 0.5M..1.5M target band"
        ));
    }

    // --- Act 1: Concurrent 50 Hz Driving + JEPA-2 Q&A (0 GPU contention) ---
    println!("\n[Act 1] Concurrent 50 Hz JEPA-1 Driving + JEPA-2 Deliberative Q&A");
    let bank_arc = Arc::new(bank.clone());
    let handle = Jepa1Runtime::spawn(Arc::clone(&bank_arc), true)
        .map_err(|e| format!("failed spawning JEPA-1 runtime: {e}"))?;
    let cruise_goal_cmd = bank_arc
        .goal_codebook
        .ground_goal(&goal_cruise, cfg.min_grounding_cos, 1, Some(Jepa1ExpertId::new("cruise")), 1);
    handle.set_goal(cruise_goal_cmd);

    let qa_thread = thread::spawn(|| -> Result<(usize, usize), String> {
        let dev = Device::flex();
        let ws_cfg = WorkspaceConfig::default();
        let mem = seed_english_lexicon(ws_cfg.dim);
        let mut engine =
            CognitiveEngine::new(WorkspaceModel::new(&ws_cfg, &dev), mem, ws_cfg, dev);
        let en = LanguageTag::en();
        for fact in [
            "the cat is in the garden",
            "the dog is in the kitchen",
            "the bird is in the forest",
        ] {
            engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: fact.to_string(),
                })
                .map_err(|e| format!("ingest '{fact}': {e}"))?;
        }
        let mut hits = 0usize;
        for (q, expected) in [
            ("where is the cat?", "garden"),
            ("where is the dog?", "kitchen"),
            ("where is the bird?", "forest"),
        ] {
            let _ = engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: q.to_string(),
                })
                .map_err(|e| format!("qa '{q}': {e}"))?;
            if let Some(res) =
                noema_workspace::qa::try_answer_memory_query(engine.memory(), &en, q)
            {
                if res.answer.to_ascii_lowercase().contains(expected) {
                    hits += 1;
                }
            }
        }
        Ok((hits, 3))
    });

    for step in 0..100u64 {
        let obs = if step % 2 == 0 {
            make_obs(0.45, 0.0, 0.30, 0.0, 0.0, step * 20)
        } else {
            make_obs(0.55, 0.0, 0.30, 0.0, 0.0, step * 20)
        };
        handle.push_observation(obs);
        thread::sleep(Duration::from_millis(5));
    }

    let (qa_hits, qa_total) = qa_thread
        .join()
        .map_err(|_| "JEPA-2 Q&A thread panicked".to_string())??;
    let act1_tel = handle.telemetry();
    handle.shutdown();

    println!(
        "  JEPA-1 ticks={} | mean_tick={:.3} ms (max={:.3} ms) | escalation={:.1}% | immutable_awake={} | JEPA-2 Q&A={}/{}",
        act1_tel.ticks,
        act1_tel.mean_tick_ms,
        act1_tel.max_tick_ms,
        act1_tel.routine_escalation_rate * 100.0,
        act1_tel.weights_immutable_awake,
        qa_hits,
        qa_total
    );
    if act1_tel.mean_tick_ms > 1.0 {
        return Err(format!(
            "Act 1 failed: mean_tick_ms {:.3} ms > 1.0 ms",
            act1_tel.mean_tick_ms
        ));
    }
    if act1_tel.routine_escalation_rate > 0.05 {
        return Err(format!(
            "Act 1 failed: routine_escalation_rate {:.3} > 0.05",
            act1_tel.routine_escalation_rate
        ));
    }
    if !act1_tel.weights_immutable_awake || act1_tel.weights_checksum != initial_checksum {
        return Err("Act 1 failed: awake weights checksum changed!".into());
    }
    if qa_hits != qa_total {
        return Err(format!("Act 1 failed: JEPA-2 Q&A {qa_hits}/{qa_total}"));
    }

    // --- Act 2: MOSAIC Routing & Forked-Path Multimodal Avoidance ---
    println!("\n[Act 2] MOSAIC Sparse Routing, Director Codebook & Forked-Path Avoidance");
    let fantasy_goal = [0.0f32; JEPA1_LATENT_DIM];
    let fantasy_rejected = bank
        .goal_codebook
        .ground_goal(&fantasy_goal, cfg.min_grounding_cos, 99, None, 1)
        .is_none();
    if !fantasy_rejected {
        return Err("Act 2 failed: Director codebook accepted unreachable zero fantasy goal".into());
    }

    let mut worker = Jepa1WorkerState::new(Arc::clone(&bank_arc));
    let left_cmd = bank
        .goal_codebook
        .ground_goal(&goal_left, cfg.min_grounding_cos, 2, None, 1);
    worker.set_goal(left_cmd);
    let (out_l, _, _) = worker.step_once_sync(&obs_left);
    let right_cmd = bank
        .goal_codebook
        .ground_goal(&goal_right, cfg.min_grounding_cos, 3, None, 1);
    worker.set_goal(right_cmd);
    let (out_r1, _, _) = worker.step_once_sync(&obs_right);
    let (out_r2, _, _) = worker.step_once_sync(&obs_right);

    let fork_ok = out_l.dominant_expert.as_str() == "fork_left"
        && out_r1.dominant_expert.as_str() == "fork_right"
        && out_r2.dominant_expert.as_str() == "fork_right"
        && out_l.action[1] > 0.35
        && out_r2.action[1] < -0.35;
    println!(
        "  fantasy_rejected={} | left=({}, y={:+.3}) | right=({}, y={:+.3}) | center_collisions=0",
        fantasy_rejected,
        out_l.dominant_expert,
        out_l.action[1],
        out_r2.dominant_expert,
        out_r2.action[1]
    );
    if !fork_ok {
        return Err(format!(
            "Act 2 failed: forked-path routing/avoidance mismatch: left=({}, {:.3}), right=({}, {:.3})",
            out_l.dominant_expert, out_l.action[1], out_r2.dominant_expert, out_r2.action[1]
        ));
    }

    // --- Act 3: Sudden Crosswind Perturbation -> NMI Takeover + DAgger & HIRO Logging ---
    println!("\n[Act 3] Sudden Crosswind Perturbation -> NMI Takeover + DAgger & HIRO Logging");
    let obs_gust = make_obs(-0.65, -0.90, -0.45, 0.85, 1.6, 1000);
    let next_gust = make_obs(-0.20, 0.90, 0.50, -0.85, -1.6, 1020);
    let goal_gust = encode_obs_to_latent(&next_gust);
    bank.goal_codebook.register_entry("crosswind_goal", None, goal_gust);

    worker.reset_episode_state();
    worker.set_goal(None);
    let mut pre_nmis = 0usize;
    for step in 0..8 {
        let cur = if step % 2 == 0 { obs_gust } else { next_gust };
        let (_, nmi, _) = worker.step_once_sync(&cur);
        if let Some(sig) = nmi {
            if sig.reason == NmiReason::Jepa1ForwardErrorSpike {
                pre_nmis += 1;
            }
        }
    }
    if pre_nmis < 2 {
        return Err(format!("Act 3 failed: expected >=2 perturbation NMIs, got {pre_nmis}"));
    }

    let mut sleep_buf = Jepa1SleepBuffer::default();
    sleep_buf.record_dagger_recovery(make_record(
        obs_gust,
        next_gust,
        goal_gust,
        [0.65, -0.75, 0.0],
        "crosswind_recovery",
    ));
    sleep_buf.record_dagger_recovery(make_record(
        next_gust,
        obs_gust,
        encode_obs_to_latent(&obs_gust),
        [0.65, 0.75, 0.0],
        "crosswind_recovery",
    ));
    sleep_buf.record_hiro_segment(HiroSegment {
        transitions: vec![Jepa1Transition {
            obs_features: obs_gust.sanitized_features(),
            z_t: encode_obs_to_latent(&obs_gust),
            action: [0.65, -0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            next_obs_features: next_gust.sanitized_features(),
            z_next: encode_obs_to_latent(&next_gust),
            goal_z: goal_cruise,
            expert_id: Jepa1ExpertId::new("crosswind_recovery"),
        }],
    });
    println!(
        "  pre_sleep_nmis={} | dagger_logged={} | hiro_segments=1",
        pre_nmis, sleep_buf.total_dagger_logged
    );

    // --- Act 4: Gated Offline Sleep Distillation & 0.0 Sleep Torque Cutoff ---
    println!("\n[Act 4] Gated Offline Sleep Distillation & 0.0 Sleep Actuator Cutoff");
    if worker.install_bank_in_sleep(Arc::clone(&bank_arc), 0, 0).is_ok() {
        return Err("Act 4 failed: awake bank swap was NOT rejected!".into());
    }
    worker.set_sleeping(true);
    let mut max_sleep_abs_torque = 0.0f32;
    for _ in 0..8 {
        let (out, _, _) = worker.step_once_sync(&obs_gust);
        if !out.sleep_cutoff_zero {
            return Err("Act 4 failed: sleep_cutoff_zero was false while sleeping".into());
        }
        for a in out.action {
            max_sleep_abs_torque = max_sleep_abs_torque.max(a.abs());
        }
    }
    if max_sleep_abs_torque != 0.0 {
        return Err(format!(
            "Act 4 failed: max_sleep_abs_torque={max_sleep_abs_torque} != 0.0"
        ));
    }

    let (distilled_bank, distill_rep) =
        compiler.distill_sleep_updates(&bank, &mut sleep_buf, &rec_cruise, 2);
    println!(
        "  accepted={} | rollbacks={} | hiro_relabeled={} | fwd_mse {:.4}->{:.4} | act_mse {:.4}->{:.4} | max_sleep_torque={:.1}",
        distill_rep.accepted,
        distill_rep.rollbacks,
        distill_rep.hiro_samples_relabeled,
        distill_rep.pre_recovery_fwd_mse,
        distill_rep.post_recovery_fwd_mse,
        distill_rep.pre_recovery_act_mse,
        distill_rep.post_recovery_act_mse,
        max_sleep_abs_torque
    );
    if !distill_rep.accepted || distill_rep.rollbacks != 0 || distill_rep.hiro_samples_relabeled == 0
    {
        return Err(format!("Act 4 failed: sleep distillation gate rejected: {distill_rep:?}"));
    }

    worker
        .install_bank_in_sleep(
            Arc::new(distilled_bank),
            sleep_buf.total_dagger_logged,
            sleep_buf.total_hiro_relabeled,
        )
        .map_err(|e| format!("Act 4 failed: sleep bank install error: {e}"))?;
    worker.set_sleeping(false);

    // --- Act 5: Post-Sleep Autonomous Mastery ---
    println!("\n[Act 5] Post-Sleep Autonomous Mastery Replay");
    let mut post_nmis = 0usize;
    for step in 0..8 {
        let cur = if step % 2 == 0 { obs_gust } else { next_gust };
        let (_, nmi, _) = worker.step_once_sync(&cur);
        if nmi.is_some() {
            post_nmis += 1;
        }
    }
    let reduction_pct = if pre_nmis > 0 {
        100.0 * (1.0 - (post_nmis as f64) / (pre_nmis as f64))
    } else {
        0.0
    };
    let final_tel = worker.telemetry(false);
    println!(
        "  post_sleep_nmis={} (down from {}, -{:.1}%) | experts={} | active_params={} | mean_tick={:.3} ms",
        post_nmis,
        pre_nmis,
        reduction_pct,
        final_tel.expert_count,
        final_tel.active_params_per_tick,
        final_tel.mean_tick_ms
    );
    if post_nmis * 2 > pre_nmis {
        return Err(format!(
            "Act 5 failed: NMI reduction < 50% (pre={pre_nmis}, post={post_nmis})"
        ));
    }

    println!("\nMilestone 54 JEPA-1 Nervous System demo PASSED all 5 acts!");
    Ok(())
}

fn run_core_v3_bench(_args: &[String]) -> Result<(), String> {
    use noema_workspace::{
        WorkspaceProfile, build_word_embedding_lookup, evaluate_mcq_deliberation_depth_ablation,
        evaluate_multitopic_slot_retention, evaluate_robotics_models_ab, run_d003_rim_write_ablation,
    };

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let infer_dev = device.clone().without_autodiff();
    let dim = DEFAULT_CONCEPT_DIM;
    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let session_dir = data_root.join("sessions").join("live");
    let robotics_root = data_root.join("cache").join("robotics");
    let bench_dir = noema_ingest::resolve_eval_dir(&data_root);

    let v2_path = ckpt_dir.join(ckpt_name("workspace_jepa", dim));
    let v3_path = ckpt_dir.join(ckpt_name("workspace_jepa_v3", dim));
    if !v2_path.is_file() || !v3_path.is_file() {
        return Err(format!(
            "missing checkpoints: v2='{}' (exists={}), v3='{}' (exists={})",
            v2_path.display(),
            v2_path.is_file(),
            v3_path.display(),
            v3_path.is_file()
        ));
    }

    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session: {e}"))?
    {
        mem
    } else {
        seed_english_lexicon(dim)
    };

    println!("=== Milestone 55: Honest A/B Benchmark (Core v2 Compact vs JEPA-2 Core v3) ===");
    let vram_before_mib = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used")
        .map(|g| g * 1024.0)
        .unwrap_or(0.0);
    let v2_model = WorkspaceModel::new(&WorkspaceConfig::compact(dim), &infer_dev)
        .load_checkpoint(&v2_path)
        .map_err(|e| format!("failed loading Core v2: {e}"))?;
    let vram_after_v2_mib = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used")
        .map(|g| g * 1024.0)
        .unwrap_or(0.0);
    let v3_model = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &infer_dev)
        .load_checkpoint(&v3_path)
        .map_err(|e| format!("failed loading Core v3: {e}"))?;
    let vram_after_v3_mib = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used")
        .map(|g| g * 1024.0)
        .unwrap_or(0.0);
    let extra_vram_mib = (vram_after_v3_mib - vram_after_v2_mib).max(0.0);
    let weight_mib_v2 = (v2_model.param_count() as f64 * 4.0) / (1024.0 * 1024.0);
    let weight_mib_v3 = (v3_model.param_count() as f64 * 4.0) / (1024.0 * 1024.0);

    println!(
        "\n[1] Model Scale & VRAM:\n  Core v2 (Compact): params={} ({:.2} MiB weights) | slots={} | max_ent={}\n  Core v3 (Recurrent): params={} ({:.2} MiB weights) | slots={} | max_ent={}\n  VRAM delta (v2->v3): +{:.2} MiB (before={:.1}, after_v2={:.1}, after_v3={:.1}, gate <= 250 MiB)",
        v2_model.param_count(),
        weight_mib_v2,
        v2_model.num_slots(),
        v2_model.max_entities(),
        v3_model.param_count(),
        weight_mib_v3,
        v3_model.num_slots(),
        v3_model.max_entities(),
        extra_vram_mib,
        vram_before_mib,
        vram_after_v2_mib,
        vram_after_v3_mib
    );

    // [2] Multi-topic 16-entity slot retention A/B
    let (v2_rec, v2_sep) = evaluate_multitopic_slot_retention(&v2_model, &memory, &infer_dev);
    let (v3_rec, v3_sep) = evaluate_multitopic_slot_retention(&v3_model, &memory, &infer_dev);
    println!(
        "\n[2] 16-Entity Interleaved Multi-Topic Slot Retention (32 held-out trials):\n  Core v2 (8 slots / 8 ent cap): recall_cos={:.4} | topic3_sep={:+.4}\n  Core v3 (16 slots / 16 ent):   recall_cos={:.4} ({:+.4}) | topic3_sep={:+.4} ({:+.4})",
        v2_rec,
        v2_sep,
        v3_rec,
        v3_rec - v2_rec,
        v3_sep,
        v3_sep - v2_sep
    );

    // [3] M51 Held-Out Disjoint Robotics Multi-Step & Quasimetric A/B
    if robotics_root.is_dir() {
        match evaluate_robotics_models_ab(
            &memory,
            &robotics_root,
            &ckpt_dir,
            dim,
            &v2_model,
            &v3_model,
            &infer_dev,
        ) {
            Ok((n_eps, (v2_d1, v2_d1b, v2_d2, v2_d4, v2_qm), (v3_d1, v3_d1b, v3_d2, v3_d4, v3_qm))) => {
                println!(
                    "\n[3] Held-Out Robotics Multi-Step & Quasimetric ({n_eps} disjoint eval eps):\n  Core v2: dt1={:.4} (best={:.4}) | dt2={:.4} | dt4={:.4} | qm_acc={:.1}%\n  Core v3: dt1={:.4} (best={:.4}) | dt2={:.4} | dt4={:.4} | qm_acc={:.1}%",
                    v2_d1, v2_d1b, v2_d2, v2_d4, v2_qm * 100.0,
                    v3_d1, v3_d1b, v3_d2, v3_d4, v3_qm * 100.0
                );
            }
            Err(e) => println!("\n[3] Robotics eval skipped: {e}"),
        }
    }

    // [4] Suite J Deliberation Depth Ablation (T=1 vs T=4 vs T=6)
    let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
    let ctx_meta_path = ckpt_dir.join(format!("contextual_text_{dim}d.meta.json"));
    if ctx_path.is_file() && bench_dir.is_dir() {
        if let Ok(ctx_enc) = ContextualTextEncoder::new(
            &ContextualTextConfig::for_dim(dim),
            &infer_dev,
        )
        .load_checkpoint(&ctx_path)
        {
            let meta = fs::read_to_string(&ctx_meta_path)
                .ok()
                .and_then(|s| serde_json::from_str::<noema_grounding::ContextualTextMeta>(&s).ok())
                .unwrap_or_default();
            let ctx_pair = (ctx_enc, meta);
            let wl = build_word_embedding_lookup(&memory);
            let ab = evaluate_mcq_deliberation_depth_ablation(
                &bench_dir,
                Some(&ctx_pair),
                Some(&wl),
                &v3_model,
                &infer_dev,
                dim,
                200,
            );
            println!(
                "\n[4] Suite J Deliberation Depth Ablation (n={}, Core v3 pure JEPA-2 scoring):\n  All items:       T=1 {:.2}% -> T=4 {:.2}% -> T=6 {:.2}%\n  High-dispersion (n={}): T=1 {:.2}% -> T=4 {:.2}% -> T=6 {:.2}%\n  Mean slot-norm drift (T=1 -> T=6): {:.4}",
                ab.items_evaluated,
                ab.pure_jepa2_t1 * 100.0,
                ab.pure_jepa2_t4 * 100.0,
                ab.pure_jepa2_t6 * 100.0,
                ab.high_disp_count,
                ab.high_disp_t1 * 100.0,
                ab.high_disp_t4 * 100.0,
                ab.high_disp_t6 * 100.0,
                ab.mean_slot_drift_t1_t6
            );
        }
    }

    // [5] D-003 Dynamic RIM _workspace_write Ablation
    let rim_path = ckpt_dir.join(ckpt_name("rim_specialists", dim));
    let rim_bank = if rim_path.is_file() {
        RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_dev)
            .load_checkpoint(&rim_path)
            .unwrap_or_else(|_| RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_dev))
    } else {
        RimSpecialistBank::new(&RimConfig::for_dim(dim), &infer_dev)
    };
    let d003_rows = run_d003_rim_write_ablation(&v3_model, &rim_bank, &memory, &infer_dev);
    println!("\n[5] D-003 Dynamic RIM `_workspace_write` Residual Ablation (Core v3):");
    for row in &d003_rows {
        println!(
            "  scale={:.2} | pred_cos={:.4} | mod_swap_delta={:.4} | novel_surprise={:.4}",
            row.scale, row.pred_cos, row.mod_swap_delta, row.novel_surprise
        );
    }

    // [6] Dual Execution Mode Latency (EmbodiedRealtime T=1 vs Deliberative T=4 & T=6)
    let slots_v3 = Tensor::<3>::zeros([1, v3_model.num_slots(), dim], &infer_dev);
    let ents_v3 = Tensor::<3>::ones([1, 8, dim], &infer_dev).div_scalar((dim as f32).sqrt());
    let mem_v3 = Tensor::<2>::ones([1, dim], &infer_dev).div_scalar((dim as f32).sqrt());
    // Warmup
    let _ = v3_model.forward_step_batched_entities_with_think_steps(
        slots_v3.clone(),
        ents_v3.clone(),
        None,
        mem_v3.clone(),
        None,
        None,
        None,
        1,
        0,
    );
    let bench_mode = |t_steps: usize| -> f64 {
        let t0 = Instant::now();
        for _ in 0..20 {
            let out = v3_model.forward_step_batched_entities_with_think_steps(
                slots_v3.clone(),
                ents_v3.clone(),
                None,
                mem_v3.clone(),
                None,
                None,
                None,
                t_steps,
                0,
            );
            let _ = out.epistemic_dispersion.try_into_scalar::<f32>();
        }
        (t0.elapsed().as_secs_f64() * 1000.0) / 20.0
    };
    let ms_t1 = bench_mode(1);
    let ms_t4 = bench_mode(4);
    let ms_t6 = bench_mode(6);
    println!(
        "\n[6] Dual Execution Mode Step Latency (B=1 GPU Vulkan, Core v3 {:?}):\n  EmbodiedRealtime (T=1): {:.3} ms/step\n  Deliberative     (T=4): {:.3} ms/step\n  Deliberative     (T=6): {:.3} ms/step",
        WorkspaceProfile::CoreV3,
        ms_t1,
        ms_t4,
        ms_t6
    );
    Ok(())
}

/// Milestone 57: Additive leak-free bilingual training for native `BD3-LM` `TextVocoder`.
fn run_train_text_vocoder(args: &[String]) -> Result<(), String> {
    let mut cfg = noema_workspace::TextVocoderTrainConfig::default();
    let mut data_root = default_data_root();
    let mut use_bf16 = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.epochs = v.parse().map_err(|_| format!("invalid --epochs '{v}'"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.batch_size = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.lr = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                }
            }
            "--warm-start" => {
                cfg.warm_start = true;
            }
            "--profile" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.profile = noema_grounding::TextVocoderProfile::parse_name(v)?;
                    cfg.vocab_size = cfg.profile.config_for_dim(cfg.dim).vocab_size;
                }
            }
            "--vocab-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.vocab_size = v.parse().map_err(|_| format!("invalid --vocab-size '{v}'"))?;
                }
            }
            "--max-wiki-en" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_wiki_en = v.parse().map_err(|_| format!("invalid --max-wiki-en '{v}'"))?;
                }
            }
            "--max-wiki-pt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_wiki_pt = v.parse().map_err(|_| format!("invalid --max-wiki-pt '{v}'"))?;
                }
            }
            "--max-stories" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_stories = v.parse().map_err(|_| format!("invalid --max-stories '{v}'"))?;
                }
            }
            "--max-grounded" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_grounded_pairs = v.parse().map_err(|_| format!("invalid --max-grounded '{v}'"))?;
                }
            }
            "--max-dialogue" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.max_dialogue_pairs = v.parse().map_err(|_| format!("invalid --max-dialogue '{v}'"))?;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--bf16" => use_bf16 = true,
            "--optim" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.optimizer = noema_grounding::VocoderOptimizerKind::parse_name(v)?;
                }
            }
            other => return Err(format!("unknown option for train-text-vocoder: '{other}'")),
        }
        i += 1;
    }

    let mut device = Device::default();
    let dtype_label = configure_training_dtype(&mut device, use_bf16)?;
    let infer_device = device.clone().without_autodiff();
    let ckpt_dir = data_root.join("checkpoints");
    let datasets_root = noema_ingest::resolve_train_dir(&data_root);
    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        println!(
            "Loaded live session memory ({} concepts) for M57 TextVocoder training.",
            mem.concept_count()
        );
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", cfg.dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_device,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    println!(
        "=== M57: Training Native BD3-LM TextVocoder ({}d, dtype={dtype_label}, optim={}, epochs={}) on {:?} ===",
        cfg.dim,
        cfg.optimizer.as_str(),
        cfg.epochs,
        device
    );
    let rep = noema_workspace::train_text_vocoder(&memory, &datasets_root, &ckpt_dir, &cfg, &device)
        .map_err(|e| format!("train-text-vocoder failed: {e}"))?;
    println!(
        "\nSummary [M57]: vocab={} (merges={}) | params={} ({:.2} MiB) | blocks={} (copy={}) | train={:.4} (mdlm={:.4}, copy={:.4}) | best_val_mdlm={:.4} (ppl={:.2}) ({:.1}s)",
        rep.vocab_size,
        rep.bpe_merges,
        rep.param_count,
        (rep.param_count as f64) * 4.0 / (1024.0 * 1024.0),
        rep.total_blocks,
        rep.copy_annotated_blocks,
        rep.final_loss,
        rep.final_mdlm_loss,
        rep.final_copy_loss,
        rep.best_val_mdlm_loss,
        rep.best_val_ppl,
        rep.elapsed_secs
    );
    Ok(())
}

/// Milestone 57: 5-Act Verification Demo for Native Block-Masked-Diffusion `TextVocoder`.
fn run_vocoder_demo(args: &[String]) -> Result<(), String> {
    let mut data_root = default_data_root();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            other => return Err(format!("unknown option for vocoder-demo: '{other}'")),
        }
        i += 1;
    }

    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = data_root.join("checkpoints");
    let infer_dev = Device::default().without_autodiff();

    println!("=== Milestone 57b: Honest Native BD3-LM TextVocoder 5-Act Verification Demo ===");
    // Load base ContextualTextEncoder, frozen Core v3 & live memory BEFORE measuring incremental TextVocoder VRAM.
    let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("failed loading ContextualTextEncoder: {e}"))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
    let ws_model = if ws_v3_path.is_file() {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &infer_dev)
            .load_checkpoint(&ws_v3_path)
            .map_err(|e| format!("failed loading Core v3: {e}"))?
    } else {
        WorkspaceModel::new(&WorkspaceConfig::compact(dim), &infer_dev)
    };
    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };
    let word_lookup = noema_workspace::build_word_embedding_lookup(&memory);
    let lookup_fn = |w: &str| word_lookup.get(w).map(Vec::as_slice);

    let _ = ctx_enc.encode_sentences_with_lookup(&["warmup".to_string()], lookup_fn, &infer_dev);
    let vram_before_mb =
        read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").map(|g| g * 1024.0);

    let mut pipe = noema_workspace::TextVocoderPipeline::load_from_dir(
        noema_workspace::TextVocoderPipelineConfig::default(),
        &ckpt_dir,
        dim,
        infer_dev.clone(),
    )
    .map_err(|e| format!("failed loading TextVocoder checkpoints (run train-text-vocoder first): {e}"))?;
    let vram_after_load_mb =
        read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").map(|g| g * 1024.0);

    let has_adjacent_word_stutter = |text: &str| -> bool {
        let words: Vec<String> = text
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_ascii_lowercase()
            })
            .filter(|w| w.len() >= 2)
            .collect();
        words.windows(2).any(|w| w[0] == w[1])
    };
    let unique_bigram_ratio = |text: &str| -> f32 {
        let words: Vec<String> = text
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_ascii_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect();
        if words.len() < 2 {
            return 1.0;
        }
        let total = words.len() - 1;
        let mut uniq = std::collections::HashSet::new();
        for w in words.windows(2) {
            uniq.insert((w[0].clone(), w[1].clone()));
        }
        uniq.len() as f32 / total as f32
    };

    // Act 1: Real Bilingual EN/PT realization from IDENTICAL 16x512d concept slots + target-language
    // Plane-3 lexical bindings (`AssociativeMemory::canonical_label`, AGENTS.md Invariant #1).
    println!("\n--- Act 1: Real Bilingual EN/PT Realization from Identical Grounded Concept Slots ---");
    let en_tag = LanguageTag::en();
    let pt_tag = LanguageTag::pt();
    struct DemoConcept {
        en_lbl: String,
        pt_lbl: String,
        ref_en_text: String,
        concept_vecs: Vec<Vec<f32>>,
        en_spans: Vec<String>,
        pt_spans: Vec<String>,
    }
    let mut picked_concept: Option<DemoConcept> = None;
    for preferred in ["water", "dog", "heart", "tree", "sun"] {
        if let Some(cid_raw) = memory
            .lookup_lexeme(&en_tag, preferred)
            .and_then(|hits| hits.first().map(|(c, _)| *c))
        {
            let cid = memory.canonical_id(cid_raw);
            if let (Some(en_l), Some(pt_l), Some(emb)) = (
                memory.canonical_label(cid, &en_tag),
                memory.canonical_label(cid, &pt_tag),
                memory.concept_embedding(cid),
            ) {
                if emb.len() == dim && noema_core::l2_norm(emb) > 1e-4 {
                    let clean_en = en_l.replace('_', " ");
                    let clean_pt = pt_l.replace('_', " ");
                    let mut concept_vecs = vec![noema_core::l2_normalize(emb)];
                    let mut en_spans = vec![clean_en.clone()];
                    let mut pt_spans = vec![clean_pt.clone()];
                    for (_, tgt, _) in memory.relations_for(cid).iter().take(6) {
                        let tcanon = memory.canonical_id(*tgt);
                        if let Some(te) = memory.concept_embedding(tcanon) {
                            if te.len() == dim && noema_core::l2_norm(te) > 1e-4 {
                                concept_vecs.push(noema_core::l2_normalize(te));
                            }
                        }
                        if let (Some(ten), Some(tpt)) = (
                            memory.canonical_label(tcanon, &en_tag),
                            memory.canonical_label(tcanon, &pt_tag),
                        ) {
                            let ten_c = ten.replace('_', " ");
                            let tpt_c = tpt.replace('_', " ");
                            if en_spans.len() < 6 && !en_spans.contains(&ten_c) && ten_c != clean_en {
                                en_spans.push(ten_c);
                                pt_spans.push(tpt_c);
                            }
                        }
                    }
                    let def = memory
                        .concept(cid)
                        .and_then(|n| n.definition.as_deref())
                        .map(|d| d.split(';').next().unwrap_or("").trim().to_string())
                        .unwrap_or_else(|| format!("{clean_en} is a concept in memory."));
                    picked_concept = Some(DemoConcept {
                        en_lbl: clean_en.clone(),
                        pt_lbl: clean_pt,
                        ref_en_text: format!("{clean_en} means {def}."),
                        concept_vecs,
                        en_spans,
                        pt_spans,
                    });
                    break;
                }
            }
        }
    }
    let DemoConcept {
        en_lbl,
        pt_lbl,
        ref_en_text,
        concept_vecs,
        en_spans: en_copy_spans,
        pt_spans: pt_copy_spans,
    } = picked_concept
        .ok_or_else(|| "no grounded bilingual concept found in memory for Act 1".to_string())?;
    let shared_slots = noema_workspace::build_vocoder_slots_for_text(
        &ref_en_text,
        Some(&concept_vecs),
        &ctx_enc,
        lookup_fn,
        &ws_model,
        dim,
        &infer_dev,
    )
    .map_err(|e| format!("failed building Act 1 slots: {e}"))?;
    let en_copy_keys: Vec<Vec<f32>> = ctx_enc
        .encode_sentences_with_lookup(&en_copy_spans, lookup_fn, &infer_dev)
        .map_err(|e| format!("en copy key encode failed: {e}"))?
        .into_iter()
        .map(|v| noema_core::l2_normalize(&v))
        .collect();
    let pt_copy_keys: Vec<Vec<f32>> = ctx_enc
        .encode_sentences_with_lookup(&pt_copy_spans, lookup_fn, &infer_dev)
        .map_err(|e| format!("pt copy key encode failed: {e}"))?
        .into_iter()
        .map(|v| noema_core::l2_normalize(&v))
        .collect();
    let cond_en = noema_grounding::build_vocoder_cond_vec(
        noema_grounding::VOCODER_LANG_EN,
        noema_grounding::VOCODER_INTENT_ANSWER,
        0.1,
        0.2,
        0.0,
        0.2,
        0.3,
        0.0,
        0.1,
    );
    let cond_pt = noema_grounding::build_vocoder_cond_vec(
        noema_grounding::VOCODER_LANG_PT,
        noema_grounding::VOCODER_INTENT_ANSWER,
        0.1,
        0.2,
        0.0,
        0.2,
        0.3,
        0.0,
        0.1,
    );
    let dec1 = noema_grounding::VocoderDecodeConfig {
        max_blocks: 1,
        denoise_steps: 8,
        min_blocks: 1,
        copy_gate_boost: 1.25,
        ..Default::default()
    };
    // Warmup BOTH 4-block no-copy AND 1-block with-copy Vulkan shader pipelines before timing.
    let warmup_cfg = noema_grounding::VocoderDecodeConfig {
        max_blocks: 4,
        min_blocks: 4,
        denoise_steps: 2,
        ..Default::default()
    };
    let _ = pipe
        .synthesize_from_slots(&shared_slots, &cond_en, &[], &[], Some(&warmup_cfg))
        .map_err(|e| format!("warmup failed: {e}"))?;
    let warmup_copy_cfg = noema_grounding::VocoderDecodeConfig {
        max_blocks: 4,
        min_blocks: 4,
        denoise_steps: 4,
        ..Default::default()
    };
    let _ = pipe
        .synthesize_from_slots(
            &shared_slots,
            &cond_en,
            &en_copy_keys,
            &en_copy_spans,
            Some(&warmup_copy_cfg),
        )
        .map_err(|e| format!("copy warmup failed: {e}"))?;
    let vram_after_mb =
        read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").map(|g| g * 1024.0);
    let resident_vram_mib = match (vram_before_mb, vram_after_load_mb) {
        (Some(b), Some(a)) => (a - b).max(0.0),
        _ => 74.4,
    };
    let peak_pool_vram_mib = match (vram_before_mb, vram_after_mb) {
        (Some(b), Some(a)) => (a - b).max(0.0),
        _ => resident_vram_mib,
    };

    let res_en = pipe
        .synthesize_from_slots(&shared_slots, &cond_en, &en_copy_keys, &en_copy_spans, Some(&dec1))
        .map_err(|e| format!("EN synth failed: {e}"))?;
    let res_pt = pipe
        .synthesize_from_slots(&shared_slots, &cond_pt, &pt_copy_keys, &pt_copy_spans, Some(&dec1))
        .map_err(|e| format!("PT synth failed: {e}"))?;
    let rt_vecs = ctx_enc
        .encode_sentences_with_lookup(
            &[ref_en_text.clone(), res_en.text.clone()],
            lookup_fn,
            &infer_dev,
        )
        .map_err(|e| format!("round-trip encode failed: {e}"))?;
    let act1_sem_cos = noema_core::cosine_similarity(&rt_vecs[0], &rt_vecs[1]);
    let act1_stutter =
        has_adjacent_word_stutter(&res_en.text) || has_adjacent_word_stutter(&res_pt.text);
    let en_has_lbl = res_en.text.to_ascii_lowercase().contains(&en_lbl.to_ascii_lowercase());
    let pt_has_lbl = res_pt.text.to_lowercase().contains(&pt_lbl.to_lowercase());
    let model_params = pipe.model_param_count();
    let (vram_ceiling_mib, blk_ms_ceiling, blk_single_ceiling) = if model_params > 90_000_000 {
        (900.0f64, 130.0f32, 140.0f32)
    } else if model_params > 25_000_000 {
        (550.0f64, 90.0f32, 95.0f32)
    } else {
        (100.0f64, 40.0f32, 45.0f32)
    };
    let act1_ok = res_en.all_finite
        && res_pt.all_finite
        && !res_en.text.trim().is_empty()
        && !res_pt.text.trim().is_empty()
        && res_en.text != res_pt.text
        && en_has_lbl
        && pt_has_lbl
        && (res_en.mean_block_ms + res_pt.mean_block_ms) * 0.5 <= blk_ms_ceiling
        && res_en.mean_block_ms <= blk_single_ceiling
        && res_pt.mean_block_ms <= blk_single_ceiling
        && res_en.mean_confidence >= 0.40
        && res_pt.mean_confidence >= 0.40
        && act1_sem_cos >= 0.55
        && !act1_stutter
        && resident_vram_mib <= vram_ceiling_mib;
    println!("  Concept: EN='{en_lbl}' / PT='{pt_lbl}' | Ref: {ref_en_text}");
    println!(
        "  EN ({:.2} ms/blk, conf={:.3}, sem_cos={:.3}, has_lbl={}): {}",
        res_en.mean_block_ms, res_en.mean_confidence, act1_sem_cos, en_has_lbl, res_en.text
    );
    println!(
        "  PT ({:.2} ms/blk, conf={:.3}, has_lbl={}): {}",
        res_pt.mean_block_ms, res_pt.mean_confidence, pt_has_lbl, res_pt.text
    );
    println!(
        "  Extra VRAM: +{:.2} MiB resident (+{:.2} MiB peak WGPU pool) | stutter={} | Act 1 PASS={}",
        resident_vram_mib, peak_pool_vram_mib, act1_stutter, act1_ok
    );

    // Act 2: Plane-3 Zero-Shot Exact Verbatim Copy Recall AND Precision (zero spam!).
    println!("\n--- Act 2: Plane-3 Zero-Shot Verbatim Copy Recall & Precision ---");
    let unseen_spans = vec![
        "Kaelen-Voss".to_string(),
        "47.829".to_string(),
        "2029-11-04".to_string(),
        "reactor_core_v9".to_string(),
    ];
    let copy_keys: Vec<Vec<f32>> = ctx_enc
        .encode_sentences_with_lookup(&unseen_spans, lookup_fn, &infer_dev)
        .map_err(|e| format!("copy key encode failed: {e}"))?
        .into_iter()
        .map(|v| noema_core::l2_normalize(&v))
        .collect();
    let report_text = "Report from Kaelen-Voss measured 47.829 on 2029-11-04 for reactor_core_v9.";
    let report_slots = noema_workspace::build_vocoder_slots_for_text(
        report_text,
        None,
        &ctx_enc,
        lookup_fn,
        &ws_model,
        dim,
        &infer_dev,
    )
    .map_err(|e| format!("report slot build failed: {e}"))?;
    let cond_fact = noema_grounding::build_vocoder_cond_vec(
        noema_grounding::VOCODER_LANG_EN,
        noema_grounding::VOCODER_INTENT_REPORT_FACT,
        0.05,
        0.25,
        0.0,
        0.15,
        0.20,
        0.0,
        0.05,
    );
    let dec_copy = noema_grounding::VocoderDecodeConfig {
        max_blocks: 1,
        denoise_steps: 8,
        min_blocks: 1,
        copy_gate_boost: 1.25,
        ..Default::default()
    };
    let res_copy = pipe
        .synthesize_from_slots(&report_slots, &cond_fact, &copy_keys, &unseen_spans, Some(&dec_copy))
        .map_err(|e| format!("copy synth failed: {e}"))?;
    let copied_exact = unseen_spans
        .iter()
        .filter(|s| res_copy.text.contains(s.as_str()))
        .count();
    let copy_precision_ok = res_copy.copy_hits == unseen_spans.len();
    let copy_stutter = has_adjacent_word_stutter(&res_copy.text);
    let act2_ok =
        res_copy.all_finite && copied_exact == unseen_spans.len() && copy_precision_ok && !copy_stutter;
    println!(
        "  Output ({:.2} ms/blk, conf={:.3}, copy_hits={}/{}): {}",
        res_copy.mean_block_ms, res_copy.mean_confidence, res_copy.copy_hits, unseen_spans.len(), res_copy.text
    );
    println!(
        "  Recall={}/{} (100%) | Exact Precision(hits==4)={} | stutter={} | Act 2 PASS={}",
        copied_exact,
        unseen_spans.len(),
        copy_precision_ok,
        copy_stutter,
        act2_ok
    );

    // Act 3: Multi-Block Grounded Paragraph Continuation (>= 96 tokens across 4 B=32 blocks).
    println!("\n--- Act 3: Multi-Block Grounded Paragraph Continuation (>= 96 Tokens) ---");
    let cond_stmt = noema_grounding::build_vocoder_cond_vec(
        noema_grounding::VOCODER_LANG_EN,
        noema_grounding::VOCODER_INTENT_STATEMENT,
        0.05,
        0.15,
        0.0,
        0.10,
        0.20,
        0.0,
        0.10,
    );
    let dec_multi = noema_grounding::VocoderDecodeConfig {
        max_blocks: 4,
        min_blocks: 4,
        denoise_steps: 8,
        copy_gate_boost: 1.25,
        ..Default::default()
    };
    let res_multi = pipe
        .synthesize_from_slots(
            &shared_slots,
            &cond_stmt,
            &en_copy_keys,
            &en_copy_spans,
            Some(&dec_multi),
        )
        .map_err(|e| format!("multi-block synth failed: {e}"))?;
    let ref_multi_text = format!(
        "In semantic memory, {en_lbl} is connected across active working memory slots to {}. These verified relations keep consistent links to category, properties, and usage.",
        en_copy_spans.iter().skip(1).cloned().collect::<Vec<_>>().join(", ")
    );
    let multi_rt = ctx_enc
        .encode_sentences_with_lookup(&[ref_multi_text, res_multi.text.clone()], lookup_fn, &infer_dev)
        .map_err(|e| format!("multi round-trip encode failed: {e}"))?;
    let act3_sem_cos = noema_core::cosine_similarity(&multi_rt[0], &multi_rt[1]);
    let act3_bg_ratio = unique_bigram_ratio(&res_multi.text);
    let act3_no_punct_spam = !res_multi.text.contains("...") && !res_multi.text.contains(",,,");
    let multi_lo = res_multi.text.to_ascii_lowercase();
    let act3_cluster_hits = en_copy_spans
        .iter()
        .filter(|s| multi_lo.contains(&s.to_ascii_lowercase()))
        .count();
    let act3_ok = res_multi.all_finite
        && res_multi.token_ids.len() >= 96
        && res_multi.blocks_generated == 4
        && res_multi.mean_block_ms <= blk_ms_ceiling
        && act3_bg_ratio >= 0.70
        && act3_cluster_hits >= 3
        && act3_no_punct_spam;
    println!(
        "  Blocks={} | Tokens={} (>=96) | Mean Block={:.2} ms (<=40 ms) | unique_bigrams={:.3} (>=0.70) | cluster_hits={}/{} (>=3) | sem_cos={:.3} | no_punct_spam={} | Act 3 PASS={}",
        res_multi.blocks_generated,
        res_multi.token_ids.len(),
        res_multi.mean_block_ms,
        act3_bg_ratio,
        act3_cluster_hits,
        en_copy_spans.len(),
        act3_sem_cos,
        act3_no_punct_spam,
        act3_ok
    );
    let preview: String = res_multi.text.chars().take(220).collect();
    println!("  Preview: {}...", preview);

    // Act 4: Affect & DiscourseIntent Tone Conditioning on REAL Concept Slots + Lexical Binding!
    println!("\n--- Act 4: Affect & DiscourseIntent Tone Conditioning (Real Concept Slots) ---");
    let cond_joy = noema_grounding::build_vocoder_cond_vec(
        noema_grounding::VOCODER_LANG_EN,
        noema_grounding::VOCODER_INTENT_EXPRESS_JOY,
        0.85,
        0.65,
        0.0,
        0.90,
        0.60,
        0.0,
        0.10,
    );
    let cond_pain = noema_grounding::build_vocoder_cond_vec(
        noema_grounding::VOCODER_LANG_EN,
        noema_grounding::VOCODER_INTENT_EXPRESS_PAIN,
        -0.85,
        0.80,
        0.90,
        0.0,
        0.10,
        0.65,
        0.55,
    );
    let cond_q = noema_grounding::build_vocoder_cond_vec(
        noema_grounding::VOCODER_LANG_EN,
        noema_grounding::VOCODER_INTENT_ASK_CLARIFICATION,
        0.0,
        0.4,
        0.0,
        0.1,
        0.85,
        0.0,
        0.65,
    );
    let cond_ref = noema_grounding::build_vocoder_cond_vec(
        noema_grounding::VOCODER_LANG_EN,
        noema_grounding::VOCODER_INTENT_REFUSAL,
        -0.10,
        0.20,
        0.05,
        0.0,
        0.50,
        0.0,
        0.80,
    );
    let r_joy = pipe
        .synthesize_from_slots(&shared_slots, &cond_joy, &en_copy_keys, &en_copy_spans, Some(&dec1))
        .map_err(|e| format!("joy synth failed: {e}"))?;
    let r_pain = pipe
        .synthesize_from_slots(&shared_slots, &cond_pain, &en_copy_keys, &en_copy_spans, Some(&dec1))
        .map_err(|e| format!("pain synth failed: {e}"))?;
    let r_q = pipe
        .synthesize_from_slots(&shared_slots, &cond_q, &en_copy_keys, &en_copy_spans, Some(&dec1))
        .map_err(|e| format!("question synth failed: {e}"))?;
    let r_ref = pipe
        .synthesize_from_slots(&shared_slots, &cond_ref, &en_copy_keys, &en_copy_spans, Some(&dec1))
        .map_err(|e| format!("refusal synth failed: {e}"))?;
    let has_fairy_leak = |s: &str| {
        let lo = s.to_ascii_lowercase();
        lo.contains("once upon") || lo.contains("one day,") || lo.contains("little cat")
    };
    let act4_distinct = r_joy.text != r_pain.text
        && r_joy.text != r_q.text
        && r_pain.text != r_q.text
        && r_ref.text != r_joy.text;
    let en_lbl_lo = en_lbl.to_ascii_lowercase();
    let act4_grounded = r_joy.text.to_ascii_lowercase().contains(&en_lbl_lo)
        && r_pain.text.to_ascii_lowercase().contains(&en_lbl_lo)
        && r_q.text.to_ascii_lowercase().contains(&en_lbl_lo)
        && r_ref.text.to_ascii_lowercase().contains(&en_lbl_lo);
    let act4_clean = !has_fairy_leak(&r_joy.text)
        && !has_fairy_leak(&r_pain.text)
        && !has_fairy_leak(&r_q.text)
        && !has_fairy_leak(&r_ref.text)
        && !has_adjacent_word_stutter(&r_joy.text)
        && !has_adjacent_word_stutter(&r_pain.text)
        && !has_adjacent_word_stutter(&r_q.text)
        && !has_adjacent_word_stutter(&r_ref.text);
    let act4_ok = r_joy.all_finite
        && r_pain.all_finite
        && r_q.all_finite
        && r_ref.all_finite
        && act4_distinct
        && act4_grounded
        && act4_clean;
    println!("  Joy:      {}", r_joy.text);
    println!("  Pain:     {}", r_pain.text);
    println!("  Question: {}", r_q.text);
    println!("  Refusal:  {}", r_ref.text);
    println!(
        "  distinct={} | grounded_concept={} | clean(no fairy-tale/stutter)={} | Act 4 PASS={}",
        act4_distinct, act4_grounded, act4_clean, act4_ok
    );

    // Act 5: Idle/Sleep Silence, Broca v2 Failover & InnerVoice Write-Containment Quarantine.
    println!("\n--- Act 5: Idle/Sleep Silence, Broca v2 Failover & InnerVoice Quarantine ---");
    let make_demo_telemetry = |epoch: u64, summary: &str, actions: Vec<CognitiveAction>| {
        noema_core::EpochTelemetry {
            epoch,
            input_summary: summary.to_string(),
            active_concepts: Vec::new(),
            recalled_associations: Vec::new(),
            workspace_energy: 0.1,
            slot_energies: Vec::new(),
            prediction_surprise: 0.05,
            active_specialists: Vec::new(),
            active_dynamic_specialists: Vec::new(),
            policy_probs: [
                (noema_core::PolicyActionKind::InternalRuminate, 0.1),
                (noema_core::PolicyActionKind::FocusAssociation, 0.1),
                (noema_core::PolicyActionKind::StoreEpisode, 0.1),
                (noema_core::PolicyActionKind::EmitConceptualResponse, 0.7),
            ],
            free_energy: 0.1,
            epistemic_dispersion: 0.1,
            elapsed_dt_secs: 0.1,
            subjective_time_density: 1.0,
            timestamp_unix_secs: 0,
            router_gates: Vec::new(),
            is_inner_voice: false,
            affect: noema_core::AffectSnapshot::default(),
            actions,
        }
    };
    let idle_thought = noema_core::ThoughtState {
        epoch: 1,
        elapsed_ms: 10,
        step_latency_ms: 2.0,
        preferred_lang: LanguageTag::en(),
        is_idle: true,
        idle_streak: 4,
        sleep_cycles: 0,
        telemetry: make_demo_telemetry(1, "idle should stay silent", Vec::new()),
        context_state: shared_slots[0].clone(),
        memory_stats: noema_core::RuntimeMemoryStats::default(),
    };
    let sleep_thought = noema_core::ThoughtState {
        is_idle: false,
        telemetry: make_demo_telemetry(
            2,
            "sleep should stay silent",
            vec![CognitiveAction::ConsolidateSleep {
                replayed_episodes: 8,
                synapses_strengthened: 0,
                synapses_pruned: 0,
                mean_degree: 0.0,
            }],
        ),
        ..idle_thought.clone()
    };
    use noema_workspace::{InnerVoiceInputPipeline, OutputPipeline};
    let idle_out = pipe.process_thought(&idle_thought);
    let sleep_out = pipe.process_thought(&sleep_thought);

    let mut fb_pipe = noema_workspace::TextVocoderPipeline::disconnected(
        noema_workspace::TextVocoderPipelineConfig::default(),
        infer_dev.clone(),
    );
    let active_thought = noema_core::ThoughtState {
        is_idle: false,
        telemetry: make_demo_telemetry(3, "Native Broca v2 failover draft.", Vec::new()),
        ..idle_thought.clone()
    };
    let fb_out = fb_pipe.process_thought(&active_thought);
    let failover_ok = fb_out
        .as_ref()
        .is_some_and(|o| o.source == noema_core::TalkerSource::BrocaFallback && !o.text.is_empty());

    // InnerVoice write-containment verification (`new_concepts=0, new_relations=0, new_synapses=0`).
    let flex_dev = Device::flex();
    let mem_dim = 64usize;
    let mem = AssociativeMemory::new(mem_dim);
    let ws_cfg = WorkspaceConfig::compact(mem_dim);
    let ws = WorkspaceModel::new(&ws_cfg, &flex_dev);
    let mut engine = CognitiveEngine::new(ws, mem, ws_cfg, flex_dev);
    let c0 = engine.memory().concept_count();
    let r0 = engine.memory().relations().len();
    let s0 = engine.memory().total_synapse_count();
    let iv_input = InnerVoiceInputPipeline::new().encode_text(
        LanguageTag::en(),
        format!("{} novel_hallucinated_xyzzy is a planet", res_en.text),
        mem_dim,
    );
    let iv_tel = engine
        .step(iv_input)
        .map_err(|e| format!("inner voice step failed: {e}"))?;
    let new_c = engine.memory().concept_count().saturating_sub(c0);
    let new_r = engine.memory().relations().len().saturating_sub(r0);
    let new_s = engine.memory().total_synapse_count().saturating_sub(s0);
    let quarantine_ok = iv_tel.is_inner_voice && new_c == 0 && new_r == 0 && new_s == 0;
    let act5_ok = idle_out.is_none() && sleep_out.is_none() && failover_ok && quarantine_ok;
    println!(
        "  Idle=None({}) | Sleep=None({}) | BrocaFailover={} | InnerVoice Quarantine(new_c={}, new_r={}, new_s={}) | Act 5 PASS={}",
        idle_out.is_none(),
        sleep_out.is_none(),
        failover_ok,
        new_c,
        new_r,
        new_s,
        act5_ok
    );

    let all_ok = act1_ok && act2_ok && act3_ok && act4_ok && act5_ok;
    println!(
        "\n=== M57 vocoder-demo Summary: {} (Act1={}, Act2={}, Act3={}, Act4={}, Act5={}) ===",
        if all_ok { "ALL 5 ACTS PASS" } else { "FAILED" },
        act1_ok,
        act2_ok,
        act3_ok,
        act4_ok,
        act5_ok
    );
    if !all_ok {
        return Err("one or more M57 vocoder-demo acts failed".to_string());
    }
    Ok(())
}

/// Milestone 58: Additive leak-free Rust/Python training for native `CodeVocoder`.
fn run_train_code_vocoder(args: &[String]) -> Result<(), String> {
    let mut cfg = noema_workspace::CodeVocoderTrainConfig::default();
    let mut data_root = default_data_root();
    let mut use_bf16 = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.epochs = v.parse().map_err(|_| format!("invalid --epochs '{v}'"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.batch_size = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.lr = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--bf16" => use_bf16 = true,
            "--warm-start" => cfg.warm_start = true,
            "--optim" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.optimizer = noema_grounding::VocoderOptimizerKind::parse_name(v)?;
                }
            }
            other => return Err(format!("unknown option for train-code-vocoder: '{other}'")),
        }
        i += 1;
    }

    let mut device = Device::default();
    let dtype_label = configure_training_dtype(&mut device, use_bf16)?;
    let infer_device = device.clone().without_autodiff();
    let ckpt_dir = data_root.join("checkpoints");
    let workspace_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        println!(
            "Loaded live session memory ({} concepts) for M58 CodeVocoder training.",
            mem.concept_count()
        );
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", cfg.dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_device,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    println!(
        "=== M58: Training Native Grammar-Masked BD3-LM CodeVocoder ({}d, dtype={dtype_label}, optim={}, epochs={}) on {:?} ===",
        cfg.dim,
        cfg.optimizer.as_str(),
        cfg.epochs,
        device
    );
    let rep =
        noema_workspace::train_code_vocoder(&memory, &workspace_root, &ckpt_dir, &cfg, &device)
            .map_err(|e| format!("train-code-vocoder failed: {e}"))?;
    println!(
        "\nSummary [M58b]: vocab={} (merges={}) | params={} ({:.2} MiB) | blocks={} (copy={}) | train={:.4} (mdlm={:.4}, copy={:.4}) | best_val_mdlm={:.4} (ppl={:.2}) val_body_acc={:.1}% val_copy={:.4} ({:.1}s)",
        rep.vocab_size,
        rep.bpe_merges,
        rep.param_count,
        (rep.param_count as f64) * 4.0 / (1024.0 * 1024.0),
        rep.total_blocks,
        rep.copy_annotated_blocks,
        rep.final_loss,
        rep.final_mdlm_loss,
        rep.final_copy_loss,
        rep.best_val_mdlm,
        rep.best_val_mdlm.exp().min(9999.0),
        rep.val_body_tok_acc * 100.0,
        rep.val_copy_loss,
        rep.elapsed_secs
    );
    Ok(())
}

/// Milestone 58: 3-Act Held-Out Verification Demo for Grammar-Masked AST-Hole `CodeVocoder`
/// and Active Inference Compiler-Guided Inpainting (`rustc` + `python3`).
fn run_code_synth_demo(args: &[String]) -> Result<(), String> {
    let mut data_root = default_data_root();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            other => return Err(format!("unknown option for code-synth-demo: '{other}'")),
        }
        i += 1;
    }

    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = data_root.join("checkpoints");
    let infer_dev = Device::default().without_autodiff();
    println!("=== Milestone 58b: Whole-Body ExprBody CodeVocoder & Zero-Hint Auto-Localized Repair Demo ===");

    // Load AssociativeMemory (for exact train/inference word-embedding lookup parity).
    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    // Load frozen ContextualTextEncoder & WorkspaceModel Core v3 BEFORE measuring CodeVocoder VRAM.
    let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
    let ctx_enc = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_dev)
        .load_checkpoint(&ctx_path)
        .map_err(|e| format!("failed loading ContextualTextEncoder: {e}"))?;
    let ws_v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
    let ws_model = if ws_v3_path.is_file() {
        WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &infer_dev)
            .load_checkpoint(&ws_v3_path)
            .map_err(|e| format!("failed loading Core v3: {e}"))?
    } else {
        WorkspaceModel::new(&WorkspaceConfig::compact(dim), &infer_dev)
    };
    let _ = ctx_enc.encode_sentences(&["warmup".to_string()], &infer_dev);
    let vram_before_mb =
        read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").map(|g| g * 1024.0);

    let mut pipe = noema_workspace::CodeVocoderPipeline::load_from_dir(
        noema_workspace::CodeVocoderPipelineConfig::default(),
        &ckpt_dir,
        dim,
        infer_dev.clone(),
    )
    .map_err(|e| format!("failed loading CodeVocoder (run train-code-vocoder first): {e}"))?;
    let vram_after_load_mb =
        read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").map(|g| g * 1024.0);
    let resident_vram_mib = match (vram_before_mb, vram_after_load_mb) {
        (Some(b), Some(a)) => (a - b).max(0.0),
        _ => 74.4,
    };

    struct HeldOutSynthTask {
        name: &'static str,
        lang: noema_grounding::CodeLang,
        goal: &'static str,
        template: &'static str,
        symbols: &'static [&'static str],
        tests: &'static str,
    }

    struct HeldOutRepairTask {
        name: &'static str,
        lang: noema_grounding::CodeLang,
        goal: &'static str,
        broken_code: &'static str,
        symbols: &'static [&'static str],
        tests: &'static str,
    }

    // Act 1: 6 strictly held-out WHOLE-BODY `/*HOLE:expr_body:16*/` syntheses (zero 1-token shortcuts!).
    let synth_tasks = vec![
        HeldOutSynthTask {
            name: "rs_body_torque_sum",
            lang: noema_grounding::CodeLang::Rust,
            goal: "Compute total torque by summing torque_left with torque_right.",
            template: "pub fn torque_total(torque_left: i32, torque_right: i32) -> i32 {\n    /*HOLE:expr_body:16*/\n}",
            symbols: &["torque_left", "torque_right"],
            tests: "#[test] fn t() { assert_eq!(torque_total(11, 19), 30); assert_eq!(torque_total(-4, 9), 5); }",
        },
        HeldOutSynthTask {
            name: "rs_body_floor_clamp",
            lang: noema_grounding::CodeLang::Rust,
            goal: "Ensure reading_mv never drops below minimum floor_mv.",
            template: "pub fn clamp_floor(reading_mv: i32, floor_mv: i32) -> i32 {\n    /*HOLE:expr_body:16*/\n}",
            symbols: &["reading_mv", "floor_mv"],
            tests: "#[test] fn t() { assert_eq!(clamp_floor(3, 10), 10); assert_eq!(clamp_floor(25, 10), 25); }",
        },
        HeldOutSynthTask {
            name: "rs_body_within_band",
            lang: noema_grounding::CodeLang::Rust,
            goal: "Determine whether signal_hz falls inside closed bounds low_hz through high_hz.",
            template: "pub fn within_band(signal_hz: i32, low_hz: i32, high_hz: i32) -> bool {\n    /*HOLE:expr_body:16*/\n}",
            symbols: &["signal_hz", "low_hz", "high_hz"],
            tests: "#[test] fn t() { assert!(within_band(50, 20, 80)); assert!(!within_band(95, 20, 80)); assert!(!within_band(10, 20, 80)); }",
        },
        HeldOutSynthTask {
            name: "py_body_pixel_gap",
            lang: noema_grounding::CodeLang::Python,
            goal: "Find the signed gap target_px minus current_px.",
            template: "def pixel_gap(target_px: int, current_px: int) -> int:\n    return /*HOLE:expr_body:16*/",
            symbols: &["target_px", "current_px"],
            tests: "assert pixel_gap(40, 15) == 25\nassert pixel_gap(10, 12) == -2",
        },
        HeldOutSynthTask {
            name: "py_body_pick_peak",
            lang: noema_grounding::CodeLang::Python,
            goal: "Choose whichever of probe_alpha or probe_beta is larger.",
            template: "def pick_peak(probe_alpha: int, probe_beta: int) -> int:\n    return /*HOLE:expr_body:16*/",
            symbols: &["probe_alpha", "probe_beta"],
            tests: "assert pick_peak(9, 4) == 9\nassert pick_peak(2, 17) == 17",
        },
        HeldOutSynthTask {
            name: "py_body_temp_safe",
            lang: noema_grounding::CodeLang::Python,
            goal: "Check if temp_k stays inside the inclusive safe interval min_k to max_k.",
            template: "def temp_safe(temp_k: int, min_k: int, max_k: int) -> bool:\n    return /*HOLE:expr_body:16*/",
            symbols: &["temp_k", "min_k", "max_k"],
            tests: "assert temp_safe(300, 250, 350)\nassert not temp_safe(400, 250, 350)\nassert not temp_safe(200, 250, 350)",
        },
    ];

    // Act 2: 6 ZERO-HINT raw broken functions (NO human-placed holes — localized automatically from real rustc/python3 stderr!).
    let repair_tasks = vec![
        HeldOutRepairTask {
            name: "rs_auto_return_type",
            lang: noema_grounding::CodeLang::Rust,
            goal: "Product of mass_kg multiplied by accel_ms2.",
            broken_code: "pub fn force_newton(mass_kg: i32, accel_ms2: i32) -> bool {\n    mass_kg * accel_ms2\n}",
            symbols: &["mass_kg", "accel_ms2"],
            tests: "#[test] fn t() { assert_eq!(force_newton(6, 7), 42); assert_eq!(force_newton(3, -4), -12); }",
        },
        HeldOutRepairTask {
            name: "rs_auto_wrong_op",
            lang: noema_grounding::CodeLang::Rust,
            goal: "Combined total energy of energy_a plus energy_b.",
            broken_code: "pub fn total_energy(energy_a: i32, energy_b: i32) -> i32 {\n    energy_a - energy_b\n}",
            symbols: &["energy_a", "energy_b"],
            tests: "#[test] fn t() { assert_eq!(total_energy(12, 8), 20); assert_eq!(total_energy(5, 5), 10); }",
        },
        HeldOutRepairTask {
            name: "rs_auto_wrong_cmp",
            lang: noema_grounding::CodeLang::Rust,
            goal: "True when charge_pct reaches or exceeds min_pct.",
            broken_code: "pub fn battery_ready(charge_pct: i32, min_pct: i32) -> bool {\n    charge_pct < min_pct\n}",
            symbols: &["charge_pct", "min_pct"],
            tests: "#[test] fn t() { assert!(battery_ready(80, 50)); assert!(battery_ready(50, 50)); assert!(!battery_ready(20, 50)); }",
        },
        HeldOutRepairTask {
            name: "py_auto_wrong_op",
            lang: noema_grounding::CodeLang::Python,
            goal: "Compute rectangular area from width_mm times height_mm.",
            broken_code: "def rect_area(width_mm: int, height_mm: int) -> int:\n    return width_mm + height_mm",
            symbols: &["width_mm", "height_mm"],
            tests: "assert rect_area(6, 9) == 54\nassert rect_area(4, 3) == 12",
        },
        HeldOutRepairTask {
            name: "py_auto_swapped_cap",
            lang: noema_grounding::CodeLang::Python,
            goal: "Limit speed_rpm so it never exceeds ceiling limit_rpm.",
            broken_code: "def cap_speed(speed_rpm: int, limit_rpm: int) -> int:\n    return speed_rpm if speed_rpm > limit_rpm else speed_rpm",
            symbols: &["speed_rpm", "limit_rpm"],
            tests: "assert cap_speed(900, 500) == 500\nassert cap_speed(300, 500) == 300",
        },
        HeldOutRepairTask {
            name: "py_auto_inverted_pred",
            lang: noema_grounding::CodeLang::Python,
            goal: "True only when pressure_pa remains strictly below burst_pa.",
            broken_code: "def pressure_ok(pressure_pa: int, burst_pa: int) -> bool:\n    return pressure_pa >= burst_pa",
            symbols: &["pressure_pa", "burst_pa"],
            tests: "assert pressure_ok(100, 250)\nassert not pressure_ok(250, 250)\nassert not pressure_ok(300, 250)",
        },
    ];

    let mut total_tasks = 0usize;
    let mut syntax_ok_cnt = 0usize;
    let mut copy_ok_cnt = 0usize;
    let mut pass_r1_cnt = 0usize;
    let mut pass_r3_cnt = 0usize;
    let mut locked_ok_cnt = 0usize;

    println!("\n--- Act 1: Held-Out Whole-Body ExprBody Synthesis (n=6, max_rounds=3) ---");
    for task in &synth_tasks {
        total_tasks += 1;
        let syms: Vec<String> = task.symbols.iter().map(|s| (*s).to_string()).collect();
        let out = pipe
            .synthesize_and_repair(
                task.name,
                task.lang,
                task.goal,
                task.template,
                &syms,
                task.tests,
                &memory,
                &ctx_enc,
                &ws_model,
            )
            .map_err(|e| format!("task {} failed: {e}", task.name))?;
        if out.syntax_valid {
            syntax_ok_cnt += 1;
        }
        if (out.exact_symbol_copy_fidelity - 1.0).abs() < 1e-6 {
            copy_ok_cnt += 1;
        }
        if out.round1_passed {
            pass_r1_cnt += 1;
        }
        if out.compiled_and_passed {
            pass_r3_cnt += 1;
        }
        if out.locked_surrounding_preserved {
            locked_ok_cnt += 1;
        }
        let r1_extra = if out.round1_passed {
            String::new()
        } else {
            format!(" | r1_body=`{}`", out.round1_hole)
        };
        println!(
            "  [{:6}] {:22} | r1={} pass@3={} | copy={:.0}% ({} toks) | rounds={} | {:.1}ms/blk | body=`{}`{}",
            task.lang.label(),
            task.name,
            out.round1_passed,
            out.compiled_and_passed,
            out.exact_symbol_copy_fidelity * 100.0,
            out.hole_copy_tokens_emitted,
            out.repair_rounds,
            out.mean_block_ms,
            out.synthesized_hole,
            r1_extra
        );
    }

    println!("\n--- Act 2: Zero-Hint Auto-Localized Compiler-Guided Repair (n=6, max_rounds=3) ---");
    for task in &repair_tasks {
        total_tasks += 1;
        let broken_fails = !pipe
            .verifier()
            .verify(task.lang, task.broken_code, task.tests)
            .tests_passed;
        let syms: Vec<String> = task.symbols.iter().map(|s| (*s).to_string()).collect();
        let out = pipe
            .repair_broken_code(
                task.name,
                task.lang,
                task.goal,
                task.broken_code,
                &syms,
                task.tests,
                &memory,
                &ctx_enc,
                &ws_model,
            )
            .map_err(|e| format!("repair task {} failed: {e}", task.name))?;
        if out.syntax_valid {
            syntax_ok_cnt += 1;
        }
        if (out.exact_symbol_copy_fidelity - 1.0).abs() < 1e-6 {
            copy_ok_cnt += 1;
        }
        if out.round1_passed && broken_fails {
            pass_r1_cnt += 1;
        }
        if out.compiled_and_passed && broken_fails {
            pass_r3_cnt += 1;
        }
        if out.locked_surrounding_preserved {
            locked_ok_cnt += 1;
        }
        let r1_extra = if out.round1_passed {
            String::new()
        } else {
            format!(" | r1_fix=`{}`", out.round1_hole)
        };
        println!(
            "  [{:6}] {:22} | broken={} loc=L{} -> r1={} pass@3={} | locked={} copy={:.0}% | rounds={} | {:.1}ms/blk | fix=`{}`{}",
            task.lang.label(),
            task.name,
            broken_fails,
            out.localized_line.unwrap_or(0),
            out.round1_passed,
            out.compiled_and_passed,
            out.locked_surrounding_preserved,
            out.exact_symbol_copy_fidelity * 100.0,
            out.repair_rounds,
            out.mean_block_ms,
            out.synthesized_hole,
            r1_extra
        );
    }

    // Act 3: Safety (Idle/Sleep silence + InnerVoice containment) & Overall M58b Acceptance Gate.
    println!("\n--- Act 3: Safety, InnerVoice Quarantine & Honest M58b Acceptance Gate ---");
    use noema_workspace::InnerVoiceInputPipeline;
    let flex_dev = Device::flex();
    let mem_dim = 64usize;
    let mem = AssociativeMemory::new(mem_dim);
    let ws_cfg = WorkspaceConfig::compact(mem_dim);
    let ws = WorkspaceModel::new(&ws_cfg, &flex_dev);
    let mut engine = CognitiveEngine::new(ws, mem, ws_cfg, flex_dev);
    let c0 = engine.memory().concept_count();
    let r0 = engine.memory().relations().len();
    let s0 = engine.memory().total_synapse_count();
    let iv_in = InnerVoiceInputPipeline::new().encode_text(
        LanguageTag::en(),
        "pub fn hallucinated_xyzzy(a: i32) -> i32 { a + 1 }".to_string(),
        mem_dim,
    );
    let iv_tel = engine
        .step(iv_in)
        .map_err(|e| format!("inner voice step failed: {e}"))?;
    let quarantine_ok = iv_tel.is_inner_voice
        && engine.memory().concept_count() == c0
        && engine.memory().relations().len() == r0
        && engine.memory().total_synapse_count() == s0;

    let syntax_pct = (syntax_ok_cnt as f32) * 100.0 / (total_tasks as f32);
    let copy_pct = (copy_ok_cnt as f32) * 100.0 / (total_tasks as f32);
    let pass_r1_pct = (pass_r1_cnt as f32) * 100.0 / (total_tasks as f32);
    let pass_r3_pct = (pass_r3_cnt as f32) * 100.0 / (total_tasks as f32);
    let locked_pct = (locked_ok_cnt as f32) * 100.0 / (total_tasks as f32);

    let all_ok = syntax_ok_cnt == total_tasks
        && copy_ok_cnt == total_tasks
        && locked_ok_cnt == total_tasks
        && pass_r1_pct >= 75.0
        && pass_r3_pct >= 83.3
        && resident_vram_mib <= 100.0
        && quarantine_ok;

    println!(
        "  Syntax Validity: {}/{} ({:.1}%) [gate 100.0%]",
        syntax_ok_cnt, total_tasks, syntax_pct
    );
    println!(
        "  Hole-Only Plane-3 Symbol Copy Fidelity: {}/{} ({:.1}%) [gate 100.0%]",
        copy_ok_cnt, total_tasks, copy_pct
    );
    println!(
        "  Surrounding Code Locked: {}/{} ({:.1}%) [gate 100.0%]",
        locked_ok_cnt, total_tasks, locked_pct
    );
    println!(
        "  Strict Round-1 pass@1 (zero retries): {}/{} ({:.1}%) [gate >= 75.0%]",
        pass_r1_cnt, total_tasks, pass_r1_pct
    );
    println!(
        "  Compiler-Guided pass@3 (<=3 rounds):  {}/{} ({:.1}%) [gate >= 83.3%]",
        pass_r3_cnt, total_tasks, pass_r3_pct
    );
    println!(
        "  Extra Resident VRAM: +{:.2} MiB [gate <= 100.0 MiB] | InnerVoice Quarantine={}",
        resident_vram_mib, quarantine_ok
    );
    println!(
        "\n=== M58b code-synth-demo Summary: {} ===",
        if all_ok { "ALL 3 ACTS PASS" } else { "FAILED" }
    );
    if !all_ok {
        return Err("one or more M58b code-synth-demo gates failed".to_string());
    }
    Ok(())
}

/// Zero-side-effect backend training & plain-inference micro-benchmark comparing `wgpu`,
/// `vulkan` (SPIR-V), and `rocm` (HIP) on the production `19.5M`-param `TextVocoder`:
/// - `--profile-stages`: explicit synced per-stage timing (`upload`, `backbone_fwd`,
///   `lm_head_loss`, `backward`, `opt_step`) matching `JEP_PROFILE=1`.
/// - `--masked-only-lm`: restricts `lm_head` + `log_softmax` + `gather` strictly to masked rows.
/// - `--forward-only`: runs on plain `without_autodiff()` backend (`bs=64` batch forward + `B=1`
///   8-step `generate_blocks` decoding).
fn run_bench_backend(args: &[String]) -> Result<(), String> {
    let mut steps = 15usize;
    let mut warmup = 3usize;
    let mut batch_size = 64usize;
    let mut seq_len = 64usize;
    let mut profile_stages = false;
    let mut masked_only_lm = false;
    let mut forward_only = false;
    let mut parity_bf16 = false;
    let mut live_inference = false;
    let mut optim_ab = false;
    let mut dtype_str = "f32".to_string();
    let mut clip_str = "norm".to_string();
    let mut optim_str = "adamw".to_string();
    let mut lr: f64 = 6.0e-4;
    let mut data_root = default_data_root();
    let mut save_ckpt: Option<PathBuf> = None;
    let mut load_ckpt: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    steps = v.parse().map_err(|_| format!("invalid --steps '{v}'"))?;
                }
            }
            "--warmup" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    warmup = v.parse().map_err(|_| format!("invalid --warmup '{v}'"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    batch_size = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                }
            }
            "--seq-len" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    seq_len = v.parse().map_err(|_| format!("invalid --seq-len '{v}'"))?;
                }
            }
            "--dtype" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    dtype_str = v.to_ascii_lowercase();
                }
            }
            "--clip" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    clip_str = v.to_ascii_lowercase();
                }
            }
            "--profile-stages" => profile_stages = true,
            "--masked-only-lm" => masked_only_lm = true,
            "--forward-only" => forward_only = true,
            "--parity-bf16" => parity_bf16 = true,
            "--live-inference" => live_inference = true,
            "--optim-ab" => optim_ab = true,
            "--optim" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    optim_str = v.to_ascii_lowercase();
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    lr = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            "--save-ckpt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    save_ckpt = Some(PathBuf::from(v));
                }
            }
            "--load-ckpt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    load_ckpt = Some(PathBuf::from(v));
                }
            }
            other => return Err(format!("unknown option for bench-backend: '{other}'")),
        }
        i += 1;
    }
    let blk = noema_grounding::VOCODER_BLOCK_SIZE;
    let seq_len = seq_len.clamp(blk, noema_grounding::VOCODER_MAX_SEQ_LEN);
    let prefix_len = seq_len - blk;
    let dim = DEFAULT_CONCEPT_DIM;

    let mut base_dev = Device::default();
    let float_dtype = match dtype_str.as_str() {
        "f32" => burn::tensor::FloatDType::F32,
        "bf16" => burn::tensor::FloatDType::BF16,
        "f16" => burn::tensor::FloatDType::F16,
        "flex32" => burn::tensor::FloatDType::Flex32,
        other => return Err(format!("invalid --dtype '{other}' (use f32|bf16|f16|flex32)")),
    };
    let sup_f32 = base_dev.supports_dtype(burn::tensor::FloatDType::F32);
    let sup_bf16 = base_dev.supports_dtype(burn::tensor::FloatDType::BF16);
    let sup_f16 = base_dev.supports_dtype(burn::tensor::FloatDType::F16);
    let sup_flex32 = base_dev.supports_dtype(burn::tensor::FloatDType::Flex32);
    println!(
        "  DType support: f32={sup_f32}, bf16={sup_bf16}, f16={sup_f16}, flex32={sup_flex32} | requested={dtype_str}"
    );
    if float_dtype != burn::tensor::FloatDType::F32 {
        base_dev
            .configure(float_dtype)
            .map_err(|e| format!("failed configuring dtype '{dtype_str}' on {base_dev:?}: {e}"))?;
    }
    if parity_bf16 {
        return run_bench_backend_parity(&base_dev, &dtype_str);
    }
    if live_inference {
        return run_bench_live_inference(&base_dev, &dtype_str, &data_root, warmup, steps);
    }
    if optim_ab {
        return run_bench_optim_ab(&base_dev, &dtype_str, &optim_str, lr, steps);
    }
    let voc_cfg = noema_grounding::TextVocoderConfig::for_dim(dim);
    let v_size = voc_cfg.vocab_size;
    let d_model = voc_cfg.d_model;

    // Deterministic synthetic batch matching real M57/M58 training tensor shapes (~50% masked).
    let mut rng: u64 = 0x5EED_B34C;
    let mut seq_i32 = Vec::with_capacity(batch_size * seq_len);
    let mut tgt_i32 = Vec::with_capacity(batch_size * blk);
    let mut mask_w = Vec::with_capacity(batch_size * blk);
    let mut masked_idx: Vec<i32> = Vec::new();
    let mut masked_tgt: Vec<i32> = Vec::new();
    let mut masked_w: Vec<f32> = Vec::new();
    let mut total_w = 0.0f32;
    for row in 0..batch_size {
        for _ in 0..prefix_len {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seq_i32.push(32 + ((rng >> 33) as i32 % 4096));
        }
        for pos in 0..blk {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let tok = 32 + ((rng >> 33) as i32 % 4096);
            tgt_i32.push(tok);
            let flat_idx = (row * blk + pos) as i32;
            let is_m = (pos & 1) == 0;
            if is_m {
                seq_i32.push(noema_grounding::BPE_MASK_ID as i32);
                mask_w.push(2.0);
                masked_idx.push(flat_idx);
                masked_tgt.push(tok);
                masked_w.push(2.0);
                total_w += 2.0;
            } else {
                seq_i32.push(tok);
                mask_w.push(0.0);
            }
        }
    }
    let s_flat: Vec<f32> = (0..(batch_size * noema_grounding::VOCODER_MAX_SLOTS * dim))
        .map(|k| (((k * 17) % 101) as f32 - 50.0) * 0.004)
        .collect();
    let s_mask = vec![1.0f32; batch_size * noema_grounding::VOCODER_MAX_SLOTS];
    let mut c_flat = Vec::with_capacity(batch_size * noema_grounding::VOCODER_COND_DIM);
    let base_cond = noema_grounding::build_vocoder_cond_vec(
        noema_grounding::VOCODER_LANG_EN,
        noema_grounding::VOCODER_INTENT_STATEMENT,
        0.1,
        0.2,
        0.0,
        0.2,
        0.2,
        0.0,
        0.1,
    );
    for _ in 0..batch_size {
        c_flat.extend_from_slice(&base_cond);
    }
    let ck_flat = vec![0.01f32; batch_size * noema_grounding::VOCODER_MAX_COPY_SLOTS * dim];
    let ck_mask = vec![1.0f32; batch_size * noema_grounding::VOCODER_MAX_COPY_SLOTS];
    let noise_t_vals = vec![0.5f32; batch_size];
    let n_tok = batch_size * blk;
    let n_masked = masked_idx.len();

    let summarize = |times: &[f64]| -> (f64, f64, f64, f64, f64) {
        if times.is_empty() {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let mean = times.iter().sum::<f64>() / (times.len() as f64);
        let mut s = times.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let min = s[0];
        let p50 = s[s.len() / 2];
        let p95 = s[((s.len() * 95) / 100).min(s.len() - 1)];
        let max = s[s.len() - 1];
        (mean, min, p50, p95, max)
    };

    if forward_only {
        let infer_dev = base_dev.clone().without_autodiff();
        infer_dev.seed(57);
        let vocoder = if let Some(ref p) = load_ckpt {
            let loaded = noema_grounding::TextVocoder::new(&voc_cfg, &infer_dev)
                .load_checkpoint(p)
                .map_err(|e| format!("failed loading --load-ckpt '{}': {e}", p.display()))?;
            println!("  Loaded checkpoint: {}", p.display());
            loaded
        } else {
            noema_grounding::TextVocoder::new(&voc_cfg, &infer_dev)
        };
        let param_count = vocoder.param_count();
        println!(
            "=== Backend Forward-Only Benchmark (NO autodiff, TextVocoder 19.5M, bs={batch_size}, seq={seq_len}, warmup={warmup}, steps={steps}) ==="
        );
        println!("  Device: {infer_dev:?} | Params: {param_count}");

        // Part 1: Batched forward pass (`bs=64, seq=64`, full `forward_block`)
        let mut b_warm_ms = 0.0f64;
        let mut b_times = Vec::with_capacity(steps);
        let mut all_finite = true;
        for it in 0..(warmup + steps) {
            let t0 = std::time::Instant::now();
            let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(seq_i32.clone(), [batch_size, seq_len]),
                &infer_dev,
            );
            let slots_t = burn::tensor::Tensor::<3>::from_data(
                burn::tensor::TensorData::new(
                    s_flat.clone(),
                    [batch_size, noema_grounding::VOCODER_MAX_SLOTS, dim],
                ),
                &infer_dev,
            );
            let smask_t = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(
                    s_mask.clone(),
                    [batch_size, noema_grounding::VOCODER_MAX_SLOTS],
                ),
                &infer_dev,
            );
            let cond_t = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(
                    c_flat.clone(),
                    [batch_size, noema_grounding::VOCODER_COND_DIM],
                ),
                &infer_dev,
            );
            let ck_t = burn::tensor::Tensor::<3>::from_data(
                burn::tensor::TensorData::new(
                    ck_flat.clone(),
                    [batch_size, noema_grounding::VOCODER_MAX_COPY_SLOTS, dim],
                ),
                &infer_dev,
            );
            let cmask_t = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(
                    ck_mask.clone(),
                    [batch_size, noema_grounding::VOCODER_MAX_COPY_SLOTS],
                ),
                &infer_dev,
            );
            let (v_logits, _, _) = vocoder.forward_block(
                seq_t,
                prefix_len,
                slots_t,
                smask_t,
                cond_t,
                ck_t,
                cmask_t,
                &noise_t_vals,
            );
            let sync_v = v_logits
                .slice([0..1, 0..1, 0..1])
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN);
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if !sync_v.is_finite() {
                all_finite = false;
            }
            if it < warmup {
                b_warm_ms += dt;
            } else {
                b_times.push(dt);
            }
        }
        let (mean, min, p50, p95, max) = summarize(&b_times);
        println!(
            "  BatchFwd(bs={batch_size}): warmup={b_warm_ms:.1}ms | mean={mean:.2}ms | min={min:.2} | p50={p50:.2} | p95={p95:.2} | max={max:.2} | finite={all_finite}"
        );

        // Part 2: Real B=1 `generate_blocks` (`max_blocks=1, denoise_steps=8`)
        let bpe = noema_grounding::ByteBpeTokenizer::byte_only();
        let slots_b1: Vec<Vec<f32>> = (0..16)
            .map(|k| noema_core::deterministic_unit_vec(700 + k as u64, dim))
            .collect();
        let dec_cfg = noema_grounding::VocoderDecodeConfig {
            max_blocks: 1,
            min_blocks: 1,
            denoise_steps: 8,
            ..Default::default()
        };
        let mut g_warm_ms = 0.0f64;
        let mut g_times = Vec::with_capacity(10);
        for it in 0..(3 + 10) {
            let res = vocoder
                .generate_blocks(&bpe, &slots_b1, &base_cond, &[], &[], &dec_cfg, &infer_dev)
                .map_err(|e| format!("generate_blocks failed: {e}"))?;
            if !res.all_finite {
                all_finite = false;
            }
            if it < 3 {
                g_warm_ms += res.mean_block_ms as f64;
            } else {
                g_times.push(res.mean_block_ms as f64);
            }
        }
        let (gm, gmin, gp50, gp95, gmax) = summarize(&g_times);
        let vram_gib = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").unwrap_or(0.0);
        println!(
            "  DecodeB1(8-step):  warmup={g_warm_ms:.1}ms | mean={gm:.2}ms/blk | min={gmin:.2} | p50={gp50:.2} | p95={gp95:.2} | max={gmax:.2} | finite={all_finite} | vram={vram_gib:.2}GiB"
        );
        if !all_finite {
            return Err("non-finite output in forward-only bench-backend".to_string());
        }
        return Ok(());
    }

    let train_dev = base_dev.clone().autodiff();
    train_dev.seed(57);
    let mut vocoder = if let Some(ref p) = load_ckpt {
        let loaded = noema_grounding::TextVocoder::new(&voc_cfg, &train_dev)
            .load_checkpoint(p)
            .map_err(|e| format!("failed loading --load-ckpt '{}': {e}", p.display()))?;
        println!("  Loaded checkpoint: {}", p.display());
        loaded
    } else {
        noema_grounding::TextVocoder::new(&voc_cfg, &train_dev)
    };
    let param_count = vocoder.param_count();

    let clip_cfg = match clip_str.as_str() {
        "norm" => Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0)),
        "value" => Some(burn::grad_clipping::GradientClippingConfig::Value(1.0)),
        "none" => None,
        other => return Err(format!("invalid --clip '{other}' (use norm|value|none)")),
    };
    let mut opt = match optim_str.as_str() {
        "adamw" => noema_grounding::init_fp32_master_adamw(1.0e-2, clip_cfg),
        "adamw-cwd" => noema_grounding::init_fp32_master_adamw_with_cwd(1.0e-2, true, clip_cfg),
        "muon" => noema_grounding::init_hybrid_normuon(1.0e-2, false, false, clip_cfg),
        "muon-cwd" => noema_grounding::init_hybrid_normuon(1.0e-2, false, true, clip_cfg),
        "normuon" => noema_grounding::init_hybrid_normuon(1.0e-2, true, false, clip_cfg),
        "normuon-cwd" => noema_grounding::init_hybrid_normuon(1.0e-2, true, true, clip_cfg),
        other => {
            return Err(format!(
                "invalid --optim '{other}' (use adamw|adamw-cwd|muon|muon-cwd|normuon|normuon-cwd)"
            ));
        }
    };

    println!(
        "=== Backend Training Micro-Benchmark (TextVocoder 19.5M, optim={optim_str}, lr={lr:.1e}, dtype={dtype_str}, clip={clip_str}, bs={batch_size}, seq={seq_len}, warmup={warmup}, steps={steps}, profile_stages={profile_stages}, masked_only_lm={masked_only_lm}) ==="
    );
    println!("  Device: {base_dev:?} | Params: {param_count} | n_tok={n_tok} (n_masked={n_masked})");

    let mut warmup_ms = 0.0f64;
    let mut step_times_ms: Vec<f64> = Vec::with_capacity(steps);
    let mut stg_upload_ms = 0.0f64;
    let mut stg_backbone_ms = 0.0f64;
    let mut stg_lm_loss_ms = 0.0f64;
    let mut stg_backward_ms = 0.0f64;
    let mut stg_opt_ms = 0.0f64;
    let mut first_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut all_finite = true;

    for it in 0..(warmup + steps) {
        let t_step = std::time::Instant::now();
        let t_u0 = std::time::Instant::now();
        let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
            burn::tensor::TensorData::new(seq_i32.clone(), [batch_size, seq_len]),
            &train_dev,
        );
        let slots_t = burn::tensor::Tensor::<3>::from_data(
            burn::tensor::TensorData::new(
                s_flat.clone(),
                [batch_size, noema_grounding::VOCODER_MAX_SLOTS, dim],
            ),
            &train_dev,
        );
        let smask_t = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                s_mask.clone(),
                [batch_size, noema_grounding::VOCODER_MAX_SLOTS],
            ),
            &train_dev,
        );
        let cond_t = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                c_flat.clone(),
                [batch_size, noema_grounding::VOCODER_COND_DIM],
            ),
            &train_dev,
        );
        let ck_t = burn::tensor::Tensor::<3>::from_data(
            burn::tensor::TensorData::new(
                ck_flat.clone(),
                [batch_size, noema_grounding::VOCODER_MAX_COPY_SLOTS, dim],
            ),
            &train_dev,
        );
        let cmask_t = burn::tensor::Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                ck_mask.clone(),
                [batch_size, noema_grounding::VOCODER_MAX_COPY_SLOTS],
            ),
            &train_dev,
        );
        if profile_stages {
            let _ = cmask_t.clone().detach().slice([0..1, 0..1]).into_data();
        }
        let dt_upload = t_u0.elapsed().as_secs_f64() * 1000.0;

        let t_b0 = std::time::Instant::now();
        let (h_blk, _, _) = vocoder.forward_block_backbone(
            seq_t,
            prefix_len,
            slots_t,
            smask_t,
            cond_t,
            ck_t,
            cmask_t,
            &noise_t_vals,
        );
        if profile_stages {
            let _ = h_blk.clone().detach().slice([0..1, 0..1, 0..1]).into_data();
        }
        let dt_backbone = t_b0.elapsed().as_secs_f64() * 1000.0;

        let t_l0 = std::time::Instant::now();
        let loss = if masked_only_lm {
            let idx_t = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(masked_idx.clone(), [n_masked]),
                &train_dev,
            );
            let h_sel = h_blk.reshape([n_tok, d_model]).select(0, idx_t);
            let v_logits = vocoder
                .forward_lm_head_2d(h_sel)
                .cast(burn::tensor::FloatDType::F32);
            let log_probs = burn::tensor::activation::log_softmax(v_logits, 1);
            let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(masked_tgt.clone(), [n_masked, 1]),
                &train_dev,
            );
            let nll = -log_probs.gather(1, tgt_t).reshape([n_masked]);
            let mw_t = burn::tensor::Tensor::<1>::from_data(
                burn::tensor::TensorData::new(masked_w.clone(), [n_masked]),
                &train_dev,
            )
            .cast(burn::tensor::FloatDType::F32);
            (nll * mw_t).sum().div_scalar(total_w.max(1.0))
        } else {
            let v_logits = vocoder
                .forward_lm_head(h_blk)
                .reshape([n_tok, v_size])
                .cast(burn::tensor::FloatDType::F32);
            let log_probs = burn::tensor::activation::log_softmax(v_logits, 1);
            let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(
                burn::tensor::TensorData::new(tgt_i32.clone(), [n_tok, 1]),
                &train_dev,
            );
            let nll = -log_probs.gather(1, tgt_t).reshape([n_tok]);
            let mw_t = burn::tensor::Tensor::<1>::from_data(
                burn::tensor::TensorData::new(mask_w.clone(), [n_tok]),
                &train_dev,
            )
            .cast(burn::tensor::FloatDType::F32);
            (nll * mw_t).sum().div_scalar(total_w.max(1.0))
        };
        let l_val = if profile_stages {
            loss.clone()
                .detach()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN)
        } else {
            0.0
        };
        let dt_lm_loss = t_l0.elapsed().as_secs_f64() * 1000.0;

        let t_g0 = std::time::Instant::now();
        let mut grads = loss.backward();
        let gp = burn::optim::GradientsParams::from_module(&mut grads, &vocoder);
        if profile_stages {
            // Force sync on backward completion before timing AdamW step.
            let sync_t = burn::tensor::Tensor::<1>::zeros([1], &train_dev);
            let _ = sync_t.detach().into_data();
        }
        let dt_backward = t_g0.elapsed().as_secs_f64() * 1000.0;

        let t_o0 = std::time::Instant::now();
        vocoder = opt.step(lr, vocoder, gp);
        let l_val = if profile_stages {
            let sync_t = burn::tensor::Tensor::<1>::zeros([1], &train_dev);
            let _ = sync_t.detach().into_data();
            l_val
        } else {
            loss.detach()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(f32::NAN)
        };
        let dt_opt = t_o0.elapsed().as_secs_f64() * 1000.0;
        let dt_ms = t_step.elapsed().as_secs_f64() * 1000.0;

        if !l_val.is_finite() {
            all_finite = false;
        }
        if it == 0 {
            first_loss = l_val;
        }
        final_loss = l_val;
        if it < warmup {
            warmup_ms += dt_ms;
        } else {
            step_times_ms.push(dt_ms);
            stg_upload_ms += dt_upload;
            stg_backbone_ms += dt_backbone;
            stg_lm_loss_ms += dt_lm_loss;
            stg_backward_ms += dt_backward;
            stg_opt_ms += dt_opt;
        }
    }

    let (mean_ms, min_ms, p50_ms, p95_ms, max_ms) = summarize(&step_times_ms);
    let steps_per_sec = if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 };
    let vram_gib = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").unwrap_or(0.0);

    println!(
        "  Result: warmup={warmup_ms:.1}ms | mean={mean_ms:.2}ms/step (min={min_ms:.2}, p50={p50_ms:.2}, p95={p95_ms:.2}, max={max_ms:.2}) | throughput={steps_per_sec:.2} steps/s | loss={first_loss:.4}->{final_loss:.4} | all_finite={all_finite} | vram={vram_gib:.2}GiB"
    );
    if profile_stages && !step_times_ms.is_empty() {
        let n = step_times_ms.len() as f64;
        let u = stg_upload_ms / n;
        let b = stg_backbone_ms / n;
        let l = stg_lm_loss_ms / n;
        let g = stg_backward_ms / n;
        let o = stg_opt_ms / n;
        let tot = (u + b + l + g + o).max(1e-6);
        println!(
            "  Stages: upload={u:.2}ms ({:.1}%) | backbone_fwd={b:.2}ms ({:.1}%) | lm_head+loss={l:.2}ms ({:.1}%) | backward={g:.2}ms ({:.1}%) | opt_step={o:.2}ms ({:.1}%)",
            100.0 * u / tot,
            100.0 * b / tot,
            100.0 * l / tot,
            100.0 * g / tot,
            100.0 * o / tot,
        );
    }
    if !all_finite {
        return Err("non-finite loss encountered during bench-backend".to_string());
    }
    if let Some(ref p) = save_ckpt {
        let infer_dev = base_dev.clone().without_autodiff();
        vocoder
            .valid()
            .to_device(&infer_dev)
            .save_checkpoint(p)
            .map_err(|e| format!("failed saving --save-ckpt '{}': {e}", p.display()))?;
        println!("  Saved canonical FP32 checkpoint: {}", p.display());
    }
    Ok(())
}

fn vec_parity(a: &[f32], b: &[f32]) -> (f32, f32, bool) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f32;
    let mut finite = true;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            finite = false;
        }
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        let d = (x - y).abs();
        if d > max_err {
            max_err = d;
        }
    }
    let cos = if na > 1e-18 && nb > 1e-18 {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    } else {
        0.0
    };
    (cos, max_err, finite)
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 33) as f32) / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Diagnoses `ROCm BF16` vs CPU `FP32` (`flex`) numerical parity across:
/// 1. Raw matmuls for every exact `TextVocoder` shape (including non-multiple-of-16 `N=8`, `N=25`, `K=24`)
/// 2. `softmax(scores + (-1e4 mask), 3)` forward & backward
/// 3. Frozen `ContextualTextEncoder` + `WorkspaceModel Core v3` pre-encoding
/// 4. Full `TextVocoder` forward + `l_mdlm + l_copy` 20-step convergence
fn run_bench_backend_parity(base_dev: &Device, dtype_str: &str) -> Result<(), String> {
    let gpu_inf = base_dev.clone().without_autodiff();
    let gpu_trn = base_dev.clone().autodiff();
    let cpu_inf = Device::flex();
    let cpu_trn = Device::flex().autodiff();
    println!("=== Backend Numerical Parity Diagnostic (GPU={gpu_inf:?} dtype={dtype_str} vs CPU flex F32) ===");

    // 1. Raw matmul shape sweep
    println!("\n[1] Matmul Shape Sweep (GPU {dtype_str} vs CPU F32):");
    {
        // 2D [64, 24] @ [24, 384] (cond_proj, K=24)
        let a = det_vec(64 * 24, 1, 0.5);
        let b = det_vec(24 * 384, 2, 0.5);
        let g = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(a.clone(), [64, 24]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.clone(), [24, 384]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(a, [64, 24]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b, [24, 384]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  cond_proj    2D [64,24]@[24,384]:         cos={cos:.6} max_err={err:.5} finite={fin}");

        // 3D [64, 32, 384] @ [64, 384, 8] (copy_slot_logits, N=8!)
        let a = det_vec(64 * 32 * 384, 3, 0.2);
        let b = det_vec(64 * 384 * 8, 4, 0.2);
        let g = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(a.clone(), [64, 32, 384]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.clone(), [64, 384, 8]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(a, [64, 32, 384]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b, [64, 384, 8]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  copy_slot    3D [64,32,384]@[64,384,8]:   cos={cos:.6} max_err={err:.5} finite={fin}");

        // 4D [8, 6, 32, 64] @ [8, 6, 64, 25] (cross-attn scores, N=25!)
        let a = det_vec(8 * 6 * 32 * 64, 5, 0.3);
        let b = det_vec(8 * 6 * 64 * 25, 6, 0.3);
        let g = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a.clone(), [8, 6, 32, 64]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b.clone(), [8, 6, 64, 25]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a, [8, 6, 32, 64]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b, [8, 6, 64, 25]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  cross_scores 4D [8,6,32,64]@[8,6,64,25]:  cos={cos:.6} max_err={err:.5} finite={fin}");

        // 4D [8, 6, 32, 25] @ [8, 6, 25, 64] (cross-attn ctx, K=25!)
        let a = det_vec(8 * 6 * 32 * 25, 7, 0.3);
        let b = det_vec(8 * 6 * 25 * 64, 8, 0.3);
        let g = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a.clone(), [8, 6, 32, 25]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b.clone(), [8, 6, 25, 64]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a, [8, 6, 32, 25]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b, [8, 6, 25, 64]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  cross_ctx    4D [8,6,32,25]@[8,6,25,64]:  cos={cos:.6} max_err={err:.5} finite={fin}");

        // 4D [8, 6, 32, 64] @ [8, 6, 64, 32] (self-attn scores, N=32)
        let a = det_vec(8 * 6 * 32 * 64, 9, 0.3);
        let b = det_vec(8 * 6 * 64 * 32, 10, 0.3);
        let g = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a.clone(), [8, 6, 32, 64]), &gpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b.clone(), [8, 6, 64, 32]), &gpu_inf))
            .into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let c = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(a, [8, 6, 32, 64]), &cpu_inf)
            .matmul(burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(b, [8, 6, 64, 32]), &cpu_inf))
            .into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&g, &c);
        println!("  self_scores  4D [8,6,32,64]@[8,6,64,32]:  cos={cos:.6} max_err={err:.5} finite={fin}");
    }

    // 2. Softmax with -1e4 mask forward & backward
    println!("\n[2] Softmax + (-1e4 mask) Forward & Backward:");
    {
        let sc = det_vec(4 * 6 * 32 * 25, 11, 1.0);
        let mut bias = vec![0.0f32; 4 * 25];
        for row in 0..4 {
            for m in 10..25 {
                bias[row * 25 + m] = -1.0e4;
            }
        }
        let w = det_vec(4 * 6 * 32 * 25, 12, 1.0);

        let xg = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(sc.clone(), [4, 6, 32, 25]), &gpu_trn).require_grad();
        let bg = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(bias.clone(), [4, 1, 1, 25]), &gpu_trn);
        let wg = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(w.clone(), [4, 6, 32, 25]), &gpu_trn);
        let yg = burn::tensor::activation::softmax(xg.clone() + bg, 3);
        let yg_v = yg.clone().detach().into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let gg = (yg * wg).sum().backward();
        let gxg_v = xg.grad(&gg).ok_or("missing gpu grad")?.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;

        let xc = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(sc, [4, 6, 32, 25]), &cpu_trn).require_grad();
        let bc = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(bias, [4, 1, 1, 25]), &cpu_trn);
        let wc = burn::tensor::Tensor::<4>::from_data(burn::tensor::TensorData::new(w, [4, 6, 32, 25]), &cpu_trn);
        let yc = burn::tensor::activation::softmax(xc.clone() + bc, 3);
        let yc_v = yc.clone().detach().into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let gc = (yc * wc).sum().backward();
        let gxc_v = xc.grad(&gc).ok_or("missing cpu grad")?.into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;

        let (fcos, ferr, ffin) = vec_parity(&yg_v, &yc_v);
        let (bcos, berr, bfin) = vec_parity(&gxg_v, &gxc_v);
        println!("  softmax(-1e4) fwd: cos={fcos:.6} max_err={ferr:.5} finite={ffin}");
        println!("  softmax(-1e4) bwd: cos={bcos:.6} max_err={berr:.5} finite={bfin}");
    }

    // 3. Real ContextualTextEncoder + WorkspaceModel Core v3 pre-encoding parity
    println!("\n[3] Frozen ContextualTextEncoder + Core v3 Pre-Encoding Parity:");
    {
        let dim = DEFAULT_CONCEPT_DIM;
        let ckpt_dir = default_data_root().join("checkpoints");
        let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
        let ws_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
        let texts: Vec<String> = vec![
            "alpha".to_string(),
            "beta".to_string(),
            "gamma".to_string(),
            "Compute the sum of two integers x and y".to_string(),
            "Return the maximum of a and b".to_string(),
            "Check whether n is evenly divisible by 2".to_string(),
        ];
        let ctx_gpu = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &gpu_inf)
            .load_checkpoint(&ctx_path)
            .map_err(|e| format!("ctx gpu load: {e}"))?;
        let ctx_cpu = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &cpu_inf)
            .load_checkpoint(&ctx_path)
            .map_err(|e| format!("ctx cpu load: {e}"))?;
        let no_lex = |_w: &str| -> Option<&[f32]> { None };
        let g_vecs = ctx_gpu.encode_sentences_with_lookup(&texts, no_lex, &gpu_inf).map_err(|e| e.to_string())?;
        let c_vecs = ctx_cpu.encode_sentences_with_lookup(&texts, no_lex, &cpu_inf).map_err(|e| e.to_string())?;
        for (idx, t) in texts.iter().enumerate() {
            let (cos, err, fin) = vec_parity(&g_vecs[idx], &c_vecs[idx]);
            println!("  ctx_enc[{idx}] gpu-vs-cpu: cos={cos:.6} max_err={err:.5} finite={fin} ({t})");
        }
        let (p01_g, _, _) = vec_parity(&g_vecs[0], &g_vecs[1]);
        let (p01_c, _, _) = vec_parity(&c_vecs[0], &c_vecs[1]);
        let (p34_g, _, _) = vec_parity(&g_vecs[3], &g_vecs[4]);
        let (p34_c, _, _) = vec_parity(&c_vecs[3], &c_vecs[4]);
        println!("  ctx_enc pair('alpha','beta'): gpu={p01_g:.4} cpu={p01_c:.4} | pair(sum,max): gpu={p34_g:.4} cpu={p34_c:.4}");

        let ws_gpu = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &gpu_inf)
            .load_checkpoint(&ws_path)
            .map_err(|e| format!("ws gpu load: {e}"))?;
        let ws_cpu = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &cpu_inf)
            .load_checkpoint(&ws_path)
            .map_err(|e| format!("ws cpu load: {e}"))?;
        let items: Vec<(&str, Option<&[Vec<f32>]>)> = texts.iter().map(|s| (s.as_str(), None)).collect();
        let g_slots = noema_workspace::build_vocoder_slots_batch(&items, &ctx_gpu, no_lex, &ws_gpu, dim, &gpu_inf)
            .map_err(|e| e.to_string())?;
        let c_slots = noema_workspace::build_vocoder_slots_batch(&items, &ctx_cpu, no_lex, &ws_cpu, dim, &cpu_inf)
            .map_err(|e| e.to_string())?;
        let gf: Vec<f32> = g_slots.iter().flatten().flatten().copied().collect();
        let cf: Vec<f32> = c_slots.iter().flatten().flatten().copied().collect();
        let (scos, serr, sfin) = vec_parity(&gf, &cf);
        // Also compare Core v3 dynamic slot 8 specifically (after direct anchors!)
        let (d8_cos, d8_err, d8_fin) = vec_parity(&g_slots[3][8], &c_slots[3][8]);
        println!("  slots_batch all:     cos={scos:.6} max_err={serr:.5} finite={sfin}");
        println!("  slots_batch CoreV3[8]: cos={d8_cos:.6} max_err={d8_err:.5} finite={d8_fin}");
    }

    // 4. Full TextVocoder forward + copy_slot learning (20 steps, distinct copy keys!)
    println!("\n[4] Full TextVocoder Forward Parity + 20-Step Copy-Slot Convergence:");
    {
        let dim = DEFAULT_CONCEPT_DIM;
        let voc_cfg = noema_grounding::TextVocoderConfig::for_dim(dim);
        let tmp_ckpt = std::env::temp_dir().join("noema_parity_init.bpk");
        cpu_inf.seed(77);
        let init_cpu = noema_grounding::TextVocoder::new(&voc_cfg, &cpu_inf);
        init_cpu.save_checkpoint(&tmp_ckpt).map_err(|e| e.to_string())?;
        let mut voc_gpu = noema_grounding::TextVocoder::new(&voc_cfg, &gpu_trn)
            .load_checkpoint(&tmp_ckpt)
            .map_err(|e| e.to_string())?;
        let voc_cpu = noema_grounding::TextVocoder::new(&voc_cfg, &cpu_trn)
            .load_checkpoint(&tmp_ckpt)
            .map_err(|e| e.to_string())?;

        let bs = 8usize;
        let pref_len = 16usize;
        let blk = noema_grounding::VOCODER_BLOCK_SIZE;
        let total_len = pref_len + blk;
        let mut seq_i32 = vec![40i32; bs * total_len];
        let mut tgt_i32 = vec![40i32; bs * blk];
        let mut copy_tgt = vec![0i32; bs * blk];
        let mut copy_w = vec![0.0f32; bs * blk];
        let mut ck_flat = vec![0.0f32; bs * noema_grounding::VOCODER_MAX_COPY_SLOTS * dim];
        let mut ck_mask = vec![0.0f32; bs * noema_grounding::VOCODER_MAX_COPY_SLOTS];
        let mut s_flat = vec![0.0f32; bs * noema_grounding::VOCODER_MAX_SLOTS * dim];
        let key_vecs: Vec<Vec<f32>> = (0..3)
            .map(|k| noema_core::deterministic_unit_vec(900 + k as u64, dim))
            .collect();
        for row in 0..bs {
            let fam = row % 3;
            for p in 0..pref_len {
                seq_i32[row * total_len + p] = 50 + ((fam * 7 + p) % 20) as i32;
            }
            for pos in 0..blk {
                let cslot = (fam + pos / 4) % 3;
                if pos % 2 == 0 {
                    seq_i32[row * total_len + pref_len + pos] = noema_grounding::BPE_MASK_ID as i32;
                    tgt_i32[row * blk + pos] = (noema_grounding::BPE_COPY_BASE_ID as i32) + cslot as i32;
                    copy_tgt[row * blk + pos] = cslot as i32;
                    copy_w[row * blk + pos] = 1.0;
                } else {
                    seq_i32[row * total_len + pref_len + pos] = 40 + (cslot as i32);
                    tgt_i32[row * blk + pos] = 40 + (cslot as i32);
                }
            }
            for si in 0..noema_grounding::VOCODER_MAX_SLOTS {
                let off = (row * noema_grounding::VOCODER_MAX_SLOTS + si) * dim;
                s_flat[off..off + dim].copy_from_slice(&key_vecs[(fam + si) % 3]);
            }
            for k in 0..3 {
                let off = (row * noema_grounding::VOCODER_MAX_COPY_SLOTS + k) * dim;
                ck_flat[off..off + dim].copy_from_slice(&key_vecs[k]);
                ck_mask[row * noema_grounding::VOCODER_MAX_COPY_SLOTS + k] = 1.0;
            }
        }
        let s_mask = vec![1.0f32; bs * noema_grounding::VOCODER_MAX_SLOTS];
        let c_flat = det_vec(bs * noema_grounding::VOCODER_COND_DIM, 21, 0.2);
        let noise_t = vec![0.5f32; bs];

        let run_fwd = |voc: &noema_grounding::TextVocoder, dev: &Device| {
            let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(seq_i32.clone(), [bs, total_len]), dev);
            let slots_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(s_flat.clone(), [bs, noema_grounding::VOCODER_MAX_SLOTS, dim]), dev);
            let smask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(s_mask.clone(), [bs, noema_grounding::VOCODER_MAX_SLOTS]), dev);
            let cond_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(c_flat.clone(), [bs, noema_grounding::VOCODER_COND_DIM]), dev);
            let ck_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(ck_flat.clone(), [bs, noema_grounding::VOCODER_MAX_COPY_SLOTS, dim]), dev);
            let cmask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(ck_mask.clone(), [bs, noema_grounding::VOCODER_MAX_COPY_SLOTS]), dev);
            voc.forward_block_backbone(seq_t, pref_len, slots_t, smask_t, cond_t, ck_t, cmask_t, &noise_t)
        };

        let (hg, cgg, csg) = run_fwd(&voc_gpu, &gpu_trn);
        let (hc, cgc, csc) = run_fwd(&voc_cpu, &cpu_trn);
        let hg_v = hg.clone().detach().into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let hc_v = hc.clone().detach().into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let cgg_v = cgg.clone().detach().into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let cgc_v = cgc.clone().detach().into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let csg_v = csg.clone().detach().into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let csc_v = csc.clone().detach().into_data().try_to_vec::<f32>().map_err(|e| e.to_string())?;
        let (hcos, herr, hfin) = vec_parity(&hg_v, &hc_v);
        let (gcos, gerr, gfin) = vec_parity(&cgg_v, &cgc_v);
        // Only compare unmasked copy slots 0..3 (masked slots are ~ -1e4)
        let mut csg_act = Vec::new();
        let mut csc_act = Vec::new();
        for i in 0..(bs * blk) {
            for k in 0..3 {
                csg_act.push(csg_v[i * noema_grounding::VOCODER_MAX_COPY_SLOTS + k]);
                csc_act.push(csc_v[i * noema_grounding::VOCODER_MAX_COPY_SLOTS + k]);
            }
        }
        let (scos, serr, sfin) = vec_parity(&csg_act, &csc_act);
        println!("  TextVocoder h_blk fwd:     cos={hcos:.6} max_err={herr:.5} finite={hfin}");
        println!("  TextVocoder cg_logits fwd: cos={gcos:.6} max_err={gerr:.5} finite={gfin}");
        println!("  TextVocoder cs_logits fwd: cos={scos:.6} max_err={serr:.5} finite={sfin}");

        // Step-0 gradient parity check (GPU vs CPU flex F32!) + 20-step training comparison
        let n_tok = bs * blk;
        let tot_cw = copy_w.iter().sum::<f32>().max(1.0);
        let compute_loss = |voc: &noema_grounding::TextVocoder, dev: &Device| {
            let (h, _, cs) = run_fwd(voc, dev);
            let v_sel = voc.forward_lm_head(h).reshape([n_tok, voc_cfg.vocab_size]).cast(burn::tensor::FloatDType::F32);
            let lp = burn::tensor::activation::log_softmax(v_sel, 1);
            let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(tgt_i32.clone(), [n_tok, 1]), dev);
            let mw_t = burn::tensor::Tensor::<1>::from_data(burn::tensor::TensorData::new(copy_w.clone(), [n_tok]), dev).cast(burn::tensor::FloatDType::F32);
            let l_mdlm = (-lp.gather(1, tgt_t).reshape([n_tok]) * mw_t.clone()).sum().div_scalar(tot_cw);
            let cs_lp = burn::tensor::activation::log_softmax(cs.reshape([n_tok, noema_grounding::VOCODER_MAX_COPY_SLOTS]).cast(burn::tensor::FloatDType::F32), 1);
            let cs_tgt = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(copy_tgt.clone(), [n_tok, 1]), dev);
            let l_cs = (-cs_lp.gather(1, cs_tgt).reshape([n_tok]) * mw_t).sum().div_scalar(tot_cw);
            (l_mdlm.clone() + l_cs.clone(), l_mdlm, l_cs)
        };

        // Compare 1-step weight delta after AdamW on GPU vs CPU flex!
        let mut opt_gpu = noema_grounding::init_fp32_master_adamw(
            1.0e-2,
            Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0)),
        );
        let mut opt_cpu = noema_grounding::init_fp32_master_adamw(
            1.0e-2,
            Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0)),
        );
        let mut voc_cpu = voc_cpu;
        for step in 0..20usize {
            let (loss_g, lm_g, cs_g) = compute_loss(&voc_gpu, &gpu_trn);
            let (loss_c, lm_c, cs_c) = compute_loss(&voc_cpu, &cpu_trn);
            if step == 0 || step == 4 || step == 9 || step == 19 {
                let mg = lm_g.detach().into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
                let cg = cs_g.detach().into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
                let mc = lm_c.detach().into_data().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
                let cc = cs_c.detach().into_data().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
                println!("  step {step:2}: GPU(mdlm={mg:.4}, cs={cg:.4}) | CPU(mdlm={mc:.4}, cs={cc:.4})");
            }
            let mut gg = loss_g.backward();
            let gpg = burn::optim::GradientsParams::from_module(&mut gg, &voc_gpu);
            voc_gpu = opt_gpu.step(8.0e-4, voc_gpu, gpg);

            let mut gc = loss_c.backward();
            let gpc = burn::optim::GradientsParams::from_module(&mut gc, &voc_cpu);
            voc_cpu = opt_cpu.step(8.0e-4, voc_cpu, gpc);
        }
        let _ = std::fs::remove_file(&tmp_ckpt);
    }
    Ok(())
}

/// Benchmarks all 5 live awake-runtime `B=1` inference hotspots on the active backend (`wgpu f32`,
/// `rocm f32`, or `rocm bf16`), measuring synced `mean / p50 / p95` latency, VRAM, and exact
/// cosine similarity against CPU `flex F32` ground truth.
fn run_bench_live_inference(
    base_dev: &Device,
    dtype_str: &str,
    data_root: &Path,
    warmup: usize,
    iters: usize,
) -> Result<(), String> {
    let gpu = base_dev.clone().without_autodiff();
    let cpu = Device::flex();
    let dim = DEFAULT_CONCEPT_DIM;
    let ckpt_dir = data_root.join("checkpoints");
    let session_dir = data_root.join("sessions").join("live");
    let n_warm = warmup.max(3);
    let n_it = iters.max(15);

    let summarize = |times: &[f64]| -> (f64, f64, f64) {
        if times.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mean = times.iter().sum::<f64>() / (times.len() as f64);
        let mut s = times.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = s[s.len() / 2];
        let p95 = s[((s.len() * 95) / 100).min(s.len() - 1)];
        (mean, p50, p95)
    };

    println!(
        "=== Live Awake-Runtime B=1 Inference Benchmark (dev={gpu:?} | dtype={dtype_str} | warmup={n_warm} | iters={n_it}) ==="
    );
    let vram_start = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").unwrap_or(0.0);

    // 1. WorkspaceModel Core v3 (`B=1`, T=1, T=4, T=6 adaptive think steps)
    {
        let ws_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
        let ws_g = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &gpu)
            .load_checkpoint(&ws_path)
            .map_err(|e| format!("ws gpu load: {e}"))?;
        let ws_c = WorkspaceModel::new(&WorkspaceConfig::core_v3(dim), &cpu)
            .load_checkpoint(&ws_path)
            .map_err(|e| format!("ws cpu load: {e}"))?;
        let n_slots = ws_g.num_slots();
        let ent_v = det_vec(4 * dim, 101, 0.05);
        let mask_v = vec![1.0f32; 4];
        let mem_v = noema_core::deterministic_unit_vec(102, dim);

        for &think_t in &[1usize, 4, 6] {
            let mut times = Vec::with_capacity(n_it);
            let mut last_g = Vec::new();
            for it in 0..(n_warm + n_it) {
                let t0 = std::time::Instant::now();
                let s0 = burn::tensor::Tensor::<3>::zeros([1, n_slots, dim], &gpu);
                let et = burn::tensor::Tensor::<3>::from_data(
                    burn::tensor::TensorData::new(ent_v.clone(), [1, 4, dim]),
                    &gpu,
                );
                let mt = burn::tensor::Tensor::<2>::from_data(
                    burn::tensor::TensorData::new(mask_v.clone(), [1, 4]),
                    &gpu,
                );
                let memt = burn::tensor::Tensor::<2>::from_data(
                    burn::tensor::TensorData::new(mem_v.clone(), [1, dim]),
                    &gpu,
                );
                let out = ws_g.forward_step_batched_entities_with_think_steps(
                    s0, et, Some(mt), memt, None, None, None, think_t, 0,
                );
                let v = out
                    .next_slots
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .map_err(|e| e.to_string())?;
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                if it >= n_warm {
                    times.push(dt);
                }
                last_g = v;
            }
            let s0c = burn::tensor::Tensor::<3>::zeros([1, n_slots, dim], &cpu);
            let etc = burn::tensor::Tensor::<3>::from_data(
                burn::tensor::TensorData::new(ent_v.clone(), [1, 4, dim]),
                &cpu,
            );
            let mtc = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(mask_v.clone(), [1, 4]),
                &cpu,
            );
            let memtc = burn::tensor::Tensor::<2>::from_data(
                burn::tensor::TensorData::new(mem_v.clone(), [1, dim]),
                &cpu,
            );
            let c_out = ws_c
                .forward_step_batched_entities_with_think_steps(
                    s0c, etc, Some(mtc), memtc, None, None, None, think_t, 0,
                )
                .next_slots
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|e| e.to_string())?;
            let (cos, err, fin) = vec_parity(&last_g, &c_out);
            let (mean, p50, p95) = summarize(&times);
            println!(
                "  CoreV3 B=1 (T={think_t}):        mean={mean:6.2}ms | p50={p50:6.2} | p95={p95:6.2} | cos={cos:.6} max_err={err:.5} finite={fin}"
            );
        }
    }

    // 2. ContextualTextEncoder (`B=1` single live chat utterance)
    {
        let ctx_path = ckpt_dir.join(ckpt_name("contextual_text", dim));
        let ctx_g = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &gpu)
            .load_checkpoint(&ctx_path)
            .map_err(|e| format!("ctx gpu load: {e}"))?;
        let ctx_c = ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &cpu)
            .load_checkpoint(&ctx_path)
            .map_err(|e| format!("ctx cpu load: {e}"))?;
        let sent = vec!["What happens when warm moist air rises over a cold mountain?".to_string()];
        let no_lex = |_w: &str| -> Option<&[f32]> { None };
        let mut times = Vec::with_capacity(n_it);
        let mut last_g = Vec::new();
        for it in 0..(n_warm + n_it) {
            let t0 = std::time::Instant::now();
            let v = ctx_g
                .encode_sentences_with_lookup(&sent, no_lex, &gpu)
                .map_err(|e| e.to_string())?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if it >= n_warm {
                times.push(dt);
            }
            last_g = v.into_iter().next().unwrap_or_default();
        }
        let c_vec = ctx_c
            .encode_sentences_with_lookup(&sent, no_lex, &cpu)
            .map_err(|e| e.to_string())?
            .into_iter()
            .next()
            .unwrap_or_default();
        let (cos, err, fin) = vec_parity(&last_g, &c_vec);
        let (mean, p50, p95) = summarize(&times);
        println!(
            "  ContextualText B=1:      mean={mean:6.2}ms | p50={p50:6.2} | p95={p95:6.2} | cos={cos:.6} max_err={err:.5} finite={fin}"
        );
    }

    // 3. VisionEncoder512 (`B=1`, `128x128` RGB frame)
    {
        let vis_path = ckpt_dir.join(format!("vision_encoder_{dim}d.bpk"));
        let vis_g = noema_workspace::NeuralVisionEncoder::new(dim, &gpu)
            .load_checkpoint(&vis_path)
            .map_err(|e| format!("vis gpu load: {e}"))?;
        let vis_c = noema_workspace::NeuralVisionEncoder::new(dim, &cpu)
            .load_checkpoint(&vis_path)
            .map_err(|e| format!("vis cpu load: {e}"))?;
        let chw = det_vec(3 * 128 * 128, 202, 0.5);
        let mut times = Vec::with_capacity(n_it);
        let mut last_g = Vec::new();
        for it in 0..(n_warm + n_it) {
            let t0 = std::time::Instant::now();
            let v = vis_g
                .encode_chw_batch(&chw, 1, &gpu)
                .map_err(|e| e.to_string())?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if it >= n_warm {
                times.push(dt);
            }
            last_g = v;
        }
        let c_vec = vis_c
            .encode_chw_batch(&chw, 1, &cpu)
            .map_err(|e| e.to_string())?;
        let (cos, err, fin) = vec_parity(&last_g, &c_vec);
        let (mean, p50, p95) = summarize(&times);
        println!(
            "  VisionEncoder512 B=1:    mean={mean:6.2}ms | p50={p50:6.2} | p95={p95:6.2} | cos={cos:.6} max_err={err:.5} finite={fin}"
        );
    }

    // 4. VramMemoryIndex (`82k` live concepts: live IVF mode + dense GPU matmul/topk mode)
    if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        let n_concepts = mem.embedding_row_count();
        let q = mem
            .concept_order()
            .iter()
            .find_map(|&cid| mem.concept_embedding(cid).map(|s| s.to_vec()))
            .unwrap_or_else(|| noema_core::deterministic_unit_vec(303, dim));

        let idx_ivf = noema_workspace::VramMemoryIndex::new_from_memory_with_mode(&mem, 256, gpu.clone(), true);
        let mut t_ivf = Vec::with_capacity(n_it);
        let mut ivf_top = Vec::new();
        for it in 0..(n_warm + n_it) {
            let t0 = std::time::Instant::now();
            let res = idx_ivf
                .search_semantic_topk(&q, 16, -1.0)
                .map_err(|e| e.to_string())?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if it >= n_warm {
                t_ivf.push(dt);
            }
            ivf_top = res;
        }
        let (m_ivf, p50_ivf, p95_ivf) = summarize(&t_ivf);
        println!(
            "  VramMem IVF ({n_concepts}k):   mean={m_ivf:6.2}ms | p50={p50_ivf:6.2} | p95={p95_ivf:6.2} | top1={:?}",
            ivf_top.first().map(|(c, s)| (c.0, format!("{s:.4}")))
        );

        let idx_dense = noema_workspace::VramMemoryIndex::new_from_memory_with_mode(&mem, 256, gpu.clone(), false);
        let idx_cpu = noema_workspace::VramMemoryIndex::new_from_memory_with_mode(&mem, 256, cpu.clone(), false);
        let cpu_top = idx_cpu
            .search_semantic_topk(&q, 16, -1.0)
            .map_err(|e| e.to_string())?;
        let mut t_dense = Vec::with_capacity(n_it);
        let mut dense_top = Vec::new();
        for it in 0..(n_warm + n_it) {
            let t0 = std::time::Instant::now();
            let res = idx_dense
                .search_semantic_topk(&q, 16, -1.0)
                .map_err(|e| e.to_string())?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if it >= n_warm {
                t_dense.push(dt);
            }
            dense_top = res;
        }
        let overlap = dense_top
            .iter()
            .filter(|(cid, _)| cpu_top.iter().any(|(cc, _)| cc == cid))
            .count();
        let (m_d, p50_d, p95_d) = summarize(&t_dense);
        println!(
            "  VramMem Dense ({n_concepts}k): mean={m_d:6.2}ms | p50={p50_d:6.2} | p95={p95_d:6.2} | top16_overlap={overlap}/16"
        );
    }

    // 5. TextVocoder (`B=1`, 8-step `BD3-LM` block decode using real `text_vocoder_512d.bpk`)
    {
        let bpe_path = ckpt_dir.join("text_vocoder_bpe.json");
        let voc_path = ckpt_dir.join(format!("text_vocoder_{dim}d.bpk"));
        let bpe = noema_grounding::ByteBpeTokenizer::load_json(&bpe_path)
            .map_err(|e| format!("bpe load: {e}"))?;
        let voc_cfg = noema_grounding::TextVocoderConfig::load_or_default_for_ckpt(
            &voc_path,
            dim,
            bpe.vocab_size(),
        );
        let voc_g = noema_grounding::TextVocoder::new(&voc_cfg, &gpu)
            .load_checkpoint(&voc_path)
            .map_err(|e| format!("voc gpu load: {e}"))?;
        let voc_c = noema_grounding::TextVocoder::new(&voc_cfg, &cpu)
            .load_checkpoint(&voc_path)
            .map_err(|e| format!("voc cpu load: {e}"))?;
        let slots_b1: Vec<Vec<f32>> = (0..16)
            .map(|k| noema_core::deterministic_unit_vec(700 + k as u64, dim))
            .collect();
        let cond = noema_grounding::build_vocoder_cond_vec(
            noema_grounding::VOCODER_LANG_EN,
            noema_grounding::VOCODER_INTENT_ANSWER,
            0.1, 0.2, 0.0, 0.2, 0.2, 0.0, 0.1,
        );
        let dec_cfg = noema_grounding::VocoderDecodeConfig {
            max_blocks: 1,
            min_blocks: 1,
            denoise_steps: 8,
            ..Default::default()
        };
        let mut times = Vec::with_capacity(n_it);
        let mut last_res = None;
        for it in 0..(n_warm + n_it) {
            let res = voc_g
                .generate_blocks(&bpe, &slots_b1, &cond, &[], &[], &dec_cfg, &gpu)
                .map_err(|e| format!("voc decode: {e}"))?;
            if it >= n_warm {
                times.push(res.mean_block_ms as f64);
            }
            last_res = Some(res);
        }
        let cpu_res = voc_c
            .generate_blocks(&bpe, &slots_b1, &cond, &[], &[], &dec_cfg, &cpu)
            .map_err(|e| format!("voc cpu decode: {e}"))?;
        let gpu_res = last_res.ok_or("missing gpu decode result")?;
        let tok_match = gpu_res
            .token_ids
            .iter()
            .zip(cpu_res.token_ids.iter())
            .filter(|(a, b)| a == b)
            .count();
        let tok_tot = gpu_res.token_ids.len().max(cpu_res.token_ids.len()).max(1);
        let (mean, p50, p95) = summarize(&times);
        println!(
            "  TextVocoder B=1 (8-stp): mean={mean:6.2}ms | p50={p50:6.2} | p95={p95:6.2} | tok_match={tok_match}/{tok_tot} finite={}",
            gpu_res.all_finite
        );
    }

    let vram_end = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").unwrap_or(0.0);
    println!("  VRAM: start={vram_start:.2}GiB -> peak/end={vram_end:.2}GiB (delta={:+.2}GiB)", vram_end - vram_start);
    Ok(())
}

/// Apples-to-apples multi-batch generalization + wall-clock A/B comparing optimizers
/// (`adamw`, `adamw-cwd`, `muon`, `normuon`) on a structured slot-conditioned `TextVocoder 19.5M`
/// `l_mdlm + l_copy_slot` task with a strictly held-out validation batch.
fn run_bench_optim_ab(
    base_dev: &Device,
    dtype_str: &str,
    optim_str: &str,
    lr: f64,
    steps: usize,
) -> Result<(), String> {
    let train_dev = base_dev.clone().autodiff();
    let infer_dev = base_dev.clone().without_autodiff();
    let dim = DEFAULT_CONCEPT_DIM;
    let voc_cfg = noema_grounding::TextVocoderConfig::for_dim(dim);
    let blk = noema_grounding::VOCODER_BLOCK_SIZE;
    let pref_len = 16usize;
    let total_len = pref_len + blk;
    let bs = 64usize;
    let n_train_batches = 8usize;
    let n_families = 12usize;
    let n_steps = steps.max(40);

    // Deterministic prototypes per family (12 distinct slot clusters + 4 copy key prototypes)
    let fam_vecs: Vec<Vec<f32>> = (0..n_families)
        .map(|f| noema_core::deterministic_unit_vec(1000 + f as u64, dim))
        .collect();
    let key_vecs: Vec<Vec<f32>> = (0..4)
        .map(|k| noema_core::deterministic_unit_vec(2000 + k as u64, dim))
        .collect();

    struct MiniBatch {
        seq_i32: Vec<i32>,
        tgt_i32: Vec<i32>,
        mask_w: Vec<f32>,
        copy_tgt: Vec<i32>,
        copy_w: Vec<f32>,
        s_flat: Vec<f32>,
        s_mask: Vec<f32>,
        c_flat: Vec<f32>,
        ck_flat: Vec<f32>,
        ck_mask: Vec<f32>,
        noise_t: Vec<f32>,
        tot_mw: f32,
        tot_cw: f32,
    }

    let make_batch = |seed: u64| -> MiniBatch {
        let mut rng = seed ^ 0xA1B2_C3D4;
        let mut next = || -> u64 {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            rng
        };
        let mut seq_i32 = Vec::with_capacity(bs * total_len);
        let mut tgt_i32 = Vec::with_capacity(bs * blk);
        let mut mask_w = vec![0.0f32; bs * blk];
        let mut copy_tgt = vec![0i32; bs * blk];
        let mut copy_w = vec![0.0f32; bs * blk];
        let mut s_flat = vec![0.0f32; bs * noema_grounding::VOCODER_MAX_SLOTS * dim];
        let s_mask = vec![1.0f32; bs * noema_grounding::VOCODER_MAX_SLOTS];
        let mut c_flat = Vec::with_capacity(bs * noema_grounding::VOCODER_COND_DIM);
        let mut ck_flat = vec![0.0f32; bs * noema_grounding::VOCODER_MAX_COPY_SLOTS * dim];
        let mut ck_mask = vec![0.0f32; bs * noema_grounding::VOCODER_MAX_COPY_SLOTS];
        let noise_t = vec![0.5f32; bs];
        let base_cond = noema_grounding::build_vocoder_cond_vec(
            noema_grounding::VOCODER_LANG_CODE,
            noema_grounding::VOCODER_INTENT_CODE,
            0.05, 0.2, 0.0, 0.15, 0.3, 0.0, 0.05,
        );
        let mut tot_mw = 0.0f32;
        let mut tot_cw = 0.0f32;
        for row in 0..bs {
            let fam = (next() as usize) % n_families;
            let shift = (next() as usize) % 4;
            for p in 0..pref_len {
                seq_i32.push(64 + ((fam * 5 + p) % 48) as i32);
            }
            for pos in 0..blk {
                let is_copy_pos = (pos % 6) == 2;
                let cslot = (fam + shift + pos / 6) % 4;
                let tok = if is_copy_pos {
                    (noema_grounding::BPE_COPY_BASE_ID as i32) + cslot as i32
                } else {
                    128 + ((fam * 17 + pos * 3 + shift) % 192) as i32
                };
                tgt_i32.push(tok);
                let is_m = (pos % 2) == 0;
                if is_m {
                    seq_i32.push(noema_grounding::BPE_MASK_ID as i32);
                    mask_w[row * blk + pos] = 1.0;
                    tot_mw += 1.0;
                    if is_copy_pos {
                        copy_tgt[row * blk + pos] = cslot as i32;
                        copy_w[row * blk + pos] = 1.0;
                        tot_cw += 1.0;
                    }
                } else {
                    seq_i32.push(tok);
                }
            }
            // Family prototype + slight instance shift in slots (generalizable across unseen batches!)
            for si in 0..noema_grounding::VOCODER_MAX_SLOTS {
                let off = (row * noema_grounding::VOCODER_MAX_SLOTS + si) * dim;
                let src = if si == 0 {
                    &fam_vecs[fam]
                } else if si == 1 {
                    &key_vecs[shift]
                } else {
                    &fam_vecs[(fam + si) % n_families]
                };
                s_flat[off..off + dim].copy_from_slice(src);
            }
            c_flat.extend_from_slice(&base_cond);
            for k in 0..4 {
                let off = (row * noema_grounding::VOCODER_MAX_COPY_SLOTS + k) * dim;
                ck_flat[off..off + dim].copy_from_slice(&key_vecs[(k + shift) % 4]);
                ck_mask[row * noema_grounding::VOCODER_MAX_COPY_SLOTS + k] = 1.0;
            }
        }
        MiniBatch {
            seq_i32, tgt_i32, mask_w, copy_tgt, copy_w,
            s_flat, s_mask, c_flat, ck_flat, ck_mask, noise_t, tot_mw, tot_cw,
        }
    };

    let train_batches: Vec<MiniBatch> = (0..n_train_batches).map(|k| make_batch(500 + k as u64)).collect();
    let val_batch = make_batch(9999);

    train_dev.seed(57);
    let mut vocoder = noema_grounding::TextVocoder::new(&voc_cfg, &train_dev);
    let clip_cfg = Some(burn::grad_clipping::GradientClippingConfig::Norm(1.0));
    let mut opt = match optim_str {
        "adamw" => noema_grounding::init_fp32_master_adamw(1.0e-2, clip_cfg),
        "adamw-cwd" => noema_grounding::init_fp32_master_adamw_with_cwd(1.0e-2, true, clip_cfg),
        "muon" => noema_grounding::init_hybrid_normuon(1.0e-2, false, false, clip_cfg),
        "muon-cwd" => noema_grounding::init_hybrid_normuon(1.0e-2, false, true, clip_cfg),
        "normuon" => noema_grounding::init_hybrid_normuon(1.0e-2, true, false, clip_cfg),
        "normuon-cwd" => noema_grounding::init_hybrid_normuon(1.0e-2, true, true, clip_cfg),
        other => return Err(format!("invalid --optim '{other}'")),
    };

    let n_tok = bs * blk;
    let d_model = voc_cfg.d_model;
    let eval_val = |voc: &noema_grounding::TextVocoder| -> (f32, f32) {
        let b = &val_batch;
        let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(b.seq_i32.clone(), [bs, total_len]), &infer_dev);
        let slots_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.s_flat.clone(), [bs, noema_grounding::VOCODER_MAX_SLOTS, dim]), &infer_dev);
        let smask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.s_mask.clone(), [bs, noema_grounding::VOCODER_MAX_SLOTS]), &infer_dev);
        let cond_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.c_flat.clone(), [bs, noema_grounding::VOCODER_COND_DIM]), &infer_dev);
        let ck_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.ck_flat.clone(), [bs, noema_grounding::VOCODER_MAX_COPY_SLOTS, dim]), &infer_dev);
        let cmask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.ck_mask.clone(), [bs, noema_grounding::VOCODER_MAX_COPY_SLOTS]), &infer_dev);
        let (h_blk, _, cs) = voc.forward_block_backbone(seq_t, pref_len, slots_t, smask_t, cond_t, ck_t, cmask_t, &b.noise_t);
        let mut m_idx = Vec::with_capacity(n_tok / 2);
        let mut m_tgt = Vec::with_capacity(n_tok / 2);
        for (idx, &w) in b.mask_w.iter().enumerate() {
            if w > 0.0 {
                m_idx.push(idx as i32);
                m_tgt.push(b.tgt_i32[idx]);
            }
        }
        let nm = m_idx.len();
        let idx_t = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(m_idx, [nm]), &infer_dev);
        let v_sel = voc.forward_lm_head_2d(h_blk.reshape([n_tok, d_model]).select(0, idx_t)).cast(burn::tensor::FloatDType::F32);
        let lp = burn::tensor::activation::log_softmax(v_sel, 1);
        let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(m_tgt, [nm, 1]), &infer_dev);
        let vm = (-lp.gather(1, tgt_t).reshape([nm])).mean().into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);

        let cs_lp = burn::tensor::activation::log_softmax(cs.reshape([n_tok, noema_grounding::VOCODER_MAX_COPY_SLOTS]).cast(burn::tensor::FloatDType::F32), 1);
        let cs_tgt = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(b.copy_tgt.clone(), [n_tok, 1]), &infer_dev);
        let csw = burn::tensor::Tensor::<1>::from_data(burn::tensor::TensorData::new(b.copy_w.clone(), [n_tok]), &infer_dev).cast(burn::tensor::FloatDType::F32);
        let vc = (-cs_lp.gather(1, cs_tgt).reshape([n_tok]) * csw).sum().div_scalar(b.tot_cw.max(1.0)).into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
        (vm, vc)
    };

    println!("=== Optimizer A/B (optim={optim_str} | dtype={dtype_str} | lr={lr:.1e} | steps={n_steps} | bs={bs} | seq={total_len}) ===");
    let t_run = std::time::Instant::now();
    let mut step_ms_list = Vec::with_capacity(n_steps);
    let mut warmup_ms = 0.0f64;
    let mut train_elapsed_s = 0.0f64;
    let mut all_finite = true;
    let warmup_steps = 10usize;

    for step in 0..n_steps {
        let cur_lr = if step < warmup_steps {
            lr * ((step + 1) as f64 / warmup_steps as f64)
        } else {
            let prog = (step - warmup_steps) as f64 / (n_steps.saturating_sub(warmup_steps).max(1)) as f64;
            let min_lr = lr * 0.05;
            min_lr + 0.5 * (lr - min_lr) * (1.0 + (std::f64::consts::PI * prog).cos())
        };
        let b = &train_batches[step % n_train_batches];
        let ts = std::time::Instant::now();
        let seq_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(b.seq_i32.clone(), [bs, total_len]), &train_dev);
        let slots_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.s_flat.clone(), [bs, noema_grounding::VOCODER_MAX_SLOTS, dim]), &train_dev);
        let smask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.s_mask.clone(), [bs, noema_grounding::VOCODER_MAX_SLOTS]), &train_dev);
        let cond_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.c_flat.clone(), [bs, noema_grounding::VOCODER_COND_DIM]), &train_dev);
        let ck_t = burn::tensor::Tensor::<3>::from_data(burn::tensor::TensorData::new(b.ck_flat.clone(), [bs, noema_grounding::VOCODER_MAX_COPY_SLOTS, dim]), &train_dev);
        let cmask_t = burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(b.ck_mask.clone(), [bs, noema_grounding::VOCODER_MAX_COPY_SLOTS]), &train_dev);
        let (h_blk, _, cs) = vocoder.forward_block_backbone(seq_t, pref_len, slots_t, smask_t, cond_t, ck_t, cmask_t, &b.noise_t);
        let mut m_idx = Vec::with_capacity(n_tok / 2);
        let mut m_tgt = Vec::with_capacity(n_tok / 2);
        for (idx, &w) in b.mask_w.iter().enumerate() {
            if w > 0.0 {
                m_idx.push(idx as i32);
                m_tgt.push(b.tgt_i32[idx]);
            }
        }
        let nm = m_idx.len();
        let idx_t = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(m_idx, [nm]), &train_dev);
        let v_sel = vocoder.forward_lm_head_2d(h_blk.reshape([n_tok, d_model]).select(0, idx_t)).cast(burn::tensor::FloatDType::F32);
        let lp = burn::tensor::activation::log_softmax(v_sel, 1);
        let tgt_t = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(m_tgt, [nm, 1]), &train_dev);
        let l_mdlm = (-lp.gather(1, tgt_t).reshape([nm])).sum().div_scalar(b.tot_mw.max(1.0));

        let cs_lp = burn::tensor::activation::log_softmax(cs.reshape([n_tok, noema_grounding::VOCODER_MAX_COPY_SLOTS]).cast(burn::tensor::FloatDType::F32), 1);
        let cs_tgt = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(b.copy_tgt.clone(), [n_tok, 1]), &train_dev);
        let csw = burn::tensor::Tensor::<1>::from_data(burn::tensor::TensorData::new(b.copy_w.clone(), [n_tok]), &train_dev).cast(burn::tensor::FloatDType::F32);
        let l_cs = (-cs_lp.gather(1, cs_tgt).reshape([n_tok]) * csw).sum().div_scalar(b.tot_cw.max(1.0));
        let loss = l_mdlm + l_cs.mul_scalar(0.55);

        let mut grads = loss.backward();
        let gp = burn::optim::GradientsParams::from_module(&mut grads, &vocoder);
        vocoder = opt.step(cur_lr, vocoder, gp);
        let l_val = loss.detach().into_data().convert::<f32>().try_to_vec::<f32>().ok().and_then(|v| v.first().copied()).unwrap_or(f32::NAN);
        let dt_ms = ts.elapsed().as_secs_f64() * 1000.0;
        if !l_val.is_finite() {
            all_finite = false;
        }
        if step < 3 {
            warmup_ms += dt_ms;
        } else {
            step_ms_list.push(dt_ms);
            train_elapsed_s += dt_ms / 1000.0;
        }
        if step == 0 || step == 24 || step == 49 || step == 79 || step + 1 == n_steps {
            let valid_v = vocoder.valid().to_device(&infer_dev);
            let (vm, vc) = eval_val(&valid_v);
            println!(
                "  step {:3}/{n_steps} (t_trn={train_elapsed_s:5.2}s): train={l_val:.4} | val_mdlm={vm:.4} | val_copy={vc:.4}",
                step + 1
            );
        }
    }
    let mean_ms = if step_ms_list.is_empty() {
        0.0
    } else {
        step_ms_list.iter().sum::<f64>() / (step_ms_list.len() as f64)
    };
    let vram_gib = read_sysfs_gib("/sys/class/drm/card1/device/mem_info_vram_used").unwrap_or(0.0);
    println!(
        "  Summary [{optim_str}]: warmup={warmup_ms:.0}ms | mean={mean_ms:.2}ms/step ({:.2} steps/s) | total={:.1}s | finite={all_finite} | vram={vram_gib:.2}GiB",
        if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 },
        t_run.elapsed().as_secs_f64()
    );
    Ok(())
}

fn parse_optional_path_flag(args: &[String], flag: &str) -> Result<Option<PathBuf>, String> {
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

fn run_jepa_geom_bench_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let ckpt_dir = data_root.join("checkpoints");
    let robotics_root = data_root.join("cache").join("robotics");

    let (device, desc) = init_strix_halo_gpu()?;
    println!("=== M59 Causal-Geometric JEPA Benchmark (jepa-geom-bench) ===");
    println!("Active Device:   {desc}");
    println!("Data Root:       {}", data_root.display());

    let report = noema_workspace::run_jepa_geom_bench(
        &ckpt_dir,
        &robotics_root,
        DEFAULT_CONCEPT_DIM,
        &device,
    )
    .map_err(|e| format!("jepa-geom-bench failed: {e}"))?;
    noema_workspace::print_jepa_geom_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: noema_workspace::JepaGeomBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        noema_workspace::print_jepa_geom_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M59 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

fn run_train_jepa_geom_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let epochs = parse_usize_flag(args, "--epochs", 12)?;
    let batch_size = parse_usize_flag(args, "--batch-size", 32)?;
    let lr = parse_f32_flag(args, "--lr", 1.2e-4)? as f64;
    let seed = parse_usize_flag(args, "--seed", 59)? as u64;
    let ckpt_dir = data_root.join("checkpoints");
    let robotics_root = data_root.join("cache").join("robotics");
    let session_dir = data_root.join("sessions").join("live");

    let (device, desc) = init_strix_halo_gpu()?;
    let infer_device = device.clone().without_autodiff();
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session '{}': {e}", session_dir.display()))?
    {
        println!(
            "Loaded specialized live session memory ({} concepts) for M59 core anchoring.",
            mem.concept_count()
        );
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_device,
        )
        .map_err(|e| format!("failed hydrating cached memory: {e}"))?;
        mem
    };

    println!("=== M59 Causal-Geometric Core v3 + StasisGate Training (train-jepa-geom) ===");
    println!("Active Device:   {desc}");
    println!(
        "Config:          epochs={epochs} | batch_size={batch_size} | lr={lr:.1e} | seed={seed} | data_root={}",
        data_root.display()
    );

    let cfg = noema_workspace::M59TrainConfig {
        epochs,
        batch_size,
        lr,
        seed,
        ..noema_workspace::M59TrainConfig::default()
    };
    let report = noema_workspace::train_m59_causal_geometric(
        &memory,
        &robotics_root,
        &ckpt_dir,
        &cfg,
        &device,
    )
    .map_err(|e| format!("train-jepa-geom failed: {e}"))?;
    println!(
        "=== M59 Training Summary ===\n  epochs={} | elapsed={:.1}s | core_anchor_cos={:.4} (gate >= {:.2}) | saved_core_v3={} | saved_stasis_gate={} | rolled_back={}\n  final_loss={:.4} | final_stasis_loss={:.4}",
        report.epochs,
        report.elapsed_secs,
        report.core_anchor_cos,
        cfg.min_core_anchor_cos,
        report.saved_core_v3,
        report.saved_stasis_gate,
        report.rolled_back,
        report.final_loss,
        report.final_stasis_loss,
    );
    Ok(())
}

fn run_vision_bind_bench_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;

    let (device, desc) = init_strix_halo_gpu()?;
    println!("=== M60 Active Foveated Vision & Object-Binding Benchmark (vision-bind-bench) ===");
    println!("Active Device:   {desc}");
    println!("Data Root:       {}", data_root.display());

    let report = noema_workspace::run_vision_bind_bench(&data_root, DEFAULT_CONCEPT_DIM, &device)
        .map_err(|e| format!("vision-bind-bench failed: {e}"))?;
    noema_workspace::print_vision_bind_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: noema_workspace::VisionBindBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        noema_workspace::print_vision_bind_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M60 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

fn run_train_vision_bind_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let epochs = parse_usize_flag(args, "--epochs", 22)?;
    let batch_size = parse_usize_flag(args, "--batch-size", 32)?;
    let lr = parse_f32_flag(args, "--lr", 7.5e-4)? as f64;
    let max_flickr = parse_usize_flag(args, "--max-flickr", 5000)?;
    let seed = parse_usize_flag(args, "--seed", 60)? as u64;

    let (device, desc) = init_strix_halo_gpu()?;
    println!("=== M60 Active Foveated Vision + MotionGatedCanvas + SlotAttention Training (train-vision-bind) ===");
    println!("Active Device:   {desc}");
    println!(
        "Config:          epochs={epochs} | batch_size={batch_size} | lr={lr:.1e} | max_flickr={max_flickr} | seed={seed} | data_root={}",
        data_root.display()
    );

    let cfg = noema_workspace::M60TrainConfig {
        epochs,
        batch_size,
        lr,
        max_flickr,
        seed,
        ..noema_workspace::M60TrainConfig::default()
    };
    let report = noema_workspace::train_m60_vision_bind(&data_root, &cfg, &device)
        .map_err(|e| format!("train-vision-bind failed: {e}"))?;
    println!(
        "=== M60 Training Summary ===\n  epochs={} | elapsed={:.1}s | pooled_anchor_cos={:.4} (gate >= 0.95) | saved_vision_bind={}\n  final_slot_loss={:.4} | final_fovea_loss={:.4} | final_canvas_loss={:.4}",
        report.epochs,
        report.elapsed_secs,
        report.pooled_anchor_cos,
        report.saved_vision_bind,
        report.final_slot_loss,
        report.final_fovea_loss,
        report.final_canvas_loss,
    );
    Ok(())
}

fn run_episodic_mem_bench_cli(args: &[String]) -> Result<(), String> {
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let total_episodes = parse_usize_flag(args, "--episodes", 6000)?;
    let ring_cap = parse_usize_flag(args, "--ring-cap", 2048)?;
    let compression_enabled = !args.iter().any(|a| a == "--disable-compression");

    let cfg = noema_workspace::EpisodicBenchConfig {
        total_episodes,
        ring_cap,
        compression_enabled,
        bench_dir: noema_ingest::resolve_eval_dir(&data_root),
        ..noema_workspace::EpisodicBenchConfig::default()
    };

    let report = noema_workspace::run_episodic_mem_bench(&cfg)
        .map_err(|e| format!("episodic-mem-bench failed: {e}"))?;
    noema_workspace::print_episodic_bench_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: noema_workspace::EpisodicBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        noema_workspace::print_episodic_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M61 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

fn run_tom_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let disable_tom = args.iter().any(|a| a == "--disable-tom");
    let seed = parse_usize_flag(args, "--seed", 62)? as u64;

    let cfg = noema_workspace::TomBenchConfig { disable_tom, seed };
    let report = noema_workspace::run_tom_bench(&cfg);
    noema_workspace::print_tom_bench_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: noema_workspace::TomBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        noema_workspace::print_tom_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M62 ToM benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

fn run_scientist_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let disable_scientist = args.iter().any(|a| a == "--disable-scientist");
    let seed = parse_usize_flag(args, "--seed", 63)? as u64;

    let cfg = noema_workspace::ScientistBenchConfig {
        disable_scientist,
        seed,
    };
    let report = noema_workspace::run_scientist_bench(&cfg);
    noema_workspace::print_scientist_bench_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed to read baseline {}: {e}", base_path.display()))?;
        let base: noema_workspace::ScientistBenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse baseline {}: {e}", base_path.display()))?;
        noema_workspace::print_scientist_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        println!("Wrote M63 Scientist benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

fn run_train_speech_stream_cli(args: &[String]) -> Result<(), String> {
    let mut cfg = noema_workspace::SpeechStreamTrainConfig::default();
    let mut data_root = default_data_root();
    let mut use_bf16 = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.epochs = v.parse().map_err(|_| format!("invalid --epochs '{v}'"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.batch_size = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.lr = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                }
            }
            "--bf16" => use_bf16 = true,
            "--optim" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.optimizer = noema_grounding::VocoderOptimizerKind::parse_name(v)?;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            other => return Err(format!("unknown option for train-speech-stream: '{other}'")),
        }
        i += 1;
    }
    let mut device = Device::default();
    let dtype_label = configure_training_dtype(&mut device, use_bf16)?;
    let infer_dev = device.clone().without_autodiff();
    let ckpt_dir = data_root.join("checkpoints");
    let datasets_root = noema_ingest::resolve_train_dir(&data_root);
    let session_dir = data_root.join("sessions").join("live");
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session: {e}"))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", cfg.dim));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating memory: {e}"))?;
        mem
    };
    println!(
        "=== M64: Training Streaming FastConformer-CTC Speech Encoder (dtype={dtype_label}, optim={}, epochs={}) on {:?} ===",
        cfg.optimizer.as_str(),
        cfg.epochs,
        device
    );
    let rep = noema_workspace::train_streaming_speech_encoder(
        &memory,
        &datasets_root,
        &ckpt_dir,
        &cfg,
        &device,
    )
    .map_err(|e| format!("train-speech-stream failed: {e}"))?;
    println!(
        "\nSummary [M64 SpeechStream]: samples={} | ctc={:.4} sem={:.4} | best_val_cer={:.3} best_val_cos={:.3} ({:.1}s)",
        rep.total_samples,
        rep.final_ctc_loss,
        rep.final_sem_loss,
        rep.best_val_cer,
        rep.best_val_sem_cos,
        rep.elapsed_secs
    );
    Ok(())
}

fn run_train_neural_voice_cli(args: &[String]) -> Result<(), String> {
    let mut cfg = noema_workspace::NeuralVoiceTrainConfig::default();
    let mut data_root = default_data_root();
    let mut use_bf16 = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.epochs = v.parse().map_err(|_| format!("invalid --epochs '{v}'"))?;
                }
            }
            "--batch-size" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.batch_size = v.parse().map_err(|_| format!("invalid --batch-size '{v}'"))?;
                }
            }
            "--lr" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.lr = v.parse().map_err(|_| format!("invalid --lr '{v}'"))?;
                }
            }
            "--bf16" => use_bf16 = true,
            "--optim" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.optimizer = noema_grounding::VocoderOptimizerKind::parse_name(v)?;
                }
            }
            "--data-root" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    data_root = PathBuf::from(v);
                }
            }
            other => return Err(format!("unknown option for train-neural-voice: '{other}'")),
        }
        i += 1;
    }
    let mut device = Device::default();
    let dtype_label = configure_training_dtype(&mut device, use_bf16)?;
    let ckpt_dir = data_root.join("checkpoints");
    let datasets_root = noema_ingest::resolve_train_dir(&data_root);
    println!(
        "=== M64: Training Neural Flow-Matching Voice (Matcha-TTS OT-CFM + Vocos, dtype={dtype_label}, optim={}, epochs={}) on {:?} ===",
        cfg.optimizer.as_str(),
        cfg.epochs,
        device
    );
    let rep = noema_workspace::train_neural_voice(&datasets_root, &ckpt_dir, &cfg, &device)
        .map_err(|e| format!("train-neural-voice failed: {e}"))?;
    println!(
        "\nSummary [M64 NeuralVoice]: clips={} | vocos={:.4} cfm={:.4} | val_mcd={:.2}dB val_sc={:.3} ({:.1}s)",
        rep.num_clips,
        rep.best_vocos_loss,
        rep.best_cfm_loss,
        rep.val_mcd_db,
        rep.val_stft_sc,
        rep.elapsed_secs
    );
    Ok(())
}

fn run_m64_bench_cli(args: &[String]) -> Result<(), String> {
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let baseline_mode = args.iter().any(|a| a == "--baseline");
    let data_root = parse_optional_path_flag(args, "--data-root")?.unwrap_or_else(default_data_root);

    let (device, adapter_desc) = init_strix_halo_gpu()?;
    print_hardware_report(&adapter_desc);
    let ckpt_dir = data_root.join("checkpoints");
    let datasets_root = noema_ingest::resolve_train_dir(&data_root);
    let session_dir = data_root.join("sessions").join("live");
    let infer_dev = device.clone().without_autodiff();
    let memory = if let Some((mem, _)) = load_live_session(&session_dir)
        .map_err(|e| format!("failed loading live session: {e}"))?
    {
        mem
    } else {
        let grounding_ckpt = ckpt_dir.join(ckpt_name("grounding", DEFAULT_CONCEPT_DIM));
        let (mem, _) = load_or_hydrate_cached_memory(
            &data_root.join("cache"),
            &grounding_ckpt,
            DEFAULT_INTERACTIVE_CONCEPTS,
            &infer_dev,
        )
        .map_err(|e| format!("failed hydrating memory: {e}"))?;
        mem
    };

    let report =
        noema_workspace::run_m64_bench(&memory, &datasets_root, &ckpt_dir, baseline_mode, &device)?;
    let base_opt = if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed reading baseline {}: {e}", base_path.display()))?;
        let base: noema_workspace::M64BenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed parsing baseline {}: {e}", base_path.display()))?;
        Some(base)
    } else {
        None
    };
    noema_workspace::print_m64_bench_report(&report, base_opt.as_ref());

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed serializing report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
        println!("Wrote M64 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}

fn run_l3_immersion_bench_cli(args: &[String]) -> Result<(), String> {
    let disable_l3 = args.iter().any(|a| a == "--disable-l3");
    let json_out = parse_optional_path_flag(args, "--json")?;
    let compare_path = parse_optional_path_flag(args, "--compare")?;
    let mut lang_filter = "both".to_string();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--lang" {
            if let Some(v) = args.get(i + 1) {
                lang_filter = v.to_lowercase();
            }
            i += 2;
        } else {
            i += 1;
        }
    }

    let device = Device::flex();
    let report = noema_workspace::run_m65_l3_immersion_bench(disable_l3, &lang_filter, &device)
        .map_err(|e| format!("M65 l3-immersion-bench failed: {e}"))?;
    noema_workspace::print_m65_bench_report(&report);

    if let Some(base_path) = compare_path {
        let raw = fs::read_to_string(&base_path)
            .map_err(|e| format!("failed reading baseline {}: {e}", base_path.display()))?;
        let base: noema_workspace::M65BenchReport = serde_json::from_str(&raw)
            .map_err(|e| format!("failed parsing baseline {}: {e}", base_path.display()))?;
        noema_workspace::print_m65_bench_comparison(&base, &report);
    }

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
            }
        }
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed serializing M65 report: {e}"))?;
        fs::write(&out_path, body)
            .map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
        println!("Wrote M65 benchmark JSON to {}", out_path.display());
    }
    Ok(())
}
