//! CLI entrypoint for `neuroaxis`: runtime services, evaluation, training, benchmarks,
//! memory tools, and active verification demos.

mod bench;
mod common;
mod demos;
mod m119;
mod m120;
mod m121;
mod memory;
mod pack;
mod runtime;
mod train;

use std::process::ExitCode;

use neuroaxis_core::DEFAULT_CONCEPT_DIM;

fn main() -> ExitCode {
    neuroaxis_grounding::set_default_proposal_validator(std::sync::Arc::new(
        neuroaxis_treesitter::FallbackProposalValidator::default(),
    ));
    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        print_usage();
        return ExitCode::SUCCESS;
    };

    let rest = &args[2..];
    let result = match cmd {
        "chat" => runtime::run_chat(rest),
        "daemon" => runtime::run_daemon(rest),
        "ui" => runtime::run_ui(rest),
        "mcp" => runtime::run_mcp(rest),
        "eval" => runtime::run_eval(rest),
        "soak" => dispatch_soak(rest),
        "body-bridge" => runtime::run_body_bridge(rest),
        "reactive" => runtime::run_reactive(rest),
        "doctor" => runtime::run_doctor(),
        "pack" => pack::run_pack(rest),
        "train" => dispatch_train(rest),
        "bench" => dispatch_bench(rest),
        "memory" => dispatch_memory(rest),
        "demo" => dispatch_demo(rest),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(format!(
            "unknown command '{other}'. Run `neuroaxis-cli --help` for usage."
        )),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch_soak(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("help" | "--help" | "-h") => {
            print_soak_usage();
            Ok(())
        }
        Some("live") => runtime::run_soak_live(&args[1..]),
        Some("wal") => runtime::run_soak_test(&args[1..]),
        Some(flag) if flag.starts_with('-') => runtime::run_soak_live(args),
        None => runtime::run_soak_live(&[]),
        Some(other) => Err(format!(
            "unknown soak mode '{other}'. Run `neuroaxis-cli soak --help` for usage."
        )),
    }
}

fn dispatch_train(args: &[String]) -> Result<(), String> {
    let Some(target) = args.first().map(String::as_str) else {
        print_train_usage();
        return Ok(());
    };
    let rest = &args[1..];
    match target {
        "grounding" => train::run_train_grounding(rest),
        "jepa" => train::run_train_jepa(rest),
        "jepa-geom" => train::run_train_jepa_geom_cli(rest),
        "rim" => train::run_train_rim(rest),
        "policy" => train::run_train_policy(rest),
        "encoders" => train::run_train_encoders(rest),
        "fsd50k" => train::run_train_fsd50k(rest),
        "audio-env" => train::run_train_audio_env(rest),
        "imagination" => train::run_train_imagination(rest),
        "imagination-lora" => train::run_train_imagination_lora(rest),
        "sound-imagination" => train::run_train_sound_imagination(rest),
        "sound-vocos" => train::run_train_sound_vocos(rest),
        "vision-bind" => train::run_train_vision_bind_cli(rest),
        "robotics" => train::run_train_robotics(rest),
        "text-encoder" => train::run_train_text_encoder(rest),
        "speech-stream" => train::run_train_speech_stream_cli(rest),
        "speaker" => train::run_train_speaker_cli(rest),
        "wernicke" => train::run_train_wernicke_cli(rest),
        "discourse-director" => train::run_train_discourse_director_cli(rest),
        "neural-voice" => train::run_train_neural_voice_cli(rest),
        "router" => train::run_train_router(rest),
        "plausibility" => train::run_train_plausibility(rest),
        "sense-head" => train::run_train_sense_head(rest),
        "fusion-hygiene" => m119::run_train_fusion_hygiene(rest),
        "vision-dual" => m120::run_train_vision_dual(rest),
        "vision-dual-merge" => m120::run_train_vision_dual_merge(rest),
        "trimodal" => m121::run_train_trimodal(rest),
        "trimodal-build-v3" => m121::run_build_trimodal_v3(rest),
        "dorsal-3d" => bench::run_train_dorsal_3d_cli(rest),
        "realizer" => train::run_train_realizer_cli(rest),
        "realizer-lang" => train::run_train_realizer_lang_cli(rest),
        "realizer-merge" => train::run_train_realizer_merge_cli(rest),
        "realizer-ftpo" => train::run_train_realizer_ftpo_cli(rest),
        "language" => train::run_train_language(rest),
        "help" | "--help" | "-h" => {
            print_train_usage();
            Ok(())
        }
        other => Err(format!(
            "unknown train target '{other}'. Run `neuroaxis-cli train --help` for usage."
        )),
    }
}

fn dispatch_bench(args: &[String]) -> Result<(), String> {
    let Some(target) = args.first().map(String::as_str) else {
        print_bench_usage();
        return Ok(());
    };
    let rest = &args[1..];
    match target {
        "dialogue" => bench::run_dialogue_bench_cli(rest),
        "dialogue-fluid" => bench::run_dialogue_fluid_bench_cli(rest),
        "dialogue-stress" => bench::run_dialogue_stress_bench_cli(rest),
        "l3" => bench::run_l3_immersion_bench_cli(rest),
        "m64" => bench::run_m64_bench_cli(rest),
        "m66" => bench::run_m66_bench_cli(rest),
        "m117" => bench::run_m117_bench_cli(rest),
        "m88" => bench::run_m88_bench_cli(rest),
        "m91" => bench::run_m91_bench_cli(rest),
        "dorsal-3d" => bench::run_dorsal_3d_bench_cli(rest),
        "video-abstraction" => bench::run_video_abstraction_bench_cli(rest),
        "m92" => bench::run_m92_bench_cli(rest),
        "m93" => bench::run_m93_bench_cli(rest),
        "m94" => bench::run_m94_bench_cli(rest),
        "m113" => bench::run_m113_bench_cli(rest),
        "m119" => m119::run_bench_m119(rest),
        "m120" => m120::run_bench_m120(rest),
        "m121" => m121::run_bench_m121(rest),
        "speaker" => bench::run_speaker_bench_cli(rest),
        "prosody" => bench::run_prosody_bench_cli(rest),
        "voice-expressive" => bench::run_voice_expressive_bench_cli(rest),
        "abstraction" => bench::run_abstraction_bench_cli(rest),
        "blackboard" => bench::run_blackboard_bench_cli(rest),
        "social-abstract" => bench::run_social_abstract_bench_cli(rest),
        "concept-arc" => bench::run_concept_arc_bench_cli(rest),
        "open-visual" => bench::run_open_visual_bench_cli(rest),
        "list-string" => bench::run_list_string_bench_cli(rest),
        "self-healing" => bench::run_self_healing_bench_cli(rest),
        "workspace-agent" => bench::run_workspace_agent_bench_cli(rest),
        "pillar2" => bench::run_pillar2_bench_cli(rest),
        "pillar2b" => bench::run_pillar2b_bench_cli(rest),
        "pillar3" => bench::run_pillar3_bench_cli(rest),
        "realizer" => bench::run_realizer_bench_cli(rest),
        "brain-code" => bench::run_brain_code_bench_cli(rest),
        "scientist" => bench::run_scientist_bench_cli(rest),
        "thought" => bench::run_thought_bench_cli(rest),
        "tom" => bench::run_tom_bench_cli(rest),
        "episodic" => bench::run_episodic_mem_bench_cli(rest),
        "vision-bind" => bench::run_vision_bind_bench_cli(rest),
        "jepa-geom" => bench::run_jepa_geom_bench_cli(rest),
        "core-v3" => bench::run_core_v3_bench(rest),
        "rim-ablation" => bench::run_rim_ablation(rest),
        "vram" => bench::run_bench_vram(rest),
        "backend" => bench::run_bench_backend(rest),
        "help" | "--help" | "-h" => {
            print_bench_usage();
            Ok(())
        }
        other => Err(format!(
            "unknown benchmark '{other}'. Run `neuroaxis-cli bench --help` for usage."
        )),
    }
}

fn dispatch_memory(args: &[String]) -> Result<(), String> {
    let Some(action) = args.first().map(String::as_str) else {
        print_memory_usage();
        return Ok(());
    };
    let rest = &args[1..];
    match action {
        "specialize" => memory::run_specialize_lexicon(rest),
        "ingest-atomic2020" => memory::run_ingest_atomic2020(rest),
        "ingest-vg" => memory::run_ingest_vg(rest),
        "shadow-read" => memory::run_shadow_read(rest),
        "refresh-prototypes" => memory::run_refresh_prototypes(rest),
        "swap-encoder" => memory::run_swap_encoder(rest),
        "help" | "--help" | "-h" => {
            print_memory_usage();
            Ok(())
        }
        other => Err(format!(
            "unknown memory action '{other}'. Run `neuroaxis-cli memory --help` for usage."
        )),
    }
}

fn dispatch_demo(args: &[String]) -> Result<(), String> {
    let Some(name) = args.first().map(String::as_str) else {
        print_demo_usage();
        return Ok(());
    };
    let rest = &args[1..];
    match name {
        "curriculum" => demos::run_curriculum_demo(rest),
        "discourse" => demos::run_discourse_demo(rest),
        "grammar-sleep" => demos::run_grammar_sleep_demo(),
        "jepa1" => demos::run_jepa1_demo(rest),
        "ui" => demos::run_ui_demo(),
        "body" => demos::run_body_demo(rest),
        "help" | "--help" | "-h" => {
            print_demo_usage();
            Ok(())
        }
        other => Err(format!(
            "unknown demo '{other}'. Run `neuroaxis-cli demo --help` for usage."
        )),
    }
}

fn print_usage() {
    println!("neuroaxis — grounded continuous-loop cognitive engine ({DEFAULT_CONCEPT_DIM}d hub)");
    println!();
    println!("USAGE:");
    println!("  neuroaxis-cli <command> [args...]");
    println!();
    println!("RUNTIME & EVALUATION:");
    println!("  chat         Interactive Core v3 REPL (--lang, --no-thought-ir, --realizer-ckpt, --realizer-bpe, --realizer-lora-dir, --no-realizer, --broca-url, --broca-model, --no-broca, --exec-mode, --voice, --attach SOCK)");
    println!("  daemon       Always-on Core v3 multimodal service (--curriculum, --broca-url, --broca-model, --socket, --cam, --mic, --voice)");
    println!("  ui           Zero-GPU web thinking-flow cockpit (--bind, --socket)");
    println!("  mcp          Zero-GPU JSON-RPC 2.0 MCP proxy over stdio (--broca-url, --broca-model / NEUROAXIS_BROCA_URL)");
    println!("  eval         Leak-free comparative cognitive scorecard (--session, --full, --mujoco, --compare)");
    println!("  soak         Autonomous stability soak (`soak live` [default] | `soak wal`)");
    println!("  body-bridge  Live UDP/JSON sensor-motor bridge for external hardware/simulators");
    println!("  reactive     M77 System-1-only CPU reflex loop, no S2/GPU (--session, --seconds, --hz, --script clean|pain|overload|surprise)");
    println!("  doctor       Verify Vulkan GPU (wgpu), autodiff, and device health");
    println!("  pack         Create, inspect, or unpack checkpoints + session tarball (create|unpack|inspect)");
    println!();
    println!("COMMAND GROUPS (run `<group> --help` for targets):");
    println!("  train <target>   Train modular {DEFAULT_CONCEPT_DIM}d models & language packs");
    println!("  bench <target>   Run measure-first cognitive, perceptual & backend benchmarks");
    println!("  memory <action>  Maintain session lexicon, prototypes & encoder alignment");
    println!("  demo <name>      Run active subsystem verification demos");
}

fn print_soak_usage() {
    println!("USAGE: neuroaxis-cli soak [live|wal] [flags...]");
    println!("  live  Full autonomous daemon + cockpit + S1 + JEPA-1 + 136.5M realizer + WAL soak (default)");
    println!("  wal   Unattended multi-sleep stability, WAL crash-recovery & quarantine soak");
}

fn print_train_usage() {
    println!("USAGE: neuroaxis-cli train <target> [flags...]");
    println!("  grounding      WordNet 3.0 + openWordnet-PT + permissive_vision {DEFAULT_CONCEPT_DIM}d grounding model");
    println!("  jepa           Self-supervised SIGReg + BPTT WorkspaceModel (Core v3 default, --core-v2 opt-in)");
    println!("  jepa-geom      M59 additive Core v3 causal-geometric + StasisGate hardening");
    println!("  rim            4 competitive RIM specialists");
    println!("  policy         Active Inference Actor-Critic policy head");
    println!("  encoders       {DEFAULT_CONCEPT_DIM}d Vision (permissive DOCCI/OI/PD12M) + Audio (FSD50K/SpeechCmd) + co-align");
    println!("  fsd50k         M84 ESC-50-safe FSD50K SSL -> joint AudioEncoder{DEFAULT_CONCEPT_DIM} controlled A/B");
    println!("  audio-env      M117 HTS-AT-Tiny (~8.1M) environmental audio encoder on permissive FSD50K (--epochs, --batch-size, --lr, --min-lr, --max-clips, --out-dir, --warm-start)");
    println!("  imagination    M66/M92 detached Rectified-Flow ImaginationRenderer (--arm a|b|ref, --ref-dropout, --ref-mismatch, --init-from-arm-b, --out)");
    println!("  imagination-lora M94 <1 MiB motion-regime LoRA expert bank on frozen M92 renderer (--epochs, --lr, --sim-episodes, --push-episodes, --horizon, --out)");
    println!("  sound-imagination M93 detached Rectified-Flow SoundImaginationRenderer on permissive FSD50K (--epochs, --batch-size, --lr, --seed, --max-clips, --out)");
    println!("  sound-vocos    M142-1 dedicated unclipped FSD50K environmental Vocos (--epochs, --max-clips, --batch-size, --lr, --seed, --out)");
    println!("  vision-bind    M60 additive Foveated + MotionGatedCanvas + SlotAttention");
    println!("  robotics       M51 anchored V-JEPA + tactile + WorkspaceModel co-training");
    println!("  text-encoder   M41/M50 {DEFAULT_CONCEPT_DIM}d Plane-1 ContextualTextEncoder");
    println!("  speech-stream  M64 FastConformer-CTC StreamingSpeechEncoder");
    println!("  speaker        M79 <=1.5M Plane-3 SpeakerEncoder (192d, AAM-Softmax)");
    println!("  wernicke       M98 detached Neural Wernicke multi-turn dialogue-act & span tagger (<10MB)");
    println!("  discourse-director M109 JEPA-2 pure-512d latent Discourse Director (~3.5M)");
    println!("  neural-voice   M64/M87/M88 Matcha-TTS OT-CFM + Vocos NeuralVoice (--expressive, --speaker, --speaker-dropout, --out-dir, --vocos-epochs, --max-librispeech, --max-speechcmd, --seed)");
    println!("  router         M22 sparse multi-decoder OutputRouter");
    println!("  plausibility   M53a/H2 permissive ATOMIC 2020/VG/WordNet/CommonPile PlausibilityScorer");
    println!("  sense-head     M118 64d late-interaction text SenseHead on WordNet glosses (--epochs, --include-pt, --joint-backbone, --data-root, --out-dir)");
    println!("  fusion-hygiene M119 RMSNorm+alpha, branch dropout & z_shared/z_private adapter (--dropout, --epochs, --batch-size, --lr, --seed, --out)");
    println!("  vision-dual    M120 compact ConvNeXt-Pico + I-JEPA dual-tower with SigLIP loss on permissive vision (--ijepa-epochs, --siglip-epochs, --batch-size, --lr, --reuse-ijepa, --out-dir)");
    println!("  trimodal       M121 synchronized Video+Sound+Text 4-loss pre-training (--arm static|trimodal, --shards-dir, --epochs, --batch-size, --lr, --text-dropout, --out-dir)");
    println!("  realizer-merge M143-2 KnOTS joint-SVD + TIES merge of RealizerLoraPacks (--in PATH..., --weights CSV, --out PATH, --tag TAG, --rank R, --alpha A, --density D, --allow-code-merge)");
    println!("  realizer-ftpo  M143-4 Likelihood-locked Antidoom FTPO sleep guardrail LoRA (--ftpo-jsonl PATH, --out PATH, --trunk-ckpt, --bpe, --rank, --alpha, --beta, --nll-alpha, --kl-weight, --ches-max, --epochs, --lr, --max-anchor-ppl-ratio, --gpu)");
    println!("  language       M65b modular offline language pack (--lang <TAG>, zero .bpk writes)");
}

fn print_bench_usage() {
    println!("USAGE: neuroaxis-cli bench <target> [flags...]");
    println!("  dialogue      M97/M98 60-dialogue EN/PT/ES/DE bench [--noisy] [--wernicke PATH] [--baseline] [--suite PATH] [--session PATH] [--compare PATH] [--json PATH]");
    println!("  dialogue-fluid M138 24-scenario live multi-turn EN/PT/ES/DE fluidity bench [--session PATH] [--realizer-ckpt PATH] [--broca-url URL] [--broca-model M] [--brain-only] [--deterministic] [--show-samples] [--compare PATH] [--out PATH] [--strict-gates]");
    println!("  dialogue-stress M143-3 64-turn adversarial EN/PT/ES/DE MouthCycleMonitor bench [--session PATH] [--realizer-ckpt PATH] [--realizer-bpe PATH] [--realizer-lora-dir DIR] [--realizer-gpu] [--out PATH] [--dump-ftpo-jsonl PATH] [--show-failures] [--strict-gates]");
    println!("  l3            M65 6-probe unsupervised L3 immersion & legacy table retirement");
    println!("  m64           M64 4-probe natural interface (DedicatedNeuralRealizer, SpeechStream, NeuralVoice, Cam)");
    println!("  m66           M66 detached ImaginationRenderer trivial-baseline & Arm A/B benchmark");
    println!("  m117          M117 dual-stream audio (ESC-50 Fold-5, SpeechCmd, 0dB overlap probe, FSD50K val) [--baseline] [--env-ckpt PATH] [--overlap-n N] [--calibrate-gate] [--json PATH]");
    println!("  m88           M88 speaker-conditioned SECS (indep+M79), persona stability & consent-gate bench [--baseline|--speaker] [--ckpt-dir PATH] [--json PATH]");
    println!("  m91           M91 zero-shot IntPhys 2 VoE surprise probe [--split Main|Debug] [--fps 15] [--max-scenes N] [--vision-bind] [--json PATH]");
    println!("  dorsal-3d     M136 Two-Stream Dorsal-3D (1/Z depth, 6-DoF ego-motion, 3D slots, single voe_3d_pred_err) [--val-only|--intphys2-blind] [--split Main|Debug] [--fps 3] [--ckpt PATH] [--json PATH]");
    println!("  m92           M92 Plane-3 VisualRefEncoder & reference dropout sweep [--ckpt LABEL=PATH ...] [--json PATH]");
    println!("  m93           M93 non-speech sound imagination Step-0 & Fold-5 bench [--baseline] [--ckpt PATH] [--vocos PATH] [--steps N] [--cfg-scale F] [--max-eval N] [--json PATH]");
    println!("  m94           M94 motion-regime LoRA & multi-step video rollout bench [--step0-only] [--lora PATH] [--rho F] [--steps N] [--sim-episodes N] [--push-episodes N] [--json PATH]");
    println!("  m113          M113 selective Mind's Eye/Ear monitor & read-only mental sketchpad bench [--baseline] [--max-coco N] [--max-sim N] [--max-esc50 N] [--vis-min-cos F] [--aud-min-cos F] [--vis-fast-cos F] [--aud-fast-cos F] [--json PATH]");
    println!("  m119          M119 multi-encoder fusion hygiene (norms, skew, missing-modality, decorr, multi-slot) [--baseline] [--ckpt PATH] [--json PATH]");
    println!("  m120          M120 compact vision dual-tower (COCO, SugarCrepe, params, opt-in swap-encoder probe) [--baseline] [--candidate DIR] [--max-coco N] [--swap-probe] [--json PATH]");
    println!("  m121          M121 tri-modal sync bench (V<->A R@5, temporal physics vs copy-last, audit) [--checkpoints-dir DIR] [--shards-dir DIR] [--json PATH]");
    println!("  speaker       M79 Step-0 speaker-disjoint EER, closed-set top-1 & diarization purity");
    println!("  prosody       M80 pure-DSP YIN/GeMAPS prosody tap, arousal ordering & affect isolation");
    println!("  voice-expressive M87 NeuralVoice affect controllability, MCD, CER & speaker-disjoint bench [--baseline|--expressive] [--ckpt-dir PATH] [--json PATH]");
    println!("  abstraction   M125 3-tier compositional abstraction & ThoughtIR unfolding bench [--show-thought-ir] [--max-nodes N] [--seed N] [--compare PATH] [--json PATH]");
    println!("  blackboard    M145 Hydra K=4 CognitiveBlackboard equal-budget A/B bench [--corpus-dir PATH] [--seed N] [--json PATH] [--strict-gates]");
    println!("  social-abstract M148-3 zero-clue abstract induction & counterfactual social ConceptPrograms [--seed N] [--json PATH] [--strict-gates]");
    println!("  concept-arc   M127 ConceptARC external sleep-transfer bench [--corpus-dir PATH] [--split stratified|cross-group] [--wake-max-nodes N] [--eval-max-nodes N] [--max-depth N] [--seed N] [--show-samples] [--compare PATH] [--json PATH]");
    println!("  open-visual   M129h 24-task open-ended visual micro-kernel + Helmholtz Dream/Play 4-arm ablation [--eval-max-nodes N] [--seed N] [--show-samples] [--json PATH]");
    println!("  list-string   M128 DreamCoder-style List/String ConceptExpr bench [--step0-only] [--max-nodes N] [--seed N] [--show-samples] [--compare PATH] [--json PATH]");
    println!("  workspace-agent M130 Pillar 4 60-task evolving workspace bench [--step0-only] [--seed N] [--show-samples] [--llm-url URL --llm-model M --llm-model-mib F --llm-max-tasks N] [--broca-url URL --broca-model M] [--compare PATH] [--json PATH]");
    println!("  pillar2       M132 Pillar 2 continual memory, >=10k-epoch belief revision, Day-30 vs Day-1 & full LongMemEval/LoCoMo [--step0-only] [--seed N] [--session PATH] [--bench-dir PATH] [--show-samples] [--compare PATH] [--json PATH]");
    println!("  pillar2b      M132b hardened Pillar 2: real NL CognitiveEngine stream, novel Day-31 + shared interference, memory-native LongMemEval-S/Oracle & LoCoMo, graded ThoughtIR & optional Qwen3-4B+RAG [--step0-only] [--seed N] [--lme-split s|oracle|both] [--session PATH] [--bench-dir PATH] [--llm-url URL] [--llm-model M] [--llm-model-mib F] [--llm-max-lme N] [--llm-max-locomo N] [--show-samples] [--compare PATH] [--json PATH]");
    println!("  pillar3       M131 Pillar 3 compositional embodied A+B transfer & 5-10-var causal science lab [--step0-only] [--seed N] [--show-samples] [--compare PATH] [--json PATH]");
    println!("  realizer      M126 ThoughtIR -> Text realizer bench [--broca-url URL] [--broca-model MODEL] [--no-broca] [--timeout-ms N] [--max-tokens N] [--warmup N] [--model-size-mib F] [--seed N] [--show-samples] [--compare PATH] [--json PATH]");
    println!("  brain-code    M134 multi-file structural eye, foveated 16-slot CodeBrain & Step-0 bench [--seed N] [--realizer-ckpt PATH] [--realizer-bpe PATH] [--realizer-lora-dir DIR] [--realizer-gpu] [--show-samples] [--json PATH] [--strict-gates]");
    println!("  scientist     M63 active causal EIG experimentation & procedural skill library");
    println!("  thought       M114 source-monitored learning from thought, 4 channels + false-memory soak [--json PATH]");
    println!("  tom           M62 Theory of Mind, epistemic vigilance & SelfModel calibration");
    println!("  episodic      M61 hierarchical episodic compression & eviction-cliff recall");
    println!("  vision-bind   M60 active foveated vision, SR-RoPE & slot binding");
    println!("  jepa-geom     M59 causal-geometric world-model & StasisGate benchmark");
    println!("  core-v3       M55 JEPA-2 Core v3 vs Core v2 A/B benchmark");
    println!("  rim-ablation  RIM counterfactual swap & workspace_write=0 ablation");
    println!("  vram          100k+ quantized VRAM concept & sleep loop benchmark");
    println!("  backend       Backend compute, parity, live-inference & optimizer A/B");
}

fn print_memory_usage() {
    println!("USAGE: neuroaxis-cli memory <action> [flags...]");
    println!("  specialize          Hydrate WordNet !/&/$ + ConceptNet edges & run Attract-Repel VSP");
    println!("  ingest-atomic2020   M71 ATOMIC2020 train-only event-causality hydration (--audit-only, --dry-run)");
    println!("  ingest-vg           M74 Visual Genome bootstrapped triple+attribute hydration (--audit-only, --dry-run)");
    println!("  shadow-read         Offline parallel shard reading (--file PATH[:lang])");
    println!("  refresh-prototypes  Re-embed live vision/audio prototypes with current encoders");
    println!("  swap-encoder        Hot-swap external encoder via AlignedEncoderBridge + SDC");
}

fn print_demo_usage() {
    println!("USAGE: neuroaxis-cli demo <name> [flags...]");
    println!("  curriculum     Interleaved multilingual + multimodal curriculum");
    println!("  discourse      Continuous discourse, coreference & multi-hop reasoning");
    println!("  grammar-sleep  System-2 grammar induction & deep-sleep distillation");
    println!("  jepa1          JEPA-1 Nervous System (MOSAIC, ACT, DAgger, HIRO, 50Hz)");
    println!("  ui             Zero-GPU web cockpit HTTP/SSE/IPC 5-act verification");
    println!("  body           Closed 2D sensorimotor body, sleep surprise drop & UDP roundtrip");
}
