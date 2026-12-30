//! `neuroaxis-cli` runtime commands.

use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use burn::prelude::*;
use neuroaxis_core::{
    CognitiveAction, ConceptId, DEFAULT_CONCEPT_DIM, EpochTelemetry,
    ExecutionMode, LanguageTag, ModalityId, PolicyActionKind, SensoryInput, TactileSnapshot,
    blend_unit_vecs, deterministic_unit_vec, stable_hash,
};
use neuroaxis_grounding::DEFAULT_INTERACTIVE_CONCEPTS;
use neuroaxis_ingest::curriculum::discover_curriculum_sources;
use neuroaxis_memory::{WalConfig, seed_english_lexicon};
use neuroaxis_workspace::{
    ActiveInferenceMotorController, AudioBuffer, AudioInputPipeline,
    AudioSpectrogramPipeline, CognitiveRuntime, DaemonConfig, DiscourseIntent, HostAdapterCache,
    InputPipeline, IpcClient,
    MotorDecision, NeuralPerceptualEncoders, NeuralVoiceSynthesizer,
    NeuroaxisDaemon, NeuroaxisMcpProxy, RgbImageFrame, RuntimeConfig, SensorInputPipeline, SensorRawInput, SensorTelemetryPipeline, SoakConfig,
    StudyJobKind, StudyJobSpec, TactilePipeline,
    UdpSensorMotorBridge, VisionFileOrFramePipeline, VisionInputPipeline, VoiceProsodyConfig,
    VoiceSynthesisRequest, WorkspaceConfig, WorkspaceModel, encode_sensor_packet,
    motor_packet_from_decision, play_wav_nonblocking,
    read_metrics_history, rgb_frame_from_packet,
    run_soak_campaign, save_live_session, study_jobs_from_curriculum, train_jepa_steps,
};

use crate::common::*;

pub(crate) fn run_doctor() -> Result<(), String> {
    let (gpu_device, adapter_desc) = init_gpu_device()?;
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
    println!("Status: OK (GPU compute + Autodiff verified in VRAM)");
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
            CognitiveAction::EmitMotorReflex {
                concept_id,
                expert_id,
                action,
                latency_us,
            } => {
                println!(
                    "           action=EmitMotorReflex({concept_id} expert='{expert_id}' dim={} latency={}us)",
                    action.len(),
                    latency_us
                );
            }
        }
    }
}


fn parse_execution_mode_flag(args: &[String], default_mode: ExecutionMode) -> Result<ExecutionMode, String> {
    match parse_string_flag(args, "--exec-mode")?.as_deref() {
        None => Ok(default_mode),
        Some("realtime") | Some("embodied") | Some("fast") => Ok(ExecutionMode::EmbodiedRealtime),
        Some("deliberative") | Some("think") => Ok(ExecutionMode::Deliberative),
        Some(other) => Err(format!(
            "unknown --exec-mode '{other}' (use realtime|deliberative)"
        )),
    }
}

fn encode_chat_sense_frame(kind: &str, vals: &[f32], dim: usize) -> Result<neuroaxis_core::SensoryFrame, String> {
    match kind.to_ascii_lowercase().as_str() {
        "audio" => AudioInputPipeline::new()
            .encode_frame(vals.to_vec(), dim)
            .map_err(|e| format!("Encode error: {e}")),
        "sensor" => SensorInputPipeline::sensor()
            .encode_frame(vals.to_vec(), dim)
            .map_err(|e| format!("Encode error: {e}")),
        "motor" => SensorInputPipeline::motor()
            .encode_frame(vals.to_vec(), dim)
            .map_err(|e| format!("Encode error: {e}")),
        "tactile" => {
            let mut ft = [0.0f32; 6];
            for (i, &v) in vals.iter().take(6).enumerate() {
                ft[i] = v;
            }
            let peak_f = vals.iter().take(3).fold(0.0f32, |m, v| m.max(v.abs()));
            let snap = TactileSnapshot {
                taxels: vec![peak_f; 16],
                grid_rows: 4,
                grid_cols: 4,
                force_torque: ft,
                slip_estimate: vals.get(6).copied().unwrap_or(0.0).clamp(0.0, 1.0),
                compliance_estimate: vals.get(7).copied().unwrap_or(0.5).clamp(0.0, 1.0),
                contact_active: peak_f > 0.05,
            };
            Ok(TactilePipeline.encode_snapshot(&snap, None, 0, dim))
        }
        "vision" => {
            let seed = vals.iter().fold(0u64, |acc, v| acc ^ v.to_bits() as u64);
            let mut dense = vec![0.0f32; dim];
            for (i, dst) in dense.iter_mut().enumerate() {
                *dst = vals[i % vals.len()];
            }
            let basis = deterministic_unit_vec(seed.wrapping_add(13), dim);
            let emb = blend_unit_vecs(&[(&dense, 0.65), (&basis, 0.35)], dim);
            VisionInputPipeline::new()
                .encode_frame(emb, dim)
                .map_err(|e| format!("Encode error: {e}"))
        }
        other => Err(format!(
            "Unsupported modality '{other}'. Use audio, sensor, motor, tactile, or vision."
        )),
    }
}

fn select_chat_spoken_reply(
    broca_ut: Option<&neuroaxis_workspace::RealizedUtterance>,
    actions: &[CognitiveAction],
) -> Option<String> {
    if let Some(ut) = broca_ut {
        let txt = ut.text.trim();
        if !txt.is_empty() && ut.backend != neuroaxis_workspace::ThoughtRealizerBackend::DebugSexpr
        {
            return Some(txt.to_string());
        }
    }
    actions.iter().find_map(|a| match a {
        CognitiveAction::EmitConceptualResponse { summary, .. } => Some(summary.clone()),
        _ => None,
    })
}

fn speak_chat_reply(
    voice_synth: Option<&NeuralVoiceSynthesizer>,
    engine: &neuroaxis_workspace::CognitiveEngine,
    session_dir: &Path,
    thought: &neuroaxis_core::ThoughtState,
    spoken_text: &str,
    play_audio: bool,
) {
    let Some(vs) = voice_synth else {
        return;
    };
    let clean = spoken_text.trim();
    if clean.is_empty() || thought.is_idle {
        return;
    }
    let recent_act = engine
        .discourse_memory()
        .recent_turns()
        .back()
        .map(|t| t.parsed_act);
    let intent = neuroaxis_workspace::discourse_intent_from_thought(thought, recent_act);
    let detail_anchor = engine
        .acoustic_detail_bank()
        .retrieve(engine.workspace_summary(), 1)
        .into_iter()
        .next()
        .map(|(_, entry)| entry.clone());
    let target_speaker_id = detail_anchor.as_ref().and_then(|d| d.concept_id);
    let req = VoiceSynthesisRequest {
        text: clean.to_string(),
        lang: thought.preferred_lang.clone(),
        intent,
        affect: thought.telemetry.affect,
        detail_anchor,
    };
    let speech = if matches!(req.intent, DiscourseIntent::ConsentedImitation) {
        match vs.synthesize_with_consent_policy(&req, target_speaker_id, engine.memory().epistemic_state()) {
            Ok(out) => out.speech,
            Err(_) => return,
        }
    } else if play_audio {
        vs.synthesize(&req)
    } else {
        return;
    };
    if play_audio && !speech.pcm_f32.is_empty() {
        let dir = session_dir.join("voice");
        let _ = fs::create_dir_all(&dir);
        let wav_path = dir.join(format!("neuroaxis_chat_e{}.wav", thought.epoch));
        if speech.write_wav(&wav_path).is_ok() {
            let _ = play_wav_nonblocking(&wav_path);
        }
    }
}

fn print_chat_help() {
    println!("Interactive `neuroaxis chat` commands:");
    println!("  <text>                         Send utterance in active language (ToM/epistemic auto-active)");
    println!("  /lang <tag>                    Switch active language (e.g. en, pt, es, de)");
    println!("  /idle [N]                      Advance N silent stream ticks (default 1)");
    println!("  /see <concept> [caption...]    Feed visual prototype (and optional text binding in active lang)");
    println!("  /teach <lang> <word> = <en>    Bind foreign word online onto existing English concept");
    println!("  /sleep                         Run 12 Idle ticks to trigger sleep consolidation");
    println!("  /inspect <word>                Inspect concept category, POS, relations & edges");
    println!("  /sense <audio|sensor|motor|tactile|vision> <f1 f2 ...>  Send perceptual frame");
    println!("  /see-file <path> [caption]     Decode .png/.jpg image via VisionFileOrFramePipeline + VisionBind");
    println!("  /hear-file <path>              Decode .wav audio via AudioSpectrogramPipeline + SpeechStream");
    println!("  /telemetry <v1,v2,...>         Send motor/sensor telemetry snapshot/CSV");
    println!("  /plausibility <premise> | <choice>  Score physical/narrative plausibility (M53a)");
    println!("  /unify <C_id> = <word>         Link nameless/concept ID with word for next sleep unification");
    println!("  /good | /bad                   Reinforce (+) or penalize (-) last policy choice for next sleep");
    println!("  /prefer <ruminate|focus|store|respond>  Teach preferred action on the previous context");
    println!("  /stats                         Show memory graph, Core v3, StasisGate, SelfModel & plasticity stats");
    println!("  /vocoder                       Show unified 136.5M DedicatedNeuralRealizer & Core v3 status/stats");
    println!("  /thought-ir [on|off]           Toggle live ThoughtIR S-expr readout (default: ON)");
    println!("  /broca [off | ckpt <PATH> | <URL> [MODEL]]  Toggle ThoughtIR->text/code realizer");
    println!("  /code <rust|python> <goal> | <sym1,sym2> | <template> [| <tests>]  Synthesize code");
    println!("  /repair <rust|python> <goal> | <sym1,sym2> | <code_or_path> [| <tests>]  Auto-repair code");
    println!("  /save                          Persist live session (memory.cbor, WAL, neural state, learners)");
    println!("  /help                          Show this help");
    println!("  Flags: [--lang TAG] [--no-thought-ir] [--thought-ir-json] [--realizer-ckpt PATH] [--realizer-bpe PATH] [--realizer-lora-dir DIR] [--realizer-gpu] [--no-realizer] [--broca-url LOCAL_URL] [--broca-model NAME] [--no-broca] [--exec-mode deliberative|realtime] [--voice] [--concepts M]");
    println!("  What is <word>? / O que é <palavra>?           Ask relational graph Q&A");
    println!("  What did you see/hear earlier?                 Ask episodic memory recall Q&A");
    println!("  /quit                          Save local session (or detach if --attach) and exit");
    println!("  (when attached) /study <path> [en|pt]  Enqueue background study file on daemon");
    println!("  (when attached) /shutdown-daemon       Request clean daemon checkpoint & shutdown");
}


pub(crate) fn run_body_bridge(args: &[String]) -> Result<(), String> {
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
        "neuroaxis body-bridge listening on {bound} -> remote {remote_addr} | concepts={concepts} (cache_hit={cache_hit}, {boot_s:.2}s) | tick_hz={tick_hz:.1}"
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


pub(crate) fn run_soak_test(args: &[String]) -> Result<(), String> {
    let epochs = parse_usize_flag(args, "--epochs", 50_000)? as u64;
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let sleep_every = parse_usize_flag(args, "--sleep-every", 750)? as u64;

    let (mut engine, adapter_desc, cache_hit, boot_secs) = build_embodied_engine(max_concepts)?;
    print_hardware_report(&adapter_desc);
    println!(
        "Booted soak engine in {boot_secs:.3}s (cache_hit={cache_hit}, concepts={}, zero scratch retrain) | epochs={epochs}, sleep_every={sleep_every}",
        engine.memory().concept_count()
    );

    let soak_dir = std::env::temp_dir().join(format!("neuroaxis_cli_soak_{}", std::process::id()));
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


pub(crate) fn run_daemon(args: &[String]) -> Result<(), String> {
    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let socket_path = parse_string_flag(args, "--socket")?
        .map(PathBuf::from)
        .unwrap_or_else(|| session_dir.join("neuroaxis.sock"));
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
    let broca_endpoint = parse_broca_endpoint_flags(args)?;
    let enable_inner_voice = args.iter().any(|a| a == "--inner-voice");
    let use_host_fast_path = !args.iter().any(|a| a == "--no-host-fast-path");
    let enable_system1 = !args.iter().any(|a| a == "--no-system1");
    let enable_mic = args.iter().any(|a| a == "--mic");
    let enable_voice = args.iter().any(|a| a == "--voice");
    let disable_voice = args.iter().any(|a| a == "--no-voice");
    let disable_realizer = args.iter().any(|a| a == "--no-realizer");
    let realizer_ckpt = parse_string_flag(args, "--realizer-ckpt")?.map(PathBuf::from);
    let realizer_bpe = parse_string_flag(args, "--realizer-bpe")?.map(PathBuf::from);
    let realizer_lora_dir = parse_string_flag(args, "--realizer-lora-dir")?.map(PathBuf::from);
    let disable_imagination = args.iter().any(|a| a == "--no-imagination");
    let enable_affect_meta = args.iter().any(|a| a == "--affect-meta");
    let exec_mode = parse_execution_mode_flag(args, ExecutionMode::EmbodiedRealtime)?;
    let enable_camera = args.iter().any(|a| a == "--cam");
    let camera_device = {
        #[cfg(target_os = "macos")]
        let mut dev = "0".to_string();
        #[cfg(not(target_os = "macos"))]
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
            .unwrap_or_else(|| neuroaxis_ingest::resolve_train_dir(&data_root));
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
                source: neuroaxis_ingest::CurriculumSourceKind::AudioFolder { wav_dir, lang },
            },
            max_items: max_per_source,
        });
    }

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);
    let (engine, resumed) = load_engine_for_session_with_options(
        &session_dir,
        starter,
        max_concepts,
        device,
        EngineLoadOptions {
            prefer_core_v3: true,
            execution_mode: exec_mode,
        },
    )?;

    let ckpt_dir = data_root.join("checkpoints");
    let dim = engine.workspace_config().dim;
    let has_vis_enc = ckpt_dir.join(ckpt_name("vision_encoder", dim)).is_file();
    let has_aud_enc = ckpt_dir.join(ckpt_name("audio_encoder", dim)).is_file();
    let has_voice_ckpt = ckpt_dir.join("voice_speaker_cfm_16k.bpk").is_file()
        || ckpt_dir.join("voice_expressive_cfm_16k.bpk").is_file()
        || ckpt_dir.join("voice_cfm_16k.bpk").is_file();
    let mut cfg = DaemonConfig::for_paths(session_dir.clone(), socket_path.clone());
    cfg.tick_hz = tick_hz;
    cfg.study_block_items = block_items;
    cfg.sleep_every_study_items = sleep_every;
    cfg.max_epochs = max_epochs;
    cfg.exit_when_queue_empty = exit_when_queue_empty;
    cfg.enable_imagination = !disable_imagination;
    cfg.enable_affect_meta_params = enable_affect_meta;
    cfg.checkpoint_dir = Some(ckpt_dir);
    cfg.interleave_jobs = !no_interleave;
    cfg.modality_dropout_prob = modality_dropout;
    cfg.talker_endpoint = talker_endpoint.clone();
    cfg.broca_realizer_endpoint = broca_endpoint.clone();
    cfg.enable_inner_voice = enable_inner_voice;
    cfg.use_host_fast_path = use_host_fast_path;
    cfg.enable_system1 = enable_system1;
    cfg.enable_mic = enable_mic;
    cfg.enable_voice_output = !disable_voice && (enable_voice || has_voice_ckpt);
    cfg.enable_voice_playback = enable_voice && !disable_voice;
    cfg.enable_realizer = !disable_realizer;
    cfg.realizer_ckpt_path = realizer_ckpt;
    cfg.realizer_bpe_path = realizer_bpe;
    cfg.realizer_lora_dir = realizer_lora_dir;
    cfg.execution_mode = exec_mode;
    cfg.enable_camera = enable_camera;
    cfg.camera_device = camera_device;
    cfg.camera_fps = camera_fps;
    cfg.prefetch_workers = prefetch_workers;

    println!(
        "Starting `neuroaxis daemon` (resumed={resumed}, core={:?}[{}s,{:?}], concepts={}, dim={dim}, tick_hz={:.1}, stasis_gate={}, plausibility={}, encoders=[vis:{has_vis_enc}, aud:{has_aud_enc}], realizer={}, voice={}, cam={}, mic={}, interleave={}, dropout={:.2}, fast_path={}, inner_voice={}, talker={})",
        engine.workspace_config().profile,
        engine.workspace_config().num_slots,
        engine.execution_mode(),
        engine.memory().concept_count(),
        cfg.tick_hz,
        engine.has_stasis_gate(),
        engine.plausibility_scorer().is_some(),
        cfg.enable_realizer,
        cfg.enable_voice_output,
        cfg.enable_camera,
        cfg.enable_mic,
        cfg.interleave_jobs,
        cfg.modality_dropout_prob,
        cfg.use_host_fast_path,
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
        "  attach CLI:  neuroaxis chat --attach {}",
        socket_path.display()
    );
    println!(
        "  attach GUI:  cargo run --release --offline -p neuroaxis-inspector -- --attach {}",
        socket_path.display()
    );

    let daemon = NeuroaxisDaemon::start(engine, cfg, initial_jobs)
        .map_err(|e| format!("failed starting neuroaxis daemon: {e}"))?;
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


pub(crate) fn run_mcp(args: &[String]) -> Result<(), String> {
    let data_root = default_data_root();
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("NEUROAXIS_SESSION_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| data_root.join("sessions").join("live"));
    let socket_path = parse_string_flag(args, "--socket")?
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("NEUROAXIS_SOCKET")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| session_dir.join("neuroaxis.sock"));

    let talker_endpoint = match parse_talker_endpoint_flags(args)? {
        Some(ep) => Some(ep),
        None => std::env::var("NEUROAXIS_TALKER_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|url| {
                let model = std::env::var("NEUROAXIS_TALKER_MODEL")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "local-talker".to_string());
                neuroaxis_workspace::LlmTalkerEndpoint::parse_spec(&url, &model)
            })
            .transpose()?,
    };

    let broca_endpoint = parse_broca_endpoint_flags(args)?;
    let mut proxy = NeuroaxisMcpProxy::new(socket_path, session_dir);
    if let Some(ep) = talker_endpoint {
        proxy = proxy.with_talker_endpoint(ep);
    }
    if let Some(ep) = broca_endpoint {
        proxy = proxy.with_broca_endpoint(ep);
    }
    proxy.serve_stdio()
}


fn parse_chat_code_command(
    rest: &str,
    allow_file_path: bool,
) -> Result<(String, String, Vec<String>, String, String), String> {
    let verifier = neuroaxis_workspace::SandboxedCodeVerifier::new();
    let mut parts = rest.splitn(4, '|').map(str::trim);
    let head = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "usage: /code <lang> <goal> | <sym1,sym2> | <code_or_template> [| <tests>]".to_string())?;
    let mut head_iter = head.splitn(2, char::is_whitespace);
    let lang_tok = head_iter.next().unwrap_or("");
    let goal = head_iter.next().unwrap_or("").trim().to_string();
    if goal.is_empty() {
        return Err("missing goal after language".to_string());
    }
    let Some(spec) = verifier.registry().get(lang_tok) else {
        let supported: Vec<&str> = verifier
            .registry()
            .specs()
            .iter()
            .map(|s| s.id.as_str())
            .collect();
        return Err(format!(
            "unsupported language '{lang_tok}' (registered: {})",
            supported.join("|")
        ));
    };
    let lang = spec.id.to_ascii_lowercase();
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


fn print_code_outcome(out: &neuroaxis_workspace::CodeSynthesisOutcome) {
    println!(
        "  [CodeRealizer/{:?}] pass={} (r1={}) | syntax={} | copy_fid={:.2} | rounds={} | {:.1} ms",
        out.lang,
        out.compiled_and_passed,
        out.round1_passed,
        out.syntax_valid,
        out.exact_symbol_copy_fidelity,
        out.repair_rounds,
        out.mean_block_ms,
    );
    println!("{}", out.final_code);
    if !out.last_diagnostic.is_empty() && !out.compiled_and_passed {
        println!("  [diag] {}", out.last_diagnostic);
    }
}


pub(crate) fn run_chat(args: &[String]) -> Result<(), String> {
    let lang_arg = parse_string_flag(args, "--lang")?.unwrap_or_else(|| "en".to_string());
    let talker_endpoint = parse_talker_endpoint_flags(args)?;
    let broca_endpoint = parse_broca_endpoint_flags(args)?;
    let realizer_ckpt = parse_string_flag(args, "--realizer-ckpt")?.map(PathBuf::from);
    let realizer_bpe = parse_string_flag(args, "--realizer-bpe")?.map(PathBuf::from);
    let realizer_lora_dir = parse_string_flag(args, "--realizer-lora-dir")?.map(PathBuf::from);
    let realizer_gpu = args.iter().any(|a| a == "--realizer-gpu");
    let disable_realizer = args.iter().any(|a| a == "--no-realizer");
    let mut show_thought_ir = !args.iter().any(|a| a == "--no-thought-ir");
    let show_thought_ir_json = args.iter().any(|a| a == "--thought-ir-json");
    let enable_inner_voice = args.iter().any(|a| a == "--inner-voice");
    let enable_voice = args.iter().any(|a| a == "--voice");
    let disable_voice = args.iter().any(|a| a == "--no-voice");
    let exec_mode = parse_execution_mode_flag(args, ExecutionMode::Deliberative)?;
    if let Some(socket_arg) = parse_string_flag(args, "--attach")? {
        return run_chat_attached(
            Path::new(&socket_arg),
            &lang_arg,
            talker_endpoint,
            broca_endpoint,
            show_thought_ir,
            show_thought_ir_json,
        );
    }
    let max_concepts = parse_usize_flag(args, "--concepts", DEFAULT_INTERACTIVE_CONCEPTS)?;
    let starter = args.iter().any(|a| a == "--starter");
    let data_root = default_data_root();
    let ckpt_dir = data_root.join("checkpoints");
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| data_root.join("sessions").join("live"));

    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);

    let (mut engine, _) = load_engine_for_session_with_options(
        &session_dir,
        starter,
        max_concepts,
        device,
        EngineLoadOptions {
            prefer_core_v3: true,
            execution_mode: exec_mode,
        },
    )?;
    engine.set_preferred_lang(LanguageTag::new(&lang_arg));
    let dim = engine.workspace_config().dim;
    let perceptual_encoders = NeuralPerceptualEncoders::load_from_checkpoint_dir(
        &ckpt_dir,
        dim,
        engine.device(),
    );
    let mut talker_bridge = talker_endpoint.clone().map(|ep| {
        neuroaxis_workspace::LlmTalkerBridge::new(neuroaxis_workspace::LlmTalkerConfig {
            endpoint: ep,
            ..neuroaxis_workspace::LlmTalkerConfig::default()
        })
    });
    let mut code_realizer: Option<neuroaxis_workspace::CodeRealizerPipeline> = None;
    let resolved_realizer = if disable_realizer {
        None
    } else if let Some(ckpt_path) = realizer_ckpt.clone() {
        let bpe_path = realizer_bpe
            .clone()
            .unwrap_or_else(|| neuroaxis_workspace::default_realizer_bpe_for_ckpt(&data_root, &ckpt_path));
        Some((ckpt_path, bpe_path, realizer_lora_dir.clone()))
    } else {
        neuroaxis_workspace::default_realizer_paths(&data_root)
    };
    let (mut broca_realizer, mut broca_desc): (
        Option<Box<dyn neuroaxis_workspace::ThoughtIrRealizer>>,
        Option<String>,
    ) = if let Some((ckpt_path, bpe_path, lora_dir)) = resolved_realizer {
        let lex_p = ckpt_dir.join("surface_lexicon.tsv");
        let cfg = neuroaxis_workspace::DedicatedRealizerConfig {
            ckpt_path,
            bpe_path,
            lora_dir,
            surface_lexicon_path: lex_p.is_file().then_some(lex_p),
            device_mode: if realizer_gpu {
                neuroaxis_workspace::DedicatedRealizerDeviceMode::BurnGpu
            } else {
                neuroaxis_workspace::DedicatedRealizerDeviceMode::CpuQ8
            },
            max_new_tokens: 160,
            ..Default::default()
        };
        let r = neuroaxis_workspace::DedicatedNeuralRealizer::load(&cfg)
            .map_err(|e| format!("failed to load DedicatedNeuralRealizer: {e}"))?;
        let desc = format!(
            "{} ({}, {:.1} MiB)",
            r.model_id(),
            if realizer_gpu { "gpu" } else { "cpu-q8" },
            r.model_size_mib()
        );
        let shared = std::sync::Arc::new(std::sync::Mutex::new(r));
        code_realizer = Some(neuroaxis_workspace::CodeRealizerPipeline::new(std::sync::Arc::clone(&shared)));
        if let Some(ep) = broca_endpoint.clone() {
            let d = ep.describe();
            let br = neuroaxis_workspace::LocalBrocaRealizer::new(
                neuroaxis_workspace::LocalBrocaConfig::for_endpoint(ep),
            );
            (Some(Box::new(br)), Some(d))
        } else {
            (
                Some(Box::new(neuroaxis_workspace::SharedDedicatedRealizer(shared))),
                Some(desc),
            )
        }
    } else {
        match broca_endpoint.clone() {
            Some(ep) => {
                let d = ep.describe();
                let r = neuroaxis_workspace::LocalBrocaRealizer::new(
                    neuroaxis_workspace::LocalBrocaConfig::for_endpoint(ep),
                );
                (Some(Box::new(r)), Some(d))
            }
            None => (None, None),
        }
    };
    let mut inner_voice_loop = if enable_inner_voice {
        Some(neuroaxis_workspace::InnerVoiceLoop::from_ckpt_dir(
            neuroaxis_workspace::InnerVoiceConfig::default(),
            &ckpt_dir,
            dim,
            engine.device().clone(),
        ))
    } else {
        None
    };
    let has_voice_ckpt = ckpt_dir.join("voice_speaker_cfm_16k.bpk").is_file()
        || ckpt_dir.join("voice_expressive_cfm_16k.bpk").is_file()
        || ckpt_dir.join("voice_cfm_16k.bpk").is_file();
    let voice_synth = if !disable_voice && (enable_voice || has_voice_ckpt) {
        Some(NeuralVoiceSynthesizer::load_speaker_or_fallback(
            VoiceProsodyConfig {
                enable_pw_play: enable_voice,
                output_wav_dir: enable_voice.then(|| session_dir.join("voice")),
                ..VoiceProsodyConfig::default()
            },
            &ckpt_dir,
            engine.device().clone(),
        ))
    } else {
        None
    };
    println!(
        "Active language: '{}' | Core={:?}({}s,{:?}) | Wernicke={} | Bank={}({} learned, {} q) | Realizer={} | Voice={} | StasisGate={} | Plausibility={} | SpeechDecoder={} | Encoders(vision={}, audio={}, cam_bind={}, speech_stream={}) | Talker={} | Session dir: {}",
        engine.preferred_lang(),
        engine.workspace_config().profile,
        engine.workspace_config().num_slots,
        engine.execution_mode(),
        engine.wernicke().is_some(),
        engine.construction_bank().entries.len(),
        engine.construction_bank().learned_entry_count(),
        engine.construction_bank().quarantine_len(),
        broca_realizer.is_some(),
        voice_synth.as_ref().map_or("off", NeuralVoiceSynthesizer::active_backend_label),
        engine.has_stasis_gate(),
        engine.plausibility_scorer().is_some(),
        engine.has_speech_decoder(),
        perceptual_encoders.has_vision(),
        perceptual_encoders.has_audio(),
        perceptual_encoders.has_vision_bind(),
        perceptual_encoders.has_speech_stream(),
        talker_endpoint
            .as_ref()
            .map(|e| e.describe())
            .unwrap_or_else(|| "none (Broca v2)".to_string()),
        session_dir.display()
    );
    println!(
        "ThoughtIR: {} | Broca realizer: {}",
        if show_thought_ir { "ON" } else { "OFF" },
        broca_desc
            .clone()
            .unwrap_or_else(|| "OFF (use --realizer-ckpt, --broca-url, NEUROAXIS_BROCA_URL, or /broca <URL|ckpt PATH>)".to_string()),
    );
    print_chat_help();
    println!();

    let mut dirty = false;
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();

    loop {
        print!("neuroaxis[{}]> ", engine.preferred_lang());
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
        if trimmed == "/thought-ir" || trimmed.starts_with("/thought-ir ") {
            let arg = trimmed.strip_prefix("/thought-ir").unwrap_or("").trim();
            show_thought_ir = match arg {
                "on" | "1" | "true" => true,
                "off" | "0" | "false" => false,
                _ => !show_thought_ir,
            };
            println!(
                "ThoughtIR readout: {}",
                if show_thought_ir { "ON" } else { "OFF" }
            );
            continue;
        }
        if trimmed == "/broca" || trimmed.starts_with("/broca ") {
            let rest = trimmed.strip_prefix("/broca").unwrap_or("").trim();
            if rest.is_empty() {
                match &broca_desc {
                    Some(d) => println!("Broca realizer: ON ({d})"),
                    None => println!("Broca realizer: OFF (ThoughtIR-only; use `/broca ckpt <PATH>` or `/broca <LOCAL_URL> [MODEL]`)"),
                }
            } else if matches!(rest.to_ascii_lowercase().as_str(), "off" | "0" | "false") {
                broca_realizer = None;
                broca_desc = None;
                println!("Broca realizer: OFF (emitting ThoughtIR only)");
            } else if let Some(ckpt_str) = rest.strip_prefix("ckpt ").map(str::trim) {
                let ckpt_p = PathBuf::from(ckpt_str);
                let bpe_p = realizer_bpe
                    .clone()
                    .unwrap_or_else(|| neuroaxis_workspace::default_realizer_bpe_for_ckpt(&data_root, &ckpt_p));
                let lex_p = ckpt_dir.join("surface_lexicon.tsv");
                let cfg = neuroaxis_workspace::DedicatedRealizerConfig {
                    ckpt_path: ckpt_p,
                    bpe_path: bpe_p,
                    lora_dir: realizer_lora_dir.clone(),
                    surface_lexicon_path: lex_p.is_file().then_some(lex_p),
                    device_mode: if realizer_gpu {
                        neuroaxis_workspace::DedicatedRealizerDeviceMode::BurnGpu
                    } else {
                        neuroaxis_workspace::DedicatedRealizerDeviceMode::CpuQ8
                    },
                    max_new_tokens: 160,
                    ..Default::default()
                };
                match neuroaxis_workspace::DedicatedNeuralRealizer::load(&cfg) {
                    Ok(r) => {
                        let d = format!(
                            "{} ({}, {:.1} MiB)",
                            r.model_id(),
                            if realizer_gpu { "gpu" } else { "cpu-q8" },
                            r.model_size_mib()
                        );
                        println!("Broca realizer: ON ({d})");
                        broca_desc = Some(d);
                        let shared = std::sync::Arc::new(std::sync::Mutex::new(r));
                        code_realizer = Some(neuroaxis_workspace::CodeRealizerPipeline::new(
                            std::sync::Arc::clone(&shared),
                        ));
                        broca_realizer = Some(Box::new(
                            neuroaxis_workspace::SharedDedicatedRealizer(shared),
                        ));
                    }
                    Err(err) => println!("Broca realizer ckpt error: {err}"),
                }
            } else {
                let mut parts = rest.split_whitespace();
                let url = parts.next().unwrap_or("");
                let model = parts.next().unwrap_or("local-broca");
                match neuroaxis_workspace::LocalBrocaEndpoint::parse_local_spec(url, model) {
                    Ok(ep) => {
                        let d = ep.describe();
                        println!("Broca realizer: ON ({d})");
                        broca_desc = Some(d);
                        broca_realizer = Some(Box::new(neuroaxis_workspace::LocalBrocaRealizer::new(
                            neuroaxis_workspace::LocalBrocaConfig::for_endpoint(ep),
                        )));
                    }
                    Err(err) => println!("Broca realizer error: {err}"),
                }
            }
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
            println!(
                "Realizer: {} | CodeRealizer: {} | Core: {:?} ({} slots, {:?}, T={})",
                broca_desc.as_deref().unwrap_or("off"),
                if let Some(ref cr) = code_realizer {
                    let s = cr.stats();
                    format!(
                        "loaded (pass={}/{}, mean={:.1}ms)",
                        s.passed_count,
                        s.syntheses_run + s.repairs_run,
                        s.mean_ms
                    )
                } else {
                    "off".to_string()
                },
                engine.workspace_config().profile,
                engine.workspace_config().num_slots,
                engine.execution_mode(),
                engine.last_think_steps(),
            );
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/code ") {
            let Some(ref mut cr) = code_realizer else {
                println!("DedicatedNeuralRealizer is disabled or missing checkpoint.");
                continue;
            };
            match parse_chat_code_command(rest, false) {
                Ok((lang, goal, syms, tmpl, tests)) => {
                    match cr.synthesize_code("chat_code", &lang, &goal, &tmpl, &syms, &tests) {
                        Ok(out) => print_code_outcome(&out),
                        Err(e) => println!("Code synthesis failed: {e}"),
                    }
                }
                Err(e) => println!("{e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/repair ") {
            let Some(ref mut cr) = code_realizer else {
                println!("DedicatedNeuralRealizer is disabled or missing checkpoint.");
                continue;
            };
            match parse_chat_code_command(rest, true) {
                Ok((lang, goal, syms, broken, tests)) => {
                    match cr.repair_code("chat_repair", &lang, &goal, &broken, &syms, &tests) {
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
                "epoch={} | lang={} | core={:?}({}s,{:?},T={}) | stasis={} | plaus={} | concepts={} (nameless={}, merged={}) | synapses={} (mean_deg={:.2}, max_deg={}) | episodes={} (chapters={}) | sleep_cycles={} | emergent_cats={} ({}) | dyn_rims={} | self_calib={:.3} | plasticity(jepa_upd={}, pol_upd={}, pend_fb={})",
                engine.epoch(),
                engine.preferred_lang(),
                engine.workspace_config().profile,
                engine.workspace_config().num_slots,
                engine.execution_mode(),
                engine.last_think_steps(),
                engine.has_stasis_gate(),
                engine.plausibility_scorer().is_some(),
                m.concept_count(),
                m.nameless_concept_count(),
                m.merged_alias_count(),
                m.total_synapse_count(),
                m.mean_synapse_degree(),
                m.max_synapse_degree(),
                m.episode_count(),
                m.episodic_chapters().len(),
                engine.sleep_cycles(),
                m.emergent_categories().len(),
                ec_summary,
                engine.dynamic_specialist_count(),
                engine.self_model().calibration_metrics().ece,
                ps.jepa_updates,
                ps.policy_updates,
                ps.pending_explicit_feedback
            );
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/plausibility ") {
            let Some((premise, choice)) = rest.split_once('|').map(|(a, b)| (a.trim(), b.trim())) else {
                println!("Usage: /plausibility <premise> | <choice>");
                continue;
            };
            if premise.is_empty() || choice.is_empty() {
                println!("Usage: /plausibility <premise> | <choice>");
                continue;
            }
            match engine.score_plausibility(premise, choice) {
                Some(score) => println!("Plausibility score: {score:+.4} ({})", if score >= 0.0 { "plausible" } else { "implausible" }),
                None => println!("PlausibilityScorer or ContextualTextEncoder is not loaded."),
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
                println!("Usage: /sense <audio|sensor|motor|tactile|vision> <f1 f2 ...>");
                continue;
            };
            let vals: Vec<f32> = toks.filter_map(|s| s.parse::<f32>().ok()).collect();
            if vals.is_empty() {
                println!("Provide numeric feature values after modality name.");
                continue;
            }
            let dim = engine.workspace_config().dim;
            match encode_chat_sense_frame(kind, &vals, dim) {
                Ok(frame) => {
                    let t = engine
                        .step(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("sense step failed: {e}"))?;
                    dirty = true;
                    print_telemetry(&t);
                }
                Err(msg) => println!("{msg}"),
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
        let tel = engine
            .step_user_turn(&cur_lang, trimmed)
            .map_err(|e| format!("user turn failed: {e}"))?;
        print_telemetry(&tel);
        {
            let mut broca_utterance: Option<neuroaxis_workspace::RealizedUtterance> = None;
            let plan = tel.turn_speech_plan.clone().unwrap_or_else(|| {
                let ir = tel.thought_ir.clone().unwrap_or_else(|| {
                    engine.build_thought_ir(
                        &tel,
                        trimmed,
                        engine.discourse_memory().current_speaker().map(|(id, _)| *id),
                    )
                });
                neuroaxis_core::TurnSpeechPlan {
                    steps: vec![
                        neuroaxis_core::ThoughtStepAction::Speak(
                            neuroaxis_core::SpeakIntent::from_thought_ir(&ir),
                        ),
                        neuroaxis_core::ThoughtStepAction::Yield,
                    ],
                }
            });
            if show_thought_ir {
                for it in plan.speak_intents() {
                    println!("  [SpeakIntent] {}", it.to_sexpr());
                }
                if show_thought_ir_json {
                    if let Ok(j) = plan.primary_thought_ir().to_json_pretty() {
                        println!("{j}");
                    }
                }
            }
            let thought = neuroaxis_core::ThoughtState {
                epoch: tel.epoch,
                elapsed_ms: 0,
                step_latency_ms: 0.0,
                preferred_lang: engine.preferred_lang().clone(),
                is_idle: false,
                idle_streak: 0,
                sleep_cycles: engine.sleep_cycles(),
                telemetry: tel.clone(),
                context_state: engine.context_state().to_vec(),
                memory_stats: neuroaxis_core::RuntimeMemoryStats::default(),
            };
            let voice_enabled = enable_voice && !disable_voice;
            if let Some(ref realizer) = broca_realizer {
                let mut parts: Vec<String> = Vec::new();
                let mut last_ut: Option<neuroaxis_workspace::RealizedUtterance> = None;
                let mut on_sent = |idx: usize, _intent: &neuroaxis_core::SpeakIntent, ut: &neuroaxis_workspace::RealizedUtterance| {
                    let fb = ut
                        .fallback_reason
                        .as_deref()
                        .map(|r| format!(" [fallback: {r}]"))
                        .unwrap_or_default();
                    if idx == 0 {
                        print!("  [Broca/{:?} {:.0}ms]{fb}: {}", ut.backend, ut.latency_ms, ut.text);
                    } else {
                        print!(" {}", ut.text);
                    }
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    if !ut.faithfulness.faithful {
                        println!(
                            "\n  [Faithfulness WARN]: {}",
                            ut.faithfulness.warnings.join("; ")
                        );
                    }
                    if !ut.text.trim().is_empty() {
                        parts.push(ut.text.trim().to_string());
                        if voice_enabled && voice_synth.is_some() {
                            speak_chat_reply(
                                voice_synth.as_ref(),
                                &engine,
                                &session_dir,
                                &thought,
                                ut.text.trim(),
                                true,
                            );
                        }
                    }
                    last_ut = Some(ut.clone());
                };
                let plan_is_direct_ack = plan.speak_intents().any(|it| {
                    matches!(
                        it.act,
                        neuroaxis_core::SpeakAct::AcknowledgeTeach
                            | neuroaxis_core::SpeakAct::AcknowledgeCorrection
                    )
                });
                let stream_res = if engine.discourse_director().is_some()
                    && !plan_is_direct_ack
                    && engine.last_qa_result().is_some()
                {
                    neuroaxis_workspace::plan_and_realize_turn_reentrant_readonly(
                        &engine,
                        &thought,
                        trimmed,
                        None,
                        None,
                        None,
                        realizer.as_ref(),
                        &mut on_sent,
                    )
                    .map(|inter| inter.utterances)
                } else {
                    realizer.realize_speak_plan_streaming(&plan, &mut on_sent)
                };
                match stream_res {
                    Ok(_) => {
                        println!();
                        if let Some(mut u) = last_ut {
                            u.text = parts.join(" ");
                            broca_utterance = Some(u);
                        }
                    }
                    Err(e) => {
                        println!("  [Broca ERROR]: {e}");
                    }
                }
            }
            // Preserves Option 2 zero-memory-write isolation: never calls
            // `engine.record_verified_dialogue_turn` for `broca_realizer` utterances.
            let mut spoken_reply =
                select_chat_spoken_reply(broca_utterance.as_ref(), &tel.actions);
            let mut already_voiced = voice_enabled && voice_synth.is_some() && broca_utterance.is_some();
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
                    if !out.text.trim().is_empty() {
                        spoken_reply = Some(out.text.clone());
                        already_voiced = false;
                    }
                }
            }
            if !already_voiced {
                if let Some(ref reply_txt) = spoken_reply {
                    speak_chat_reply(
                        voice_synth.as_ref(),
                        &engine,
                        &session_dir,
                        &thought,
                        reply_txt,
                        voice_enabled,
                    );
                }
            }
            if let Some(ref mut iv) = inner_voice_loop {
                iv.output_mut().observe_external_stimulus();
                if let Ok(chain) = iv.maybe_reflect_chain(&mut engine, &thought, 3) {
                    for (utt, iv_tel) in chain {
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
    talker_endpoint: Option<neuroaxis_workspace::LlmTalkerEndpoint>,
    broca_endpoint: Option<neuroaxis_workspace::LocalBrocaEndpoint>,
    mut show_thought_ir: bool,
    show_thought_ir_json: bool,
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
        neuroaxis_workspace::LlmTalkerBridge::new(neuroaxis_workspace::LlmTalkerConfig {
            endpoint: ep,
            ..neuroaxis_workspace::LlmTalkerConfig::default()
        })
    });
    let mut broca_realizer = broca_endpoint.clone().map(|ep| {
        neuroaxis_workspace::LocalBrocaRealizer::new(
            neuroaxis_workspace::LocalBrocaConfig::for_endpoint(ep),
        )
    });

    println!(
        "Attached to `neuroaxis daemon` at {} | Core={:?}({}s,{:?}) | Realizer={} | Voice={} | Encoders(vision={}, audio={}, cam_bind={}, speech_stream={}) | session={} | epoch={} | concepts={} | sleep_cycles={} | pending_jobs={} | talker={} | rss={:.1}MiB | vram={:.2}MiB",
        socket_path.display(),
        status.engine.workspace_profile,
        status.engine.num_slots,
        status.engine.execution_mode,
        status.enable_realizer || status.engine.has_code_realizer,
        if status.voice_backend.is_empty() { "off" } else { status.voice_backend.as_str() },
        perceptual_encoders.has_vision(),
        perceptual_encoders.has_audio(),
        perceptual_encoders.has_vision_bind(),
        perceptual_encoders.has_speech_stream(),
        status.session_dir,
        status.engine.epoch,
        status.engine.concepts,
        status.engine.sleep_cycles,
        status.pending_jobs,
        talker_endpoint
            .as_ref()
            .map(|e| e.describe())
            .unwrap_or_else(|| "none (Broca v2)".to_string()),
        status.rss_mib,
        status.engine.vram_mib,
    );
    println!(
        "ThoughtIR: {} | Broca realizer: {}",
        if show_thought_ir { "ON" } else { "OFF" },
        broca_realizer
            .as_ref()
            .map(|r| r.config().endpoint.describe())
            .unwrap_or_else(|| "OFF (use --broca-url, NEUROAXIS_BROCA_URL, or /broca <URL> [MODEL])".to_string()),
    );
    print_chat_help();
    println!();

    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();

    loop {
        print!("neuroaxis@{socket}[{lang}]> ", socket = socket_path.file_name().and_then(|s| s.to_str()).unwrap_or("daemon"), lang = cur_lang);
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
        if trimmed == "/thought-ir" || trimmed.starts_with("/thought-ir ") {
            let arg = trimmed.strip_prefix("/thought-ir").unwrap_or("").trim();
            show_thought_ir = match arg {
                "on" | "1" | "true" => true,
                "off" | "0" | "false" => false,
                _ => !show_thought_ir,
            };
            println!(
                "ThoughtIR readout: {}",
                if show_thought_ir { "ON" } else { "OFF" }
            );
            continue;
        }
        if trimmed == "/broca" || trimmed.starts_with("/broca ") {
            let rest = trimmed.strip_prefix("/broca").unwrap_or("").trim();
            if rest.is_empty() {
                match &broca_realizer {
                    Some(r) => println!("Broca realizer: ON ({})", r.config().endpoint.describe()),
                    None => println!("Broca realizer: OFF (ThoughtIR-only; use `/broca <LOCAL_URL> [MODEL]`)"),
                }
            } else if matches!(rest.to_ascii_lowercase().as_str(), "off" | "0" | "false") {
                broca_realizer = None;
                println!("Broca realizer: OFF (emitting ThoughtIR only)");
            } else {
                let mut parts = rest.split_whitespace();
                let url = parts.next().unwrap_or("");
                let model = parts.next().unwrap_or("local-broca");
                match neuroaxis_workspace::LocalBrocaEndpoint::parse_local_spec(url, model) {
                    Ok(ep) => {
                        println!("Broca realizer: ON ({})", ep.describe());
                        broca_realizer = Some(neuroaxis_workspace::LocalBrocaRealizer::new(
                            neuroaxis_workspace::LocalBrocaConfig::for_endpoint(ep),
                        ));
                    }
                    Err(err) => println!("Broca realizer error: {err}"),
                }
            }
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
                    let cs = e.code_realizer_stats;
                    println!(
                        "Daemon Realizer: {} | code={} (pass={}/{}, mean={:.1}ms) | Core={}({}s,{:?},T={}) | JEPA-1={} (ticks={})",
                        st.enable_realizer,
                        e.has_code_realizer,
                        cs.passed_count,
                        cs.syntheses_run + cs.repairs_run,
                        cs.mean_ms,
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
                println!("Usage: /sense <audio|sensor|motor|tactile|vision> <f1 f2 ...>");
                continue;
            };
            let vals: Vec<f32> = toks.filter_map(|s| s.parse::<f32>().ok()).collect();
            if vals.is_empty() {
                println!("Provide numeric feature values after modality name.");
                continue;
            }
            match encode_chat_sense_frame(kind, &vals, dim) {
                Ok(frame) => {
                    let t = client
                        .step_and_wait(SensoryInput::PerceptualFrame(frame))
                        .map_err(|e| format!("sense error: {e}"))?;
                    print_telemetry(&t.telemetry);
                }
                Err(msg) => println!("{msg}"),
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
            .step_paragraph_and_wait(cur_lang.clone(), trimmed.to_string())
            .map_err(|e| format!("step failed: {e}"))?;
        print_telemetry(&t.telemetry);
        if show_thought_ir || broca_realizer.is_some() {
            if let Some(ref plan) = t.telemetry.turn_speech_plan {
                if show_thought_ir {
                    for (idx, intent) in plan.speak_intents().enumerate() {
                        println!("  [SpeakIntent {idx}] {}", intent.to_sexpr());
                        if show_thought_ir_json {
                            if let Ok(j) = serde_json::to_string_pretty(intent) {
                                println!("{j}");
                            }
                        }
                    }
                }
                if let Some(ref realizer) = broca_realizer {
                    use neuroaxis_workspace::ThoughtIrRealizer;
                    let mut stream_err = None;
                    let res = realizer.realize_speak_plan_streaming(
                        plan,
                        &mut |idx, _intent, ut| {
                            let fb = ut
                                .fallback_reason
                                .as_deref()
                                .map(|r| format!(" [fallback: {r}]"))
                                .unwrap_or_default();
                            if idx == 0 {
                                print!(
                                    "  [Broca/{:?} {:.0}ms]{fb}: {}",
                                    ut.backend, ut.latency_ms, ut.text
                                );
                            } else {
                                print!(" {}", ut.text);
                            }
                            let _ = std::io::Write::flush(&mut std::io::stdout());
                            if !ut.faithfulness.faithful {
                                println!(
                                    "\n  [Faithfulness WARN]: {}",
                                    ut.faithfulness.warnings.join("; ")
                                );
                            }
                        },
                    );
                    if let Err(e) = res {
                        stream_err = Some(e);
                    } else {
                        println!();
                    }
                    if let Some(e) = stream_err {
                        println!("  [Broca ERROR]: {e}");
                    }
                }
            } else if let Some(ref ir) = t.telemetry.thought_ir {
                if show_thought_ir {
                    println!("  [ThoughtIR] {}", ir.to_sexpr());
                    if show_thought_ir_json {
                        if let Ok(j) = ir.to_json_pretty() {
                            println!("{j}");
                        }
                    }
                }
                if let Some(ref realizer) = broca_realizer {
                    use neuroaxis_workspace::ThoughtIrRealizer;
                    match realizer.realize(ir) {
                        Ok(ut) => {
                            let fb = ut
                                .fallback_reason
                                .as_deref()
                                .map(|r| format!(" [fallback: {r}]"))
                                .unwrap_or_default();
                            println!(
                                "  [Broca/{:?} {:.0}ms]{fb}: {}",
                                ut.backend, ut.latency_ms, ut.text
                            );
                            if !ut.faithfulness.faithful {
                                println!(
                                    "  [Faithfulness WARN]: {}",
                                    ut.faithfulness.warnings.join("; ")
                                );
                            }
                        }
                        Err(e) => {
                            println!("  [Broca ERROR]: {e}");
                        }
                    }
                }
            } else if show_thought_ir {
                println!("  [ThoughtIR] (none emitted for this tick)");
            }
        }
        if let Ok(Some(voc)) = client.latest_vocoder_output() {
            if voc.epoch == t.telemetry.epoch && !voc.text.trim().is_empty() {
                let fb = voc
                    .fallback_reason
                    .as_deref()
                    .map(|r| format!(" [fallback: {r}]"))
                    .unwrap_or_default();
                let tag = match voc.source {
                    neuroaxis_core::TalkerSource::NativeVocoder => "vocoder",
                    _ => "broca",
                };
                println!("  [{tag} {:.0}ms]{fb}: {}", voc.latency_ms, voc.text);
            }
        }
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

    println!("Detached from neuroaxis daemon (background service continues running).");
    Ok(())
}


pub(crate) fn run_eval(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::{EvalConfig, EvalReport, run_cognitive_eval};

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
        .unwrap_or_else(|| neuroaxis_ingest::resolve_eval_dir(&data_root));
    let checkpoints_dir = parse_string_flag(args, "--checkpoints-dir")?.map(PathBuf::from);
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

    let (device, adapter_desc) = init_gpu_device()?;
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
        text_multiview: !args.iter().any(|a| a == "--no-text-multiview"),
        use_sense_head: if args.iter().any(|a| a == "--sense-head") {
            true
        } else if args.iter().any(|a| a == "--no-sense-head") {
            false
        } else {
            EvalConfig::default().use_sense_head
        },
        plan_steps,
        data_root: data_root.clone(),
        benchmarks_dir,
        checkpoints_dir,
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
        report.comparative_leaderboard = neuroaxis_workspace::build_comparative_leaderboard(&report);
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
) -> Result<neuroaxis_workspace::MujocoEvalStats, String> {
    #[cfg(feature = "mujoco")]
    {
        use neuroaxis_mujoco::{DmControlBenchConfig, MujocoTaskKind};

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

        let _ = data_root;
        let cfg = DmControlBenchConfig {
            tasks,
            train_episodes,
            eval_episodes,
            episode_steps: 1000,
            enable_eval_camera: enable_camera,
            seed: 42,
        };
        neuroaxis_mujoco::run_dmcontrol_benchmark(&cfg)
            .map_err(|e| format!("MuJoCo DMControl benchmark failed: {e}"))
    }

    #[cfg(not(feature = "mujoco"))]
    {
        use std::process::Command;

        let task_csv: Option<String> = if let Some(raw) = tasks_raw {
            let parts: Vec<&str> = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if parts.is_empty() {
                return Err("--mujoco-tasks cannot be empty".to_string());
            }
            Some(parts.join(","))
        } else {
            None
        };

        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("neuroaxis-mujoco"));
            }
        }
        candidates.push(PathBuf::from("target/release/neuroaxis-mujoco"));
        candidates.push(PathBuf::from("target/debug/neuroaxis-mujoco"));

        let bin_path = candidates.into_iter().find(|p| p.is_file()).ok_or_else(|| {
            "neuroaxis-cli was built without `--features mujoco` and no sibling `neuroaxis-mujoco` binary was found. \
             Build either `cargo build --release --offline -p neuroaxis-cli --features mujoco` or \
             `cargo build --release --offline -p neuroaxis-mujoco --features mujoco` with `MUJOCO_DYNAMIC_LINK_DIR` set."
                .to_string()
        })?;

        let tmp_json = std::env::temp_dir().join(format!(
            "neuroaxis_mujoco_eval_{}.json",
            std::process::id()
        ));
        let mut cmd = Command::new(&bin_path);
        cmd.arg("bench");
        if let Some(csv) = task_csv {
            cmd.arg("--tasks").arg(csv);
        }
        cmd.arg("--train-episodes")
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
        serde_json::from_slice::<neuroaxis_workspace::MujocoEvalStats>(&bytes)
            .map_err(|e| format!("failed parsing MujocoEvalStats JSON: {e}"))
    }
}


pub(crate) fn run_ui(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::{WebCockpitConfig, WebCockpitHandle};

    let bind_addr = parse_string_flag(args, "--bind")?
        .unwrap_or_else(|| "127.0.0.1:7878".to_string());
    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/sessions/live"));
    let socket_path = parse_string_flag(args, "--socket")?
        .map(PathBuf::from)
        .unwrap_or_else(|| session_dir.join("neuroaxis.sock"));
    let duration_secs = parse_usize_flag(args, "--duration-secs", 0)?;

    let cfg = WebCockpitConfig {
        bind_addr,
        socket_path: socket_path.clone(),
        session_dir: session_dir.clone(),
        history_capacity: 120,
    };
    let cockpit = WebCockpitHandle::start(cfg).map_err(|e| e.to_string())?;
    println!("=== Neuroaxis Zero-GPU Web Thinking-Flow Cockpit (M35, D-015) ===");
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


/// Milestone 46: End-to-End Autonomous Live Soak Certification (`>= 2,000` epochs exercising
/// `NeuroaxisDaemon` + zero-GPU `WebCockpit` HTTP/SSE + `50 Hz` `System1Runtime` + 3-plane audio/mic
/// + `AudioSpeechDecoder` + interleaved multimodal curriculum + multi-sleep + WAL reload).
pub(crate) fn run_soak_live(args: &[String]) -> Result<(), String> {
    use std::io::{BufReader, Read};
    use std::net::TcpStream;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;

    use neuroaxis_workspace::{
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
    let disable_realizer = args.iter().any(|a| a == "--no-realizer");
    let unthrottled = args.iter().any(|a| a == "--unthrottled") || target_epochs >= 10_000;

    let data_root = default_data_root();
    let datasets_dir = neuroaxis_ingest::resolve_train_dir(&data_root);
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

    let root = std::env::temp_dir().join(format!("neuroaxis_m46_soak_live_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let session_dir = root.join("session");
    let sock_path = root.join("neuroaxis.sock");
    fs::create_dir_all(&session_dir).map_err(|e| format!("mkdir session: {e}"))?;

    println!(
        "=== Milestone 46/61: End-to-End Autonomous Live Soak Certification (target_epochs={target_epochs}, items/src={items_per_source}, realizer={}, unthrottled={unthrottled}) ===",
        !disable_realizer
    );
    let (device, adapter_desc) = init_gpu_device()?;
    print_hardware_report(&adapter_desc);

    let t_start = Instant::now();
    let (mut engine, _) = load_engine_for_session(&session_dir, starter, max_concepts, device)?;
    engine.memory_mut().set_max_episodes(ring_cap);
    engine.memory_mut().set_cold_archive_path(Some(
        neuroaxis_memory::ColdEpisodeArchive::archive_path(&session_dir),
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
        cfg.wal_config = neuroaxis_memory::WalConfig {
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
    cfg.enable_realizer = !disable_realizer;
    cfg.enable_agent_commands = true;
    cfg.max_epochs = Some(target_epochs);
    cfg.exit_when_queue_empty = false;

    let daemon = NeuroaxisDaemon::start(engine, cfg, jobs)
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
    if !html_hdr.starts_with("HTTP/1.1 200 OK") || !html_body.contains("NEUROAXIS THINKING-FLOW COCKPIT")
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
        .name("neuroaxis-m46-sse".to_string())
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
    let mut code_probe_ok = disable_realizer;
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
                    ipc.run_sandboxed_command("echo", &["neuroaxis_m46_soak".to_string()])
                {
                    cmd_allow_ok = res_ok.allowed && res_ok.stdout.trim() == "neuroaxis_m46_soak";
                }
                if let Ok(res_bad) =
                    ipc.run_sandboxed_command("rm", &["-rf".to_string(), "/".to_string()])
                {
                    cmd_block_ok = !res_bad.allowed;
                }
            }
            if next_probe_idx == 2 && !disable_realizer {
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
    let (dev2, _) = init_gpu_device()?;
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


/// `M77`: System-1-only reflex loop on CPU (no System 2, no GPU device); NMIs go to a local sink.
pub(crate) fn run_reactive(args: &[String]) -> Result<(), String> {
    use neuroaxis_workspace::reactive::{ReactiveConfig, ReactiveScript, run_reactive};

    let session_dir = parse_string_flag(args, "--session")?
        .map(PathBuf::from)
        .unwrap_or_else(|| default_data_root().join("sessions").join("live"));
    let script = ReactiveScript::parse(
        parse_string_flag(args, "--script")?.as_deref().unwrap_or("clean"),
    )
    .map_err(|e| e.to_string())?;
    let cfg = ReactiveConfig {
        session_dir,
        seconds: parse_f32_flag(args, "--seconds", 10.0)?,
        tick_hz: parse_f32_flag(args, "--hz", 50.0)?,
        script,
    };
    let r = run_reactive(&cfg).map_err(|e| e.to_string())?;
    println!(
        "reactive session={} script={:?} observations={} weights_unchanged={}",
        cfg.session_dir.display(),
        cfg.script,
        r.observations_sent,
        r.weights_unchanged
    );
    println!(
        "s1_skill skill={} ticks={} p50_us={:.1} p99_us={:.1} mean_latency_us={:.2} max_latency_us={} safety_interventions={}",
        r.s1.active_skill.as_deref().unwrap_or("-"),
        r.s1.s1_ticks,
        r.s1_p50_us.unwrap_or(f64::NAN),
        r.s1_p99_us.unwrap_or(f64::NAN),
        r.s1.s1_mean_latency_us,
        r.s1.s1_max_latency_us,
        r.s1.safety_interventions
    );
    match &r.jepa1 {
        Some(j) => println!(
            "jepa1 ticks={} mean_tick_ms={:.4} max_tick_ms={:.4} active_params={} experts={}",
            j.ticks, j.mean_tick_ms, j.max_tick_ms, j.active_params_per_tick, j.expert_count
        ),
        None => println!("jepa1 off (no non-empty jepa1_bank.json in session)"),
    }
    println!("nmis total={} by_reason={:?}", r.total_nmis(), r.nmis_by_reason);
    if !r.weights_unchanged {
        return Err("weights changed during a reactive run (read-only invariant broken)".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::select_chat_spoken_reply;
    use neuroaxis_core::{CognitiveAction, LanguageTag};
    use neuroaxis_workspace::{FaithfulnessReport, RealizedUtterance, ThoughtRealizerBackend};

    #[test]
    fn m126_chat_spoken_reply_prefers_broca_realizer_and_skips_debug_sexpr() {
        let ok_report = FaithfulnessReport {
            faithful: true,
            polarity_ok: true,
            missing_spans: Vec::new(),
            extra_entities: Vec::new(),
            warnings: Vec::new(),
        };
        let actions = vec![CognitiveAction::EmitConceptualResponse {
            summary: "RAW_SUMMARY_FALLBACK".to_string(),
            active_concepts: Vec::new(),
        }];
        let broca_ok = RealizedUtterance {
            text: "  Granite is a hard rock.  ".to_string(),
            language: LanguageTag::en(),
            backend: ThoughtRealizerBackend::LocalBrocaLlm,
            latency_ms: 12.0,
            faithfulness: ok_report.clone(),
            fallback_reason: None,
        };
        assert_eq!(
            select_chat_spoken_reply(Some(&broca_ok), &actions).as_deref(),
            Some("Granite is a hard rock.")
        );

        let broca_debug = RealizedUtterance {
            text: "(answer (concept granite))".to_string(),
            language: LanguageTag::en(),
            backend: ThoughtRealizerBackend::DebugSexpr,
            latency_ms: 0.1,
            faithfulness: ok_report,
            fallback_reason: Some("local_broca_offline".to_string()),
        };
        assert_eq!(
            select_chat_spoken_reply(Some(&broca_debug), &actions).as_deref(),
            Some("RAW_SUMMARY_FALLBACK")
        );

        assert_eq!(
            select_chat_spoken_reply(None, &actions).as_deref(),
            Some("RAW_SUMMARY_FALLBACK")
        );
    }
}
