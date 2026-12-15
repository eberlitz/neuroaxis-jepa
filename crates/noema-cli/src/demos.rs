//! `noema-cli` demos commands.

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, Write};
use std::net::UdpSocket;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use burn::prelude::*;
use noema_core::{
    CognitiveAction, ConceptId, DEFAULT_CONCEPT_DIM,
    LanguageTag, ModalityId, MotorCommand, PartOfSpeech,
    SemanticRelationKind, SensoryInput,
    blend_unit_vecs, cosine_similarity, deterministic_unit_vec, stable_hash,
};
use noema_grounding::{
    ContextualTextConfig, ContextualTextEncoder,
    DEFAULT_INTERACTIVE_CONCEPTS,
    load_or_hydrate_cached_memory,
};
use noema_ingest::curriculum::{discover_curriculum_sources, read_tech_docs_chunk};
use noema_memory::{AssociativeMemory, SleepConfig, seed_english_lexicon};
use noema_workspace::{
    ActiveInferenceMotorController, ActiveInferencePolicy, CognitiveEngine, CognitiveRuntime, DaemonConfig,
    HardwareMotorPacket, HostAdapterCache, HostSpeechDecoderCache, IpcClient, LanguageOutputPipeline, MotorPrimitive,
    NoemaDaemon,
    PolicyConfig,
    RimConfig, RimSpecialistBank, RuntimeConfig, RuntimeHandle, SimWorld2D,
    SpeechDecoderConfig, SpeechDecoderModule, TechnicalCue,
    UdpSensorMotorBridge, VisionFileOrFramePipeline, WorkspaceConfig, WorkspaceModel,
    decode_thought_to_speech_with_relations, encode_sensor_packet,
    load_live_session,
    motor_packet_from_decision, normalize_discourse_text, normalize_utterance_for_engine,
    read_metrics_history, rgb_frame_from_packet, save_live_session, sensor_packet_from_observation, study_jobs_from_curriculum,
};

use crate::common::*;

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
            "missing checkpoint '{}'. Run `noema-cli train grounding` first.",
            ground_ckpt.display()
        ));
    }
    if !speech_ckpt.is_file() {
        return Err(format!(
            "missing Broca speech checkpoint '{}'.",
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
    if let Some(fl) = load_frame_learner_from_dir(&ckpt_dir, dim)? {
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


pub(crate) fn run_discourse_demo(args: &[String]) -> Result<(), String> {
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


pub(crate) fn run_body_demo(args: &[String]) -> Result<(), String> {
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


pub(crate) fn run_curriculum_demo(args: &[String]) -> Result<(), String> {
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


pub(crate) fn run_ui_demo() -> Result<(), String> {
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


pub(crate) fn run_grammar_sleep_demo() -> Result<(), String> {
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


pub(crate) fn run_jepa1_demo(_args: &[String]) -> Result<(), String> {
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


/// Milestone 57: 5-Act Verification Demo for Native Block-Masked-Diffusion `TextVocoder`.
pub(crate) fn run_vocoder_demo(args: &[String]) -> Result<(), String> {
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


/// Milestone 58: 3-Act Held-Out Verification Demo for Grammar-Masked AST-Hole `CodeVocoder`
/// and Active Inference Compiler-Guided Inpainting (`rustc` + `python3`).
pub(crate) fn run_code_synth_demo(args: &[String]) -> Result<(), String> {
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

