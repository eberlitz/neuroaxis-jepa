//! `neuroaxis-mujoco`: Isolated 3D MuJoCo physics embodiment & DMControl benchmark bridge for `neuroaxis`.
//!
//! Keeps all MuJoCo C-FFI bindings behind the optional `mujoco` feature so the core `neuroaxis`
//! crates (`neuroaxis-core`, `neuroaxis-memory`, `neuroaxis-ingest`, `neuroaxis-grounding`, `neuroaxis-workspace`)
//! remain 100% pure Rust with zero physics/FFI dependencies.

pub mod bench;
pub mod cognitive_bridge;
pub mod controller;
pub mod gpu_sac;
pub mod playground;
pub mod rewards;
pub mod scenes;
pub mod world_planner;

#[cfg(feature = "mujoco")]
pub mod sim;

pub use bench::{DmControlBenchConfig, published_baselines_for_task, run_dmcontrol_benchmark};
pub use cognitive_bridge::{
    PhysicalAffectCues, StateToJepaBridge, action_to_s1_demo, compute_physical_affect_cues,
    obs_to_s1_observation,
};
pub use controller::{MujocoAgentReport, MujocoForwardModel};
#[cfg(feature = "mujoco")]
pub use controller::run_mujoco_demo_episode;
pub use playground::{
    PLAYGROUND_MJCF, PlaygroundBodyPose, PlaygroundExportPair, PlaygroundReport, PlaygroundState,
    extract_causal_events, extract_spatial_predicates, is_occluded_by_aabb,
    run_physics_playground_demo,
};
pub use rewards::{
    DEFAULT_VALUE_AT_MARGIN, SigmoidKind, reward_cartpole_swingup, reward_point_mass_easy,
    reward_reacher_easy, reward_walker_walk, tolerance,
};
pub use scenes::{
    DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH, MujocoCameraExtrinsics, MujocoError,
    MujocoObservation, MujocoTaskKind, build_electrical_config, obs_to_sensor_channels,
    obs_to_world_state,
};
#[cfg(feature = "mujoco")]
pub use sim::MujocoEnv;
pub use gpu_sac::{BurnDistributionalSac, HostActorCache, SAC_HIDDEN, select_gpu_or_flex_device};
pub use world_planner::{Mlp2, OnlineWorldModel, Transition};

#[cfg(all(test, feature = "mujoco"))]
mod integration_tests {
    use super::*;
    use neuroaxis_core::DEFAULT_CONCEPT_DIM;
    use neuroaxis_workspace::ElectricalSignalDecoder;

    #[test]
    fn mujoco_point_mass_physics_and_camera_step_cleanly() {
        let mut env = MujocoEnv::new(MujocoTaskKind::PointMass, true).expect("load point_mass");
        assert_eq!(env.actuator_count(), 2);
        let obs0 = env.observe().expect("initial obs");
        assert!(obs0.distance_to_target > 0.05);
        assert!(obs0.distance_to_target.is_finite());

        if env.has_camera() {
            let rgb = obs0.rgb_frame.as_ref().expect("128x128 rgb frame");
            assert_eq!(rgb.width, DEFAULT_CAMERA_WIDTH);
            assert_eq!(rgb.height, DEFAULT_CAMERA_HEIGHT);
            assert_eq!(rgb.rgb.len(), (128 * 128 * 3) as usize);
            let non_zero = rgb.rgb.iter().filter(|&&b| b > 0).count();
            assert!(non_zero > 100, "expected non-blank rendered EGL frame");
        }

        env.apply_controls(&[0.8, 0.8]);
        let obs1 = env.step_physics().expect("step physics");
        assert!(obs1.sim_time > obs0.sim_time);
        assert!(obs1.distance_to_target < obs0.distance_to_target);

        let sensory = env
            .build_sensory_input(&obs1, DEFAULT_CONCEPT_DIM)
            .expect("encode sensory input");
        assert!(matches!(
            sensory,
            neuroaxis_core::SensoryInput::MultiFrame(_) | neuroaxis_core::SensoryInput::PerceptualFrame(_)
        ));
    }

    #[test]
    fn mujoco_electrical_safe_idle_forces_zero_torques() {
        let mut env = MujocoEnv::new(MujocoTaskKind::Reacher, false).expect("load reacher");
        let mut dec = ElectricalSignalDecoder::new(build_electrical_config(MujocoTaskKind::Reacher));

        env.apply_controls(&[0.9, -0.7]);
        assert!(env.max_abs_ctrl() > 0.5);

        let idle_frame = dec.decode_latent(1, &[0.5; 16], &[0.5; 16], true);
        assert!(idle_frame.safe_idle_cutoff);
        env.apply_electrical_frame(&idle_frame);
        assert_eq!(env.max_abs_ctrl(), 0.0);
    }

    #[test]
    fn mujoco_demo_episode_approaches_target_and_enforces_sleep_cutoff() {
        let report =
            run_mujoco_demo_episode(MujocoTaskKind::PointMass, 50, true).expect("demo episode");
        assert!(report.all_finite);
        assert!(
            report.sleep_cycles >= 1,
            "expected >= 1 sleep cycle, got {}",
            report.sleep_cycles
        );
        assert!(report.safe_idle_cutoffs >= 1);
        assert_eq!(report.max_sleep_abs_torque, 0.0);
        assert!(
            report.min_distance < report.initial_distance,
            "expected agent to approach target: init={} min={}",
            report.initial_distance,
            report.min_distance
        );
        assert!(report.jepa_steps >= 20);
        assert!(report.jepa_quasimetric_coupled);
        assert!(report.s1_skill_compiled, "expected S2->S1 skill compiled");
        assert!(report.s1_weights_immutable, "S1 weights must be strictly read-only");
        assert!(report.s1_ticks >= 3, "expected live 50 Hz S1 ticks, got {}", report.s1_ticks);
        assert!(report.s1_nmi_count >= 1, "expected live S1->S2 NMI on disturbance");
        assert!(report.s2_takeovers >= 1, "expected S2 takeover on NMI");
    }

    #[test]
    fn mujoco_physics_playground_grounds_spatial_causal_qa_and_amie_schemas() {
        let rep = run_physics_playground_demo(true, None, None).expect("playground demo");
        assert!(rep.all_finite);
        assert_eq!(rep.scenarios_completed, 5);
        assert!(rep.sphere_entered_tray, "expected sphere to enter tray");
        assert!(rep.wall_blocked_sphere, "expected wall to physically block sphere");
        assert!(rep.sphere_occluded_by_wall, "expected 3D ray-AABB wall occlusion");
        assert!(
            rep.marble_fell_after_support_removed,
            "expected marble to fall under gravity after pedestal knocked away"
        );
        assert!(rep.ramp_gravity_rolled, "expected sphere to roll down ramp under gravity");
        assert!(rep.sleep_cycles >= 1);
        assert_eq!(rep.max_sleep_abs_torque, 0.0);
        assert!(
            rep.qa_hits >= 5,
            "expected grounded spatial/causal QA >= 5/{}, got {}: {:?}",
            rep.qa_total,
            rep.qa_hits,
            rep.qa_trace
        );
        assert!(rep.schemas_induced >= 1, "expected >= 1 AMIE+ schema induced");
        assert!(rep.unseen_2hop_hit, "expected unseen 2-hop schema prediction hit");
        assert!(
            rep.counterfactual_support_necessary,
            "expected do() counterfactual to confirm necessary causal mediator"
        );
    }

    #[test]
    fn all_mujoco_tasks_step_render_ego_cam_and_handle_zero_motion_delta() {
        for task in MujocoTaskKind::all_tasks() {
            let mut env = MujocoEnv::new(task, true).expect("load task");
            env.reset_dmcontrol(42);
            let obs0 = env.observe().expect("obs0");
            assert!(obs0.distance_to_target.is_finite());
            assert!(obs0.dmcontrol_reward.is_finite());
            assert!((0.0..=1.0).contains(&obs0.dmcontrol_reward));
            match task {
                MujocoTaskKind::CartPole => {
                    assert!(
                        obs0.pole_cos < -0.95 && obs0.dmcontrol_reward < 0.05,
                        "expected hanging-down cartpole start: pole_cos={} reward={}",
                        obs0.pole_cos,
                        obs0.dmcontrol_reward
                    );
                }
                MujocoTaskKind::WalkerWalk => {
                    assert!(
                        obs0.torso_upright > 0.90 && obs0.torso_height > 1.15,
                        "expected upright walker start: upright={} height={}",
                        obs0.torso_upright,
                        obs0.torso_height
                    );
                }
                MujocoTaskKind::PointMass => {
                    assert!(
                        obs0.distance_to_target > 0.10 && obs0.dmcontrol_reward < 0.05,
                        "expected away-from-target point_mass start: dist={} reward={}",
                        obs0.distance_to_target,
                        obs0.dmcontrol_reward
                    );
                }
                MujocoTaskKind::Reacher
                | MujocoTaskKind::CheetahRun
                | MujocoTaskKind::HopperHop
                | MujocoTaskKind::QuadrupedWalk => {}
            }
            let ws = obs_to_world_state(&obs0);
            assert!(ws.iter().all(|v| v.is_finite()));

            if env.has_camera() {
                let rgb = obs0.rgb_frame.as_ref().expect("rgb frame");
                assert_eq!(rgb.width, DEFAULT_CAMERA_WIDTH);
                assert_eq!(rgb.height, DEFAULT_CAMERA_HEIGHT);
                let non_zero = rgb.rgb.iter().filter(|&&b| b > 0).count();
                assert!(non_zero > 100, "blank ego_cam frame on {}", task.as_str());
            }

            // Encode the exact same observation twice to exercise the zero-motion-delta path.
            let _ = env
                .build_sensory_input(&obs0, DEFAULT_CONCEPT_DIM)
                .expect("first sensory input");
            let second = env
                .build_sensory_input(&obs0, DEFAULT_CONCEPT_DIM)
                .expect("second identical sensory input");
            if let neuroaxis_core::SensoryInput::MultiFrame(frames) = second {
                for frame in frames {
                    assert_eq!(frame.embedding.len(), DEFAULT_CONCEPT_DIM);
                    assert!(
                        neuroaxis_core::l2_norm(&frame.embedding) > 1e-4,
                        "zero-norm frame emitted for {:?} on {}",
                        frame.modality,
                        task.as_str()
                    );
                }
            }

            let ctrls = vec![0.35; task.actuator_count()];
            let (obs1, r_sum) = env
                .step_dmcontrol_action(&ctrls, task.dmcontrol_action_repeat(), false)
                .expect("dmcontrol step");
            assert!(obs1.sim_time > obs0.sim_time);
            assert!(r_sum.is_finite());
        }
    }

    #[test]
    fn mujoco_jepa1_concurrent_control_and_sleep_cutoff() {
        use std::sync::Arc;
        use std::thread;
        use std::time::Duration;

        use neuroaxis_core::{
            JEPA1_CHUNK_LEN, Jepa1ActionChunk, Jepa1Config, Jepa1ExpertId, Jepa1Observation,
            LanguageTag, NmiReason,
        };
        use neuroaxis_workspace::{
            CognitiveEngine, DaggerRecoveryRecord, Jepa1Runtime, Jepa1SleepCompiler,
            MosaicExpertBank, encode_obs_to_latent,
        };

        let mut env = MujocoEnv::new(MujocoTaskKind::PointMass, false).expect("point_mass");
        env.reset_dmcontrol(17);

        let mut cfg = Jepa1Config::compact_test();
        cfg.action_dim = 2;
        cfg.tick_hz = 50.0;

        // Collect 24 short teacher trajectories toward the target for offline sleep compilation.
        let mut samples = Vec::new();
        let mut obs = env.observe().expect("obs0");
        let mut proto_z = [0.0f32; neuroaxis_core::JEPA1_LATENT_DIM];
        let default_affect = neuroaxis_core::AffectSnapshot::default();
        for step in 0..24 {
            let s1_obs = obs_to_s1_observation(&obs, &default_affect, 0.0, step * 20);
            let j_obs = Jepa1Observation::from_s1(s1_obs);
            let z_t = encode_obs_to_latent(&j_obs);
            if step == 0 {
                proto_z = z_t;
            }
            // Simple proportional teacher pulling toward origin target (0, 0).
            let ax = (-obs.qpos.first().copied().unwrap_or(0.0) * 2.5).clamp(-1.0, 1.0);
            let ay = (-obs.qpos.get(1).copied().unwrap_or(0.0) * 2.5).clamp(-1.0, 1.0);
            let (next_obs, _) = env
                .step_dmcontrol_action(&[ax, ay], MujocoTaskKind::PointMass.dmcontrol_action_repeat(), false)
                .expect("step");
            let next_s1 = obs_to_s1_observation(&next_obs, &default_affect, 0.0, (step + 1) * 20);
            let next_j = Jepa1Observation::from_s1(next_s1);
            let next_z = encode_obs_to_latent(&next_j);
            let mut chunk = Jepa1ActionChunk {
                horizon: JEPA1_CHUNK_LEN,
                action_dim: 2,
                ..Default::default()
            };
            for step_slot in &mut chunk.steps {
                step_slot[0] = ax;
                step_slot[1] = ay;
            }
            samples.push(DaggerRecoveryRecord {
                obs_features: j_obs.sanitized_features(),
                z_t,
                goal_z: next_z,
                target_chunk: chunk,
                next_z,
                expert_id: Jepa1ExpertId::new("point_mass_seek"),
                nmi_reason: NmiReason::Jepa1ForwardErrorSpike,
            });
            obs = next_obs;
        }

        let compiler = Jepa1SleepCompiler::default();
        let goal_z = samples.last().map(|s| s.next_z).unwrap_or(proto_z);
        let expert = compiler.compile_micro_expert(
            Jepa1ExpertId::new("point_mass_seek"),
            &cfg,
            &samples,
            proto_z,
            goal_z,
            1,
            54,
        );
        let mut bank = MosaicExpertBank::new(cfg);
        bank.goal_codebook
            .register_entry("point_mass_target", None, goal_z);
        bank.add_or_replace_expert(expert);

        let handle = Jepa1Runtime::spawn(Arc::new(bank), true).expect("spawn jepa1");

        // Concurrent JEPA-2 deliberation thread answering Q&A while JEPA-1 drives MuJoCo at 50 Hz.
        let qa_thread = thread::spawn(|| {
            use burn::prelude::Device;
            use neuroaxis_core::SensoryInput;
            use neuroaxis_memory::seed_english_lexicon;
            use neuroaxis_workspace::{WorkspaceConfig, WorkspaceModel};

            let dev = Device::flex();
            let ws_cfg = WorkspaceConfig::default();
            let mem = seed_english_lexicon(ws_cfg.dim);
            let mut engine =
                CognitiveEngine::new(WorkspaceModel::new(&ws_cfg, &dev), mem, ws_cfg, dev);
            let en = LanguageTag::en();
            let _ = engine.step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "the cat is in the garden".to_string(),
            });
            let _ = engine.step(SensoryInput::Utterance {
                lang: en.clone(),
                text: "the dog is in the kitchen".to_string(),
            });
            let _ = engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "where is the cat?".to_string(),
                })
                .expect("q1");
            let _ = engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: "where is the dog?".to_string(),
                })
                .expect("q2");
            let ok1 = neuroaxis_workspace::qa::try_answer_memory_query(
                engine.memory(),
                &en,
                "where is the cat?",
            )
            .map(|r| r.answer.to_ascii_lowercase().contains("garden"))
            .unwrap_or(false);
            let ok2 = neuroaxis_workspace::qa::try_answer_memory_query(
                engine.memory(),
                &en,
                "where is the dog?",
            )
            .map(|r| r.answer.to_ascii_lowercase().contains("kitchen"))
            .unwrap_or(false);
            (ok1, ok2)
        });

        env.reset_dmcontrol(17);
        let mut cur = env.observe().expect("reset obs");
        for step in 0..40 {
            let s1 = obs_to_s1_observation(&cur, &default_affect, 0.0, step * 20);
            handle.push_observation(Jepa1Observation::from_s1(s1));
            thread::sleep(Duration::from_millis(5));
            let act = handle
                .latest_output()
                .map(|o| [o.action[0], o.action[1]])
                .unwrap_or([0.0, 0.0]);
            let (next_o, _) = env
                .step_dmcontrol_action(&act, MujocoTaskKind::PointMass.dmcontrol_action_repeat(), false)
                .expect("step");
            cur = next_o;
        }

        let (ok1, ok2) = qa_thread.join().expect("qa join");
        assert!(ok1 && ok2, "JEPA-2 concurrent Q&A failed: ok1={ok1}, ok2={ok2}");

        let tel = handle.telemetry();
        assert!(tel.ticks >= 5, "expected JEPA-1 ticks >= 5, got {}", tel.ticks);
        assert!(tel.weights_immutable_awake, "JEPA-1 weights must stay immutable awake");
        assert!(
            tel.mean_tick_ms <= 1.0,
            "JEPA-1 mean_tick_ms must be <= 1.0 ms, got {:.4} ms",
            tel.mean_tick_ms
        );

        // Enforce 0.0 sleep actuator torque cutoff.
        handle.set_sleeping(true);
        thread::sleep(Duration::from_millis(35));
        let mut max_sleep_abs = 0.0f32;
        if let Some(out) = handle.latest_output() {
            assert!(out.sleep_cutoff_zero);
            for a in out.action {
                max_sleep_abs = max_sleep_abs.max(a.abs());
            }
        }
        assert_eq!(max_sleep_abs, 0.0, "sleep torque cutoff must be exact 0.0");
        handle.shutdown();
    }
}
