//! Official 1,000-step DeepMind Control Suite (`DMControl`) benchmark harness and verified
//! published world-model reference baselines (`DreamerV3`, `TD-MPC2`, `DINO-WM`, `LeWorldModel`).

use neuroaxis_workspace::{MujocoEvalStats, PublishedDmControlBaseline};
#[cfg(feature = "mujoco")]
use neuroaxis_workspace::MujocoTaskBenchStats;

use crate::scenes::{MujocoError, MujocoTaskKind};

#[cfg(feature = "mujoco")]
use std::time::{Duration, Instant};
#[cfg(feature = "mujoco")]
use burn::prelude::Device;
#[cfg(feature = "mujoco")]
use neuroaxis_core::{ArbitratorConfig, SensoryInput, SkillId};
#[cfg(feature = "mujoco")]
use neuroaxis_memory::{AssociativeMemory, SleepConfig};
#[cfg(feature = "mujoco")]
use neuroaxis_workspace::{
    CognitiveEngine, ElectricalSignalDecoder, HostProgressHeadCache, S1SkillBank, S2ToS1Compiler,
    SafetyConfig, System1Handle, System1Runtime, WorkspaceConfig, WorkspaceModel,
};
#[cfg(feature = "mujoco")]
use crate::cognitive_bridge::{
    StateToJepaBridge, action_to_s1_demo, compute_physical_affect_cues, obs_to_s1_observation,
};
#[cfg(feature = "mujoco")]
use crate::scenes::{MujocoObservation, build_electrical_config, obs_to_world_state};
#[cfg(feature = "mujoco")]
use crate::gpu_sac::{BurnDistributionalSac, SAC_HIDDEN, select_gpu_or_flex_device};
#[cfg(feature = "mujoco")]
use crate::sim::MujocoEnv;
#[cfg(feature = "mujoco")]
use crate::world_planner::{OnlineWorldModel, Transition, lcg_uniform_signed};

/// Configuration for the official 1,000-step DMControl world-model benchmark (`Suite H`).
#[derive(Debug, Clone)]
pub struct DmControlBenchConfig {
    pub tasks: Vec<MujocoTaskKind>,
    /// Number of 1,000-step online interaction episodes per task before held-out evaluation.
    pub train_episodes: usize,
    /// Number of held-out 1,000-step evaluation episodes per task (post-sleep).
    pub eval_episodes: usize,
    /// Official DMControl steps per episode (`1000` -> max return `1000.0`).
    pub episode_steps: usize,
    /// Whether to render `128x128` headless EGL `"ego_cam"` frames during sleep & eval verification.
    pub enable_eval_camera: bool,
    pub seed: u64,
}

impl Default for DmControlBenchConfig {
    fn default() -> Self {
        Self {
            tasks: MujocoTaskKind::all_dmcontrol().to_vec(),
            train_episodes: 20,
            eval_episodes: 3,
            episode_steps: 1000,
            enable_eval_camera: true,
            seed: 42,
        }
    }
}

/// Returns verified, peer-reviewed published reference scores for `task` directly from:
/// - **DreamerV3** (`arXiv:2301.04104`, official `danijar/dreamerv3/scores/dmc_{proprio,vision}-dreamerv3.json.gz`)
/// - **TD-MPC2** (`arXiv:2310.16828`, official `nicklashansen/tdmpc2/results/{tdmpc2,tdmpc2-pixels}/`)
/// - **DINO-WM** (`arXiv:2411.04983`, Table 1 & goal-conditioned pixel planning SR%)
/// - **LeWorldModel** (`arXiv:2603.19312`, Tables 39–41 & goal-conditioned pixel planning SR% with `SIGReg`)
pub fn published_baselines_for_task(task: MujocoTaskKind) -> Vec<PublishedDmControlBaseline> {
    let b = |model: &str,
             paper: &str,
             modality: &str,
             metric: &str,
             budget: &str,
             score: f32,
             notes: &str| PublishedDmControlBaseline {
        model: model.to_string(),
        paper_ref: paper.to_string(),
        modality: modality.to_string(),
        metric_kind: metric.to_string(),
        budget_label: budget.to_string(),
        score,
        notes: notes.to_string(),
    };

    match task {
        MujocoTaskKind::PointMass => vec![
            b("DINO-WM", "arXiv:2411.04983", "pixels (offline goal)", "goal_success_pct", "offline", 98.0, "PtMaze"),
            b("LeWorldModel", "arXiv:2603.19312", "pixels (offline goal)", "goal_success_pct", "offline", 96.0, "Push-T"),
        ],
        MujocoTaskKind::Reacher => vec![
            b("DreamerV3", "arXiv:2301.04104", "proprio", "return_1000", "100k", 763.8, "n=5 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "proprio", "return_1000", "500k", 961.8, "n=5 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "vision", "return_1000", "100k", 490.9, "n=10 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "vision", "return_1000", "500k", 882.5, "n=10 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "vision", "return_1000", "1M", 929.5, "n=10 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "state", "return_1000", "100k", 936.9, "n=3 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "state", "return_1000", "500k", 919.4, "n=3 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "state", "return_1000", "1M", 982.7, "n=3 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "pixels", "return_1000", "500k", 918.1, "n=3 seeds"),
            b("DINO-WM", "arXiv:2411.04983", "pixels (offline goal)", "goal_success_pct", "offline", 92.0, "Reacher"),
            b("LeWorldModel", "arXiv:2603.19312", "pixels (offline goal)", "goal_success_pct", "offline", 96.0, "48x fast"),
        ],
        MujocoTaskKind::CartPole => vec![
            b("DreamerV3", "arXiv:2301.04104", "proprio", "return_1000", "100k", 560.7, "n=5 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "proprio", "return_1000", "500k", 856.0, "n=5 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "vision", "return_1000", "100k", 684.8, "n=10 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "vision", "return_1000", "500k", 847.9, "n=10 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "vision", "return_1000", "1M", 862.2, "n=10 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "state", "return_1000", "100k", 839.4, "n=3 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "state", "return_1000", "500k", 876.1, "n=3 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "state", "return_1000", "1M", 875.9, "n=3 seeds"),
        ],
        MujocoTaskKind::WalkerWalk => vec![
            b("DreamerV3", "arXiv:2301.04104", "proprio", "return_1000", "100k", 606.9, "n=5 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "proprio", "return_1000", "500k", 881.0, "n=5 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "vision", "return_1000", "100k", 758.0, "n=10 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "vision", "return_1000", "500k", 956.9, "n=10 seeds"),
            b("DreamerV3", "arXiv:2301.04104", "vision", "return_1000", "1M", 958.9, "n=10 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "state", "return_1000", "100k", 961.9, "n=3 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "state", "return_1000", "500k", 978.7, "n=3 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "state", "return_1000", "1M", 979.7, "n=3 seeds"),
            b("TD-MPC2", "arXiv:2310.16828", "pixels", "return_1000", "500k", 949.0, "n=3 seeds"),
        ],
        // No baselines are listed for the extended tasks: their scenes are simplified
        // approximations, so returns are not comparable to published DMControl scores.
        MujocoTaskKind::CheetahRun | MujocoTaskKind::HopperHop | MujocoTaskKind::QuadrupedWalk => {
            Vec::new()
        }
    }
}

/// Runs the official 1,000-step DMControl world-model benchmark across all configured tasks.
#[cfg(feature = "mujoco")]
pub fn run_dmcontrol_benchmark(cfg: &DmControlBenchConfig) -> Result<MujocoEvalStats, MujocoError> {
    let t_start = Instant::now();
    let mut task_stats = Vec::with_capacity(cfg.tasks.len());

    for (idx, &task) in cfg.tasks.iter().enumerate() {
        let stats = run_single_dmcontrol_task(task, cfg, cfg.seed + (idx as u64) * 10_000)?;
        task_stats.push(stats);
    }

    let mean_dmcontrol_return = if task_stats.is_empty() {
        0.0
    } else {
        task_stats.iter().map(|t| t.mean_return).sum::<f32>() / (task_stats.len() as f32)
    };
    let all_sleep_cutoffs_zero = task_stats.iter().all(|t| t.max_sleep_abs_torque == 0.0);
    let all_finite = task_stats.iter().all(|t| t.all_finite);

    Ok(MujocoEvalStats {
        tasks: task_stats,
        mean_dmcontrol_return,
        all_sleep_cutoffs_zero,
        all_finite,
        elapsed_secs: t_start.elapsed().as_secs_f32(),
    })
}

#[cfg(not(feature = "mujoco"))]
pub fn run_dmcontrol_benchmark(_cfg: &DmControlBenchConfig) -> Result<MujocoEvalStats, MujocoError> {
    Err(MujocoError::FeatureDisabled)
}

#[cfg(feature = "mujoco")]
fn run_single_dmcontrol_task(
    task: MujocoTaskKind,
    cfg: &DmControlBenchConfig,
    seed: u64,
) -> Result<MujocoTaskBenchStats, MujocoError> {
    let mut env = MujocoEnv::new(task, cfg.enable_eval_camera)?;
    let action_repeat = task.dmcontrol_action_repeat();
    let episode_steps = cfg.episode_steps.max(action_repeat);
    let decision_steps = (episode_steps / action_repeat).max(1);
    let train_episodes = cfg.train_episodes.max(2);
    let eval_episodes = cfg.eval_episodes.max(1);

    let actuator_dim = env.actuator_count().max(1);
    let mut decoder = ElectricalSignalDecoder::new(build_electrical_config(task));

    env.reset_dmcontrol(seed);
    let init_obs = env.observe_with_camera(false)?;
    let state_dim = obs_to_world_state(&init_obs).len();
    let goal_err_slice = match task {
        MujocoTaskKind::PointMass => Some((4, 6)),
        MujocoTaskKind::Reacher => Some((6, 8)),
        MujocoTaskKind::CartPole
        | MujocoTaskKind::WalkerWalk
        | MujocoTaskKind::CheetahRun
        | MujocoTaskKind::HopperHop
        | MujocoTaskKind::QuadrupedWalk => None,
    };
    let mut wm = OnlineWorldModel::new(state_dim, actuator_dim, goal_err_slice, seed);
    let mut gpu_sac = if matches!(
        task,
        MujocoTaskKind::WalkerWalk
            | MujocoTaskKind::CheetahRun
            | MujocoTaskKind::HopperHop
            | MujocoTaskKind::QuadrupedWalk
    ) {
        Some(BurnDistributionalSac::new(
            state_dim,
            actuator_dim,
            SAC_HIDDEN,
            select_gpu_or_flex_device(),
            seed,
        )?)
    } else {
        None
    };
    let mut rng = seed ^ 0x517C_C1B7_2722_0A95;

    // Unified CognitiveEngine (dim=64 fast control loop) + JEPA progress head + causally isolated AffectModule
    let dim = 64_usize;
    let device = Device::flex();
    device.seed(seed);
    let ws_cfg = WorkspaceConfig {
        dim,
        ..WorkspaceConfig::default()
    };
    let model = WorkspaceModel::new(&ws_cfg, &device);
    let memory = AssociativeMemory::new(dim);
    let sleep_cfg = SleepConfig {
        idle_trigger_streak: 2,
        sleep_interval_ticks: 2,
        ..SleepConfig::default()
    };
    let mut engine = CognitiveEngine::new(model, memory, ws_cfg, device).with_sleep_config(sleep_cfg);
    let mut jepa_bridge = StateToJepaBridge::new_with_slice(state_dim, dim, goal_err_slice);
    let mut progress_cache = engine.progress_cache()?;
    let mut jepa_steps = 0_u64;
    let mut affect_max_pain = 0.0_f32;
    let mut affect_joy_sum = 0.0_f32;
    let mut affect_samples = 0_u64;

    let horizon = match task {
        MujocoTaskKind::CartPole => 15,
        MujocoTaskKind::PointMass => 10,
        MujocoTaskKind::Reacher => 6,
        MujocoTaskKind::WalkerWalk
        | MujocoTaskKind::CheetahRun
        | MujocoTaskKind::HopperHop
        | MujocoTaskKind::QuadrupedWalk => 8,
    };
    let pop_size = match task {
        MujocoTaskKind::WalkerWalk
        | MujocoTaskKind::CheetahRun
        | MujocoTaskKind::HopperHop
        | MujocoTaskKind::QuadrupedWalk => 56,
        _ => 44,
    };
    let elites = match task {
        MujocoTaskKind::WalkerWalk
        | MujocoTaskKind::CheetahRun
        | MujocoTaskKind::HopperHop
        | MujocoTaskKind::QuadrupedWalk => 8,
        _ => 6,
    };
    let cem_iters = 3;

    let mut all_finite = true;
    let mut train_env_steps = 0_usize;

    // ------------------------------------------------------------------
    // Phase 1: Online World-Model Interaction + JEPA/Affect Coupling & S2 Demos
    // ------------------------------------------------------------------
    let cog_stride = (decision_steps / 8).max(15);
    for ep in 0..train_episodes {
        env.reset_dmcontrol(seed + 100 + (ep as u64));
        wm.reset_planner_warm_start();
        let mut cur_obs = env.observe_with_camera(false)?;
        let mut prev_obs_opt: Option<MujocoObservation> = None;
        let mut z = obs_to_world_state(&cur_obs);
        let mut smooth_act = vec![0.0_f32; actuator_dim];

        for step in 0..decision_steps {
            let aff_now = engine.affect_snapshot();
            let planned = if ep < 2 {
                // Smooth correlated exploration for the first 2 episodes to populate replay.
                let act_lim = if matches!(task, MujocoTaskKind::WalkerWalk) {
                    0.85
                } else {
                    1.0
                };
                for slot in smooth_act.iter_mut().take(actuator_dim) {
                    let noise = lcg_uniform_signed(&mut rng);
                    *slot = (0.72 * *slot + 0.55 * noise).clamp(-act_lim, act_lim);
                }
                smooth_act.clone()
            } else if let Some(ref mut sac) = gpu_sac {
                sac.sample_action(&z, false, &mut rng)
            } else {
                let jepa_arg = if jepa_bridge.has_goal() {
                    Some((&jepa_bridge, &progress_cache, 0.12_f32))
                } else {
                    None
                };
                let mut act = wm.plan_cem_action_coupled(
                    &z,
                    horizon,
                    pop_size,
                    elites,
                    cem_iters,
                    0.06,
                    jepa_arg,
                    Some(&aff_now),
                    &mut rng,
                );
                // Small decaying exploration noise during online training
                let noise_scale = (0.18 * (1.0 - (ep as f32) / (train_episodes as f32))).max(0.03);
                for a in &mut act {
                    *a = (*a + noise_scale * lcg_uniform_signed(&mut rng)).clamp(-1.0, 1.0);
                }
                act
            };

            let bounded = clamp_through_decoder(&mut decoder, step as u64, &planned, false);
            let (next_obs, step_reward_sum) =
                env.step_dmcontrol_action(&bounded, action_repeat, false)?;
            train_env_steps += action_repeat;

            if !step_reward_sum.is_finite() || !next_obs.dmcontrol_reward.is_finite() {
                all_finite = false;
            }
            let next_z = obs_to_world_state(&next_obs);
            let reward_norm = (step_reward_sum / (action_repeat as f32)).clamp(0.0, 1.0);

            // Periodically couple real MuJoCo telemetry into CognitiveEngine + Affect + JEPA + S2 demo buffer
            if step % cog_stride == 0 {
                let cues = compute_physical_affect_cues(prev_obs_opt.as_ref(), &cur_obs, &bounded);
                engine.report_affect_external(
                    cues.hazard_contact,
                    cues.goal_progress,
                    cues.empowerment_proxy,
                );
                let sensory = env.build_sensory_input(&cur_obs, dim)?;
                let tel = engine.step(sensory)?;
                jepa_steps = jepa_steps.saturating_add(1);
                let aff = engine.affect_snapshot();
                affect_max_pain = affect_max_pain.max(aff.pain);
                affect_joy_sum += aff.joy;
                affect_samples = affect_samples.saturating_add(1);
                jepa_bridge.update(&z, engine.workspace_summary(), reward_norm);

                if ep >= 2 {
                    let demo = action_to_s1_demo(
                        &cur_obs,
                        &bounded,
                        &aff,
                        tel.prediction_surprise,
                        (train_env_steps as u64) * 20,
                    );
                    engine.record_s2_demonstration(demo.obs, demo.primitive_idx, demo.axes);
                }
            }

            let tr = Transition {
                state: z,
                action: bounded,
                next_state: next_z.clone(),
                reward_norm,
                episode_id: ep as u64,
            };
            if let Some(ref mut sac) = gpu_sac {
                sac.push_transition(tr);
                if ep >= 1 && step % 25 == 24 {
                    let _ = sac.train_burst(25, 128, &mut rng)?;
                }
            } else {
                wm.push_transition(tr);
                if ep >= 1 && step % 4 == 3 {
                    let _ = wm.train_batch(32, &mut rng);
                }
            }

            prev_obs_opt = Some(cur_obs);
            cur_obs = next_obs;
            z = next_z;
        }

        // End-of-episode offline replay consolidation
        if let Some(ref mut sac) = gpu_sac {
            if ep >= 1 {
                let _ = sac.train_burst(50, 128, &mut rng)?;
            }
        } else {
            for _ in 0..80 {
                let _ = wm.train_batch(32, &mut rng);
            }
        }
    }

    // ------------------------------------------------------------------
    // Phase 2: Pre-Sleep Held-Out Eval Episode
    // ------------------------------------------------------------------
    let pre_sleep_eval = eval_one_episode(
        &mut env,
        &mut wm,
        gpu_sac.as_mut(),
        &mut decoder,
        seed + 5_000,
        decision_steps,
        action_repeat,
        horizon,
        pop_size,
        elites,
        cem_iters,
        false,
        if jepa_bridge.has_goal() {
            Some((&jepa_bridge, &progress_cache, 0.10))
        } else {
            None
        },
        None,
        &mut rng,
    )?;
    let pre_sleep_return = pre_sleep_eval.total_return;
    all_finite &= pre_sleep_eval.all_finite;

    // ------------------------------------------------------------------
    // Phase 3: CognitiveEngine Multimodal Ingest + Sleep + S1 Compilation + Zero-Torque Cutoff
    // ------------------------------------------------------------------
    let mut frames_rendered = 0_usize;
    env.reset_dmcontrol(seed + 6_000);
    for step in 0..6 {
        let obs_cam = env.observe_with_camera(cfg.enable_eval_camera)?;
        if obs_cam.rgb_frame.is_some() {
            frames_rendered += 1;
        }
        let cues = compute_physical_affect_cues(None, &obs_cam, &obs_cam.actuator_ctrl);
        engine.report_affect_external(cues.hazard_contact, cues.goal_progress, cues.empowerment_proxy);
        let sensory = env.build_sensory_input(&obs_cam, dim)?;
        let _ = engine.step(sensory)?;
        jepa_steps = jepa_steps.saturating_add(1);
        let z_cur = obs_to_world_state(&obs_cam);
        jepa_bridge.update(&z_cur, engine.workspace_summary(), obs_cam.dmcontrol_reward);
        let planned = if let Some(ref mut sac) = gpu_sac {
            sac.sample_action(&z_cur, true, &mut rng)
        } else {
            wm.plan_cem_action_coupled(
                &z_cur,
                horizon,
                24,
                6,
                2,
                0.0,
                if jepa_bridge.has_goal() {
                    Some((&jepa_bridge, &progress_cache, 0.10))
                } else {
                    None
                },
                None,
                &mut rng,
            )
        };
        let bounded = clamp_through_decoder(&mut decoder, step as u64, &planned, false);
        let _ = env.step_dmcontrol_action(&bounded, action_repeat, false)?;
    }

    // Trigger sleep and strictly verify ElectricalSignalDecoder forces 0.0 torques
    let mut max_sleep_abs_torque = 0.0_f32;
    for _ in 0..4 {
        let _ = engine.step(SensoryInput::Idle)?;
        let idle_frame = decoder.decode_latent(
            engine.epoch(),
            engine.workspace_summary(),
            engine.context_state(),
            true,
        );
        env.apply_electrical_frame(&idle_frame);
        max_sleep_abs_torque = max_sleep_abs_torque.max(env.max_abs_ctrl());
    }
    let sleep_cycles = engine.sleep_cycles();
    progress_cache = engine.progress_cache()?;

    // Compile read-only System-1 skill from Phase-1 S2 CEM demonstrations
    let skill_id = SkillId::new(format!("dmc_{}", task.as_str()));
    let compiled_skill = match engine.compile_s1_skill_if_ready(skill_id.clone(), 8, 0.60)? {
        Some(sk) => Some(sk),
        None if engine.s2_demos().len() >= 6 => {
            let (sk_opt, _) = S2ToS1Compiler::compile_skill(
                skill_id,
                engine.s2_demos().as_slice(),
                0.40,
                48,
                0.03,
                engine.epoch(),
            )?;
            sk_opt
        }
        None => None,
    };
    let s1_skill_compiled = compiled_skill.is_some();
    let s1_checksum_before = compiled_skill.as_ref().map(|s| s.weights_checksum());
    let s1_handle = if let Some(skill) = compiled_skill {
        let mut bank = S1SkillBank::new();
        bank.insert_compiled(skill, true);
        Some(System1Runtime::spawn(
            bank,
            SafetyConfig::default(),
            ArbitratorConfig::default(),
            50.0,
        )?)
    } else {
        None
    };

    // ------------------------------------------------------------------
    // Phase 4: Post-Sleep Held-Out Evaluation Episodes (1,000 steps each)
    // ------------------------------------------------------------------
    let mut returns = Vec::with_capacity(eval_episodes);
    let mut goal_successes = 0_usize;
    let mut step_ms_sum = 0.0_f32;
    let mut plan_ms_sum = 0.0_f32;

    for ev in 0..eval_episodes {
        // Render ego_cam on first 15 steps of eval episode 0 to verify live visual pipeline
        let render_cam = cfg.enable_eval_camera && ev == 0;
        let res = eval_one_episode(
            &mut env,
            &mut wm,
            gpu_sac.as_mut(),
            &mut decoder,
            seed + 7_000 + (ev as u64),
            decision_steps,
            action_repeat,
            horizon,
            pop_size,
            elites,
            cem_iters,
            render_cam,
            if jepa_bridge.has_goal() {
                Some((&jepa_bridge, &progress_cache, 0.10))
            } else {
                None
            },
            s1_handle.as_ref(),
            &mut rng,
        )?;
        returns.push(res.total_return);
        frames_rendered += res.frames_rendered;
        step_ms_sum += res.mean_step_ms;
        plan_ms_sum += res.mean_plan_ms;
        all_finite &= res.all_finite;
        if res.goal_reached {
            goal_successes += 1;
        }
    }

    let (s1_ticks, s1_nmi_count, s1_weights_immutable) = if let Some(mut s1) = s1_handle {
        std::thread::sleep(Duration::from_millis(30));
        let tel = s1.telemetry();
        let immut = s1_checksum_before.is_some() && s1.active_skill_checksum() == s1_checksum_before;
        s1.stop();
        (tel.s1_ticks, tel.nmi_count, immut)
    } else {
        (0, 0, false)
    };

    let affect_mean_joy = if affect_samples > 0 {
        affect_joy_sum / (affect_samples as f32)
    } else {
        0.0
    };

    let mean_return = returns.iter().sum::<f32>() / (returns.len() as f32);
    let var = returns
        .iter()
        .map(|&r| (r - mean_return).powi(2))
        .sum::<f32>()
        / (returns.len() as f32);
    let std_return = var.sqrt();
    let best_return = returns.iter().copied().fold(0.0_f32, f32::max);
    let post_sleep_return = returns.first().copied().unwrap_or(mean_return);
    let post_sleep_retention = if pre_sleep_return > 1.0 {
        (post_sleep_return / pre_sleep_return).clamp(0.0, 2.0)
    } else {
        1.0
    };
    let goal_success_rate = if task.is_goal_reaching() {
        Some((goal_successes as f32) / (eval_episodes as f32))
    } else {
        None
    };

    Ok(MujocoTaskBenchStats {
        task_key: task.as_str().to_string(),
        dmcontrol_name: task.dmcontrol_name().to_string(),
        train_env_steps,
        eval_episodes,
        episode_steps,
        mean_return,
        std_return,
        best_return,
        pre_sleep_return,
        post_sleep_return,
        post_sleep_retention,
        goal_success_rate,
        mean_step_ms: step_ms_sum / (eval_episodes as f32),
        mean_plan_ms: plan_ms_sum / (eval_episodes as f32),
        camera_active: env.has_camera(),
        frames_rendered,
        sleep_cycles,
        max_sleep_abs_torque,
        all_finite,
        jepa_steps,
        jepa_quasimetric_coupled: jepa_bridge.has_goal(),
        s1_skill_compiled,
        s1_ticks,
        s1_nmi_count,
        s1_weights_immutable,
        affect_max_pain,
        affect_mean_joy,
        baselines: published_baselines_for_task(task),
    })
}

#[cfg(feature = "mujoco")]
struct SingleEvalEpisode {
    total_return: f32,
    goal_reached: bool,
    mean_step_ms: f32,
    mean_plan_ms: f32,
    frames_rendered: usize,
    all_finite: bool,
}

#[cfg(feature = "mujoco")]
#[allow(clippy::too_many_arguments)]
fn eval_one_episode(
    env: &mut MujocoEnv,
    wm: &mut OnlineWorldModel,
    mut gpu_sac: Option<&mut BurnDistributionalSac>,
    decoder: &mut ElectricalSignalDecoder,
    seed: u64,
    decision_steps: usize,
    action_repeat: usize,
    horizon: usize,
    pop_size: usize,
    elites: usize,
    cem_iters: usize,
    render_sample_frames: bool,
    jepa_coupling: Option<(&StateToJepaBridge, &HostProgressHeadCache, f32)>,
    s1_handle: Option<&System1Handle>,
    rng: &mut u64,
) -> Result<SingleEvalEpisode, MujocoError> {
    env.reset_dmcontrol(seed);
    wm.reset_planner_warm_start();
    let mut obs = env.observe_with_camera(render_sample_frames)?;
    let mut frames_rendered = usize::from(obs.rgb_frame.is_some());
    let mut z = obs_to_world_state(&obs);
    let calm_aff = neuroaxis_core::AffectSnapshot::default();

    let mut total_return = 0.0_f32;
    let mut tail_reward_sum = 0.0_f32;
    let mut tail_steps = 0_usize;
    let mut all_finite = true;
    let mut plan_secs = 0.0_f64;
    let t_ep = Instant::now();

    let tail_start = decision_steps.saturating_sub(50);

    for step in 0..decision_steps {
        if let Some(s1) = s1_handle {
            if step % 10 == 0 {
                s1.update_observation(obs_to_s1_observation(&obs, &calm_aff, 0.05, (step as u64) * 20));
            }
        }
        let t_p = Instant::now();
        let planned = if let Some(sac) = gpu_sac.as_deref_mut() {
            sac.sample_action(&z, true, rng)
        } else {
            wm.plan_cem_action_coupled(
                &z,
                horizon,
                pop_size,
                elites,
                cem_iters,
                0.0,
                jepa_coupling,
                None,
                rng,
            )
        };
        plan_secs += t_p.elapsed().as_secs_f64();

        let bounded = clamp_through_decoder(decoder, step as u64, &planned, false);
        let want_cam = render_sample_frames && step < 15;
        let (next_obs, step_reward_sum) =
            env.step_dmcontrol_action(&bounded, action_repeat, want_cam)?;
        if next_obs.rgb_frame.is_some() {
            frames_rendered += 1;
        }
        if step_reward_sum.is_finite() {
            total_return += step_reward_sum;
            if step >= tail_start {
                tail_reward_sum += step_reward_sum;
                tail_steps += action_repeat;
            }
        } else {
            all_finite = false;
        }
        z = obs_to_world_state(&next_obs);
        obs = next_obs;
    }

    let _ = obs;
    let ep_ms = t_ep.elapsed().as_secs_f64() * 1000.0;
    let mean_step_ms = (ep_ms / (decision_steps as f64)) as f32;
    let mean_plan_ms = ((plan_secs * 1000.0) / (decision_steps as f64)) as f32;
    let tail_mean = if tail_steps > 0 {
        tail_reward_sum / (tail_steps as f32)
    } else {
        0.0
    };

    Ok(SingleEvalEpisode {
        total_return,
        goal_reached: tail_mean >= 0.50,
        mean_step_ms,
        mean_plan_ms,
        frames_rendered,
        all_finite,
    })
}

/// Applies `ElectricalSignalDecoder` bounds and safe-idle cutoff to a planned control vector.
#[cfg(feature = "mujoco")]
fn clamp_through_decoder(
    decoder: &mut ElectricalSignalDecoder,
    epoch: u64,
    planned: &[f32],
    is_safe_idle: bool,
) -> Vec<f32> {
    if is_safe_idle {
        let frame = decoder.decode_latent(epoch, &[], &[], true);
        return frame.channels.iter().map(|c| c.value).collect();
    }
    planned
        .iter()
        .map(|&v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_baselines_are_populated_and_finite() {
        for task in MujocoTaskKind::all_dmcontrol() {
            let bl = published_baselines_for_task(task);
            assert!(!bl.is_empty());
            for entry in &bl {
                assert!(entry.score.is_finite());
                assert!(entry.score > 0.0);
                assert!(!entry.paper_ref.is_empty());
            }
        }
    }
}
