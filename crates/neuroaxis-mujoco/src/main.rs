//! CLI entrypoint for `neuroaxis-mujoco` (`demo`, `bench`, and `bridge` UDP sidecar).

use std::env;
use std::process::ExitCode;

use neuroaxis_mujoco::MujocoError;
#[cfg(feature = "mujoco")]
use neuroaxis_mujoco::MujocoTaskKind;

fn print_usage() {
    eprintln!(
        "Usage:\n  neuroaxis-mujoco demo [--task point_mass|reacher|cartpole|walker] [--steps N] [--no-camera]\n  neuroaxis-mujoco bench [--tasks point_mass,reacher,cartpole,walker] [--train-episodes N] [--eval-episodes N] [--steps 1000] [--no-camera] [--json PATH]\n  neuroaxis-mujoco playground-demo [--no-camera] [--checkpoints DIR] [--export-pairs PATH]\n  neuroaxis-mujoco bridge [--task point_mass|reacher|cartpole|walker] [--bind 127.0.0.1:41002] [--remote 127.0.0.1:41001] [--steps N] [--no-camera]"
    );
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli() -> Result<(), MujocoError> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(subcmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };

    match subcmd {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "demo" => run_demo_cmd(&args[1..]),
        "bench" => run_bench_cmd(&args[1..]),
        "playground-demo" => run_playground_cmd(&args[1..]),
        "bridge" => run_bridge_cmd(&args[1..]),
        other => {
            print_usage();
            Err(MujocoError::Physics(format!("unknown subcommand '{other}'")))
        }
    }
}

#[cfg(feature = "mujoco")]
fn parse_common_flags(
    args: &[String],
) -> Result<(MujocoTaskKind, usize, bool, String, String), MujocoError> {
    let mut task = MujocoTaskKind::PointMass;
    let mut steps: usize = 80;
    let mut enable_camera = true;
    let mut bind_addr = "127.0.0.1:41002".to_string();
    let mut remote_addr = "127.0.0.1:41001".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--task" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| MujocoError::Physics("--task requires a value".to_string()))?;
                task = MujocoTaskKind::from_str_name(val)?;
            }
            "--steps" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| MujocoError::Physics("--steps requires a value".to_string()))?;
                steps = val
                    .parse::<usize>()
                    .map_err(|e| MujocoError::Physics(format!("invalid --steps '{val}': {e}")))?;
            }
            "--no-camera" => {
                enable_camera = false;
            }
            "--bind" => {
                i += 1;
                bind_addr = args
                    .get(i)
                    .ok_or_else(|| MujocoError::Physics("--bind requires an address".to_string()))?
                    .clone();
            }
            "--remote" => {
                i += 1;
                remote_addr = args
                    .get(i)
                    .ok_or_else(|| {
                        MujocoError::Physics("--remote requires an address".to_string())
                    })?
                    .clone();
            }
            other => {
                return Err(MujocoError::Physics(format!("unrecognized flag '{other}'")));
            }
        }
        i += 1;
    }

    Ok((task, steps, enable_camera, bind_addr, remote_addr))
}

#[cfg(feature = "mujoco")]
fn run_demo_cmd(args: &[String]) -> Result<(), MujocoError> {
    let (task, steps, enable_camera, _, _) = parse_common_flags(args)?;
    let report = neuroaxis_mujoco::run_mujoco_demo_episode(task, steps, enable_camera)?;
    println!("=== neuroaxis-mujoco demo ({}) ===", report.task);
    println!(
        "  camera_active={} frames_rendered={}",
        report.camera_active, report.frames_rendered
    );
    if let Some(ref warn) = report.renderer_warning {
        println!("  renderer_warning={warn}");
    }
    println!(
        "  explore_steps={} fwd_updates={} explore_pred_err={:.4}",
        report.steps_explore, report.forward_model_updates, report.explore_mean_pred_err
    );
    println!(
        "  sleep_cycles={} safe_idle_cutoffs={} max_sleep_abs_torque={:.6}",
        report.sleep_cycles, report.safe_idle_cutoffs, report.max_sleep_abs_torque
    );
    println!(
        "  control_steps={} dist: init={:.4} -> final={:.4} (min={:.4}) mean_reward={:.4} all_finite={}",
        report.steps_control,
        report.initial_distance,
        report.final_distance,
        report.min_distance,
        report.control_mean_reward,
        report.all_finite
    );
    println!(
        "  jepa: steps={} quasimetric_coupled={} mean_dispersion={:.4}",
        report.jepa_steps, report.jepa_quasimetric_coupled, report.jepa_mean_dispersion
    );
    println!(
        "  affect: max_pain={:.3} mean_joy={:.3} final_valence={:.3}",
        report.affect_max_pain, report.affect_mean_joy, report.affect_final_valence
    );
    println!(
        "  system1: compiled={} mastery={:.2} ticks={} mean_us={:.1} immutable={} nmi={} s2_takeovers={}",
        report.s1_skill_compiled,
        report.s1_mastery_agreement,
        report.s1_ticks,
        report.s1_mean_latency_us,
        report.s1_weights_immutable,
        report.s1_nmi_count,
        report.s2_takeovers
    );
    Ok(())
}

#[cfg(not(feature = "mujoco"))]
fn run_demo_cmd(_args: &[String]) -> Result<(), MujocoError> {
    Err(MujocoError::FeatureDisabled)
}

#[cfg(feature = "mujoco")]
fn run_bench_cmd(args: &[String]) -> Result<(), MujocoError> {
    use std::fs;
    use std::path::PathBuf;

    use neuroaxis_mujoco::{DmControlBenchConfig, run_dmcontrol_benchmark};

    let mut cfg = DmControlBenchConfig::default();
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tasks" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| MujocoError::Physics("--tasks requires a comma list".to_string()))?;
                let mut tasks = Vec::new();
                for part in val.split(',').filter(|s| !s.trim().is_empty()) {
                    tasks.push(MujocoTaskKind::from_str_name(part)?);
                }
                if tasks.is_empty() {
                    return Err(MujocoError::Physics("--tasks list cannot be empty".to_string()));
                }
                cfg.tasks = tasks;
            }
            "--train-episodes" | "--episodes" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    MujocoError::Physics("--train-episodes requires an integer".to_string())
                })?;
                cfg.train_episodes = val.parse::<usize>().map_err(|e| {
                    MujocoError::Physics(format!("invalid --train-episodes '{val}': {e}"))
                })?;
            }
            "--eval-episodes" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    MujocoError::Physics("--eval-episodes requires an integer".to_string())
                })?;
                cfg.eval_episodes = val.parse::<usize>().map_err(|e| {
                    MujocoError::Physics(format!("invalid --eval-episodes '{val}': {e}"))
                })?;
            }
            "--steps" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| MujocoError::Physics("--steps requires an integer".to_string()))?;
                cfg.episode_steps = val
                    .parse::<usize>()
                    .map_err(|e| MujocoError::Physics(format!("invalid --steps '{val}': {e}")))?;
            }
            "--seed" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| MujocoError::Physics("--seed requires an integer".to_string()))?;
                cfg.seed = val
                    .parse::<u64>()
                    .map_err(|e| MujocoError::Physics(format!("invalid --seed '{val}': {e}")))?;
            }
            "--no-camera" => {
                cfg.enable_eval_camera = false;
            }
            "--json" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| MujocoError::Physics("--json requires a file path".to_string()))?;
                json_out = Some(PathBuf::from(val));
            }
            other => {
                return Err(MujocoError::Physics(format!("unrecognized flag '{other}'")));
            }
        }
        i += 1;
    }

    let stats = run_dmcontrol_benchmark(&cfg)?;
    print!("{}", stats.format_table());

    if let Some(ref out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let bytes = serde_json::to_vec_pretty(&stats)
            .map_err(|e| MujocoError::Physics(format!("serialize MujocoEvalStats: {e}")))?;
        fs::write(out_path, bytes)?;
        println!("Saved DMControl benchmark JSON -> {}", out_path.display());
    }
    Ok(())
}

#[cfg(not(feature = "mujoco"))]
fn run_bench_cmd(_args: &[String]) -> Result<(), MujocoError> {
    Err(MujocoError::FeatureDisabled)
}

#[cfg(feature = "mujoco")]
fn run_playground_cmd(args: &[String]) -> Result<(), MujocoError> {
    use std::path::PathBuf;

    let mut enable_camera = true;
    let mut checkpoint_dir: Option<PathBuf> = None;
    let mut export_pairs: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--no-camera" => {
                enable_camera = false;
            }
            "--checkpoints" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    MujocoError::Physics("--checkpoints requires a directory path".to_string())
                })?;
                checkpoint_dir = Some(PathBuf::from(val));
            }
            "--export-pairs" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    MujocoError::Physics("--export-pairs requires a file path".to_string())
                })?;
                export_pairs = Some(PathBuf::from(val));
            }
            other => {
                return Err(MujocoError::Physics(format!("unrecognized flag '{other}'")));
            }
        }
        i += 1;
    }

    let rep = neuroaxis_mujoco::run_physics_playground_demo(
        enable_camera,
        checkpoint_dir.as_deref(),
        export_pairs.as_deref(),
    )?;
    println!("=== neuroaxis-mujoco playground-demo (M47 Step 4) ===");
    println!(
        "  camera_active={} frames_rendered={} vision_encoder={} contextual_text={}",
        rep.camera_active,
        rep.frames_rendered,
        rep.vision_encoder_active,
        rep.contextual_text_active
    );
    println!(
        "  physics: scenarios={} tray={} wall_block={} occlusion={} gravity_fall={} ramp_roll={}",
        rep.scenarios_completed,
        rep.sphere_entered_tray,
        rep.wall_blocked_sphere,
        rep.sphere_occluded_by_wall,
        rep.marble_fell_after_support_removed,
        rep.ramp_gravity_rolled
    );
    println!(
        "  grounding: predicates={} sleep_cycles={} max_sleep_abs_torque={:.6}",
        rep.predicates_grounded, rep.sleep_cycles, rep.max_sleep_abs_torque
    );
    println!(
        "  reasoning: qa={}/{} schemas_induced={} unseen_2hop={} do_counterfactual_necessary={}",
        rep.qa_hits,
        rep.qa_total,
        rep.schemas_induced,
        rep.unseen_2hop_hit,
        rep.counterfactual_support_necessary
    );
    println!(
        "  cross_modal: matched_cos={:.4} mismatched_cos={:.4} tactile_frames={} tac_sep={:.4} vid_order_sep={:.4} exported_pairs={} all_finite={}",
        rep.mean_matched_cos,
        rep.mean_mismatched_cos,
        rep.tactile_frames_emitted,
        rep.tactile_contact_separation,
        rep.video_order_separation,
        rep.exported_pairs,
        rep.all_finite
    );
    for line in &rep.qa_trace {
        println!("    {line}");
    }
    Ok(())
}

#[cfg(not(feature = "mujoco"))]
fn run_playground_cmd(_args: &[String]) -> Result<(), MujocoError> {
    Err(MujocoError::FeatureDisabled)
}

#[cfg(feature = "mujoco")]
fn run_bridge_cmd(args: &[String]) -> Result<(), MujocoError> {
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use neuroaxis_mujoco::{MujocoEnv, obs_to_sensor_channels};
    use neuroaxis_workspace::{HardwareSensorPacket, UdpSensorMotorBridge};

    let (task, steps, enable_camera, bind_addr, remote_addr) = parse_common_flags(args)?;
    let bridge = UdpSensorMotorBridge::bind(&bind_addr, &remote_addr)?;
    let mut env = MujocoEnv::new(task, enable_camera)?;

    println!(
        "neuroaxis-mujoco UDP bridge running: task={} bind={} remote={} camera={}",
        task.as_str(),
        bind_addr,
        remote_addr,
        env.has_camera()
    );

    let mut obs = env.observe()?;
    let mut rx_packets: u64 = 0;

    for seq in 0..steps {
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        // Downsample 128x128 -> 32x24 so JSON datagram fits cleanly inside UDP 64 KiB
        let (rgb_width, rgb_height, rgb_pixels) = if let Some(ref rgb) = obs.rgb_frame {
            downsample_rgb_for_udp(rgb.width, rgb.height, &rgb.rgb, 32, 24)
        } else {
            (0, 0, Vec::new())
        };

        let pkt = HardwareSensorPacket {
            seq: seq as u64,
            timestamp_ms,
            sensor_channels: obs_to_sensor_channels(&obs),
            audio_samples: Vec::new(),
            audio_sample_rate: 8000,
            rgb_width,
            rgb_height,
            rgb_pixels,
            valence: obs.valence,
            utterance: None,
        };
        let _ = bridge.send_sensor_packet(&pkt)?;

        thread::sleep(Duration::from_millis(15));
        if let Ok(Some(elec_pkt)) = bridge.try_recv_electrical_packet() {
            rx_packets += 1;
            if elec_pkt.safe_idle_cutoff {
                env.apply_controls(&[]);
            } else {
                let ctrls: Vec<f32> = elec_pkt.channels.iter().map(|c| c.value).collect();
                env.apply_controls(&ctrls);
            }
        } else if let Ok(Some(motor_pkt)) = bridge.try_recv_motor_packet() {
            rx_packets += 1;
            let ctrls = [
                motor_pkt.axes[0] * motor_pkt.intensity,
                motor_pkt.axes[1] * motor_pkt.intensity,
            ];
            env.apply_controls(&ctrls);
        }

        obs = env.step_physics()?;
    }

    println!(
        "neuroaxis-mujoco UDP bridge finished: steps={steps} rx_packets={rx_packets} final_dist={:.4}",
        obs.distance_to_target
    );
    Ok(())
}

#[cfg(not(feature = "mujoco"))]
fn run_bridge_cmd(_args: &[String]) -> Result<(), MujocoError> {
    Err(MujocoError::FeatureDisabled)
}

#[cfg(feature = "mujoco")]
fn downsample_rgb_for_udp(
    src_w: u32,
    src_h: u32,
    src_rgb: &[u8],
    dst_w: u32,
    dst_h: u32,
) -> (u32, u32, Vec<u8>) {
    if src_w == 0 || src_h == 0 || src_rgb.len() < (src_w as usize * src_h as usize * 3) {
        return (0, 0, Vec::new());
    }
    let mut out = Vec::with_capacity((dst_w as usize) * (dst_h as usize) * 3);
    for dy in 0..dst_h {
        let sy = ((dy as u64 * src_h as u64) / dst_h as u64).min(src_h.saturating_sub(1) as u64)
            as usize;
        for dx in 0..dst_w {
            let sx = ((dx as u64 * src_w as u64) / dst_w as u64)
                .min(src_w.saturating_sub(1) as u64) as usize;
            let idx = (sy * (src_w as usize) + sx) * 3;
            out.push(src_rgb.get(idx).copied().unwrap_or(0));
            out.push(src_rgb.get(idx + 1).copied().unwrap_or(0));
            out.push(src_rgb.get(idx + 2).copied().unwrap_or(0));
        }
    }
    (dst_w, dst_h, out)
}
