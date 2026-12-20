//! M77 Step 0: measure the System-1-only CPU reflex loops with no S2 and no GPU device.
//!
//! Runs JEPA-1 MOSAIC (`Jepa1Runtime`, default `hidden_dim = 384`, Top-2) and the compiled-skill
//! `System1Runtime` at 50 Hz on scripted observations, then prints tick latency, params and NMIs.
//! RSS / binary size are measured outside: `/usr/bin/time -l target/release/examples/m77_step0`.
//!
//! `cargo run --release --offline -p neuroaxis-workspace --example m77_step0 -- [seconds]`

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use neuroaxis_core::{
    ArbitratorConfig, Jepa1ActionChunk, Jepa1Config, Jepa1ExpertId, Jepa1Observation, NmiReason,
    S1Observation, SkillId, JEPA1_CHUNK_LEN,
};
use neuroaxis_workspace::{
    encode_obs_to_latent, DaggerRecoveryRecord, Jepa1Runtime, Jepa1SleepCompiler, MosaicExpertBank,
    S1SkillBank, S2Demonstration, S2ToS1Compiler, SafetyConfig, System1Runtime,
};

fn obs(x: f32, y: f32, vx: f32, vy: f32, ts_ms: u64) -> S1Observation {
    let mut s1 = S1Observation::default();
    s1.sensor_channels[0] = x;
    s1.sensor_channels[1] = y;
    s1.sensor_channels[6] = vx;
    s1.sensor_channels[7] = vy;
    s1.goal_heading_delta = y.clamp(-1.0, 1.0);
    s1.goal_distance = (x * x + y * y).sqrt();
    s1.timestamp_ms = ts_ms;
    s1
}

fn record(a: S1Observation, b: S1Observation, action: [f32; 3], id: &str) -> DaggerRecoveryRecord {
    let (oa, ob) = (Jepa1Observation::from_s1(a), Jepa1Observation::from_s1(b));
    let mut chunk = Jepa1ActionChunk {
        horizon: JEPA1_CHUNK_LEN,
        action_dim: 3,
        ..Default::default()
    };
    for s in &mut chunk.steps {
        s[..3].copy_from_slice(&action);
    }
    DaggerRecoveryRecord {
        obs_features: oa.sanitized_features(),
        z_t: encode_obs_to_latent(&oa),
        goal_z: encode_obs_to_latent(&ob),
        target_chunk: chunk,
        next_z: encode_obs_to_latent(&ob),
        expert_id: Jepa1ExpertId::new(id),
        nmi_reason: NmiReason::Jepa1ForwardErrorSpike,
    }
}

fn main() -> Result<(), String> {
    let secs: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let t_start = Instant::now();

    // JEPA-1 MOSAIC bank: same 3-expert recipe as `demo jepa1` (~854K active Top-2).
    let cfg = Jepa1Config::default();
    let compiler = Jepa1SleepCompiler {
        compile_epochs: 28,
        distill_epochs: 28,
        ..Default::default()
    };
    let mut bank = MosaicExpertBank::new(cfg);
    for (i, (id, y, vy, act)) in [
        ("cruise", 0.0, 0.0, [0.75, 0.0, 0.0]),
        ("fork_left", 0.70, 0.25, [0.50, 0.85, 0.0]),
        ("fork_right", -0.70, -0.25, [0.50, -0.85, 0.0]),
    ]
    .into_iter()
    .enumerate()
    {
        let (a, b) = (obs(0.45, y, 0.30, vy, 0), obs(0.55, y * 1.2, 0.30, vy, 20));
        let (za, zb) = (
            encode_obs_to_latent(&Jepa1Observation::from_s1(a)),
            encode_obs_to_latent(&Jepa1Observation::from_s1(b)),
        );
        bank.goal_codebook
            .register_entry(format!("{id}_goal"), None, zb);
        bank.add_or_replace_expert(compiler.compile_micro_expert(
            Jepa1ExpertId::new(id),
            &cfg,
            &[record(a, b, act, id)],
            za,
            zb,
            1,
            101 * (i as u64 + 1),
        ));
    }
    let compile_s = t_start.elapsed().as_secs_f64();
    let checksum_before = bank.bank_weights_checksum();
    let bank = Arc::new(bank);

    // Compiled-skill System 1: same 8-demo `autonomic_guard` recipe as the daemon.
    let demos: Vec<S2Demonstration> = (0..8)
        .map(|i| {
            let mut o = S1Observation::default();
            o.sensor_channels[0] = if i % 2 == 0 { 0.8 } else { 0.2 };
            S2Demonstration {
                obs: o,
                primitive_idx: i % 2,
                axes: if i % 2 == 0 {
                    [0.0; 3]
                } else {
                    [0.0, 0.2, 0.0]
                },
            }
        })
        .collect();
    let (skill, _) =
        S2ToS1Compiler::compile_skill(SkillId::new("autonomic_guard"), &demos, 0.75, 24, 0.04, 0)
            .map_err(|e| e.to_string())?;
    let mut s1_bank = S1SkillBank::new();
    if let Some(skill) = skill {
        s1_bank.insert_compiled(skill, true);
    }

    let j1 = Jepa1Runtime::spawn(Arc::clone(&bank), true).map_err(|e| e.to_string())?;
    let goal = bank.goal_codebook.ground_goal(
        &encode_obs_to_latent(&Jepa1Observation::from_s1(obs(0.55, 0.0, 0.30, 0.0, 20))),
        cfg.min_grounding_cos,
        1,
        Some(Jepa1ExpertId::new("cruise")),
        1,
    );
    j1.set_goal(goal);
    let s1 = System1Runtime::spawn(
        s1_bank,
        SafetyConfig::default(),
        ArbitratorConfig::default(),
        50.0,
    )
    .map_err(|e| e.to_string())?;
    let s1_checksum_before = s1.active_skill_checksum();

    // 50 Hz scripted cruise; the last 20% adds a lateral drift. Step 0 measured 0 NMIs from it:
    // the M77 gate needs a calibrated pain/overload/surprise script (see `demo jepa1` Act 3).
    let steps = secs * 50;
    let mut j1_nmis = 0usize;
    for step in 0..steps {
        let wind = if step > steps * 4 / 5 { 0.9 } else { 0.0 };
        let o = obs(
            if step % 2 == 0 { 0.45 } else { 0.55 },
            wind,
            0.30,
            wind,
            step * 20,
        );
        j1.push_observation(Jepa1Observation::from_s1(o));
        s1.update_observation(o);
        j1_nmis += j1.drain_nmis().len();
        while s1.try_recv_nmi().is_some() {}
        thread::sleep(Duration::from_millis(20));
    }

    let jt = j1.telemetry();
    let st = s1.telemetry();
    j1.shutdown();
    println!("m77_step0 seconds={secs} bank_compile_s={compile_s:.2}");
    println!(
        "jepa1 ticks={} mean_tick_ms={:.4} max_tick_ms={:.4} active_params={} total_params={} experts={} nmis={} weights_unchanged={}",
        jt.ticks,
        jt.mean_tick_ms,
        jt.max_tick_ms,
        jt.active_params_per_tick,
        jt.total_bank_params,
        jt.expert_count,
        j1_nmis,
        jt.weights_checksum == checksum_before && jt.weights_immutable_awake,
    );
    println!(
        "s1_skill ticks={} mean_latency_us={:.2} max_latency_us={} nmis={} weights_unchanged={}",
        st.s1_ticks,
        st.s1_mean_latency_us,
        st.s1_max_latency_us,
        st.nmi_count,
        s1.active_skill_checksum() == s1_checksum_before,
    );
    Ok(())
}
