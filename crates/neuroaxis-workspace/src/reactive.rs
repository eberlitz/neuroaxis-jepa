//! `M77`: reactive System-1-only CPU mode.
//!
//! Loads a session's compiled S1 skills (and its `JEPA-1` MOSAIC bank, if any), runs them on a
//! scripted observation stream with no System 2 and no GPU device, and sinks NMIs locally since
//! there is no System 2 to deliver them to. Weights are only read; checksums prove it.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use neuroaxis_core::{
    ArbitratorConfig, Jepa1Observation, Jepa1TelemetrySnapshot, NmiSignal, S1Observation,
    S1TelemetrySnapshot,
};

use crate::jepa1::{Jepa1Runtime, MosaicExpertBank};
use crate::model::WorkspaceError;
use crate::system1::{S1SkillBank, SafetyConfig, System1Runtime};

/// Session file holding the compiled System 1 skill bank (written by the daemon).
pub const S1_SKILLS_FILE: &str = "s1_skills.json";
/// Optional session file holding a `JEPA-1` MOSAIC expert bank.
pub const JEPA1_BANK_FILE: &str = "jepa1_bank.json";

/// Scripted stimulus injected over the last 20% of a reactive run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReactiveScript {
    Clean,
    Pain,
    Overload,
    Surprise,
}

impl ReactiveScript {
    pub fn parse(raw: &str) -> Result<Self, WorkspaceError> {
        match raw {
            "clean" => Ok(Self::Clean),
            "pain" => Ok(Self::Pain),
            "overload" => Ok(Self::Overload),
            "surprise" => Ok(Self::Surprise),
            other => Err(WorkspaceError::InvalidConfig(format!(
                "unknown reactive script '{other}' (expected clean|pain|overload|surprise)"
            ))),
        }
    }

    /// Drives the matching homeostatic channel to twice its NMI threshold.
    fn apply(self, obs: &mut S1Observation, arb: &ArbitratorConfig) {
        match self {
            Self::Clean => {}
            Self::Pain => obs.affect_pain = arb.pain_nmi_threshold * 2.0,
            Self::Overload => obs.affect_overload_pain = arb.overload_nmi_threshold * 2.0,
            Self::Surprise => obs.prediction_surprise = arb.surprise_nmi_threshold * 2.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ReactiveConfig {
    pub session_dir: PathBuf,
    pub seconds: f32,
    pub tick_hz: f32,
    pub script: ReactiveScript,
}

#[derive(Debug, Clone)]
pub struct ReactiveReport {
    pub observations_sent: u64,
    pub s1: S1TelemetrySnapshot,
    /// Compiled-skill tick latency median / p99 in µs (0.1 µs buckets).
    pub s1_p50_us: Option<f64>,
    pub s1_p99_us: Option<f64>,
    /// `None` when the session has no non-empty `JEPA-1` bank.
    pub jepa1: Option<Jepa1TelemetrySnapshot>,
    /// NMIs received by the local sink, keyed by `NmiReason` name.
    pub nmis_by_reason: BTreeMap<String, u64>,
    pub weights_unchanged: bool,
}

impl ReactiveReport {
    pub fn total_nmis(&self) -> u64 {
        self.nmis_by_reason.values().sum()
    }
}

fn sink(nmi: NmiSignal, counts: &mut BTreeMap<String, u64>) {
    *counts.entry(format!("{:?}", nmi.reason)).or_default() += 1;
}

/// Runs the reactive-only loop for `cfg.seconds` and reports latency, NMIs and weight invariance.
pub fn run_reactive(cfg: &ReactiveConfig) -> Result<ReactiveReport, WorkspaceError> {
    if !(cfg.seconds.is_finite() && cfg.seconds > 0.0) {
        return Err(WorkspaceError::InvalidConfig(
            "reactive --seconds must be finite and > 0".into(),
        ));
    }
    // Same band `System1Runtime::spawn` clamps to, so the driver never outpaces or starves S1.
    if !(cfg.tick_hz.is_finite() && (10.0..=500.0).contains(&cfg.tick_hz)) {
        return Err(WorkspaceError::InvalidConfig(
            "reactive --hz must be within 10..=500".into(),
        ));
    }
    let skills_path = cfg.session_dir.join(S1_SKILLS_FILE);
    if !skills_path.exists() {
        return Err(WorkspaceError::Store(format!(
            "no compiled System 1 skills at '{}': start the daemon on this session once (it saves them)",
            skills_path.display()
        )));
    }
    let bank = S1SkillBank::load_json(&skills_path)?;
    if bank.active().is_none() {
        return Err(WorkspaceError::Store(format!(
            "'{}' has no active skill",
            skills_path.display()
        )));
    }
    let jepa1_path = cfg.session_dir.join(JEPA1_BANK_FILE);
    let jepa1_bank = if jepa1_path.exists() {
        Some(Arc::new(MosaicExpertBank::load_json(&jepa1_path)?))
            .filter(|b| b.expert_count() > 0)
    } else {
        None
    };

    let arb = ArbitratorConfig::default();
    let mut s1 = System1Runtime::spawn(bank, SafetyConfig::default(), arb, cfg.tick_hz)?;
    let s1_checksum = s1.active_skill_checksum();
    let jepa1 = match jepa1_bank {
        Some(b) => Some((Jepa1Runtime::spawn(Arc::clone(&b), true)?, b.bank_weights_checksum())),
        None => None,
    };

    let ticks = ((cfg.seconds * cfg.tick_hz).round() as u64).max(1);
    let period = Duration::from_secs_f64(1.0 / f64::from(cfg.tick_hz));
    let mut counts = BTreeMap::new();
    for step in 0..ticks {
        // Steady cruise from the `demo jepa1` recipe (also calm for the bootstrap S1 skill).
        let mut obs = S1Observation::default();
        obs.sensor_channels[0] = if step % 2 == 0 { 0.45 } else { 0.55 };
        obs.sensor_channels[6] = 0.30;
        obs.goal_distance = 0.5;
        obs.timestamp_ms = (step as f64 * period.as_secs_f64() * 1000.0) as u64;
        if step >= ticks * 4 / 5 {
            cfg.script.apply(&mut obs, &arb);
        }
        s1.update_observation(obs);
        if let Some((j, _)) = &jepa1 {
            j.push_observation(Jepa1Observation::from_s1(obs));
            j.drain_nmis().into_iter().for_each(|n| sink(n, &mut counts));
        }
        while let Some(n) = s1.try_recv_nmi() {
            sink(n, &mut counts);
        }
        thread::sleep(period);
    }
    // Let the last scripted observations be ticked, then stop both workers before any final read.
    thread::sleep(period * 2);
    s1.stop();
    while let Some(n) = s1.try_recv_nmi() {
        sink(n, &mut counts);
    }

    let mut weights_unchanged =
        s1_checksum.is_some() && s1.active_skill_checksum() == s1_checksum;
    let jepa1_tel = jepa1.map(|(j, checksum)| {
        j.shutdown();
        j.drain_nmis().into_iter().for_each(|n| sink(n, &mut counts));
        let tel = j.telemetry();
        weights_unchanged &= tel.weights_checksum == checksum && tel.weights_immutable_awake;
        tel
    });
    Ok(ReactiveReport {
        observations_sent: ticks,
        s1: s1.telemetry(),
        s1_p50_us: s1.latency_quantile_us(0.50),
        s1_p99_us: s1.latency_quantile_us(0.99),
        jepa1: jepa1_tel,
        nmis_by_reason: counts,
        weights_unchanged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::default_daemon_s1_bank;

    fn session_with_bootstrap_skill(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("neuroaxis_m77_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        default_daemon_s1_bank()
            .expect("bootstrap bank")
            .save_json(&dir.join(S1_SKILLS_FILE))
            .expect("save bank");
        dir
    }

    fn run(dir: &std::path::Path, script: ReactiveScript) -> ReactiveReport {
        run_reactive(&ReactiveConfig {
            session_dir: dir.to_path_buf(),
            seconds: 0.5,
            tick_hz: 100.0,
            script,
        })
        .expect("reactive run")
    }

    #[test]
    fn reactive_scripts_raise_their_nmis_and_never_write_weights() {
        let dir = session_with_bootstrap_skill("scripts");
        let clean = run(&dir, ReactiveScript::Clean);
        assert_eq!(clean.total_nmis(), 0, "clean cruise must not interrupt: {:?}", clean.nmis_by_reason);
        assert!(clean.s1.s1_ticks > 0 && clean.weights_unchanged && clean.jepa1.is_none());
        assert!(clean.s1_p50_us.is_some() && clean.s1_p99_us >= clean.s1_p50_us);
        for (script, reason) in [
            (ReactiveScript::Pain, "PainSpike"),
            (ReactiveScript::Overload, "OverloadPain"),
            (ReactiveScript::Surprise, "PredictionSurpriseSpike"),
        ] {
            let r = run(&dir, script);
            assert!(
                r.nmis_by_reason.get(reason).copied().unwrap_or(0) >= 1,
                "{script:?} expected {reason}, got {:?}",
                r.nmis_by_reason
            );
            assert!(r.weights_unchanged);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reactive_runs_a_saved_jepa1_bank_read_only() {
        let dir = session_with_bootstrap_skill("jepa1");
        crate::jepa1::tests::compact_test_bank()
            .save_json(&dir.join(JEPA1_BANK_FILE))
            .expect("save jepa1 bank");
        let r = run(&dir, ReactiveScript::Clean);
        let j = r.jepa1.as_ref().expect("jepa1 loaded from the session");
        assert!(j.ticks > 0 && j.expert_count == 1);
        assert!(r.weights_unchanged);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reactive_rejects_non_finite_or_out_of_band_rates() {
        for (seconds, tick_hz) in [
            (f32::INFINITY, 50.0),
            (f32::NAN, 50.0),
            (0.0, 50.0),
            (1.0, 1e-25),
            (1.0, 5.0),
            (1.0, 501.0),
            (1.0, f32::INFINITY),
        ] {
            let err = run_reactive(&ReactiveConfig {
                session_dir: PathBuf::from("unused"),
                seconds,
                tick_hz,
                script: ReactiveScript::Clean,
            })
            .expect_err("must be rejected before spawning anything");
            assert!(matches!(err, WorkspaceError::InvalidConfig(_)), "{seconds}/{tick_hz}: {err}");
        }
    }

    #[test]
    fn reactive_requires_saved_skills() {
        let dir = std::env::temp_dir().join(format!("neuroaxis_m77_empty_{}", std::process::id()));
        let err = run_reactive(&ReactiveConfig {
            session_dir: dir,
            seconds: 0.1,
            tick_hz: 50.0,
            script: ReactiveScript::Clean,
        })
        .expect_err("missing skills must fail");
        assert!(err.to_string().contains(S1_SKILLS_FILE));
    }
}
