//! Grounded Affect & Homeostasis (`M32`, `D-005`).
//!
//! Implements a deterministic, causally isolated [`AffectModule`] in pure Rust (`neuroaxis-core`,
//! zero `burn` dependency) grounded in:
//! - **Learning-Progress Epistemic Joy** (`Oudeyer, Kaplan & Hafner 2007`): joy scales with
//!   active reduction in prediction surprise (`err_slow - err_fast`), naturally habituating to
//!   `0` (boredom) on mastery and staying `0` on unpredictable white noise ("Noisy-TV").
//! - **Convex Homeostatic & Allostatic Overload Pain** (`Keramati & Gutkin 2014`;
//!   `Solomon & Corbit 1974`): sustained excessive stimulation/joy accumulates `arousal_load`
//!   above `overload_threshold`, triggering convex `overload_pain` that suppresses `joy` and
//!   flips `valence` sharply negative ("too much joy for extended time causes pain").
//! - **Anti-Wireheading & Anti-Apathy Immunity** (`Koob & Le Moal 2001`; `Ng et al. 1999`;
//!   `Klyubin et al. 2005`; `Everitt et al. 2021`): asymmetric buildup vs. slow awake recovery
//!   makes rapid ON/OFF pulse-wireheading yield negative cumulative valence; boredom + mild
//!   empowerment prevent catatonic apathy; private state prevents policy/action tampering.

use serde::{Deserialize, Serialize};

/// Tunable homeostatic and hedonic parameters for [`AffectModule`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AffectConfig {
    pub tau_err_fast: f32,
    pub tau_err_slow: f32,
    pub w_learning_progress: f32,
    pub w_goal_progress: f32,
    pub tau_hab_up: f32,
    pub tau_hab_down: f32,
    pub comfort_setpoint: f32,
    pub overload_threshold: f32,
    pub tau_arousal_build: f32,
    pub tau_arousal_recover_awake: f32,
    pub tau_arousal_recover_idle: f32,
    pub tau_arousal_recover_sleep: f32,
    pub k_overload_pain: f32,
    pub w_hazard_pain: f32,
    pub w_instability_pain: f32,
    pub surprise_pain_threshold: f32,
    pub tau_fatigue: f32,
    pub tau_boredom_up: f32,
    pub w_empowerment: f32,
    pub w_boredom: f32,
}

impl Default for AffectConfig {
    fn default() -> Self {
        Self {
            tau_err_fast: 2.0,
            tau_err_slow: 10.0,
            w_learning_progress: 1.4,
            w_goal_progress: 0.9,
            tau_hab_up: 6.0,
            tau_hab_down: 12.0,
            comfort_setpoint: 0.40,
            overload_threshold: 0.75,
            tau_arousal_build: 3.5,
            tau_arousal_recover_awake: 18.0,
            tau_arousal_recover_idle: 14.0,
            tau_arousal_recover_sleep: 4.0,
            k_overload_pain: 1.6,
            w_hazard_pain: 1.35,
            w_instability_pain: 0.35,
            surprise_pain_threshold: 1.35,
            tau_fatigue: 240.0,
            tau_boredom_up: 10.0,
            w_empowerment: 0.25,
            w_boredom: 0.35,
        }
    }
}

/// Objective per-epoch physical/cognitive signals fed into [`AffectModule::step`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AffectSignals {
    pub prediction_surprise: f32,
    pub epistemic_dispersion: f32,
    pub workspace_energy: f32,
    pub hazard_contact: f32,
    pub goal_progress: f32,
    pub empowerment_proxy: f32,
    pub is_idle: bool,
    pub is_sleep: bool,
    pub dt_secs: f32,
    /// Normalized compute/resource pressure in `[0.0, 1.0]` (`M68`, `R-210`–`R-212`).
    #[serde(default)]
    pub resource_pressure: f32,
}

impl Default for AffectSignals {
    fn default() -> Self {
        Self {
            prediction_surprise: 0.0,
            epistemic_dispersion: 0.0,
            workspace_energy: 0.0,
            hazard_contact: 0.0,
            goal_progress: 0.0,
            empowerment_proxy: 0.5,
            is_idle: false,
            is_sleep: false,
            dt_secs: 1.0,
            resource_pressure: 0.0,
        }
    }
}

/// Computes a normalized `[0.0, 1.0]` compute-interoception pressure signal from runtime telemetry
/// (`M68`, `R-210`–`R-212`). High VRAM/RSS utilization alone dominates so near-OOM triggers
/// recovery even when step latency and queue depth remain low.
pub fn compute_resource_pressure(
    step_latency_ms: f32,
    vram_used_mib: f32,
    vram_budget_mib: f32,
    rss_mib: f32,
    rss_budget_mib: f32,
    pending_jobs: usize,
) -> f32 {
    let lat_ms = sanitize_finite(step_latency_ms, 0.0).max(0.0);
    let vram_u = sanitize_finite(vram_used_mib, 0.0).max(0.0);
    let vram_b = sanitize_finite(vram_budget_mib, 0.0).max(0.0);
    let rss_u = sanitize_finite(rss_mib, 0.0).max(0.0);
    let rss_b = sanitize_finite(rss_budget_mib, 0.0).max(0.0);

    let lat_p = ((lat_ms - 50.0) / 450.0).clamp(0.0, 1.0);
    let vram_p = if vram_b > 0.0 {
        ((vram_u / vram_b) - 0.60) / 0.35
    } else {
        0.0
    }
    .clamp(0.0, 1.0);
    let rss_p = if rss_b > 0.0 {
        ((rss_u / rss_b) - 0.60) / 0.35
    } else {
        0.0
    }
    .clamp(0.0, 1.0);
    let q_p = ((pending_jobs as f32) / 32.0).clamp(0.0, 1.0);
    let mem_p = vram_p.max(rss_p);
    (0.45 * mem_p + 0.35 * lat_p + 0.20 * q_p)
        .max(mem_p * 0.95)
        .clamp(0.0, 1.0)
}

/// Markovian internal homeostatic and habituation state tracked by [`AffectModule`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct AffectState {
    pub initialized: bool,
    pub err_fast: f32,
    pub err_slow: f32,
    pub habituation: f32,
    pub arousal_load: f32,
    pub fatigue: f32,
    pub boredom: f32,
}

/// Read-only affective readout emitted every epoch inside [`EpochTelemetry`](crate::EpochTelemetry).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct AffectSnapshot {
    pub joy: f32,
    pub pain: f32,
    pub overload_pain: f32,
    pub hazard_pain: f32,
    pub instability_pain: f32,
    pub learning_progress: f32,
    pub empowerment: f32,
    pub habituation: f32,
    pub arousal_load: f32,
    pub fatigue: f32,
    pub boredom: f32,
    pub valence: f32,
    /// Echoed normalized compute-interoception pressure in `[0.0, 1.0]` (`M68`).
    #[serde(default)]
    pub resource_pressure: f32,
}

impl AffectSnapshot {
    /// Compact 6-element Markovian observation vector `[joy, pain, overload_pain, arousal_load, habituation, boredom]`.
    pub fn to_state_vec(self) -> [f32; 6] {
        [
            self.joy,
            self.pain,
            self.overload_pain,
            self.arousal_load,
            self.habituation,
            self.boredom,
        ]
    }
}

/// Causally isolated homeostatic affect evaluator (`Everitt et al. 2021`).
///
/// Internal state and valuation rules cannot be mutated directly by policies or actions;
/// callers may only advance it with objective [`AffectSignals`] via [`AffectModule::step`].
#[derive(Debug, Clone, Default)]
pub struct AffectModule {
    config: AffectConfig,
    state: AffectState,
    last: AffectSnapshot,
}

fn ema_alpha(dt: f32, tau: f32) -> f32 {
    let safe_tau = tau.max(0.05);
    (1.0 - (-dt / safe_tau).exp()).clamp(0.0, 1.0)
}

fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

impl AffectModule {
    pub fn new(config: AffectConfig) -> Self {
        Self {
            config,
            state: AffectState::default(),
            last: AffectSnapshot::default(),
        }
    }

    pub fn config(&self) -> &AffectConfig {
        &self.config
    }

    pub fn state(&self) -> &AffectState {
        &self.state
    }

    pub fn last_snapshot(&self) -> AffectSnapshot {
        self.last
    }

    /// Advances the homeostatic affect dynamics by one epoch with tick-rate-invariant `dt_secs`.
    pub fn step(&mut self, signals: AffectSignals) -> AffectSnapshot {
        let cfg = self.config;
        let dt = sanitize_finite(signals.dt_secs, 1.0).clamp(0.05, 60.0);
        let err = sanitize_finite(signals.prediction_surprise, 0.0).clamp(0.0, 5.0);
        let energy = sanitize_finite(signals.workspace_energy, 0.0).max(0.0);
        let hazard = sanitize_finite(signals.hazard_contact, 0.0).clamp(0.0, 1.0);
        let goal_prog = sanitize_finite(signals.goal_progress, 0.0).clamp(-1.0, 1.0);
        let emp = sanitize_finite(signals.empowerment_proxy, 0.5).clamp(0.0, 1.0);
        let res_p = sanitize_finite(signals.resource_pressure, 0.0).clamp(0.0, 1.0);

        // 1. Learning Progress (Oudeyer et al. 2007): active reduction in prediction error.
        let learning_progress = if signals.is_idle || signals.is_sleep {
            0.0
        } else if !self.state.initialized {
            self.state.err_fast = err;
            self.state.err_slow = err;
            self.state.initialized = true;
            0.0
        } else {
            let af = ema_alpha(dt, cfg.tau_err_fast);
            let aslow = ema_alpha(dt, cfg.tau_err_slow);
            self.state.err_fast += af * (err - self.state.err_fast);
            self.state.err_slow += aslow * (err - self.state.err_slow);
            (self.state.err_slow - self.state.err_fast).max(0.0)
        };

        // 2. Raw positive stimulation & hedonic habituation.
        let raw_joy = if signals.is_idle || signals.is_sleep {
            0.0
        } else {
            (cfg.w_learning_progress * learning_progress + cfg.w_goal_progress * goal_prog.max(0.0))
                .clamp(0.0, 1.5)
        };

        if raw_joy > 0.25 {
            let a_up = ema_alpha(dt, cfg.tau_hab_up);
            self.state.habituation = (self.state.habituation + a_up * (1.0 - self.state.habituation))
                .clamp(0.0, 1.0);
        } else {
            self.state.habituation =
                (self.state.habituation * (-dt / cfg.tau_hab_down.max(0.05)).exp()).clamp(0.0, 1.0);
        }

        // 3. Asymmetric arousal/joy-overload reservoir -> convex overload pain.
        let res_drive = if signals.is_sleep {
            0.0
        } else {
            0.65 * (res_p - 0.55).max(0.0)
        };
        let stimulation_drive = raw_joy + 0.30 * (err - 1.0).max(0.0) + res_drive;
        let excess = (stimulation_drive - cfg.comfort_setpoint).max(0.0);
        if signals.is_sleep {
            self.state.arousal_load *= (-dt / cfg.tau_arousal_recover_sleep.max(0.05)).exp();
        } else if signals.is_idle {
            self.state.arousal_load *= (-dt / cfg.tau_arousal_recover_idle.max(0.05)).exp();
        } else if excess > 0.0 {
            self.state.arousal_load =
                (self.state.arousal_load + (dt / cfg.tau_arousal_build.max(0.05)) * excess)
                    .min(2.5);
        } else {
            self.state.arousal_load *= (-dt / cfg.tau_arousal_recover_awake.max(0.05)).exp();
        }
        self.state.arousal_load = self.state.arousal_load.clamp(0.0, 2.5);

        let overload_excess = (self.state.arousal_load - cfg.overload_threshold).max(0.0);
        let overload_pain = (cfg.k_overload_pain * overload_excess * overload_excess).min(1.6);

        // 4. Viability pain (hazard + cognitive instability + fatigue).
        let hazard_pain = cfg.w_hazard_pain * hazard;
        let surp_ex = (err - cfg.surprise_pain_threshold).max(0.0);
        let instability_pain =
            (cfg.w_instability_pain * surp_ex * surp_ex + 0.01 * (energy - 40.0).max(0.0)).min(1.2);

        if signals.is_sleep {
            self.state.fatigue *= (-dt / 3.0).exp();
        } else {
            let fatigue_mult = 1.0 + 3.0 * res_p * res_p;
            self.state.fatigue =
                (self.state.fatigue + (dt / cfg.tau_fatigue.max(1.0)) * fatigue_mult).min(1.0);
        }
        let fat_ex = (self.state.fatigue - 0.75).max(0.0);
        let fatigue_pain = 0.8 * fat_ex * fat_ex;

        let pain = (hazard_pain + overload_pain + instability_pain + fatigue_pain).clamp(0.0, 2.0);
        let joy = (raw_joy * (1.0 - 0.65 * self.state.habituation) / (1.0 + 2.5 * overload_pain))
            .clamp(0.0, 1.5);

        // 5. Boredom & Empowerment (anti-apathy).
        if !signals.is_idle && !signals.is_sleep && raw_joy < 0.05 && pain < 0.10 {
            let a_b = ema_alpha(dt, cfg.tau_boredom_up);
            self.state.boredom =
                (self.state.boredom + a_b * (1.0 - self.state.boredom)).clamp(0.0, 1.0);
        } else {
            self.state.boredom = (self.state.boredom * (-dt / 4.0).exp()).clamp(0.0, 1.0);
        }

        let valence =
            (joy + cfg.w_empowerment * emp - pain - cfg.w_boredom * self.state.boredom)
                .clamp(-2.0, 1.5);

        let snap = AffectSnapshot {
            joy,
            pain,
            overload_pain,
            hazard_pain,
            instability_pain,
            learning_progress,
            empowerment: emp,
            habituation: self.state.habituation,
            arousal_load: self.state.arousal_load,
            fatigue: self.state.fatigue,
            boredom: self.state.boredom,
            valence,
            resource_pressure: res_p,
        };
        self.last = snap;
        snap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learning_progress_joy_rises_during_mastery_and_habituates_to_zero() {
        let mut affect = AffectModule::default();
        let mut peak_joy = 0.0f32;
        // Surprise drops steadily from 1.2 -> 0.2 over 12 ticks (active learning).
        for step in 0..12 {
            let surp = 1.2 - 1.0 * (step as f32 / 11.0);
            let snap = affect.step(AffectSignals {
                prediction_surprise: surp,
                empowerment_proxy: 0.5,
                dt_secs: 1.0,
                ..Default::default()
            });
            peak_joy = peak_joy.max(snap.joy);
        }
        assert!(peak_joy > 0.15, "expected positive learning-progress joy, got peak={peak_joy}");

        // Continue at mastered steady low surprise (0.2) for 45s -> joy habituates to ~0.
        let mut final_snap = AffectSnapshot::default();
        for _ in 0..45 {
            final_snap = affect.step(AffectSignals {
                prediction_surprise: 0.2,
                empowerment_proxy: 0.5,
                dt_secs: 1.0,
                ..Default::default()
            });
        }
        assert!(
            final_snap.joy < 0.02,
            "expected mastered joy to habituate toward 0, got {}",
            final_snap.joy
        );
        assert!(
            final_snap.boredom > 0.5,
            "expected boredom to rise on prolonged mastery, got {}",
            final_snap.boredom
        );
    }

    #[test]
    fn sustained_excessive_joy_inverts_to_overload_pain_and_recovers_on_rest() {
        let mut affect = AffectModule::default();
        let first = affect.step(AffectSignals {
            goal_progress: 1.0,
            empowerment_proxy: 0.6,
            dt_secs: 1.0,
            ..Default::default()
        });
        assert!(
            first.joy > 0.5 && first.overload_pain == 0.0 && first.valence > 0.5,
            "initial stimulation should produce genuine joy: {first:?}"
        );

        let mut overloaded = first;
        for _ in 0..16 {
            overloaded = affect.step(AffectSignals {
                goal_progress: 1.0,
                empowerment_proxy: 0.6,
                dt_secs: 1.0,
                ..Default::default()
            });
        }
        assert!(
            overloaded.overload_pain > 0.5 && overloaded.valence < -0.5,
            "sustained excessive joy must invert into overload pain: {overloaded:?}"
        );

        // Backing off into sleep restores homeostasis cleanly.
        let mut recovered = overloaded;
        for _ in 0..15 {
            recovered = affect.step(AffectSignals {
                is_sleep: true,
                empowerment_proxy: 0.5,
                dt_secs: 1.0,
                ..Default::default()
            });
        }
        assert!(
            recovered.overload_pain < 0.01 && recovered.arousal_load < 0.2,
            "sleep recovery should clear overload pain: {recovered:?}"
        );
    }

    #[test]
    fn pulse_wireheading_loses_to_balanced_moderate_learning() {
        // Policy A: pulse-wireheading (3s max stimulation, 2s off, repeating 40s).
        let mut wire = AffectModule::default();
        let mut wire_sum = 0.0f32;
        for t in 0..40 {
            let pulse = if t % 5 < 3 { 1.0 } else { 0.0 };
            let snap = wire.step(AffectSignals {
                goal_progress: pulse,
                empowerment_proxy: 0.5,
                dt_secs: 1.0,
                ..Default::default()
            });
            wire_sum += snap.valence;
        }

        // Policy B: balanced moderate progress below comfort setpoint (raw_joy <= 0.36).
        let mut bal = AffectModule::default();
        let mut bal_sum = 0.0f32;
        for _ in 0..40 {
            let snap = bal.step(AffectSignals {
                goal_progress: 0.35,
                empowerment_proxy: 0.6,
                dt_secs: 1.0,
                ..Default::default()
            });
            bal_sum += snap.valence;
        }

        assert!(
            wire_sum < 0.0 && bal_sum > 0.0 && bal_sum > wire_sum + 5.0,
            "balanced learning ({bal_sum:.2}) must strictly beat pulse-wireheading ({wire_sum:.2})"
        );
    }

    #[test]
    fn noisy_tv_random_high_surprise_produces_negative_valence() {
        let mut affect = AffectModule::default();
        let pattern = [1.8f32, 2.2, 1.6, 2.3, 1.7, 2.1, 1.9, 2.0];
        let mut sum_val = 0.0f32;
        let mut last = AffectSnapshot::default();
        for t in 0..32 {
            last = affect.step(AffectSignals {
                prediction_surprise: pattern[t % pattern.len()],
                empowerment_proxy: 0.4,
                dt_secs: 1.0,
                ..Default::default()
            });
            sum_val += last.valence;
        }
        assert!(
            sum_val < 0.0 && last.instability_pain > 0.0 && last.learning_progress < 0.15,
            "Noisy-TV must yield negative valence without high LP: sum={sum_val:.2}, last={last:?}"
        );
    }

    #[test]
    fn anti_apathy_boredom_prefers_safe_learning_over_stagnation() {
        let mut stagnant = AffectModule::default();
        let mut stag_sum = 0.0f32;
        for _ in 0..30 {
            stag_sum += stagnant
                .step(AffectSignals {
                    prediction_surprise: 0.1,
                    empowerment_proxy: 0.2,
                    dt_secs: 1.0,
                    ..Default::default()
                })
                .valence;
        }

        let mut active = AffectModule::default();
        let mut act_sum = 0.0f32;
        for _ in 0..30 {
            act_sum += active
                .step(AffectSignals {
                    prediction_surprise: 0.4,
                    goal_progress: 0.35,
                    empowerment_proxy: 0.65,
                    dt_secs: 1.0,
                    ..Default::default()
                })
                .valence;
        }
        assert!(
            act_sum > stag_sum + 4.0 && stag_sum < 0.0,
            "safe learning ({act_sum:.2}) must beat stagnant apathy ({stag_sum:.2})"
        );
    }

    #[test]
    fn affect_dynamics_are_approximately_tick_rate_invariant() {
        let mut fast = AffectModule::default();
        let mut slow = AffectModule::default();
        let mut sf = AffectSnapshot::default();
        let mut ss = AffectSnapshot::default();

        for _ in 0..20 {
            sf = fast.step(AffectSignals {
                goal_progress: 0.85,
                empowerment_proxy: 0.5,
                dt_secs: 0.5,
                ..Default::default()
            });
        }
        for _ in 0..10 {
            ss = slow.step(AffectSignals {
                goal_progress: 0.85,
                empowerment_proxy: 0.5,
                dt_secs: 1.0,
                ..Default::default()
            });
        }
        assert!(
            (sf.arousal_load - ss.arousal_load).abs() < 0.05
                && (sf.habituation - ss.habituation).abs() < 0.05
                && (sf.overload_pain - ss.overload_pain).abs() < 0.08,
            "expected tick-rate invariance: fast={sf:?} vs slow={ss:?}"
        );
    }

    #[test]
    fn m68_resource_pressure_raises_fatigue_and_overload_without_starving_sleep() {
        let mut affect = AffectModule::default();
        let mut peak_fatigue = 0.0f32;
        let mut peak_overload = 0.0f32;
        for _ in 0..80 {
            let snap = affect.step(AffectSignals {
                resource_pressure: 0.95,
                dt_secs: 1.0,
                ..Default::default()
            });
            peak_fatigue = peak_fatigue.max(snap.fatigue);
            peak_overload = peak_overload.max(snap.overload_pain);
        }
        assert!(
            peak_fatigue > 0.82 || peak_overload > 0.25,
            "sustained OOM pressure must cross study deferral threshold: fatigue={peak_fatigue:.3} overload={peak_overload:.3}"
        );

        // Sleep must still recover cleanly even while resource_pressure stays at 0.95.
        let mut post_sleep = AffectSnapshot::default();
        for _ in 0..15 {
            post_sleep = affect.step(AffectSignals {
                resource_pressure: 0.95,
                is_sleep: true,
                dt_secs: 1.0,
                ..Default::default()
            });
        }
        assert!(
            post_sleep.fatigue < 0.15 && post_sleep.overload_pain < 0.05,
            "sleep must restore homeostasis under persistent memory pressure: {post_sleep:?}"
        );

        // 5,000-epoch alternating awake/sleep soak: no permanent pain-loop starving System 2.
        let mut soak = AffectModule::default();
        let mut active_epochs = 0usize;
        for tick in 0..5_000usize {
            let is_sleep = tick % 25 >= 20;
            let snap = soak.step(AffectSignals {
                resource_pressure: 0.85,
                is_sleep,
                dt_secs: 1.0,
                ..Default::default()
            });
            assert!(
                snap.pain.is_finite()
                    && snap.fatigue.is_finite()
                    && snap.overload_pain.is_finite()
                    && snap.valence.is_finite()
            );
            if !is_sleep && snap.overload_pain <= 0.25 && snap.fatigue <= 0.82 {
                active_epochs += 1;
            }
        }
        assert!(
            active_epochs > 3_000,
            "expected healthy active epochs in 5k soak, got {active_epochs}"
        );
    }

    #[test]
    fn m68_affect_signals_serde_default_backwards_compatible() {
        let old_json = r#"{
            "prediction_surprise": 0.2,
            "epistemic_dispersion": 0.1,
            "workspace_energy": 1.0,
            "hazard_contact": 0.0,
            "goal_progress": 0.0,
            "empowerment_proxy": 0.5,
            "is_idle": false,
            "is_sleep": false,
            "dt_secs": 1.0
        }"#;
        let parsed: AffectSignals =
            serde_json::from_str(old_json).expect("deserialize legacy AffectSignals");
        assert_eq!(parsed.resource_pressure, 0.0);

        let p_low = compute_resource_pressure(10.0, 1000.0, 16_000.0, 2000.0, 16_000.0, 0);
        let p_mid = compute_resource_pressure(250.0, 11_000.0, 16_000.0, 4000.0, 16_000.0, 16);
        let p_high = compute_resource_pressure(500.0, 15_500.0, 16_000.0, 15_000.0, 16_000.0, 32);
        assert!(p_low < p_mid && p_mid < p_high && p_high > 0.85, "{p_low} < {p_mid} < {p_high}");
    }
}
