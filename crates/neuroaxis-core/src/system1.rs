//! Pure domain contracts for Two-Plane System 1 (Non-Learning Autonomic) / System 2
//! (Deliberate Learning) execution (`M33`, `D-006`, `R-014..R-022`).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::MotorActionKind;

/// Fixed input feature width consumed by compiled System 1 autonomic skill policies.
pub const S1_OBS_DIM: usize = 16;

/// Stable identifier of a compiled, read-only System 1 autonomic skill (e.g. `"drive_corridor"`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SkillId(pub String);

impl SkillId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into().trim().to_ascii_lowercase())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SkillId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Compact fixed-size real-time sensory observation consumed by System 1 without heap allocation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct S1Observation {
    pub sensor_channels: [f32; 12],
    pub goal_heading_delta: f32,
    pub goal_distance: f32,
    pub affect_pain: f32,
    pub affect_overload_pain: f32,
    pub prediction_surprise: f32,
    pub timestamp_ms: u64,
}

fn clean_clamp(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        0.0
    }
}

impl S1Observation {
    /// Packs sanitized, bounded sensory + homeostatic signals into `[S1_OBS_DIM]`.
    pub fn to_feature_vec(self) -> [f32; S1_OBS_DIM] {
        let mut out = [0.0f32; S1_OBS_DIM];
        for (o, &v) in out.iter_mut().zip(self.sensor_channels.iter()).take(10) {
            *o = clean_clamp(v, -1.0, 1.0);
        }
        out[10] = clean_clamp(self.goal_heading_delta, -1.0, 1.0);
        out[11] = clean_clamp(self.goal_distance / 10.0, 0.0, 1.0);
        out[12] = clean_clamp(self.affect_pain * 0.5, 0.0, 1.0);
        out[13] = clean_clamp(self.affect_overload_pain * 0.5, 0.0, 1.0);
        out[14] = clean_clamp(self.prediction_surprise / 3.0, 0.0, 1.0);
        let front_prox = self.sensor_channels[2..6]
            .iter()
            .copied()
            .map(|v| clean_clamp(v, 0.0, 1.0))
            .fold(0.0f32, f32::max);
        out[15] = front_prox;
        out
    }
}

/// Real-time autonomic motor output emitted by System 1 after [`SafetyLayer`](crate) filtering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct S1ActionOutput {
    pub axes: [f32; 3],
    pub kind: MotorActionKind,
    pub chosen_primitive_idx: usize,
    pub confidence: f32,
    pub entropy: f32,
    pub skill_id: SkillId,
    pub safety_intervened: bool,
    pub safety_reason: Option<String>,
    pub latency_us: u64,
}

/// Reason a Non-Maskable Interrupt (NMI) was raised by the parallel Metacognitive Arbitrator
/// (`Daw et al. 2005`, `Lee et al. 2014`, `Norman & Shallice 1986`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NmiReason {
    PainSpike,
    OverloadPain,
    HighPolicyEntropy,
    PredictionSurpriseSpike,
    SafetyOverrideSustained,
    CaptureErrorGuard,
    Jepa1ForwardErrorSpike,
}

/// High-priority interrupt packet pushed from System 1's Arbitrator into System 2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmiSignal {
    pub reason: NmiReason,
    pub severity: f32,
    pub skill_id: SkillId,
    pub tick: u64,
    pub detail: String,
}

/// Current control-authority mode of the Metacognitive Arbitrator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArbitratorMode {
    #[default]
    System1Autonomic,
    HandoverPending,
    System2Deliberate,
}

/// Threshold configuration for the parallel Metacognitive Arbitrator.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArbitratorConfig {
    pub entropy_threshold: f32,
    pub pain_nmi_threshold: f32,
    pub overload_nmi_threshold: f32,
    pub surprise_nmi_threshold: f32,
    pub sustained_safety_ticks: u32,
    pub min_mastery_agreement: f32,
}

impl Default for ArbitratorConfig {
    fn default() -> Self {
        Self {
            entropy_threshold: 1.15,
            pain_nmi_threshold: 0.45,
            overload_nmi_threshold: 0.30,
            surprise_nmi_threshold: 1.25,
            sustained_safety_ticks: 3,
            min_mastery_agreement: 0.90,
        }
    }
}

/// Serializable telemetry snapshot summarizing System 1 execution and Arbitrator status.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct S1TelemetrySnapshot {
    pub active_skill: Option<String>,
    pub mode: ArbitratorMode,
    pub s1_ticks: u64,
    pub s1_mean_latency_us: f64,
    pub s1_max_latency_us: u64,
    pub safety_interventions: u64,
    pub nmi_count: u64,
    pub last_nmi: Option<NmiReason>,
    pub compiled_skills: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s1_observation_feature_vec_sanitizes_and_bounds() {
        let obs = S1Observation {
            sensor_channels: [
                f32::NAN,
                2.5,
                0.3,
                0.92,
                0.1,
                -0.2,
                0.0,
                0.0,
                0.0,
                f32::INFINITY,
                0.0,
                0.0,
            ],
            goal_heading_delta: -3.0,
            goal_distance: 25.0,
            affect_pain: 3.0,
            affect_overload_pain: 1.0,
            prediction_surprise: 6.0,
            timestamp_ms: 42,
        };
        let feat = obs.to_feature_vec();
        assert_eq!(feat.len(), S1_OBS_DIM);
        for v in feat {
            assert!(v.is_finite());
            assert!((-1.0..=1.0).contains(&v));
        }
        assert_eq!(feat[0], 0.0);
        assert_eq!(feat[1], 1.0);
        assert_eq!(feat[10], -1.0);
        assert_eq!(feat[11], 1.0);
        assert!((feat[15] - 0.92).abs() < 1e-6);
    }
}
