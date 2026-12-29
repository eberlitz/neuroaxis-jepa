//! Pure-domain epistemic algebra, multi-agent belief scopes, source-trust vigilance,
//! and explicit metacognitive [`SelfModel`] (`M62`, `R-119`, `R-120`).
//!
//! All epistemic identities are anchored to language-agnostic [`ConceptId`] identifiers
//! rather than surface strings.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ConceptId;

/// Subjective Logic opinion tuple `(belief, disbelief, uncertainty, base_rate)` (`R-119`, Jøsang 2016).
///
/// Maintains the invariant `belief >= 0`, `disbelief >= 0`, `uncertainty >= 0`, and
/// `belief + disbelief + uncertainty == 1.0`. Explicitly separates **conflicting evidence**
/// (`belief ≈ disbelief`, low `uncertainty`) from **ignorance / staleness** (high `uncertainty`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SubjectiveOpinion {
    pub belief: f32,
    pub disbelief: f32,
    pub uncertainty: f32,
    pub base_rate: f32,
}

impl Default for SubjectiveOpinion {
    fn default() -> Self {
        Self::vacuous(0.5)
    }
}

impl SubjectiveOpinion {
    /// Constructs a normalized Subjective Logic opinion, clamping non-finite or negative components.
    pub fn new_clamped(belief: f32, disbelief: f32, uncertainty: f32, base_rate: f32) -> Self {
        let b = if belief.is_finite() { belief.max(0.0) } else { 0.0 };
        let d = if disbelief.is_finite() {
            disbelief.max(0.0)
        } else {
            0.0
        };
        let u = if uncertainty.is_finite() {
            uncertainty.max(0.0)
        } else {
            0.0
        };
        let a = if base_rate.is_finite() {
            base_rate.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let sum = b + d + u;
        if sum <= 1e-8 {
            Self {
                belief: 0.0,
                disbelief: 0.0,
                uncertainty: 1.0,
                base_rate: a,
            }
        } else {
            let inv = 1.0 / sum;
            Self {
                belief: b * inv,
                disbelief: d * inv,
                uncertainty: u * inv,
                base_rate: a,
            }
        }
    }

    /// Returns a vacuous (maximally uncertain) opinion with prior `base_rate`.
    pub fn vacuous(base_rate: f32) -> Self {
        Self::new_clamped(0.0, 0.0, 1.0, base_rate)
    }

    /// Maps positive/negative evidence counts `(pos, neg)` with non-informative prior weight
    /// `prior_weight` (`W > 0`, typically `2.0`) to a Subjective Logic opinion.
    pub fn from_evidence(pos: f32, neg: f32, prior_weight: f32, base_rate: f32) -> Self {
        let p = if pos.is_finite() { pos.max(0.0) } else { 0.0 };
        let n = if neg.is_finite() { neg.max(0.0) } else { 0.0 };
        let w = if prior_weight.is_finite() {
            prior_weight.max(1e-4)
        } else {
            2.0
        };
        let denom = p + n + w;
        Self::new_clamped(p / denom, n / denom, w / denom, base_rate)
    }

    /// Returns the scalar projected probability `P = b + a * u`.
    pub fn projected_probability(&self) -> f32 {
        (self.belief + self.base_rate * self.uncertainty).clamp(0.0, 1.0)
    }

    /// Jøsang (2016) trust-discounting operator (`source_trust ⊗ self`):
    /// scales `self`'s belief/disbelief by `source_trust.belief` and routes distrust/ignorance
    /// into `uncertainty`.
    pub fn discount(&self, source_trust: &Self) -> Self {
        let bt = source_trust.belief.clamp(0.0, 1.0);
        let b = bt * self.belief;
        let d = bt * self.disbelief;
        let u = (1.0 - b - d).clamp(0.0, 1.0);
        Self::new_clamped(b, d, u, self.base_rate)
    }

    /// Jøsang (2016) cumulative belief fusion (`self ⊕ other`) for independent evidence sources.
    /// Handles both non-dogmatic (`u_a + u_b - u_a*u_b > 0`) and dogmatic (`u_a == u_b == 0`) limits
    /// without division-by-zero or NaN.
    pub fn cumulative_fuse(&self, other: &Self) -> Self {
        let ua = self.uncertainty.clamp(0.0, 1.0);
        let ub = other.uncertainty.clamp(0.0, 1.0);
        let kappa = ua + ub - ua * ub;
        let a = if (ua - ub).abs() < 1e-6 {
            0.5 * (self.base_rate + other.base_rate)
        } else {
            let denom = 2.0 - ua - ub;
            if denom.abs() > 1e-6 {
                (self.base_rate * (1.0 - ua) + other.base_rate * (1.0 - ub)) / denom
            } else {
                0.5 * (self.base_rate + other.base_rate)
            }
        };
        if kappa <= 1e-6 {
            // Dogmatic limit: equal-weight average of two dogmatic opinions.
            let b = 0.5 * (self.belief + other.belief);
            let d = 0.5 * (self.disbelief + other.disbelief);
            return Self::new_clamped(b, d, 0.0, a);
        }
        let inv_k = 1.0 / kappa;
        let b = (self.belief * ub + other.belief * ua) * inv_k;
        let d = (self.disbelief * ub + other.disbelief * ua) * inv_k;
        let u = (ua * ub) * inv_k;
        Self::new_clamped(b, d, u, a)
    }

    /// Applies epistemic staleness decay over `elapsed_epochs` with half-life `half_life_epochs`,
    /// transferring decayed `belief` and `disbelief` mass into `uncertainty`.
    pub fn staleness_decay(&self, elapsed_epochs: u64, half_life_epochs: f32) -> Self {
        if elapsed_epochs == 0 || !half_life_epochs.is_finite() || half_life_epochs <= 1e-4 {
            return *self;
        }
        let retain = 0.5f32.powf((elapsed_epochs as f32) / half_life_epochs).clamp(0.0, 1.0);
        let b = self.belief * retain;
        let d = self.disbelief * retain;
        let u = (1.0 - b - d).clamp(0.0, 1.0);
        Self::new_clamped(b, d, u, self.base_rate)
    }
}

/// Epistemic attribution scope for a belief (`R-114` SymbolicToM, `R-118` DEL).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BeliefScope {
    /// Neuroaxis's own grounded world-state belief.
    World,
    /// First-order attributed belief: `Believes(agent, fact)`.
    Agent(ConceptId),
    /// Second-order nested belief: `Believes(holder, Believes(about, fact))`.
    NestedAgent {
        holder: ConceptId,
        about: ConceptId,
    },
}

/// Per-speaker epistemic vigilance reputation (`R-119`, Sperber et al. 2010).
///
/// Tracks corroborated vs. refuted testimony with asymmetric vigilance: false/refuted claims
/// erode source trust `1.5×` faster than single true claims build it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentTrustProfile {
    pub agent: ConceptId,
    pub corroborated: f32,
    pub refuted: f32,
    pub last_updated_epoch: u64,
}

impl AgentTrustProfile {
    /// Creates a new neutral trust profile (mild prior `corroborated = 1.0`, `refuted = 0.0`).
    pub fn new(agent: ConceptId, epoch: u64) -> Self {
        Self {
            agent,
            corroborated: 1.0,
            refuted: 0.0,
            last_updated_epoch: epoch,
        }
    }

    /// Converts accumulated testimony track record into a Subjective Logic trust opinion (`W = 2.0`).
    pub fn trust_opinion(&self) -> SubjectiveOpinion {
        SubjectiveOpinion::from_evidence(self.corroborated, self.refuted, 2.0, 0.5)
    }

    /// Records a corroborated claim from this agent.
    pub fn record_corroboration(&mut self, weight: f32, epoch: u64) {
        if weight.is_finite() && weight > 0.0 {
            self.corroborated += weight;
        }
        self.last_updated_epoch = self.last_updated_epoch.max(epoch);
    }

    /// Records a refuted/false claim from this agent with `1.5×` epistemic-vigilance penalty.
    pub fn record_refutation(&mut self, weight: f32, epoch: u64) {
        if weight.is_finite() && weight > 0.0 {
            self.refuted += 1.5 * weight;
        }
        self.last_updated_epoch = self.last_updated_epoch.max(epoch);
    }

    /// Returns `true` when this speaker's track record indicates unreliability/deception.
    pub fn is_unreliable(&self) -> bool {
        let op = self.trust_opinion();
        op.disbelief > op.belief || op.projected_probability() < 0.40
    }
}

/// Liveness record for a single sensor, decoder, or tool capability in [`SelfModel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityEntry {
    pub active: bool,
    pub last_heartbeat_epoch: u64,
    pub detail: String,
}

/// Metacognitive Know-Do-Abstain action selected by [`SelfModel`] (`R-120`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KnowDoAbstain {
    /// Proceed with answering or acting on the current belief.
    Answer,
    /// Belief is uncertain/borderline; seek corroboration or ask a clarifying question first.
    ReCheck,
    /// Required capability is offline, belief is stale, or sources conflict irreconcilably; abstain honestly.
    Abstain,
}

/// Structured output of [`SelfModel::evaluate_decision_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetacognitiveDecision {
    pub action: KnowDoAbstain,
    pub calibrated_confidence: f32,
    pub reason: String,
}

/// Second-order metacognitive calibration statistics (`R-120`, Maniscalco & Lau 2012, Fleming & Daw 2017).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    pub sample_count: usize,
    /// Non-parametric Type-2 AUROC (rank discrimination between correct and incorrect predictions;
    /// `0.5` = chance, `1.0` = perfect metacognitive sensitivity).
    pub type2_auroc: f32,
    /// 10-bin Expected Calibration Error (`0.0` = perfectly calibrated).
    pub ece: f32,
    /// Mean squared probability error (`0.0` = perfect).
    pub brier: f32,
}

/// Explicit metacognitive Self-Model tracking sensor/decoder/tool liveness, belief staleness policy,
/// and running second-order confidence calibration (`M62`, `R-120`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelfModel {
    pub capabilities: BTreeMap<String, CapabilityEntry>,
    pub staleness_half_life_epochs: f32,
    pub abstain_uncertainty_threshold: f32,
    pub recheck_uncertainty_threshold: f32,
    #[serde(default)]
    history: Vec<(f32, bool)>,
    #[serde(default = "default_self_model_max_history")]
    max_history: usize,
}

fn default_self_model_max_history() -> usize {
    512
}

impl Default for SelfModel {
    fn default() -> Self {
        let mut capabilities = BTreeMap::new();
        for (name, active, detail) in [
            ("text_io", true, "grounded text input/output"),
            ("associative_memory", true, "dual-tier semantic & episodic memory"),
            ("vision_cam", false, "live camera stream offline"),
            ("mic_audio", false, "live microphone stream offline"),
            ("tactile", false, "tactile force-torque sensor offline"),
            ("mujoco_3d", false, "3D MuJoCo embodiment offline"),
            ("thought_realizer", false, "DedicatedNeuralRealizer not mounted"),
            ("voice_synth", false, "native formant voice synth not mounted"),
        ] {
            capabilities.insert(
                name.to_string(),
                CapabilityEntry {
                    active,
                    last_heartbeat_epoch: 0,
                    detail: detail.to_string(),
                },
            );
        }
        Self {
            capabilities,
            staleness_half_life_epochs: 50.0,
            abstain_uncertainty_threshold: 0.62,
            recheck_uncertainty_threshold: 0.42,
            history: Vec::new(),
            max_history: default_self_model_max_history(),
        }
    }
}

impl SelfModel {
    /// Read-only count of failed calibration observations and inactive capabilities for
    /// Invariant-4-safe `SelfModelAbstentionGap` abstraction induction (`M140-4`).
    pub fn abstention_gap_summary(&self) -> (usize, usize) {
        let failed_cal = self
            .history
            .iter()
            .filter(|(conf, ok)| !*ok || *conf < 1.0 - self.abstain_uncertainty_threshold)
            .count();
        let inactive_caps = self.capabilities.values().filter(|c| !c.active).count();
        (failed_cal, inactive_caps)
    }

    /// Registers or updates the liveness status of a named sensor, decoder, or tool capability.
    pub fn set_capability(
        &mut self,
        name: impl Into<String>,
        active: bool,
        epoch: u64,
        detail: impl Into<String>,
    ) {
        self.capabilities.insert(
            name.into(),
            CapabilityEntry {
                active,
                last_heartbeat_epoch: epoch,
                detail: detail.into(),
            },
        );
    }

    /// Returns `true` when the named capability is currently registered and active.
    pub fn is_capability_active(&self, name: &str) -> bool {
        self.capabilities.get(name).map(|c| c.active).unwrap_or(false)
    }

    /// Returns an explicit abstention explanation if `capability` is offline or unknown.
    pub fn abstention_reason_for(&self, capability: &str) -> Option<String> {
        match self.capabilities.get(capability) {
            Some(c) if c.active => None,
            Some(c) => Some(format!("capability '{capability}' is offline ({})", c.detail)),
            None => Some(format!("capability '{capability}' is not available")),
        }
    }

    /// Records a `(predicted_confidence, was_correct)` outcome into the bounded calibration ring.
    pub fn record_outcome(&mut self, predicted_confidence: f32, was_correct: bool) {
        let c = if predicted_confidence.is_finite() {
            predicted_confidence.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let cap = self.max_history.max(16);
        if self.history.len() >= cap {
            let drop_n = self.history.len() + 1 - cap;
            self.history.drain(0..drop_n);
        }
        self.history.push((c, was_correct));
    }

    /// Clears recorded calibration history (e.g. between isolated benchmark suites).
    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    /// Computes exact non-parametric Type-2 AUROC (Mann-Whitney U), 10-bin ECE, and Brier score.
    pub fn calibration_metrics(&self) -> CalibrationMetrics {
        let n = self.history.len();
        if n == 0 {
            return CalibrationMetrics {
                sample_count: 0,
                type2_auroc: 0.5,
                ece: 0.0,
                brier: 0.0,
            };
        }

        // Exact pairwise Mann-Whitney U Type-2 AUROC (with 0.5 credit for ties).
        let mut pos_vals = Vec::new();
        let mut neg_vals = Vec::new();
        let mut brier_sum = 0.0f64;
        let mut bin_count = [0usize; 10];
        let mut bin_conf = [0.0f64; 10];
        let mut bin_acc = [0.0f64; 10];

        for &(conf, correct) in &self.history {
            let y = if correct { 1.0f64 } else { 0.0f64 };
            let cf = conf as f64;
            brier_sum += (cf - y) * (cf - y);
            let idx = ((conf * 10.0).floor() as usize).min(9);
            bin_count[idx] += 1;
            bin_conf[idx] += cf;
            bin_acc[idx] += y;
            if correct {
                pos_vals.push(conf);
            } else {
                neg_vals.push(conf);
            }
        }

        let type2_auroc = if pos_vals.is_empty() || neg_vals.is_empty() {
            1.0
        } else {
            let mut wins = 0.0f64;
            for &p in &pos_vals {
                for &q in &neg_vals {
                    if p > q + 1e-6 {
                        wins += 1.0;
                    } else if (p - q).abs() <= 1e-6 {
                        wins += 0.5;
                    }
                }
            }
            (wins / ((pos_vals.len() * neg_vals.len()) as f64)) as f32
        };

        let mut ece = 0.0f64;
        for i in 0..10 {
            if bin_count[i] > 0 {
                let c_mean = bin_conf[i] / (bin_count[i] as f64);
                let a_mean = bin_acc[i] / (bin_count[i] as f64);
                ece += ((bin_count[i] as f64) / (n as f64)) * (c_mean - a_mean).abs();
            }
        }

        CalibrationMetrics {
            sample_count: n,
            type2_auroc: type2_auroc.clamp(0.0, 1.0),
            ece: ece.clamp(0.0, 1.0) as f32,
            brier: (brier_sum / (n as f64)).clamp(0.0, 1.0) as f32,
        }
    }

    /// Evaluates the second-order Know-Do-Abstain decision gate (`R-120`), fusing required
    /// capability liveness, Subjective Logic `uncertainty`, and `JEPA-2` `epistemic_dispersion`.
    pub fn evaluate_decision_gate(
        &self,
        raw_confidence: f32,
        jepa_dispersion: f32,
        subjective_uncertainty: f32,
        required_capability: Option<&str>,
    ) -> MetacognitiveDecision {
        if let Some(cap) = required_capability {
            if let Some(reason) = self.abstention_reason_for(cap) {
                return MetacognitiveDecision {
                    action: KnowDoAbstain::Abstain,
                    calibrated_confidence: 0.05,
                    reason,
                };
            }
        }

        let raw = if raw_confidence.is_finite() {
            raw_confidence.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let disp = if jepa_dispersion.is_finite() {
            jepa_dispersion.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u = if subjective_uncertainty.is_finite() {
            subjective_uncertainty.clamp(0.0, 1.0)
        } else {
            0.5
        };

        // Combined epistemic certainty: penalize both subjective uncertainty (staleness/conflict)
        // and JEPA-2 multi-branch dispersion.
        let certainty = (1.0 - u) * (1.0 - 0.55 * disp);
        let calibrated = (raw * (0.35 + 0.65 * certainty)).clamp(0.02, 0.99);

        if u >= self.abstain_uncertainty_threshold || calibrated < 0.28 {
            MetacognitiveDecision {
                action: KnowDoAbstain::Abstain,
                calibrated_confidence: calibrated,
                reason: format!(
                    "epistemic uncertainty too high (u={u:.2}, disp={disp:.2}, conf={calibrated:.2})"
                ),
            }
        } else if u >= self.recheck_uncertainty_threshold || disp >= 0.60 {
            MetacognitiveDecision {
                action: KnowDoAbstain::ReCheck,
                calibrated_confidence: calibrated,
                reason: format!(
                    "borderline epistemic uncertainty (u={u:.2}, disp={disp:.2}) — corroborate before committing"
                ),
            }
        } else {
            MetacognitiveDecision {
                action: KnowDoAbstain::Answer,
                calibrated_confidence: calibrated,
                reason: "grounded within calibrated epistemic bounds".to_string(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subjective_opinion_invariants_discount_fuse_and_staleness() {
        let strong = SubjectiveOpinion::from_evidence(8.0, 0.0, 2.0, 0.5);
        assert!((strong.belief + strong.disbelief + strong.uncertainty - 1.0).abs() < 1e-5);
        assert!(strong.belief > 0.75);
        assert!(strong.projected_probability() > 0.85);

        // Trust discounting with low-trust speaker transfers belief into uncertainty.
        let low_trust = SubjectiveOpinion::from_evidence(0.0, 6.0, 2.0, 0.5);
        let discounted = strong.discount(&low_trust);
        assert!((discounted.belief + discounted.disbelief + discounted.uncertainty - 1.0).abs() < 1e-5);
        assert!(discounted.uncertainty > 0.90);

        // Cumulative fusion of two positive sources increases belief and decreases uncertainty.
        let a = SubjectiveOpinion::from_evidence(3.0, 0.0, 2.0, 0.5);
        let b = SubjectiveOpinion::from_evidence(3.0, 0.0, 2.0, 0.5);
        let fused = a.cumulative_fuse(&b);
        assert!(fused.belief > a.belief);
        assert!(fused.uncertainty < a.uncertainty);

        // Dogmatic limit (u == 0) stays finite and normalized.
        let dog_a = SubjectiveOpinion::new_clamped(1.0, 0.0, 0.0, 0.5);
        let dog_b = SubjectiveOpinion::new_clamped(0.0, 1.0, 0.0, 0.5);
        let dog_f = dog_a.cumulative_fuse(&dog_b);
        assert!(dog_f.belief.is_finite() && (dog_f.belief - 0.5).abs() < 1e-5);
        assert!((dog_f.disbelief - 0.5).abs() < 1e-5);

        // Staleness decay shifts belief mass into uncertainty over time.
        let stale = strong.staleness_decay(150, 50.0);
        assert!(stale.uncertainty > 0.85);
        assert!(stale.belief < 0.15);
    }

    #[test]
    fn agent_trust_profile_penalizes_refutation_asymmetrically() {
        let mut p = AgentTrustProfile::new(ConceptId(1), 0);
        assert!(!p.is_unreliable());
        p.record_corroboration(1.0, 1);
        let good_p = p.trust_opinion().projected_probability();
        assert!(good_p > 0.65);

        p.record_refutation(2.0, 2);
        assert!(p.is_unreliable());
        assert!(p.trust_opinion().projected_probability() < 0.45);
    }

    #[test]
    fn self_model_abstains_offline_stale_and_computes_auroc_ece() {
        let mut sm = SelfModel::default();
        assert!(sm.is_capability_active("text_io"));
        assert!(!sm.is_capability_active("vision_cam"));

        let d_off = sm.evaluate_decision_gate(0.95, 0.05, 0.10, Some("vision_cam"));
        assert_eq!(d_off.action, KnowDoAbstain::Abstain);

        sm.set_capability("vision_cam", true, 10, "v4l2 live");
        let d_on = sm.evaluate_decision_gate(0.95, 0.05, 0.10, Some("vision_cam"));
        assert_eq!(d_on.action, KnowDoAbstain::Answer);

        let d_stale = sm.evaluate_decision_gate(0.90, 0.10, 0.78, Some("text_io"));
        assert_eq!(d_stale.action, KnowDoAbstain::Abstain);

        // Well-calibrated outcomes yield high Type-2 AUROC and low ECE.
        for _ in 0..20 {
            sm.record_outcome(0.92, true);
            sm.record_outcome(0.12, false);
        }
        let cal = sm.calibration_metrics();
        assert_eq!(cal.sample_count, 40);
        assert!(cal.type2_auroc > 0.99, "auroc={}", cal.type2_auroc);
        assert!(cal.ece < 0.15, "ece={}", cal.ece);
    }
}
