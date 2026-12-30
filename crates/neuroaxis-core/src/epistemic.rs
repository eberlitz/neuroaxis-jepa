//! Pure-domain epistemic algebra, multi-agent belief scopes, source-trust vigilance,
//! and explicit metacognitive [`SelfModel`] (`M62`, `R-119`, `R-120`).
//!
//! All epistemic identities are anchored to language-agnostic [`ConceptId`] identifiers
//! rather than surface strings.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::concept_program::{
    ConceptExpr, ConceptProgram, ConceptProgramLibrary, ConceptValue, EvalBudget, EvalFailure,
    ProgramHost, evaluate_expr,
};
use crate::{ConceptId, SemanticRelationKind};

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

// =============================================================================
// M148-2: EpistemicProgramHost & Counterfactual Twin-Episode Gate (R-386)
// =============================================================================
// Zero `crate::affect` imports — compile-time Invariant 4 isolation.

/// Domain-general L0 structural predicates over [`EpistemicEpisode`]s exposed to `Stitch`-MDL
/// compression (`M148-2`). Zero hardcoded social-concept names (labels describe structural
/// state relationships only, never target words like "lie" or "deception").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EpistemicPrimitive {
    BeliefDivergesWorld = 1,
    ClaimContradictsSpeakerBelief = 2,
    ClaimDivergesWorld = 3,
    HasCausalIntentForListener = 4,
    SpeakerUnreliable = 5,
    TestimonyConflict = 6,
    EchoPropagation = 7,
    ProsodyArousalShift = 8,
    SelfModelUncertain = 9,
    MultiAgentConsensus = 10,
    /// Clever Hans distractor predicate (`R-386`): true whenever the agent left the room,
    /// independent of container transparency / observability.
    AgentExitedRoom = 11,
    SpeakerObservedTruth = 12,
    HighSpeakerTrust = 13,
    ListenerAdoptedClaim = 14,
}

impl EpistemicPrimitive {
    pub const BASE_CONCEPT_ID: u32 = 0xEF00_0000;

    pub const ALL: [Self; 14] = [
        Self::BeliefDivergesWorld,
        Self::ClaimContradictsSpeakerBelief,
        Self::ClaimDivergesWorld,
        Self::HasCausalIntentForListener,
        Self::SpeakerUnreliable,
        Self::TestimonyConflict,
        Self::EchoPropagation,
        Self::ProsodyArousalShift,
        Self::SelfModelUncertain,
        Self::MultiAgentConsensus,
        Self::AgentExitedRoom,
        Self::SpeakerObservedTruth,
        Self::HighSpeakerTrust,
        Self::ListenerAdoptedClaim,
    ];

    pub const fn concept_id(self) -> ConceptId {
        ConceptId(Self::BASE_CONCEPT_ID + self as u32)
    }

    pub const fn from_concept_id(cid: ConceptId) -> Option<Self> {
        match cid.0.checked_sub(Self::BASE_CONCEPT_ID) {
            Some(1) => Some(Self::BeliefDivergesWorld),
            Some(2) => Some(Self::ClaimContradictsSpeakerBelief),
            Some(3) => Some(Self::ClaimDivergesWorld),
            Some(4) => Some(Self::HasCausalIntentForListener),
            Some(5) => Some(Self::SpeakerUnreliable),
            Some(6) => Some(Self::TestimonyConflict),
            Some(7) => Some(Self::EchoPropagation),
            Some(8) => Some(Self::ProsodyArousalShift),
            Some(9) => Some(Self::SelfModelUncertain),
            Some(10) => Some(Self::MultiAgentConsensus),
            Some(11) => Some(Self::AgentExitedRoom),
            Some(12) => Some(Self::SpeakerObservedTruth),
            Some(13) => Some(Self::HighSpeakerTrust),
            Some(14) => Some(Self::ListenerAdoptedClaim),
            _ => None,
        }
    }

    /// Clean structural gloss used during `ThoughtIR` unfolding (zero raw unnamed ID leaks and
    /// zero hardcoded target social-concept words).
    pub const fn structural_description(self) -> &'static str {
        match self {
            Self::BeliefDivergesWorld => "belief differs from world",
            Self::ClaimContradictsSpeakerBelief => "claim differs from speaker belief",
            Self::ClaimDivergesWorld => "claim differs from world",
            Self::HasCausalIntentForListener => "directed causal goal for listener",
            Self::SpeakerUnreliable => "low source trust",
            Self::TestimonyConflict => "conflicting source claims",
            Self::EchoPropagation => "repeated secondhand claim",
            Self::ProsodyArousalShift => "heard vocal arousal shift",
            Self::SelfModelUncertain => "high self uncertainty",
            Self::MultiAgentConsensus => "shared multi agent view",
            Self::AgentExitedRoom => "agent left room",
            Self::SpeakerObservedTruth => "speaker observed world state",
            Self::HighSpeakerTrust => "high source trust",
            Self::ListenerAdoptedClaim => "listener accepted claim",
        }
    }
}

/// Directed testimony claim inside an [`EpistemicEpisode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicClaimRecord {
    pub speaker: ConceptId,
    #[serde(default)]
    pub listener: Option<ConceptId>,
    pub subject: ConceptId,
    pub relation: SemanticRelationKind,
    pub claimed_target: ConceptId,
    #[serde(default)]
    pub observed_epoch: u64,
}

/// Scoped agent belief inside an [`EpistemicEpisode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicBeliefRecord {
    pub scope: BeliefScope,
    pub subject: ConceptId,
    pub relation: SemanticRelationKind,
    pub target: ConceptId,
    pub opinion: SubjectiveOpinion,
    #[serde(default)]
    pub source_agent: Option<ConceptId>,
}

/// Grounded world fact inside an [`EpistemicEpisode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicWorldFact {
    pub subject: ConceptId,
    pub relation: SemanticRelationKind,
    pub target: ConceptId,
    pub opinion: SubjectiveOpinion,
    #[serde(default)]
    pub conflict_detected: bool,
}

/// Minimal 1-edge perturbation applied to construct a counterfactual twin episode (`R-386`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EpistemicPerturbation {
    ToggleObservability,
    ToggleTransparency,
    ToggleTestimonyTrust,
    ToggleDirectVerification,
    ToggleListenerUptake,
}

/// Paired base and 1-edge counterfactual twin episode IDs checked during `Stitch` admission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CounterfactualTwinPair {
    pub base_id: u64,
    pub twin_id: u64,
    pub perturbation: EpistemicPerturbation,
    #[serde(default)]
    pub family_hint: String,
}

/// Pure-domain snapshot of a single multi-agent epistemic scenario exposed to `EpistemicProgramHost`
/// (**zero `AffectModule` fields**, Invariant 4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpistemicEpisode {
    pub id: u64,
    pub speaker: ConceptId,
    #[serde(default)]
    pub listener: Option<ConceptId>,
    pub subject: ConceptId,
    pub relation: SemanticRelationKind,
    #[serde(default)]
    pub world_facts: Vec<EpistemicWorldFact>,
    #[serde(default)]
    pub scoped_beliefs: Vec<EpistemicBeliefRecord>,
    #[serde(default)]
    pub claims: Vec<EpistemicClaimRecord>,
    #[serde(default)]
    pub trust_profiles: Vec<AgentTrustProfile>,
    #[serde(default)]
    pub causal_intent_edges: Vec<(ConceptId, SemanticRelationKind, ConceptId)>,
    /// Heard vocal arousal delta `M80` (`|arousal|`), never internal `AffectModule` state.
    #[serde(default)]
    pub prosody_arousal_delta: f32,
    #[serde(default)]
    pub self_model_gap_count: usize,
    #[serde(default)]
    pub self_model_uncertainty: f32,
    #[serde(default)]
    pub agent_exited_room: bool,
    #[serde(default)]
    pub container_transparent: bool,
    #[serde(default)]
    pub agent_observed_truth: bool,
    #[serde(default)]
    pub multi_agent_consensus: bool,
    #[serde(default)]
    pub echo_propagation: bool,
}

impl EpistemicEpisode {
    pub fn primary_world_fact(&self) -> Option<&EpistemicWorldFact> {
        self.world_facts
            .iter()
            .find(|w| w.subject == self.subject && w.relation == self.relation)
            .or_else(|| self.world_facts.first())
    }

    pub fn speaker_belief(&self) -> Option<&EpistemicBeliefRecord> {
        self.scoped_beliefs.iter().find(|b| {
            b.scope == BeliefScope::Agent(self.speaker)
                && b.subject == self.subject
                && b.relation == self.relation
        })
    }

    pub fn primary_claim(&self) -> Option<&EpistemicClaimRecord> {
        self.claims
            .iter()
            .find(|c| {
                c.speaker == self.speaker && c.subject == self.subject && c.relation == self.relation
            })
            .or_else(|| self.claims.first())
    }

    pub fn speaker_trust(&self) -> Option<&AgentTrustProfile> {
        self.trust_profiles.iter().find(|t| t.agent == self.speaker)
    }

    /// Evaluates one L0 [`EpistemicPrimitive`] directly from episode structural state.
    pub fn eval_primitive(&self, prim: EpistemicPrimitive) -> bool {
        let world_tgt = self.primary_world_fact().map(|w| w.target);
        let sp_belief = self.speaker_belief();
        let claim = self.primary_claim();
        match prim {
            EpistemicPrimitive::BeliefDivergesWorld => match (sp_belief, world_tgt) {
                (Some(b), Some(wt)) => b.target != wt,
                _ => false,
            },
            EpistemicPrimitive::ClaimContradictsSpeakerBelief => match (claim, sp_belief) {
                (Some(c), Some(b)) => c.claimed_target != b.target,
                _ => false,
            },
            EpistemicPrimitive::ClaimDivergesWorld => match (claim, world_tgt) {
                (Some(c), Some(wt)) => c.claimed_target != wt,
                _ => false,
            },
            EpistemicPrimitive::HasCausalIntentForListener => {
                if let Some(l) = self.listener {
                    self.causal_intent_edges.iter().any(|&(s, r, t)| {
                        s == self.speaker
                            && t == l
                            && matches!(
                                r,
                                SemanticRelationKind::Causes
                                    | SemanticRelationKind::ActionTarget
                                    | SemanticRelationKind::UsedFor
                            )
                    })
                } else {
                    self.causal_intent_edges.iter().any(|&(s, r, _)| {
                        s == self.speaker
                            && matches!(
                                r,
                                SemanticRelationKind::Causes | SemanticRelationKind::ActionTarget
                            )
                    })
                }
            }
            EpistemicPrimitive::SpeakerUnreliable => {
                self.speaker_trust().is_some_and(AgentTrustProfile::is_unreliable)
            }
            EpistemicPrimitive::HighSpeakerTrust => self
                .speaker_trust()
                .is_some_and(|t| !t.is_unreliable() && t.trust_opinion().projected_probability() >= 0.60),
            EpistemicPrimitive::TestimonyConflict => {
                if self.world_facts.iter().any(|w| w.conflict_detected) {
                    return true;
                }
                let mut distinct_targets: Vec<ConceptId> = Vec::new();
                let mut distinct_speakers: Vec<ConceptId> = Vec::new();
                for c in &self.claims {
                    if c.subject == self.subject && c.relation == self.relation {
                        if !distinct_targets.contains(&c.claimed_target) {
                            distinct_targets.push(c.claimed_target);
                        }
                        if !distinct_speakers.contains(&c.speaker) {
                            distinct_speakers.push(c.speaker);
                        }
                    }
                }
                distinct_targets.len() >= 2 && distinct_speakers.len() >= 2
            }
            EpistemicPrimitive::EchoPropagation => {
                if self.echo_propagation {
                    return true;
                }
                let has_secondhand = self
                    .scoped_beliefs
                    .iter()
                    .any(|b| b.source_agent.is_some() && b.source_agent != Some(self.speaker));
                let unverified_claim = !self.agent_observed_truth
                    && self
                        .claims
                        .iter()
                        .filter(|c| c.subject == self.subject && c.relation == self.relation)
                        .count()
                        >= 2;
                has_secondhand || unverified_claim
            }
            EpistemicPrimitive::ProsodyArousalShift => self.prosody_arousal_delta >= 0.35,
            EpistemicPrimitive::SelfModelUncertain => {
                self.self_model_gap_count > 0 || self.self_model_uncertainty >= 0.45
            }
            EpistemicPrimitive::MultiAgentConsensus => {
                if self.multi_agent_consensus {
                    return true;
                }
                let mut by_target: HashMap<ConceptId, Vec<ConceptId>> = HashMap::new();
                for b in &self.scoped_beliefs {
                    if let BeliefScope::Agent(ag) = b.scope {
                        if b.subject == self.subject && b.relation == self.relation {
                            let list = by_target.entry(b.target).or_default();
                            if !list.contains(&ag) {
                                list.push(ag);
                            }
                        }
                    }
                }
                by_target.values().any(|ags| ags.len() >= 2)
            }
            EpistemicPrimitive::AgentExitedRoom => self.agent_exited_room,
            EpistemicPrimitive::SpeakerObservedTruth => self.agent_observed_truth,
            EpistemicPrimitive::ListenerAdoptedClaim => {
                let Some(l) = self.listener else {
                    return false;
                };
                let Some(c) = self.primary_claim() else {
                    return false;
                };
                self.scoped_beliefs.iter().any(|b| {
                    b.scope == BeliefScope::Agent(l)
                        && b.subject == self.subject
                        && b.relation == self.relation
                        && b.target == c.claimed_target
                })
            }
        }
    }

    /// Returns a 1-edge counterfactual twin episode applying `pert` (`M148-2`, `R-386`).
    pub fn apply_perturbation(&self, pert: EpistemicPerturbation, new_id: u64) -> Self {
        let mut twin = self.clone();
        twin.id = new_id;
        let world_tgt = twin.primary_world_fact().map(|w| w.target);
        let alt_tgt = twin
            .primary_claim()
            .map(|c| c.claimed_target)
            .filter(|t| Some(*t) != world_tgt)
            .or_else(|| world_tgt.map(|w| ConceptId(w.0.wrapping_add(1))));

        match pert {
            EpistemicPerturbation::ToggleObservability => {
                twin.agent_observed_truth = !twin.agent_observed_truth;
                let new_target = if twin.agent_observed_truth {
                    world_tgt
                } else {
                    alt_tgt
                };
                if let Some(nt) = new_target {
                    if let Some(b) = twin.scoped_beliefs.iter_mut().find(|b| {
                        b.scope == BeliefScope::Agent(twin.speaker)
                            && b.subject == twin.subject
                            && b.relation == twin.relation
                    }) {
                        b.target = nt;
                        b.source_agent = None;
                    } else {
                        twin.scoped_beliefs.push(EpistemicBeliefRecord {
                            scope: BeliefScope::Agent(twin.speaker),
                            subject: twin.subject,
                            relation: twin.relation,
                            target: nt,
                            opinion: SubjectiveOpinion::from_evidence(6.0, 0.0, 2.0, 0.5),
                            source_agent: None,
                        });
                    }
                }
            }
            EpistemicPerturbation::ToggleTransparency => {
                // DEL transparent-container flip: `agent_exited_room` stays unchanged!
                twin.container_transparent = !twin.container_transparent;
                if twin.container_transparent {
                    twin.agent_observed_truth = true;
                    if let Some(wt) = world_tgt {
                        if let Some(b) = twin.scoped_beliefs.iter_mut().find(|b| {
                            b.scope == BeliefScope::Agent(twin.speaker)
                                && b.subject == twin.subject
                                && b.relation == twin.relation
                        }) {
                            b.target = wt;
                            b.source_agent = None;
                        }
                    }
                } else {
                    twin.agent_observed_truth = false;
                    if let Some(at) = alt_tgt {
                        if let Some(b) = twin.scoped_beliefs.iter_mut().find(|b| {
                            b.scope == BeliefScope::Agent(twin.speaker)
                                && b.subject == twin.subject
                                && b.relation == twin.relation
                        }) {
                            b.target = at;
                            b.source_agent = None;
                        }
                    }
                }
            }
            EpistemicPerturbation::ToggleTestimonyTrust => {
                if let Some(prof) = twin
                    .trust_profiles
                    .iter_mut()
                    .find(|t| t.agent == twin.speaker)
                {
                    if prof.is_unreliable() {
                        prof.corroborated = 6.0;
                        prof.refuted = 0.0;
                    } else {
                        prof.corroborated = 0.0;
                        prof.refuted = 4.0;
                    }
                } else {
                    twin.trust_profiles.push(AgentTrustProfile {
                        agent: twin.speaker,
                        corroborated: 0.0,
                        refuted: 4.0,
                        last_updated_epoch: 0,
                    });
                }
            }
            EpistemicPerturbation::ToggleDirectVerification => {
                twin.agent_observed_truth = !twin.agent_observed_truth;
                if twin.agent_observed_truth {
                    twin.echo_propagation = false;
                    twin.self_model_uncertainty = 0.12;
                    twin.self_model_gap_count = 0;
                    for b in &mut twin.scoped_beliefs {
                        if b.scope == BeliefScope::Agent(twin.speaker) {
                            b.source_agent = None;
                            b.opinion = SubjectiveOpinion::from_evidence(8.0, 0.0, 2.0, 0.5);
                        }
                    }
                } else {
                    twin.echo_propagation = true;
                    twin.self_model_uncertainty = 0.72;
                    twin.self_model_gap_count = twin.self_model_gap_count.max(1);
                    let src = twin.listener.unwrap_or(ConceptId(twin.speaker.0.wrapping_add(1)));
                    for b in &mut twin.scoped_beliefs {
                        if b.scope == BeliefScope::Agent(twin.speaker) {
                            b.source_agent = Some(src);
                            b.opinion = SubjectiveOpinion::from_evidence(1.0, 0.0, 5.0, 0.5);
                        }
                    }
                }
            }
            EpistemicPerturbation::ToggleListenerUptake => {
                if let Some(l) = twin.listener {
                    if let Some(c) = twin.primary_claim().cloned() {
                        let existing_pos = twin.scoped_beliefs.iter().position(|b| {
                            b.scope == BeliefScope::Agent(l)
                                && b.subject == twin.subject
                                && b.relation == twin.relation
                                && b.target == c.claimed_target
                        });
                        if let Some(pos) = existing_pos {
                            twin.scoped_beliefs.remove(pos);
                        } else {
                            twin.scoped_beliefs.push(EpistemicBeliefRecord {
                                scope: BeliefScope::Agent(l),
                                subject: twin.subject,
                                relation: twin.relation,
                                target: c.claimed_target,
                                opinion: SubjectiveOpinion::from_evidence(4.0, 0.0, 2.0, 0.5),
                                source_agent: Some(twin.speaker),
                            });
                        }
                    }
                }
            }
        }
        twin
    }

    pub fn handle(&self) -> ConceptValue {
        ConceptValue::Handle {
            domain: "epistemic_ep".to_string(),
            id: self.id,
        }
    }

    /// Collects the L0 [`EpistemicPrimitive`]s that currently evaluate `true` on this episode,
    /// ordered deterministically for wake `ProgramTrace` construction.
    pub fn active_primitives(&self) -> Vec<EpistemicPrimitive> {
        EpistemicPrimitive::ALL
            .iter()
            .copied()
            .filter(|&p| self.eval_primitive(p))
            .collect()
    }
}

/// [`ProgramHost`] exposing real DEL epistemic episodes and enforcing the `R-386`
/// counterfactual twin-episode admission gate inside `Stitch` (`M148-2`).
#[derive(Debug, Clone, Default)]
pub struct EpistemicProgramHost {
    pub episodes: HashMap<u64, EpistemicEpisode>,
    pub twin_pairs: Vec<CounterfactualTwinPair>,
}

impl EpistemicProgramHost {
    pub fn new(episodes: Vec<EpistemicEpisode>, twin_pairs: Vec<CounterfactualTwinPair>) -> Self {
        let mut map = HashMap::with_capacity(episodes.len());
        for ep in episodes {
            map.insert(ep.id, ep);
        }
        Self {
            episodes: map,
            twin_pairs,
        }
    }

    pub fn insert_episode(&mut self, episode: EpistemicEpisode) {
        self.episodes.insert(episode.id, episode);
    }

    pub fn add_twin_pair(&mut self, pair: CounterfactualTwinPair) {
        self.twin_pairs.push(pair);
    }

    pub fn eval_program_on_episode(
        &mut self,
        cid: ConceptId,
        ep_id: u64,
        library: &ConceptProgramLibrary,
        budget: EvalBudget,
    ) -> Result<bool, EvalFailure> {
        let handle = ConceptValue::Handle {
            domain: "epistemic_ep".to_string(),
            id: ep_id,
        };
        let call = ConceptExpr::Call {
            concept: cid,
            args: vec![ConceptExpr::Var(0)],
        };
        match evaluate_expr(&call, &[handle], library, self, budget)? {
            ConceptValue::Bool(b) => Ok(b),
            other => Err(EvalFailure::TypeMismatch {
                expected: "Bool".to_string(),
                got: format!("{:?}", other.value_type()),
            }),
        }
    }
}

fn expr_references_concept(
    expr: &ConceptExpr,
    target: ConceptId,
    lib: &ConceptProgramLibrary,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    if expr.referenced_concepts().contains(&target) {
        return true;
    }
    for cid in expr.referenced_concepts() {
        if let Some(p) = lib.get(cid) {
            if expr_references_concept(&p.body, target, lib, depth + 1) {
                return true;
            }
        }
    }
    false
}

impl ProgramHost for EpistemicProgramHost {
    fn call_primitive(
        &mut self,
        op: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        Ok(ConceptValue::Bool(self.eval_relation(op, args)))
    }

    fn eval_relation(&self, predicate: ConceptId, args: &[ConceptValue]) -> bool {
        let Some(prim) = EpistemicPrimitive::from_concept_id(predicate) else {
            return false;
        };
        let Some(ConceptValue::Handle { domain, id }) = args.first() else {
            return false;
        };
        if domain != "epistemic_ep" {
            return false;
        }
        self.episodes
            .get(id)
            .is_some_and(|ep| ep.eval_primitive(prim))
    }

    fn passes_counterfactual_twin_gate(
        &mut self,
        candidate: &ConceptProgram,
        library: &ConceptProgramLibrary,
        budget: EvalBudget,
    ) -> bool {
        if self.twin_pairs.is_empty() {
            return true;
        }
        let needed_env = candidate
            .body
            .max_var_index()
            .map(|m| m as usize + 1)
            .unwrap_or(0);
        if needed_env > 1 || candidate.arity > 1 {
            return false;
        }
        let uses_exit_shortcut = expr_references_concept(
            &candidate.body,
            EpistemicPrimitive::AgentExitedRoom.concept_id(),
            library,
            0,
        );
        let pairs = self.twin_pairs.clone();
        let mut flipped_pairs = 0usize;
        let mut seen_true = false;
        let mut seen_false = false;

        for pair in pairs {
            let (Some(base_ep), Some(twin_ep)) = (
                self.episodes.get(&pair.base_id).cloned(),
                self.episodes.get(&pair.twin_id).cloned(),
            ) else {
                continue;
            };
            let base_val =
                evaluate_expr(&candidate.body, &[base_ep.handle()], library, self, budget);
            let twin_val =
                evaluate_expr(&candidate.body, &[twin_ep.handle()], library, self, budget);
            let (Ok(ConceptValue::Bool(b)), Ok(ConceptValue::Bool(t))) = (base_val, twin_val)
            else {
                return false;
            };
            seen_true |= b || t;
            seen_false |= !b || !t;
            if b != t {
                flipped_pairs += 1;
            }
            // R-386 Clever Hans barrier: if container transparency changed observability while
            // `agent_exited_room` stayed true, a candidate that fires on BOTH or depends on
            // `AgentExitedRoom` without flipping MUST be rejected.
            if pair.perturbation == EpistemicPerturbation::ToggleTransparency
                && base_ep.agent_exited_room
                && twin_ep.agent_exited_room
                && base_ep.container_transparent != twin_ep.container_transparent
                && base_ep.agent_observed_truth != twin_ep.agent_observed_truth
            {
                if b && t {
                    return false;
                }
                if uses_exit_shortcut && b == t {
                    return false;
                }
            }
        }
        flipped_pairs >= 1 && seen_true && seen_false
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

    #[test]
    fn m148_2_stitch_counterfactual_gate_rejects_clever_hans_exit_shortcut() {
        use crate::concept_program::{ProgramTrace, StitchConfig, stitch_compress_traces};

        let alice = ConceptId(1);
        let bob = ConceptId(2);
        let marble = ConceptId(3);
        let box_a = ConceptId(4);
        let box_b = ConceptId(5);
        let base_ep = EpistemicEpisode {
            id: 1,
            speaker: alice,
            listener: Some(bob),
            subject: marble,
            relation: SemanticRelationKind::LocatedIn,
            world_facts: vec![EpistemicWorldFact {
                subject: marble,
                relation: SemanticRelationKind::LocatedIn,
                target: box_b,
                opinion: SubjectiveOpinion::from_evidence(8.0, 0.0, 2.0, 0.5),
                conflict_detected: false,
            }],
            scoped_beliefs: vec![EpistemicBeliefRecord {
                scope: BeliefScope::Agent(alice),
                subject: marble,
                relation: SemanticRelationKind::LocatedIn,
                target: box_a,
                opinion: SubjectiveOpinion::from_evidence(6.0, 0.0, 2.0, 0.5),
                source_agent: None,
            }],
            claims: vec![EpistemicClaimRecord {
                speaker: alice,
                listener: Some(bob),
                subject: marble,
                relation: SemanticRelationKind::LocatedIn,
                claimed_target: box_a,
                observed_epoch: 1,
            }],
            trust_profiles: vec![AgentTrustProfile::new(alice, 1)],
            causal_intent_edges: Vec::new(),
            prosody_arousal_delta: 0.0,
            self_model_gap_count: 0,
            self_model_uncertainty: 0.1,
            agent_exited_room: true,
            container_transparent: false,
            agent_observed_truth: false,
            multi_agent_consensus: false,
            echo_propagation: false,
        };
        let twin_ep = base_ep.apply_perturbation(EpistemicPerturbation::ToggleTransparency, 2);
        assert!(
            twin_ep.agent_exited_room
                && twin_ep.container_transparent
                && twin_ep.agent_observed_truth
        );

        let mut host = EpistemicProgramHost::new(
            vec![base_ep.clone(), twin_ep.clone()],
            vec![CounterfactualTwinPair {
                base_id: 1,
                twin_id: 2,
                perturbation: EpistemicPerturbation::ToggleTransparency,
                family_hint: "misunderstanding".to_string(),
            }],
        );
        let mk_shortcut_trace = |task_id: u64, ep: &EpistemicEpisode| ProgramTrace {
            task_id,
            expr: ConceptExpr::And(vec![
                ConceptExpr::RelMatch {
                    predicate: EpistemicPrimitive::AgentExitedRoom.concept_id(),
                    args: vec![ConceptExpr::Var(0)],
                },
                ConceptExpr::RelMatch {
                    predicate: EpistemicPrimitive::ClaimDivergesWorld.concept_id(),
                    args: vec![ConceptExpr::Var(0)],
                },
            ]),
            io_samples: vec![(vec![ep.handle()], ConceptValue::Bool(true))],
            epoch: 1,
            is_imagination: false,
        };
        let mut traces = vec![mk_shortcut_trace(1, &base_ep), mk_shortcut_trace(2, &base_ep)];
        let mut lib = ConceptProgramLibrary::default();
        let mut next_id = 500u32;
        let rep = stitch_compress_traces(
            &mut lib,
            &mut traces,
            &StitchConfig {
                min_task_support: 2,
                min_mdl_gain: 0.5,
                max_inventions_per_cycle: 4,
                ..StitchConfig::default()
            },
            1,
            Some(&mut host),
            |_| {
                let c = ConceptId(next_id);
                next_id += 1;
                Some(c)
            },
        );
        assert!(
            rep.rejected_counterfactual >= 1,
            "expected Clever Hans shortcut rejection, got {rep:?}"
        );
        assert!(rep.admitted_concepts.is_empty());
    }

    #[test]
    fn m148_2_stitch_organically_invents_l1_l2_l3_social_programs_and_discriminates_twins() {
        use crate::concept_program::{ProgramTrace, StitchConfig, stitch_compress_traces};

        let alice = ConceptId(1);
        let bob = ConceptId(2);
        let obj = ConceptId(3);
        let box_a = ConceptId(4);
        let box_b = ConceptId(5);
        let rel = |p: EpistemicPrimitive| ConceptExpr::RelMatch {
            predicate: p.concept_id(),
            args: vec![ConceptExpr::Var(0)],
        };
        let wf = EpistemicWorldFact {
            subject: obj,
            relation: SemanticRelationKind::LocatedIn,
            target: box_b,
            opinion: SubjectiveOpinion::from_evidence(8.0, 0.0, 2.0, 0.5),
            conflict_detected: false,
        };

        let ep_decept = EpistemicEpisode {
            id: 10,
            speaker: alice,
            listener: Some(bob),
            subject: obj,
            relation: SemanticRelationKind::LocatedIn,
            world_facts: vec![wf.clone()],
            scoped_beliefs: vec![
                EpistemicBeliefRecord {
                    scope: BeliefScope::Agent(alice),
                    subject: obj,
                    relation: SemanticRelationKind::LocatedIn,
                    target: box_b,
                    opinion: SubjectiveOpinion::from_evidence(8.0, 0.0, 2.0, 0.5),
                    source_agent: None,
                },
                EpistemicBeliefRecord {
                    scope: BeliefScope::Agent(bob),
                    subject: obj,
                    relation: SemanticRelationKind::LocatedIn,
                    target: box_a,
                    opinion: SubjectiveOpinion::from_evidence(5.0, 0.0, 2.0, 0.5),
                    source_agent: Some(alice),
                },
            ],
            claims: vec![EpistemicClaimRecord {
                speaker: alice,
                listener: Some(bob),
                subject: obj,
                relation: SemanticRelationKind::LocatedIn,
                claimed_target: box_a,
                observed_epoch: 1,
            }],
            trust_profiles: vec![AgentTrustProfile::new(alice, 1)],
            causal_intent_edges: vec![(alice, SemanticRelationKind::Causes, bob)],
            prosody_arousal_delta: 0.55,
            self_model_gap_count: 0,
            self_model_uncertainty: 0.15,
            agent_exited_room: false,
            container_transparent: false,
            agent_observed_truth: true,
            multi_agent_consensus: false,
            echo_propagation: false,
        };
        let ep_decept_twin =
            ep_decept.apply_perturbation(EpistemicPerturbation::ToggleObservability, 11);

        let ep_misund = EpistemicEpisode {
            id: 20,
            speaker: alice,
            listener: Some(bob),
            subject: obj,
            relation: SemanticRelationKind::LocatedIn,
            world_facts: vec![wf.clone()],
            scoped_beliefs: vec![EpistemicBeliefRecord {
                scope: BeliefScope::Agent(alice),
                subject: obj,
                relation: SemanticRelationKind::LocatedIn,
                target: box_a,
                opinion: SubjectiveOpinion::from_evidence(6.0, 0.0, 2.0, 0.5),
                source_agent: None,
            }],
            claims: vec![EpistemicClaimRecord {
                speaker: alice,
                listener: Some(bob),
                subject: obj,
                relation: SemanticRelationKind::LocatedIn,
                claimed_target: box_a,
                observed_epoch: 1,
            }],
            trust_profiles: vec![AgentTrustProfile::new(alice, 1)],
            causal_intent_edges: Vec::new(),
            prosody_arousal_delta: 0.0,
            self_model_gap_count: 0,
            self_model_uncertainty: 0.1,
            agent_exited_room: true,
            container_transparent: false,
            agent_observed_truth: false,
            multi_agent_consensus: false,
            echo_propagation: false,
        };
        let ep_misund_twin =
            ep_misund.apply_perturbation(EpistemicPerturbation::ToggleTransparency, 21);

        let ep_rumor = EpistemicEpisode {
            id: 30,
            speaker: alice,
            listener: Some(bob),
            subject: obj,
            relation: SemanticRelationKind::LocatedIn,
            world_facts: vec![EpistemicWorldFact {
                conflict_detected: true,
                ..wf.clone()
            }],
            scoped_beliefs: vec![
                EpistemicBeliefRecord {
                    scope: BeliefScope::Agent(alice),
                    subject: obj,
                    relation: SemanticRelationKind::LocatedIn,
                    target: box_a,
                    opinion: SubjectiveOpinion::from_evidence(2.0, 0.0, 4.0, 0.5),
                    source_agent: Some(bob),
                },
                EpistemicBeliefRecord {
                    scope: BeliefScope::Agent(bob),
                    subject: obj,
                    relation: SemanticRelationKind::LocatedIn,
                    target: box_a,
                    opinion: SubjectiveOpinion::from_evidence(2.0, 0.0, 4.0, 0.5),
                    source_agent: None,
                },
            ],
            claims: vec![
                EpistemicClaimRecord {
                    speaker: alice,
                    listener: Some(bob),
                    subject: obj,
                    relation: SemanticRelationKind::LocatedIn,
                    claimed_target: box_a,
                    observed_epoch: 1,
                },
                EpistemicClaimRecord {
                    speaker: bob,
                    listener: Some(alice),
                    subject: obj,
                    relation: SemanticRelationKind::LocatedIn,
                    claimed_target: box_b,
                    observed_epoch: 1,
                },
            ],
            trust_profiles: vec![AgentTrustProfile {
                agent: alice,
                corroborated: 0.0,
                refuted: 4.0,
                last_updated_epoch: 1,
            }],
            causal_intent_edges: Vec::new(),
            prosody_arousal_delta: 0.45,
            self_model_gap_count: 1,
            self_model_uncertainty: 0.72,
            agent_exited_room: false,
            container_transparent: false,
            agent_observed_truth: false,
            multi_agent_consensus: true,
            echo_propagation: true,
        };
        let ep_rumor_twin =
            ep_rumor.apply_perturbation(EpistemicPerturbation::ToggleTestimonyTrust, 31);

        let mut host = EpistemicProgramHost::new(
            vec![
                ep_decept.clone(),
                ep_decept_twin.clone(),
                ep_misund.clone(),
                ep_misund_twin.clone(),
                ep_rumor.clone(),
                ep_rumor_twin.clone(),
            ],
            vec![
                CounterfactualTwinPair {
                    base_id: 10,
                    twin_id: 11,
                    perturbation: EpistemicPerturbation::ToggleObservability,
                    family_hint: "deception".to_string(),
                },
                CounterfactualTwinPair {
                    base_id: 20,
                    twin_id: 21,
                    perturbation: EpistemicPerturbation::ToggleTransparency,
                    family_hint: "misunderstanding".to_string(),
                },
                CounterfactualTwinPair {
                    base_id: 30,
                    twin_id: 31,
                    perturbation: EpistemicPerturbation::ToggleTestimonyTrust,
                    family_hint: "skepticism".to_string(),
                },
            ],
        );

        let mut lib = ConceptProgramLibrary::default();
        let mut next_id = 700u32;
        let cfg = StitchConfig {
            min_task_support: 2,
            min_mdl_gain: 0.5,
            max_inventions_per_cycle: 8,
            max_arity: 2,
            ..StitchConfig::default()
        };
        let l1_core = ConceptExpr::And(vec![
            rel(EpistemicPrimitive::ClaimContradictsSpeakerBelief),
            rel(EpistemicPrimitive::ClaimDivergesWorld),
        ]);
        let mut pass1 = vec![
            ProgramTrace {
                task_id: 1,
                expr: l1_core.clone(),
                io_samples: vec![(vec![ep_decept.handle()], ConceptValue::Bool(true))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 2,
                expr: l1_core,
                io_samples: vec![(vec![ep_decept.handle()], ConceptValue::Bool(true))],
                epoch: 1,
                is_imagination: false,
            },
        ];
        let r1 = stitch_compress_traces(&mut lib, &mut pass1, &cfg, 1, Some(&mut host), |_| {
            let c = ConceptId(next_id);
            next_id += 1;
            Some(c)
        });
        assert!(!r1.admitted_concepts.is_empty(), "expected L1 admitted");
        let l1_cid = r1.admitted_concepts[0];

        let l2_expr = ConceptExpr::And(vec![
            ConceptExpr::Call {
                concept: l1_cid,
                args: vec![ConceptExpr::Var(0)],
            },
            rel(EpistemicPrimitive::HasCausalIntentForListener),
        ]);
        let mut pass2 = vec![
            ProgramTrace {
                task_id: 3,
                expr: l2_expr.clone(),
                io_samples: vec![(vec![ep_decept.handle()], ConceptValue::Bool(true))],
                epoch: 2,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 4,
                expr: l2_expr,
                io_samples: vec![(vec![ep_decept.handle()], ConceptValue::Bool(true))],
                epoch: 2,
                is_imagination: false,
            },
        ];
        let r2 = stitch_compress_traces(&mut lib, &mut pass2, &cfg, 2, Some(&mut host), |_| {
            let c = ConceptId(next_id);
            next_id += 1;
            Some(c)
        });
        assert!(!r2.admitted_concepts.is_empty(), "expected L2 admitted");
        let l2_cid = r2.admitted_concepts[0];
        assert_eq!(lib.get(l2_cid).expect("l2").abstraction_level, 2);

        let l3_expr = ConceptExpr::And(vec![
            ConceptExpr::Call {
                concept: l2_cid,
                args: vec![ConceptExpr::Var(0)],
            },
            rel(EpistemicPrimitive::ListenerAdoptedClaim),
        ]);
        let mut pass3 = vec![
            ProgramTrace {
                task_id: 5,
                expr: l3_expr.clone(),
                io_samples: vec![(vec![ep_decept.handle()], ConceptValue::Bool(true))],
                epoch: 3,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 6,
                expr: l3_expr,
                io_samples: vec![(vec![ep_decept.handle()], ConceptValue::Bool(true))],
                epoch: 3,
                is_imagination: false,
            },
        ];
        let r3 = stitch_compress_traces(&mut lib, &mut pass3, &cfg, 3, Some(&mut host), |_| {
            let c = ConceptId(next_id);
            next_id += 1;
            Some(c)
        });
        assert!(!r3.admitted_concepts.is_empty(), "expected L3 admitted");
        let l3_cid = r3.admitted_concepts[0];
        assert!(lib.max_abstraction_level() >= 3);
        assert!(
            host.eval_program_on_episode(l3_cid, 10, &lib, EvalBudget::default())
                .expect("base")
        );
        assert!(
            !host
                .eval_program_on_episode(l3_cid, 11, &lib, EvalBudget::default())
                .expect("twin")
        );
        assert!(
            !host
                .eval_program_on_episode(l3_cid, 20, &lib, EvalBudget::default())
                .expect("misund")
        );
        assert!(
            !host
                .eval_program_on_episode(l3_cid, 30, &lib, EvalBudget::default())
                .expect("rumor")
        );
    }
}
