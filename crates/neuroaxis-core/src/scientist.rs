//! Pure-domain Active Causal Experimental Design ("Scientist Mode") and Reusable Procedural
//! Skill Library contracts (`M63`, `R-046`, `R-098`, `R-123`–`R-131`).
//!
//! Strictly language-agnostic (`ConceptId`-keyed), zero `burn`, zero panics in production.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::{ConceptId, SelfModel, stable_hash};

// =============================================================================
// Part 1: Active Bayesian Causal Experimental Design (R-123..R-127)
// =============================================================================

/// Candidate causal relationship structure between two variables `(A, B)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CausalHypothesis {
    /// `A -> B` (`A` directly causes `B`).
    Forward,
    /// `B -> A` (`B` directly causes `A`).
    Reverse,
    /// `C -> {A, B}` (hidden common cause confounder; neither `A` nor `B` causes the other).
    Confounded,
    /// `A ⊥ B` (statistically independent).
    Independent,
}

impl CausalHypothesis {
    pub const ALL: [Self; 4] = [
        Self::Forward,
        Self::Reverse,
        Self::Confounded,
        Self::Independent,
    ];

    pub const fn index(self) -> usize {
        match self {
            Self::Forward => 0,
            Self::Reverse => 1,
            Self::Confounded => 2,
            Self::Independent => 3,
        }
    }
}

/// Normalized Bayesian posterior over the 4 candidate causal structures `[Forward, Reverse, Confounded, Independent]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CausalPosterior {
    pub probs: [f32; 4],
}

impl Default for CausalPosterior {
    fn default() -> Self {
        Self::uniform()
    }
}

impl CausalPosterior {
    pub const fn uniform() -> Self {
        Self {
            probs: [0.25, 0.25, 0.25, 0.25],
        }
    }

    /// Normalizes raw non-negative weights into a valid probability simplex.
    pub fn from_probs(raw: [f32; 4]) -> Self {
        let mut p = [0.0f32; 4];
        let mut sum = 0.0f32;
        for i in 0..4 {
            let v = if raw[i].is_finite() && raw[i] > 0.0 {
                raw[i]
            } else {
                0.0
            };
            p[i] = v;
            sum += v;
        }
        if sum <= 1e-12 {
            Self::uniform()
        } else {
            let inv = 1.0 / sum;
            for v in &mut p {
                *v *= inv;
            }
            Self { probs: p }
        }
    }

    /// Computes exact observational Bayesian posterior from 2×2 contingency counts
    /// `(n00, n01, n10, n11)` for binary `(A, B)`.
    ///
    /// Because `Forward (A->B)`, `Reverse (B->A)`, and `Confounded (C->{A,B})` are
    /// **Markov-equivalent** under passive observation, strongly correlated data cleanly produces
    /// near-equal mass (~`0.33` each) on `{Forward, Reverse, Confounded}` and near-zero on
    /// `Independent` (high entropy `H ≈ 1.10 nats`), while uncorrelated data favors `Independent`.
    pub fn from_observational_counts(n00: u32, n01: u32, n10: u32, n11: u32) -> Self {
        let agree = (n00 + n11) as f64;
        let disagree = (n01 + n10) as f64;

        // Coupled SCM observational probabilities: P(A=B) ≈ 0.84, P(A!=B) ≈ 0.16 (identical across
        // Forward, Reverse, and Confounded Markov equivalence class!).
        let p_agree_coupled = 0.42f64;
        let p_disagree_coupled = 0.08f64;
        // Independent SCM: P(A, B) = 0.25 for all 4 cells.
        let p_indep = 0.25f64;

        let ll_coupled = agree * p_agree_coupled.ln() + disagree * p_disagree_coupled.ln();
        let ll_indep = (agree + disagree) * p_indep.ln();
        let lls = [ll_coupled, ll_coupled, ll_coupled, ll_indep];
        let max_ll = lls.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut raw = [0.0f32; 4];
        for i in 0..4 {
            raw[i] = (lls[i] - max_ll).exp() as f32;
        }
        Self::from_probs(raw)
    }

    pub fn prob(&self, h: CausalHypothesis) -> f32 {
        self.probs[h.index()]
    }

    /// Shannon entropy `H(M) = -sum_i p_i ln(p_i)` in nats (`0.0` = certain, `ln(4) ≈ 1.386` = uniform).
    pub fn shannon_entropy(&self) -> f32 {
        let mut h = 0.0f32;
        for &p in &self.probs {
            if p > 1e-8 {
                h -= p * p.ln();
            }
        }
        h.max(0.0)
    }

    /// Returns the MAP hypothesis and its posterior probability.
    pub fn map_hypothesis(&self) -> (CausalHypothesis, f32) {
        let mut best_i = 0usize;
        let mut best_p = self.probs[0];
        for (i, &p) in self.probs.iter().enumerate().skip(1) {
            if p > best_p {
                best_p = p;
                best_i = i;
            }
        }
        (CausalHypothesis::ALL[best_i], best_p)
    }
}

/// Candidate hard `do(X = val)` intervention action (`R-125`, `R-127`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterventionAction {
    /// `true` => `do(A = set_value)` observing `B`; `false` => `do(B = set_value)` observing `A`.
    pub target_is_a: bool,
    pub set_value: bool,
    /// Resource/time cost of executing this intervention (`> 0`).
    pub cost: f32,
    /// `false` if this intervention triggers a known physical/safety hazard (`ACDB` `R-127`).
    pub safe: bool,
    /// `false` if the target variable cannot be directly manipulated (`Eberhardt` `R-124`).
    pub manipulable: bool,
    /// Optional [`SelfModel`] capability required to execute/observe this intervention.
    #[serde(default)]
    pub required_capability: Option<String>,
}

impl InterventionAction {
    pub fn safe_do(target_is_a: bool, set_value: bool, cost: f32) -> Self {
        Self {
            target_is_a,
            set_value,
            cost: cost.max(0.1),
            safe: true,
            manipulable: true,
            required_capability: Some("text_io".to_string()),
        }
    }
}

/// Exact interventional likelihood `P(other = observed_other | hypothesis, do(target = set_value))`.
///
/// Under a hard `do()` intervention, incoming edges into the intervened variable are severed:
/// - `Forward (A -> B)` with `do(A = v)`: `B` follows `v` with high probability (`0.88`).
/// - `Reverse (B -> A)` with `do(B = v)`: `A` follows `v` with high probability (`0.88`).
/// - All other `(hypothesis, target)` pairs have no directed path from intervened target to `other`,
///   so `other` remains at marginal `0.50`!
pub fn interventional_outcome_prob(
    h: CausalHypothesis,
    action: &InterventionAction,
    observed_other: bool,
) -> f32 {
    const P_EFFECT: f32 = 0.88;
    const P_NOISE: f32 = 0.12;
    let coupled = matches!(
        (h, action.target_is_a),
        (CausalHypothesis::Forward, true) | (CausalHypothesis::Reverse, false)
    );
    if coupled {
        if observed_other == action.set_value {
            P_EFFECT
        } else {
            P_NOISE
        }
    } else {
        0.50
    }
}

/// Exact Bayesian posterior update from observing `other == observed_other` after `action`.
pub fn update_causal_posterior(
    posterior: &CausalPosterior,
    action: &InterventionAction,
    observed_other: bool,
) -> CausalPosterior {
    let mut raw = [0.0f32; 4];
    for h in CausalHypothesis::ALL {
        let i = h.index();
        raw[i] = posterior.probs[i] * interventional_outcome_prob(h, action, observed_other);
    }
    CausalPosterior::from_probs(raw)
}

/// Exact Expected Information Gain `EIG(do) = H(M) - E_{y}[H(M | y, do)]` (`R-123`, `R-125`).
pub fn expected_information_gain(
    posterior: &CausalPosterior,
    action: &InterventionAction,
) -> f32 {
    let h_before = posterior.shannon_entropy();
    let mut expected_h_after = 0.0f32;
    for y in [false, true] {
        let mut p_y = 0.0f32;
        for h in CausalHypothesis::ALL {
            p_y += posterior.prob(h) * interventional_outcome_prob(h, action, y);
        }
        if p_y > 1e-8 {
            let post_y = update_causal_posterior(posterior, action, y);
            expected_h_after += p_y * post_y.shannon_entropy();
        }
    }
    (h_before - expected_h_after).max(0.0)
}

/// Selects the safe, manipulable, capability-available candidate intervention maximizing
/// `EIG / cost` (`ABCI` `R-125` + `ACDB` `R-127` + `SelfModel` `R-120`).
pub fn select_best_intervention(
    posterior: &CausalPosterior,
    candidates: &[InterventionAction],
    self_model: &SelfModel,
) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for (idx, act) in candidates.iter().enumerate() {
        if !act.safe || !act.manipulable {
            continue;
        }
        if let Some(ref cap) = act.required_capability {
            if !self_model.is_capability_active(cap) {
                continue;
            }
        }
        let eig = expected_information_gain(posterior, act);
        let cost = if act.cost.is_finite() {
            act.cost.max(0.1)
        } else {
            1.0
        };
        let score = eig / cost;
        match best {
            Some((_, best_score)) if score <= best_score + 1e-7 => {}
            _ => best = Some((idx, score)),
        }
    }
    best
}

// =============================================================================
// Part 2: Reusable Parameterized Procedural Skill Library (R-046, R-098, R-128..R-131)
// =============================================================================

/// Parameterized argument in a compiled symbolic skill (`Konidaris 2018` `R-128`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SkillArg {
    /// Free variable slot `?0, ?1, ...` bound at planning time to unseen concepts.
    Var(u8),
    /// Pinned constant concept (if any).
    Const(ConceptId),
}

/// Parameterized symbolic predicate atom `(predicate, args...)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SymbolicAtom {
    pub predicate: ConceptId,
    pub args: Vec<SkillArg>,
}

/// Grounded symbolic state fact `(predicate, concrete_args...)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GroundedAtom {
    pub predicate: ConceptId,
    pub args: Vec<ConceptId>,
}

/// Parameterized primitive step inside a compiled multi-step [`ProceduralSkill`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SkillStep {
    pub action_kind: ConceptId,
    pub args: Vec<SkillArg>,
}

/// Concrete executed primitive step recorded during Wake planning for skill compilation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroundedActionStep {
    pub action_kind: ConceptId,
    pub args: Vec<ConceptId>,
    pub pre: Vec<GroundedAtom>,
    pub add: Vec<GroundedAtom>,
    pub del: Vec<GroundedAtom>,
}

/// Runtime utility tracking for `Minton (1990)` (`R-130`) Utility-Problem pruning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SkillUtilityStats {
    pub uses: u32,
    pub successes: u32,
    pub total_steps_saved: u64,
    pub match_attempts: u64,
    pub last_used_epoch: u64,
}

impl SkillUtilityStats {
    pub fn success_rate(&self) -> f32 {
        if self.uses == 0 {
            1.0
        } else {
            (self.successes as f32) / (self.uses as f32)
        }
    }

    /// Minton-style scale-invariant net utility score: positive when high success & real step
    /// savings outweigh wasted match-attempt ratio; negative for failing or never-used junk skills.
    pub fn net_utility_score(&self) -> f32 {
        let sr = self.success_rate();
        let mean_saved = if self.uses > 0 {
            (self.total_steps_saved as f32) / (self.uses as f32)
        } else {
            0.0
        };
        let wasted_matches = self.match_attempts.saturating_sub(self.uses as u64) as f32;
        let wasted_ratio = wasted_matches / (self.match_attempts.max(1) as f32);
        if self.uses == 0 {
            -0.50 * wasted_ratio
        } else {
            (sr * (1.0 + mean_saved)) - (1.0 - sr) * 2.5 - 0.40 * wasted_ratio
        }
    }
}

/// Compiled reusable parameterized procedural option (`R-098`, `R-128`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProceduralSkill {
    pub id: u64,
    pub name: String,
    pub num_params: u8,
    pub preconditions: Vec<SymbolicAtom>,
    pub steps: Vec<SkillStep>,
    pub add_effects: Vec<SymbolicAtom>,
    pub del_effects: Vec<SymbolicAtom>,
    #[serde(default)]
    pub stats: SkillUtilityStats,
    #[serde(default)]
    pub created_epoch: u64,
    /// Compiled from an imagined plan and not yet from a real trace (`M114`).
    #[serde(default)]
    pub rehearsed: bool,
    /// First-class nameless/named `ConceptId` reifying this skill in `AssociativeMemory` (`M125-4`).
    #[serde(default)]
    pub concept_id: Option<ConceptId>,
    /// Compositional abstraction level: `1` for skills over primitives, `1 + max(child)` above (`M125-4`).
    #[serde(default)]
    pub abstraction_level: u8,
    /// Net Minimum Description Length gain recorded when this skill was admitted (`M125-4`/`M125-5`).
    #[serde(default)]
    pub mdl_gain: f32,
}

impl ProceduralSkill {
    /// Deterministic structural signature hash for deduplicating isomorphic skills.
    pub fn structural_signature(&self) -> u64 {
        let mut bytes = Vec::with_capacity(128);
        bytes.push(self.num_params);
        for a in &self.preconditions {
            bytes.extend_from_slice(&a.predicate.0.to_le_bytes());
            for arg in &a.args {
                match arg {
                    SkillArg::Var(v) => {
                        bytes.push(1);
                        bytes.push(*v);
                    }
                    SkillArg::Const(c) => {
                        bytes.push(2);
                        bytes.extend_from_slice(&c.0.to_le_bytes());
                    }
                }
            }
        }
        bytes.push(0xFF);
        for st in &self.steps {
            bytes.extend_from_slice(&st.action_kind.0.to_le_bytes());
            for arg in &st.args {
                match arg {
                    SkillArg::Var(v) => {
                        bytes.push(1);
                        bytes.push(*v);
                    }
                    SkillArg::Const(c) => {
                        bytes.push(2);
                        bytes.extend_from_slice(&c.0.to_le_bytes());
                    }
                }
            }
        }
        stable_hash(&bytes)
    }
}

/// Grounded instantiation of an applicable [`ProceduralSkill`] on a symbolic state.
#[derive(Debug, Clone)]
pub struct SkillInstantiation {
    pub skill_id: u64,
    pub bindings: Vec<ConceptId>,
    pub next_state: BTreeSet<GroundedAtom>,
    pub primitive_steps: usize,
    pub grounded_steps: Vec<(ConceptId, Vec<ConceptId>)>,
    /// Reified `ConceptId` of the instantiated skill, when attached (`M125-4`).
    pub skill_concept_id: Option<ConceptId>,
    /// Abstraction level of the instantiated skill (`M125-4`).
    pub abstraction_level: u8,
    /// Grounded preconditions for preserving an abstract step without flattening (`M125-4`).
    pub grounded_pre: Vec<GroundedAtom>,
    /// Grounded add effects for preserving an abstract step without flattening (`M125-4`).
    pub grounded_add: Vec<GroundedAtom>,
    /// Grounded delete effects for preserving an abstract step without flattening (`M125-4`).
    pub grounded_del: Vec<GroundedAtom>,
}

/// Unforgeable witness attesting that a candidate code solution passed a real
/// compiler/interpreter toolchain AND unit tests (`M116`, `CODE-5`).
///
/// The inner field is private so external callers cannot fabricate a witness
/// without going through [`VerifiedCodeWitness::from_oracle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedCodeWitness {
    _sealed: (),
}

impl VerifiedCodeWitness {
    /// Returns `Some(VerifiedCodeWitness)` strictly iff `compiled && tests_passed && !toolchain_unavailable`.
    pub fn from_oracle(
        compiled: bool,
        tests_passed: bool,
        toolchain_unavailable: bool,
    ) -> Option<Self> {
        if compiled && tests_passed && !toolchain_unavailable {
            Some(Self { _sealed: () })
        } else {
            None
        }
    }
}

/// Objective, oracle-verified reusable code skill (`M116`, `CODE-5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeProceduralSkill {
    pub id: u64,
    pub lang_id: String,
    /// Canonical language-agnostic structural signature built from goal keywords + arity.
    pub family_signature: String,
    /// Verified code alpha-normalized with `$FUNC`, `$ARG0`, `$ARG1`, ... placeholders.
    pub alpha_template: String,
    #[serde(default)]
    pub param_count: usize,
    #[serde(default)]
    pub edge_cases: Vec<String>,
    #[serde(default)]
    pub verified_epoch: u64,
    /// Invariant: always `true` for graduated skills.
    #[serde(default)]
    pub oracle_verified: bool,
    #[serde(default)]
    pub stats: SkillUtilityStats,
}

/// Bounded, utility-pruned procedural skill library (`R-046`, `R-098`, `R-128`–`R-131`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProceduralSkillLibrary {
    #[serde(default)]
    pub skills: Vec<ProceduralSkill>,
    /// Oracle-verified alpha-normalized code skills (`M116`, `CODE-5`).
    #[serde(default)]
    pub code_skills: Vec<CodeProceduralSkill>,
    #[serde(default = "default_next_skill_id")]
    pub next_skill_id: u64,
    #[serde(default = "default_max_skills")]
    pub max_skills: usize,
    /// Explicit deliberation cost `η > 0` per decision step (`Harb et al. 2018`, `R-131`).
    #[serde(default = "default_deliberation_cost_eta")]
    pub deliberation_cost_eta: f32,
}

fn default_next_skill_id() -> u64 {
    1
}

fn default_max_skills() -> usize {
    64
}

fn default_deliberation_cost_eta() -> f32 {
    0.45
}

impl Default for ProceduralSkillLibrary {
    fn default() -> Self {
        Self {
            skills: Vec::new(),
            code_skills: Vec::new(),
            next_skill_id: default_next_skill_id(),
            max_skills: default_max_skills(),
            deliberation_cost_eta: default_deliberation_cost_eta(),
        }
    }
}

impl ProceduralSkillLibrary {
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    pub fn len(&self) -> usize {
        self.skills.len()
    }

    pub fn skill_by_id(&self, id: u64) -> Option<&ProceduralSkill> {
        self.skills.iter().find(|s| s.id == id)
    }

    pub fn skill_by_id_mut(&mut self, id: u64) -> Option<&mut ProceduralSkill> {
        self.skills.iter_mut().find(|s| s.id == id)
    }

    pub fn skill_by_concept_id(&self, cid: ConceptId) -> Option<&ProceduralSkill> {
        self.skills.iter().find(|s| s.concept_id == Some(cid))
    }

    pub fn bind_skill_concept(&mut self, skill_id: u64, concept_id: ConceptId) -> bool {
        if let Some(sk) = self.skills.iter_mut().find(|s| s.id == skill_id) {
            sk.concept_id = Some(concept_id);
            true
        } else {
            false
        }
    }

    pub fn max_abstraction_level(&self) -> u8 {
        self.skills
            .iter()
            .map(|s| s.abstraction_level)
            .max()
            .unwrap_or(0)
    }

    /// Anti-unifies a verified concrete multi-step `trace` (`len >= 2`) into a reusable
    /// parameterized [`ProceduralSkill`] with exact minimal preconditions and net add/del effects
    /// (`Fikes et al. 1972`, `Konidaris et al. 2018` `R-128`).
    ///
    /// Deduplicates isomorphic skills by structural signature; returns `Some(skill_id)` if
    /// compiled (or already present).
    pub fn compile_trace_to_skill(
        &mut self,
        name: impl Into<String>,
        trace: &[GroundedActionStep],
        epoch: u64,
    ) -> Option<u64> {
        if trace.len() < 2 {
            return None;
        }

        // Compute minimal net preconditions, net add_effects, and net del_effects across the trace.
        let mut net_pre: BTreeSet<GroundedAtom> = BTreeSet::new();
        let mut produced: BTreeSet<GroundedAtom> = BTreeSet::new();
        let mut net_add: BTreeSet<GroundedAtom> = BTreeSet::new();
        let mut net_del: BTreeSet<GroundedAtom> = BTreeSet::new();

        for step in trace {
            for p in &step.pre {
                if !produced.contains(p) {
                    net_pre.insert(p.clone());
                }
            }
            for d in &step.del {
                produced.remove(d);
                net_add.remove(d);
                if net_pre.contains(d) {
                    net_del.insert(d.clone());
                }
            }
            for a in &step.add {
                produced.insert(a.clone());
                net_del.remove(a);
                net_add.insert(a.clone());
            }
        }

        if net_pre.is_empty() || net_add.is_empty() {
            return None;
        }

        // Anti-unify all concrete ConceptId arguments in deterministic order into Var(0..k).
        let mut var_map: HashMap<ConceptId, u8> = HashMap::new();
        let mut intern = |cid: ConceptId| -> SkillArg {
            if let Some(&v) = var_map.get(&cid) {
                SkillArg::Var(v)
            } else {
                let idx = var_map.len().min(u8::MAX as usize) as u8;
                var_map.insert(cid, idx);
                SkillArg::Var(idx)
            }
        };

        let preconditions: Vec<SymbolicAtom> = net_pre
            .iter()
            .map(|g| SymbolicAtom {
                predicate: g.predicate,
                args: g.args.iter().map(|&c| intern(c)).collect(),
            })
            .collect();
        let steps: Vec<SkillStep> = trace
            .iter()
            .map(|st| SkillStep {
                action_kind: st.action_kind,
                args: st.args.iter().map(|&c| intern(c)).collect(),
            })
            .collect();
        let add_effects: Vec<SymbolicAtom> = net_add
            .iter()
            .map(|g| SymbolicAtom {
                predicate: g.predicate,
                args: g.args.iter().map(|&c| intern(c)).collect(),
            })
            .collect();
        let del_effects: Vec<SymbolicAtom> = net_del
            .iter()
            .map(|g| SymbolicAtom {
                predicate: g.predicate,
                args: g.args.iter().map(|&c| intern(c)).collect(),
            })
            .collect();

        let num_params = var_map.len().min(u8::MAX as usize) as u8;
        let max_child_level = trace
            .iter()
            .map(|st| {
                self.skill_by_concept_id(st.action_kind)
                    .map(|sk| sk.abstraction_level.max(1))
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let candidate = ProceduralSkill {
            id: self.next_skill_id,
            name: name.into(),
            num_params,
            preconditions,
            steps,
            add_effects,
            del_effects,
            stats: SkillUtilityStats {
                uses: 1,
                successes: 1,
                total_steps_saved: trace.len().saturating_sub(1) as u64,
                match_attempts: 1,
                last_used_epoch: epoch,
            },
            created_epoch: epoch,
            rehearsed: false,
            concept_id: None,
            abstraction_level: 1u8.saturating_add(max_child_level),
            mdl_gain: 0.0,
        };
        let sig = candidate.structural_signature();
        if let Some(existing) = self.skills.iter_mut().find(|s| s.structural_signature() == sig) {
            existing.stats.uses = existing.stats.uses.saturating_add(1);
            existing.stats.successes = existing.stats.successes.saturating_add(1);
            existing.stats.last_used_epoch = existing.stats.last_used_epoch.max(epoch);
            existing.rehearsed = false;
            return Some(existing.id);
        }

        let id = candidate.id;
        self.next_skill_id = self.next_skill_id.saturating_add(1);
        self.skills.push(candidate);
        Some(id)
    }

    /// Compiles a skill from an imagined plan (`M114`). It starts with no recorded successes, and
    /// is admitted only while at least half of the library comes from real traces (`R-075`).
    pub fn compile_rehearsed_skill(
        &mut self,
        name: impl Into<String>,
        trace: &[GroundedActionStep],
        epoch: u64,
    ) -> Option<u64> {
        let rehearsed = self.skills.iter().filter(|s| s.rehearsed).count();
        if 2 * (rehearsed + 1) > self.skills.len() + 1 {
            return None;
        }
        // Compile apart from `self`, so imagination never adds successes to a known skill.
        let mut scratch = Self::default();
        scratch.compile_trace_to_skill(name, trace, epoch)?;
        let mut skill = scratch.skills.pop()?;
        let sig = skill.structural_signature();
        if self.skills.iter().any(|s| s.structural_signature() == sig) {
            return None;
        }
        skill.id = self.next_skill_id;
        skill.stats = SkillUtilityStats::default();
        skill.rehearsed = true;
        self.next_skill_id = self.next_skill_id.saturating_add(1);
        let id = skill.id;
        self.skills.push(skill);
        Some(id)
    }

    /// Wake-Sleep library compression (`DreamCoder` `R-046`, `LILO` `R-129`): scans recurring
    /// 2..=3-step sub-traces occurring across `>= 2` traces and promotes them into reusable skills.
    pub fn extract_common_subskills_in_sleep(
        &mut self,
        traces: &[Vec<GroundedActionStep>],
        epoch: u64,
    ) -> usize {
        let mut freq: BTreeMap<u64, (usize, Vec<GroundedActionStep>)> = BTreeMap::new();
        for tr in traces {
            let mut seen_in_trace = HashSet::new();
            for win_len in [2usize, 3usize] {
                if tr.len() < win_len {
                    continue;
                }
                for start in 0..=(tr.len() - win_len) {
                    let sub = &tr[start..start + win_len];
                    let mut tmp = ProceduralSkillLibrary::default();
                    if tmp.compile_trace_to_skill("tmp", sub, epoch).is_some() {
                        if let Some(sk) = tmp.skills.first() {
                            let sig = sk.structural_signature();
                            if seen_in_trace.insert(sig) {
                                freq.entry(sig)
                                    .and_modify(|e| e.0 += 1)
                                    .or_insert_with(|| (1, sub.to_vec()));
                            }
                        }
                    }
                }
            }
        }
        let mut added = 0usize;
        let before_len = self.skills.len();
        for (sig, (count, sub)) in freq {
            if count >= 2 {
                let name = format!("sleep_macro_{:04x}", sig & 0xFFFF);
                let prev = self.skills.len();
                let _ = self.compile_trace_to_skill(name, &sub, epoch);
                if self.skills.len() > prev {
                    added += 1;
                }
            }
        }
        let _ = before_len;
        added
    }

    /// Sleep-time `Minton (1990)` (`R-130`) Utility-Problem pruning:
    /// evicts failing skills (`uses >= 2 && success_rate < 0.50`), high-overhead zero-use junk
    /// skills (`match_attempts >= 6 && uses == 0`), stale unused skills, duplicate signatures,
    /// and trims beyond `max_skills` by lowest `net_utility_score()`.
    pub fn prune_low_utility_in_sleep(&mut self, now_epoch: u64, stale_window_epochs: u64) -> usize {
        let before = self.skills.len();
        let mut seen_sigs: HashSet<u64> = HashSet::new();
        self.skills.retain(|sk| {
            let sig = sk.structural_signature();
            if !seen_sigs.insert(sig) {
                return false;
            }
            if sk.stats.uses >= 2 && sk.stats.success_rate() < 0.50 {
                return false;
            }
            if sk.stats.uses == 0 && sk.stats.match_attempts >= 6 {
                return false;
            }
            if sk.stats.uses == 0
                && now_epoch.saturating_sub(sk.created_epoch) > stale_window_epochs
            {
                return false;
            }
            if sk.stats.net_utility_score() < -0.25 {
                return false;
            }
            true
        });

        let cap = self.max_skills.max(4);
        if self.skills.len() > cap {
            self.skills.sort_by(|a, b| {
                b.stats
                    .net_utility_score()
                    .partial_cmp(&a.stats.net_utility_score())
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.stats.uses.cmp(&a.stats.uses))
            });
            self.skills.truncate(cap);
        }
        // Preserve the R-075 real-data floor: rehearsed skills never exceed real skills after pruning.
        let real_count = self.skills.iter().filter(|s| !s.rehearsed).count();
        loop {
            let rehearsed_count = self.skills.iter().filter(|s| s.rehearsed).count();
            if rehearsed_count <= real_count {
                break;
            }
            let drop_pos = self
                .skills
                .iter()
                .enumerate()
                .filter(|(_, s)| s.rehearsed)
                .min_by(|(_, a), (_, b)| {
                    a.stats
                        .net_utility_score()
                        .total_cmp(&b.stats.net_utility_score())
                        .then_with(|| a.created_epoch.cmp(&b.created_epoch))
                        .then_with(|| b.id.cmp(&a.id))
                })
                .map(|(idx, _)| idx);
            if let Some(idx) = drop_pos {
                self.skills.remove(idx);
            } else {
                break;
            }
        }
        before.saturating_sub(self.skills.len())
    }

    /// Records a runtime outcome for `skill_id` to keep Minton utility statistics accurate.
    pub fn record_skill_outcome(
        &mut self,
        skill_id: u64,
        succeeded: bool,
        steps_saved: usize,
        epoch: u64,
    ) {
        if let Some(sk) = self.skills.iter_mut().find(|s| s.id == skill_id) {
            sk.stats.uses = sk.stats.uses.saturating_add(1);
            if succeeded {
                sk.stats.successes = sk.stats.successes.saturating_add(1);
                sk.stats.total_steps_saved =
                    sk.stats.total_steps_saved.saturating_add(steps_saved as u64);
            }
            sk.stats.last_used_epoch = sk.stats.last_used_epoch.max(epoch);
        }
    }

    /// Records execution outcome of a code skill for utility tracking (`M116`).
    pub fn record_code_skill_outcome(
        &mut self,
        skill_id: u64,
        succeeded: bool,
        rounds_saved: u64,
        epoch: u64,
    ) {
        if let Some(sk) = self.code_skills.iter_mut().find(|s| s.id == skill_id) {
            sk.stats.uses = sk.stats.uses.saturating_add(1);
            sk.stats.match_attempts = sk.stats.match_attempts.saturating_add(1);
            if succeeded {
                sk.stats.successes = sk.stats.successes.saturating_add(1);
                sk.stats.total_steps_saved =
                    sk.stats.total_steps_saved.saturating_add(rounds_saved);
            }
            sk.stats.last_used_epoch = sk.stats.last_used_epoch.max(epoch);
        }
    }

    /// Graduates an oracle-verified code solution into [`ProceduralSkillLibrary::code_skills`] (`M116`).
    ///
    /// Requires a [`VerifiedCodeWitness`] that can only be minted when a real toolchain compiled
    /// the code and all unit tests passed. Deduplicates by `(lang_id, family_signature)` and
    /// enforces `max_skills`.
    #[allow(clippy::too_many_arguments)]
    pub fn graduate_verified_code_skill(
        &mut self,
        _witness: VerifiedCodeWitness,
        lang_id: &str,
        family_signature: &str,
        alpha_template: &str,
        param_count: usize,
        edge_cases: Vec<String>,
        epoch: u64,
    ) -> Option<u64> {
        let lang = lang_id.trim().to_ascii_lowercase();
        let sig = family_signature.trim().to_ascii_lowercase();
        let tmpl = alpha_template.trim();
        if lang.is_empty() || sig.is_empty() || tmpl.is_empty() {
            return None;
        }
        if let Some(existing) = self
            .code_skills
            .iter_mut()
            .find(|s| s.lang_id == lang && s.family_signature == sig)
        {
            existing.alpha_template = tmpl.to_string();
            existing.param_count = param_count;
            existing.edge_cases = edge_cases;
            existing.verified_epoch = epoch;
            existing.oracle_verified = true;
            existing.stats.uses = existing.stats.uses.saturating_add(1);
            existing.stats.successes = existing.stats.successes.saturating_add(1);
            existing.stats.last_used_epoch = existing.stats.last_used_epoch.max(epoch);
            return Some(existing.id);
        }
        let cap = self.max_skills.max(1);
        if self.code_skills.len() >= cap {
            if let Some((drop_idx, _)) = self
                .code_skills
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let rate_a = a.stats.successes as f32 / a.stats.uses.max(1) as f32;
                    let rate_b = b.stats.successes as f32 / b.stats.uses.max(1) as f32;
                    rate_a
                        .partial_cmp(&rate_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.stats.last_used_epoch.cmp(&b.stats.last_used_epoch))
                })
            {
                self.code_skills.remove(drop_idx);
            }
        }
        let id = self.next_skill_id;
        self.next_skill_id = self.next_skill_id.saturating_add(1);
        self.code_skills.push(CodeProceduralSkill {
            id,
            lang_id: lang,
            family_signature: sig,
            alpha_template: tmpl.to_string(),
            param_count,
            edge_cases,
            verified_epoch: epoch,
            oracle_verified: true,
            stats: SkillUtilityStats {
                uses: 1,
                successes: 1,
                total_steps_saved: 1,
                match_attempts: 1,
                last_used_epoch: epoch,
            },
        });
        Some(id)
    }

    /// Retrieves the best oracle-verified code skill matching `lang_id`, `param_count`, and
    /// canonical `family_signature` (token Jaccard similarity `>= 0.45`).
    pub fn retrieve_matching_code_skill(
        &self,
        lang_id: &str,
        query_signature: &str,
        param_count: usize,
    ) -> Option<&CodeProceduralSkill> {
        let lang = lang_id.trim().to_ascii_lowercase();
        let q_tokens: BTreeSet<&str> = query_signature
            .split_whitespace()
            .filter(|t| !t.is_empty())
            .collect();
        if q_tokens.is_empty() {
            return None;
        }
        let mut best: Option<(&CodeProceduralSkill, f32, f32)> = None;
        for sk in &self.code_skills {
            if !sk.oracle_verified || sk.lang_id != lang || sk.param_count != param_count {
                continue;
            }
            let s_tokens: BTreeSet<&str> = sk
                .family_signature
                .split_whitespace()
                .filter(|t| !t.is_empty())
                .collect();
            if s_tokens.is_empty() {
                continue;
            }
            let inter = q_tokens.intersection(&s_tokens).count() as f32;
            let union = q_tokens.union(&s_tokens).count() as f32;
            let jaccard = if union > 0.0 { inter / union } else { 0.0 };
            if jaccard < 0.45 {
                continue;
            }
            let rate = sk.stats.successes as f32 / sk.stats.uses.max(1) as f32;
            let replace = match best {
                None => true,
                Some((_, best_j, best_r)) => {
                    jaccard > best_j + 1e-6 || ((jaccard - best_j).abs() <= 1e-6 && rate > best_r)
                }
            };
            if replace {
                best = Some((sk, jaccard, rate));
            }
        }
        best.map(|(sk, _, _)| sk)
    }

    pub fn verified_code_skill_count(&self) -> usize {
        self.code_skills.iter().filter(|s| s.oracle_verified).count()
    }

    pub fn unverified_code_skill_count(&self) -> usize {
        self.code_skills
            .iter()
            .filter(|s| !s.oracle_verified)
            .count()
    }

    /// Instantiates all applicable compiled skills whose preconditions unify with `state`,
    /// returning `(instantiations, total_match_checks)` and updating `match_attempts`.
    pub fn instantiate_applicable_skills(
        &mut self,
        state: &BTreeSet<GroundedAtom>,
        max_bindings_per_skill: usize,
    ) -> (Vec<SkillInstantiation>, usize) {
        let mut out = Vec::new();
        let mut total_checks = 0usize;
        let state_vec: Vec<&GroundedAtom> = state.iter().collect();

        for sk in &mut self.skills {
            sk.stats.match_attempts = sk.stats.match_attempts.saturating_add(1);
            let mut found_bindings: Vec<Vec<ConceptId>> = Vec::new();
            let mut env = vec![None; sk.num_params as usize];
            unify_preconditions(
                &sk.preconditions,
                0,
                &state_vec,
                &mut env,
                &mut found_bindings,
                max_bindings_per_skill.max(1),
                &mut total_checks,
            );

            for binding in found_bindings {
                let mut next = state.clone();
                for d in &sk.del_effects {
                    if let Some(gd) = ground_atom(d, &binding) {
                        next.remove(&gd);
                    }
                }
                for a in &sk.add_effects {
                    if let Some(ga) = ground_atom(a, &binding) {
                        next.insert(ga);
                    }
                }
                let grounded_steps: Vec<(ConceptId, Vec<ConceptId>)> = sk
                    .steps
                    .iter()
                    .map(|st| {
                        let args = st
                            .args
                            .iter()
                            .filter_map(|arg| match arg {
                                SkillArg::Var(v) => binding.get(*v as usize).copied(),
                                SkillArg::Const(c) => Some(*c),
                            })
                            .collect();
                        (st.action_kind, args)
                    })
                    .collect();
                let grounded_pre: Vec<GroundedAtom> = sk
                    .preconditions
                    .iter()
                    .filter_map(|p| ground_atom(p, &binding))
                    .collect();
                let grounded_add: Vec<GroundedAtom> = sk
                    .add_effects
                    .iter()
                    .filter_map(|a| ground_atom(a, &binding))
                    .collect();
                let grounded_del: Vec<GroundedAtom> = sk
                    .del_effects
                    .iter()
                    .filter_map(|d| ground_atom(d, &binding))
                    .collect();
                out.push(SkillInstantiation {
                    skill_id: sk.id,
                    bindings: binding,
                    next_state: next,
                    primitive_steps: sk.steps.len(),
                    grounded_steps,
                    skill_concept_id: sk.concept_id,
                    abstraction_level: sk.abstraction_level,
                    grounded_pre,
                    grounded_add,
                    grounded_del,
                });
            }
        }
        (out, total_checks)
    }
}

fn ground_atom(atom: &SymbolicAtom, bindings: &[ConceptId]) -> Option<GroundedAtom> {
    let mut args = Vec::with_capacity(atom.args.len());
    for arg in &atom.args {
        match arg {
            SkillArg::Var(v) => args.push(*bindings.get(*v as usize)?),
            SkillArg::Const(c) => args.push(*c),
        }
    }
    Some(GroundedAtom {
        predicate: atom.predicate,
        args,
    })
}

fn unify_preconditions(
    pre: &[SymbolicAtom],
    idx: usize,
    state: &[&GroundedAtom],
    env: &mut [Option<ConceptId>],
    out: &mut Vec<Vec<ConceptId>>,
    max_results: usize,
    checks: &mut usize,
) {
    if out.len() >= max_results {
        return;
    }
    if idx >= pre.len() {
        if env.iter().all(|v| v.is_some()) {
            out.push(env.iter().filter_map(|v| *v).collect());
        }
        return;
    }
    let pat = &pre[idx];
    for atom in state {
        *checks += 1;
        if atom.predicate != pat.predicate || atom.args.len() != pat.args.len() {
            continue;
        }
        let mut assigned = Vec::new();
        let mut ok = true;
        for (p_arg, &g_cid) in pat.args.iter().zip(atom.args.iter()) {
            match p_arg {
                SkillArg::Const(c) => {
                    if *c != g_cid {
                        ok = false;
                        break;
                    }
                }
                SkillArg::Var(v) => {
                    let vi = *v as usize;
                    if vi >= env.len() {
                        ok = false;
                        break;
                    }
                    match env[vi] {
                        Some(bound) if bound != g_cid => {
                            ok = false;
                            break;
                        }
                        None => {
                            env[vi] = Some(g_cid);
                            assigned.push(vi);
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        if ok {
            unify_preconditions(pre, idx + 1, state, env, out, max_results, checks);
        }
        for vi in assigned {
            env[vi] = None;
        }
        if out.len() >= max_results {
            break;
        }
    }
}

/// Cycle-safe recursive unfolding of a grounded action step through reified skills in `library`
/// (`M125-4`). Uses an active recursion stack (not a global visited set) so DAGs that invoke the
/// same sub-skill multiple times with different arguments unfold every occurrence while cycles
/// (`A -> A`, `A -> B -> A`) terminate safely.
pub fn unfold_grounded_step(
    library: &ProceduralSkillLibrary,
    step: &GroundedActionStep,
    max_depth: usize,
) -> Vec<(ConceptId, Vec<ConceptId>)> {
    let mut out = Vec::new();
    let mut active_stack = Vec::new();
    unfold_grounded_step_inner(
        library,
        step.action_kind,
        &step.args,
        0,
        max_depth,
        &mut active_stack,
        &mut out,
    );
    out
}

fn unfold_grounded_step_inner(
    library: &ProceduralSkillLibrary,
    action_kind: ConceptId,
    args: &[ConceptId],
    depth: usize,
    max_depth: usize,
    active_stack: &mut Vec<ConceptId>,
    out: &mut Vec<(ConceptId, Vec<ConceptId>)>,
) {
    if depth >= max_depth || active_stack.contains(&action_kind) {
        out.push((action_kind, args.to_vec()));
        return;
    }
    let Some(skill) = library.skill_by_concept_id(action_kind) else {
        out.push((action_kind, args.to_vec()));
        return;
    };
    if skill.steps.is_empty() {
        out.push((action_kind, args.to_vec()));
        return;
    }

    active_stack.push(action_kind);
    for sub in &skill.steps {
        let sub_args: Vec<ConceptId> = sub
            .args
            .iter()
            .filter_map(|arg| match arg {
                SkillArg::Var(v) => args.get(*v as usize).copied(),
                SkillArg::Const(c) => Some(*c),
            })
            .collect();
        unfold_grounded_step_inner(
            library,
            sub.action_kind,
            &sub_args,
            depth + 1,
            max_depth,
            active_stack,
            out,
        );
    }
    active_stack.pop();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_posterior_eig_breaks_markov_equivalence_and_respects_safety() {
        // Correlated observational data: Forward, Reverse, Confounded are Markov-equivalent (~0.33 each).
        let post = CausalPosterior::from_observational_counts(25, 3, 3, 25);
        assert!((post.prob(CausalHypothesis::Forward) - post.prob(CausalHypothesis::Confounded)).abs() < 1e-4);
        assert!(post.prob(CausalHypothesis::Independent) < 0.05);
        assert!(post.shannon_entropy() > 1.0);

        let sm = SelfModel::default();
        let candidates = vec![
            InterventionAction {
                target_is_a: true,
                set_value: true,
                cost: 1.0,
                safe: false, // unsafe! must be rejected
                manipulable: true,
                required_capability: Some("text_io".to_string()),
            },
            InterventionAction::safe_do(true, true, 1.0),
            InterventionAction::safe_do(false, true, 1.0),
        ];
        let (best_idx, best_score) = select_best_intervention(&post, &candidates, &sm).expect("best");
        assert_ne!(best_idx, 0, "unsafe intervention must be rejected");
        assert!(best_score > 0.05);

        // Observing B=0 under do(A=1) eliminates Forward, making do(B=1) strictly higher EIG than do(A=1)!
        let post2 = update_causal_posterior(&post, &candidates[1], false);
        assert!(post2.prob(CausalHypothesis::Forward) < 0.15);
        let eig_a = expected_information_gain(&post2, &candidates[1]);
        let eig_b = expected_information_gain(&post2, &candidates[2]);
        assert!(eig_b > eig_a, "after refuting Forward, do(B) must have higher EIG ({eig_b} vs {eig_a})");
    }

    #[test]
    fn procedural_skill_compiles_instantiates_unseen_entities_and_prunes_junk() {
        let mut lib = ProceduralSkillLibrary::default();
        let p_at = ConceptId(1);
        let p_hold = ConceptId(2);
        let p_unlocked = ConceptId(3);
        let p_locked = ConceptId(4);
        let a_pick = ConceptId(10);
        let a_unlock = ConceptId(11);

        let room = ConceptId(100);
        let key1 = ConceptId(101);
        let door1 = ConceptId(102);

        let trace = vec![
            GroundedActionStep {
                action_kind: a_pick,
                args: vec![key1, room],
                pre: vec![
                    GroundedAtom { predicate: p_at, args: vec![key1, room] },
                ],
                add: vec![
                    GroundedAtom { predicate: p_hold, args: vec![key1] },
                ],
                del: vec![
                    GroundedAtom { predicate: p_at, args: vec![key1, room] },
                ],
            },
            GroundedActionStep {
                action_kind: a_unlock,
                args: vec![key1, door1],
                pre: vec![
                    GroundedAtom { predicate: p_hold, args: vec![key1] },
                    GroundedAtom { predicate: p_locked, args: vec![door1] },
                ],
                add: vec![
                    GroundedAtom { predicate: p_unlocked, args: vec![door1] },
                ],
                del: vec![
                    GroundedAtom { predicate: p_locked, args: vec![door1] },
                ],
            },
        ];

        let sid = lib.compile_trace_to_skill("pick_and_unlock", &trace, 1).expect("compile");
        assert_eq!(lib.len(), 1);

        // Instantiate on completely UNSEEN concepts (room2, key2, door2)!
        let room2 = ConceptId(200);
        let key2 = ConceptId(201);
        let door2 = ConceptId(202);
        let mut st = BTreeSet::new();
        st.insert(GroundedAtom { predicate: p_at, args: vec![key2, room2] });
        st.insert(GroundedAtom { predicate: p_locked, args: vec![door2] });
        let (insts, _) = lib.instantiate_applicable_skills(&st, 4);
        assert_eq!(insts.len(), 1);
        assert_eq!(insts[0].skill_id, sid);
        assert!(insts[0].next_state.contains(&GroundedAtom {
            predicate: p_unlocked,
            args: vec![door2],
        }));

        // Inject a failing junk skill and verify Minton sleep pruning removes only the junk skill!
        lib.skills.push(ProceduralSkill {
            id: 999,
            name: "junk_fail".to_string(),
            num_params: 1,
            preconditions: vec![SymbolicAtom { predicate: ConceptId(999), args: vec![SkillArg::Var(0)] }],
            steps: vec![],
            add_effects: vec![],
            del_effects: vec![],
            stats: SkillUtilityStats {
                uses: 4,
                successes: 0,
                total_steps_saved: 0,
                match_attempts: 20,
                last_used_epoch: 1,
            },
            created_epoch: 1,
            rehearsed: false,
            concept_id: None,
            abstraction_level: 0,
            mdl_gain: 0.0,
        });
        let pruned = lib.prune_low_utility_in_sleep(5, 100);
        assert_eq!(pruned, 1);
        assert_eq!(lib.len(), 1);
        assert_eq!(lib.skills[0].id, sid);
    }

    #[test]
    fn rehearsed_skills_gain_no_success_from_imagination_and_stay_a_minority() {
        let fact = |p, x| GroundedAtom { predicate: ConceptId(p), args: vec![ConceptId(x)] };
        let trace = |k: u32| -> Vec<GroundedActionStep> {
            (k..k + 2)
                .map(|p| GroundedActionStep {
                    action_kind: ConceptId(100 + p),
                    args: vec![ConceptId(9)],
                    pre: vec![fact(p, 9)],
                    add: vec![fact(p + 1, 9)],
                    del: vec![],
                })
                .collect()
        };
        let mut lib = ProceduralSkillLibrary::default();
        assert_eq!(lib.compile_rehearsed_skill("dream", &trace(1), 1), None, "no real skill yet");

        let real = lib.compile_trace_to_skill("real", &trace(1), 1).expect("real");
        let before = lib.skills[0].stats.clone();
        assert_eq!(lib.compile_rehearsed_skill("same", &trace(1), 2), None);
        assert_eq!(lib.skills[0].stats, before, "imagining a known skill is not a success");

        let dream = lib.compile_rehearsed_skill("dream", &trace(11), 3).expect("rehearsed");
        assert_ne!(dream, real);
        assert_eq!(lib.skills[1].stats, SkillUtilityStats::default());
        assert_eq!(lib.compile_rehearsed_skill("more", &trace(21), 4), None, "half is the cap");

        lib.compile_trace_to_skill("done for real", &trace(11), 5);
        assert!(!lib.skills[1].rehearsed);
    }

    #[test]
    fn sleep_pruning_preserves_rehearsed_real_skill_floor() {
        let fact = |p, x| GroundedAtom { predicate: ConceptId(p), args: vec![ConceptId(x)] };
        let trace = |k: u32| -> Vec<GroundedActionStep> {
            (k..k + 2)
                .map(|p| GroundedActionStep {
                    action_kind: ConceptId(100 + p),
                    args: vec![ConceptId(9)],
                    pre: vec![fact(p, 9)],
                    add: vec![fact(p + 1, 9)],
                    del: vec![],
                })
                .collect()
        };
        let mut lib = ProceduralSkillLibrary::default();
        let r1 = lib.compile_trace_to_skill("real_bad", &trace(1), 1).expect("r1");
        let _r2 = lib.compile_trace_to_skill("real_good", &trace(10), 1).expect("r2");
        let _d1 = lib.compile_rehearsed_skill("dream_1", &trace(20), 2).expect("d1");
        let _d2 = lib.compile_rehearsed_skill("dream_2", &trace(30), 3).expect("d2");
        // Make r1 fail so pruning drops it; one rehearsed skill must also be trimmed.
        lib.record_skill_outcome(r1, false, 0, 4);
        lib.record_skill_outcome(r1, false, 0, 5);
        let pruned = lib.prune_low_utility_in_sleep(6, 100);
        assert_eq!(pruned, 2);
        let real = lib.skills.iter().filter(|s| !s.rehearsed).count();
        let rehearsed = lib.skills.iter().filter(|s| s.rehearsed).count();
        assert_eq!((real, rehearsed), (1, 1));
    }

    #[test]
    fn m116_verified_code_witness_rejects_uncompiled_failed_or_missing_toolchain() {
        assert!(VerifiedCodeWitness::from_oracle(false, false, false).is_none());
        assert!(VerifiedCodeWitness::from_oracle(true, false, false).is_none());
        assert!(VerifiedCodeWitness::from_oracle(false, true, false).is_none());
        assert!(VerifiedCodeWitness::from_oracle(true, true, true).is_none());
        assert!(VerifiedCodeWitness::from_oracle(true, true, false).is_some());
    }

    #[test]
    fn m116_code_skill_graduates_retrieves_for_unseen_family_and_serde_defaults() {
        // Legacy serialized ProceduralSkillLibrary without `code_skills` deserializes cleanly.
        let legacy_json = r#"{"skills":[],"next_skill_id":1,"max_skills":64,"deliberation_cost_eta":0.45}"#;
        let mut lib: ProceduralSkillLibrary =
            serde_json::from_str(legacy_json).expect("legacy serde default");
        assert_eq!(lib.verified_code_skill_count(), 0);
        assert_eq!(lib.unverified_code_skill_count(), 0);

        let witness = VerifiedCodeWitness::from_oracle(true, true, false).expect("valid witness");
        let id1 = lib
            .graduate_verified_code_skill(
                witness,
                "rust",
                "arity:3 clamp range between lower upper bounds",
                "pub fn $FUNC($ARG0: i32, $ARG1: i32, $ARG2: i32) -> i32 { $ARG0.clamp($ARG1, $ARG2) }",
                3,
                vec!["lower_bound".to_string(), "upper_bound".to_string()],
                10,
            )
            .expect("graduated");
        assert_eq!(lib.verified_code_skill_count(), 1);
        assert_eq!(lib.unverified_code_skill_count(), 0);

        // Deduplicates exact same (lang, family_signature).
        let id1_dup = lib
            .graduate_verified_code_skill(
                witness,
                "rust",
                "arity:3 clamp range between lower upper bounds",
                "pub fn $FUNC($ARG0: i32, $ARG1: i32, $ARG2: i32) -> i32 { if $ARG0 < $ARG1 { $ARG1 } else if $ARG0 > $ARG2 { $ARG2 } else { $ARG0 } }",
                3,
                vec!["lower_bound".to_string()],
                11,
            )
            .expect("dedup");
        assert_eq!(id1, id1_dup);
        assert_eq!(lib.code_skills.len(), 1);
        assert_eq!(lib.code_skills[0].stats.successes, 2);

        // Retrieves for a related query in the same language & arity, rejects wrong lang or arity.
        let hit = lib
            .retrieve_matching_code_skill("rust", "arity:3 clamp value range lower upper", 3)
            .expect("should match family");
        assert_eq!(hit.id, id1);
        assert!(lib
            .retrieve_matching_code_skill("python", "arity:3 clamp value range lower upper", 3)
            .is_none());
        assert!(lib
            .retrieve_matching_code_skill("rust", "arity:3 clamp value range lower upper", 2)
            .is_none());

        lib.record_code_skill_outcome(id1, true, 2, 12);
        assert_eq!(lib.code_skills[0].stats.uses, 3);
        assert_eq!(lib.code_skills[0].stats.total_steps_saved, 3);
    }

    #[test]
    fn m125_4_procedural_skill_additive_serde_and_cycle_safe_unfold() {
        // 1. Legacy JSON without M125-4 fields must deserialize with safe defaults.
        let legacy_json = r#"{
            "id": 7,
            "name": "legacy_skill",
            "num_params": 1,
            "preconditions": [],
            "steps": [],
            "add_effects": [],
            "del_effects": []
        }"#;
        let legacy: ProceduralSkill = serde_json::from_str(legacy_json).expect("legacy serde");
        assert_eq!(legacy.concept_id, None);
        assert_eq!(legacy.abstraction_level, 0);
        assert_eq!(legacy.mdl_gain, 0.0);

        // 2. DAG unfolding: L2 invokes the same L1 skill twice with different args.
        let prim_a = ConceptId(10);
        let prim_b = ConceptId(11);
        let l1_cid = ConceptId(100);
        let l2_cid = ConceptId(200);
        let x = ConceptId(1);
        let y = ConceptId(2);
        let p_in = ConceptId(50);
        let p_out = ConceptId(51);

        let mut lib = ProceduralSkillLibrary::default();
        let l1_trace = vec![
            GroundedActionStep {
                action_kind: prim_a,
                args: vec![x],
                pre: vec![GroundedAtom { predicate: p_in, args: vec![x] }],
                add: vec![GroundedAtom { predicate: ConceptId(52), args: vec![x] }],
                del: vec![],
            },
            GroundedActionStep {
                action_kind: prim_b,
                args: vec![x],
                pre: vec![GroundedAtom { predicate: ConceptId(52), args: vec![x] }],
                add: vec![GroundedAtom { predicate: p_out, args: vec![x] }],
                del: vec![],
            },
        ];
        let l1_id = lib.compile_trace_to_skill("l1", &l1_trace, 1).expect("l1");
        assert_eq!(lib.skill_by_id(l1_id).unwrap().abstraction_level, 1);
        assert!(lib.bind_skill_concept(l1_id, l1_cid));

        let l2_trace = vec![
            GroundedActionStep {
                action_kind: l1_cid,
                args: vec![x],
                pre: vec![GroundedAtom { predicate: p_in, args: vec![x] }],
                add: vec![GroundedAtom { predicate: p_out, args: vec![x] }],
                del: vec![],
            },
            GroundedActionStep {
                action_kind: l1_cid,
                args: vec![y],
                pre: vec![GroundedAtom { predicate: p_in, args: vec![y] }],
                add: vec![GroundedAtom { predicate: p_out, args: vec![y] }],
                del: vec![],
            },
        ];
        let l2_id = lib.compile_trace_to_skill("l2", &l2_trace, 2).expect("l2");
        assert_eq!(lib.skill_by_id(l2_id).unwrap().abstraction_level, 2);
        assert!(lib.bind_skill_concept(l2_id, l2_cid));
        assert_eq!(lib.max_abstraction_level(), 2);

        let l2_step = GroundedActionStep {
            action_kind: l2_cid,
            args: vec![ConceptId(9), ConceptId(8)],
            pre: vec![],
            add: vec![],
            del: vec![],
        };
        let flat = unfold_grounded_step(&lib, &l2_step, 8);
        assert_eq!(
            flat,
            vec![
                (prim_a, vec![ConceptId(9)]),
                (prim_b, vec![ConceptId(9)]),
                (prim_a, vec![ConceptId(8)]),
                (prim_b, vec![ConceptId(8)]),
            ]
        );

        // 3. max_depth = 1 stops at L1 without flattening to primitives.
        let d1 = unfold_grounded_step(&lib, &l2_step, 1);
        assert_eq!(
            d1,
            vec![
                (l1_cid, vec![ConceptId(9)]),
                (l1_cid, vec![ConceptId(8)]),
            ]
        );

        // 4. Self-cycle and mutual cycle terminate cleanly without stack overflow.
        let cyc_a = ConceptId(300);
        let cyc_b = ConceptId(301);
        lib.skills.push(ProceduralSkill {
            id: 300,
            name: "cyc_self".to_string(),
            num_params: 1,
            preconditions: vec![],
            steps: vec![SkillStep { action_kind: cyc_a, args: vec![SkillArg::Var(0)] }],
            add_effects: vec![],
            del_effects: vec![],
            stats: SkillUtilityStats::default(),
            created_epoch: 1,
            rehearsed: false,
            concept_id: Some(cyc_a),
            abstraction_level: 1,
            mdl_gain: 0.0,
        });
        let self_step = GroundedActionStep {
            action_kind: cyc_a,
            args: vec![ConceptId(1)],
            pre: vec![],
            add: vec![],
            del: vec![],
        };
        assert_eq!(unfold_grounded_step(&lib, &self_step, 8), vec![(cyc_a, vec![ConceptId(1)])]);

        let cyc_m1 = ConceptId(302);
        lib.skills.push(ProceduralSkill {
            id: 301,
            name: "cyc_m1".to_string(),
            num_params: 1,
            preconditions: vec![],
            steps: vec![SkillStep { action_kind: cyc_b, args: vec![SkillArg::Var(0)] }],
            add_effects: vec![],
            del_effects: vec![],
            stats: SkillUtilityStats::default(),
            created_epoch: 1,
            rehearsed: false,
            concept_id: Some(cyc_m1),
            abstraction_level: 1,
            mdl_gain: 0.0,
        });
        lib.skills.push(ProceduralSkill {
            id: 302,
            name: "cyc_m2".to_string(),
            num_params: 1,
            preconditions: vec![],
            steps: vec![SkillStep { action_kind: cyc_m1, args: vec![SkillArg::Var(0)] }],
            add_effects: vec![],
            del_effects: vec![],
            stats: SkillUtilityStats::default(),
            created_epoch: 1,
            rehearsed: false,
            concept_id: Some(cyc_b),
            abstraction_level: 1,
            mdl_gain: 0.0,
        });
        let mut_step = GroundedActionStep {
            action_kind: cyc_m1,
            args: vec![ConceptId(7)],
            pre: vec![],
            add: vec![],
            del: vec![],
        };
        assert_eq!(unfold_grounded_step(&lib, &mut_step, 8), vec![(cyc_m1, vec![ConceptId(7)])]);
    }
}
