//! Pure-domain Active Causal Experimental Design ("Scientist Mode") and Reusable Procedural
//! Skill Library contracts (`M63`, `R-046`, `R-098`, `R-123`–`R-131`).
//!
//! Strictly language-agnostic (`ConceptId`-keyed), zero `burn`, zero panics in production.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::{
    ConceptId, ConceptProgram, ConceptProgramLibrary, SelfModel, SemanticRelationKind, stable_hash,
};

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

impl GroundedAtom {
    pub fn remap_concept_id(&mut self, from: ConceptId, to: ConceptId) {
        if self.predicate == from {
            self.predicate = to;
        }
        for arg in &mut self.args {
            if *arg == from {
                *arg = to;
            }
        }
    }
}

/// Parameterized primitive step inside a compiled multi-step [`ProceduralSkill`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SkillStep {
    pub action_kind: ConceptId,
    pub args: Vec<SkillArg>,
}

impl SkillStep {
    pub fn remap_concept_id(&mut self, from: ConceptId, to: ConceptId) {
        if self.action_kind == from {
            self.action_kind = to;
        }
    }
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

impl GroundedActionStep {
    pub fn remap_concept_id(&mut self, from: ConceptId, to: ConceptId) {
        if self.action_kind == from {
            self.action_kind = to;
        }
        for arg in &mut self.args {
            if *arg == from {
                *arg = to;
            }
        }
        for atom in self
            .pre
            .iter_mut()
            .chain(self.add.iter_mut())
            .chain(self.del.iter_mut())
        {
            atom.remap_concept_id(from, to);
        }
    }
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
    /// Learned `512d` effect-delta embedding for DreamCoder-style neural recognition ranking (`M125-6`).
    #[serde(default)]
    pub effect_delta_vec: Vec<f32>,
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

/// Maximum number of real verified wake traces kept for sleep MDL compression (`M125-5`).
pub const MAX_WAKE_TRACE_BUFFER: usize = 256;

/// Provisional `ConceptId` base for STRIPS skills before memory reification (`M148-2`).
pub const PROVISIONAL_SKILL_CONCEPT_BASE: u32 = 0xE000_0000;

fn provisional_skill_cid(skill_id: u64) -> ConceptId {
    ConceptId(PROVISIONAL_SKILL_CONCEPT_BASE.wrapping_add(skill_id as u32))
}

/// Returns the set of skill IDs referenced by any OTHER skill's `steps`.
fn depended_on_ids(skills: &[&ProceduralSkill]) -> HashSet<u64> {
    let concept_to_id: HashMap<ConceptId, u64> = skills
        .iter()
        .filter_map(|sk| sk.concept_id.map(|cid| (cid, sk.id)))
        .collect();
    let mut deps = HashSet::new();
    for sk in skills {
        for step in &sk.steps {
            if let Some(&dep_id) = concept_to_id.get(&step.action_kind) {
                if dep_id != sk.id {
                    deps.insert(dep_id);
                }
            }
        }
    }
    deps
}

/// Computes the transitive closure of skill IDs reachable from `root_ids` via `steps`.
fn referenced_skill_ids_transitive(
    skills: &[&ProceduralSkill],
    root_ids: &HashSet<u64>,
) -> HashSet<u64> {
    let concept_to_id: HashMap<ConceptId, u64> = skills
        .iter()
        .filter_map(|sk| sk.concept_id.map(|cid| (cid, sk.id)))
        .collect();
    let id_to_idx: HashMap<u64, usize> = skills
        .iter()
        .enumerate()
        .map(|(i, sk)| (sk.id, i))
        .collect();
    let mut keep = root_ids.clone();
    let mut worklist: VecDeque<u64> = root_ids.iter().copied().collect();
    while let Some(sid) = worklist.pop_front() {
        let Some(&idx) = id_to_idx.get(&sid) else {
            continue;
        };
        for step in &skills[idx].steps {
            if let Some(&dep_id) = concept_to_id.get(&step.action_kind) {
                if keep.insert(dep_id) {
                    worklist.push_back(dep_id);
                }
            }
        }
    }
    keep
}

impl ConceptProgramLibrary {
    pub fn has_procedural_skills(&self) -> bool {
        self.programs.iter().any(|p| p.procedural_skill.is_some())
    }

    pub fn procedural_skill_count(&self) -> usize {
        self.programs
            .iter()
            .filter(|p| p.procedural_skill.is_some())
            .count()
    }

    pub fn procedural_skills(&self) -> impl Iterator<Item = &ProceduralSkill> {
        self.programs
            .iter()
            .filter_map(|p| p.procedural_skill.as_ref())
    }

    pub fn procedural_skills_mut(&mut self) -> impl Iterator<Item = &mut ProceduralSkill> {
        self.programs
            .iter_mut()
            .filter_map(|p| p.procedural_skill.as_mut())
    }

    pub fn skill_by_id(&self, id: u64) -> Option<&ProceduralSkill> {
        self.programs
            .iter()
            .filter_map(|p| p.procedural_skill.as_ref())
            .find(|s| s.id == id)
    }

    pub fn skill_by_id_mut(&mut self, id: u64) -> Option<&mut ProceduralSkill> {
        self.programs
            .iter_mut()
            .filter_map(|p| p.procedural_skill.as_mut())
            .find(|s| s.id == id)
    }

    pub fn skill_by_concept_id(&self, cid: ConceptId) -> Option<&ProceduralSkill> {
        self.programs
            .iter()
            .filter_map(|p| p.procedural_skill.as_ref())
            .find(|s| s.concept_id == Some(cid))
    }

    pub fn bind_skill_concept(&mut self, skill_id: u64, concept_id: ConceptId) -> bool {
        if let Some(prog) = self
            .programs
            .iter_mut()
            .find(|p| p.procedural_skill.as_ref().is_some_and(|s| s.id == skill_id))
        {
            prog.concept_id = concept_id;
            if let Some(ref mut sk) = prog.procedural_skill {
                sk.concept_id = Some(concept_id);
            }
            true
        } else {
            false
        }
    }

    pub fn push_procedural_skill(&mut self, skill: ProceduralSkill) {
        let fallback_cid = skill
            .concept_id
            .unwrap_or_else(|| provisional_skill_cid(skill.id));
        let prog = ConceptProgram::from_procedural_skill(&skill, fallback_cid);
        self.upsert(prog);
    }

    pub fn max_procedural_abstraction_level(&self) -> u8 {
        self.procedural_skills()
            .map(|s| s.abstraction_level)
            .max()
            .unwrap_or(0)
    }

    /// Records a real verified wake planning trace into the bounded `wake_action_traces` buffer
    /// (`M125-5`). Rejects imagined traces (`M67` quarantine) and traces shorter than 2 steps.
    pub fn record_wake_action_trace(
        &mut self,
        trace: Vec<GroundedActionStep>,
        is_imagination: bool,
    ) -> bool {
        if is_imagination || trace.len() < 2 {
            return false;
        }
        while self.wake_action_traces.len() >= MAX_WAKE_TRACE_BUFFER {
            self.wake_action_traces.pop_front();
        }
        self.wake_action_traces.push_back(trace);
        true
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
            effect_delta_vec: Vec::new(),
        };
        let sig = candidate.structural_signature();
        if let Some(existing_prog) = self.programs.iter_mut().find(|p| {
            p.procedural_skill
                .as_ref()
                .is_some_and(|s| s.structural_signature() == sig)
        }) {
            if let Some(ref mut existing) = existing_prog.procedural_skill {
                existing.stats.uses = existing.stats.uses.saturating_add(1);
                existing.stats.successes = existing.stats.successes.saturating_add(1);
                existing.stats.last_used_epoch = existing.stats.last_used_epoch.max(epoch);
                existing.rehearsed = false;
                existing_prog.stats = existing.stats.clone();
                existing_prog.status = crate::AbstractionStatus::Verified;
                return Some(existing.id);
            }
        }

        let id = candidate.id;
        self.next_skill_id = self.next_skill_id.saturating_add(1);
        self.push_procedural_skill(candidate);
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
        let total = self.procedural_skill_count();
        let rehearsed = self
            .procedural_skills()
            .filter(|s| s.rehearsed)
            .count();
        if 2 * (rehearsed + 1) > total + 1 {
            return None;
        }
        // Compile apart from `self`, so imagination never adds successes to a known skill.
        let mut scratch = Self::default();
        scratch.compile_trace_to_skill(name, trace, epoch)?;
        let mut skill = scratch.programs.pop()?.procedural_skill?;
        let sig = skill.structural_signature();
        if self
            .procedural_skills()
            .any(|s| s.structural_signature() == sig)
        {
            return None;
        }
        skill.id = self.next_skill_id;
        skill.stats = SkillUtilityStats::default();
        skill.rehearsed = true;
        skill.concept_id = None;
        self.next_skill_id = self.next_skill_id.saturating_add(1);
        let id = skill.id;
        self.push_procedural_skill(skill);
        Some(id)
    }

    /// Wake-Sleep library compression (`DreamCoder` `R-046`, `LILO` `R-129`, `M125-5`):
    /// greedily selects recurring `2..=3`-step sub-traces with support across `>= 2` distinct
    /// traces and strictly positive net MDL gain:
    ///
    /// `delta_mdl = non_overlapping_occurrences * (len - 1) - len > 0`
    ///
    /// For each accepted skill, invokes `mint_concept(&child_action_kinds)` to reify a first-class
    /// `ConceptId`; when `Some(cid)` is returned, binds `skill.concept_id = Some(cid)` and rewrites
    /// every non-overlapping matching window across `traces` into a single abstract
    /// [`GroundedActionStep`] so subsequent sleep cycles naturally discover higher-level skills.
    pub fn extract_common_subskills_mdl<F>(
        &mut self,
        traces: &mut [Vec<GroundedActionStep>],
        epoch: u64,
        mut mint_concept: F,
    ) -> Vec<u64>
    where
        F: FnMut(&[ConceptId]) -> Option<ConceptId>,
    {
        const MAX_ITERS: usize = 32;
        let mut admitted = Vec::new();
        let mut existing_sigs: HashSet<u64> = self
            .procedural_skills()
            .map(|s| s.structural_signature())
            .collect();

        for _ in 0..MAX_ITERS {
            let mut candidates: BTreeMap<u64, (usize, usize, Vec<GroundedActionStep>)> =
                BTreeMap::new();
            for win_len in [2usize, 3usize] {
                let mut trace_support: BTreeMap<u64, HashSet<usize>> = BTreeMap::new();
                let mut sample_sub: BTreeMap<u64, Vec<GroundedActionStep>> = BTreeMap::new();
                let mut occ_per_sig: BTreeMap<u64, usize> = BTreeMap::new();

                for (ti, tr) in traces.iter().enumerate() {
                    if tr.len() < win_len {
                        continue;
                    }
                    let mut sigs_in_trace: Vec<(usize, u64)> = Vec::new();
                    for start in 0..=(tr.len() - win_len) {
                        let sub = &tr[start..start + win_len];
                        let Some(abs) = abstract_trace_window(sub) else {
                            continue;
                        };
                        let sig = abs.signature();
                        if existing_sigs.contains(&sig) {
                            continue;
                        }
                        trace_support.entry(sig).or_default().insert(ti);
                        sample_sub.entry(sig).or_insert_with(|| sub.to_vec());
                        sigs_in_trace.push((start, sig));
                    }
                    // Count non-overlapping occurrences per signature greedily left-to-right.
                    let mut last_end: HashMap<u64, usize> = HashMap::new();
                    for (start, sig) in sigs_in_trace {
                        let end_prev = last_end.get(&sig).copied().unwrap_or(0);
                        if start >= end_prev {
                            *occ_per_sig.entry(sig).or_insert(0) += 1;
                            last_end.insert(sig, start + win_len);
                        }
                    }
                }

                for (sig, support_set) in trace_support {
                    let support = support_set.len();
                    let occ = occ_per_sig.get(&sig).copied().unwrap_or(0);
                    if support >= 2 && occ >= 2 {
                        if let Some(sub) = sample_sub.remove(&sig) {
                            candidates.insert(sig, (win_len, occ, sub));
                        }
                    }
                }
            }

            // Pick candidate with strictly positive ΔMDL = occ*(L-1) - L maximizing ΔMDL.
            let mut best: Option<(f32, usize, u64, Vec<GroundedActionStep>)> = None;
            for (sig, (win_len, occ, sub)) in candidates {
                let delta_mdl =
                    (occ as f32) * (win_len.saturating_sub(1) as f32) - (win_len as f32);
                if delta_mdl <= 0.0 {
                    continue;
                }
                let replace = match &best {
                    None => true,
                    Some((b_mdl, b_len, b_sig, _)) => {
                        if (delta_mdl - *b_mdl).abs() > 1e-6 {
                            delta_mdl > *b_mdl
                        } else if win_len != *b_len {
                            win_len > *b_len
                        } else {
                            sig < *b_sig
                        }
                    }
                };
                if replace {
                    best = Some((delta_mdl, win_len, sig, sub));
                }
            }

            let Some((best_mdl, best_len, best_sig, best_sub)) = best else {
                break;
            };

            let name = format!("sleep_macro_{:04x}", best_sig & 0xFFFF);
            let prev_len = self.procedural_skill_count();
            let Some(skill_id) = self.compile_trace_to_skill(name, &best_sub, epoch) else {
                existing_sigs.insert(best_sig);
                continue;
            };
            existing_sigs.insert(best_sig);
            if self.procedural_skill_count() <= prev_len {
                continue;
            }
            if let Some(prog) = self
                .programs
                .iter_mut()
                .find(|p| p.procedural_skill.as_ref().is_some_and(|s| s.id == skill_id))
            {
                prog.mdl_gain = best_mdl;
                if let Some(ref mut sk) = prog.procedural_skill {
                    sk.mdl_gain = best_mdl;
                }
            }
            let child_kinds: Vec<ConceptId> = best_sub.iter().map(|s| s.action_kind).collect();
            if let Some(cid) = mint_concept(&child_kinds) {
                let _ = self.bind_skill_concept(skill_id, cid);
                // Rewrite matching non-overlapping windows across all traces using the new ConceptId.
                for tr in traces.iter_mut() {
                    if tr.len() < best_len {
                        continue;
                    }
                    let mut rewritten = Vec::with_capacity(tr.len());
                    let mut i = 0usize;
                    while i < tr.len() {
                        if i + best_len <= tr.len() {
                            if let Some(abs) = abstract_trace_window(&tr[i..i + best_len]) {
                                if abs.signature() == best_sig {
                                    rewritten.push(GroundedActionStep {
                                        action_kind: cid,
                                        args: abs.bindings,
                                        pre: abs.net_pre_vec,
                                        add: abs.net_add_vec,
                                        del: abs.net_del_vec,
                                    });
                                    i += best_len;
                                    continue;
                                }
                            }
                        }
                        rewritten.push(tr[i].clone());
                        i += 1;
                    }
                    *tr = rewritten;
                }
            }
            admitted.push(skill_id);
        }
        admitted
    }

    /// Wake-Sleep library compression (`DreamCoder` `R-046`, `LILO` `R-129`): scans recurring
    /// 2..=3-step sub-traces occurring across `>= 2` traces with positive net MDL gain (`M125-5`).
    pub fn extract_common_subskills_in_sleep(
        &mut self,
        traces: &[Vec<GroundedActionStep>],
        epoch: u64,
    ) -> usize {
        let mut owned = traces.to_vec();
        self.extract_common_subskills_mdl(&mut owned, epoch, |_| None)
            .len()
    }

    /// Sleep-time `Minton (1990)` (`R-130`) Utility-Problem pruning over procedural skill entries
    /// only (never evicting relational, visual, or epistemic `ConceptProgram`s, `M148-2`).
    pub fn prune_low_utility_in_sleep(&mut self, now_epoch: u64, stale_window_epochs: u64) -> usize {
        let mut non_skills: Vec<ConceptProgram> = Vec::new();
        let mut skill_progs: Vec<ConceptProgram> = Vec::new();
        for p in self.programs.drain(..) {
            if p.procedural_skill.is_some() {
                skill_progs.push(p);
            } else {
                non_skills.push(p);
            }
        }
        let before = skill_progs.len();

        // Pass 1: dedup (preferring depended-on, reified, higher-use skills) + utility/staleness.
        let skill_refs: Vec<&ProceduralSkill> = skill_progs
            .iter()
            .filter_map(|p| p.procedural_skill.as_ref())
            .collect();
        let all_depended = depended_on_ids(&skill_refs);
        let mut dedup_order: Vec<usize> = (0..skill_refs.len()).collect();
        dedup_order.sort_by(|&a, &b| {
            let sa = skill_refs[a];
            let sb = skill_refs[b];
            all_depended
                .contains(&sb.id)
                .cmp(&all_depended.contains(&sa.id))
                .then_with(|| sb.concept_id.is_some().cmp(&sa.concept_id.is_some()))
                .then_with(|| sb.stats.uses.cmp(&sa.stats.uses))
                .then_with(|| sa.id.cmp(&sb.id))
        });
        let mut seen_sigs: HashSet<u64> = HashSet::new();
        let mut base_keep: HashSet<u64> = HashSet::new();
        for idx in dedup_order {
            let sk = skill_refs[idx];
            let sig = sk.structural_signature();
            if !seen_sigs.insert(sig) {
                continue;
            }
            if sk.stats.uses >= 2 && sk.stats.success_rate() < 0.50 {
                continue;
            }
            if sk.stats.uses == 0 && sk.stats.match_attempts >= 6 {
                continue;
            }
            if sk.stats.uses == 0
                && now_epoch.saturating_sub(sk.created_epoch) > stale_window_epochs
            {
                continue;
            }
            if sk.stats.net_utility_score() < -0.25 {
                continue;
            }
            base_keep.insert(sk.id);
        }
        // Shield transitive L1+ dependencies of any skill retained in Pass 1.
        let protected = referenced_skill_ids_transitive(&skill_refs, &base_keep);
        skill_progs.retain(|p| {
            p.procedural_skill
                .as_ref()
                .is_some_and(|sk| protected.contains(&sk.id))
        });

        // Pass 2: cap eviction avoiding skills still depended on by higher-level skills.
        let cap = self.max_skills.max(4);
        while skill_progs.len() > cap {
            let refs: Vec<&ProceduralSkill> = skill_progs
                .iter()
                .filter_map(|p| p.procedural_skill.as_ref())
                .collect();
            let depended = depended_on_ids(&refs);
            let lowest_cmp = |a: &ProceduralSkill, b: &ProceduralSkill| {
                a.stats
                    .net_utility_score()
                    .total_cmp(&b.stats.net_utility_score())
                    .then_with(|| a.stats.uses.cmp(&b.stats.uses))
                    .then_with(|| a.created_epoch.cmp(&b.created_epoch))
                    .then_with(|| b.id.cmp(&a.id))
            };
            let drop_pos = refs
                .iter()
                .enumerate()
                .filter(|(_, s)| !depended.contains(&s.id))
                .min_by(|(_, a), (_, b)| lowest_cmp(a, b))
                .or_else(|| refs.iter().enumerate().min_by(|(_, a), (_, b)| lowest_cmp(a, b)))
                .map(|(idx, _)| idx);
            if let Some(idx) = drop_pos {
                skill_progs.remove(idx);
            } else {
                break;
            }
        }
        skill_progs.sort_by(|pa, pb| {
            let (Some(a), Some(b)) = (pa.procedural_skill.as_ref(), pb.procedural_skill.as_ref())
            else {
                return std::cmp::Ordering::Equal;
            };
            b.stats
                .net_utility_score()
                .total_cmp(&a.stats.net_utility_score())
                .then_with(|| b.stats.uses.cmp(&a.stats.uses))
        });

        // Pass 3: Preserve the R-075 real-data floor, preferring non-depended rehearsed skills.
        let real_count = skill_progs
            .iter()
            .filter_map(|p| p.procedural_skill.as_ref())
            .filter(|s| !s.rehearsed)
            .count();
        loop {
            let refs: Vec<&ProceduralSkill> = skill_progs
                .iter()
                .filter_map(|p| p.procedural_skill.as_ref())
                .collect();
            let rehearsed_count = refs.iter().filter(|s| s.rehearsed).count();
            if rehearsed_count <= real_count {
                break;
            }
            let depended = depended_on_ids(&refs);
            let rehearsed_cmp = |a: &ProceduralSkill, b: &ProceduralSkill| {
                a.stats
                    .net_utility_score()
                    .total_cmp(&b.stats.net_utility_score())
                    .then_with(|| a.created_epoch.cmp(&b.created_epoch))
                    .then_with(|| b.id.cmp(&a.id))
            };
            let drop_pos = refs
                .iter()
                .enumerate()
                .filter(|(_, s)| s.rehearsed && !depended.contains(&s.id))
                .min_by(|(_, a), (_, b)| rehearsed_cmp(a, b))
                .or_else(|| {
                    refs.iter()
                        .enumerate()
                        .filter(|(_, s)| s.rehearsed)
                        .min_by(|(_, a), (_, b)| rehearsed_cmp(a, b))
                })
                .map(|(idx, _)| idx);
            if let Some(idx) = drop_pos {
                skill_progs.remove(idx);
            } else {
                break;
            }
        }
        let pruned = before.saturating_sub(skill_progs.len());
        self.programs = non_skills;
        self.programs.extend(skill_progs);
        pruned
    }

    /// Records a runtime outcome for `skill_id` to keep Minton utility statistics accurate.
    pub fn record_skill_outcome(
        &mut self,
        skill_id: u64,
        succeeded: bool,
        steps_saved: usize,
        epoch: u64,
    ) {
        if let Some(prog) = self
            .programs
            .iter_mut()
            .find(|p| p.procedural_skill.as_ref().is_some_and(|s| s.id == skill_id))
        {
            if let Some(ref mut sk) = prog.procedural_skill {
                sk.stats.uses = sk.stats.uses.saturating_add(1);
                if succeeded {
                    sk.stats.successes = sk.stats.successes.saturating_add(1);
                    sk.stats.total_steps_saved =
                        sk.stats.total_steps_saved.saturating_add(steps_saved as u64);
                }
                sk.stats.last_used_epoch = sk.stats.last_used_epoch.max(epoch);
                prog.stats = sk.stats.clone();
            }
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

    /// Graduates an oracle-verified code solution into [`ConceptProgramLibrary::code_skills`] (`M116`).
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

        for prog in &mut self.programs {
            if let Some(ref mut sk) = prog.procedural_skill {
                Self::instantiate_skill_at(
                    sk,
                    state,
                    &state_vec,
                    max_bindings_per_skill,
                    &mut out,
                    &mut total_checks,
                );
                prog.stats.match_attempts = sk.stats.match_attempts;
            }
        }
        (out, total_checks)
    }

    /// Instantiates only the specified ranked subset of skill indices (into `self.programs`,
    /// `M125-6` neural recognition guidance), returning `(instantiations, total_match_checks)`.
    pub fn instantiate_ranked_skills(
        &mut self,
        state: &BTreeSet<GroundedAtom>,
        program_indices: &[usize],
        max_bindings_per_skill: usize,
    ) -> (Vec<SkillInstantiation>, usize) {
        let mut out = Vec::new();
        let mut total_checks = 0usize;
        let state_vec: Vec<&GroundedAtom> = state.iter().collect();

        for &idx in program_indices {
            if let Some(prog) = self.programs.get_mut(idx) {
                if let Some(ref mut sk) = prog.procedural_skill {
                    Self::instantiate_skill_at(
                        sk,
                        state,
                        &state_vec,
                        max_bindings_per_skill,
                        &mut out,
                        &mut total_checks,
                    );
                    prog.stats.match_attempts = sk.stats.match_attempts;
                }
            }
        }
        (out, total_checks)
    }

    fn instantiate_skill_at(
        sk: &mut ProceduralSkill,
        state: &BTreeSet<GroundedAtom>,
        state_vec: &[&GroundedAtom],
        max_bindings_per_skill: usize,
        out: &mut Vec<SkillInstantiation>,
        total_checks: &mut usize,
    ) {
        sk.stats.match_attempts = sk.stats.match_attempts.saturating_add(1);
        let mut found_bindings: Vec<Vec<ConceptId>> = Vec::new();
        let mut env = vec![None; sk.num_params as usize];
        unify_preconditions(
            &sk.preconditions,
            0,
            state_vec,
            &mut env,
            &mut found_bindings,
            max_bindings_per_skill.max(1),
            total_checks,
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
}

struct AbstractedWindow {
    num_params: u8,
    preconditions: Vec<SymbolicAtom>,
    steps: Vec<SkillStep>,
    bindings: Vec<ConceptId>,
    net_pre_vec: Vec<GroundedAtom>,
    net_add_vec: Vec<GroundedAtom>,
    net_del_vec: Vec<GroundedAtom>,
}

impl AbstractedWindow {
    fn signature(&self) -> u64 {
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

fn abstract_trace_window(trace: &[GroundedActionStep]) -> Option<AbstractedWindow> {
    if trace.len() < 2 {
        return None;
    }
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

    let mut var_map: HashMap<ConceptId, u8> = HashMap::new();
    let mut bindings: Vec<ConceptId> = Vec::new();
    let mut intern = |cid: ConceptId| -> SkillArg {
        if let Some(&v) = var_map.get(&cid) {
            SkillArg::Var(v)
        } else {
            let idx = var_map.len().min(u8::MAX as usize) as u8;
            var_map.insert(cid, idx);
            bindings.push(cid);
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
    for g in &net_add {
        for &c in &g.args {
            let _ = intern(c);
        }
    }
    for g in &net_del {
        for &c in &g.args {
            let _ = intern(c);
        }
    }
    let num_params = var_map.len().min(u8::MAX as usize) as u8;
    Some(AbstractedWindow {
        num_params,
        preconditions,
        steps,
        bindings,
        net_pre_vec: net_pre.into_iter().collect(),
        net_add_vec: net_add.into_iter().collect(),
        net_del_vec: net_del.into_iter().collect(),
    })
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
    library: &ConceptProgramLibrary,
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
    library: &ConceptProgramLibrary,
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

// =============================================================================
// Part 3: MDL-Gated Relational Predicate Invention (`M125-6`, unified in `M148-2`)
// =============================================================================

/// Compositional relational motif compressed into a newly invented `ConceptId` (`M125-6`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RelationalMotif {
    /// Recurring 2-hop chain `?X --[rel1]--> ?Y  ∧  ?Y --[rel2]--> ?Z`.
    Chain2Hop {
        rel1: SemanticRelationKind,
        rel2: SemanticRelationKind,
    },
    /// Recurring multi-property conjunction shared by multiple entities (sorted, deduped, `len >= 2`).
    PropertyBundle {
        properties: Vec<(SemanticRelationKind, ConceptId)>,
    },
    /// Higher-order composition `?X --[first_predicate]--> ?Y  ∧  ?Y --[second_predicate]--> ?Z`.
    ComposedChain {
        first_predicate: ConceptId,
        second_predicate: ConceptId,
    },
    /// Cross-domain structural role-graph anti-unification schema (`M140-4`): entity carries
    /// confirmed outgoing edges matching all relation kinds in `relations` across `>= 2` domains.
    RoleGraphSchema {
        relations: Vec<SemanticRelationKind>,
    },
}

impl RelationalMotif {
    pub fn remap_concept_id(&mut self, from: ConceptId, to: ConceptId) {
        if from == to {
            return;
        }
        match self {
            Self::Chain2Hop { .. } | Self::RoleGraphSchema { .. } => {}
            Self::PropertyBundle { properties } => {
                for (_, cid) in properties.iter_mut() {
                    if *cid == from {
                        *cid = to;
                    }
                }
                properties.sort_unstable_by_key(|(k, c)| (*k as u8, c.0));
                properties.dedup();
            }
            Self::ComposedChain {
                first_predicate,
                second_predicate,
            } => {
                if *first_predicate == from {
                    *first_predicate = to;
                }
                if *second_predicate == from {
                    *second_predicate = to;
                }
            }
        }
    }
}

/// Concrete inference emitted by applying an invented relational `ConceptProgram` to an entity (`M125-6`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationalDerivation {
    pub predicate_concept: ConceptId,
    pub subject: ConceptId,
    /// `Some(z)` for binary `Chain2Hop`/`ComposedChain`; `None` for unary `PropertyBundle`.
    pub object: Option<ConceptId>,
    pub abstraction_level: u8,
    pub via_intermediates: Vec<ConceptId>,
    pub confidence: f32,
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
        let mut lib = ConceptProgramLibrary::default();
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
        assert_eq!(lib.procedural_skill_count(), 1);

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
        lib.push_procedural_skill(ProceduralSkill {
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
            effect_delta_vec: Vec::new(),
        });
        let pruned = lib.prune_low_utility_in_sleep(5, 100);
        assert_eq!(pruned, 1);
        assert_eq!(lib.procedural_skill_count(), 1);
        assert!(lib.skill_by_id(sid).is_some());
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
        let mut lib = ConceptProgramLibrary::default();
        assert_eq!(lib.compile_rehearsed_skill("dream", &trace(1), 1), None, "no real skill yet");

        let real = lib.compile_trace_to_skill("real", &trace(1), 1).expect("real");
        let before = lib.skill_by_id(real).expect("real").stats.clone();
        assert_eq!(lib.compile_rehearsed_skill("same", &trace(1), 2), None);
        assert_eq!(lib.skill_by_id(real).expect("real").stats, before, "imagining a known skill is not a success");

        let dream = lib.compile_rehearsed_skill("dream", &trace(11), 3).expect("rehearsed");
        assert_ne!(dream, real);
        assert_eq!(lib.skill_by_id(dream).expect("dream").stats, SkillUtilityStats::default());
        assert_eq!(lib.compile_rehearsed_skill("more", &trace(21), 4), None, "half is the cap");

        lib.compile_trace_to_skill("done for real", &trace(11), 5);
        assert!(!lib.skill_by_id(dream).expect("dream").rehearsed);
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
        let mut lib = ConceptProgramLibrary::default();
        let r1 = lib.compile_trace_to_skill("real_bad", &trace(1), 1).expect("r1");
        let _r2 = lib.compile_trace_to_skill("real_good", &trace(10), 1).expect("r2");
        let _d1 = lib.compile_rehearsed_skill("dream_1", &trace(20), 2).expect("d1");
        let _d2 = lib.compile_rehearsed_skill("dream_2", &trace(30), 3).expect("d2");
        // Make r1 fail so pruning drops it; one rehearsed skill must also be trimmed.
        lib.record_skill_outcome(r1, false, 0, 4);
        lib.record_skill_outcome(r1, false, 0, 5);
        let pruned = lib.prune_low_utility_in_sleep(6, 100);
        assert_eq!(pruned, 2);
        let real = lib.procedural_skills().filter(|s| !s.rehearsed).count();
        let rehearsed = lib.procedural_skills().filter(|s| s.rehearsed).count();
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
        // Legacy serialized ConceptProgramLibrary without `code_skills` deserializes cleanly.
        let legacy_json = r#"{"programs":[],"wake_traces":[],"refuted_tombstones":[],"max_programs":512}"#;
        let mut lib: ConceptProgramLibrary =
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

        let mut lib = ConceptProgramLibrary::default();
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
        assert_eq!(lib.max_procedural_abstraction_level(), 2);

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
        lib.push_procedural_skill(ProceduralSkill {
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
            effect_delta_vec: Vec::new(),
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
        lib.push_procedural_skill(ProceduralSkill {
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
            effect_delta_vec: Vec::new(),
        });
        lib.push_procedural_skill(ProceduralSkill {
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
            effect_delta_vec: Vec::new(),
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

    #[test]
    fn m125_5_mdl_gate_rewrites_traces_and_rejects_noise_and_imagination() {
        let p = |id: u32, x: ConceptId| GroundedAtom {
            predicate: ConceptId(id),
            args: vec![x],
        };
        let step = |act: u32, x: ConceptId, pre_id: u32, add_id: u32| GroundedActionStep {
            action_kind: ConceptId(act),
            args: vec![x],
            pre: vec![p(pre_id, x)],
            add: vec![p(add_id, x)],
            del: vec![],
        };

        let mut lib = ConceptProgramLibrary::default();
        // M67: imagined traces must be rejected from wake_action_traces.
        assert!(!lib.record_wake_action_trace(
            vec![step(1, ConceptId(10), 10, 11), step(2, ConceptId(10), 11, 12)],
            true,
        ));
        assert!(lib.wake_action_traces.is_empty());
        // Bounded cap check.
        for i in 0..(MAX_WAKE_TRACE_BUFFER + 10) {
            let x = ConceptId(1000 + i as u32);
            assert!(lib.record_wake_action_trace(
                vec![step(1, x, 10, 11), step(2, x, 11, 12)],
                false,
            ));
        }
        assert_eq!(lib.wake_action_traces.len(), MAX_WAKE_TRACE_BUFFER);

        // Greedy MDL picks L=3 (ΔMDL = 3*2 - 3 = 3) over L=2 sub-windows (ΔMDL = 3*1 - 2 = 1)
        // and rewrites each length-3 trace to a single abstract step.
        let mut lib2 = ConceptProgramLibrary::default();
        let mut next_cid = 50_000u32;
        let mut traces_a: Vec<Vec<GroundedActionStep>> = (0..3u32)
            .map(|i| {
                let x = ConceptId(200 + i);
                vec![
                    step(10, x, 1, 2),
                    step(11, x, 2, 3),
                    step(12, x, 3, 4),
                ]
            })
            .collect();
        let admitted_a = lib2.extract_common_subskills_mdl(&mut traces_a, 1, |_| {
            let c = ConceptId(next_cid);
            next_cid += 1;
            Some(c)
        });
        assert_eq!(admitted_a.len(), 1);
        let l1_a = lib2.skill_by_id(admitted_a[0]).unwrap();
        assert_eq!(l1_a.steps.len(), 3);
        assert_eq!(l1_a.abstraction_level, 1);
        assert!((l1_a.mdl_gain - 3.0).abs() < 1e-5);
        let l1_a_cid = l1_a.concept_id.unwrap();
        assert!(traces_a.iter().all(|tr| tr.len() == 1 && tr[0].action_kind == l1_a_cid));

        // Add L1_B and then verify Sleep 2 compresses [L1_A, L1_B] into abstraction_level = 2.
        let mut traces_b: Vec<Vec<GroundedActionStep>> = (0..3u32)
            .map(|i| {
                let x = ConceptId(300 + i);
                vec![
                    step(20, x, 4, 5),
                    step(21, x, 5, 6),
                    step(22, x, 6, 7),
                ]
            })
            .collect();
        let admitted_b = lib2.extract_common_subskills_mdl(&mut traces_b, 1, |_| {
            let c = ConceptId(next_cid);
            next_cid += 1;
            Some(c)
        });
        let l1_b_cid = lib2.skill_by_id(admitted_b[0]).unwrap().concept_id.unwrap();

        // 3 traces of [L1_A, L1_B]: ΔMDL = 3*(2-1) - 2 = 1.0 > 0.
        let mut traces_t2: Vec<Vec<GroundedActionStep>> = (0..3u32)
            .map(|i| {
                let x = ConceptId(400 + i);
                vec![
                    step(l1_a_cid.0, x, 1, 4),
                    step(l1_b_cid.0, x, 4, 7),
                ]
            })
            .collect();
        let admitted_l2 = lib2.extract_common_subskills_mdl(&mut traces_t2, 2, |_| {
            let c = ConceptId(next_cid);
            next_cid += 1;
            Some(c)
        });
        assert_eq!(admitted_l2.len(), 1);
        let l2 = lib2.skill_by_id(admitted_l2[0]).unwrap();
        assert_eq!(l2.abstraction_level, 2);
        assert!((l2.mdl_gain - 1.0).abs() < 1e-5);
        assert_eq!(lib2.max_abstraction_level(), 2);

        // Non-repeating noise mints 0 skills.
        let noise: Vec<Vec<GroundedActionStep>> = (0..20u32)
            .map(|i| {
                let x = ConceptId(9000 + i);
                vec![
                    step(5000 + i * 3, x, 100 + i * 3, 101 + i * 3),
                    step(5001 + i * 3, x, 101 + i * 3, 102 + i * 3),
                ]
            })
            .collect();
        let mut noise_lib = ConceptProgramLibrary::default();
        assert_eq!(noise_lib.extract_common_subskills_in_sleep(&noise, 1), 0);
    }

    #[test]
    fn m125_prune_protects_l1_dependencies_of_retained_l2_and_retires_orphaned_l1() {
        let mut lib = ConceptProgramLibrary {
            max_skills: 5,
            ..Default::default()
        };
        let make_skill = |id: u64,
                          cid: u32,
                          action: u32,
                          pred: u32,
                          uses: u32,
                          successes: u32,
                          match_attempts: u32,
                          created_epoch: u64,
                          level: u8| ProceduralSkill {
            id,
            name: format!("sk_{id}"),
            num_params: 1,
            preconditions: vec![SymbolicAtom {
                predicate: ConceptId(pred),
                args: vec![SkillArg::Var(0)],
            }],
            steps: vec![SkillStep {
                action_kind: ConceptId(action),
                args: vec![SkillArg::Var(0)],
            }],
            add_effects: vec![SymbolicAtom {
                predicate: ConceptId(pred + 1),
                args: vec![SkillArg::Var(0)],
            }],
            del_effects: Vec::new(),
            stats: SkillUtilityStats {
                uses,
                successes,
                match_attempts: u64::from(match_attempts),
                total_steps_saved: u64::from(uses),
                last_used_epoch: created_epoch,
            },
            created_epoch,
            rehearsed: false,
            concept_id: Some(ConceptId(cid)),
            abstraction_level: level,
            mdl_gain: 1.0,
            effect_delta_vec: Vec::new(),
        };

        // L1 children look completely stale / low-utility because planner prefers L2.
        let l1_a = make_skill(1, 101, 10, 1000, 0, 0, 20, 0, 1);
        let l1_b = make_skill(2, 102, 20, 1002, 0, 0, 20, 0, 1);
        // L2 depends on both L1_a (101) and L1_b (102) and succeeds reliably with high step savings.
        let mut l2 = make_skill(3, 201, 101, 1000, 5, 5, 5, 100, 2);
        l2.stats.total_steps_saved = 20;
        l2.add_effects = vec![SymbolicAtom {
            predicate: ConceptId(1003),
            args: vec![SkillArg::Var(0)],
        }];
        l2.steps = vec![
            SkillStep {
                action_kind: ConceptId(101),
                args: vec![SkillArg::Var(0)],
            },
            SkillStep {
                action_kind: ConceptId(102),
                args: vec![SkillArg::Var(0)],
            },
        ];
        lib.push_procedural_skill(l1_a);
        lib.push_procedural_skill(l1_b);
        lib.push_procedural_skill(l2);
        // Add 6 distractors pushing total to 9 > max_skills (5).
        for d in 0..6u64 {
            let mut sk = make_skill(10 + d, 300 + d as u32, 50 + d as u32, 2000 + d as u32 * 4, 2, 2, 2, 50, 1);
            sk.stats.total_steps_saved = d;
            lib.push_procedural_skill(sk);
        }

        let _ = lib.prune_low_utility_in_sleep(1000, 200);
        assert!(lib.procedural_skill_count() <= 5, "cap violated: {}", lib.procedural_skill_count());
        assert!(lib.skill_by_id(3).is_some(), "L2 must survive");
        assert!(lib.skill_by_id(1).is_some(), "L1_a dependency must survive");
        assert!(lib.skill_by_id(2).is_some(), "L1_b dependency must survive");

        let unfolded = unfold_grounded_step(
            &lib,
            &GroundedActionStep {
                action_kind: ConceptId(201),
                args: vec![ConceptId(7)],
                pre: Vec::new(),
                add: Vec::new(),
                del: Vec::new(),
            },
            4,
        );
        assert_eq!(unfolded.len(), 2);
        assert_eq!(unfolded[0].0, ConceptId(10));
        assert_eq!(unfolded[1].0, ConceptId(20));

        // Now fail L2 -> L2 AND its now-orphaned stale L1 children should all be pruned.
        if let Some(sk) = lib.skill_by_id_mut(3) {
            sk.stats.uses = 4;
            sk.stats.successes = 1;
        }
        let _ = lib.prune_low_utility_in_sleep(1000, 200);
        assert!(lib.skill_by_id(3).is_none(), "failing L2 should be pruned");
        assert!(lib.skill_by_id(1).is_none(), "orphaned stale L1_a should be pruned");
        assert!(lib.skill_by_id(2).is_none(), "orphaned stale L1_b should be pruned");
    }
}
