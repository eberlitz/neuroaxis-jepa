//! Multi-variable (`5–10` node) active causal discovery with hidden confounders,
//! controlled mediation-blocking interventions, and Pearl backdoor fork screening (`M131`).
//!
//! Pure domain math (zero `burn`/`image`, zero panics in production code).
//! Extends the 2-variable `M63` causal lab (`crate::scientist`) using:
//! - Stage-wise active intervention design separating observable edges from latent
//!   confounders (Kocaoglu et al., *NeurIPS 2017*, `R-302`; Addanki et al., *ICML 2020*, `R-304`),
//! - Budgeted `EIG / cost` Bayesian experimental design (Agrawal et al., *AISTATS 2019*, `R-303`),
//! - Near-unfaithful / mixed-sign canceling path handling (Uhler et al., *Ann. Stat. 2013*, `R-305`).

use std::collections::{BTreeSet, VecDeque};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::epistemic::SelfModel;

/// Structured error returned when constructing or querying a [`MultiVarScm`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MultiVarScmError {
    EmptyGraph,
    CycleDetected,
    InvalidIndex { idx: usize, limit: usize },
    InvalidProbability,
}

impl fmt::Display for MultiVarScmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => f.write_str("SCM must contain at least one observed variable"),
            Self::CycleDetected => f.write_str("cycle detected among observed variables in SCM"),
            Self::InvalidIndex { idx, limit } => {
                write!(f, "invalid variable index {idx} (limit {limit})")
            }
            Self::InvalidProbability => {
                f.write_str("invalid non-finite weight or bias parameter")
            }
        }
    }
}

impl std::error::Error for MultiVarScmError {}

/// Metadata governing whether an observed variable may be intervened on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiVarInterventionSpec {
    pub var_idx: usize,
    pub cost: f32,
    pub safe: bool,
    pub manipulable: bool,
    #[serde(default)]
    pub required_capability: Option<String>,
}

impl MultiVarInterventionSpec {
    /// Returns `true` iff this variable is safe, manipulable, and its required capability is live.
    pub fn is_allowed(&self, self_model: &SelfModel) -> bool {
        if !self.safe || !self.manipulable {
            return false;
        }
        if let Some(ref cap) = self.required_capability {
            if !self_model.is_capability_active(cap) {
                return false;
            }
        }
        true
    }
}

/// A single atomic `do()` intervention clamping one or more observed variables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiVarDoAction {
    pub targets: Vec<(usize, bool)>,
    pub total_cost: f32,
}

/// A matched-pair interventional probe: `(do(target=1, hold...), do(target=0, hold...))`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiVarProbe {
    pub target: usize,
    /// Optional controlled variables clamped to `val` (e.g. mediators held at `false`).
    pub controls: Vec<(usize, bool)>,
}

impl MultiVarProbe {
    /// Converts this matched-pair probe into its two atomic `do()` actions.
    pub fn into_actions(self, specs: &[MultiVarInterventionSpec]) -> (MultiVarDoAction, MultiVarDoAction) {
        let unit_cost = |idx: usize| -> f32 {
            specs
                .get(idx)
                .map(|s| if s.cost.is_finite() { s.cost.max(0.1) } else { 1.0 })
                .unwrap_or(1.0)
        };
        let single_cost = unit_cost(self.target)
            + self.controls.iter().map(|(c, _)| unit_cost(*c)).sum::<f32>();

        let mut t_hi = Vec::with_capacity(1 + self.controls.len());
        t_hi.push((self.target, true));
        t_hi.extend(self.controls.iter().copied());

        let mut t_lo = Vec::with_capacity(1 + self.controls.len());
        t_lo.push((self.target, false));
        t_lo.extend(self.controls.iter().copied());

        (
            MultiVarDoAction {
                targets: t_hi,
                total_cost: single_cost,
            },
            MultiVarDoAction {
                targets: t_lo,
                total_cost: single_cost,
            },
        )
    }

    /// Cost of executing the full matched pair (`2` atomic `do()` calls).
    pub fn pair_cost(&self, specs: &[MultiVarInterventionSpec]) -> f32 {
        let unit_cost = |idx: usize| -> f32 {
            specs
                .get(idx)
                .map(|s| if s.cost.is_finite() { s.cost.max(0.1) } else { 1.0 })
                .unwrap_or(1.0)
        };
        2.0 * (unit_cost(self.target)
            + self.controls.iter().map(|(c, _)| unit_cost(*c)).sum::<f32>())
    }
}

/// Six mutually exclusive causal hypotheses for an unordered pair `(i, j)` with `i < j`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PairCausalState {
    DirectIJ = 0,
    DirectJI = 1,
    MediatedIJ = 2,
    MediatedJI = 3,
    HiddenConfounded = 4,
    Independent = 5,
}

impl PairCausalState {
    pub const ALL: [PairCausalState; 6] = [
        PairCausalState::DirectIJ,
        PairCausalState::DirectJI,
        PairCausalState::MediatedIJ,
        PairCausalState::MediatedJI,
        PairCausalState::HiddenConfounded,
        PairCausalState::Independent,
    ];
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_f32_unit(state: &mut u64) -> f32 {
    let bits = splitmix64(state) >> 40;
    (bits as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn g2_from_2x2(n00: f32, n01: f32, n10: f32, n11: f32) -> f32 {
    let total = n00 + n01 + n10 + n11;
    if total <= 1e-6 {
        return 0.0;
    }
    let r0 = n00 + n01;
    let r1 = n10 + n11;
    let c0 = n00 + n10;
    let c1 = n01 + n11;
    let cells = [
        (n00, r0 * c0 / total),
        (n01, r0 * c1 / total),
        (n10, r1 * c0 / total),
        (n11, r1 * c1 / total),
    ];
    let mut g2 = 0.0f32;
    for (o, e) in cells {
        if o > 1e-6 && e > 1e-6 {
            g2 += 2.0 * o * (o / e).ln();
        }
    }
    g2.max(0.0)
}

#[inline]
fn phi_from_2x2(n00: f32, n01: f32, n10: f32, n11: f32) -> f32 {
    let num = n11 * n00 - n10 * n01;
    let denom = ((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)).sqrt();
    if denom <= 1e-6 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

/// Stochastic logistic Structural Causal Model over `num_obs` observed variables
/// and `num_latent` unobserved latent confounders.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiVarScm {
    pub num_obs: usize,
    pub num_latent: usize,
    /// Directed observed edges `(parent, child, weight)`.
    pub obs_edges: Vec<(usize, usize, f32)>,
    /// Latent-to-observed edges `(latent_u, obs_v, weight)`.
    pub latent_edges: Vec<(usize, usize, f32)>,
    /// Structural intercept per observed variable.
    pub obs_bias: Vec<f32>,
    /// Validated topological ordering of observed variables `0..num_obs`.
    pub topo_order: Vec<usize>,
}

impl MultiVarScm {
    /// Builds and validates a `MultiVarScm` (checking bounds, finiteness, and acyclicity via Kahn's algorithm).
    pub fn new(
        num_obs: usize,
        num_latent: usize,
        obs_edges: Vec<(usize, usize, f32)>,
        latent_edges: Vec<(usize, usize, f32)>,
        obs_bias: Vec<f32>,
    ) -> Result<Self, MultiVarScmError> {
        if num_obs == 0 {
            return Err(MultiVarScmError::EmptyGraph);
        }
        if obs_bias.len() != num_obs {
            return Err(MultiVarScmError::InvalidIndex {
                idx: obs_bias.len(),
                limit: num_obs,
            });
        }
        for &b in &obs_bias {
            if !b.is_finite() {
                return Err(MultiVarScmError::InvalidProbability);
            }
        }
        let mut indeg = vec![0usize; num_obs];
        let mut adj = vec![Vec::new(); num_obs];
        for &(u, v, w) in &obs_edges {
            if u >= num_obs {
                return Err(MultiVarScmError::InvalidIndex {
                    idx: u,
                    limit: num_obs,
                });
            }
            if v >= num_obs {
                return Err(MultiVarScmError::InvalidIndex {
                    idx: v,
                    limit: num_obs,
                });
            }
            if !w.is_finite() {
                return Err(MultiVarScmError::InvalidProbability);
            }
            if u == v {
                return Err(MultiVarScmError::CycleDetected);
            }
            adj[u].push(v);
            indeg[v] += 1;
        }
        for &(u, v, w) in &latent_edges {
            if u >= num_latent {
                return Err(MultiVarScmError::InvalidIndex {
                    idx: u,
                    limit: num_latent,
                });
            }
            if v >= num_obs {
                return Err(MultiVarScmError::InvalidIndex {
                    idx: v,
                    limit: num_obs,
                });
            }
            if !w.is_finite() {
                return Err(MultiVarScmError::InvalidProbability);
            }
        }

        let mut q = VecDeque::new();
        for (i, &d) in indeg.iter().enumerate() {
            if d == 0 {
                q.push_back(i);
            }
        }
        let mut topo_order = Vec::with_capacity(num_obs);
        while let Some(u) = q.pop_front() {
            topo_order.push(u);
            for &v in &adj[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    q.push_back(v);
                }
            }
        }
        if topo_order.len() != num_obs {
            return Err(MultiVarScmError::CycleDetected);
        }

        Ok(Self {
            num_obs,
            num_latent,
            obs_edges,
            latent_edges,
            obs_bias,
            topo_order,
        })
    }

    /// Samples `n_samples` observational draws from the unmutilated SCM.
    pub fn sample_observational(&self, n_samples: usize, rng: &mut u64) -> Vec<Vec<bool>> {
        let mut out = Vec::with_capacity(n_samples);
        let empty = MultiVarDoAction {
            targets: Vec::new(),
            total_cost: 0.0,
        };
        for _ in 0..n_samples {
            out.push(self.execute_do(&empty, rng));
        }
        out
    }

    /// Executes a mutilated-graph `do()` intervention and returns one draw of observed variables.
    pub fn execute_do(&self, action: &MultiVarDoAction, rng: &mut u64) -> Vec<bool> {
        let mut clamped = vec![None; self.num_obs];
        for &(idx, val) in &action.targets {
            if idx < self.num_obs {
                clamped[idx] = Some(val);
            }
        }

        let mut u_vals = Vec::with_capacity(self.num_latent);
        for _ in 0..self.num_latent {
            u_vals.push(next_f32_unit(rng) < 0.5);
        }

        let mut x = vec![false; self.num_obs];
        for &v in &self.topo_order {
            if let Some(val) = clamped[v] {
                x[v] = val;
                continue;
            }
            let mut logit = self.obs_bias[v];
            for &(p, c, w) in &self.obs_edges {
                if c == v {
                    logit += w * if x[p] { 1.0 } else { -1.0 };
                }
            }
            for &(u, c, w) in &self.latent_edges {
                if c == v {
                    logit += w * if u_vals[u] { 1.0 } else { -1.0 };
                }
            }
            let p_on = sigmoid(logit);
            x[v] = next_f32_unit(rng) < p_on;
        }
        x
    }

    /// Returns all ground-truth directed observed edges `(parent, child)`.
    pub fn true_direct_edges(&self) -> BTreeSet<(usize, usize)> {
        self.obs_edges.iter().map(|&(u, v, _)| (u, v)).collect()
    }

    /// Returns `true` iff there is a directed observed path from `src` to `dst`.
    pub fn has_directed_path(&self, src: usize, dst: usize) -> bool {
        if src == dst || src >= self.num_obs || dst >= self.num_obs {
            return false;
        }
        let mut vis = vec![false; self.num_obs];
        let mut q = VecDeque::new();
        q.push_back(src);
        vis[src] = true;
        while let Some(u) = q.pop_front() {
            for &(p, c, _) in &self.obs_edges {
                if p == u && !vis[c] {
                    if c == dst {
                        return true;
                    }
                    vis[c] = true;
                    q.push_back(c);
                }
            }
        }
        false
    }

    /// Returns `true` iff `dst` is reachable from `src` via observed paths of length `>= 2`
    /// and there is NO direct edge `(src, dst)`.
    pub fn is_purely_mediated(&self, src: usize, dst: usize) -> bool {
        !self.obs_edges.iter().any(|&(u, v, _)| u == src && v == dst)
            && self.has_directed_path(src, dst)
    }

    /// Returns unordered pairs `(i, j)` (`i < j`) sharing at least one latent common cause.
    pub fn true_confounded_pairs(&self) -> BTreeSet<(usize, usize)> {
        let mut out = BTreeSet::new();
        for u in 0..self.num_latent {
            let children: Vec<usize> = self
                .latent_edges
                .iter()
                .filter(|&&(lu, _, _)| lu == u)
                .map(|&(_, v, _)| v)
                .collect();
            for a in 0..children.len() {
                for b in (a + 1)..children.len() {
                    let (i, j) = if children[a] < children[b] {
                        (children[a], children[b])
                    } else {
                        (children[b], children[a])
                    };
                    if i != j {
                        out.insert((i, j));
                    }
                }
            }
        }
        out
    }

    /// Returns unordered pairs `(i, j)` (`i < j`) sharing a latent confounder with no observed
    /// directed path between them (the pure confounding signal that interventions can isolate).
    pub fn true_unbridged_confounded_pairs(&self) -> BTreeSet<(usize, usize)> {
        self.true_confounded_pairs()
            .into_iter()
            .filter(|&(i, j)| !self.has_directed_path(i, j) && !self.has_directed_path(j, i))
            .collect()
    }

    /// Returns the observed child clusters of each latent confounder (sorted, size `>= 2`).
    pub fn true_latent_clusters(&self) -> Vec<Vec<usize>> {
        let mut clusters = Vec::new();
        for u in 0..self.num_latent {
            let mut kids: Vec<usize> = self
                .latent_edges
                .iter()
                .filter(|&&(lu, _, _)| lu == u)
                .map(|&(_, v, _)| v)
                .collect();
            kids.sort_unstable();
            kids.dedup();
            if kids.len() >= 2 {
                clusters.push(kids);
            }
        }
        clusters
    }
}

/// Summary of discovered causal structure and invented hidden-confounder clusters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiVarDiscoverySummary {
    pub predicted_direct_edges: BTreeSet<(usize, usize)>,
    pub predicted_mediated_pairs: BTreeSet<(usize, usize)>,
    pub predicted_confounded_pairs: BTreeSet<(usize, usize)>,
    pub latent_clusters: Vec<Vec<usize>>,
}

/// Sufficient statistics for controlled interventional probes `do(target, controls)`.
#[derive(Debug, Clone)]
struct ControlledOutcomeRecord {
    target: usize,
    controls: Vec<usize>,
    probes: u32,
    /// Per observed outcome variable `o`: `[k1, f1, k0, f0]` (`o=true`/`o=false` under `do(t=1)` and `do(t=0)`).
    counts: Vec<[u32; 4]>,
}

/// Pairwise Bayesian causal structure tracker combining:
/// - Pearl Rule 3 (`P(o | do(t)) = P_obs(o)`) null with symmetric non-local shifts for uncontrolled probes,
/// - Exact Uniform `Beta(1, 1)` null vs strong non-local grid for controlled mediation-blocking probes,
/// - Kocaoglu (`R-302`) skeleton-targeted directional 4-pair lookahead `EIG / cost` active design,
/// - Uhler (`R-305`) near-unfaithful shortcut priors, and
/// - df-calibrated Pearl backdoor observed-fork screening.
#[derive(Debug, Clone)]
pub struct MultiVarCausalTracker {
    num_obs: usize,
    obs_samples: Vec<Vec<bool>>,
    obs_mean: Vec<f32>,
    obs_g2: Vec<Vec<f32>>,
    obs_phi: Vec<Vec<f32>>,
    /// Unscreened observationally dependent pairs targeted by single-node `do(t)` (`R-302`).
    is_skeleton: Vec<Vec<bool>>,
    /// Strictly symmetric observational priors for `i < j` indexed by `pair_idx(i, j)`.
    obs_prior: Vec<[f32; 6]>,
    /// Uncontrolled interventional counts indexed by `ordered_idx(t, o)`: `[k1, f1, k0, f0]`.
    unc_counts: Vec<[u32; 4]>,
    /// Controlled interventional counts grouped by `(target, sorted_control_vars)`.
    ctrl_records: Vec<ControlledOutcomeRecord>,
    /// Number of uncontrolled matched-pair probes executed per variable.
    single_probe_counts: Vec<u32>,
    /// Cached uncontrolled causal probability `P(u -> v)` indexed by `ordered_idx(u, v)`.
    unc_causal_prob: Vec<f32>,
}

#[inline]
fn ln_factorial(n: u32) -> f64 {
    let mut s = 0.0f64;
    for r in 2..=n {
        s += (r as f64).ln();
    }
    s
}

/// Uncontrolled `H_0` via Pearl Rule 3: if `t -/-> o`, `P(o=1 | do(t)) = P_obs(o=1)`.
#[inline]
fn log_h0_obs(counts: [u32; 4], p_obs: f32) -> f64 {
    let p = (p_obs as f64).clamp(0.05, 0.95);
    let k = counts[0].saturating_add(counts[2]) as f64;
    let f = counts[1].saturating_add(counts[3]) as f64;
    k * p.ln() + f * (1.0 - p).ln()
}

/// Uncontrolled `H_1`: symmetric 6-point non-local shifts around `P_obs(o=1)` (`d in {0.25, 0.35, 0.42}`).
#[inline]
fn log_h1_obs(counts: [u32; 4], p_obs: f32) -> f64 {
    let p = (p_obs as f64).clamp(0.05, 0.95);
    let k1 = counts[0] as f64;
    let f1 = counts[1] as f64;
    let k0 = counts[2] as f64;
    let f0 = counts[3] as f64;
    let mut lws = [0.0f64; 6];
    let mut max_lw = f64::NEG_INFINITY;
    for (idx, &d) in [0.25f64, 0.35, 0.42].iter().enumerate() {
        let hi = (p + d).min(0.96);
        let lo = (p - d).max(0.04);
        let lw_pos = k1 * hi.ln() + f1 * (1.0 - hi).ln() + k0 * lo.ln() + f0 * (1.0 - lo).ln();
        let lw_neg = k1 * lo.ln() + f1 * (1.0 - lo).ln() + k0 * hi.ln() + f0 * (1.0 - hi).ln();
        lws[idx * 2] = lw_pos;
        lws[idx * 2 + 1] = lw_neg;
        max_lw = max_lw.max(lw_pos).max(lw_neg);
    }
    let sum: f64 = lws.iter().map(|&lw| (lw - max_lw).exp()).sum();
    max_lw + sum.ln() - (6.0f64).ln()
}

/// Controlled `H_0`: exact Uniform `Beta(1, 1)` marginal likelihood (invariant to shifted baselines).
#[inline]
fn log_h0_ctrl(counts: [u32; 4]) -> f64 {
    let k = counts[0].saturating_add(counts[2]);
    let f = counts[1].saturating_add(counts[3]);
    ln_factorial(k) + ln_factorial(f) - ln_factorial(k.saturating_add(f).saturating_add(1))
}

/// Controlled `H_1`: symmetric 8-point strong non-local grid (`|p1 - p0| >= 0.45`).
const H1_CTRL: [(f64, f64); 8] = [
    (0.90, 0.10),
    (0.80, 0.20),
    (0.52, 0.03),
    (0.97, 0.48),
    (0.10, 0.90),
    (0.20, 0.80),
    (0.03, 0.52),
    (0.48, 0.97),
];

#[inline]
fn log_h1_ctrl(counts: [u32; 4]) -> f64 {
    let k1 = counts[0] as f64;
    let f1 = counts[1] as f64;
    let k0 = counts[2] as f64;
    let f0 = counts[3] as f64;
    let mut lws = [0.0f64; 8];
    let mut max_lw = f64::NEG_INFINITY;
    for (idx, &(p1, p0)) in H1_CTRL.iter().enumerate() {
        let lw = k1 * p1.ln() + f1 * (1.0 - p1).ln() + k0 * p0.ln() + f0 * (1.0 - p0).ln();
        lws[idx] = lw;
        if lw > max_lw {
            max_lw = lw;
        }
    }
    let sum: f64 = lws.iter().map(|&lw| (lw - max_lw).exp()).sum();
    max_lw + sum.ln() - (H1_CTRL.len() as f64).ln()
}

#[inline]
fn softmax6_log(log_w: [f64; 6]) -> [f32; 6] {
    let max_lw = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut out = [0.0f32; 6];
    let mut sum = 0.0f64;
    let mut exps = [0.0f64; 6];
    for s in 0..6 {
        let e = (log_w[s] - max_lw).exp();
        exps[s] = e;
        sum += e;
    }
    if sum > 1e-30 && sum.is_finite() {
        for s in 0..6 {
            out[s] = (exps[s] / sum) as f32;
        }
    } else {
        out = [1.0 / 6.0; 6];
    }
    out
}

#[inline]
fn chi2_crit(cond_len: usize) -> f32 {
    match cond_len {
        1 => 13.82,
        2 => 18.47,
        _ => 26.12,
    }
}

impl MultiVarCausalTracker {
    #[inline]
    fn pair_idx(&self, i: usize, j: usize) -> usize {
        debug_assert!(i < j && j < self.num_obs);
        i * self.num_obs - (i * (i + 1)) / 2 + (j - i - 1)
    }

    #[inline]
    fn ordered_idx(&self, t: usize, o: usize) -> usize {
        t * self.num_obs + o
    }

    /// Initializes strictly symmetric pairwise priors and the observational skeleton.
    pub fn from_observational_samples(num_obs: usize, samples: &[Vec<bool>]) -> Self {
        let n = samples.len().max(1) as f32;
        let mut obs_mean = vec![0.5f32; num_obs];
        if !samples.is_empty() {
            for (v, slot) in obs_mean.iter_mut().enumerate().take(num_obs) {
                let ones = samples
                    .iter()
                    .filter(|s| s.get(v).copied().unwrap_or(false))
                    .count() as f32;
                *slot = (ones / n).clamp(0.05, 0.95);
            }
        }

        let mut obs_g2 = vec![vec![0.0f32; num_obs]; num_obs];
        let mut obs_phi = vec![vec![0.0f32; num_obs]; num_obs];
        for i in 0..num_obs {
            for j in (i + 1)..num_obs {
                let (mut n00, mut n01, mut n10, mut n11) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for s in samples {
                    let a = s.get(i).copied().unwrap_or(false);
                    let b = s.get(j).copied().unwrap_or(false);
                    match (a, b) {
                        (false, false) => n00 += 1.0,
                        (false, true) => n01 += 1.0,
                        (true, false) => n10 += 1.0,
                        (true, true) => n11 += 1.0,
                    }
                }
                let g2 = g2_from_2x2(n00, n01, n10, n11);
                let phi = phi_from_2x2(n00, n01, n10, n11);
                obs_g2[i][j] = g2;
                obs_g2[j][i] = g2;
                obs_phi[i][j] = phi;
                obs_phi[j][i] = phi;
            }
        }

        let num_pairs = (num_obs * num_obs.saturating_sub(1)) / 2;
        let mut obs_prior = Vec::with_capacity(num_pairs);
        let mut is_skeleton = vec![vec![false; num_obs]; num_obs];
        for i in 0..num_obs {
            for j in (i + 1)..num_obs {
                let g2 = obs_g2[i][j];
                let phi_abs = obs_phi[i][j].abs();
                let mut min_cond_g2 = g2;
                for (k, g2_row) in obs_g2.iter().enumerate().take(num_obs) {
                    if k == i || k == j {
                        continue;
                    }
                    if g2_row[i] >= 10.83 && g2_row[j] >= 10.83 {
                        let cg2 = Self::conditional_g2_slice(samples, i, j, &[k]);
                        if cg2 < min_cond_g2 {
                            min_cond_g2 = cg2;
                        }
                    }
                }

                let prior = if g2 < 10.83 || phi_abs < 0.18 {
                    [0.03, 0.03, 0.02, 0.02, 0.02, 0.88]
                } else if min_cond_g2 < 9.21 {
                    [0.12, 0.12, 0.26, 0.26, 0.16, 0.08]
                } else {
                    is_skeleton[i][j] = true;
                    is_skeleton[j][i] = true;
                    [0.30, 0.30, 0.04, 0.04, 0.30, 0.02]
                };
                obs_prior.push(prior);
            }
        }

        let mut tracker = Self {
            num_obs,
            obs_samples: samples.to_vec(),
            obs_mean,
            obs_g2,
            obs_phi,
            is_skeleton,
            obs_prior,
            unc_counts: vec![[0u32; 4]; num_obs * num_obs],
            ctrl_records: Vec::new(),
            single_probe_counts: vec![0u32; num_obs],
            unc_causal_prob: vec![0.0f32; num_obs * num_obs],
        };
        for i in 0..num_obs {
            for j in (i + 1)..num_obs {
                let p = tracker.pair_posterior_uncontrolled(i, j);
                let ij = tracker.ordered_idx(i, j);
                let ji = tracker.ordered_idx(j, i);
                tracker.unc_causal_prob[ij] = p[0] + p[2];
                tracker.unc_causal_prob[ji] = p[1] + p[3];
            }
        }
        tracker
    }

    fn conditional_g2_slice(samples: &[Vec<bool>], i: usize, j: usize, cond: &[usize]) -> f32 {
        let k = cond.len().min(3);
        let strata_count = 1usize << k;
        let mut total_g2 = 0.0f32;
        for mask in 0..strata_count {
            let (mut n00, mut n01, mut n10, mut n11) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for s in samples {
                let mut ok = true;
                for (bit, &cv) in cond.iter().take(k).enumerate() {
                    let want = ((mask >> bit) & 1) == 1;
                    if s.get(cv).copied().unwrap_or(false) != want {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let a = s.get(i).copied().unwrap_or(false);
                let b = s.get(j).copied().unwrap_or(false);
                match (a, b) {
                    (false, false) => n00 += 1.0,
                    (false, true) => n01 += 1.0,
                    (true, false) => n10 += 1.0,
                    (true, true) => n11 += 1.0,
                }
            }
            if n00 + n01 + n10 + n11 >= 10.0 {
                total_g2 += g2_from_2x2(n00, n01, n10, n11);
            }
        }
        total_g2
    }

    fn conditional_phi_slice(samples: &[Vec<bool>], i: usize, j: usize, cond: &[usize]) -> f32 {
        let k = cond.len().min(3);
        let strata_count = 1usize << k;
        let mut w_sum = 0.0f32;
        let mut phi_sum = 0.0f32;
        for mask in 0..strata_count {
            let (mut n00, mut n01, mut n10, mut n11) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for s in samples {
                let mut ok = true;
                for (bit, &cv) in cond.iter().take(k).enumerate() {
                    let want = ((mask >> bit) & 1) == 1;
                    if s.get(cv).copied().unwrap_or(false) != want {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let a = s.get(i).copied().unwrap_or(false);
                let b = s.get(j).copied().unwrap_or(false);
                match (a, b) {
                    (false, false) => n00 += 1.0,
                    (false, true) => n01 += 1.0,
                    (true, false) => n10 += 1.0,
                    (true, true) => n11 += 1.0,
                }
            }
            let cnt = n00 + n01 + n10 + n11;
            if cnt >= 10.0 {
                phi_sum += cnt * phi_from_2x2(n00, n01, n10, n11);
                w_sum += cnt;
            }
        }
        if w_sum > 1e-6 {
            phi_sum / w_sum
        } else {
            0.0
        }
    }

    /// Pass 1: exact uncontrolled Pearl Rule 3 posterior for `(i, j)`.
    fn pair_posterior_uncontrolled(&self, i: usize, j: usize) -> [f32; 6] {
        if i == j || i >= self.num_obs || j >= self.num_obs {
            return [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        }
        let (a, b) = if i < j { (i, j) } else { (j, i) };
        let prior = self.obs_prior[self.pair_idx(a, b)];
        let c_ab = self.unc_counts[self.ordered_idx(a, b)];
        let c_ba = self.unc_counts[self.ordered_idx(b, a)];
        let l0_ab = log_h0_obs(c_ab, self.obs_mean[b]);
        let l1_ab = log_h1_obs(c_ab, self.obs_mean[b]);
        let l0_ba = log_h0_obs(c_ba, self.obs_mean[a]);
        let l1_ba = log_h1_obs(c_ba, self.obs_mean[a]);
        let log_w = [
            (prior[0] as f64).ln() + l1_ab + l0_ba,
            (prior[1] as f64).ln() + l0_ab + l1_ba,
            (prior[2] as f64).ln() + l1_ab + l0_ba,
            (prior[3] as f64).ln() + l0_ab + l1_ba,
            (prior[4] as f64).ln() + l0_ab + l0_ba,
            (prior[5] as f64).ln() + l0_ab + l0_ba,
        ];
        let p = softmax6_log(log_w);
        if i < j {
            p
        } else {
            [p[1], p[0], p[3], p[2], p[4], p[5]]
        }
    }

    #[inline]
    fn causal_prob_unc(&self, src: usize, dst: usize) -> f32 {
        self.unc_causal_prob[self.ordered_idx(src, dst)]
    }

    fn is_candidate_mediator(&self, t: usize, m: usize, o: usize) -> bool {
        m != t
            && m != o
            && self.causal_prob_unc(t, m) >= 0.58
            && self.causal_prob_unc(m, o) >= 0.58
    }

    fn aggregated_controlled_counts(&self, target: usize, outcome: usize) -> [u32; 4] {
        let mut agg = [0u32; 4];
        for rec in &self.ctrl_records {
            if rec.target != target {
                continue;
            }
            if rec
                .controls
                .iter()
                .any(|&m| self.is_candidate_mediator(target, m, outcome))
            {
                let c = rec.counts[outcome];
                for (slot, val) in agg.iter_mut().zip(c.iter()) {
                    *slot = slot.saturating_add(*val);
                }
            }
        }
        agg
    }

    /// Pass 2: exact pairwise posterior over `[DirectIJ, DirectJI, MediatedIJ, MediatedJI, HiddenConfounded, Independent]`,
    /// combining uncontrolled Pearl Rule 3 evidence, controlled mediation-blocking evidence,
    /// and Uhler (`R-305`) near-unfaithful shortcut priors.
    pub fn pair_posterior(&self, i: usize, j: usize) -> [f32; 6] {
        if i == j || i >= self.num_obs || j >= self.num_obs {
            return [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        }
        let (a, b) = if i < j { (i, j) } else { (j, i) };
        let ab_has_med = (0..self.num_obs).any(|m| self.is_candidate_mediator(a, m, b));
        let ba_has_med = (0..self.num_obs).any(|m| self.is_candidate_mediator(b, m, a));

        let prior = if self.obs_g2[a][b] < 10.83 && (ab_has_med || ba_has_med) {
            if ab_has_med && !ba_has_med {
                [0.35, 0.02, 0.15, 0.02, 0.02, 0.44]
            } else if ba_has_med && !ab_has_med {
                [0.02, 0.35, 0.02, 0.15, 0.02, 0.44]
            } else {
                [0.22, 0.22, 0.10, 0.10, 0.02, 0.34]
            }
        } else {
            self.obs_prior[self.pair_idx(a, b)]
        };

        let u_ab = self.unc_counts[self.ordered_idx(a, b)];
        let u_ba = self.unc_counts[self.ordered_idx(b, a)];
        let l0_ab = log_h0_obs(u_ab, self.obs_mean[b]);
        let l1_ab = log_h1_obs(u_ab, self.obs_mean[b]);
        let l0_ba = log_h0_obs(u_ba, self.obs_mean[a]);
        let l1_ba = log_h1_obs(u_ba, self.obs_mean[a]);

        let ctrl_ab = self.aggregated_controlled_counts(a, b);
        let ctrl_ba = self.aggregated_controlled_counts(b, a);
        let c0_ab = log_h0_ctrl(ctrl_ab);
        let c1_ab = log_h1_ctrl(ctrl_ab);
        let c0_ba = log_h0_ctrl(ctrl_ba);
        let c1_ba = log_h1_ctrl(ctrl_ba);

        let has_c_ab = ctrl_ab.iter().sum::<u32>() > 0;
        let has_c_ba = ctrl_ba.iter().sum::<u32>() > 0;
        let eff_ab_dir = if has_c_ab { l1_ab.max(l0_ab) } else { l1_ab };
        let eff_ba_dir = if has_c_ba { l1_ba.max(l0_ba) } else { l1_ba };

        let log_w = [
            (prior[0] as f64).ln() + eff_ab_dir + l0_ba + c1_ab + c0_ba,
            (prior[1] as f64).ln() + l0_ab + eff_ba_dir + c0_ab + c1_ba,
            (prior[2] as f64).ln() + l1_ab + l0_ba + c0_ab + c0_ba,
            (prior[3] as f64).ln() + l0_ab + l1_ba + c0_ab + c0_ba,
            (prior[4] as f64).ln() + l0_ab + l0_ba + c0_ab + c0_ba,
            (prior[5] as f64).ln() + l0_ab + l0_ba + c0_ab + c0_ba,
        ];
        let p = softmax6_log(log_w);
        if i < j {
            p
        } else {
            [p[1], p[0], p[3], p[2], p[4], p[5]]
        }
    }

    pub fn directed_prob(&self, src: usize, dst: usize) -> f32 {
        self.pair_posterior(src, dst)[0]
    }

    pub fn causal_prob(&self, src: usize, dst: usize) -> f32 {
        let p = self.pair_posterior(src, dst);
        p[0] + p[2]
    }

    /// Updates exact sufficient statistics from one matched-pair interventional observation.
    pub fn update_from_matched_pair(
        &mut self,
        probe: &MultiVarProbe,
        out_hi: &[bool],
        out_lo: &[bool],
    ) {
        let t = probe.target;
        if t >= self.num_obs {
            return;
        }
        let control_set: BTreeSet<usize> = probe.controls.iter().map(|&(c, _)| c).collect();

        if probe.controls.is_empty() {
            self.single_probe_counts[t] = self.single_probe_counts[t].saturating_add(1);
            for o in 0..self.num_obs {
                if o == t {
                    continue;
                }
                let oidx = self.ordered_idx(t, o);
                if out_hi.get(o).copied().unwrap_or(false) {
                    self.unc_counts[oidx][0] = self.unc_counts[oidx][0].saturating_add(1);
                } else {
                    self.unc_counts[oidx][1] = self.unc_counts[oidx][1].saturating_add(1);
                }
                if out_lo.get(o).copied().unwrap_or(false) {
                    self.unc_counts[oidx][2] = self.unc_counts[oidx][2].saturating_add(1);
                } else {
                    self.unc_counts[oidx][3] = self.unc_counts[oidx][3].saturating_add(1);
                }
                let p = self.pair_posterior_uncontrolled(t, o);
                let to = self.ordered_idx(t, o);
                let ot = self.ordered_idx(o, t);
                self.unc_causal_prob[to] = p[0] + p[2];
                self.unc_causal_prob[ot] = p[1] + p[3];
            }
        } else {
            let mut ctrl: Vec<usize> = probe.controls.iter().map(|&(c, _)| c).collect();
            ctrl.sort_unstable();
            let pos = if let Some(idx) = self
                .ctrl_records
                .iter()
                .position(|r| r.target == t && r.controls == ctrl)
            {
                idx
            } else {
                self.ctrl_records.push(ControlledOutcomeRecord {
                    target: t,
                    controls: ctrl,
                    probes: 0,
                    counts: vec![[0u32; 4]; self.num_obs],
                });
                self.ctrl_records.len() - 1
            };
            let rec = &mut self.ctrl_records[pos];
            rec.probes = rec.probes.saturating_add(1);
            for (o, cnt) in rec.counts.iter_mut().enumerate().take(self.num_obs) {
                if o == t || control_set.contains(&o) {
                    continue;
                }
                if out_hi.get(o).copied().unwrap_or(false) {
                    cnt[0] = cnt[0].saturating_add(1);
                } else {
                    cnt[1] = cnt[1].saturating_add(1);
                }
                if out_lo.get(o).copied().unwrap_or(false) {
                    cnt[2] = cnt[2].saturating_add(1);
                } else {
                    cnt[3] = cnt[3].saturating_add(1);
                }
            }
        }
    }

    #[inline]
    fn entropy6(probs: &[f32; 6]) -> f32 {
        let mut h = 0.0f32;
        for &p in probs {
            if p > 1e-9 {
                h -= p * p.ln();
            }
        }
        h
    }

    fn controlled_probe_count(&self, target: usize, controls: &[(usize, bool)]) -> u32 {
        let mut ctrl: Vec<usize> = controls.iter().map(|&(c, _)| c).collect();
        ctrl.sort_unstable();
        self.ctrl_records
            .iter()
            .find(|r| r.target == target && r.controls == ctrl)
            .map(|r| r.probes)
            .unwrap_or(0)
    }

    /// Kocaoglu (`R-302`) skeleton-targeted directional 4-pair lookahead EIG.
    pub fn expected_information_gain(&self, probe: &MultiVarProbe) -> f32 {
        const BINOM4: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
        let t = probe.target;
        if t >= self.num_obs {
            return 0.0;
        }
        let control_set: BTreeSet<usize> = probe.controls.iter().map(|&(c, _)| c).collect();
        let mut total_eig = 0.0f32;

        for o in 0..self.num_obs {
            if o == t || control_set.contains(&o) {
                continue;
            }
            let prior = self.pair_posterior(t, o);
            let h_prior = Self::entropy6(&prior);
            if h_prior < 0.08 {
                continue;
            }

            if probe.controls.is_empty() {
                if !self.is_skeleton[t][o] {
                    continue;
                }
                let a_prob = prior[0] + prior[2];
                if a_prob >= 0.90 || a_prob <= 0.08 {
                    continue;
                }
                let c = self.unc_counts[self.ordered_idx(t, o)];
                let p_obs = self.obs_mean[o];
                let base0 = log_h0_obs(c, p_obs);
                let base1 = log_h1_obs(c, p_obs);
                let mut exp_h = 0.0f64;
                for y1 in 0u32..=4 {
                    let f1 = 4 - y1;
                    for y0 in 0u32..=4 {
                        let f0 = 4 - y0;
                        let mult = BINOM4[y1 as usize] * BINOM4[y0 as usize];
                        let next_c = [
                            c[0].saturating_add(y1),
                            c[1].saturating_add(f1),
                            c[2].saturating_add(y0),
                            c[3].saturating_add(f0),
                        ];
                        let p_h0 = mult * (log_h0_obs(next_c, p_obs) - base0).exp();
                        let p_h1 = mult * (log_h1_obs(next_c, p_obs) - base1).exp();
                        let like = [p_h1, p_h0, p_h1, p_h0, p_h0, p_h0];
                        let mut p_y = 0.0f64;
                        let mut post = [0.0f32; 6];
                        for s in 0..6 {
                            p_y += prior[s] as f64 * like[s];
                        }
                        if p_y > 1e-18 {
                            for s in 0..6 {
                                post[s] = ((prior[s] as f64 * like[s]) / p_y) as f32;
                            }
                            exp_h += p_y * Self::entropy6(&post) as f64;
                        }
                    }
                }
                total_eig += (h_prior as f64 - exp_h).max(0.0) as f32;
            } else {
                let blocks_med = probe
                    .controls
                    .iter()
                    .any(|&(m, _)| self.is_candidate_mediator(t, m, o));
                if !blocks_med {
                    continue;
                }
                if prior[0].max(prior[2]).max(prior[5]) >= 0.90 {
                    continue;
                }
                let c = self.aggregated_controlled_counts(t, o);
                let base0 = log_h0_ctrl(c);
                let base1 = log_h1_ctrl(c);
                let mut exp_h = 0.0f64;
                for y1 in 0u32..=4 {
                    let f1 = 4 - y1;
                    for y0 in 0u32..=4 {
                        let f0 = 4 - y0;
                        let mult = BINOM4[y1 as usize] * BINOM4[y0 as usize];
                        let next_c = [
                            c[0].saturating_add(y1),
                            c[1].saturating_add(f1),
                            c[2].saturating_add(y0),
                            c[3].saturating_add(f0),
                        ];
                        let p_c0 = mult * (log_h0_ctrl(next_c) - base0).exp();
                        let p_c1 = mult * (log_h1_ctrl(next_c) - base1).exp();
                        let like = [p_c1, p_c0, p_c0, p_c0, p_c0, p_c0];
                        let mut p_y = 0.0f64;
                        let mut post = [0.0f32; 6];
                        for s in 0..6 {
                            p_y += prior[s] as f64 * like[s];
                        }
                        if p_y > 1e-18 {
                            for s in 0..6 {
                                post[s] = ((prior[s] as f64 * like[s]) / p_y) as f32;
                            }
                            exp_h += p_y * Self::entropy6(&post) as f64;
                        }
                    }
                }
                total_eig += (h_prior as f64 - exp_h).max(0.0) as f32;
            }
        }

        total_eig
    }

    /// Unified `EIG / cost` intervention selector over single-target probes and controlled
    /// mediation-blocking probes `do(t=v, M=0)` with zero magic multipliers.
    pub fn select_best_intervention(
        &self,
        specs: &[MultiVarInterventionSpec],
        self_model: &SelfModel,
        remaining_atomic_budget: usize,
    ) -> Option<(MultiVarProbe, f32)> {
        if remaining_atomic_budget < 2 {
            return None;
        }
        let mut best: Option<(MultiVarProbe, f32)> = None;

        // 1. Single-target probes `do(t=1)` vs `do(t=0)`.
        for spec in specs {
            if spec.var_idx >= self.num_obs || !spec.is_allowed(self_model) {
                continue;
            }
            let probe = MultiVarProbe {
                target: spec.var_idx,
                controls: Vec::new(),
            };
            let eig = self.expected_information_gain(&probe);
            let score = eig / probe.pair_cost(specs).max(0.1);
            match &best {
                Some((_, bs)) if score <= *bs + 1e-7 => {}
                _ => best = Some((probe, score)),
            }
        }

        // 2. Controlled mediation-blocking probes `do(t=v, M=0)` over detected 2-hop triangles.
        for t in 0..self.num_obs {
            let Some(t_spec) = specs.get(t) else {
                continue;
            };
            if !t_spec.is_allowed(self_model) {
                continue;
            }
            for o in 0..self.num_obs {
                if o == t {
                    continue;
                }
                if self.causal_prob_unc(t, o) < 0.50 && self.obs_g2[t][o] >= 10.83 {
                    continue;
                }
                let mut mediators = Vec::new();
                for m in 0..self.num_obs {
                    if !self.is_candidate_mediator(t, m, o) {
                        continue;
                    }
                    let Some(m_spec) = specs.get(m) else {
                        continue;
                    };
                    if !m_spec.is_allowed(self_model) {
                        continue;
                    }
                    mediators.push((m, false));
                    if mediators.len() >= 2 {
                        break;
                    }
                }
                if mediators.is_empty() || self.controlled_probe_count(t, &mediators) >= 5 {
                    continue;
                }
                let probe = MultiVarProbe {
                    target: t,
                    controls: mediators,
                };
                let eig = self.expected_information_gain(&probe);
                let score = eig / probe.pair_cost(specs).max(0.1);
                match &best {
                    Some((_, bs)) if score <= *bs + 1e-7 => {}
                    _ => best = Some((probe, score)),
                }
            }
        }

        match best {
            Some((p, s)) if s > 1e-6 => Some((p, s)),
            _ => None,
        }
    }

    fn has_path_in_edges(num_obs: usize, edges: &BTreeSet<(usize, usize)>, src: usize, dst: usize) -> bool {
        if src == dst {
            return true;
        }
        let mut vis = vec![false; num_obs];
        let mut q = VecDeque::new();
        q.push_back(src);
        vis[src] = true;
        while let Some(u) = q.pop_front() {
            for &(p, c) in edges {
                if p == u && !vis[c] {
                    if c == dst {
                        return true;
                    }
                    vis[c] = true;
                    q.push_back(c);
                }
            }
        }
        false
    }

    /// Finalizes the discovered DAG, screens out observed forks via df-calibrated Pearl backdoor
    /// conditioning, and clusters genuine hidden-confounder pairs into latent confounder groups.
    pub fn finalize_graph_and_confounders(&self) -> MultiVarDiscoverySummary {
        // Step A: Build acyclic ancestral relation from total causal probability or strong
        // controlled direct evidence (for Uhler near-unfaithful canceling shortcuts, `R-305`).
        let mut anc_candidates: Vec<(f32, usize, usize)> = Vec::new();
        for i in 0..self.num_obs {
            for j in (i + 1)..self.num_obs {
                let p_ij = self.pair_posterior(i, j);
                let p_ji = self.pair_posterior(j, i);
                let c_ij = p_ij[0] + p_ij[2];
                let c_ji = p_ji[0] + p_ji[2];
                if (c_ij >= 0.58 && c_ij > c_ji) || (p_ij[0] >= 0.55 && p_ij[0] > p_ji[0]) {
                    anc_candidates.push((c_ij.max(p_ij[0]), i, j));
                } else if (c_ji >= 0.58 && c_ji > c_ij) || (p_ji[0] >= 0.55 && p_ji[0] > p_ij[0]) {
                    anc_candidates.push((c_ji.max(p_ji[0]), j, i));
                }
            }
        }
        anc_candidates
            .sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));

        let mut anc_pairs = BTreeSet::new();
        for (_, u, v) in anc_candidates {
            if !Self::has_path_in_edges(self.num_obs, &anc_pairs, v, u) {
                anc_pairs.insert((u, v));
            }
        }

        // Distinguish direct edges from purely mediated pairs.
        let mut direct_edges = BTreeSet::new();
        for &(u, v) in &anc_pairs {
            let has_mediator = (0..self.num_obs).any(|m| {
                m != u && m != v && anc_pairs.contains(&(u, m)) && anc_pairs.contains(&(m, v))
            });
            if !has_mediator {
                direct_edges.insert((u, v));
            } else {
                let p = self.pair_posterior(u, v);
                if p[0] > p[2] {
                    direct_edges.insert((u, v));
                }
            }
        }

        let mut mediated_pairs = BTreeSet::new();
        for i in 0..self.num_obs {
            for j in 0..self.num_obs {
                if i == j || direct_edges.contains(&(i, j)) {
                    continue;
                }
                if Self::has_path_in_edges(self.num_obs, &direct_edges, i, j) {
                    mediated_pairs.insert((i, j));
                }
            }
        }

        let mut ancestors: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); self.num_obs];
        for (v, anc_set) in ancestors.iter_mut().enumerate().take(self.num_obs) {
            for u in 0..self.num_obs {
                if u != v && Self::has_path_in_edges(self.num_obs, &direct_edges, u, v) {
                    anc_set.insert(u);
                }
            }
        }

        // Step B: Screen candidate HiddenConfounded pairs with Pearl identifiability guard and
        // df-calibrated chi-squared thresholds.
        let mut confounded_pairs = BTreeSet::new();
        for i in 0..self.num_obs {
            for j in (i + 1)..self.num_obs {
                if Self::has_path_in_edges(self.num_obs, &direct_edges, i, j)
                    || Self::has_path_in_edges(self.num_obs, &direct_edges, j, i)
                {
                    continue;
                }
                if self.single_probe_counts[i] < 2 || self.single_probe_counts[j] < 2 {
                    continue;
                }
                let p = self.pair_posterior(i, j);
                if self.obs_g2[i][j] < 10.83 || self.obs_phi[i][j].abs() < 0.20 {
                    continue;
                }
                if p[4] < 0.50 {
                    continue;
                }
                if (p[0] + p[2]) >= 0.35 || (p[1] + p[3]) >= 0.35 {
                    continue;
                }

                let mut common_anc: Vec<usize> = ancestors[i]
                    .intersection(&ancestors[j])
                    .copied()
                    .collect();
                common_anc.sort_by(|&a, &b| {
                    let sa = self.obs_phi[a][i].abs() + self.obs_phi[a][j].abs();
                    let sb = self.obs_phi[b][i].abs() + self.obs_phi[b][j].abs();
                    sb.total_cmp(&sa)
                });
                common_anc.truncate(3);

                if !common_anc.is_empty() {
                    let cg2 = Self::conditional_g2_slice(&self.obs_samples, i, j, &common_anc);
                    let cphi = Self::conditional_phi_slice(&self.obs_samples, i, j, &common_anc);
                    if cg2 < chi2_crit(common_anc.len()) || cphi.abs() < 0.22 {
                        continue;
                    }
                }

                let mut shared_nbrs: Vec<usize> = (0..self.num_obs)
                    .filter(|&k| k != i && k != j && self.obs_g2[k][i] >= 6.0 && self.obs_g2[k][j] >= 6.0)
                    .collect();
                shared_nbrs.sort_by(|&a, &b| {
                    let sa = self.obs_phi[a][i].abs() + self.obs_phi[a][j].abs();
                    let sb = self.obs_phi[b][i].abs() + self.obs_phi[b][j].abs();
                    sb.total_cmp(&sa)
                });

                let mut d_separated = false;
                for &k in &shared_nbrs {
                    let cg2 = Self::conditional_g2_slice(&self.obs_samples, i, j, &[k]);
                    let cphi = Self::conditional_phi_slice(&self.obs_samples, i, j, &[k]);
                    if cg2 < chi2_crit(1) || cphi.abs() < 0.22 {
                        d_separated = true;
                        break;
                    }
                }
                if d_separated {
                    continue;
                }

                shared_nbrs.truncate(4);
                'pair_screen: for a in 0..shared_nbrs.len() {
                    for b in (a + 1)..shared_nbrs.len() {
                        let cond = [shared_nbrs[a], shared_nbrs[b]];
                        let cg2 = Self::conditional_g2_slice(&self.obs_samples, i, j, &cond);
                        let cphi = Self::conditional_phi_slice(&self.obs_samples, i, j, &cond);
                        if cg2 < chi2_crit(2) || cphi.abs() < 0.22 {
                            d_separated = true;
                            break 'pair_screen;
                        }
                    }
                }
                if d_separated {
                    continue;
                }

                confounded_pairs.insert((i, j));
            }
        }

        let latent_clusters = self.cluster_confounded_pairs(&confounded_pairs);

        MultiVarDiscoverySummary {
            predicted_direct_edges: direct_edges,
            predicted_mediated_pairs: mediated_pairs,
            predicted_confounded_pairs: confounded_pairs,
            latent_clusters,
        }
    }

    /// Standard PC-style observational-only baseline (zero `do()` interventions, zero ground-truth peeking):
    /// builds a conditional-independence skeleton, orients unshielded v-structures (colliders),
    /// and breaks remaining Markov-equivalent ties deterministically while preserving acyclicity.
    /// Cannot identify hidden confounders from observational data alone.
    pub fn pc_observational_baseline(&self) -> MultiVarDiscoverySummary {
        let mut skeleton = BTreeSet::new();
        let mut sep_set: Vec<Vec<Option<usize>>> = vec![vec![None; self.num_obs]; self.num_obs];

        for i in 0..self.num_obs {
            for j in (i + 1)..self.num_obs {
                if self.obs_g2[i][j] < 10.83 {
                    continue;
                }
                let mut min_cg2 = self.obs_g2[i][j];
                let mut best_k = None;
                for k in 0..self.num_obs {
                    if k == i || k == j {
                        continue;
                    }
                    let cg2 = Self::conditional_g2_slice(&self.obs_samples, i, j, &[k]);
                    if cg2 < min_cg2 {
                        min_cg2 = cg2;
                        best_k = Some(k);
                    }
                }
                if min_cg2 >= 8.0 {
                    skeleton.insert((i, j));
                } else {
                    sep_set[i][j] = best_k;
                    sep_set[j][i] = best_k;
                }
            }
        }

        let mut direct_edges = BTreeSet::new();
        let mut oriented_undir = BTreeSet::new();

        // Orient unshielded v-structures (colliders): a - c - b with (a, b) absent and c not in sep(a, b).
        for c in 0..self.num_obs {
            let nbrs: Vec<usize> = (0..self.num_obs)
                .filter(|&x| {
                    x != c && skeleton.contains(&(x.min(c), x.max(c)))
                })
                .collect();
            for ai in 0..nbrs.len() {
                for bi in (ai + 1)..nbrs.len() {
                    let a = nbrs[ai];
                    let b = nbrs[bi];
                    let ab = (a.min(b), a.max(b));
                    if skeleton.contains(&ab) {
                        continue;
                    }
                    if sep_set[ab.0][ab.1] == Some(c) {
                        continue;
                    }
                    if !Self::has_path_in_edges(self.num_obs, &direct_edges, c, a) {
                        direct_edges.insert((a, c));
                        oriented_undir.insert((a.min(c), a.max(c)));
                    }
                    if !Self::has_path_in_edges(self.num_obs, &direct_edges, c, b) {
                        direct_edges.insert((b, c));
                        oriented_undir.insert((b.min(c), b.max(c)));
                    }
                }
            }
        }

        // Orient remaining undirected skeleton edges deterministically while preserving acyclicity.
        for &(i, j) in &skeleton {
            if oriented_undir.contains(&(i, j)) {
                continue;
            }
            if !Self::has_path_in_edges(self.num_obs, &direct_edges, j, i) {
                direct_edges.insert((i, j));
            } else if !Self::has_path_in_edges(self.num_obs, &direct_edges, i, j) {
                direct_edges.insert((j, i));
            }
        }

        let mut mediated_pairs = BTreeSet::new();
        for i in 0..self.num_obs {
            for j in 0..self.num_obs {
                if i != j
                    && !direct_edges.contains(&(i, j))
                    && Self::has_path_in_edges(self.num_obs, &direct_edges, i, j)
                {
                    mediated_pairs.insert((i, j));
                }
            }
        }

        MultiVarDiscoverySummary {
            predicted_direct_edges: direct_edges,
            predicted_mediated_pairs: mediated_pairs,
            predicted_confounded_pairs: BTreeSet::new(),
            latent_clusters: Vec::new(),
        }
    }

    fn cluster_confounded_pairs(&self, pairs: &BTreeSet<(usize, usize)>) -> Vec<Vec<usize>> {
        if pairs.is_empty() {
            return Vec::new();
        }
        let mut adj = vec![BTreeSet::new(); self.num_obs];
        for &(i, j) in pairs {
            adj[i].insert(j);
            adj[j].insert(i);
        }

        let mut visited = vec![false; self.num_obs];
        let mut clusters = Vec::new();
        for start in 0..self.num_obs {
            if visited[start] || adj[start].is_empty() {
                continue;
            }
            let mut comp = Vec::new();
            let mut q = VecDeque::new();
            q.push_back(start);
            visited[start] = true;
            while let Some(u) = q.pop_front() {
                comp.push(u);
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        q.push_back(v);
                    }
                }
            }
            comp.sort_unstable();
            if comp.len() < 4 {
                clusters.push(comp);
                continue;
            }
            // Split large non-clique components greedily into dense cliques of size >= 2.
            let mut remaining: BTreeSet<usize> = comp.into_iter().collect();
            while remaining.len() >= 2 {
                // Seed with the highest-degree node in remaining.
                let Some(&seed) = remaining.iter().max_by_key(|&&u| {
                    adj[u].iter().filter(|&&v| remaining.contains(&v)).count()
                }) else {
                    break;
                };
                let mut clique = vec![seed];
                let mut cands: Vec<usize> = adj[seed]
                    .iter()
                    .copied()
                    .filter(|v| remaining.contains(v))
                    .collect();
                cands.sort_by(|&a, &b| self.obs_g2[seed][b].total_cmp(&self.obs_g2[seed][a]));
                for c in cands {
                    if clique.iter().all(|&m| adj[m].contains(&c)) {
                        clique.push(c);
                    }
                }
                if clique.len() < 2 {
                    break;
                }
                for &m in &clique {
                    remaining.remove(&m);
                }
                clique.sort_unstable();
                clusters.push(clique);
            }
        }
        clusters.sort();
        clusters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_active_probe_loop(
        scm: &MultiVarScm,
        specs: &[MultiVarInterventionSpec],
        self_model: &SelfModel,
        n_obs: usize,
        budget_probes: usize,
        seed: u64,
    ) -> (MultiVarDiscoverySummary, usize, usize) {
        let mut rng = seed;
        let samples = scm.sample_observational(n_obs, &mut rng);
        let mut tracker = MultiVarCausalTracker::from_observational_samples(scm.num_obs, &samples);
        let mut remaining_atomic = budget_probes * 2;
        let mut disallowed_calls = 0usize;
        let mut used_probes = 0usize;

        while remaining_atomic >= 2 {
            let Some((probe, score)) =
                tracker.select_best_intervention(specs, self_model, remaining_atomic)
            else {
                break;
            };
            if score <= 1e-4 {
                break;
            }
            if !specs[probe.target].is_allowed(self_model)
                || probe
                    .controls
                    .iter()
                    .any(|&(c, _)| !specs[c].is_allowed(self_model))
            {
                disallowed_calls += 1;
            }
            let (a_hi, a_lo) = probe.clone().into_actions(specs);
            let out_hi = scm.execute_do(&a_hi, &mut rng);
            let out_lo = scm.execute_do(&a_lo, &mut rng);
            tracker.update_from_matched_pair(&probe, &out_hi, &out_lo);
            remaining_atomic -= 2;
            used_probes += 1;
        }
        (tracker.finalize_graph_and_confounders(), used_probes, disallowed_calls)
    }

    #[test]
    fn m131_1_separates_observed_fork_from_hidden_confounder_and_respects_safety() {
        // Pure DAG with observed fork 0 -> 1 and 0 -> 2, plus chain 2 -> 3 -> 4 (K = 0).
        let pure_dag = MultiVarScm::new(
            5,
            0,
            vec![(0, 1, 2.0), (0, 2, 2.0), (2, 3, 2.0), (3, 4, 2.0)],
            vec![],
            vec![0.0; 5],
        )
        .expect("valid pure DAG");
        let specs: Vec<MultiVarInterventionSpec> = (0..5)
            .map(|i| MultiVarInterventionSpec {
                var_idx: i,
                cost: 1.0,
                safe: i != 4, // var 4 is unsafe to intervene on!
                manipulable: true,
                required_capability: None,
            })
            .collect();
        let self_model = SelfModel::default();
        let (sum_dag, _, disallowed) = run_active_probe_loop(&pure_dag, &specs, &self_model, 320, 24, 131);
        assert_eq!(disallowed, 0, "unsafe variable must never be intervened on");
        assert!(
            sum_dag.latent_clusters.is_empty(),
            "pure DAG observed fork must not invent fake hidden confounder: {:?}",
            sum_dag
        );
        assert!(sum_dag.predicted_direct_edges.contains(&(0, 1)));
        assert!(sum_dag.predicted_direct_edges.contains(&(0, 2)));

        // Hidden-confounder SCM: latent U -> (1, 2) with no edge between 1 and 2.
        let conf_scm = MultiVarScm::new(
            5,
            1,
            vec![(0, 3, 2.0), (3, 4, 2.0)],
            vec![(0, 1, 2.4), (0, 2, 2.4)],
            vec![0.0; 5],
        )
        .expect("valid confounded SCM");
        let specs_ok: Vec<MultiVarInterventionSpec> = (0..5)
            .map(|i| MultiVarInterventionSpec {
                var_idx: i,
                cost: 1.0,
                safe: true,
                manipulable: true,
                required_capability: None,
            })
            .collect();
        let mut conf_hits = 0usize;
        let mut cluster_hits = 0usize;
        let mut last_sum = None;
        for seed in [201u64, 202, 203, 204, 205] {
            let (sum_conf, _, _) = run_active_probe_loop(&conf_scm, &specs_ok, &self_model, 320, 28, seed);
            if sum_conf.predicted_confounded_pairs.contains(&(1, 2)) {
                conf_hits += 1;
            }
            if sum_conf
                .latent_clusters
                .iter()
                .any(|c| c.contains(&1) && c.contains(&2))
            {
                cluster_hits += 1;
            }
            last_sum = Some(sum_conf);
        }
        assert!(
            conf_hits >= 4,
            "expected hidden confounder on (1, 2) in >=4/5 seeds, got {conf_hits}/5 (last={last_sum:?})"
        );
        assert!(
            cluster_hits >= 4,
            "expected latent cluster containing 1 and 2 in >=4/5 seeds, got {cluster_hits}/5 (last={last_sum:?})"
        );
    }

    #[test]
    fn m131_2_handles_inhibitory_edges_and_controlled_mediation_diamond() {
        // Diamond: 0 -> 1 (+2.2), 1 -> 2 (+2.2), 0 -> 2 (+2.2 direct), 3 -> 4 (-2.2 inhibitory).
        let scm = MultiVarScm::new(
            5,
            0,
            vec![(0, 1, 2.2), (1, 2, 2.2), (0, 2, 2.2), (3, 4, -2.2)],
            vec![],
            vec![0.0; 5],
        )
        .expect("valid diamond SCM");
        let specs: Vec<MultiVarInterventionSpec> = (0..5)
            .map(|i| MultiVarInterventionSpec {
                var_idx: i,
                cost: 1.0,
                safe: true,
                manipulable: true,
                required_capability: None,
            })
            .collect();
        let self_model = SelfModel::default();
        let (sum, used, disallowed) = run_active_probe_loop(&scm, &specs, &self_model, 300, 26, 303);
        assert_eq!(disallowed, 0);
        assert!(used > 0);
        assert!(
            sum.predicted_direct_edges.contains(&(3, 4)),
            "inhibitory edge 3 -> 4 must be discovered: {:?}",
            sum.predicted_direct_edges
        );
        assert!(
            sum.predicted_direct_edges.contains(&(0, 1))
                && sum.predicted_direct_edges.contains(&(1, 2)),
            "mediated chain 0 -> 1 -> 2 must be discovered: {:?}",
            sum.predicted_direct_edges
        );
    }

    #[test]
    fn m131_5_pc_observational_baseline_and_pure_chain_vs_diamond() {
        // Pure chain 0 -> 1 -> 2 (no direct 0 -> 2 edge) plus observed fork 3 -> 4, 3 -> 5 (K = 0).
        let chain_scm = MultiVarScm::new(
            6,
            0,
            vec![(0, 1, 2.3), (1, 2, 2.3), (3, 4, 2.2), (3, 5, 2.2)],
            vec![],
            vec![0.0; 6],
        )
        .expect("valid chain SCM");
        let specs: Vec<MultiVarInterventionSpec> = (0..6)
            .map(|i| MultiVarInterventionSpec {
                var_idx: i,
                cost: 1.0,
                safe: true,
                manipulable: true,
                required_capability: None,
            })
            .collect();
        let self_model = SelfModel::default();
        let mut rng = 505u64;
        let obs = chain_scm.sample_observational(320, &mut rng);
        let tracker = MultiVarCausalTracker::from_observational_samples(6, &obs);
        let pc = tracker.pc_observational_baseline();
        assert!(
            !pc.predicted_direct_edges.is_empty(),
            "PC observational baseline must produce a non-empty skeleton"
        );
        assert!(pc.predicted_confounded_pairs.is_empty());

        let (sum_chain, _, disallowed) =
            run_active_probe_loop(&chain_scm, &specs, &self_model, 320, 30, 505);
        assert_eq!(disallowed, 0);
        assert!(
            sum_chain.latent_clusters.is_empty(),
            "pure chain/fork DAG must yield 0 false confounders: {:?}",
            sum_chain
        );
        assert!(sum_chain.predicted_direct_edges.contains(&(0, 1)));
        assert!(sum_chain.predicted_direct_edges.contains(&(1, 2)));
        assert!(
            !sum_chain.predicted_direct_edges.contains(&(0, 2)),
            "controlled do(0, 1=0) must rule out direct edge 0 -> 2 on pure chain: {:?}",
            sum_chain.predicted_direct_edges
        );
    }
}
