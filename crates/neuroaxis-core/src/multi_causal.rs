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

/// Pairwise Bayesian causal structure tracker with matched-pair interventional likelihoods,
/// `EIG / cost` active design, and Pearl backdoor observed-fork screening.
#[derive(Debug, Clone)]
pub struct MultiVarCausalTracker {
    num_obs: usize,
    obs_samples: Vec<Vec<bool>>,
    obs_mean: Vec<f32>,
    obs_g2: Vec<Vec<f32>>,
    obs_phi: Vec<Vec<f32>>,
    /// Pairwise posterior over `PairCausalState` for `i < j` indexed as `pair_idx(i, j)`.
    pair_post: Vec<[f32; 6]>,
    /// Posterior probability that an active causal effect `t -> o` is excitatory (`+1`) vs inhibitory (`-1`).
    sign_pos_prob: Vec<f32>,
    /// Counts how many single-target probes were executed on each target variable.
    single_probe_counts: Vec<u32>,
    /// Counts how many controlled probes were executed for `(target, mediator)`.
    controlled_probe_counts: Vec<(usize, Vec<usize>, u32)>,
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

    /// Initializes strictly symmetric pairwise posteriors from observational samples.
    pub fn from_observational_samples(num_obs: usize, samples: &[Vec<bool>]) -> Self {
        let n = samples.len().max(1) as f32;
        let mut obs_mean = vec![0.5f32; num_obs];
        if !samples.is_empty() {
            for (v, mean_slot) in obs_mean.iter_mut().enumerate().take(num_obs) {
                let ones = samples
                    .iter()
                    .filter(|s| s.get(v).copied().unwrap_or(false))
                    .count() as f32;
                *mean_slot = (ones / n).clamp(0.05, 0.95);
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
        let mut pair_post = Vec::with_capacity(num_pairs);
        for i in 0..num_obs {
            for j in (i + 1)..num_obs {
                let g2 = obs_g2[i][j];
                let phi_abs = obs_phi[i][j].abs();
                let mut min_cond_g2 = g2;
                for k in 0..num_obs {
                    if k == i || k == j {
                        continue;
                    }
                    let cg2 = Self::conditional_g2_slice(samples, i, j, &[k]);
                    if cg2 < min_cond_g2 {
                        min_cond_g2 = cg2;
                    }
                }

                // Strictly symmetric priors: zero index-order bias.
                let prior = if g2 < 3.84 && phi_abs < 0.09 {
                    // Weak or canceling marginal dependence: keep non-zero mass for R-305 discovery.
                    [0.04, 0.04, 0.03, 0.03, 0.04, 0.82]
                } else if min_cond_g2 < 4.5 && g2 >= 8.0 {
                    // Screened by a third variable k: likely mediated or observed-fork.
                    [0.14, 0.14, 0.25, 0.25, 0.14, 0.08]
                } else {
                    // Unscreened dependence: balanced prior between Direct and HiddenConfounded.
                    [0.24, 0.24, 0.06, 0.06, 0.38, 0.02]
                };
                pair_post.push(prior);
            }
        }

        let sign_pos_prob = vec![0.5f32; num_obs * num_obs];

        Self {
            num_obs,
            obs_samples: samples.to_vec(),
            obs_mean,
            obs_g2,
            obs_phi,
            pair_post,
            sign_pos_prob,
            single_probe_counts: vec![0; num_obs],
            controlled_probe_counts: Vec::new(),
        }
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

    /// Returns the posterior probability vector `[DirectIJ, DirectJI, MediatedIJ, MediatedJI, HiddenConfounded, Independent]`.
    pub fn pair_posterior(&self, i: usize, j: usize) -> [f32; 6] {
        if i == j || i >= self.num_obs || j >= self.num_obs {
            return [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        }
        let (a, b) = if i < j { (i, j) } else { (j, i) };
        let p = self.pair_post[self.pair_idx(a, b)];
        if i < j {
            p
        } else {
            [p[1], p[0], p[3], p[2], p[4], p[5]]
        }
    }

    /// Observational-only baseline probability of causal effect from `src` to `dst`.
    pub fn directed_prob(&self, src: usize, dst: usize) -> f32 {
        let p = self.pair_posterior(src, dst);
        p[0]
    }

    pub fn causal_prob(&self, src: usize, dst: usize) -> f32 {
        let p = self.pair_posterior(src, dst);
        p[0] + p[2]
    }

    fn base_rate_under_controls(&self, outcome_var: usize, controls: &[(usize, bool)]) -> f32 {
        if controls.is_empty() {
            return self.obs_mean[outcome_var].clamp(0.12, 0.88);
        }
        let mut matched = 0usize;
        let mut ones = 0usize;
        for s in &self.obs_samples {
            if controls
                .iter()
                .all(|&(c, want)| s.get(c).copied().unwrap_or(false) == want)
            {
                matched += 1;
                if s.get(outcome_var).copied().unwrap_or(false) {
                    ones += 1;
                }
            }
        }
        if matched >= 8 {
            (ones as f32 / matched as f32).clamp(0.12, 0.88)
        } else {
            self.obs_mean[outcome_var].clamp(0.12, 0.88)
        }
    }

    /// Likelihood of matched-pair outcome `(y_hi, y_lo)` under `(delta, sign_pos_prob, base_p)`.
    #[inline]
    fn matched_pair_likelihood(
        y_hi: bool,
        y_lo: bool,
        base_p: f32,
        delta: f32,
        w_pos: f32,
    ) -> f32 {
        if delta <= 1e-6 {
            let p_hi = if y_hi { base_p } else { 1.0 - base_p };
            let p_lo = if y_lo { base_p } else { 1.0 - base_p };
            return (p_hi * p_lo).max(1e-6);
        }
        let p_up = (base_p + delta).clamp(0.04, 0.96);
        let p_dn = (base_p - delta).clamp(0.04, 0.96);

        // Excitatory (+1): do(t=1) raises P(o=1) to p_up, do(t=0) lowers to p_dn.
        let l_pos = (if y_hi { p_up } else { 1.0 - p_up })
            * (if y_lo { p_dn } else { 1.0 - p_dn });
        // Inhibitory (-1): do(t=1) lowers P(o=1) to p_dn, do(t=0) raises to p_up.
        let l_neg = (if y_hi { p_dn } else { 1.0 - p_dn })
            * (if y_lo { p_up } else { 1.0 - p_up });

        (w_pos * l_pos + (1.0 - w_pos) * l_neg).max(1e-6)
    }

    /// Returns per-state effect deltas `[Direct_to, Direct_from, Med_to, Med_from, Conf, Indep]`
    /// for probing `target` (optionally holding `controls` fixed) and observing `other`.
    fn state_deltas_for_probe(
        &self,
        target: usize,
        other: usize,
        controls: &[(usize, bool)],
    ) -> [f32; 6] {
        let is_controlled = !controls.is_empty();
        let d_direct = 0.34f32;
        let d_mediated = if is_controlled { 0.0f32 } else { 0.18f32 };
        if target < other {
            [d_direct, 0.0, d_mediated, 0.0, 0.0, 0.0]
        } else {
            [0.0, d_direct, 0.0, d_mediated, 0.0, 0.0]
        }
    }

    /// Updates pairwise posteriors and sign mixture weights from one matched-pair probe observation.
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
        if probe.controls.is_empty() {
            self.single_probe_counts[t] = self.single_probe_counts[t].saturating_add(1);
        } else {
            let mut ctrl: Vec<usize> = probe.controls.iter().map(|&(c, _)| c).collect();
            ctrl.sort_unstable();
            if let Some(entry) = self
                .controlled_probe_counts
                .iter_mut()
                .find(|(et, ec, _)| *et == t && *ec == ctrl)
            {
                entry.2 = entry.2.saturating_add(1);
            } else {
                self.controlled_probe_counts.push((t, ctrl, 1));
            }
        }

        let control_set: BTreeSet<usize> = probe.controls.iter().map(|&(c, _)| c).collect();

        for o in 0..self.num_obs {
            if o == t || control_set.contains(&o) {
                continue;
            }
            let y_hi = out_hi.get(o).copied().unwrap_or(false);
            let y_lo = out_lo.get(o).copied().unwrap_or(false);
            let base_p = self.base_rate_under_controls(o, &probe.controls);
            let oidx = self.ordered_idx(t, o);
            let w_pos = self.sign_pos_prob[oidx];
            let deltas = self.state_deltas_for_probe(t, o, &probe.controls);

            let (i, j) = if t < o { (t, o) } else { (o, t) };
            let pidx = self.pair_idx(i, j);
            let mut unnorm = [0.0f32; 6];
            let mut sum = 0.0f32;
            for s in 0..6 {
                let lik = Self::matched_pair_likelihood(y_hi, y_lo, base_p, deltas[s], w_pos);
                unnorm[s] = self.pair_post[pidx][s] * lik;
                sum += unnorm[s];
            }
            if sum > 1e-12 && sum.is_finite() {
                for s in 0..6 {
                    self.pair_post[pidx][s] = (unnorm[s] / sum).clamp(1e-4, 1.0);
                }
                let renorm: f32 = self.pair_post[pidx].iter().sum();
                if renorm > 1e-12 {
                    for slot in &mut self.pair_post[pidx] {
                        *slot /= renorm;
                    }
                }
            }

            // Update sign posterior probability for ordered effect (t -> o) on discordant pairs.
            if y_hi != y_lo {
                let p_up = (base_p + 0.34).clamp(0.04, 0.96);
                let p_dn = (base_p - 0.34).clamp(0.04, 0.96);
                let l_pos = (if y_hi { p_up } else { 1.0 - p_up })
                    * (if y_lo { p_dn } else { 1.0 - p_dn });
                let l_neg = (if y_hi { p_dn } else { 1.0 - p_dn })
                    * (if y_lo { p_up } else { 1.0 - p_up });
                let num = w_pos * l_pos;
                let den = num + (1.0 - w_pos) * l_neg;
                if den > 1e-12 {
                    self.sign_pos_prob[oidx] = (num / den).clamp(0.05, 0.95);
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

    /// Exact closed-form expected information gain of `probe` summed over affected pairs.
    pub fn expected_information_gain(&self, probe: &MultiVarProbe) -> f32 {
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
            let (i, j) = if t < o { (t, o) } else { (o, t) };
            let prior = self.pair_post[self.pair_idx(i, j)];
            let h_prior = Self::entropy6(&prior);
            let max_p = prior.iter().copied().fold(0.0f32, f32::max);
            if h_prior < 0.12 || max_p >= 0.90 {
                continue;
            }
            let base_p = self.base_rate_under_controls(o, &probe.controls);
            let w_pos = self.sign_pos_prob[self.ordered_idx(t, o)];
            let deltas = self.state_deltas_for_probe(t, o, &probe.controls);

            let mut expected_h_post = 0.0f32;
            for (y_hi, y_lo) in [(false, false), (false, true), (true, false), (true, true)] {
                let mut unnorm = [0.0f32; 6];
                let mut p_y = 0.0f32;
                for s in 0..6 {
                    let lik = Self::matched_pair_likelihood(y_hi, y_lo, base_p, deltas[s], w_pos);
                    unnorm[s] = prior[s] * lik;
                    p_y += unnorm[s];
                }
                if p_y > 1e-12 {
                    for u in &mut unnorm {
                        *u /= p_y;
                    }
                    expected_h_post += p_y * Self::entropy6(&unnorm);
                }
            }
            total_eig += (h_prior - expected_h_post).max(0.0);
        }

        // Diminishing-return penalty prevents camping on one already-informative node
        // when other uncertain pairs still need `do(t)` coverage (`R-303` budgeted design).
        if probe.controls.is_empty() {
            let cnt = self.single_probe_counts[t] as f32;
            total_eig /= 1.0 + 0.22 * cnt;
        }
        total_eig
    }

    /// Selects the highest `EIG / cost` allowed intervention probe (including controlled
    /// mediation-blocking probes when a candidate mediator is detected).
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

        // 2. Controlled mediation-blocking probes `do(t=v, M=0)` for unresolved Direct vs Mediated pairs.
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
                let p = self.pair_posterior(t, o);
                let causal_mass = p[0] + p[2];
                if causal_mass < 0.55 || p[0].min(p[2]) < 0.12 {
                    continue;
                }
                // Find up to 2 safe allowed candidate mediators on path t -> m -> o.
                let mut mediators = Vec::new();
                for m in 0..self.num_obs {
                    if m == t || m == o {
                        continue;
                    }
                    let Some(m_spec) = specs.get(m) else {
                        continue;
                    };
                    if !m_spec.is_allowed(self_model) {
                        continue;
                    }
                    if self.causal_prob(t, m) >= 0.55 && self.causal_prob(m, o) >= 0.55 {
                        mediators.push((m, false));
                        if mediators.len() >= 2 {
                            break;
                        }
                    }
                }
                if mediators.is_empty() {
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

        best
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

    /// Finalizes the discovered DAG, screens out observed forks via Pearl backdoor conditioning,
    /// and clusters genuine hidden-confounder pairs into latent confounder groups.
    pub fn finalize_graph_and_confounders(&self) -> MultiVarDiscoverySummary {
        // Step A: Greedily select high-confidence direct edges while preserving acyclicity.
        let mut edge_candidates: Vec<(f32, usize, usize)> = Vec::new();
        for i in 0..self.num_obs {
            for j in (i + 1)..self.num_obs {
                let p = self.pair_post[self.pair_idx(i, j)];
                if p[0] >= 0.55 && p[0] >= p[1] && p[0] >= p[2] && p[0] >= p[4] && p[0] >= p[5] {
                    edge_candidates.push((p[0], i, j));
                } else if p[1] >= 0.55 && p[1] > p[0] && p[1] >= p[3] && p[1] >= p[4] && p[1] >= p[5] {
                    edge_candidates.push((p[1], j, i));
                }
            }
        }
        edge_candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));

        let mut direct_edges = BTreeSet::new();
        for (_, u, v) in edge_candidates {
            if !Self::has_path_in_edges(self.num_obs, &direct_edges, v, u) {
                direct_edges.insert((u, v));
            }
        }

        // Collect mediated pairs implied by the discovered DAG or explicit posterior.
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

        // Compute ancestors in the discovered observed DAG for Pearl backdoor screening.
        let mut ancestors: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); self.num_obs];
        for (v, anc_set) in ancestors.iter_mut().enumerate().take(self.num_obs) {
            for u in 0..self.num_obs {
                if u != v && Self::has_path_in_edges(self.num_obs, &direct_edges, u, v) {
                    anc_set.insert(u);
                }
            }
        }

        // Step B: Screen candidate HiddenConfounded pairs against observed common ancestors.
        let mut confounded_pairs = BTreeSet::new();
        for i in 0..self.num_obs {
            for j in (i + 1)..self.num_obs {
                if Self::has_path_in_edges(self.num_obs, &direct_edges, i, j)
                    || Self::has_path_in_edges(self.num_obs, &direct_edges, j, i)
                {
                    continue;
                }
                let p = self.pair_post[self.pair_idx(i, j)];
                let g2_marg = self.obs_g2[i][j];
                if p[4] < 0.45 || g2_marg < 8.0 {
                    continue;
                }
                // Neither direction may have strong active causal support.
                if (p[0] + p[2]) >= 0.40 || (p[1] + p[3]) >= 0.40 {
                    continue;
                }

                // Pearl backdoor observed-fork screening: check if discovered common ancestors explain (i, j).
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
                    if cg2 < 7.5 || cphi.abs() < 0.14 {
                        // Explained by observed fork — do NOT mint a fake hidden confounder!
                        continue;
                    }
                }

                // FCI/PC single-variable d-separation screening (R-302 / R-304):
                // A genuine latent confounder `i <- U -> j` cannot be d-separated by conditioning
                // on any single observed variable `k`, whereas an observed fork/chain can be.
                let mut d_separated_by_single_obs = false;
                for k in 0..self.num_obs {
                    if k == i || k == j {
                        continue;
                    }
                    let cg2 = Self::conditional_g2_slice(&self.obs_samples, i, j, &[k]);
                    let cphi = Self::conditional_phi_slice(&self.obs_samples, i, j, &[k]);
                    if cg2 < 6.0 || cphi.abs() < 0.11 {
                        d_separated_by_single_obs = true;
                        break;
                    }
                }
                if d_separated_by_single_obs {
                    continue;
                }

                confounded_pairs.insert((i, j));
            }
        }

        // Step C: Partition confounded pairs into cohesive latent confounder clusters.
        let latent_clusters = self.cluster_confounded_pairs(&confounded_pairs);

        MultiVarDiscoverySummary {
            predicted_direct_edges: direct_edges,
            predicted_mediated_pairs: mediated_pairs,
            predicted_confounded_pairs: confounded_pairs,
            latent_clusters,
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
        let (sum_conf, used_c, _) = run_active_probe_loop(&conf_scm, &specs_ok, &self_model, 320, 24, 202);
        assert!(
            sum_conf.predicted_confounded_pairs.contains(&(1, 2)),
            "expected hidden confounder on (1, 2) (used={used_c}), got {:?}",
            sum_conf
        );
        assert!(
            sum_conf.latent_clusters.iter().any(|c| c.contains(&1) && c.contains(&2)),
            "expected latent cluster containing 1 and 2, got {:?}",
            sum_conf.latent_clusters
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
}
