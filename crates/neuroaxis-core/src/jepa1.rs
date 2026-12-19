//! Pure domain contracts for Milestone 54: `JEPA-1` Nervous System
//! (`MOSAIC` sparse paired micro-experts, `ACT` action chunking, `Director` grounded goal
//! manifold, `DAgger` NMI recovery logging, and `HIRO` hindsight sleep distillation).
//!
//! Strictly pure-Rust, zero `burn`/`image` dependencies, zero heap allocation in hot-path
//! observation/action structs.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{ConceptId, MotorActionKind, NmiReason, S1Observation};

/// Fixed sensorimotor observation vector width consumed by `JEPA-1` without heap allocation.
pub const JEPA1_OBS_DIM: usize = 32;

/// Compact cache-resident sensorimotor latent dimension (`z_t in R^64`).
pub const JEPA1_LATENT_DIM: usize = 64;

/// Maximum continuous actuator dimensionality supported by `JEPA-1` (`2D body=3`, `DMControl=1..6`, `arm=7..8`).
pub const JEPA1_MAX_ACTION_DIM: usize = 8;

/// Fixed action-chunk horizon predicted by each `JEPA-1` reflex controller (`ACT`, `R-087`: `6` steps = `120 ms` @ `50 Hz`).
pub const JEPA1_CHUNK_LEN: usize = 6;

/// Stable lowercase identifier for a `JEPA-1` MOSAIC paired micro-expert.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Jepa1ExpertId(pub String);

impl Jepa1ExpertId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into().trim().to_ascii_lowercase())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Jepa1ExpertId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Configuration for `JEPA-1` Nervous System runtime and MOSAIC micro-experts (`M54`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Jepa1Config {
    pub obs_dim: usize,
    pub latent_dim: usize,
    pub action_dim: usize,
    pub chunk_horizon: usize,
    pub hidden_dim: usize,
    pub top_k_experts: usize,
    pub tick_hz: f32,
    pub mosaic_sigma: f32,
    pub ensemble_decay: f32,
    pub nmi_fwd_err_threshold: f32,
    pub nmi_sustained_ticks: u32,
    pub min_grounding_cos: f32,
}

impl Default for Jepa1Config {
    fn default() -> Self {
        Self {
            obs_dim: JEPA1_OBS_DIM,
            latent_dim: JEPA1_LATENT_DIM,
            action_dim: 3,
            chunk_horizon: JEPA1_CHUNK_LEN,
            // ~427K params per paired expert -> ~854K active across Top-2 (within 0.5-1.5M target)
            hidden_dim: 384,
            top_k_experts: 2,
            tick_hz: 50.0,
            mosaic_sigma: 0.35,
            ensemble_decay: 0.5,
            nmi_fwd_err_threshold: 0.55,
            nmi_sustained_ticks: 2,
            min_grounding_cos: 0.35,
        }
    }
}

impl Jepa1Config {
    /// Fast compact profile (`hidden_dim = 48`) for deterministic unit tests.
    pub fn compact_test() -> Self {
        Self {
            hidden_dim: 48,
            ..Self::default()
        }
    }
}

/// Provenance of a grounded `JEPA-2 -> JEPA-1` sub-goal (`Director`, `R-084`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Jepa1GoalSource {
    ConfirmedConcept(ConceptId),
    EpisodicPrototype(u64),
    CodebookEntry(u16),
}

/// Grounded top-down sub-goal issued by `JEPA-2` to `JEPA-1` (`Director`, `R-084`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Jepa1GoalCommand {
    pub goal_id: u64,
    pub source: Jepa1GoalSource,
    #[serde(default)]
    pub concept_id: Option<ConceptId>,
    pub goal_latent: Vec<f32>,
    #[serde(default)]
    pub preferred_expert: Option<Jepa1ExpertId>,
    pub issued_epoch: u64,
}

impl Jepa1GoalCommand {
    /// Returns a fixed-size `[JEPA1_LATENT_DIM]` copy of `goal_latent` for zero-alloc inference.
    pub fn latent_array(&self) -> [f32; JEPA1_LATENT_DIM] {
        let mut out = [0.0f32; JEPA1_LATENT_DIM];
        for (dst, &src) in out.iter_mut().zip(self.goal_latent.iter()) {
            *dst = if src.is_finite() { src } else { 0.0 };
        }
        out
    }
}

/// One grounded entry inside [`GroundedGoalCodebook`] (`Director`, `R-084`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundedGoalEntry {
    pub id: u16,
    pub label: String,
    #[serde(default)]
    pub concept_id: Option<ConceptId>,
    pub latent: Vec<f32>,
}

/// Compact grounded goal manifold preventing `JEPA-2` from issuing unreachable fantasy sub-goals
/// to `JEPA-1` (`Director`, `R-084`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GroundedGoalCodebook {
    pub entries: Vec<GroundedGoalEntry>,
}

fn l2_normalize_64(mut v: [f32; JEPA1_LATENT_DIM]) -> [f32; JEPA1_LATENT_DIM] {
    let mut sq = 0.0f32;
    for x in v {
        if x.is_finite() {
            sq += x * x;
        }
    }
    let norm = sq.sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for x in &mut v {
            *x = if x.is_finite() { *x * inv } else { 0.0 };
        }
    } else {
        v.fill(0.0);
    }
    v
}

fn cosine_64(a: &[f32; JEPA1_LATENT_DIM], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (i, &av) in a.iter().enumerate() {
        let bv = b.get(i).copied().unwrap_or(0.0);
        if av.is_finite() && bv.is_finite() {
            dot += av * bv;
            na += av * av;
            nb += bv * bv;
        }
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-8 { dot / denom } else { 0.0 }
}

impl GroundedGoalCodebook {
    pub fn new() -> Self {
        Self::default()
    }

    /// Deterministically projects any `512d` hub vector (or arbitrary length vector) into a
    /// unit-normalized `JEPA1_LATENT_DIM` (`64d`) vector using fixed alternating-sign blocks.
    pub fn project_hub_512(hub_vec: &[f32]) -> [f32; JEPA1_LATENT_DIM] {
        let mut out = [0.0f32; JEPA1_LATENT_DIM];
        if hub_vec.is_empty() {
            return out;
        }
        for (i, &val) in hub_vec.iter().enumerate() {
            if !val.is_finite() {
                continue;
            }
            let bucket = i % JEPA1_LATENT_DIM;
            let block = i / JEPA1_LATENT_DIM;
            let sign = if ((bucket + block) & 1) == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            out[bucket] += sign * val;
        }
        l2_normalize_64(out)
    }

    /// Registers a real observed prototype or confirmed concept onto the grounded goal manifold.
    pub fn register_entry(
        &mut self,
        label: impl Into<String>,
        concept_id: Option<ConceptId>,
        raw_latent: [f32; JEPA1_LATENT_DIM],
    ) -> u16 {
        let id = self.entries.len().min(u16::MAX as usize) as u16;
        let norm = l2_normalize_64(raw_latent);
        self.entries.push(GroundedGoalEntry {
            id,
            label: label.into(),
            concept_id,
            latent: norm.to_vec(),
        });
        id
    }

    /// Projects a raw `JEPA-2` target latent onto the nearest grounded entry on the manifold.
    /// Returns `None` (rejecting unreachable fantasy goals) if cosine similarity is below `min_cos`.
    pub fn ground_goal(
        &self,
        raw_latent: &[f32; JEPA1_LATENT_DIM],
        min_cos: f32,
        goal_id: u64,
        preferred_expert: Option<Jepa1ExpertId>,
        epoch: u64,
    ) -> Option<Jepa1GoalCommand> {
        if self.entries.is_empty() {
            return None;
        }
        let unit = l2_normalize_64(*raw_latent);
        let mut best_idx: Option<usize> = None;
        let mut best_cos = f32::NEG_INFINITY;
        for (idx, entry) in self.entries.iter().enumerate() {
            let c = cosine_64(&unit, &entry.latent);
            if c > best_cos {
                best_cos = c;
                best_idx = Some(idx);
            }
        }
        let idx = best_idx?;
        if !best_cos.is_finite() || best_cos < min_cos {
            return None;
        }
        let entry = &self.entries[idx];
        let source = match entry.concept_id {
            Some(cid) => Jepa1GoalSource::ConfirmedConcept(cid),
            None => Jepa1GoalSource::CodebookEntry(entry.id),
        };
        Some(Jepa1GoalCommand {
            goal_id,
            source,
            concept_id: entry.concept_id,
            goal_latent: entry.latent.clone(),
            preferred_expert,
            issued_epoch: epoch,
        })
    }

    /// Returns the nearest grounded prototype latent for HIRO hindsight relabeling (`R-085`),
    /// falling back to the normalized achieved state itself if the codebook is empty.
    pub fn snap_for_hiro(&self, achieved_z: &[f32; JEPA1_LATENT_DIM]) -> [f32; JEPA1_LATENT_DIM] {
        let unit = l2_normalize_64(*achieved_z);
        if self.entries.is_empty() {
            return unit;
        }
        let mut best_idx = 0usize;
        let mut best_cos = f32::NEG_INFINITY;
        for (idx, entry) in self.entries.iter().enumerate() {
            let c = cosine_64(&unit, &entry.latent);
            if c > best_cos {
                best_cos = c;
                best_idx = idx;
            }
        }
        if best_cos >= 0.55 {
            let mut out = [0.0f32; JEPA1_LATENT_DIM];
            for (dst, &src) in out.iter_mut().zip(self.entries[best_idx].latent.iter()) {
                *dst = src;
            }
            out
        } else {
            unit
        }
    }
}

/// Zero-allocation fixed-size sensorimotor observation consumed by `JEPA-1` at `50-200 Hz`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Jepa1Observation {
    pub features: [f32; JEPA1_OBS_DIM],
    pub s1_obs: S1Observation,
    pub timestamp_ms: u64,
}

impl Jepa1Observation {
    /// Builds a `Jepa1Observation` from an existing `S1Observation`, packing its 16 sanitized
    /// features into slots `0..16` and zeroing extended proprioceptive channels `16..32`.
    pub fn from_s1(s1_obs: S1Observation) -> Self {
        let mut features = [0.0f32; JEPA1_OBS_DIM];
        let base = s1_obs.to_feature_vec();
        features[..base.len()].copy_from_slice(&base);
        Self {
            features,
            s1_obs,
            timestamp_ms: s1_obs.timestamp_ms,
        }
    }

    /// Returns sanitized, finite, bounded (`[-2.0, 2.0]`) observation features without allocation.
    pub fn sanitized_features(&self) -> [f32; JEPA1_OBS_DIM] {
        let mut out = [0.0f32; JEPA1_OBS_DIM];
        for (dst, &src) in out.iter_mut().zip(self.features.iter()) {
            *dst = if src.is_finite() {
                src.clamp(-2.0, 2.0)
            } else {
                0.0
            };
        }
        out
    }
}

/// Coherent short-horizon action chunk predicted by a `JEPA-1` reflex controller (`ACT`, `R-087`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Jepa1ActionChunk {
    pub horizon: usize,
    pub action_dim: usize,
    pub steps: [[f32; JEPA1_MAX_ACTION_DIM]; JEPA1_CHUNK_LEN],
}

impl Default for Jepa1ActionChunk {
    fn default() -> Self {
        Self {
            horizon: JEPA1_CHUNK_LEN,
            action_dim: 3,
            steps: [[0.0; JEPA1_MAX_ACTION_DIM]; JEPA1_CHUNK_LEN],
        }
    }
}

/// Real-time motor output emitted on each `JEPA-1` tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Jepa1TickOutput {
    pub action: [f32; JEPA1_MAX_ACTION_DIM],
    pub action_dim: usize,
    pub motor_kind: MotorActionKind,
    pub dominant_expert: Jepa1ExpertId,
    pub active_experts: Vec<(Jepa1ExpertId, f32, f32)>,
    pub min_fwd_error: f32,
    pub safety_intervened: bool,
    pub safety_reason: Option<String>,
    pub sleep_cutoff_zero: bool,
    pub latency_us: u64,
}

/// Compact periodic event summary emitted from `JEPA-1` upward to `JEPA-2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Jepa1EventSummary {
    pub ticks: u64,
    pub dominant_expert: Jepa1ExpertId,
    pub mean_fwd_error: f32,
    pub nmi_fired: Option<NmiReason>,
    pub achieved_latent: Vec<f32>,
}

/// Serializable live telemetry snapshot for `JEPA-1` Nervous System (`M54`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Jepa1TelemetrySnapshot {
    pub dormant: bool,
    pub sleep_cutoff_active: bool,
    pub ticks: u64,
    pub mean_tick_ms: f64,
    pub max_tick_ms: f64,
    pub active_params_per_tick: usize,
    pub total_bank_params: usize,
    pub expert_count: usize,
    pub dominant_expert: Option<String>,
    pub expert_responsibilities: Vec<(String, f32, f32)>,
    pub nmi_count: u64,
    pub routine_escalation_rate: f32,
    pub last_nmi: Option<NmiReason>,
    pub weights_checksum: u64,
    pub weights_immutable_awake: bool,
    pub dagger_recoveries_logged: u64,
    pub hiro_transitions_relabeled: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deterministic_unit_vec;

    #[test]
    fn grounded_goal_codebook_projects_512d_and_rejects_fantasy_goals() {
        let mut cb = GroundedGoalCodebook::new();
        let hub_a = deterministic_unit_vec(101, 512);
        let lat_a = GroundedGoalCodebook::project_hub_512(&hub_a);
        assert!(lat_a.iter().all(|v| v.is_finite()));
        let norm: f32 = lat_a.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

        cb.register_entry("corridor_goal", Some(ConceptId(7)), lat_a);

        // Nearby goal grounds cleanly to ConceptId(7)
        let grounded = cb.ground_goal(&lat_a, 0.35, 1, None, 10);
        assert!(grounded.is_some());
        let cmd = grounded.expect("grounded goal");
        assert_eq!(cmd.source, Jepa1GoalSource::ConfirmedConcept(ConceptId(7)));

        // Negated/unreachable fantasy goal is structurally rejected
        let mut fantasy = [0.0f32; JEPA1_LATENT_DIM];
        for (d, &s) in fantasy.iter_mut().zip(lat_a.iter()) {
            *d = -s;
        }
        assert!(cb.ground_goal(&fantasy, 0.35, 2, None, 11).is_none());
    }

    #[test]
    fn jepa1_observation_sanitizes_nan_and_inf() {
        let mut obs = Jepa1Observation::default();
        obs.features[0] = f32::NAN;
        obs.features[1] = f32::INFINITY;
        obs.features[2] = -99.0;
        obs.features[3] = 0.75;
        let clean = obs.sanitized_features();
        assert_eq!(clean[0], 0.0);
        assert_eq!(clean[1], 0.0);
        assert_eq!(clean[2], -2.0);
        assert!((clean[3] - 0.75).abs() < 1e-6);
    }
}
