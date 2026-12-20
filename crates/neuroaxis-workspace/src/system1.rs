//! Two-Plane System 1 (Non-Learning Autonomic) / System 2 (Deliberate Learning) (`M33`, `D-006`).
//!
//! - [`CompiledS1Skill`]: immutable, strictly read-only compiled skill policy (`16 -> 32 -> [5, 3]`)
//!   with zero `&mut self` weight-mutation methods and zero GPU/Burn allocations at runtime (`< 20 µs`).
//! - [`SafetyLayer`]: deterministic real-time kinematic & homeostatic envelope (NaN guard, frontal
//!   collision guard, overload-pain safe stop, slew-rate limiting).
//! - [`MetacognitiveArbitrator`]: fast S1-rate uncertainty/pain/surprise/safety monitor firing
//!   Non-Maskable Interrupts ([`NmiSignal`]) into System 2 (`Daw et al. 2005`, `Lee et al. 2014`,
//!   `Norman & Shallice 1986`).
//! - [`S2ToS1Compiler`]: offline/sleep System 2 -> System 1 skill distillation (`ACT-R` / `ExIt` /
//!   `TD-MPC2`), graduating skills into [`S1SkillBank`] via atomic `Arc` swap only above
//!   `min_mastery_agreement`.
//! - [`System1Runtime`] / [`System1Handle`]: dedicated non-blocking autonomic OS thread
//!   (`"neuroaxis-system1-autonomic"`) executing mastered skills in parallel while System 2 thinks.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use neuroaxis_core::{
    ArbitratorConfig, ArbitratorMode, MotorActionKind, NmiReason, NmiSignal, S1_OBS_DIM,
    S1ActionOutput, S1Observation, S1TelemetrySnapshot, SkillId,
};
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;

/// Hidden width of a compiled read-only System 1 autonomic skill MLP.
pub const S1_HIDDEN_DIM: usize = 32;

/// Number of discrete motor primitives predicted by System 1 (`MoveForward`, `TurnLeft`,
/// `TurnRight`, `ExploreArc`, `BackTurn`).
pub const S1_NUM_PRIMITIVES: usize = 5;

/// Maps a primitive index `0..5` to its canonical [`MotorActionKind`].
pub fn primitive_idx_to_motor_kind(idx: usize) -> MotorActionKind {
    match idx {
        0 => MotorActionKind::Approach,
        1 | 2 => MotorActionKind::OrientFocus,
        3 => MotorActionKind::Explore,
        4 => MotorActionKind::Hold,
        _ => MotorActionKind::Hold,
    }
}

/// Immutable, strictly read-only System 1 compiled skill policy (`16 -> 32 tanh -> [5 logits, 3 axes]`).
///
/// Structurally incapable of online learning: exposes only `&self` inference and checksum methods.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledS1Skill {
    pub id: SkillId,
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w_cls: Vec<f32>,
    pub b_cls: Vec<f32>,
    pub w_axes: Vec<f32>,
    pub b_axes: Vec<f32>,
    pub mastery_agreement: f32,
    pub demo_count: usize,
    pub compiled_epoch: u64,
}

impl CompiledS1Skill {
    /// Runs pure-CPU zero-allocation forward inference in `< 20 µs`.
    ///
    /// Returns `(best_prim_idx, probs, axes_clamped, confidence, shannon_entropy)`.
    pub fn infer(&self, obs: &S1Observation) -> (usize, [f32; S1_NUM_PRIMITIVES], [f32; 3], f32, f32) {
        let x = obs.to_feature_vec();
        let h_dim = self.hidden_dim.min(S1_HIDDEN_DIM);
        let in_dim = self.in_dim.min(S1_OBS_DIM);

        let mut h = [0.0f32; S1_HIDDEN_DIM];
        for (j, hj) in h.iter_mut().enumerate().take(h_dim) {
            let mut acc = self.b1.get(j).copied().unwrap_or(0.0);
            for (i, &xi) in x.iter().take(in_dim).enumerate() {
                acc += xi * self.w1.get(i * self.hidden_dim + j).copied().unwrap_or(0.0);
            }
            *hj = acc.tanh();
        }

        let mut logits = [0.0f32; S1_NUM_PRIMITIVES];
        let mut max_l = f32::NEG_INFINITY;
        for (c, dst) in logits.iter_mut().enumerate() {
            let mut acc = self.b_cls.get(c).copied().unwrap_or(0.0);
            for (j, &hj) in h.iter().take(h_dim).enumerate() {
                acc += hj * self.w_cls.get(j * S1_NUM_PRIMITIVES + c).copied().unwrap_or(0.0);
            }
            *dst = acc;
            if acc > max_l {
                max_l = acc;
            }
        }

        let mut probs = [0.0f32; S1_NUM_PRIMITIVES];
        let mut sum_exp = 0.0f32;
        for (p, &l) in probs.iter_mut().zip(logits.iter()) {
            let e = (l - max_l).exp();
            *p = e;
            sum_exp += e;
        }
        let inv = if sum_exp > 1e-8 { 1.0 / sum_exp } else { 0.2 };
        let mut best_idx = 0usize;
        let mut best_p = -1.0f32;
        let mut entropy = 0.0f32;
        for (idx, p) in probs.iter_mut().enumerate() {
            *p *= inv;
            if *p > best_p {
                best_p = *p;
                best_idx = idx;
            }
            if *p > 1e-7 {
                entropy -= *p * p.ln();
            }
        }

        let mut axes = [0.0f32; 3];
        for (a, dst) in axes.iter_mut().enumerate() {
            let mut acc = self.b_axes.get(a).copied().unwrap_or(0.0);
            for (j, &hj) in h.iter().take(h_dim).enumerate() {
                acc += hj * self.w_axes.get(j * 3 + a).copied().unwrap_or(0.0);
            }
            *dst = acc.tanh().clamp(-1.0, 1.0);
        }

        (best_idx, probs, axes, best_p.clamp(0.0, 1.0), entropy.max(0.0))
    }

    /// Deterministic FNV-1a checksum over all skill weights (verifies strict read-only invariance).
    pub fn weights_checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, slice: &[f32]| {
            for &v in slice {
                for b in v.to_bits().to_le_bytes() {
                    *h ^= u64::from(b);
                    *h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
        };
        mix(&mut h, &self.w1);
        mix(&mut h, &self.b1);
        mix(&mut h, &self.w_cls);
        mix(&mut h, &self.b_cls);
        mix(&mut h, &self.w_axes);
        mix(&mut h, &self.b_axes);
        h
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct S1SkillBankDisk {
    active_skill: Option<SkillId>,
    skills: Vec<CompiledS1Skill>,
}

/// Read-only runtime repository of compiled System 1 skills, updated atomically only by System 2.
#[derive(Debug, Clone, Default)]
pub struct S1SkillBank {
    skills: HashMap<SkillId, Arc<CompiledS1Skill>>,
    active_skill: Option<SkillId>,
}

impl S1SkillBank {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_compiled(&mut self, skill: CompiledS1Skill, make_active: bool) {
        let id = skill.id.clone();
        self.skills.insert(id.clone(), Arc::new(skill));
        if make_active || self.active_skill.is_none() {
            self.active_skill = Some(id);
        }
    }

    pub fn get(&self, id: &SkillId) -> Option<Arc<CompiledS1Skill>> {
        self.skills.get(id).cloned()
    }

    pub fn active(&self) -> Option<Arc<CompiledS1Skill>> {
        self.active_skill
            .as_ref()
            .and_then(|id| self.skills.get(id))
            .cloned()
    }

    pub fn active_id(&self) -> Option<&SkillId> {
        self.active_skill.as_ref()
    }

    pub fn set_active(&mut self, id: &SkillId) -> bool {
        if self.skills.contains_key(id) {
            self.active_skill = Some(id.clone());
            true
        } else {
            false
        }
    }

    pub fn len(&self) -> usize {
        self.skills.len()
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    pub fn save_json(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| WorkspaceError::Store(format!("failed creating S1 dir: {e}")))?;
            }
        }
        let mut skills: Vec<CompiledS1Skill> = self.skills.values().map(|s| (**s).clone()).collect();
        skills.sort_by(|a, b| a.id.cmp(&b.id));
        let disk = S1SkillBankDisk {
            active_skill: self.active_skill.clone(),
            skills,
        };
        let payload = serde_json::to_string_pretty(&disk)
            .map_err(|e| WorkspaceError::Store(format!("failed serializing S1 skill bank: {e}")))?;
        let tmp = path.with_extension("json.tmp");
        {
            let mut f = File::create(&tmp)
                .map_err(|e| WorkspaceError::Store(format!("failed creating S1 tmp: {e}")))?;
            f.write_all(payload.as_bytes())
                .map_err(|e| WorkspaceError::Store(format!("failed writing S1 tmp: {e}")))?;
            f.sync_data()
                .map_err(|e| WorkspaceError::Store(format!("failed syncing S1 tmp: {e}")))?;
        }
        fs::rename(&tmp, path)
            .map_err(|e| WorkspaceError::Store(format!("failed renaming S1 skill bank: {e}")))?;
        Ok(())
    }

    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        let raw = fs::read_to_string(path)
            .map_err(|e| WorkspaceError::Store(format!("failed reading S1 skill bank: {e}")))?;
        let disk: S1SkillBankDisk = serde_json::from_str(&raw)
            .map_err(|e| WorkspaceError::Store(format!("failed parsing S1 skill bank: {e}")))?;
        let mut bank = Self::new();
        for skill in disk.skills {
            bank.insert_compiled(skill, false);
        }
        if let Some(active) = disk.active_skill {
            bank.set_active(&active);
        }
        Ok(bank)
    }
}

/// Configuration for the deterministic real-time [`SafetyLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SafetyConfig {
    pub front_prox_stop: f32,
    pub overload_pain_stop: f32,
    pub max_axis_slew: f32,
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            front_prox_stop: 0.85,
            overload_pain_stop: 0.30,
            max_axis_slew: 0.45,
        }
    }
}

/// Deterministic real-time safety envelope applied to every System 1 action in `< 5 µs`.
#[derive(Debug, Clone, Default)]
pub struct SafetyLayer {
    config: SafetyConfig,
    prev_axes: [f32; 3],
    interventions: u64,
}

impl SafetyLayer {
    pub fn new(config: SafetyConfig) -> Self {
        Self {
            config,
            prev_axes: [0.0; 3],
            interventions: 0,
        }
    }

    pub fn interventions(&self) -> u64 {
        self.interventions
    }

    /// Filters `(raw_kind, raw_axes)` through NaN sanitization, overload safe-stop, frontal
    /// collision guard, and slew-rate clamping.
    pub fn filter(
        &mut self,
        obs: &S1Observation,
        raw_kind: MotorActionKind,
        raw_axes: [f32; 3],
    ) -> (MotorActionKind, [f32; 3], bool, Option<String>) {
        let mut intervened = false;
        let mut reason: Option<String> = None;
        let mut kind = raw_kind;
        let mut axes = [0.0f32; 3];

        for i in 0..3 {
            if raw_axes[i].is_finite() {
                axes[i] = raw_axes[i].clamp(-1.0, 1.0);
            } else {
                axes[i] = 0.0;
                intervened = true;
                reason = Some("nan_axis_sanitized".to_string());
            }
        }

        if obs.affect_overload_pain.is_finite()
            && obs.affect_overload_pain >= self.config.overload_pain_stop
        {
            kind = MotorActionKind::Rest;
            axes = [0.0, 0.0, 0.0];
            intervened = true;
            reason = Some("overload_pain_safe_stop".to_string());
            self.prev_axes = axes;
            self.interventions += 1;
            return (kind, axes, intervened, reason);
        }

        let front_prox = obs.sensor_channels[2..6]
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0f32, f32::max);
        let left_prox = obs.sensor_channels[5..8]
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0f32, f32::max);
        let right_prox = obs.sensor_channels[0..3]
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0f32, f32::max);
        let bumped_l = obs.sensor_channels[8].is_finite() && obs.sensor_channels[8] > 0.4;
        let bumped_r = obs.sensor_channels[9].is_finite() && obs.sensor_channels[9] > 0.4;

        if (front_prox >= self.config.front_prox_stop || bumped_l || bumped_r) && axes[0] > 0.0 {
            axes[0] = -0.20;
            axes[1] = if left_prox > right_prox || bumped_l {
                -0.65
            } else {
                0.65
            };
            kind = MotorActionKind::OrientFocus;
            intervened = true;
            reason = Some("frontal_collision_guard".to_string());
        }

        let max_slew = self.config.max_axis_slew.max(0.05);
        for i in 0..3 {
            let delta = axes[i] - self.prev_axes[i];
            if delta.abs() > max_slew {
                axes[i] = self.prev_axes[i] + delta.signum() * max_slew;
                if !intervened {
                    intervened = true;
                    reason = Some("slew_rate_clamped".to_string());
                }
            }
        }
        self.prev_axes = axes;

        if intervened {
            self.interventions += 1;
        }
        (kind, axes, intervened, reason)
    }
}

/// Fast S1-rate Metacognitive Arbitrator firing Non-Maskable Interrupts (NMIs) into System 2
/// on uncertainty, pain, overload, surprise, or sustained safety capture-error loops.
#[derive(Debug, Clone, Default)]
pub struct MetacognitiveArbitrator {
    config: ArbitratorConfig,
    mode: ArbitratorMode,
    consecutive_safety_ticks: u32,
    nmi_count: u64,
    last_nmi: Option<NmiReason>,
}

impl MetacognitiveArbitrator {
    pub fn new(config: ArbitratorConfig) -> Self {
        Self {
            config,
            mode: ArbitratorMode::System1Autonomic,
            consecutive_safety_ticks: 0,
            nmi_count: 0,
            last_nmi: None,
        }
    }

    pub fn mode(&self) -> ArbitratorMode {
        self.mode
    }

    pub fn nmi_count(&self) -> u64 {
        self.nmi_count
    }

    pub fn last_nmi(&self) -> Option<NmiReason> {
        self.last_nmi
    }

    pub fn acknowledge_s2_takeover(&mut self) {
        self.mode = ArbitratorMode::System2Deliberate;
    }

    pub fn hand_back_to_s1(&mut self) {
        self.mode = ArbitratorMode::System1Autonomic;
        self.consecutive_safety_ticks = 0;
    }

    /// Evaluates the current S1 tick and returns `Some(NmiSignal)` when System 2 must intervene.
    pub fn evaluate(
        &mut self,
        obs: &S1Observation,
        action: &S1ActionOutput,
        tick: u64,
    ) -> Option<NmiSignal> {
        if action.safety_intervened {
            self.consecutive_safety_ticks = self.consecutive_safety_ticks.saturating_add(1);
        } else {
            self.consecutive_safety_ticks = 0;
        }

        let trigger = if obs.affect_overload_pain >= self.config.overload_nmi_threshold {
            Some((
                NmiReason::OverloadPain,
                obs.affect_overload_pain,
                format!("overload_pain={:.2}", obs.affect_overload_pain),
            ))
        } else if obs.affect_pain >= self.config.pain_nmi_threshold {
            Some((
                NmiReason::PainSpike,
                obs.affect_pain,
                format!("affect_pain={:.2}", obs.affect_pain),
            ))
        } else if self.consecutive_safety_ticks >= self.config.sustained_safety_ticks.max(1) {
            Some((
                NmiReason::SafetyOverrideSustained,
                1.0,
                format!("safety_streak={}", self.consecutive_safety_ticks),
            ))
        } else if obs.prediction_surprise >= self.config.surprise_nmi_threshold {
            Some((
                NmiReason::PredictionSurpriseSpike,
                obs.prediction_surprise,
                format!("surprise={:.2}", obs.prediction_surprise),
            ))
        } else if action.entropy >= self.config.entropy_threshold {
            Some((
                NmiReason::HighPolicyEntropy,
                action.entropy,
                format!("entropy={:.2}", action.entropy),
            ))
        } else {
            None
        };

        trigger.map(|(reason, severity, detail)| {
            self.mode = ArbitratorMode::HandoverPending;
            self.nmi_count = self.nmi_count.saturating_add(1);
            self.last_nmi = Some(reason);
            NmiSignal {
                reason,
                severity,
                skill_id: action.skill_id.clone(),
                tick,
                detail,
            }
        })
    }
}

/// One deliberate System 2 sensorimotor demonstration collected for offline S2→S1 compilation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct S2Demonstration {
    pub obs: S1Observation,
    pub primitive_idx: usize,
    pub axes: [f32; 3],
}

/// Bounded ring buffer of deliberate System 2 demonstrations awaiting offline S2→S1 distillation.
#[derive(Debug, Clone, Default)]
pub struct S2DemonstrationBuffer {
    demos: Vec<S2Demonstration>,
    capacity: usize,
}

impl S2DemonstrationBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            demos: Vec::new(),
            capacity: capacity.max(16),
        }
    }

    pub fn push(&mut self, demo: S2Demonstration) {
        if self.demos.len() >= self.capacity {
            self.demos.remove(0);
        }
        self.demos.push(demo);
    }

    pub fn as_slice(&self) -> &[S2Demonstration] {
        &self.demos
    }

    pub fn len(&self) -> usize {
        self.demos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.demos.is_empty()
    }

    pub fn clear(&mut self) {
        self.demos.clear();
    }
}

/// Metrics emitted by offline System 2 -> System 1 skill compilation.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillCompileReport {
    pub skill_id: SkillId,
    pub demo_count: usize,
    pub epochs: usize,
    pub train_agreement: f32,
    pub val_agreement: f32,
    pub mean_axis_mae: f32,
    pub graduated: bool,
    pub compile_ms: f64,
}

/// Offline / sleep System 2 -> System 1 skill compiler (`ACT-R` / `ExIt` / `TD-MPC2`).
///
/// Trains a compact `16 -> 32 (tanh) -> [5 logits, 3 axes]` student policy purely on CPU
/// with analytical backprop + Adam and graduates it into [`S1SkillBank`] only when mastery
/// agreement clears `min_mastery_agreement`.
pub struct S2ToS1Compiler;

impl S2ToS1Compiler {
    pub fn compile_skill(
        skill_id: SkillId,
        demos: &[S2Demonstration],
        min_mastery_agreement: f32,
        epochs: usize,
        lr: f32,
        compiled_epoch: u64,
    ) -> Result<(Option<CompiledS1Skill>, SkillCompileReport), WorkspaceError> {
        if demos.len() < 5 {
            return Err(WorkspaceError::InvalidConfig(
                "S2ToS1Compiler requires at least 5 demonstrations".to_string(),
            ));
        }
        let start = Instant::now();
        let in_dim = S1_OBS_DIM;
        let h_dim = S1_HIDDEN_DIM;
        let n_cls = S1_NUM_PRIMITIVES;

        // Deterministic train/val split (80/20 when >= 20 demos).
        let (train_idx, val_idx): (Vec<usize>, Vec<usize>) = if demos.len() >= 20 {
            let mut tr = Vec::new();
            let mut va = Vec::new();
            for i in 0..demos.len() {
                if i % 5 == 4 {
                    va.push(i);
                } else {
                    tr.push(i);
                }
            }
            (tr, va)
        } else {
            let all: Vec<usize> = (0..demos.len()).collect();
            (all.clone(), all)
        };

        let mut rng_state: u64 = 0x5152_C0DE_0000_0001u64 ^ (demos.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next_u = || -> f32 {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };

        let s1 = (6.0f32 / (in_dim + h_dim) as f32).sqrt();
        let s2 = (6.0f32 / (h_dim + n_cls) as f32).sqrt();
        let mut w1: Vec<f32> = (0..in_dim * h_dim).map(|_| next_u() * s1).collect();
        let mut b1 = vec![0.0f32; h_dim];
        let mut w_cls: Vec<f32> = (0..h_dim * n_cls).map(|_| next_u() * s2).collect();
        let mut b_cls = vec![0.0f32; n_cls];
        let mut w_axes: Vec<f32> = (0..h_dim * 3).map(|_| next_u() * s2).collect();
        let mut b_axes = vec![0.0f32; 3];

        // Adam moment buffers.
        let mut m_w1 = vec![0.0f32; w1.len()];
        let mut v_w1 = vec![0.0f32; w1.len()];
        let mut m_b1 = vec![0.0f32; b1.len()];
        let mut v_b1 = vec![0.0f32; b1.len()];
        let mut m_wc = vec![0.0f32; w_cls.len()];
        let mut v_wc = vec![0.0f32; w_cls.len()];
        let mut m_bc = vec![0.0f32; b_cls.len()];
        let mut v_bc = vec![0.0f32; b_cls.len()];
        let mut m_wa = vec![0.0f32; w_axes.len()];
        let mut v_wa = vec![0.0f32; w_axes.len()];
        let mut m_ba = vec![0.0f32; b_axes.len()];
        let mut v_ba = vec![0.0f32; b_axes.len()];

        let n_epochs = epochs.max(1);
        let lr_safe = lr.clamp(1e-4, 0.1);
        let inv_n = 1.0 / (train_idx.len().max(1) as f32);

        let mut g_w1 = vec![0.0f32; w1.len()];
        let mut g_b1 = vec![0.0f32; b1.len()];
        let mut g_wc = vec![0.0f32; w_cls.len()];
        let mut g_bc = vec![0.0f32; b_cls.len()];
        let mut g_wa = vec![0.0f32; w_axes.len()];
        let mut g_ba = vec![0.0f32; b_axes.len()];

        let feats: Vec<[f32; S1_OBS_DIM]> = demos.iter().map(|d| d.obs.to_feature_vec()).collect();

        for ep in 1..=n_epochs {
            g_w1.fill(0.0);
            g_b1.fill(0.0);
            g_wc.fill(0.0);
            g_bc.fill(0.0);
            g_wa.fill(0.0);
            g_ba.fill(0.0);

            for &idx in &train_idx {
                let x = &feats[idx];
                let tgt_c = demos[idx].primitive_idx.min(n_cls - 1);
                let tgt_a = demos[idx].axes;

                let mut h = [0.0f32; S1_HIDDEN_DIM];
                for j in 0..h_dim {
                    let mut acc = b1[j];
                    for (i, &xi) in x.iter().enumerate() {
                        acc += xi * w1[i * h_dim + j];
                    }
                    h[j] = acc.tanh();
                }

                let mut logits = [0.0f32; S1_NUM_PRIMITIVES];
                let mut max_l = f32::NEG_INFINITY;
                for c in 0..n_cls {
                    let mut acc = b_cls[c];
                    for j in 0..h_dim {
                        acc += h[j] * w_cls[j * n_cls + c];
                    }
                    logits[c] = acc;
                    if acc > max_l {
                        max_l = acc;
                    }
                }
                let mut probs = [0.0f32; S1_NUM_PRIMITIVES];
                let mut sum_e = 0.0f32;
                for c in 0..n_cls {
                    probs[c] = (logits[c] - max_l).exp();
                    sum_e += probs[c];
                }
                for p in &mut probs {
                    *p /= sum_e.max(1e-8);
                }

                let mut pred_a = [0.0f32; 3];
                for a in 0..3 {
                    let mut acc = b_axes[a];
                    for j in 0..h_dim {
                        acc += h[j] * w_axes[j * 3 + a];
                    }
                    pred_a[a] = acc.tanh();
                }

                // Backprop: dL/dlogits (cross-entropy) and dL/dpre_a (0.5 * MSE).
                let mut d_logits = [0.0f32; S1_NUM_PRIMITIVES];
                for c in 0..n_cls {
                    let y = if c == tgt_c { 1.0 } else { 0.0 };
                    d_logits[c] = (probs[c] - y) * inv_n;
                    g_bc[c] += d_logits[c];
                }
                let mut d_pre_a = [0.0f32; 3];
                for a in 0..3 {
                    let err_a = pred_a[a] - tgt_a[a].clamp(-1.0, 1.0);
                    d_pre_a[a] = 0.5 * err_a * (1.0 - pred_a[a] * pred_a[a]) * inv_n;
                    g_ba[a] += d_pre_a[a];
                }

                let mut d_h = [0.0f32; S1_HIDDEN_DIM];
                for j in 0..h_dim {
                    let hj = h[j];
                    let mut dh = 0.0f32;
                    for c in 0..n_cls {
                        g_wc[j * n_cls + c] += hj * d_logits[c];
                        dh += w_cls[j * n_cls + c] * d_logits[c];
                    }
                    for a in 0..3 {
                        g_wa[j * 3 + a] += hj * d_pre_a[a];
                        dh += w_axes[j * 3 + a] * d_pre_a[a];
                    }
                    d_h[j] = dh * (1.0 - hj * hj);
                    g_b1[j] += d_h[j];
                }
                for (i, &xi) in x.iter().enumerate() {
                    if xi.abs() <= 1e-8 {
                        continue;
                    }
                    for j in 0..h_dim {
                        g_w1[i * h_dim + j] += xi * d_h[j];
                    }
                }
            }

            let t = ep as i32;
            let bc1 = 1.0 - 0.9f32.powi(t);
            let bc2 = 1.0 - 0.999f32.powi(t);
            let adam_step = |w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32]| {
                for i in 0..w.len() {
                    let gi = g[i] + 1e-4 * w[i];
                    m[i] = 0.9 * m[i] + 0.1 * gi;
                    v[i] = 0.999 * v[i] + 0.001 * gi * gi;
                    let mh = m[i] / bc1;
                    let vh = v[i] / bc2;
                    w[i] -= lr_safe * mh / (vh.sqrt() + 1e-8);
                }
            };
            adam_step(&mut w1, &g_w1, &mut m_w1, &mut v_w1);
            adam_step(&mut b1, &g_b1, &mut m_b1, &mut v_b1);
            adam_step(&mut w_cls, &g_wc, &mut m_wc, &mut v_wc);
            adam_step(&mut b_cls, &g_bc, &mut m_bc, &mut v_bc);
            adam_step(&mut w_axes, &g_wa, &mut m_wa, &mut v_wa);
            adam_step(&mut b_axes, &g_ba, &mut m_ba, &mut v_ba);
        }

        let mut skill = CompiledS1Skill {
            id: skill_id.clone(),
            in_dim,
            hidden_dim: h_dim,
            w1,
            b1,
            w_cls,
            b_cls,
            w_axes,
            b_axes,
            mastery_agreement: 0.0,
            demo_count: demos.len(),
            compiled_epoch,
        };

        let eval_split = |indices: &[usize]| -> (f32, f32) {
            let mut hits = 0usize;
            let mut mae_sum = 0.0f32;
            for &idx in indices {
                let d = &demos[idx];
                let (pred_c, _, pred_a, _, _) = skill.infer(&d.obs);
                if pred_c == d.primitive_idx.min(n_cls - 1) {
                    hits += 1;
                }
                for a in 0..3 {
                    mae_sum += (pred_a[a] - d.axes[a].clamp(-1.0, 1.0)).abs();
                }
            }
            let n = indices.len().max(1) as f32;
            ((hits as f32) / n, mae_sum / (n * 3.0))
        };

        let (train_agreement, _) = eval_split(&train_idx);
        let (val_agreement, mean_axis_mae) = eval_split(&val_idx);
        skill.mastery_agreement = val_agreement;
        let graduated = val_agreement >= min_mastery_agreement && train_agreement >= min_mastery_agreement;
        let compile_ms = start.elapsed().as_secs_f64() * 1000.0;

        let report = SkillCompileReport {
            skill_id,
            demo_count: demos.len(),
            epochs: n_epochs,
            train_agreement,
            val_agreement,
            mean_axis_mae,
            graduated,
            compile_ms,
        };
        Ok((if graduated { Some(skill) } else { None }, report))
    }
}

const LATENCY_BUCKET_NS: u128 = 100;
const LATENCY_BUCKETS: usize = 10_001;

/// Fixed 0.1 µs-bucket histogram of compiled-skill tick latency over 0–1 ms, so tail quantiles
/// survive single OS stalls that dominate a mean (`M77`). The last bucket is overflow: a quantile
/// of `1000.1 µs` means `>= 1000.0 µs`.
#[derive(Debug, Clone)]
pub struct LatencyHistogram {
    buckets: Vec<u32>,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self {
            buckets: vec![0; LATENCY_BUCKETS],
        }
    }
}

impl LatencyHistogram {
    pub fn record(&mut self, elapsed: Duration) {
        let idx = (elapsed.as_nanos() / LATENCY_BUCKET_NS).min(LATENCY_BUCKETS as u128 - 1) as usize;
        if let Some(b) = self.buckets.get_mut(idx) {
            *b = b.saturating_add(1);
        }
    }

    /// Upper edge in µs of the bucket holding quantile `q` (`None` when empty).
    pub fn quantile_us(&self, q: f64) -> Option<f64> {
        let total: u64 = self.buckets.iter().map(|&c| u64::from(c)).sum();
        if !q.is_finite() || total == 0 {
            return None;
        }
        let rank = ((q.clamp(0.0, 1.0) * total as f64).ceil() as u64).max(1);
        let mut acc = 0u64;
        for (i, &c) in self.buckets.iter().enumerate() {
            acc += u64::from(c);
            if acc >= rank {
                return Some((i + 1) as f64 * LATENCY_BUCKET_NS as f64 / 1000.0);
            }
        }
        None
    }
}

/// Dedicated non-blocking autonomic System 1 thread handle (`"neuroaxis-system1-autonomic"`).
pub struct System1Handle {
    bank: Arc<RwLock<S1SkillBank>>,
    latest_obs: Arc<Mutex<Option<S1Observation>>>,
    latest_action: Arc<Mutex<Option<S1ActionOutput>>>,
    arbitrator: Arc<Mutex<MetacognitiveArbitrator>>,
    telemetry: Arc<Mutex<S1TelemetrySnapshot>>,
    latency_hist: Arc<Mutex<LatencyHistogram>>,
    nmi_rx: Mutex<Receiver<NmiSignal>>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

/// Spawner for the read-only high-frequency System 1 autonomic runtime thread.
pub struct System1Runtime;

impl System1Runtime {
    pub fn spawn(
        initial_bank: S1SkillBank,
        safety_cfg: SafetyConfig,
        arb_cfg: ArbitratorConfig,
        tick_hz: f32,
    ) -> Result<System1Handle, WorkspaceError> {
        let bank = Arc::new(RwLock::new(initial_bank));
        let latest_obs: Arc<Mutex<Option<S1Observation>>> = Arc::new(Mutex::new(None));
        let latest_action: Arc<Mutex<Option<S1ActionOutput>>> = Arc::new(Mutex::new(None));
        let arbitrator = Arc::new(Mutex::new(MetacognitiveArbitrator::new(arb_cfg)));
        let telemetry = Arc::new(Mutex::new(S1TelemetrySnapshot::default()));
        let latency_hist = Arc::new(Mutex::new(LatencyHistogram::default()));
        let (nmi_tx, nmi_rx) = mpsc::sync_channel::<NmiSignal>(32);
        let stop_flag = Arc::new(AtomicBool::new(false));

        let period = Duration::from_secs_f64(1.0 / (tick_hz.clamp(10.0, 500.0) as f64));
        let bank_c = Arc::clone(&bank);
        let obs_c = Arc::clone(&latest_obs);
        let act_c = Arc::clone(&latest_action);
        let arb_c = Arc::clone(&arbitrator);
        let tel_c = Arc::clone(&telemetry);
        let hist_c = Arc::clone(&latency_hist);
        let stop_c = Arc::clone(&stop_flag);

        let worker = thread::Builder::new()
            .name("neuroaxis-system1-autonomic".to_string())
            .spawn(move || {
                let mut safety = SafetyLayer::new(safety_cfg);
                let mut ticks = 0u64;
                let mut lat_sum_us = 0.0f64;
                let mut lat_max_us = 0u64;

                while !stop_c.load(Ordering::Relaxed) {
                    let loop_start = Instant::now();
                    let obs_opt = obs_c.lock().ok().and_then(|g| *g);
                    let (skill_opt, compiled_cnt) = bank_c
                        .read()
                        .map(|g| (g.active(), g.len()))
                        .unwrap_or((None, 0));

                    if let (Some(obs), Some(skill)) = (obs_opt, skill_opt) {
                        let t0 = Instant::now();
                        let (prim_idx, _probs, raw_axes, confidence, entropy) = skill.infer(&obs);
                        let raw_kind = primitive_idx_to_motor_kind(prim_idx);
                        let (kind, axes, safety_intervened, safety_reason) =
                            safety.filter(&obs, raw_kind, raw_axes);
                        let elapsed = t0.elapsed();
                        let latency_us = elapsed.as_micros() as u64;
                        if let Ok(mut h) = hist_c.lock() {
                            h.record(elapsed);
                        }

                        ticks = ticks.saturating_add(1);
                        lat_sum_us += latency_us as f64;
                        lat_max_us = lat_max_us.max(latency_us);

                        let output = S1ActionOutput {
                            axes,
                            kind,
                            chosen_primitive_idx: prim_idx,
                            confidence,
                            entropy,
                            skill_id: skill.id.clone(),
                            safety_intervened,
                            safety_reason,
                            latency_us,
                        };

                        let (mode, nmi_count, last_nmi) = if let Ok(mut arb) = arb_c.lock() {
                            if let Some(sig) = arb.evaluate(&obs, &output, ticks) {
                                let _ = nmi_tx.try_send(sig);
                            }
                            (arb.mode(), arb.nmi_count(), arb.last_nmi())
                        } else {
                            (ArbitratorMode::System1Autonomic, 0, None)
                        };

                        if let Ok(mut g) = act_c.lock() {
                            *g = Some(output);
                        }
                        if let Ok(mut t) = tel_c.lock() {
                            *t = S1TelemetrySnapshot {
                                active_skill: Some(skill.id.as_str().to_string()),
                                mode,
                                s1_ticks: ticks,
                                s1_mean_latency_us: lat_sum_us / (ticks as f64),
                                s1_max_latency_us: lat_max_us,
                                safety_interventions: safety.interventions(),
                                nmi_count,
                                last_nmi,
                                compiled_skills: compiled_cnt,
                            };
                        }
                    }

                    let elapsed = loop_start.elapsed();
                    if elapsed < period {
                        thread::sleep(period - elapsed);
                    }
                }
            })
            .map_err(|e| WorkspaceError::Store(format!("failed spawning System 1 thread: {e}")))?;

        Ok(System1Handle {
            bank,
            latest_obs,
            latest_action,
            arbitrator,
            telemetry,
            latency_hist,
            nmi_rx: Mutex::new(nmi_rx),
            stop_flag,
            worker: Some(worker),
        })
    }
}

impl System1Handle {
    pub fn update_observation(&self, obs: S1Observation) {
        if let Ok(mut g) = self.latest_obs.lock() {
            *g = Some(obs);
        }
    }

    pub fn latest_action(&self) -> Option<S1ActionOutput> {
        self.latest_action.lock().ok().and_then(|g| g.clone())
    }

    pub fn try_recv_nmi(&self) -> Option<NmiSignal> {
        self.nmi_rx.lock().ok().and_then(|rx| rx.try_recv().ok())
    }

    pub fn recv_nmi_timeout(&self, timeout: Duration) -> Option<NmiSignal> {
        self.nmi_rx
            .lock()
            .ok()
            .and_then(|rx| rx.recv_timeout(timeout).ok())
    }

    /// Atomically installs a newly compiled skill from System 2 (the ONLY write path into S1).
    pub fn install_compiled_skill(&self, skill: CompiledS1Skill, make_active: bool) {
        if let Ok(mut g) = self.bank.write() {
            g.insert_compiled(skill, make_active);
        }
    }

    pub fn active_skill_checksum(&self) -> Option<u64> {
        self.bank
            .read()
            .ok()
            .and_then(|g| g.active().map(|s| s.weights_checksum()))
    }

    /// Copy of the live compiled-skill bank, for persisting what the `M77` reactive runtime loads.
    pub fn bank_snapshot(&self) -> Option<S1SkillBank> {
        self.bank.read().ok().map(|g| g.clone())
    }

    pub fn acknowledge_s2_takeover(&self) {
        if let Ok(mut arb) = self.arbitrator.lock() {
            arb.acknowledge_s2_takeover();
        }
    }

    pub fn hand_back_to_s1(&self) {
        if let Ok(mut arb) = self.arbitrator.lock() {
            arb.hand_back_to_s1();
        }
    }

    /// Compiled-skill tick latency quantile in µs since spawn (`None` before the first tick).
    pub fn latency_quantile_us(&self, q: f64) -> Option<f64> {
        self.latency_hist.lock().ok().and_then(|h| h.quantile_us(q))
    }

    pub fn telemetry(&self) -> S1TelemetrySnapshot {
        self.telemetry
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for System1Handle {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use neuroaxis_core::{LanguageTag, SensoryInput};
    use neuroaxis_memory::seed_english_lexicon;

    use crate::engine::CognitiveEngine;
    use crate::model::{WorkspaceConfig, WorkspaceModel};

    #[test]
    fn latency_histogram_quantiles_ignore_a_single_stall() {
        let mut h = LatencyHistogram::default();
        assert_eq!(h.quantile_us(0.5), None);
        for _ in 0..99 {
            h.record(Duration::from_nanos(2_650));
        }
        h.record(Duration::from_millis(20));
        assert_eq!(h.quantile_us(0.5), Some(2.7));
        assert_eq!(h.quantile_us(0.99), Some(2.7));
        assert_eq!(h.quantile_us(1.0), Some(1000.1), "overflow sentinel");
        assert_eq!(h.quantile_us(f64::NAN), None);
    }

    fn make_corridor_demos(count: usize) -> Vec<S2Demonstration> {
        let mut demos = Vec::with_capacity(count);
        for i in 0..count {
            let mode = i % 4;
            let jitter = ((i % 7) as f32 - 3.0) * 0.02;
            let mut obs = S1Observation {
                goal_distance: 3.0 + jitter,
                ..Default::default()
            };
            let (prim, axes) = match mode {
                0 => {
                    // Clear ahead, goal centered -> MoveForward (0)
                    obs.goal_heading_delta = jitter;
                    (0usize, [0.85, 0.0, 0.0])
                }
                1 => {
                    // Goal on left -> TurnLeft (1)
                    obs.goal_heading_delta = 0.75 + jitter;
                    (1usize, [0.15, 0.75, 0.0])
                }
                2 => {
                    // Goal on right -> TurnRight (2)
                    obs.goal_heading_delta = -0.75 + jitter;
                    (2usize, [0.15, -0.75, 0.0])
                }
                _ => {
                    // Obstacle close ahead -> BackTurn (4)
                    obs.sensor_channels[3] = 0.90 + jitter * 0.5;
                    obs.sensor_channels[4] = 0.88;
                    (4usize, [-0.55, 0.60, 0.0])
                }
            };
            demos.push(S2Demonstration {
                obs,
                primitive_idx: prim,
                axes,
            });
        }
        demos
    }

    #[test]
    fn safety_layer_blocks_frontal_collision_clamps_slew_and_stops_on_overload() {
        let mut safety = SafetyLayer::new(SafetyConfig::default());

        // 1. Slew-rate clamping on sudden jump.
        let clear = S1Observation::default();
        let (_, ax1, int1, reason1) = safety.filter(&clear, MotorActionKind::Approach, [1.0, 0.0, 0.0]);
        assert!(int1);
        assert_eq!(reason1.as_deref(), Some("slew_rate_clamped"));
        assert!((ax1[0] - 0.45).abs() < 1e-5);

        // 2. Frontal collision guard reverses forward velocity and steers away from closer wall.
        let mut wall_left = S1Observation::default();
        wall_left.sensor_channels[3] = 0.92;
        wall_left.sensor_channels[6] = 0.80; // left closer -> steer right (negative yaw)
        let (k2, ax2, int2, reason2) =
            safety.filter(&wall_left, MotorActionKind::Approach, [0.9, 0.0, 0.0]);
        assert!(int2);
        assert_eq!(k2, MotorActionKind::OrientFocus);
        assert_eq!(reason2.as_deref(), Some("frontal_collision_guard"));
        assert!(ax2[0] <= 0.05 && ax2[1] < 0.0);

        // 3. Overload pain forces immediate Rest safe-stop.
        let overload = S1Observation {
            affect_overload_pain: 0.55,
            ..Default::default()
        };
        let (k3, ax3, int3, reason3) =
            safety.filter(&overload, MotorActionKind::Approach, [0.8, 0.2, 0.0]);
        assert!(int3);
        assert_eq!(k3, MotorActionKind::Rest);
        assert_eq!(ax3, [0.0, 0.0, 0.0]);
        assert_eq!(reason3.as_deref(), Some("overload_pain_safe_stop"));
    }

    #[test]
    fn s2_to_s1_compiler_graduates_mastered_skill_and_rejects_noisy_unmastered_data() {
        let demos = make_corridor_demos(120);
        let (skill_opt, rep) = S2ToS1Compiler::compile_skill(
            SkillId::new("drive_corridor"),
            &demos,
            0.90,
            120,
            0.025,
            10,
        )
        .expect("compile clean demos");
        assert!(
            rep.graduated && skill_opt.is_some() && rep.val_agreement >= 0.95,
            "expected clean corridor skill to graduate >= 95%, got {rep:?}"
        );

        // Pure random conflicting labels for identical observations must NOT graduate.
        let mut noisy = Vec::new();
        for i in 0..40 {
            noisy.push(S2Demonstration {
                obs: S1Observation::default(),
                primitive_idx: i % 5,
                axes: [0.0, 0.0, 0.0],
            });
        }
        let (noisy_opt, noisy_rep) = S2ToS1Compiler::compile_skill(
            SkillId::new("unmastered"),
            &noisy,
            0.90,
            40,
            0.02,
            11,
        )
        .expect("compile noisy");
        assert!(!noisy_rep.graduated && noisy_opt.is_none());
    }

    #[test]
    fn compiled_s1_skill_is_strictly_read_only_across_500_ticks() {
        let demos = make_corridor_demos(80);
        let (skill_opt, _) = S2ToS1Compiler::compile_skill(
            SkillId::new("drive_corridor"),
            &demos,
            0.90,
            100,
            0.025,
            1,
        )
        .expect("compile");
        let skill = skill_opt.expect("graduated");
        let hash_before = skill.weights_checksum();

        let t0 = Instant::now();
        for i in 0..500 {
            let _ = skill.infer(&demos[i % demos.len()].obs);
        }
        let mean_us = (t0.elapsed().as_secs_f64() * 1e6) / 500.0;
        assert_eq!(hash_before, skill.weights_checksum(), "S1 weights must never mutate");
        assert!(mean_us < 200.0, "expected S1 infer < 200 us, got {mean_us:.2} us");
    }

    #[test]
    fn metacognitive_arbitrator_fires_nmi_on_pain_overload_entropy_surprise_and_safety_loop() {
        let mut arb = MetacognitiveArbitrator::new(ArbitratorConfig::default());
        let base_obs = S1Observation::default();
        let base_act = S1ActionOutput {
            axes: [0.5, 0.0, 0.0],
            kind: MotorActionKind::Approach,
            chosen_primitive_idx: 0,
            confidence: 0.92,
            entropy: 0.25,
            skill_id: SkillId::new("drive"),
            safety_intervened: false,
            safety_reason: None,
            latency_us: 10,
        };
        assert!(arb.evaluate(&base_obs, &base_act, 1).is_none());
        assert_eq!(arb.mode(), ArbitratorMode::System1Autonomic);

        // Pain spike
        let pain_obs = S1Observation {
            affect_pain: 0.9,
            ..base_obs
        };
        let nmi_p = arb.evaluate(&pain_obs, &base_act, 2).expect("pain nmi");
        assert_eq!(nmi_p.reason, NmiReason::PainSpike);
        assert_eq!(arb.mode(), ArbitratorMode::HandoverPending);
        arb.acknowledge_s2_takeover();
        assert_eq!(arb.mode(), ArbitratorMode::System2Deliberate);
        arb.hand_back_to_s1();
        assert_eq!(arb.mode(), ArbitratorMode::System1Autonomic);

        // Overload pain
        let ov_obs = S1Observation {
            affect_overload_pain: 0.45,
            ..base_obs
        };
        assert_eq!(
            arb.evaluate(&ov_obs, &base_act, 3).expect("ov").reason,
            NmiReason::OverloadPain
        );
        arb.hand_back_to_s1();

        // High entropy
        let mut ent_act = base_act.clone();
        ent_act.entropy = 1.45;
        assert_eq!(
            arb.evaluate(&base_obs, &ent_act, 4).expect("ent").reason,
            NmiReason::HighPolicyEntropy
        );
        arb.hand_back_to_s1();

        // Prediction surprise
        let surp_obs = S1Observation {
            prediction_surprise: 1.8,
            ..base_obs
        };
        assert_eq!(
            arb.evaluate(&surp_obs, &base_act, 5).expect("surp").reason,
            NmiReason::PredictionSurpriseSpike
        );
        arb.hand_back_to_s1();

        // Sustained safety loop (3 ticks)
        let mut saf_act = base_act;
        saf_act.safety_intervened = true;
        assert!(arb.evaluate(&base_obs, &saf_act, 6).is_none());
        assert!(arb.evaluate(&base_obs, &saf_act, 7).is_none());
        assert_eq!(
            arb.evaluate(&base_obs, &saf_act, 8).expect("safety loop").reason,
            NmiReason::SafetyOverrideSustained
        );
    }

    #[test]
    fn s1_skill_bank_json_roundtrip_preserves_exact_inference_parity() {
        let demos = make_corridor_demos(60);
        let (skill_opt, _) = S2ToS1Compiler::compile_skill(
            SkillId::new("drive_corridor"),
            &demos,
            0.90,
            100,
            0.025,
            5,
        )
        .expect("compile");
        let skill = skill_opt.expect("graduated");
        let mut bank = S1SkillBank::new();
        bank.insert_compiled(skill.clone(), true);

        let tmp = std::env::temp_dir().join(format!("neuroaxis_s1_bank_{}.json", std::process::id()));
        bank.save_json(&tmp).expect("save bank");
        let reloaded = S1SkillBank::load_json(&tmp).expect("load bank");
        let _ = fs::remove_file(&tmp);

        let s2 = reloaded.active().expect("active skill");
        assert_eq!(skill.weights_checksum(), s2.weights_checksum());
        let (c1, p1, a1, _, _) = skill.infer(&demos[0].obs);
        let (c2, p2, a2, _, _) = s2.infer(&demos[0].obs);
        assert_eq!(c1, c2);
        for i in 0..S1_NUM_PRIMITIVES {
            assert!((p1[i] - p2[i]).abs() < 1e-6);
        }
        for i in 0..3 {
            assert!((a1[i] - a2[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn parallel_s1_driving_while_s2_thinks_and_preempts_on_nmi() {
        let demos = make_corridor_demos(80);
        let (skill_opt, _) = S2ToS1Compiler::compile_skill(
            SkillId::new("drive_corridor"),
            &demos,
            0.90,
            100,
            0.025,
            1,
        )
        .expect("compile");
        let skill = skill_opt.expect("graduated");
        let expected_hash = skill.weights_checksum();

        let mut bank = S1SkillBank::new();
        bank.insert_compiled(skill, true);
        let mut s1 = System1Runtime::spawn(
            bank,
            SafetyConfig::default(),
            ArbitratorConfig::default(),
            200.0,
        )
        .expect("spawn S1");
        s1.update_observation(demos[0].obs);

        // Simultaneously run System 2 (CognitiveEngine) on unrelated language reasoning.
        let device = Device::flex();
        device.seed(42);
        let ws_cfg = WorkspaceConfig {
            num_slots: 4,
            dim: 32,
            memory_decay: 0.05,
            ..Default::default()
        };
        let mem = seed_english_lexicon(32);
        let mut s2_engine = CognitiveEngine::new(WorkspaceModel::new(&ws_cfg, &device), mem, ws_cfg, device);
        let en = LanguageTag::en();
        for text in [
            "traveler walk toward forest",
            "what is forest?",
            "river has water",
        ] {
            let _ = s2_engine
                .step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: text.to_string(),
                })
                .expect("s2 step");
            thread::sleep(Duration::from_millis(15));
        }

        let tel_mid = s1.telemetry();
        assert!(tel_mid.s1_ticks >= 5, "S1 must tick concurrently while S2 thinks: {tel_mid:?}");
        assert!(tel_mid.s1_max_latency_us < 5000, "S1 latency must stay bounded: {tel_mid:?}");
        assert_eq!(s1.active_skill_checksum(), Some(expected_hash));

        // Inject sudden pain spike -> Arbitrator must preempt S2 via NMI immediately.
        let mut pain_obs = demos[0].obs;
        pain_obs.affect_pain = 1.1;
        s1.update_observation(pain_obs);
        let nmi = s1
            .recv_nmi_timeout(Duration::from_millis(250))
            .expect("expected NMI preemption on pain spike");
        assert_eq!(nmi.reason, NmiReason::PainSpike);
        s1.acknowledge_s2_takeover();
        s1.stop();
    }
}
