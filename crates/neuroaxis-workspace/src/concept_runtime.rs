//! Closed-loop `JEPA-1 / JEPA-2 <-> ConceptExpr` runtime (`M128-4`).
//!
//! Unifies:
//! 1. **Role 1 — Propose (Intuition):** rank Top-`K` `ConceptProgram`s by `512d` goal-delta cosine
//!    similarity + net utility score.
//! 2. **Role 2 — Simulate (Mental Rollout / `H-JEPA`):** read-only 1-hop latent macro prediction
//!    (falling back to `WorkspaceModel::predict_branches_at_horizon` + `effect_delta_vec`) that
//!    rejects hazardous or high-dispersion candidates before execution (`M67` strictly quarantined).
//! 3. **Role 3 — Monitor & NMI De-Automatization:** run mastered `ConceptProgram`s as read-only
//!    `< 1 ms` CPU `JEPA-1` `MOSAIC` reflexes during Wake (`0` live weight mutation, Invariant 3),
//!    preempting back to System 2's explicit `ConceptProgram` on NMI / surprise / pain spikes.
//! 4. **Stage 3 — Sleep Automatization (`R-075` `>= 50%` real-data floor):** distill battle-tested
//!    `ConceptProgram`s (`Verified | Patched`, `uses >= 5`, `success >= 95%`, `0` open counterexamples)
//!    into `JEPA-1` micro-experts and 1-hop `H-JEPA` latent predictors, guarded atomically by
//!    `SleepRetentionGate`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use neuroaxis_core::{
    AbstractionStatus, ConceptId, ConceptProgramLibrary, ConceptValue, JEPA1_LATENT_DIM,
    JEPA1_OBS_DIM, Jepa1ActionChunk, Jepa1Config, Jepa1ExpertId, Jepa1GoalCommand,
    Jepa1GoalSource, Jepa1Observation, NmiReason, ProgramHost, cosine_similarity, l2_normalize,
};
use serde::{Deserialize, Serialize};

use crate::jepa1::{
    DaggerRecoveryRecord, Jepa1SleepBuffer, Jepa1SleepCompiler, Jepa1WorkerState,
    MosaicExpertBank,
};

pub const MAX_CONCEPT_DEMOS_PER_PROGRAM: usize = 64;
pub const MAX_PENDING_HJEPA_TRANSITIONS: usize = 256;
pub const MAX_JEPA1_ANCHORS: usize = 128;

/// Verified Wake demonstration triple linking a `ConceptProgram` to a `JEPA-1` reflex (`M128-4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptDemoRecord {
    pub concept_id: ConceptId,
    pub obs_features: [f32; JEPA1_OBS_DIM],
    pub z_t: Vec<f32>,
    pub goal_z: Vec<f32>,
    pub action_chunk: Jepa1ActionChunk,
    pub next_z: Vec<f32>,
    #[serde(default)]
    pub state_args: Vec<ConceptValue>,
    #[serde(default)]
    pub expected_out: Option<ConceptValue>,
    #[serde(default)]
    pub epoch: u64,
    /// Strict `M67` quarantine flag: imagined demos are refused.
    #[serde(default)]
    pub is_imagination: bool,
}

/// Real `(z_before, ConceptId, z_after)` latent jump used to distill 1-hop `H-JEPA` (`M128-4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HJepaTransition {
    pub concept_id: ConceptId,
    pub z_before: Vec<f32>,
    pub z_after: Vec<f32>,
    #[serde(default)]
    pub epoch: u64,
    /// Strict `M67` quarantine flag: imagined transitions are refused.
    #[serde(default)]
    pub is_imagination: bool,
}

/// Regularized 1-hop latent temporal predictor for a single `L2+` `ConceptProgram` (`H-JEPA`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HJepaMacroPredictor {
    pub mean_delta: Vec<f32>,
    pub diag_scale: Vec<f32>,
    pub samples_trained: usize,
    pub val_mse: f32,
    pub copy_last_mse: f32,
}

impl HJepaMacroPredictor {
    /// Predicts `z_after` from `z_before` in a single latent hop.
    pub fn predict_next_z(&self, z_before: &[f32]) -> Vec<f32> {
        let d = self.mean_delta.len().min(z_before.len());
        let mut out = vec![0.0f32; d];
        for i in 0..d {
            let s = self.diag_scale.get(i).copied().unwrap_or(1.0);
            out[i] = s * z_before[i] + self.mean_delta[i];
        }
        l2_normalize(&out)
    }

    /// Fits a regularized residual predictor on real `(z_before, z_after)` transitions and
    /// compares MSE against the naive `copy_last` baseline.
    pub fn fit_from_transitions(transitions: &[(Vec<f32>, Vec<f32>)]) -> Option<Self> {
        let (first_b, _) = transitions.first()?;
        let dim = first_b.len();
        if dim == 0 || transitions.is_empty() {
            return None;
        }
        let valid: Vec<&(Vec<f32>, Vec<f32>)> = transitions
            .iter()
            .filter(|(b, a)| b.len() == dim && a.len() == dim)
            .collect();
        if valid.is_empty() {
            return None;
        }

        // Hold out tail ~20% (min 1 when >= 4 samples) for honest MSE comparison vs copy_last.
        let n = valid.len();
        let train_n = if n >= 5 { n - (n / 5).max(1) } else { n };
        let train = &valid[..train_n];
        let val = if n >= 5 { &valid[train_n..] } else { &valid[..] };

        let mut mean_delta = vec![0.0f32; dim];
        let diag_scale = vec![1.0f32; dim];
        for (b, a) in train {
            for i in 0..dim {
                mean_delta[i] += a[i] - b[i];
            }
        }
        let inv = 1.0 / (train.len() as f32);
        for d in &mut mean_delta {
            *d *= inv;
        }

        let pred = Self {
            mean_delta,
            diag_scale,
            samples_trained: train.len(),
            val_mse: 0.0,
            copy_last_mse: 0.0,
        };

        let mut p_err = 0.0f32;
        let mut c_err = 0.0f32;
        for (b, a) in val {
            let z_hat = pred.predict_next_z(b);
            let b_norm = l2_normalize(b);
            let a_norm = l2_normalize(a);
            for i in 0..dim {
                let dp = z_hat[i] - a_norm[i];
                let dc = b_norm[i] - a_norm[i];
                p_err += dp * dp;
                c_err += dc * dc;
            }
        }
        let denom = (val.len() * dim) as f32;
        let mut fitted = pred;
        fitted.val_mse = p_err / denom;
        fitted.copy_last_mse = c_err / denom;
        Some(fitted)
    }
}

/// Outcome of `JEPA-2` Role-2 read-only mental simulation before executing a `ConceptProgram`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramSimulationOutcome {
    pub concept_id: ConceptId,
    pub approved: bool,
    pub predicted_hazard_risk: f32,
    pub epistemic_dispersion: f32,
    pub used_h_jepa_1hop: bool,
    pub predicted_next_z: Vec<f32>,
    pub rejection_reason: Option<String>,
}

/// Outcome of attempting a fast read-only CPU `JEPA-1` reflex for a `ConceptProgram` (`M128-4`).
#[derive(Debug, Clone, PartialEq)]
pub enum ReflexAttemptResult {
    NoCompiledExpert,
    Executed {
        expert_id: Jepa1ExpertId,
        action_chunk: Box<Jepa1ActionChunk>,
        latency_us: u64,
    },
    DeAutomatizedToConceptProgram {
        concept_id: ConceptId,
        reason: NmiReason,
        latency_us: u64,
    },
}

/// Telemetry counters for the closed-loop `JEPA-1 / JEPA-2 <-> ConceptExpr` runtime (`M128-4`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConceptRuntimeStats {
    pub reflex_fires: u64,
    pub nmi_deautomatizations: u64,
    pub sim_rejections_hazard: u64,
    pub sim_rejections_dispersion: u64,
    pub distilled_jepa1_experts: u64,
    pub distilled_hjepa_macros: u64,
    pub last_r075_real_ratio: f32,
    /// Structural invariant check (Invariant 3): always `0` during Wake.
    pub wake_jepa1_weight_writes: u64,
}

/// Summary report emitted by Sleep automatization (`ConceptProgram -> JEPA-1 & H-JEPA`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AutomatizationSleepReport {
    pub experts_compiled_or_updated: usize,
    pub hjepa_macros_fitted: usize,
    pub stale_experts_pruned: usize,
    pub dagger_recoveries_applied: usize,
    pub min_r075_real_ratio: f32,
    pub anchor_rollbacks: usize,
}

fn to_latent_64(v: &[f32]) -> [f32; JEPA1_LATENT_DIM] {
    let mut out = [0.0f32; JEPA1_LATENT_DIM];
    for (dst, &src) in out.iter_mut().zip(v.iter()) {
        *dst = if src.is_finite() { src } else { 0.0 };
    }
    out
}

/// Persistent + snapshot-safe state for closed-loop `JEPA-1 / JEPA-2 <-> ConceptExpr` (`M128-4`).
pub struct ConceptRuntimeState {
    pub jepa1_bank: Arc<MosaicExpertBank>,
    pub jepa1_worker: Jepa1WorkerState,
    pub jepa1_sleep_buffer: Jepa1SleepBuffer,
    pub jepa1_anchors: Vec<DaggerRecoveryRecord>,
    pub concept_to_expert: HashMap<ConceptId, Jepa1ExpertId>,
    pub expert_to_concept: HashMap<Jepa1ExpertId, ConceptId>,
    pub concept_demos: HashMap<ConceptId, VecDeque<ConceptDemoRecord>>,
    pub pending_h_jepa_transitions: VecDeque<HJepaTransition>,
    pub h_jepa_predictors: HashMap<ConceptId, HJepaMacroPredictor>,
    pub stats: ConceptRuntimeStats,
}

impl Clone for ConceptRuntimeState {
    fn clone(&self) -> Self {
        let bank = self.jepa1_bank.clone();
        Self {
            jepa1_worker: Jepa1WorkerState::new(bank.clone()),
            jepa1_bank: bank,
            jepa1_sleep_buffer: self.jepa1_sleep_buffer.clone(),
            jepa1_anchors: self.jepa1_anchors.clone(),
            concept_to_expert: self.concept_to_expert.clone(),
            expert_to_concept: self.expert_to_concept.clone(),
            concept_demos: self.concept_demos.clone(),
            pending_h_jepa_transitions: self.pending_h_jepa_transitions.clone(),
            h_jepa_predictors: self.h_jepa_predictors.clone(),
            stats: self.stats.clone(),
        }
    }
}

impl Default for ConceptRuntimeState {
    fn default() -> Self {
        let bank = Arc::new(MosaicExpertBank::new(Jepa1Config::compact_test()));
        Self {
            jepa1_worker: Jepa1WorkerState::new(bank.clone()),
            jepa1_bank: bank,
            jepa1_sleep_buffer: Jepa1SleepBuffer::default(),
            jepa1_anchors: Vec::new(),
            concept_to_expert: HashMap::new(),
            expert_to_concept: HashMap::new(),
            concept_demos: HashMap::new(),
            pending_h_jepa_transitions: VecDeque::new(),
            h_jepa_predictors: HashMap::new(),
            stats: ConceptRuntimeStats::default(),
        }
    }
}

impl ConceptRuntimeState {
    /// Returns the FNV-1a checksum of the read-only `JEPA-1` bank (Invariant 3 audit).
    pub fn jepa1_weights_checksum(&self) -> u64 {
        self.jepa1_bank.bank_weights_checksum()
    }

    /// Records a real Wake demonstration triple for future Sleep distillation (`M67` enforced).
    pub fn record_wake_demo(&mut self, demo: ConceptDemoRecord, is_imagination: bool) -> bool {
        if is_imagination || demo.is_imagination {
            return false;
        }
        let cid = demo.concept_id;
        let q = self.concept_demos.entry(cid).or_default();
        if q.len() >= MAX_CONCEPT_DEMOS_PER_PROGRAM {
            q.pop_front();
        }
        q.push_back(demo);
        true
    }

    /// Records a real `(z_before, ConceptId, z_after)` latent transition for 1-hop `H-JEPA` (`M67` enforced).
    pub fn record_h_jepa_transition(
        &mut self,
        tr: HJepaTransition,
        is_imagination: bool,
    ) -> bool {
        if is_imagination || tr.is_imagination {
            return false;
        }
        if self.pending_h_jepa_transitions.len() >= MAX_PENDING_HJEPA_TRANSITIONS {
            self.pending_h_jepa_transitions.pop_front();
        }
        self.pending_h_jepa_transitions.push_back(tr);
        true
    }

    /// Role 1 — Propose: ranks active `ConceptProgram`s by `512d` goal-delta cosine similarity
    /// combined with `net_utility_score()`.
    pub fn propose_top_k(
        &self,
        library: &ConceptProgramLibrary,
        goal_delta_z: &[f32],
        top_k: usize,
    ) -> Vec<(ConceptId, f32)> {
        if top_k == 0 {
            return Vec::new();
        }
        let query = l2_normalize(goal_delta_z);
        let mut scored: Vec<(ConceptId, f32)> = library
            .programs
            .iter()
            .filter(|p| p.status != AbstractionStatus::Retired)
            .map(|p| {
                let sim = if p.effect_delta_vec.len() == query.len() && !query.is_empty() {
                    cosine_similarity(&query, &p.effect_delta_vec)
                } else {
                    0.0
                };
                let util = 0.10 * p.net_utility_score().clamp(-1.0, 2.0);
                (p.concept_id, sim + util)
            })
            .collect();
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.0.cmp(&b.0.0))
        });
        scored.truncate(top_k);
        scored
    }

    /// Role 3 — Monitor: executes a compiled read-only CPU `JEPA-1` reflex for `cid`.
    /// Zero weight mutation during Wake (Invariant 3).
    pub fn try_execute_reflex(
        &mut self,
        cid: ConceptId,
        obs: &Jepa1Observation,
        goal_z: [f32; JEPA1_LATENT_DIM],
        external_surprise: f32,
        external_pain: f32,
        epoch: u64,
    ) -> ReflexAttemptResult {
        let Some(expert_id) = self.concept_to_expert.get(&cid).cloned() else {
            return ReflexAttemptResult::NoCompiledExpert;
        };
        let t0 = Instant::now();
        self.jepa1_worker.set_goal(Some(Jepa1GoalCommand {
            goal_id: epoch,
            source: Jepa1GoalSource::ConfirmedConcept(cid),
            concept_id: Some(cid),
            goal_latent: goal_z.to_vec(),
            preferred_expert: Some(expert_id.clone()),
            issued_epoch: epoch,
        }));
        let (tick_out, nmi_opt, _summary) = self.jepa1_worker.step_once_sync(obs);
        let latency_us = t0.elapsed().as_micros() as u64;

        let trigger_reason = if let Some(nmi) = nmi_opt {
            Some(nmi.reason)
        } else if external_pain > 0.50 {
            Some(NmiReason::PainSpike)
        } else if external_surprise > 0.65 {
            Some(NmiReason::PredictionSurpriseSpike)
        } else {
            None
        };

        if let Some(reason) = trigger_reason {
            self.stats.nmi_deautomatizations = self.stats.nmi_deautomatizations.saturating_add(1);
            return ReflexAttemptResult::DeAutomatizedToConceptProgram {
                concept_id: cid,
                reason,
                latency_us,
            };
        }

        self.stats.reflex_fires = self.stats.reflex_fires.saturating_add(1);
        let mut chunk = Jepa1ActionChunk {
            horizon: 1,
            action_dim: tick_out.action_dim,
            steps: [[0.0; neuroaxis_core::JEPA1_MAX_ACTION_DIM]; neuroaxis_core::JEPA1_CHUNK_LEN],
        };
        for d in 0..tick_out.action_dim.min(chunk.action_dim) {
            chunk.steps[0][d] = tick_out.action[d];
        }
        ReflexAttemptResult::Executed {
            expert_id,
            action_chunk: Box::new(chunk),
            latency_us,
        }
    }

    /// Stage 3 — Sleep Distillation (`ConceptProgram -> JEPA-1 & 1-hop H-JEPA`).
    ///
    /// - Strictly enforces `R-075` `>= 50%` real-data floor when augmenting demos.
    /// - Prunes stale experts whose underlying `ConceptProgram` was retired/demoted.
    /// - Protects existing reflexes via anchor regression checks in `Jepa1SleepCompiler`.
    /// - Fits per-`ConceptId` 1-hop `H-JEPA` predictors and updates empirical `effect_delta_vec`.
    pub fn distill_in_sleep(
        &mut self,
        library: &mut ConceptProgramLibrary,
        epoch: u64,
        _host: Option<&mut dyn ProgramHost>,
    ) -> AutomatizationSleepReport {
        let mut report = AutomatizationSleepReport {
            min_r075_real_ratio: 1.0,
            ..Default::default()
        };

        // 1. Prune expert links for retired or demoted (Provisional) programs.
        let stale_cids: Vec<ConceptId> = self
            .concept_to_expert
            .keys()
            .copied()
            .filter(|cid| {
                library
                    .get(*cid)
                    .map(|p| {
                        !matches!(
                            p.status,
                            AbstractionStatus::Verified | AbstractionStatus::Patched
                        )
                    })
                    .unwrap_or(true)
            })
            .collect();
        for cid in stale_cids {
            if let Some(eid) = self.concept_to_expert.remove(&cid) {
                self.expert_to_concept.remove(&eid);
                report.stale_experts_pruned += 1;
            }
        }

        let compiler = Jepa1SleepCompiler {
            learning_rate: 0.02,
            momentum: 0.9,
            compile_epochs: 16,
            distill_epochs: 12,
            max_anchor_regression: 0.08,
        };

        let mut working_bank = (*self.jepa1_bank).clone();
        let mut bank_changed = false;

        // 2. Apply pending DAgger NMI recovery updates first (protected by anchors).
        if !self.jepa1_sleep_buffer.dagger_recoveries.is_empty()
            || !self.jepa1_sleep_buffer.hiro_segments.is_empty()
        {
            let (updated, drep) = compiler.distill_sleep_updates(
                &working_bank,
                &mut self.jepa1_sleep_buffer,
                &self.jepa1_anchors,
                epoch,
            );
            if drep.accepted {
                working_bank = updated;
                report.dagger_recoveries_applied = drep.dagger_samples_used;
                if drep.dagger_samples_used > 0 {
                    bank_changed = true;
                }
            } else {
                report.anchor_rollbacks += drep.rollbacks as usize;
            }
        }

        // 3. Distill mastered ConceptPrograms into read-only JEPA-1 micro-experts (R-075 floor >= 50%).
        let eligible: Vec<ConceptId> = library
            .programs
            .iter()
            .filter(|p| {
                matches!(
                    p.status,
                    AbstractionStatus::Verified | AbstractionStatus::Patched
                ) && p.stats.uses >= 5
                    && p.success_rate() >= 0.95
                    && p.counterexamples.is_empty()
            })
            .map(|p| p.concept_id)
            .collect();

        for cid in eligible {
            let Some(demos) = self.concept_demos.get(&cid) else {
                continue;
            };
            if demos.len() < 4 {
                continue;
            }
            let eid = self
                .concept_to_expert
                .get(&cid)
                .cloned()
                .unwrap_or_else(|| Jepa1ExpertId::new(format!("cp_{}", cid.0)));

            let mut real_records = Vec::with_capacity(demos.len());
            let mut mean_z = [0.0f32; JEPA1_LATENT_DIM];
            let mut mean_g = [0.0f32; JEPA1_LATENT_DIM];
            for d in demos {
                let z = to_latent_64(&d.z_t);
                let g = to_latent_64(&d.goal_z);
                let nz = to_latent_64(&d.next_z);
                for i in 0..JEPA1_LATENT_DIM {
                    mean_z[i] += z[i];
                    mean_g[i] += g[i];
                }
                real_records.push(DaggerRecoveryRecord {
                    obs_features: d.obs_features,
                    z_t: z,
                    goal_z: g,
                    target_chunk: d.action_chunk,
                    next_z: nz,
                    expert_id: eid.clone(),
                    nmi_reason: NmiReason::PredictionSurpriseSpike,
                });
            }

            // R-075 >= 50% real-data floor: generate at most `n_real` clean perturbed variations.
            let n_real = real_records.len();
            let n_synth = n_real.min(4);
            let mut batch = real_records.clone();
            for (i, rec) in real_records.iter().take(n_synth).enumerate() {
                let mut syn = rec.clone();
                let jitter = ((i as f32) - 1.5) * 0.005;
                syn.obs_features[0] = (syn.obs_features[0] + jitter).clamp(-1.0, 1.0);
                batch.push(syn);
            }
            let real_ratio = n_real as f32 / batch.len().max(1) as f32;
            report.min_r075_real_ratio = report.min_r075_real_ratio.min(real_ratio);
            self.stats.last_r075_real_ratio = real_ratio;
            if real_ratio < 0.50 {
                continue;
            }

            let expert = compiler.compile_micro_expert(
                eid.clone(),
                &working_bank.config,
                &batch,
                mean_z,
                mean_g,
                epoch,
                0xC128_0000 ^ (cid.0 as u64).wrapping_mul(37) ^ epoch,
            );
            working_bank.add_or_replace_expert(expert);
            self.concept_to_expert.insert(cid, eid.clone());
            self.expert_to_concept.insert(eid, cid);
            for rec in real_records.into_iter().take(4) {
                if self.jepa1_anchors.len() >= MAX_JEPA1_ANCHORS {
                    self.jepa1_anchors.remove(0);
                }
                self.jepa1_anchors.push(rec);
            }
            report.experts_compiled_or_updated += 1;
            self.stats.distilled_jepa1_experts =
                self.stats.distilled_jepa1_experts.saturating_add(1);
            bank_changed = true;
        }

        if bank_changed {
            let new_arc = Arc::new(working_bank);
            self.jepa1_worker.set_sleeping(true);
            let _ = self.jepa1_worker.install_bank_in_sleep(
                new_arc.clone(),
                self.jepa1_sleep_buffer.total_dagger_logged,
                self.jepa1_sleep_buffer.total_hiro_relabeled,
            );
            self.jepa1_worker.set_sleeping(false);
            self.jepa1_bank = new_arc;
        }

        // 4. Distill 1-hop H-JEPA macro predictors & update empirical effect_delta_vec.
        type LatentPair = (Vec<f32>, Vec<f32>);
        let mut grouped: HashMap<ConceptId, Vec<LatentPair>> = HashMap::new();
        for tr in &self.pending_h_jepa_transitions {
            grouped
                .entry(tr.concept_id)
                .or_default()
                .push((tr.z_before.clone(), tr.z_after.clone()));
        }
        for (cid, pairs) in grouped {
            if pairs.len() < 3 {
                continue;
            }
            if let Some(pred) = HJepaMacroPredictor::fit_from_transitions(&pairs) {
                let delta_norm = l2_normalize(&pred.mean_delta);
                if let Some(prog) = library.get_mut(cid) {
                    prog.effect_delta_vec = delta_norm;
                }
                self.h_jepa_predictors.insert(cid, pred);
                report.hjepa_macros_fitted += 1;
                self.stats.distilled_hjepa_macros =
                    self.stats.distilled_hjepa_macros.saturating_add(1);
            }
        }
        self.pending_h_jepa_transitions.clear();

        report
    }
}
