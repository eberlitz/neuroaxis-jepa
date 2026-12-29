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

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use neuroaxis_core::{
    AbstractionStatus, ConceptId, ConceptProgramLibrary, ConceptValue, JEPA1_LATENT_DIM,
    JEPA1_OBS_DIM, Jepa1ActionChunk, Jepa1Config, Jepa1ExpertId, Jepa1GoalCommand,
    Jepa1GoalSource, Jepa1Observation, NmiReason, ProgramHost, cosine_similarity, l2_normalize,
};
use neuroaxis_memory::{AssociativeMemory, HopfieldRetrievalResult};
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
    pub program_proposer: JepaProgramProposer,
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
            program_proposer: self.program_proposer.clone(),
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
            program_proposer: JepaProgramProposer::new(neuroaxis_core::DEFAULT_CONCEPT_DIM, 96, 129),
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

    /// Selects a compiled read-only CPU `JEPA-1` reflex ONLY when `frame_emb` / `obs` is
    /// in-distribution for that expert (`M140-4`, replacing `.concept_to_expert.keys().min()`).
    pub fn select_in_distribution_reflex(
        &self,
        library: &ConceptProgramLibrary,
        memory: &AssociativeMemory,
        frame_emb: &[f32],
        obs: &Jepa1Observation,
        min_proposer_cos: f32,
        min_expert_cos: f32,
    ) -> Option<(ConceptId, f32)> {
        if self.concept_to_expert.is_empty() {
            return None;
        }
        let f_norm = l2_normalize(frame_emb);
        let frame_z64 = to_latent_64(&f_norm);
        let obs_z = crate::jepa1::encode_obs_to_latent(obs);
        let mut pairs: Vec<(ConceptId, &Jepa1ExpertId)> = self
            .concept_to_expert
            .iter()
            .map(|(&cid, eid)| (cid, eid))
            .collect();
        pairs.sort_by_key(|(cid, _)| cid.0);

        let mut best: Option<(ConceptId, f32)> = None;
        for (cid, eid) in pairs {
            let mut prop_sim = -1.0f32;
            if let Some(prog) = library.get(cid) {
                if prog.effect_delta_vec.len() == f_norm.len() && !f_norm.is_empty() {
                    prop_sim = prop_sim.max(cosine_similarity(&f_norm, &prog.effect_delta_vec));
                }
            }
            if let Some(emb) = memory.concept_embedding(cid) {
                if emb.len() == f_norm.len() && !f_norm.is_empty() {
                    prop_sim = prop_sim.max(cosine_similarity(&f_norm, emb));
                }
            }
            let mut expert_sim = -1.0f32;
            if let Some(exp) = self.jepa1_bank.experts.iter().find(|e| &e.id == eid) {
                if exp.prototype_z.len() == JEPA1_LATENT_DIM {
                    let s_obs = cosine_sim_slice(&obs_z, &exp.prototype_z);
                    let s_frm = cosine_sim_slice(&frame_z64, &exp.prototype_z);
                    expert_sim = s_obs.max(s_frm);
                }
            }
            if prop_sim >= min_proposer_cos || expert_sim >= min_expert_cos {
                let score = prop_sim.max(expert_sim);
                if best.is_none_or(|(_, bs)| score > bs) {
                    best = Some((cid, score));
                }
            }
        }
        best
    }

    /// Logs a DAgger recovery record when a live `JEPA-1` reflex de-automatizes via NMI (`M140-4`).
    pub fn record_nmi_dagger_sample(
        &mut self,
        concept_id: ConceptId,
        obs: &Jepa1Observation,
        goal_z: [f32; JEPA1_LATENT_DIM],
        reason: NmiReason,
    ) {
        let Some(expert_id) = self.concept_to_expert.get(&concept_id).cloned() else {
            return;
        };
        let z_t = crate::jepa1::encode_obs_to_latent(obs);
        self.jepa1_sleep_buffer.record_dagger_recovery(DaggerRecoveryRecord {
            obs_features: obs.sanitized_features(),
            z_t,
            goal_z,
            target_chunk: Jepa1ActionChunk {
                horizon: 1,
                action_dim: self.jepa1_bank.config.action_dim.clamp(1, neuroaxis_core::JEPA1_MAX_ACTION_DIM),
                steps: [[0.0; neuroaxis_core::JEPA1_MAX_ACTION_DIM]; neuroaxis_core::JEPA1_CHUNK_LEN],
            },
            next_z: z_t,
            expert_id,
            nmi_reason: reason,
        });
    }

    /// Remaps `from -> to` across compiled expert mappings, buffered demos, and H-JEPA predictors
    /// when `unify_concepts_in_sleep` merges an invented abstraction into a named concept (`M137`).
    pub fn remap_concept_id(&mut self, from: ConceptId, to: ConceptId) {
        if from == to {
            return;
        }
        if let Some(expert_id) = self.concept_to_expert.remove(&from) {
            self.concept_to_expert.entry(to).or_insert(expert_id.clone());
            self.expert_to_concept.insert(expert_id, to);
        }
        if let Some(mut demos) = self.concept_demos.remove(&from) {
            for d in &mut demos {
                if d.concept_id == from {
                    d.concept_id = to;
                }
            }
            let target = self.concept_demos.entry(to).or_default();
            for d in demos {
                target.push_back(d);
            }
        }
        for tr in &mut self.pending_h_jepa_transitions {
            if tr.concept_id == from {
                tr.concept_id = to;
            }
        }
        if let Some(pred) = self.h_jepa_predictors.remove(&from) {
            self.h_jepa_predictors.entry(to).or_insert(pred);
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

// ---------------------------------------------------------------------------
// M129-3: Trainable Pure-Rust JEPA-2 Neural Program Proposer (`BUSTLE` R-294)
// ---------------------------------------------------------------------------

#[inline]
fn proposer_sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-clamped).exp())
}

#[inline]
fn proposer_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn proposer_rand_sym(state: &mut u64, scale: f32) -> f32 {
    let u = ((proposer_splitmix64(state) >> 40) as f32) / ((1u64 << 24) as f32);
    (u * 2.0 - 1.0) * scale
}

/// Pure-Rust CPU neural program proposer (`M129-3`, `R-294`/`R-295`).
///
/// Uses a `512 -> hidden -> concept logits` trunk for task-level concept proposal and a
/// decoupled `96 -> 32 -> 1` value MLP for fast zero-BFS intermediate state scoring.
/// Strictly trained on Wake-only real traces (`M67` safe), supports dynamic
/// `ensure_concept(cid)` growth for Sleep-invented `L1`/`L2`/`L3+` abstractions, and
fn default_proposer_one() -> f32 {
    1.0
}

fn default_ood_floor() -> f32 {
    0.38
}

fn default_ood_ceil() -> f32 {
    0.78
}

fn cosine_sim_slice(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-8 { 0.0 } else { dot / denom }
}

/// serializes cleanly via CBOR v4.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JepaProgramProposer {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub concept_ids: Vec<ConceptId>,
    pub concept_index: HashMap<ConceptId, usize>,
    pub w_prop: Vec<f32>,
    pub b_prop: Vec<f32>,
    #[serde(default)]
    pub val_input_dim: usize,
    #[serde(default)]
    pub val_hidden_dim: usize,
    #[serde(default)]
    pub w_val1: Vec<f32>,
    #[serde(default)]
    pub b_val1: Vec<f32>,
    #[serde(default)]
    pub w_val2: Vec<f32>,
    #[serde(default)]
    pub b_val2: f32,
    #[serde(default)]
    pub wake_deltas: Vec<Vec<f32>>,
    #[serde(default)]
    pub wake_delta_concepts: Vec<Vec<ConceptId>>,
    /// Empirical per-concept base rates (`q_c`) over Wake traces for BSS & log-odds lift (`M129f`).
    #[serde(default)]
    pub concept_base_rates: Vec<f32>,
    #[serde(default = "default_proposer_one")]
    pub concept_calibration: f32,
    #[serde(default)]
    pub val_head_trust: f32,
    #[serde(default = "default_ood_floor")]
    pub id_sim_floor: f32,
    #[serde(default = "default_ood_ceil")]
    pub id_sim_ceil: f32,
    pub trained: bool,
    pub seed: u64,
}

impl Default for JepaProgramProposer {
    fn default() -> Self {
        Self::new(neuroaxis_core::DEFAULT_CONCEPT_DIM, 96, 129)
    }
}

impl JepaProgramProposer {
    pub fn new(input_dim: usize, hidden_dim: usize, seed: u64) -> Self {
        let mut st = seed;
        let val_input_dim = input_dim.clamp(1, 96);
        let val_hidden_dim = 32usize;
        let s1 = (2.0 / input_dim.max(1) as f32).sqrt() * 0.5;
        let sv1 = (2.0 / val_input_dim as f32).sqrt() * 0.5;
        let sv2 = (1.0 / val_hidden_dim as f32).sqrt() * 0.5;
        let w1: Vec<f32> = (0..(hidden_dim * input_dim))
            .map(|_| proposer_rand_sym(&mut st, s1))
            .collect();
        let b1 = vec![0.0f32; hidden_dim];
        let w_val1: Vec<f32> = (0..(val_hidden_dim * val_input_dim))
            .map(|_| proposer_rand_sym(&mut st, sv1))
            .collect();
        let b_val1 = vec![0.0f32; val_hidden_dim];
        let w_val2: Vec<f32> = (0..val_hidden_dim)
            .map(|_| proposer_rand_sym(&mut st, sv2))
            .collect();
        Self {
            input_dim,
            hidden_dim,
            w1,
            b1,
            concept_ids: Vec::new(),
            concept_index: HashMap::new(),
            w_prop: Vec::new(),
            b_prop: Vec::new(),
            val_input_dim,
            val_hidden_dim,
            w_val1,
            b_val1,
            w_val2,
            b_val2: 0.0,
            wake_deltas: Vec::new(),
            wake_delta_concepts: Vec::new(),
            concept_base_rates: Vec::new(),
            concept_calibration: 1.0,
            val_head_trust: 0.0,
            id_sim_floor: default_ood_floor(),
            id_sim_ceil: default_ood_ceil(),
            trained: false,
            seed,
        }
    }

    /// Total trainable parameter count.
    pub fn param_count(&self) -> usize {
        self.w1.len()
            + self.b1.len()
            + self.w_prop.len()
            + self.b_prop.len()
            + self.w_val1.len()
            + self.b_val1.len()
            + self.w_val2.len()
            + 1
    }

    /// Ensures `cid` has a dedicated proposal logit row (idempotent for Wake & Sleep mints).
    pub fn ensure_concept(&mut self, cid: ConceptId) -> usize {
        if let Some(&idx) = self.concept_index.get(&cid) {
            return idx;
        }
        let idx = self.concept_ids.len();
        self.concept_ids.push(cid);
        self.concept_index.insert(cid, idx);
        let mut st = self.seed ^ (cid.0 as u64).wrapping_mul(0x517cc1b727220a95);
        let scale = (1.0 / self.hidden_dim.max(1) as f32).sqrt() * 0.3;
        for _ in 0..self.hidden_dim {
            self.w_prop.push(proposer_rand_sym(&mut st, scale));
        }
        self.b_prop.push(-0.5);
        self.concept_base_rates.push(0.25);
        idx
    }

    fn forward_hidden(&self, x: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0f32; self.hidden_dim];
        let d = self.input_dim.min(x.len());
        for j in 0..self.hidden_dim {
            let row = &self.w1[j * self.input_dim..(j + 1) * self.input_dim];
            let mut acc = self.b1[j];
            for i in 0..d {
                acc += row[i] * x[i];
            }
            h[j] = acc.max(0.0);
        }
        h
    }

    fn forward_val_hidden(&self, x: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0f32; self.val_hidden_dim];
        if self.val_input_dim == 0 || self.val_hidden_dim == 0 {
            return h;
        }
        let d = self.val_input_dim.min(x.len());
        for j in 0..self.val_hidden_dim {
            let row = &self.w_val1[j * self.val_input_dim..(j + 1) * self.val_input_dim];
            let mut acc = self.b_val1[j];
            for i in 0..d {
                acc += row[i] * x[i];
            }
            h[j] = acc.max(0.0);
        }
        h
    }

    /// Returns sigmoid probabilities in `[0, 1]` for every registered concept.
    /// Calibrates non-parametric k-NN OOD thresholds (`R-329`), LOO Brier concept calibration (`R-330`),
    /// and 4-fold contiguous Wake CV trust for the value head (`R-331`).
    pub fn fit_knn_ood_and_calibrate(
        &mut self,
        delta_examples: &[(Vec<f32>, Vec<ConceptId>)],
        value_examples: &[(Vec<f32>, bool)],
    ) {
        self.wake_deltas.clear();
        self.wake_delta_concepts.clear();
        for (d, cids) in delta_examples.iter().take(256) {
            let norm: f32 = d.iter().map(|v| v * v).sum::<f32>().sqrt();
            if d.is_empty() || norm <= 1e-6 {
                continue;
            }
            self.wake_deltas.push(l2_normalize(d));
            self.wake_delta_concepts.push(cids.clone());
        }

        let n = self.wake_deltas.len();
        if n >= 4 {
            let k = 3usize.min(n - 1);
            let mut loo_sims = Vec::with_capacity(n);
            for i in 0..n {
                let mut sims: Vec<f32> = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| cosine_sim_slice(&self.wake_deltas[i], &self.wake_deltas[j]))
                    .collect();
                sims.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                let mean_top_k = sims.iter().take(k).sum::<f32>() / (k as f32);
                loo_sims.push(mean_top_k);
            }
            loo_sims.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            self.id_sim_floor = loo_sims[(11 * n) / 20].clamp(0.42, 0.70);
            self.id_sim_ceil = loo_sims[(85 * n) / 100]
                .max(self.id_sim_floor + 0.14)
                .min(0.96);
        } else {
            self.id_sim_floor = 0.40;
            self.id_sim_ceil = 0.78;
        }

        // Empirical per-concept base rates (`q_c`) & LOO Brier Skill Score (`R-333`/`R-334`).
        let num_c = self.concept_ids.len();
        self.concept_base_rates.resize(num_c, 0.25);
        let mut pos_counts = vec![0usize; num_c];
        for (ci, &cid) in self.concept_ids.iter().enumerate() {
            let cnt = self
                .wake_delta_concepts
                .iter()
                .filter(|cids| cids.contains(&cid))
                .count();
            pos_counts[ci] = cnt;
            self.concept_base_rates[ci] = if n > 0 {
                (cnt as f32 + 0.5) / (n as f32 + 1.0)
            } else {
                0.25
            };
        }

        if n >= 6 && num_c > 0 {
            let mut brier_sum = 0.0f32;
            let mut brier_clim_sum = 0.0f32;
            for i in 0..n {
                let mut nbrs: Vec<(f32, usize)> = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| (cosine_sim_slice(&self.wake_deltas[i], &self.wake_deltas[j]), j))
                    .filter(|(s, _)| *s > 0.10)
                    .collect();
                nbrs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                nbrs.truncate(5);
                let w_sum: f32 = nbrs.iter().map(|(s, _)| s * s).sum();
                let target_cids = &self.wake_delta_concepts[i];
                for (ci, &cid) in self.concept_ids.iter().enumerate() {
                    if pos_counts[ci] < 2 {
                        continue;
                    }
                    let is_pos = target_cids.contains(&cid);
                    let y = if is_pos { 1.0f32 } else { 0.0f32 };
                    let q_loo = (((pos_counts[ci].saturating_sub(usize::from(is_pos))) as f32)
                        + 0.5)
                        / (n as f32);
                    let p_knn = if w_sum > 1e-6 {
                        let pos_w: f32 = nbrs
                            .iter()
                            .filter(|(_, j)| self.wake_delta_concepts[*j].contains(&cid))
                            .map(|(s, _)| s * s)
                            .sum();
                        (pos_w + 1.5 * q_loo) / (w_sum + 1.5)
                    } else {
                        q_loo
                    };
                    let err = p_knn - y;
                    let clim_err = q_loo - y;
                    brier_sum += err * err;
                    brier_clim_sum += clim_err * clim_err;
                }
            }
            let bss = if brier_clim_sum > 1e-6 {
                1.0 - (brier_sum / brier_clim_sum)
            } else {
                0.0
            };
            self.concept_calibration = (bss / 0.12).clamp(0.0, 1.0);
        } else if n == 0 {
            self.concept_calibration = 0.0;
        } else {
            self.concept_calibration = 0.5;
        }

        // 4-fold contiguous Wake CV for the value head (`R-330`/`R-331`).
        let vn = value_examples.len();
        let has_pos = value_examples.iter().any(|(_, y)| *y);
        let has_neg = value_examples.iter().any(|(_, y)| !*y);
        if vn >= 24 && has_pos && has_neg {
            let folds = 4usize;
            let mut val_preds: Vec<(f32, bool)> = Vec::with_capacity(vn);
            for f in 0..folds {
                let start = (f * vn) / folds;
                let end = ((f + 1) * vn) / folds;
                if start >= end {
                    continue;
                }
                let mut tr_val: Vec<(Vec<f32>, bool)> = Vec::with_capacity(vn - (end - start));
                for (i, ex) in value_examples.iter().enumerate() {
                    if i < start || i >= end {
                        tr_val.push(ex.clone());
                    }
                }
                let vid = tr_val
                    .first()
                    .map(|(x, _)| x.len())
                    .unwrap_or(self.val_input_dim)
                    .clamp(1, 96);
                let mut tmp = JepaProgramProposer::new(vid, 8, self.seed ^ (f as u64 + 17));
                tmp.train_on_wake_examples_regularized(&[], &tr_val, 12, 0.05, 8e-3, 0.08);
                for (x, y) in &value_examples[start..end] {
                    val_preds.push((tmp.predict_value(x), *y));
                }
            }
            let pos_scores: Vec<f32> = val_preds.iter().filter(|(_, y)| *y).map(|(s, _)| *s).collect();
            let neg_scores: Vec<f32> = val_preds.iter().filter(|(_, y)| !*y).map(|(s, _)| *s).collect();
            if !pos_scores.is_empty() && !neg_scores.is_empty() {
                let mut wins = 0.0f64;
                for &ps in &pos_scores {
                    for &ns in &neg_scores {
                        if ps > ns {
                            wins += 1.0;
                        } else if (ps - ns).abs() <= 1e-7 {
                            wins += 0.5;
                        }
                    }
                }
                let auroc = (wins / (pos_scores.len() as f64 * neg_scores.len() as f64)) as f32;
                self.val_head_trust = ((auroc - 0.58) / 0.25).clamp(0.0, 1.0);
            } else {
                self.val_head_trust = 0.0;
            }
        } else {
            self.val_head_trust = 0.0;
        }
    }

    /// Non-parametric k-NN cosine trust score in `[0.0, 1.0]` (`R-329`).
    /// Returns exactly `0.0` for OOD queries below `id_sim_floor`.
    pub fn ood_trust(&self, query_delta: &[f32]) -> f32 {
        if !self.trained
            || self.wake_deltas.is_empty()
            || query_delta.is_empty()
            || self.concept_calibration <= 0.0
        {
            return 0.0;
        }
        let n = self.wake_deltas.len();
        let k = 3usize.min(n);
        let mut sims: Vec<f32> = self
            .wake_deltas
            .iter()
            .map(|d| cosine_sim_slice(query_delta, d))
            .collect();
        sims.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let knn_sim = sims.iter().take(k).sum::<f32>() / (k as f32);
        let raw_trust = ((knn_sim - self.id_sim_floor)
            / (self.id_sim_ceil - self.id_sim_floor).max(0.10))
            .clamp(0.0, 1.0);
        raw_trust * self.concept_calibration
    }

    /// Calibrated concept proposal probabilities with k-NN ensemble shrinkage (`R-329`/`R-331`).
    /// Returns `(empty, 0.0)` when the query delta is OOD so zero harmful neural bias leaks.
    pub fn propose_scores_calibrated(
        &self,
        query_512d: &[f32],
        query_delta_128d: &[f32],
    ) -> (HashMap<ConceptId, f32>, f32) {
        let trust = self.ood_trust(query_delta_128d);
        if trust <= 1e-4 {
            return (HashMap::new(), 0.0);
        }
        let mlp_scores = self.propose_scores(query_512d);
        let mut nbrs: Vec<(f32, usize)> = self
            .wake_deltas
            .iter()
            .enumerate()
            .map(|(j, d)| (cosine_sim_slice(query_delta_128d, d), j))
            .filter(|(s, _)| *s > 0.10)
            .collect();
        nbrs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        nbrs.truncate(5);
        let w_sum: f32 = nbrs.iter().map(|(s, _)| s * s).sum();
        let mut out = HashMap::with_capacity(self.concept_ids.len());
        let proposer_logit = |p: f32| -> f32 {
            let c = p.clamp(1e-3, 1.0 - 1e-3);
            (c / (1.0 - c)).ln()
        };
        for (ci, &cid) in self.concept_ids.iter().enumerate() {
            let q_c = self
                .concept_base_rates
                .get(ci)
                .copied()
                .unwrap_or(0.25)
                .clamp(1e-3, 1.0 - 1e-3);
            let p_mlp = mlp_scores.get(&cid).copied().unwrap_or(q_c);
            let p_knn = if w_sum > 1e-6 {
                let pos_w: f32 = nbrs
                    .iter()
                    .filter(|(_, j)| self.wake_delta_concepts[*j].contains(&cid))
                    .map(|(s, _)| s * s)
                    .sum();
                (pos_w + 1.5 * q_c) / (w_sum + 1.5)
            } else {
                q_c
            };
            let p_blend = (0.35 * p_mlp + 0.65 * p_knn).clamp(1e-3, 1.0 - 1e-3);
            let pos_count = self
                .wake_delta_concepts
                .iter()
                .filter(|cids| cids.contains(&cid))
                .count();
            let support_shrink = if pos_count >= 3 {
                1.0f32
            } else if pos_count == 2 {
                0.5f32
            } else {
                0.0f32
            };
            let lift = (proposer_logit(p_blend) - proposer_logit(q_c)) * support_shrink;
            let p_cal = (0.5 + trust * (proposer_sigmoid(0.55 * lift) - 0.5)).clamp(0.48, 0.92);
            out.insert(cid, p_cal);
        }
        (out, trust)
    }

    pub fn propose_scores(&self, query: &[f32]) -> HashMap<ConceptId, f32> {
        let mut out = HashMap::with_capacity(self.concept_ids.len());
        if !self.trained || self.concept_ids.is_empty() {
            return out;
        }
        let h = self.forward_hidden(query);
        for (idx, &cid) in self.concept_ids.iter().enumerate() {
            let row = &self.w_prop[idx * self.hidden_dim..(idx + 1) * self.hidden_dim];
            let mut logit = self.b_prop[idx];
            for j in 0..self.hidden_dim {
                logit += row[j] * h[j];
            }
            out.insert(cid, proposer_sigmoid(logit));
        }
        out
    }

    /// Predicts progress probability `V(state_delta) ∈ (0, 1)` (`BUSTLE` `R-294`) using the
    /// decoupled compact value MLP (`val_input_dim -> val_hidden_dim -> 1`).
    pub fn predict_value(&self, state_delta: &[f32]) -> f32 {
        if !self.trained || self.val_hidden_dim == 0 {
            return 0.5;
        }
        let h = self.forward_val_hidden(state_delta);
        let mut logit = self.b_val2;
        for j in 0..self.val_hidden_dim {
            logit += self.w_val2[j] * h[j];
        }
        proposer_sigmoid(logit)
    }

    /// Trains both the multi-label concept proposal head and the decoupled execution-guided
    /// value MLP strictly on Wake-only real examples (`weight_decay = 1e-4`, `label_smooth = 0.0`).
    pub fn train_on_wake_examples(
        &mut self,
        concept_examples: &[(Vec<f32>, Vec<ConceptId>)],
        value_examples: &[(Vec<f32>, bool)],
        epochs: usize,
        lr: f32,
    ) {
        self.train_on_wake_examples_regularized(
            concept_examples,
            value_examples,
            epochs,
            lr,
            1e-4,
            0.0,
        );
    }

    /// Regularized Wake-only training with deterministic per-epoch shuffling, symmetric label
    /// smoothing, and configurable L2 weight decay (`M129c-2`, `R-324`).
    pub fn train_on_wake_examples_regularized(
        &mut self,
        concept_examples: &[(Vec<f32>, Vec<ConceptId>)],
        value_examples: &[(Vec<f32>, bool)],
        epochs: usize,
        lr: f32,
        weight_decay: f32,
        label_smooth: f32,
    ) {
        if concept_examples.is_empty() && value_examples.is_empty() {
            return;
        }
        for (_, cids) in concept_examples {
            for &cid in cids {
                self.ensure_concept(cid);
            }
        }
        let num_c = self.concept_ids.len();
        let hd = self.hidden_dim;
        let id = self.input_dim;
        let vhd = self.val_hidden_dim;
        let vid = self.val_input_dim;
        let wd = weight_decay.max(0.0);
        let smooth = label_smooth.clamp(0.0, 0.20);
        let pos_weight = if smooth > 0.0 { 2.0f32 } else { 2.5f32 };
        let mut h_buf = vec![0.0f32; hd];
        let mut dh = vec![0.0f32; hd];
        let mut vh_buf = vec![0.0f32; vhd];
        let mut dvh = vec![0.0f32; vhd];
        let mut c_order: Vec<usize> = (0..concept_examples.len()).collect();
        let mut v_order: Vec<usize> = (0..value_examples.len()).collect();

        for ep in 0..epochs {
            let mut c_rng = self.seed ^ (ep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for i in (1..c_order.len()).rev() {
                let j = (proposer_splitmix64(&mut c_rng) as usize) % (i + 1);
                c_order.swap(i, j);
            }
            let mut v_rng =
                self.seed ^ ((ep as u64).wrapping_add(1)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            for i in (1..v_order.len()).rev() {
                let j = (proposer_splitmix64(&mut v_rng) as usize) % (i + 1);
                v_order.swap(i, j);
            }

            // 1. Multi-label BCE on concept presence (512 -> hidden -> concepts)
            for &ex_idx in &c_order {
                let (x, pos_cids) = &concept_examples[ex_idx];
                let d = id.min(x.len());
                for j in 0..hd {
                    let row = &self.w1[j * id..(j + 1) * id];
                    let mut acc = self.b1[j];
                    for i in 0..d {
                        acc += row[i] * x[i];
                    }
                    h_buf[j] = acc.max(0.0);
                    dh[j] = 0.0;
                }
                if num_c > 0 {
                    for ci in 0..num_c {
                        let cid = self.concept_ids[ci];
                        let is_pos = pos_cids.contains(&cid);
                        let target = if is_pos { 1.0 - smooth } else { smooth };
                        let row_off = ci * hd;
                        let mut logit = self.b_prop[ci];
                        for j in 0..hd {
                            logit += self.w_prop[row_off + j] * h_buf[j];
                        }
                        let prob = proposer_sigmoid(logit);
                        // Boost positive gradient slightly to counter sparse multi-label imbalance.
                        let weight = if is_pos { pos_weight } else { 1.0f32 };
                        let grad = (prob - target) * weight;
                        for j in 0..hd {
                            let w_old = self.w_prop[row_off + j];
                            dh[j] += grad * w_old;
                            self.w_prop[row_off + j] = w_old - lr * (grad * h_buf[j] + wd * w_old);
                        }
                        self.b_prop[ci] -= lr * grad;
                    }
                    for j in 0..hd {
                        if h_buf[j] <= 0.0 {
                            continue;
                        }
                        let g = dh[j].clamp(-5.0, 5.0);
                        let row_off = j * id;
                        for i in 0..d {
                            let w_old = self.w1[row_off + i];
                            self.w1[row_off + i] = w_old - lr * (g * x[i] + wd * w_old);
                        }
                        self.b1[j] -= lr * g;
                    }
                }
            }

            // 2. Binary cross-entropy on decoupled intermediate state value MLP (96 -> 32 -> 1)
            if vhd > 0 && vid > 0 {
                for &ex_idx in &v_order {
                    let (x, is_good) = &value_examples[ex_idx];
                    let d = vid.min(x.len());
                    for j in 0..vhd {
                        let row = &self.w_val1[j * vid..(j + 1) * vid];
                        let mut acc = self.b_val1[j];
                        for i in 0..d {
                            acc += row[i] * x[i];
                        }
                        vh_buf[j] = acc.max(0.0);
                    }
                    let mut logit = self.b_val2;
                    for j in 0..vhd {
                        logit += self.w_val2[j] * vh_buf[j];
                    }
                    let prob = proposer_sigmoid(logit);
                    let target = if *is_good { 1.0 - smooth } else { smooth };
                    let grad = (prob - target) * 0.5;
                    for j in 0..vhd {
                        let w_old = self.w_val2[j];
                        dvh[j] = if vh_buf[j] > 0.0 {
                            (grad * w_old).clamp(-5.0, 5.0)
                        } else {
                            0.0
                        };
                        self.w_val2[j] = w_old - lr * (grad * vh_buf[j] + wd * w_old);
                    }
                    self.b_val2 -= lr * grad;
                    for j in 0..vhd {
                        if dvh[j] == 0.0 {
                            continue;
                        }
                        let row_off = j * vid;
                        let g = dvh[j];
                        for i in 0..d {
                            let w_old = self.w_val1[row_off + i];
                            self.w_val1[row_off + i] = w_old - lr * (g * x[i] + wd * w_old);
                        }
                        self.b_val1[j] -= lr * g;
                    }
                }
            }
        }
        self.trained = true;
    }
}

/// Configuration for `M129k` non-parametric `AssociativeMemory` + Modern Hopfield + CSLS +
/// Hebbian spreading-activation search steering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssociativeSearchConfig {
    pub enabled: bool,
    pub use_csls: bool,
    pub use_hebbian: bool,
    pub beta: f32,
    pub top_k_skills: usize,
}

impl Default for AssociativeSearchConfig {
    fn default() -> Self {
        Self::full()
    }
}

impl AssociativeSearchConfig {
    pub const fn full() -> Self {
        Self {
            enabled: true,
            use_csls: true,
            use_hebbian: true,
            beta: 12.0,
            top_k_skills: 6,
        }
    }

    pub const fn no_csls() -> Self {
        Self {
            enabled: true,
            use_csls: false,
            use_hebbian: true,
            beta: 12.0,
            top_k_skills: 6,
        }
    }

    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            use_csls: false,
            use_hebbian: false,
            beta: 12.0,
            top_k_skills: 6,
        }
    }
}

/// Queries [`AssociativeMemory`]'s Modern Hopfield step bank, CSLS `512d` quantized prototype slab,
/// and 2-hop Hebbian + `Precedes` spreading activation graph (`M129k-2`, `R-363`–`R-366`).
pub fn retrieve_associative_operators(
    mem: &AssociativeMemory,
    query_512d: &[f32],
    prev_op: Option<ConceptId>,
    skill_ids: Option<&HashSet<ConceptId>>,
    cfg: AssociativeSearchConfig,
) -> HopfieldRetrievalResult {
    if !cfg.enabled || mem.hopfield_step_bank().is_empty() {
        return HopfieldRetrievalResult::default();
    }
    mem.retrieve_hopfield_operators(
        query_512d,
        prev_op,
        cfg.beta,
        cfg.use_csls,
        cfg.use_hebbian,
        skill_ids,
        cfg.top_k_skills,
    )
}

/// Retrieves top-K Wake episodic `ConceptExpr` cases matching `query_512d` (`M141-2`, `R-363`/`R-372`).
pub fn retrieve_associative_episodes(
    mem: &AssociativeMemory,
    query_512d: &[f32],
    cfg: AssociativeSearchConfig,
    top_k: usize,
) -> Vec<(neuroaxis_core::ConceptExpr, f32, f32)> {
    if !cfg.enabled || mem.hopfield_step_bank().episode_count() == 0 {
        return Vec::new();
    }
    mem.retrieve_hopfield_episodes(query_512d, cfg.use_csls, top_k)
}

/// Estimates Hopfield Value-to-Go (`[0.0, 1.0]`) for an intermediate residual `(S_t -> Goal)` (`M141-3`).
pub fn associative_value_to_go(
    mem: &AssociativeMemory,
    query_512d: &[f32],
    cfg: AssociativeSearchConfig,
) -> f32 {
    if !cfg.enabled || mem.hopfield_step_bank().is_empty() {
        return 0.0;
    }
    mem.hopfield_value_to_go(query_512d, cfg.use_csls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m129_3_jepa_program_proposer_learns_concepts_and_value() {
        let mut prop = JepaProgramProposer::new(16, 24, 42);
        let c1 = ConceptId(1);
        let c2 = ConceptId(2);
        let mut x1 = vec![0.0f32; 16];
        x1[0] = 1.0;
        let mut x2 = vec![0.0f32; 16];
        x2[1] = 1.0;
        prop.train_on_wake_examples(
            &[(x1.clone(), vec![c1]), (x2.clone(), vec![c2])],
            &[(x1.clone(), true), (x2.clone(), false)],
            40,
            0.15,
        );
        let s1 = prop.propose_scores(&x1);
        let s2 = prop.propose_scores(&x2);
        assert!(s1.get(&c1).copied().unwrap_or(0.0) > s1.get(&c2).copied().unwrap_or(1.0));
        assert!(s2.get(&c2).copied().unwrap_or(0.0) > s2.get(&c1).copied().unwrap_or(1.0));
        assert!(prop.predict_value(&x1) > prop.predict_value(&x2));
    }

    #[test]
    fn m129c_2_jepa_proposer_regularized_init_invariant_to_registration_order() {
        let mut p_a = JepaProgramProposer::new(16, 16, 127);
        let mut p_b = JepaProgramProposer::new(16, 16, 127);
        let idx_a = p_a.ensure_concept(ConceptId(42));
        for extra in 1..=11 {
            p_b.ensure_concept(ConceptId(extra));
        }
        let idx_b = p_b.ensure_concept(ConceptId(42));
        let row_a = &p_a.w_prop[idx_a * p_a.hidden_dim..(idx_a + 1) * p_a.hidden_dim];
        let row_b = &p_b.w_prop[idx_b * p_b.hidden_dim..(idx_b + 1) * p_b.hidden_dim];
        assert_eq!(row_a, row_b);
        assert_eq!(p_a.b_prop[idx_a], p_b.b_prop[idx_b]);

        let mut x1 = vec![0.0f32; 16];
        x1[0] = 1.0;
        let mut x2 = vec![0.0f32; 16];
        x2[1] = 1.0;
        let c1 = ConceptId(100);
        let c2 = ConceptId(200);
        p_a.train_on_wake_examples_regularized(
            &[(x1.clone(), vec![c1]), (x2.clone(), vec![c2])],
            &[(x1.clone(), true), (x2.clone(), false)],
            16,
            0.05,
            8e-3,
            0.08,
        );
        let s1 = p_a.propose_scores(&x1);
        let p_pos = s1.get(&c1).copied().unwrap_or(0.0);
        let p_neg = s1.get(&c2).copied().unwrap_or(1.0);
        assert!(p_pos > p_neg);
        assert!(p_pos > 0.05 && p_pos < 0.95);
        assert!(p_neg > 0.05 && p_neg < 0.95);
    }

    #[test]
    fn m129e_1_knn_ood_trust_separates_id_from_ood_and_gates_noisy_value_head() {
        let mut prop = JepaProgramProposer::new(16, 16, 127);
        let c1 = ConceptId(101);
        let c2 = ConceptId(102);
        let mut delta_ex: Vec<(Vec<f32>, Vec<ConceptId>)> = Vec::new();
        let mut prop_ex: Vec<(Vec<f32>, Vec<ConceptId>)> = Vec::new();
        for i in 0..8 {
            let mut d1 = vec![0.0f32; 16];
            d1[0] = 1.0;
            d1[2] = (i as f32) * 0.02;
            delta_ex.push((d1.clone(), vec![c1]));
            prop_ex.push((d1, vec![c1]));

            let mut d2 = vec![0.0f32; 16];
            d2[1] = 1.0;
            d2[3] = (i as f32) * 0.02;
            delta_ex.push((d2.clone(), vec![c2]));
            prop_ex.push((d2, vec![c2]));
        }

        // Genuinely uninformative labels (same feature vectors receive opposite labels) -> trust ~ 0.
        let mut noisy_val = Vec::new();
        for i in 0..32 {
            let mut v = vec![0.0f32; 16];
            v[i % 4] = 1.0;
            noisy_val.push((v, (i / 4) % 2 == 0));
        }
        prop.train_on_wake_examples_regularized(&prop_ex, &noisy_val, 14, 0.05, 8e-3, 0.08);
        prop.fit_knn_ood_and_calibrate(&delta_ex, &noisy_val);
        let mut q_id = vec![0.0f32; 16];
        q_id[0] = 1.0;
        let mut q_ood = vec![0.0f32; 16];
        q_ood[15] = 1.0;
        assert!(prop.ood_trust(&q_id) > 0.5, "ID trust={}", prop.ood_trust(&q_id));
        assert_eq!(prop.ood_trust(&q_ood), 0.0);
        let (id_scores, id_t) = prop.propose_scores_calibrated(&q_id, &q_id);
        assert!(id_t > 0.5, "ID trust={id_t}");
        assert!(
            id_scores.values().all(|&p| (0.48..=0.92).contains(&p)),
            "PU-safe clamp violated: {id_scores:?}"
        );
        let (ood_scores, ood_t) = prop.propose_scores_calibrated(&q_ood, &q_ood);
        assert!(ood_scores.is_empty());
        assert_eq!(ood_t, 0.0);
        assert!(
            prop.val_head_trust <= 0.1,
            "noisy val_head_trust={}",
            prop.val_head_trust
        );

        // Separable value examples -> val_head_trust > 0.5 and serde roundtrip preserves fields.
        let mut sep_val = Vec::new();
        for i in 0..32 {
            let is_pos = (i % 2) == 0;
            let mut v = vec![0.0f32; 16];
            v[if is_pos { 0 } else { 1 }] = 1.0;
            v[4 + (i % 4)] = 0.05;
            sep_val.push((v, is_pos));
        }
        prop.train_on_wake_examples_regularized(&prop_ex, &sep_val, 14, 0.05, 8e-3, 0.08);
        prop.fit_knn_ood_and_calibrate(&delta_ex, &sep_val);
        assert!(
            prop.val_head_trust > 0.5,
            "separable val_head_trust={}",
            prop.val_head_trust
        );
        let json = serde_json::to_vec(&prop).unwrap();
        let reloaded: JepaProgramProposer = serde_json::from_slice(&json).unwrap();
        assert_eq!(prop.id_sim_floor, reloaded.id_sim_floor);
        assert_eq!(prop.id_sim_ceil, reloaded.id_sim_ceil);
        assert_eq!(prop.concept_calibration, reloaded.concept_calibration);
        assert_eq!(prop.val_head_trust, reloaded.val_head_trust);
        assert_eq!(prop.wake_deltas, reloaded.wake_deltas);
    }

    #[test]
    fn m129f_1_bss_calibration_and_log_odds_lift_boosts_rare_concept() {
        let c_rare = ConceptId(201);
        let c_common = ConceptId(202);

        // 1. Uninformative sparse labels (5% positive rate independent of delta) -> BSS <= 0 -> cal == 0.0.
        let mut noisy = JepaProgramProposer::new(16, 16, 129);
        let mut uninf_ex = Vec::new();
        for i in 0..20 {
            let mut d = vec![0.0f32; 16];
            d[i % 4] = 1.0;
            d[8 + (i % 2)] = 0.25;
            let cids = if i == 0 || i == 10 {
                vec![c_rare]
            } else {
                vec![]
            };
            uninf_ex.push((d, cids));
        }
        noisy.train_on_wake_examples_regularized(&uninf_ex, &[], 8, 0.05, 8e-3, 0.08);
        noisy.fit_knn_ood_and_calibrate(&uninf_ex, &[]);
        assert!(
            noisy.concept_calibration <= 0.05,
            "sparse uninformative BSS calibration should be near 0, got {}",
            noisy.concept_calibration
        );

        // 2. Separable rare concept (q_c ~ 0.15) vs ubiquitous base-rate concept (q_c ~ 0.85).
        let mut prop = JepaProgramProposer::new(16, 16, 129);
        let mut delta_ex = Vec::new();
        for i in 0..20 {
            let mut d = vec![0.0f32; 16];
            if i < 3 {
                d[0] = 1.0;
                d[2] = (i as f32) * 0.02;
                delta_ex.push((d, vec![c_rare, c_common]));
            } else {
                d[1 + (i % 3)] = 1.0;
                d[4] = (i as f32) * 0.01;
                let cids = if i < 17 { vec![c_common] } else { vec![] };
                delta_ex.push((d, cids));
            }
        }
        prop.train_on_wake_examples_regularized(&delta_ex, &[], 14, 0.05, 8e-3, 0.08);
        prop.fit_knn_ood_and_calibrate(&delta_ex, &[]);
        assert!(
            prop.concept_calibration > 0.5,
            "separable recurrent concept should have strong BSS calibration (>0.5), got {}",
            prop.concept_calibration
        );
        let mut q = vec![0.0f32; 16];
        q[0] = 1.0;
        let (scores, trust) = prop.propose_scores_calibrated(&q, &q);
        assert!(trust > 0.5, "expected high trust on ID cluster, got {trust}");
        let p_rare = scores.get(&c_rare).copied().unwrap_or(0.0);
        let p_common = scores.get(&c_common).copied().unwrap_or(0.0);
        assert!(
            p_rare > 0.60,
            "rare positive concept should get strong lift (>0.60), got {p_rare}"
        );
        assert!(
            p_rare > p_common + 0.05,
            "rare lift ({p_rare}) should exceed common base-rate ({p_common})"
        );
        let json = serde_json::to_vec(&prop).unwrap();
        let reloaded: JepaProgramProposer = serde_json::from_slice(&json).unwrap();
        assert_eq!(prop.concept_base_rates, reloaded.concept_base_rates);
    }
}
