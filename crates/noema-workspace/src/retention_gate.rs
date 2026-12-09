//! Automated post-sleep retention & stability safety gate with hard rollback protection
//! for long-running unattended cognitive execution (`M15`).

use noema_core::{ConceptId, LanguageTag, PolicyActionKind, SpecialistKind, l2_distance, l2_norm};
use noema_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};
use burn::prelude::*;
use burn::tensor::TensorData;

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::neurogenesis::DynamicRimPool;
use crate::perceptual_adapter::PerceptualAdapterBank;
use crate::policy::{ActiveInferencePolicy, NUM_POLICY_ACTIONS, POLICY_CUE_DIM, PolicyCueFeatures, ranked_policy_probs};
use crate::rim::{NUM_SPECIALISTS, RimCueFeatures};
use crate::specialists::{CausalTemporalSpecialist, SurpriseDetectorSpecialist};
use crate::world_model::WorldEpisode;

/// Thresholds enforcing concept, JEPA, policy, RIM, and perceptual stability after sleep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepRetentionConfig {
    pub enabled: bool,
    pub min_recall_retention: f32,
    pub min_policy_agreement: f32,
    pub min_rim_agreement: f32,
    pub max_jepa_surprise_ratio: f32,
    pub max_workspace_energy: f32,
    pub max_dynamic_specialists: usize,
}

impl Default for SleepRetentionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_recall_retention: 0.85,
            min_policy_agreement: 0.80,
            min_rim_agreement: 0.80,
            max_jepa_surprise_ratio: 1.35,
            max_workspace_energy: 64.0,
            max_dynamic_specialists: 8,
        }
    }
}

/// Telemetry & audit report returned after evaluating one post-sleep retention safety gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SleepRetentionReport {
    pub passed: bool,
    pub rolled_back: bool,
    pub recall_retention: f32,
    pub policy_agreement: f32,
    pub rim_agreement: f32,
    pub jepa_finite: bool,
    pub jepa_surprise_ratio: f32,
    pub max_energy: f32,
    pub failure_reason: Option<String>,
}

impl Default for SleepRetentionReport {
    fn default() -> Self {
        Self {
            passed: true,
            rolled_back: false,
            recall_retention: 1.0,
            policy_agreement: 1.0,
            rim_agreement: 1.0,
            jepa_finite: true,
            jepa_surprise_ratio: 1.0,
            max_energy: 0.0,
            failure_reason: None,
        }
    }
}

#[derive(Debug, Clone)]
struct ConceptAnchorProbe {
    concept_id: ConceptId,
    embedding: Vec<f32>,
    neighbors: Vec<ConceptId>,
}

#[derive(Debug, Clone)]
struct PolicyProbe {
    ws: Vec<f32>,
    ctx: Vec<f32>,
    cues: PolicyCueFeatures,
    expected: PolicyActionKind,
}

#[derive(Debug, Clone)]
struct RimProbe {
    sensory: Vec<f32>,
    memory: Vec<f32>,
    cues: RimCueFeatures,
    expected: SpecialistKind,
}

/// Self-bootstrapping retention gate holding immutable baseline anchors across sleep cycles.
#[derive(Debug, Clone)]
pub struct SleepRetentionGate {
    config: SleepRetentionConfig,
    initialized: bool,
    concept_anchors: Vec<ConceptAnchorProbe>,
    jepa_episodes: Vec<WorldEpisode>,
    baseline_jepa_surprise: f32,
    policy_probes: Vec<PolicyProbe>,
    rim_probes: Vec<RimProbe>,
    rollback_count: u64,
    synthetic_drift_armed: bool,
}

impl SleepRetentionGate {
    /// Constructs a new inactive retention gate configured by `config`.
    pub fn new(config: SleepRetentionConfig) -> Self {
        Self {
            config,
            initialized: false,
            concept_anchors: Vec::new(),
            jepa_episodes: Vec::new(),
            baseline_jepa_surprise: 1.0,
            policy_probes: Vec::new(),
            rim_probes: Vec::new(),
            rollback_count: 0,
            synthetic_drift_armed: false,
        }
    }

    pub fn config(&self) -> &SleepRetentionConfig {
        &self.config
    }

    pub fn set_config(&mut self, cfg: SleepRetentionConfig) {
        self.config = cfg;
    }

    pub fn rollback_count(&self) -> u64 {
        self.rollback_count
    }

    pub fn record_rollback(&mut self) {
        self.rollback_count = self.rollback_count.saturating_add(1);
    }

    /// Arms a one-shot synthetic policy corruption right before the next retention check
    /// so soak suites can verify automated rollback recovery end-to-end.
    pub fn inject_synthetic_drift_once(&mut self) {
        self.synthetic_drift_armed = true;
    }

    pub fn take_synthetic_drift_armed(&mut self) -> bool {
        std::mem::replace(&mut self.synthetic_drift_armed, false)
    }

    /// Lazily freezes baseline recall, JEPA, Policy, and RIM probes prior to the first neural sleep pass.
    pub fn ensure_initialized(
        &mut self,
        model: &WorkspaceModel,
        policy: &ActiveInferencePolicy,
        rim_pool: &DynamicRimPool,
        memory: &AssociativeMemory,
        ws_cfg: &WorkspaceConfig,
        device: &Device,
    ) -> Result<(), WorkspaceError> {
        if self.initialized || !self.config.enabled {
            return Ok(());
        }
        let dim = ws_cfg.dim.max(1);
        let en = LanguageTag::en();

        // 1. Collect up to 10 grounded concept anchors.
        let preferred_words = [
            "beach", "forest", "walk", "ocean", "traveler", "person", "place", "water", "sun",
            "tree",
        ];
        let mut chosen_ids: Vec<ConceptId> = Vec::new();
        for w in preferred_words {
            if let Some(hits) = memory.lookup_lexeme(&en, w) {
                if let Some(&(cid, _)) = hits.first() {
                    let canon = memory.canonical_id(cid);
                    if !chosen_ids.contains(&canon) && memory.concept(canon).is_some() {
                        chosen_ids.push(canon);
                    }
                }
            }
        }
        for &cid in memory.concept_order() {
            if chosen_ids.len() >= 10 {
                break;
            }
            if cid.0 == 0 || chosen_ids.contains(&cid) {
                continue;
            }
            let Some(node) = memory.concept(cid) else {
                continue;
            };
            if node.provisional || node.nameless {
                continue;
            }
            chosen_ids.push(cid);
        }

        self.concept_anchors.clear();
        for cid in chosen_ids.into_iter().take(10) {
            let Some(emb) = memory.concept_embedding(cid) else {
                continue;
            };
            if emb.len() != dim || l2_norm(emb) <= 1e-4 {
                continue;
            }
            let neighbors: Vec<ConceptId> = memory
                .top_neighbors(cid, &en, 3)
                .into_iter()
                .map(|(nid, _, _)| nid)
                .collect();
            self.concept_anchors.push(ConceptAnchorProbe {
                concept_id: cid,
                embedding: emb.to_vec(),
                neighbors,
            });
        }

        // 2. Construct up to 2 compact 4-step JEPA trajectories from anchor embeddings.
        self.jepa_episodes.clear();
        for ep_idx in 0..2 {
            let mut sensory_vecs = Vec::with_capacity(4);
            let mut memory_vecs = Vec::with_capacity(4);
            let mut context_targets = Vec::with_capacity(4);
            let mut next_active_mask = Vec::with_capacity(4);
            for t in 0..4 {
                let anchor_idx = (ep_idx * 4 + t) % self.concept_anchors.len().max(1);
                let vec = self
                    .concept_anchors
                    .get(anchor_idx)
                    .map(|a| a.embedding.clone())
                    .unwrap_or_else(|| noema_core::deterministic_unit_vec((t + 1) as u64, dim));
                sensory_vecs.push(vec.clone());
                memory_vecs.push(vec.clone());
                context_targets.push(vec);
                next_active_mask.push(t + 1 < 4);
            }
            self.jepa_episodes.push(WorldEpisode {
                sensory_vecs,
                memory_vecs,
                context_targets,
                next_active_mask,
            });
        }

        let (jepa_ok, surp, _) = eval_jepa_probes(&self.jepa_episodes, model, ws_cfg, device)?;
        self.baseline_jepa_surprise = if jepa_ok { surp.max(0.05) } else { 1.0 };

        // 3. Construct 8 canonical PolicyCueFeatures probes and record baseline winners.
        let v0 = self
            .concept_anchors
            .first()
            .map(|a| a.embedding.clone())
            .unwrap_or_else(|| noema_core::deterministic_unit_vec(1, dim));
        let v1 = self
            .concept_anchors
            .get(1)
            .map(|a| a.embedding.clone())
            .unwrap_or_else(|| noema_core::deterministic_unit_vec(2, dim));

        let cue_specs = [
            // 1. Calm Idle A -> InternalRuminate
            PolicyCueFeatures {
                is_idle: 1.0,
                top_recall_strength: 0.05,
                idle_streak_norm: 0.90,
                ..Default::default()
            },
            // 2. Calm Idle B -> InternalRuminate
            PolicyCueFeatures {
                is_idle: 1.0,
                top_recall_strength: 0.10,
                idle_streak_norm: 0.60,
                ..Default::default()
            },
            // 3. High-Recall Idle A -> FocusAssociation
            PolicyCueFeatures {
                is_idle: 1.0,
                top_recall_strength: 0.95,
                idle_streak_norm: 0.10,
                ..Default::default()
            },
            // 4. High-Recall Idle B -> FocusAssociation
            PolicyCueFeatures {
                is_idle: 1.0,
                top_recall_strength: 1.00,
                idle_streak_norm: 0.05,
                ..Default::default()
            },
            // 5. Calm Familiar Text A -> EmitConceptualResponse
            PolicyCueFeatures {
                has_text: 1.0,
                surprise_norm: 0.10,
                top_active_strength: 0.95,
                top_recall_strength: 0.25,
                ..Default::default()
            },
            // 6. Calm Familiar Text B -> EmitConceptualResponse
            PolicyCueFeatures {
                has_text: 1.0,
                surprise_norm: 0.15,
                top_active_strength: 0.90,
                top_recall_strength: 0.30,
                ..Default::default()
            },
            // 7. High-Surprise Novel Visual -> StoreEpisode
            PolicyCueFeatures {
                has_visual: 1.0,
                surprise_norm: 0.95,
                top_active_strength: 0.55,
                top_recall_strength: 0.15,
                ..Default::default()
            },
            // 8. High-Surprise Unknown Syntax + Visual -> StoreEpisode
            PolicyCueFeatures {
                has_text: 1.0,
                has_visual: 1.0,
                unknown_ratio: 0.60,
                surprise_norm: 0.95,
                top_active_strength: 0.50,
                top_recall_strength: 0.15,
                ..Default::default()
            },
        ];
        self.policy_probes.clear();
        for cues in cue_specs {
            let act = eval_policy_single(policy, &v0, &v1, cues, dim, device)?;
            self.policy_probes.push(PolicyProbe {
                ws: v0.clone(),
                ctx: v1.clone(),
                cues,
                expected: act,
            });
        }

        // 4. Construct 4 canonical RimCueFeatures probes and record baseline Top-1 winners.
        let rim_cues = [
            RimCueFeatures {
                has_text: 1.0,
                unknown_ratio: 0.4,
                surprise_norm: 0.5,
                ..Default::default()
            },
            RimCueFeatures {
                has_visual: 1.0,
                surprise_norm: 0.4,
                ..Default::default()
            },
            RimCueFeatures {
                is_idle: 1.0,
                context_persistence: 0.85,
                memory_activity: 0.65,
                ..Default::default()
            },
            RimCueFeatures {
                has_text: 1.0,
                has_visual: 1.0,
                is_multimodal: 1.0,
                surprise_norm: 0.85,
                ..Default::default()
            },
        ];
        self.rim_probes.clear();
        for rc in rim_cues {
            let winner = eval_rim_single(rim_pool, &v0, &v1, rc, dim, device)?;
            self.rim_probes.push(RimProbe {
                sensory: v0.clone(),
                memory: v1.clone(),
                cues: rc,
                expected: winner,
            });
        }

        self.initialized = true;
        Ok(())
    }

    /// Runs the full post-sleep safety retention gate and returns a [`SleepRetentionReport`].
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &self,
        model: &WorkspaceModel,
        policy: &ActiveInferencePolicy,
        rim_pool: &DynamicRimPool,
        adapters: &PerceptualAdapterBank,
        memory: &AssociativeMemory,
        ws_cfg: &WorkspaceConfig,
        device: &Device,
    ) -> Result<SleepRetentionReport, WorkspaceError> {
        if !self.config.enabled || !self.initialized {
            return Ok(SleepRetentionReport::default());
        }

        // 1. Concept & Hebbian neighborhood retention.
        let en = LanguageTag::en();
        let recall_retention = if self.concept_anchors.is_empty() {
            1.0
        } else {
            let mut kept = 0usize;
            for probe in &self.concept_anchors {
                let canon = memory.canonical_id(probe.concept_id);
                let emb_ok = memory
                    .concept_embedding(canon)
                    .map(|e| {
                        e.len() == probe.embedding.len()
                            && noema_core::cosine_similarity(e, &probe.embedding) >= 0.65
                    })
                    .unwrap_or(false);
                let nbrs_ok = if probe.neighbors.is_empty() {
                    true
                } else {
                    let cur: Vec<ConceptId> = memory
                        .top_neighbors(canon, &en, 5)
                        .into_iter()
                        .map(|(nid, _, _)| memory.canonical_id(nid))
                        .collect();
                    probe
                        .neighbors
                        .iter()
                        .any(|nid| cur.contains(&memory.canonical_id(*nid)))
                };
                if memory.concept(canon).is_some() && (emb_ok || nbrs_ok) {
                    kept += 1;
                }
            }
            (kept as f32) / (self.concept_anchors.len() as f32)
        };

        // 2. JEPA stability & energy bounds.
        let (jepa_finite, cur_surp, max_energy) =
            eval_jepa_probes(&self.jepa_episodes, model, ws_cfg, device)?;
        let jepa_surprise_ratio = if jepa_finite {
            cur_surp / self.baseline_jepa_surprise.max(0.05)
        } else {
            f32::INFINITY
        };

        // 3. Policy posterior agreement + finiteness.
        let policy_agreement = if self.policy_probes.is_empty() {
            1.0
        } else {
            let mut hits = 0usize;
            for p in &self.policy_probes {
                let pred = eval_policy_single(policy, &p.ws, &p.ctx, p.cues, ws_cfg.dim, device)?;
                if pred == p.expected {
                    hits += 1;
                }
            }
            (hits as f32) / (self.policy_probes.len() as f32)
        };

        // 4. RIM routing agreement + specialist bound.
        let dynamic_count = rim_pool.dynamic_count();
        let rim_agreement = if self.rim_probes.is_empty() {
            1.0
        } else {
            let mut hits = 0usize;
            for rp in &self.rim_probes {
                let winner = eval_rim_single(
                    rim_pool,
                    &rp.sensory,
                    &rp.memory,
                    rp.cues,
                    ws_cfg.dim,
                    device,
                )?;
                if winner == rp.expected {
                    hits += 1;
                }
            }
            (hits as f32) / (self.rim_probes.len() as f32)
        };

        // 5. Perceptual adapter host finiteness.
        let mut adapters_finite = true;
        for (_, managed) in adapters.entries() {
            if managed.in_dim == 0 {
                continue;
            }
            let unit = vec![1.0 / (managed.in_dim as f32).sqrt(); managed.in_dim];
            match managed.cache.project_single_fast(&unit) {
                Ok(out) => {
                    if !out.iter().all(|v| v.is_finite()) || l2_norm(&out) <= 1e-4 {
                        adapters_finite = false;
                        break;
                    }
                }
                Err(_) => {
                    adapters_finite = false;
                    break;
                }
            }
        }

        let mut reasons = Vec::new();
        if recall_retention < self.config.min_recall_retention {
            reasons.push(format!(
                "recall_retention {:.2} < {:.2}",
                recall_retention, self.config.min_recall_retention
            ));
        }
        if !jepa_finite {
            reasons.push("non-finite JEPA state".to_string());
        } else if jepa_surprise_ratio > self.config.max_jepa_surprise_ratio {
            reasons.push(format!(
                "jepa_surprise_ratio {:.2} > {:.2}",
                jepa_surprise_ratio, self.config.max_jepa_surprise_ratio
            ));
        }
        if max_energy > self.config.max_workspace_energy {
            reasons.push(format!(
                "max_energy {:.2} > {:.2}",
                max_energy, self.config.max_workspace_energy
            ));
        }
        if policy_agreement < self.config.min_policy_agreement {
            reasons.push(format!(
                "policy_agreement {:.2} < {:.2}",
                policy_agreement, self.config.min_policy_agreement
            ));
        }
        if rim_agreement < self.config.min_rim_agreement {
            reasons.push(format!(
                "rim_agreement {:.2} < {:.2}",
                rim_agreement, self.config.min_rim_agreement
            ));
        }
        if dynamic_count > self.config.max_dynamic_specialists {
            reasons.push(format!(
                "dynamic_specialists {} > {}",
                dynamic_count, self.config.max_dynamic_specialists
            ));
        }
        if !adapters_finite {
            reasons.push("non-finite or collapsed perceptual adapter".to_string());
        }

        let passed = reasons.is_empty();
        let failure_reason = (!passed).then(|| reasons.join("; "));
        Ok(SleepRetentionReport {
            passed,
            rolled_back: false,
            recall_retention,
            policy_agreement,
            rim_agreement,
            jepa_finite,
            jepa_surprise_ratio,
            max_energy,
            failure_reason,
        })
    }
}

fn eval_jepa_probes(
    episodes: &[WorldEpisode],
    model: &WorkspaceModel,
    ws_cfg: &WorkspaceConfig,
    device: &Device,
) -> Result<(bool, f32, f32), WorkspaceError> {
    if episodes.is_empty() {
        return Ok((true, 0.0, 0.0));
    }
    let dim = ws_cfg.dim.max(1);
    let num_slots = ws_cfg.num_slots.max(1);
    let mut surp_sum = 0.0f32;
    let mut surp_cnt = 0usize;
    let mut max_energy = 0.0f32;

    for ep in episodes {
        let mut slots = Tensor::<2>::zeros([num_slots, dim], device);
        let mut prev_pred: Option<Vec<f32>> = None;
        for t in 0..ep.sensory_vecs.len() {
            let s_vec = &ep.sensory_vecs[t];
            let m_vec = &ep.memory_vecs[t];
            if s_vec.len() != dim || m_vec.len() != dim {
                return Ok((false, f32::INFINITY, f32::INFINITY));
            }
            if let Some(ref pp) = prev_pred {
                let d = l2_distance(pp, s_vec);
                if !d.is_finite() {
                    return Ok((false, f32::INFINITY, f32::INFINITY));
                }
                surp_sum += d;
                surp_cnt += 1;
            }
            let s_t = Tensor::<2>::from_data(TensorData::new(s_vec.clone(), [1, dim]), device);
            let m_t = Tensor::<2>::from_data(TensorData::new(m_vec.clone(), [1, dim]), device);
            let (next_slots, next_pred, _) = model.forward_step_full(slots, s_t, m_t);
            let slots_flat = next_slots
                .clone()
                .reshape([num_slots * dim])
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            if !slots_flat.iter().all(|v| v.is_finite()) {
                return Ok((false, f32::INFINITY, f32::INFINITY));
            }
            let step_energy: f32 =
                slots_flat.chunks_exact(dim).map(l2_norm).sum::<f32>() / (num_slots as f32);
            max_energy = max_energy.max(step_energy);

            let pred_vec = next_pred
                .reshape([dim])
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
            if !pred_vec.iter().all(|v| v.is_finite()) {
                return Ok((false, f32::INFINITY, f32::INFINITY));
            }
            prev_pred = Some(pred_vec);
            slots = next_slots;
        }
    }

    let mean_surp = if surp_cnt > 0 {
        surp_sum / (surp_cnt as f32)
    } else {
        0.5
    };
    Ok((true, mean_surp, max_energy))
}

fn eval_policy_single(
    policy: &ActiveInferencePolicy,
    ws_sum: &[f32],
    ctx_st: &[f32],
    cues: PolicyCueFeatures,
    dim: usize,
    device: &Device,
) -> Result<PolicyActionKind, WorkspaceError> {
    let ws_t = Tensor::<2>::from_data(TensorData::new(ws_sum.to_vec(), [1, dim]), device);
    let ctx_t = Tensor::<2>::from_data(TensorData::new(ctx_st.to_vec(), [1, dim]), device);
    let cue_t =
        Tensor::<2>::from_data(TensorData::new(cues.to_vec().to_vec(), [1, POLICY_CUE_DIM]), device);
    let g_t = Tensor::<2>::from_data(
        TensorData::new(cues.expected_free_energy().to_vec(), [1, NUM_POLICY_ACTIONS]),
        device,
    );
    let (probs_t, _, _) = policy.forward_step(ws_t, ctx_t, cue_t, g_t);
    let probs = probs_t
        .reshape([NUM_POLICY_ACTIONS])
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
    if !probs.iter().all(|v| v.is_finite()) {
        return Err(WorkspaceError::TensorRead(
            "non-finite policy probabilities during retention probe".to_string(),
        ));
    }
    Ok(ranked_policy_probs(&probs)[0].0)
}

fn eval_rim_single(
    rim_pool: &DynamicRimPool,
    sensory: &[f32],
    memory: &[f32],
    cues: RimCueFeatures,
    dim: usize,
    device: &Device,
) -> Result<SpecialistKind, WorkspaceError> {
    let total = rim_pool.total_specialists();
    let states = Tensor::<2>::zeros([total, dim], device);
    let s_t = Tensor::<2>::from_data(TensorData::new(sensory.to_vec(), [1, dim]), device);
    let m_t = Tensor::<2>::from_data(TensorData::new(memory.to_vec(), [1, dim]), device);
    let c_t = Tensor::<2>::from_data(TensorData::new(memory.to_vec(), [1, dim]), device);

    let syn = if cues.has_text > 0.5 {
        sensory.to_vec()
    } else {
        vec![0.0; dim]
    };
    let vis = if cues.has_visual > 0.5 {
        sensory.to_vec()
    } else {
        vec![0.0; dim]
    };
    let caus = CausalTemporalSpecialist::build_signal(memory, memory, sensory, dim);
    let surp = SurpriseDetectorSpecialist::build_signal(sensory, memory, cues.surprise_norm, dim).0;

    let sp = [
        Tensor::<2>::from_data(TensorData::new(syn, [1, dim]), device),
        Tensor::<2>::from_data(TensorData::new(vis, [1, dim]), device),
        Tensor::<2>::from_data(TensorData::new(caus, [1, dim]), device),
        Tensor::<2>::from_data(TensorData::new(surp, [1, dim]), device),
    ];

    let (_, _, w_t) = rim_pool.forward_step_single(states, s_t, m_t, c_t, &sp, cues);
    let w = w_t
        .reshape([total])
        .try_into_data()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
    if !w.iter().all(|v| v.is_finite()) {
        return Err(WorkspaceError::TensorRead(
            "non-finite RIM router weights during retention probe".to_string(),
        ));
    }
    let best_idx = w
        .iter()
        .take(NUM_SPECIALISTS)
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    Ok(SpecialistKind::from_index(best_idx).unwrap_or(SpecialistKind::SyntacticRelational))
}
