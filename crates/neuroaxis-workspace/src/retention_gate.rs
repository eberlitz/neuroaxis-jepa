//! Automated post-sleep retention & stability safety gate with hard rollback protection
//! for long-running unattended cognitive execution (`M15`).

use std::collections::BTreeMap;

use burn::prelude::*;
use burn::tensor::TensorData;
use neuroaxis_core::{
    ConceptId, LanguageTag, ModalityId, PolicyActionKind, SpecialistKind, l2_distance, l2_norm,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceConfig, WorkspaceError, WorkspaceModel};
use crate::neurogenesis::DynamicRimPool;
use crate::perceptual_adapter::PerceptualAdapterBank;
use crate::policy::{ActiveInferencePolicy, NUM_POLICY_ACTIONS, POLICY_CUE_DIM, PolicyCueFeatures, ranked_policy_probs};
use crate::rim::{NUM_SPECIALISTS, RimCueFeatures};
use crate::specialists::{CausalTemporalSpecialist, SurpriseDetectorSpecialist};
use crate::world_model::WorldEpisode;

/// Semantic/modality anchor bucket tracked independently by [`SleepRetentionGate`] so a high-volume
/// stream in one domain cannot silently erode niche representations while global averages look healthy.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum RetentionDomain {
    Text,
    Vision,
    Audio,
    Emergent,
}

impl RetentionDomain {
    /// Canonical lowercase key stored in `domain_retentions` and telemetry actions.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Vision => "vision",
            Self::Audio => "audio",
            Self::Emergent => "emergent",
        }
    }
}

fn default_min_domain_retention() -> f32 {
    0.75
}

/// Thresholds enforcing concept, JEPA, policy, RIM, per-domain, and perceptual stability after sleep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepRetentionConfig {
    pub enabled: bool,
    pub min_recall_retention: f32,
    #[serde(default = "default_min_domain_retention")]
    pub min_domain_retention: f32,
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
            min_domain_retention: 0.75,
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
    #[serde(default)]
    pub domain_retentions: BTreeMap<String, f32>,
    #[serde(default)]
    pub worst_domain_retention: f32,
    #[serde(default)]
    pub worst_domain: Option<String>,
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
            domain_retentions: BTreeMap::new(),
            worst_domain_retention: 1.0,
            worst_domain: None,
            failure_reason: None,
        }
    }
}

/// CPU/memory anchor retention snapshot evaluated prior to neural sleep updates.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryAnchorSnapshot {
    pub recall_retention: f32,
    pub domain_retentions: BTreeMap<String, f32>,
    pub worst_domain_retention: f32,
    pub worst_domain: Option<String>,
}

impl Default for MemoryAnchorSnapshot {
    fn default() -> Self {
        Self {
            recall_retention: 1.0,
            domain_retentions: BTreeMap::new(),
            worst_domain_retention: 1.0,
            worst_domain: None,
        }
    }
}

#[derive(Debug, Clone)]
struct ConceptAnchorProbe {
    concept_id: ConceptId,
    domain: RetentionDomain,
    embedding: Vec<f32>,
    modality_proto: Option<(ModalityId, Vec<f32>)>,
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

        // 1. Collect immutable per-domain concept anchor buckets:
        //    Text (up to 8), Vision (up to 6), Audio (up to 4), Emergent (up to 4).
        let preferred_words = [
            "beach", "forest", "walk", "ocean", "traveler", "person", "place", "water", "sun",
            "tree",
        ];
        let mut chosen_text_ids: Vec<ConceptId> = Vec::new();
        for w in preferred_words {
            if chosen_text_ids.len() >= 8 {
                break;
            }
            if let Some(hits) = memory.lookup_lexeme(&en, w) {
                if let Some(&(cid, _)) = hits.first() {
                    let canon = memory.canonical_id(cid);
                    if !chosen_text_ids.contains(&canon) && memory.concept(canon).is_some() {
                        chosen_text_ids.push(canon);
                    }
                }
            }
        }
        for &cid in memory.concept_order() {
            if chosen_text_ids.len() >= 8 {
                break;
            }
            if cid.0 == 0 || chosen_text_ids.contains(&cid) {
                continue;
            }
            let Some(node) = memory.concept(cid) else {
                continue;
            };
            if node.provisional || node.nameless {
                continue;
            }
            chosen_text_ids.push(cid);
        }

        self.concept_anchors.clear();
        for cid in chosen_text_ids {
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
                domain: RetentionDomain::Text,
                embedding: emb.to_vec(),
                modality_proto: None,
                neighbors,
            });
        }
        self.populate_domain_anchors(memory, dim, RetentionDomain::Vision, 6);
        self.populate_domain_anchors(memory, dim, RetentionDomain::Audio, 4);
        self.populate_domain_anchors(memory, dim, RetentionDomain::Emergent, 4);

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
                    .unwrap_or_else(|| neuroaxis_core::deterministic_unit_vec((t + 1) as u64, dim));
                sensory_vecs.push(vec.clone());
                memory_vecs.push(vec.clone());
                context_targets.push(vec);
                next_active_mask.push(t + 1 < 4);
            }
            self.jepa_episodes.push(WorldEpisode {
                sensory_vecs,
                sensory_entities: Vec::new(),
                memory_vecs,
                context_targets,
                next_active_mask,
                action_conds: Vec::new(),
            });
        }

        let (jepa_ok, surp, _) = eval_jepa_probes(&self.jepa_episodes, model, ws_cfg, device)?;
        self.baseline_jepa_surprise = if jepa_ok { surp.max(0.05) } else { 1.0 };

        // 3. Construct 8 canonical PolicyCueFeatures probes and record baseline winners.
        let v0 = self
            .concept_anchors
            .first()
            .map(|a| a.embedding.clone())
            .unwrap_or_else(|| neuroaxis_core::deterministic_unit_vec(1, dim));
        let v1 = self
            .concept_anchors
            .get(1)
            .map(|a| a.embedding.clone())
            .unwrap_or_else(|| neuroaxis_core::deterministic_unit_vec(2, dim));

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
        let n_anc = self.concept_anchors.len();
        for (idx, cues) in cue_specs.into_iter().enumerate() {
            let ws_vec = if n_anc > 0 {
                self.concept_anchors[(idx * 2) % n_anc].embedding.clone()
            } else {
                v0.clone()
            };
            let ctx_vec = if n_anc > 0 {
                self.concept_anchors[(idx * 2 + 1) % n_anc].embedding.clone()
            } else {
                v1.clone()
            };
            let act = eval_policy_single(policy, &ws_vec, &ctx_vec, cues, dim, device)?;
            self.policy_probes.push(PolicyProbe {
                ws: ws_vec,
                ctx: ctx_vec,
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

    fn domain_anchor_count(&self, domain: RetentionDomain) -> usize {
        self.concept_anchors
            .iter()
            .filter(|a| a.domain == domain)
            .count()
    }

    fn has_domain_anchor(&self, domain: RetentionDomain, cid: ConceptId) -> bool {
        self.concept_anchors
            .iter()
            .any(|a| a.domain == domain && a.concept_id == cid)
    }

    fn populate_domain_anchors(
        &mut self,
        memory: &AssociativeMemory,
        dim: usize,
        domain: RetentionDomain,
        target_cap: usize,
    ) {
        if dim == 0 || self.domain_anchor_count(domain) >= target_cap {
            return;
        }
        let en = LanguageTag::en();
        match domain {
            RetentionDomain::Text => {}
            RetentionDomain::Vision | RetentionDomain::Audio => {
                let mod_id = if domain == RetentionDomain::Vision {
                    ModalityId::vision()
                } else {
                    ModalityId::audio()
                };
                for &raw_cid in memory.concept_order() {
                    if self.domain_anchor_count(domain) >= target_cap {
                        break;
                    }
                    let cid = memory.canonical_id(raw_cid);
                    if cid.0 == 0 || self.has_domain_anchor(domain, cid) {
                        continue;
                    }
                    let Some(node) = memory.concept(cid) else {
                        continue;
                    };
                    if node.provisional || node.nameless {
                        continue;
                    }
                    let Some(emb) = memory.concept_embedding(cid) else {
                        continue;
                    };
                    if emb.len() != dim || l2_norm(emb) <= 1e-4 {
                        continue;
                    }
                    let Some(proto) = memory.modality_prototype(cid, &mod_id) else {
                        continue;
                    };
                    if proto.len() != dim || l2_norm(proto) <= 1e-4 {
                        continue;
                    }
                    let neighbors: Vec<ConceptId> = memory
                        .top_neighbors(cid, &en, 3)
                        .into_iter()
                        .map(|(nid, _, _)| nid)
                        .collect();
                    self.concept_anchors.push(ConceptAnchorProbe {
                        concept_id: cid,
                        domain,
                        embedding: emb.to_vec(),
                        modality_proto: Some((mod_id.clone(), proto.to_vec())),
                        neighbors,
                    });
                }
            }
            RetentionDomain::Emergent => {
                for ec in memory.emergent_categories() {
                    for &raw_cid in &ec.members {
                        if self.domain_anchor_count(RetentionDomain::Emergent) >= target_cap {
                            return;
                        }
                        let cid = memory.canonical_id(raw_cid);
                        if cid.0 == 0 || self.has_domain_anchor(RetentionDomain::Emergent, cid) {
                            continue;
                        }
                        let Some(node) = memory.concept(cid) else {
                            continue;
                        };
                        if node.provisional || node.nameless {
                            continue;
                        }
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
                            domain: RetentionDomain::Emergent,
                            embedding: emb.to_vec(),
                            modality_proto: None,
                            neighbors,
                        });
                    }
                }
            }
        }
    }

    /// Top-ups under-populated non-text domain buckets (`Vision`, `Audio`, `Emergent`) if new
    /// grounded concepts in those domains have been acquired since initialization, while leaving
    /// all previously frozen anchors strictly immutable.
    pub fn refresh_domain_anchors(&mut self, memory: &AssociativeMemory, dim: usize) {
        if !self.initialized || !self.config.enabled || dim == 0 {
            return;
        }
        for domain in [
            RetentionDomain::Vision,
            RetentionDomain::Audio,
            RetentionDomain::Emergent,
        ] {
            if self.domain_anchor_count(domain) < 4 {
                self.populate_domain_anchors(memory, dim, domain, 4);
            }
        }
    }

    /// Evaluates CPU/memory concept, per-domain prototype, and Hebbian neighborhood retention.
    pub fn evaluate_memory_anchors(&self, memory: &AssociativeMemory) -> MemoryAnchorSnapshot {
        if !self.config.enabled || !self.initialized {
            return MemoryAnchorSnapshot::default();
        }

        let en = LanguageTag::en();
        let mut domain_counts: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
        let recall_retention = if self.concept_anchors.is_empty() {
            1.0
        } else {
            let mut kept = 0usize;
            for probe in &self.concept_anchors {
                let canon = memory.canonical_id(probe.concept_id);
                let exists = memory.concept(canon).is_some();
                let emb_ok = memory
                    .concept_embedding(canon)
                    .map(|e| {
                        e.len() == probe.embedding.len()
                            && neuroaxis_core::cosine_similarity(e, &probe.embedding) >= 0.65
                    })
                    .unwrap_or(false);
                let proto_ok = match &probe.modality_proto {
                    Some((mod_id, ref_proto)) => memory
                        .modality_prototype(canon, mod_id)
                        .map(|p| {
                            p.len() == ref_proto.len()
                                && neuroaxis_core::cosine_similarity(p, ref_proto) >= 0.65
                        })
                        .unwrap_or(false),
                    None => true,
                };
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
                let anchor_ok = if probe.modality_proto.is_some() {
                    exists && proto_ok && (emb_ok || nbrs_ok)
                } else {
                    exists && (emb_ok || nbrs_ok)
                };
                let entry = domain_counts.entry(probe.domain.as_str()).or_insert((0, 0));
                entry.1 = entry.1.saturating_add(1);
                if anchor_ok {
                    kept += 1;
                    entry.0 = entry.0.saturating_add(1);
                }
            }
            (kept as f32) / (self.concept_anchors.len() as f32)
        };

        let mut domain_retentions = BTreeMap::new();
        let mut worst_domain_retention = 1.0f32;
        let mut worst_domain: Option<String> = None;
        for (dom, (kept, total)) in domain_counts {
            if total == 0 {
                continue;
            }
            let ratio = (kept as f32) / (total as f32);
            if worst_domain.is_none() || ratio < worst_domain_retention {
                worst_domain_retention = ratio;
                worst_domain = Some(dom.to_string());
            }
            domain_retentions.insert(dom.to_string(), ratio);
        }

        MemoryAnchorSnapshot {
            recall_retention,
            domain_retentions,
            worst_domain_retention,
            worst_domain,
        }
    }

    /// Runs the full post-sleep safety retention gate against strict absolute thresholds.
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
        self.evaluate_with_pre_sleep(model, policy, rim_pool, adapters, memory, ws_cfg, device, None)
    }

    /// Runs the full post-sleep safety retention gate, optionally comparing concept/domain anchor
    /// retention against a pre-sleep [`MemoryAnchorSnapshot`] so pre-existing wakefulness drift
    /// cannot trap subsequent sleep cycles in an infinite neural rollback loop.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_with_pre_sleep(
        &self,
        model: &WorkspaceModel,
        policy: &ActiveInferencePolicy,
        rim_pool: &DynamicRimPool,
        adapters: &PerceptualAdapterBank,
        memory: &AssociativeMemory,
        ws_cfg: &WorkspaceConfig,
        device: &Device,
        pre_mem: Option<&MemoryAnchorSnapshot>,
    ) -> Result<SleepRetentionReport, WorkspaceError> {
        if !self.config.enabled || !self.initialized {
            return Ok(SleepRetentionReport::default());
        }

        // 1. Concept, per-domain/per-modality prototype, & Hebbian neighborhood retention.
        let mem_snap = self.evaluate_memory_anchors(memory);
        let recall_retention = mem_snap.recall_retention;
        let domain_retentions = mem_snap.domain_retentions;
        let worst_domain_retention = mem_snap.worst_domain_retention;
        let worst_domain = mem_snap.worst_domain;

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
            let regressed = match pre_mem {
                None => true,
                Some(pre) => {
                    pre.recall_retention >= self.config.min_recall_retention
                        || recall_retention < pre.recall_retention - 1e-4
                }
            };
            if regressed {
                reasons.push(format!(
                    "recall_retention {:.2} < {:.2}",
                    recall_retention, self.config.min_recall_retention
                ));
            }
        }
        for (dom, &ratio) in &domain_retentions {
            if ratio < self.config.min_domain_retention {
                let regressed = match pre_mem {
                    None => true,
                    Some(pre) => match pre.domain_retentions.get(dom) {
                        None => true,
                        Some(&pre_ratio) => {
                            pre_ratio >= self.config.min_domain_retention
                                || ratio < pre_ratio - 1e-4
                        }
                    },
                };
                if regressed {
                    reasons.push(format!(
                        "domain '{dom}' retention {:.2} < {:.2}",
                        ratio, self.config.min_domain_retention
                    ));
                }
            }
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
            domain_retentions,
            worst_domain_retention,
            worst_domain,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{WorkspaceConfig, WorkspaceModel};
    use crate::neurogenesis::NeurogenesisConfig;
    use crate::policy::PolicyConfig;
    use crate::rim::{RimConfig, RimSpecialistBank};
    use neuroaxis_core::deterministic_unit_vec;
    use neuroaxis_memory::seed_english_lexicon;

    #[test]
    fn per_domain_retention_catches_single_domain_erosion_when_global_recall_passes() {
        let device = Device::flex();
        device.seed(11);
        let ws_cfg = WorkspaceConfig::default();
        let dim = ws_cfg.dim;
        let en = LanguageTag::en();

        let mut mem = seed_english_lexicon(dim);
        // Ensure at least 6 grounded concepts carry visual prototypes (`8 Text + 6 Vision = 14 anchors`),
        // so eroding 2 of 6 Vision prototypes leaves global recall at `12/14 = 85.7% >= 85%`,
        // while the Vision bucket drops to `4/6 = 66.7% < 75%`.
        for (i, w) in ["beach", "forest", "ocean", "tree", "water", "sun", "person", "place"]
            .into_iter()
            .enumerate()
        {
            if let Some(cid) = mem
                .lookup_lexeme(&en, w)
                .and_then(|v| v.first().map(|(c, _)| *c))
            {
                if mem.visual_prototype(cid).is_none() {
                    mem.set_modality_prototype(
                        cid,
                        ModalityId::vision(),
                        deterministic_unit_vec(9000 + i as u64, dim),
                    )
                    .expect("set vis proto");
                }
            }
        }

        let model = WorkspaceModel::new(&ws_cfg, &device);
        let policy = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &device);
        let rim_pool = DynamicRimPool::new(
            RimSpecialistBank::new(&RimConfig::for_dim(dim), &device),
            NeurogenesisConfig::default(),
        );
        let adapters = PerceptualAdapterBank::new();

        let mut gate = SleepRetentionGate::new(SleepRetentionConfig::default());
        gate.ensure_initialized(&model, &policy, &rim_pool, &mem, &ws_cfg, &device)
            .expect("init retention gate");

        let clean = gate
            .evaluate(&model, &policy, &rim_pool, &adapters, &mem, &ws_cfg, &device)
            .expect("clean eval");
        assert!(clean.passed);
        assert_eq!(clean.domain_retentions.get("text").copied(), Some(1.0));
        assert_eq!(clean.domain_retentions.get("vision").copied(), Some(1.0));

        // Corrupt 2 of the 6 Vision prototypes (`-orig` -> cos = -1.0).
        let vis_probes: Vec<(ConceptId, Vec<f32>)> = gate
            .concept_anchors
            .iter()
            .filter(|a| a.domain == RetentionDomain::Vision)
            .filter_map(|a| {
                a.modality_proto
                    .as_ref()
                    .map(|(_, p)| (a.concept_id, p.clone()))
            })
            .collect();
        assert_eq!(vis_probes.len(), 6, "expected 6 frozen vision anchors");
        for (cid, orig) in vis_probes.iter().take(2) {
            let corrupted: Vec<f32> = orig.iter().map(|v| -v).collect();
            mem.set_modality_prototype(*cid, ModalityId::vision(), corrupted)
                .expect("corrupt vis proto");
        }

        let eroded = gate
            .evaluate(&model, &policy, &rim_pool, &adapters, &mem, &ws_cfg, &device)
            .expect("eroded eval");
        assert!(
            eroded.recall_retention >= 0.85,
            "expected global recall >= 0.85, got {}",
            eroded.recall_retention
        );
        assert!(!eroded.passed, "expected per-domain floor to catch vision erosion");
        assert_eq!(eroded.worst_domain.as_deref(), Some("vision"));
        assert!((eroded.worst_domain_retention - (4.0 / 6.0)).abs() < 1e-4);
        assert!(
            eroded
                .failure_reason
                .as_deref()
                .unwrap_or("")
                .contains("vision"),
            "expected failure reason to name 'vision': {:?}",
            eroded.failure_reason
        );
    }

    #[test]
    fn lazy_audio_and_emergent_buckets_populate_on_refresh_and_stay_immutable() {
        let device = Device::flex();
        device.seed(19);
        let ws_cfg = WorkspaceConfig::default();
        let dim = ws_cfg.dim;
        let en = LanguageTag::en();

        let mut mem = seed_english_lexicon(dim);
        let model = WorkspaceModel::new(&ws_cfg, &device);
        let policy = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &device);
        let rim_pool = DynamicRimPool::new(
            RimSpecialistBank::new(&RimConfig::for_dim(dim), &device),
            NeurogenesisConfig::default(),
        );
        let adapters = PerceptualAdapterBank::new();

        let mut gate = SleepRetentionGate::new(SleepRetentionConfig::default());
        gate.ensure_initialized(&model, &policy, &rim_pool, &mem, &ws_cfg, &device)
            .expect("init retention gate");
        assert_eq!(gate.domain_anchor_count(RetentionDomain::Audio), 0);
        assert_eq!(gate.domain_anchor_count(RetentionDomain::Emergent), 0);

        let ocean_cid = mem
            .lookup_lexeme(&en, "ocean")
            .expect("ocean")[0]
            .0;
        let aud_proto = deterministic_unit_vec(7777, dim);
        mem.set_modality_prototype(ocean_cid, ModalityId::audio(), aud_proto.clone())
            .expect("set ocean audio");

        gate.refresh_domain_anchors(&mem, dim);
        assert_eq!(gate.domain_anchor_count(RetentionDomain::Audio), 1);

        // Overwrite prototype in memory; existing frozen anchor must retain original reference `aud_proto`.
        let flipped: Vec<f32> = aud_proto.iter().map(|v| -v).collect();
        mem.set_modality_prototype(ocean_cid, ModalityId::audio(), flipped)
            .expect("flip ocean audio");
        gate.refresh_domain_anchors(&mem, dim);
        let aud_probe = gate
            .concept_anchors
            .iter()
            .find(|a| a.domain == RetentionDomain::Audio)
            .expect("audio probe present");
        let saved_ref = &aud_probe.modality_proto.as_ref().expect("proto ref").1;
        assert!(neuroaxis_core::cosine_similarity(saved_ref, &aud_proto) > 0.99);

        let rep = gate
            .evaluate(&model, &policy, &rim_pool, &adapters, &mem, &ws_cfg, &device)
            .expect("eval flipped audio");
        assert!(!rep.passed);
        assert_eq!(rep.worst_domain.as_deref(), Some("audio"));
        assert!((rep.worst_domain_retention - 0.0).abs() < 1e-4);
    }

    #[test]
    fn pre_sleep_baseline_prevents_infinite_rollback_loop_while_still_catching_new_regressions() {
        let device = Device::flex();
        device.seed(23);
        let ws_cfg = WorkspaceConfig::default();
        let dim = ws_cfg.dim;
        let en = LanguageTag::en();

        let mut mem = seed_english_lexicon(dim);
        let model = WorkspaceModel::new(&ws_cfg, &device);
        let policy = ActiveInferencePolicy::new(&PolicyConfig::for_dim(dim), &device);
        let rim_pool = DynamicRimPool::new(
            RimSpecialistBank::new(&RimConfig::for_dim(dim), &device),
            NeurogenesisConfig::default(),
        );
        let adapters = PerceptualAdapterBank::new();

        let mut gate = SleepRetentionGate::new(SleepRetentionConfig::default());
        gate.ensure_initialized(&model, &policy, &rim_pool, &mem, &ws_cfg, &device)
            .expect("init retention gate");

        let words = ["ocean", "beach", "forest", "walk"];
        let mut protos = Vec::new();
        for (idx, w) in words.iter().enumerate() {
            let cid = mem.lookup_lexeme(&en, w).expect("word")[0].0;
            let p = deterministic_unit_vec(9000 + idx as u64, dim);
            mem.set_modality_prototype(cid, ModalityId::audio(), p.clone())
                .expect("set audio proto");
            protos.push((cid, p));
        }
        gate.refresh_domain_anchors(&mem, dim);
        assert_eq!(gate.domain_anchor_count(RetentionDomain::Audio), 4);

        // Simulate two audio anchors having drifted below threshold BEFORE sleep starts (0.50).
        for &(cid, ref p) in protos.iter().take(2) {
            let flipped: Vec<f32> = p.iter().map(|v| -v).collect();
            mem.set_modality_prototype(cid, ModalityId::audio(), flipped)
                .expect("corrupt pre-sleep audio");
        }

        let pre_mem = gate.evaluate_memory_anchors(&mem);
        assert!((pre_mem.domain_retentions["audio"] - 0.50).abs() < 1e-4);

        // Without further degradation during sleep, `evaluate_with_pre_sleep` passes while still reporting 0.50 honestly.
        let rep_steady = gate
            .evaluate_with_pre_sleep(
                &model,
                &policy,
                &rim_pool,
                &adapters,
                &mem,
                &ws_cfg,
                &device,
                Some(&pre_mem),
            )
            .expect("steady eval");
        assert!(
            rep_steady.passed,
            "unchanged pre-sleep audio=0.50 must not trap sleep in infinite rollback: {:?}",
            rep_steady.failure_reason
        );
        assert!((rep_steady.domain_retentions["audio"] - 0.50).abs() < 1e-4);

        // If sleep causes a NEW drop (0.50 -> 0.25), the gate must catch it and fail cleanly.
        let (cid3, ref p3) = protos[2];
        let flipped3: Vec<f32> = p3.iter().map(|v| -v).collect();
        mem.set_modality_prototype(cid3, ModalityId::audio(), flipped3)
            .expect("corrupt 3rd audio during sleep");
        let rep_regressed = gate
            .evaluate_with_pre_sleep(
                &model,
                &policy,
                &rim_pool,
                &adapters,
                &mem,
                &ws_cfg,
                &device,
                Some(&pre_mem),
            )
            .expect("regressed eval");
        assert!(!rep_regressed.passed);
        assert!((rep_regressed.domain_retentions["audio"] - 0.25).abs() < 1e-4);
    }
}
