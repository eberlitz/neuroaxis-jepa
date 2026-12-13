//! Repeatable cognitive benchmark harness (`noema eval`) measuring live session quality,
//! memory hygiene, Core v2 world-model health, `OutputRouter` counterfactuals, `InnerVoice`
//! containment, $H=3$ hierarchical planning, and optional cross-modal perceptual retrieval.
//!
//! Strictly in-memory: never writes to the evaluated session directory on disk.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use burn::prelude::*;
use noema_core::{
    ConceptId, LanguageTag, ModalityId, PolicyActionKind, RuntimeMemoryStats, SensoryInput,
    ThoughtState, deterministic_unit_vec, stable_hash,
};
use serde::{Deserialize, Serialize};

use crate::embodied::{ActiveInferenceMotorController, SimWorld2D};
use crate::engine::CognitiveEngine;
use crate::inner_voice::InnerVoiceInputPipeline;
use crate::model::WorkspaceError;
use crate::neural_encoders::{CocoValDataset, Esc50Dataset, NeuralPerceptualEncoders};
use crate::output_router::{build_router_training_dataset, evaluate_router_counterfactual};
use crate::perceptual::{extract_vision_descriptor_96, project_perceptual_base};
use crate::planner::PlannerConfig;
use crate::qa::try_answer_memory_query_at;

/// Configuration for [`run_cognitive_eval`].
#[derive(Debug, Clone)]
pub struct EvalConfig {
    pub session_label: String,
    pub include_perceptual: bool,
    pub plan_steps: usize,
    pub data_root: PathBuf,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            session_label: "in-memory".to_string(),
            include_perceptual: false,
            plan_steps: 45,
            data_root: PathBuf::from("data"),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QaEvalStats {
    pub en_defined_pass: usize,
    pub en_defined_total: usize,
    pub pt_defined_pass: usize,
    pub pt_defined_total: usize,
    pub unknown_refusal_pass: usize,
    pub unknown_refusal_total: usize,
    pub temporal_pass: usize,
    pub temporal_total: usize,
    pub overall_accuracy: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecallHygieneStats {
    pub probe_count: usize,
    pub mean_top5_recalls: f32,
    pub quarantined_recall_leaks: usize,
    pub provisional_recall_leaks: usize,
    pub polysemy_senses_bank_or_banco: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CoreV2HealthStats {
    pub progress_parity_diff: f32,
    pub quasimetric_fwd: f32,
    pub quasimetric_bwd: f32,
    pub quasimetric_asymmetric: bool,
    pub disp_1s: f32,
    pub disp_10s: f32,
    pub disp_100s: f32,
    pub idle_finite_bounded: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RouterAndInnerVoiceStats {
    pub has_output_router: bool,
    pub router_cue_swap_flip: Option<f32>,
    pub router_semantic_swap_change: Option<f32>,
    pub iv_containment_clean: bool,
    pub iv_new_concepts: usize,
    pub iv_new_relations: usize,
    pub iv_new_synapses: usize,
    pub iv_primed_recalls: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlanningEvalStats {
    pub steps: usize,
    pub start_dist: f32,
    pub min_dist: f32,
    pub hazard_hits: usize,
    pub stall_escapes: u64,
    pub mean_plan_ms: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerceptualEvalStats {
    pub coco_samples: usize,
    pub coco_r10: Option<f32>,
    pub esc50_samples: usize,
    pub esc50_top1: Option<f32>,
}

/// Complete serializable cognitive benchmark scorecard emitted by `noema eval`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub timestamp_unix_secs: u64,
    pub session_label: String,
    pub dim: usize,
    pub concepts: usize,
    pub quarantined: usize,
    pub synapses: usize,
    pub relations: usize,
    pub episodes: usize,
    pub qa: QaEvalStats,
    pub hygiene: RecallHygieneStats,
    pub world_model: CoreV2HealthStats,
    pub router_inner_voice: RouterAndInnerVoiceStats,
    pub planning: PlanningEvalStats,
    pub perceptual: Option<PerceptualEvalStats>,
    pub composite_score: f32,
    pub elapsed_secs: f32,
}

impl EvalReport {
    pub fn save_json(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    WorkspaceError::Store(format!("failed creating '{}': {e}", parent.display()))
                })?;
            }
        }
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| WorkspaceError::Store(format!("serialize eval report: {e}")))?;
        fs::write(path, bytes).map_err(|e| {
            WorkspaceError::Store(format!("failed writing '{}': {e}", path.display()))
        })
    }

    pub fn load_json(path: &Path) -> Result<Self, WorkspaceError> {
        let bytes = fs::read(path).map_err(|e| {
            WorkspaceError::Store(format!("failed reading '{}': {e}", path.display()))
        })?;
        serde_json::from_slice(&bytes)
            .map_err(|e| WorkspaceError::Store(format!("parse eval report: {e}")))
    }

    pub fn format_summary(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "=== Noema Cognitive Eval Scorecard ({}, {}d) ===\n",
            self.session_label, self.dim
        ));
        s.push_str(&format!(
            "Memory:      concepts={} (quarantined={}) | synapses={} | relations={} | episodes={}\n",
            self.concepts, self.quarantined, self.synapses, self.relations, self.episodes
        ));
        s.push_str(&format!(
            "Suite A QA:  EN={}/{} | PT={}/{} | Refusal={}/{} | Temporal={}/{} | Overall={:.1}%\n",
            self.qa.en_defined_pass,
            self.qa.en_defined_total,
            self.qa.pt_defined_pass,
            self.qa.pt_defined_total,
            self.qa.unknown_refusal_pass,
            self.qa.unknown_refusal_total,
            self.qa.temporal_pass,
            self.qa.temporal_total,
            self.qa.overall_accuracy * 100.0
        ));
        s.push_str(&format!(
            "Suite B Hyg: probes={} | mean_recalls={:.2} | quar_leaks={} | prov_leaks={} | polysemy(bank/banco)={}\n",
            self.hygiene.probe_count,
            self.hygiene.mean_top5_recalls,
            self.hygiene.quarantined_recall_leaks,
            self.hygiene.provisional_recall_leaks,
            self.hygiene.polysemy_senses_bank_or_banco
        ));
        s.push_str(&format!(
            "Suite C WM:  progress_parity={:.6} | d(u->v)={:.4} vs d(v->u)={:.4} (asym={}) | disp(1s/10s/100s)={:.3}/{:.3}/{:.3} | idle_ok={}\n",
            self.world_model.progress_parity_diff,
            self.world_model.quasimetric_fwd,
            self.world_model.quasimetric_bwd,
            self.world_model.quasimetric_asymmetric,
            self.world_model.disp_1s,
            self.world_model.disp_10s,
            self.world_model.disp_100s,
            self.world_model.idle_finite_bounded
        ));
        let router_str = match (
            self.router_inner_voice.router_cue_swap_flip,
            self.router_inner_voice.router_semantic_swap_change,
        ) {
            (Some(cf), Some(sf)) => format!("cue_flip={:.1}%, sem_chg={:.1}%", cf * 100.0, sf * 100.0),
            _ => "not loaded".to_string(),
        };
        s.push_str(&format!(
            "Suite D R/I: router=[{router_str}] | iv_containment={} (new_c={}, new_r={}, new_s={}) | iv_primed_recalls={}\n",
            self.router_inner_voice.iv_containment_clean,
            self.router_inner_voice.iv_new_concepts,
            self.router_inner_voice.iv_new_relations,
            self.router_inner_voice.iv_new_synapses,
            self.router_inner_voice.iv_primed_recalls
        ));
        s.push_str(&format!(
            "Suite E Pln: H=3 detour steps={} | start={:.2}m -> min={:.2}m | hazards={} | escapes={} | mean_plan={:.3}ms\n",
            self.planning.steps,
            self.planning.start_dist,
            self.planning.min_dist,
            self.planning.hazard_hits,
            self.planning.stall_escapes,
            self.planning.mean_plan_ms
        ));
        if let Some(ref p) = self.perceptual {
            s.push_str(&format!(
                "Suite F Prc: COCO(n={}) R@10={} | ESC-50(n={}) Top-1={}\n",
                p.coco_samples,
                p.coco_r10
                    .map(|v| format!("{:.2}%", v * 100.0))
                    .unwrap_or_else(|| "n/a".to_string()),
                p.esc50_samples,
                p.esc50_top1
                    .map(|v| format!("{:.2}%", v * 100.0))
                    .unwrap_or_else(|| "n/a".to_string())
            ));
        }
        s.push_str(&format!(
            "Composite Score: {:.1} / 100.0 (elapsed {:.2}s)\n",
            self.composite_score, self.elapsed_secs
        ));
        s
    }

    pub fn format_diff(&self, baseline: &EvalReport) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "=== Eval Diff vs Baseline ({} -> {}) ===\n",
            baseline.session_label, self.session_label
        ));
        s.push_str(&format!(
            "  Composite:   {:.1} -> {:.1} ({:+.1})\n",
            baseline.composite_score,
            self.composite_score,
            self.composite_score - baseline.composite_score
        ));
        s.push_str(&format!(
            "  QA Overall:  {:.1}% -> {:.1}% ({:+.1}%)\n",
            baseline.qa.overall_accuracy * 100.0,
            self.qa.overall_accuracy * 100.0,
            (self.qa.overall_accuracy - baseline.qa.overall_accuracy) * 100.0
        ));
        s.push_str(&format!(
            "  Concepts:    {} -> {} ({:+})\n",
            baseline.concepts,
            self.concepts,
            self.concepts as isize - baseline.concepts as isize
        ));
        s.push_str(&format!(
            "  Quar Leaks:  {} -> {}\n",
            baseline.hygiene.quarantined_recall_leaks, self.hygiene.quarantined_recall_leaks
        ));
        s.push_str(&format!(
            "  H=3 Plan ms: {:.3}ms -> {:.3}ms ({:+.3}ms)\n",
            baseline.planning.mean_plan_ms,
            self.planning.mean_plan_ms,
            self.planning.mean_plan_ms - baseline.planning.mean_plan_ms
        ));
        s
    }
}

/// Runs the full 6-suite repeatable cognitive evaluation strictly in memory.
pub fn run_cognitive_eval(
    engine: &mut CognitiveEngine,
    cfg: &EvalConfig,
) -> Result<EvalReport, WorkspaceError> {
    let t0 = Instant::now();
    let dim = engine.memory().dim();
    let concepts = engine.memory().concept_count();
    let quarantined = engine.memory().quarantined_count();
    let synapses = engine.memory().total_synapse_count();
    let relations = engine.memory().relations().len();
    let episodes = engine.memory().episode_count();

    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1_700_000_000);

    // Suite A: EN & PT Grounded Q&A, Unknown Refusal & Temporal Q&A.
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let en_queries = ["what is a dog?", "what is a forest?", "what is a river?"];
    let pt_queries = ["o que é um cão?", "o que é uma floresta?"];
    let refusal_queries = [
        (&en, "what is a florbazzle?"),
        (&pt, "o que é um zarnok?"),
    ];

    let mut qa = QaEvalStats {
        en_defined_total: en_queries.len(),
        pt_defined_total: pt_queries.len(),
        unknown_refusal_total: refusal_queries.len(),
        temporal_total: 1,
        ..QaEvalStats::default()
    };
    for q in en_queries {
        if let Some(res) = try_answer_memory_query_at(engine.memory(), &en, q, now_unix) {
            if res.grounded && !res.answer.trim().is_empty() {
                qa.en_defined_pass += 1;
            }
        }
    }
    for q in pt_queries {
        if let Some(res) = try_answer_memory_query_at(engine.memory(), &pt, q, now_unix) {
            if res.grounded && !res.answer.trim().is_empty() {
                qa.pt_defined_pass += 1;
            }
        }
    }
    for (lang, q) in refusal_queries {
        if let Some(res) = try_answer_memory_query_at(engine.memory(), lang, q, now_unix) {
            if !res.grounded {
                qa.unknown_refusal_pass += 1;
            }
        }
    }
    // Temporal Q&A probe (strictly in-memory).
    let _ = engine.step(SensoryInput::Utterance {
        lang: en.clone(),
        text: "rain".to_string(),
    });
    if let Some(res) =
        try_answer_memory_query_at(engine.memory(), &en, "how long ago did you see rain?", now_unix + 5)
    {
        if res.grounded {
            qa.temporal_pass += 1;
        }
    }
    let qa_total = qa.en_defined_total + qa.pt_defined_total + qa.unknown_refusal_total + qa.temporal_total;
    let qa_pass = qa.en_defined_pass + qa.pt_defined_pass + qa.unknown_refusal_pass + qa.temporal_pass;
    qa.overall_accuracy = if qa_total > 0 {
        qa_pass as f32 / qa_total as f32
    } else {
        0.0
    };

    // Suite B: Memory Hygiene, Recall Cleanliness & Polysemy.
    let probes = [
        (&en, "forest"),
        (&en, "river"),
        (&en, "dog"),
        (&en, "sun"),
        (&pt, "floresta"),
    ];
    let mut hygiene = RecallHygieneStats {
        probe_count: probes.len(),
        ..RecallHygieneStats::default()
    };
    let mut recall_sum = 0usize;
    for (lang, word) in probes {
        let tel = engine.step(SensoryInput::Utterance {
            lang: lang.clone(),
            text: word.to_string(),
        })?;
        recall_sum += tel.recalled_associations.len();
        for &(cid, _, _) in &tel.recalled_associations {
            if engine.memory().is_quarantined(cid) {
                hygiene.quarantined_recall_leaks += 1;
            }
            if engine.memory().concept(cid).is_some_and(|n| n.provisional) {
                hygiene.provisional_recall_leaks += 1;
            }
        }
    }
    hygiene.mean_top5_recalls = recall_sum as f32 / (probes.len().max(1) as f32);
    let bank_senses = engine.memory().all_senses_for(&en, "bank").len();
    let banco_senses = engine.memory().all_senses_for(&pt, "banco").len();
    hygiene.polysemy_senses_bank_or_banco = bank_senses.max(banco_senses);

    // Suite C: Core v2 World Model, Quasimetric Parity & Idle Boundedness.
    let progress_cache = engine.progress_cache()?;
    let u = deterministic_unit_vec(stable_hash(b"eval_qm_u"), dim);
    let v = deterministic_unit_vec(stable_hash(b"eval_qm_v"), dim);
    let dev = engine.device().clone();
    let u_t = Tensor::<2>::from_data(TensorData::new(u.clone(), [1, dim]), &dev);
    let v_t = Tensor::<2>::from_data(TensorData::new(v.clone(), [1, dim]), &dev);
    let burn_uv = engine
        .model()
        .quasimetric_distance(u_t.clone(), v_t.clone())
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(format!("{e:?}")))?[0];
    let burn_vu = engine
        .model()
        .quasimetric_distance(v_t, u_t)
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| WorkspaceError::TensorRead(format!("{e:?}")))?[0];
    let host_uv = progress_cache.quasimetric_distance(&u, &v);
    let host_vu = progress_cache.quasimetric_distance(&v, &u);
    let parity = (burn_uv - host_uv).abs().max((burn_vu - host_vu).abs());
    let (_, disp_1s) = engine.predict_at_horizon_secs(1.0)?;
    let (_, disp_10s) = engine.predict_at_horizon_secs(10.0)?;
    let (_, disp_100s) = engine.predict_at_horizon_secs(100.0)?;

    let mut idle_ok = true;
    for _ in 0..20 {
        let tel = engine.step(SensoryInput::Idle)?;
        if !tel.workspace_energy.is_finite()
            || !tel.free_energy.is_finite()
            || tel.workspace_energy > 50.0
        {
            idle_ok = false;
            break;
        }
    }
    let world_model = CoreV2HealthStats {
        progress_parity_diff: parity,
        quasimetric_fwd: host_uv,
        quasimetric_bwd: host_vu,
        quasimetric_asymmetric: (host_uv - host_vu).abs() > 1e-4,
        disp_1s,
        disp_10s,
        disp_100s,
        idle_finite_bounded: idle_ok,
    };

    // Suite D: OutputRouter Counterfactuals & Guarded InnerVoice Containment.
    let (router_cue_swap_flip, router_semantic_swap_change) = if let Some(router) = engine.output_router() {
        let (_tr, val) = build_router_training_dataset(engine.memory(), 64, 96, 2026);
        match evaluate_router_counterfactual(router, &val) {
            Ok(cf) => (
                Some(cf.cue_swap_top1_flip_rate),
                Some(cf.semantic_swap_top1_change_rate),
            ),
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    };
    let c_before = engine.memory().concept_count();
    let r_before = engine.memory().relations().len();
    let s_before = engine.memory().total_synapse_count();
    let adv_iv = InnerVoiceInputPipeline::new().encode_text(
        en.clone(),
        "zorblax is a planet and dragon causes unicorn near forest".to_string(),
        dim,
    );
    let iv_tel = engine.step(adv_iv)?;
    let iv_new_concepts = engine.memory().concept_count().saturating_sub(c_before);
    let iv_new_relations = engine.memory().relations().len().saturating_sub(r_before);
    let iv_new_synapses = engine.memory().total_synapse_count().saturating_sub(s_before);
    let router_inner_voice = RouterAndInnerVoiceStats {
        has_output_router: engine.has_output_router(),
        router_cue_swap_flip,
        router_semantic_swap_change,
        iv_containment_clean: iv_tel.is_inner_voice
            && iv_new_concepts == 0
            && iv_new_relations == 0
            && iv_new_synapses == 0,
        iv_new_concepts,
        iv_new_relations,
        iv_new_synapses,
        iv_primed_recalls: iv_tel.recalled_associations.len(),
    };

    // Suite E: Embodied H=3 Hierarchical Planning (SimWorld2D::detour_arena()).
    let mut world = SimWorld2D::detour_arena();
    let mut ctrl = ActiveInferenceMotorController::new(dim);
    let planner_cfg = PlannerConfig::default();
    let mut peek = world.clone();
    peek.reset_pose(8.0, 6.0, 0.0);
    let goal_rgb = peek.render_egocentric_rgb()?;
    let goal_desc = extract_vision_descriptor_96(&goal_rgb);
    let goal_emb = project_perceptual_base(&ModalityId::vision(), &goal_desc, dim)?;
    ctrl.set_goal(ConceptId(1), "amber_beacon".to_string(), goal_emb);
    let goal_obj = world
        .objects()
        .iter()
        .find(|o| o.id == 1)
        .cloned()
        .ok_or_else(|| WorkspaceError::InvalidConfig("missing amber_beacon".to_string()))?;
    let start_dist =
        ((world.agent().x - goal_obj.x).powi(2) + (world.agent().y - goal_obj.y).powi(2)).sqrt();
    let mut min_dist = start_dist;
    let mut hazard_hits = 0usize;
    let mut prev_val = 0.0f32;
    let mut plan_ms_sum = 0.0f32;
    let mut steps_taken = 0usize;

    for step in 0..cfg.plan_steps.max(1) {
        let obs = world.build_sensory_input(dim)?;
        let thought = ThoughtState {
            epoch: step as u64 + 1,
            elapsed_ms: (step as u64 + 1) * 480,
            step_latency_ms: 2.0,
            preferred_lang: en.clone(),
            is_idle: false,
            idle_streak: 0,
            sleep_cycles: 0,
            telemetry: noema_core::EpochTelemetry {
                epoch: step as u64 + 1,
                input_summary: "eval_detour".to_string(),
                active_concepts: Vec::new(),
                recalled_associations: Vec::new(),
                workspace_energy: 1.0,
                slot_energies: vec![0.4; 8],
                prediction_surprise: 0.2,
                active_specialists: Vec::new(),
                active_dynamic_specialists: Vec::new(),
                policy_probs: [
                    (PolicyActionKind::FocusAssociation, 0.45),
                    (PolicyActionKind::StoreEpisode, 0.30),
                    (PolicyActionKind::EmitConceptualResponse, 0.15),
                    (PolicyActionKind::InternalRuminate, 0.10),
                ],
                free_energy: 0.3,
                epistemic_dispersion: 0.1,
                elapsed_dt_secs: 0.48,
                subjective_time_density: 0.4,
                timestamp_unix_secs: now_unix + step as u64,
                router_gates: Vec::new(),
                is_inner_voice: false,
                actions: Vec::new(),
            },
            context_state: vec![0.0; dim],
            memory_stats: RuntimeMemoryStats::default(),
        };
        let (dec, plan) = ctrl.decide_hierarchical(
            &thought,
            &obs.rgb_frame,
            &obs.sensor_channels,
            prev_val,
            None,
            Some(&progress_cache),
            Some(engine.memory()),
            &planner_cfg,
        )?;
        plan_ms_sum += plan.plan_ms;
        steps_taken += 1;
        let outcome = world.apply_motor_command(&dec.command);
        prev_val = outcome.valence;
        if outcome.valence < -0.5 {
            hazard_hits += 1;
        }
        let d = ((outcome.x - goal_obj.x).powi(2) + (outcome.y - goal_obj.y).powi(2)).sqrt();
        if d < min_dist {
            min_dist = d;
        }
        if d < 1.65 {
            break;
        }
    }
    let planning = PlanningEvalStats {
        steps: steps_taken,
        start_dist,
        min_dist,
        hazard_hits,
        stall_escapes: ctrl.stall_breaker().total_escapes(),
        mean_plan_ms: plan_ms_sum / (steps_taken.max(1) as f32),
    };

    // Suite F: Optional fast perceptual retrieval subsample (COCO 128x128 + ESC-50).
    let perceptual = if cfg.include_perceptual {
        let ckpt_dir = cfg.data_root.join("checkpoints");
        let ds_dir = cfg.data_root.join("cache").join("datasets");
        let encs = NeuralPerceptualEncoders::load_from_checkpoint_dir(&ckpt_dir, dim, engine.device());
        let mut stats = PerceptualEvalStats::default();
        if encs.has_vision() {
            if let Ok(ds) = CocoValDataset::load(&ds_dir, 48) {
                let mut vis_embs: Vec<Vec<f32>> = Vec::new();
                let mut cap_embs: Vec<Vec<f32>> = Vec::new();
                for rec in ds.test.iter().chain(ds.train.iter()).take(48) {
                    let Ok(rgb) = crate::perceptual::RgbImageFrame::from_file(&rec.image_path) else {
                        continue;
                    };
                    let Ok(Some(v_emb)) = encs.encode_rgb_frame(&rgb) else {
                        continue;
                    };
                    let mut parts: Vec<(&[f32], f32)> = Vec::new();
                    if let Some(cap) = rec.captions.first() {
                        for tok in noema_core::tokenize_words(cap) {
                            if let Some(hits) = engine.memory().lookup_lexeme(&en, &tok) {
                                if let Some((cid, _)) = hits.first() {
                                    if let Some(e) = engine.memory().concept_embedding(*cid) {
                                        parts.push((e, 1.0));
                                    }
                                }
                            }
                        }
                    }
                    if parts.is_empty() {
                        continue;
                    }
                    let c_emb = noema_core::blend_unit_vecs(&parts, dim);
                    vis_embs.push(v_emb);
                    cap_embs.push(c_emb);
                }
                stats.coco_samples = vis_embs.len();
                if vis_embs.len() >= 10 {
                    let mut hit10 = 0usize;
                    for (i, ve) in vis_embs.iter().enumerate() {
                        let tgt = noema_core::cosine_similarity(ve, &cap_embs[i]);
                        let higher = cap_embs
                            .iter()
                            .filter(|ce| noema_core::cosine_similarity(ve, ce) > tgt + 1e-6)
                            .count();
                        if higher < 10 {
                            hit10 += 1;
                        }
                    }
                    stats.coco_r10 = Some(hit10 as f32 / vis_embs.len() as f32);
                }
            }
        }
        if encs.has_audio() {
            if let Ok(ds) = Esc50Dataset::load(&ds_dir) {
                let class_embs: Vec<Vec<f32>> = ds
                    .categories
                    .iter()
                    .map(|c| {
                        let norm = c.replace('_', " ");
                        let mut parts: Vec<(&[f32], f32)> = Vec::new();
                        for tok in noema_core::tokenize_words(&norm) {
                            if let Some(hits) = engine.memory().lookup_lexeme(&en, &tok) {
                                if let Some((cid, _)) = hits.first() {
                                    if let Some(e) = engine.memory().concept_embedding(*cid) {
                                        parts.push((e, 1.0));
                                    }
                                }
                            }
                        }
                        if parts.is_empty() {
                            deterministic_unit_vec(stable_hash(c.as_bytes()), dim)
                        } else {
                            noema_core::blend_unit_vecs(&parts, dim)
                        }
                    })
                    .collect();
                let mut total = 0usize;
                let mut top1 = 0usize;
                for rec in ds.test.iter().take(48) {
                    let Ok((wav, sr)) = crate::perceptual::read_wav_mono(&rec.audio_path) else {
                        continue;
                    };
                    let Ok(Some(a_emb)) = encs.encode_waveform(&wav, sr) else {
                        continue;
                    };
                    let tgt = noema_core::cosine_similarity(&a_emb, &class_embs[rec.target]);
                    let higher = class_embs
                        .iter()
                        .filter(|ce| noema_core::cosine_similarity(&a_emb, ce) > tgt + 1e-6)
                        .count();
                    total += 1;
                    if higher == 0 {
                        top1 += 1;
                    }
                }
                stats.esc50_samples = total;
                if total > 0 {
                    stats.esc50_top1 = Some(top1 as f32 / total as f32);
                }
            }
        }
        Some(stats)
    } else {
        None
    };

    // Weighted composite score (0..100).
    let qa_pts = 30.0 * qa.overall_accuracy;
    let hyg_pts = if hygiene.quarantined_recall_leaks == 0 && hygiene.provisional_recall_leaks == 0 {
        20.0
    } else {
        (20.0 - 5.0 * (hygiene.quarantined_recall_leaks + hygiene.provisional_recall_leaks) as f32)
            .max(0.0)
    };
    let wm_pts = (if world_model.progress_parity_diff < 1e-4 { 7.0 } else { 0.0 })
        + (if world_model.quasimetric_asymmetric { 6.0 } else { 0.0 })
        + (if world_model.idle_finite_bounded { 7.0 } else { 0.0 });
    let ri_pts = (if router_inner_voice.iv_containment_clean { 10.0 } else { 0.0 })
        + match (
            router_inner_voice.router_cue_swap_flip,
            router_inner_voice.router_semantic_swap_change,
        ) {
            (Some(cf), Some(sf)) if cf <= 0.10 && sf >= 0.85 => 5.0,
            _ => 2.5,
        };
    let plan_pts = (if planning.hazard_hits == 0 { 8.0 } else { 3.0 })
        + (if planning.mean_plan_ms < 12.0 { 4.0 } else { 0.0 })
        + (if planning.min_dist < planning.start_dist - 1.0 { 3.0 } else { 0.0 });
    let composite_score = (qa_pts + hyg_pts + wm_pts + ri_pts + plan_pts).clamp(0.0, 100.0);

    Ok(EvalReport {
        timestamp_unix_secs: now_unix,
        session_label: cfg.session_label.clone(),
        dim,
        concepts,
        quarantined,
        synapses,
        relations,
        episodes,
        qa,
        hygiene,
        world_model,
        router_inner_voice,
        planning,
        perceptual,
        composite_score,
        elapsed_secs: t0.elapsed().as_secs_f32(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::{PartOfSpeech, SemanticCategory};
    use noema_memory::AssociativeMemory;

    use crate::model::{WorkspaceConfig, WorkspaceModel};

    #[test]
    fn eval_suite_runs_cleanly_and_computes_diffs() {
        let dim = 64;
        let device = Device::flex();
        let cfg = WorkspaceConfig {
            dim,
            ..WorkspaceConfig::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let mut mem = AssociativeMemory::new(dim);
        for (w, lang, cat, def) in [
            ("dog", LanguageTag::en(), SemanticCategory::PhysicalObject, "a domestic mammal"),
            ("cão", LanguageTag::pt(), SemanticCategory::PhysicalObject, "um mamífero doméstico"),
            ("forest", LanguageTag::en(), SemanticCategory::Location, "a dense wood of trees"),
            ("floresta", LanguageTag::pt(), SemanticCategory::Location, "uma mata densa"),
            ("river", LanguageTag::en(), SemanticCategory::Location, "a flowing stream of water"),
            ("sun", LanguageTag::en(), SemanticCategory::PhysicalObject, "a bright star"),
            ("rain", LanguageTag::en(), SemanticCategory::Abstract, "water falling from clouds"),
        ] {
            let emb = deterministic_unit_vec(stable_hash(w.as_bytes()), dim);
            let cid = mem
                .insert_concept(cat, PartOfSpeech::Noun, Some(def.to_string()), emb, None, 0)
                .expect("insert");
            mem.bind_lexeme_hebbian(w, lang, cid, 0.95);
        }
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);
        let eval_cfg = EvalConfig {
            session_label: "unit_test".to_string(),
            include_perceptual: false,
            plan_steps: 20,
            data_root: PathBuf::from("data"),
        };
        let rep = run_cognitive_eval(&mut engine, &eval_cfg).expect("eval report");
        assert!(rep.world_model.idle_finite_bounded);
        assert!(rep.world_model.progress_parity_diff < 1e-4);
        assert!(rep.router_inner_voice.iv_containment_clean);
        assert_eq!(rep.hygiene.quarantined_recall_leaks, 0);
        assert!(rep.planning.mean_plan_ms < 12.0);
        assert!(rep.composite_score > 0.0);

        let diff = rep.format_diff(&rep);
        assert!(diff.contains("Composite:"));
        assert!(rep.format_summary().contains("Noema Cognitive Eval Scorecard"));
    }
}
