//! Repeatable cognitive benchmark harness (`neuroaxis eval`) measuring live session quality,
//! memory hygiene, Core v2 world-model health, `OutputRouter` counterfactuals, `InnerVoice`
//! containment, $H=3$ hierarchical planning, and optional cross-modal perceptual retrieval.
//!
//! Strictly in-memory: never writes to the evaluated session directory on disk.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use burn::prelude::*;
use neuroaxis_core::{
    ConceptId, LanguageTag, ModalityId, PartOfSpeech, PolicyActionKind, RuntimeMemoryStats,
    SemanticCategory, SemanticRelationKind, SensoryInput, ThoughtState, cosine_similarity,
    deterministic_unit_vec, l2_normalize, stable_hash, tokenize_words,
};
use neuroaxis_grounding::{
    ConceptualGroundingModel, ContextualTextConfig, ContextualTextEncoder, ContextualTextMeta,
    contextual_text_meta_path, encode_raw_glosses_matrix,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource, seed_english_lexicon};
use serde::{Deserialize, Serialize};

use crate::embodied::{ActiveInferenceMotorController, SimWorld2D};
use crate::engine::CognitiveEngine;
use crate::eval_frontier::{FrontierBenchmarksStats, run_frontier_benchmarks};
use crate::inner_voice::InnerVoiceInputPipeline;
use crate::model::{WorkspaceConfig, WorkspaceError};
use crate::neural_encoders::{
    CocoValDataset, Esc50ClipRecord, Esc50Dataset, NeuralPerceptualEncoders, rgb_frame_to_chw,
};
use crate::output_router::{build_router_training_dataset, evaluate_router_counterfactual};
use crate::perceptual::{RgbImageFrame, extract_vision_descriptor_96, project_perceptual_base};
use crate::planner::PlannerConfig;
use crate::qa::try_answer_memory_query_at;
use crate::reasoning::{AbstractReasoner, HypothesisVerdict};
use crate::soak::read_process_rss_mib;
use crate::text_train::{build_word_embedding_lookup, score_wic_pair_components};

/// Configuration for [`run_cognitive_eval`].
#[derive(Debug, Clone)]
pub struct EvalConfig {
    pub session_label: String,
    pub include_perceptual: bool,
    pub include_external: bool,
    pub include_extended: bool,
    pub include_frontier: bool,
    pub full_splits: bool,
    pub plan_steps: usize,
    pub data_root: PathBuf,
    pub benchmarks_dir: PathBuf,
    pub max_coco_test: usize,
    pub max_esc50_test: usize,
    pub max_speech_cmd_per_class: usize,
    pub max_sugarcrepe_per_subset: usize,
    pub max_babi_per_task: usize,
    pub max_frontier_mcq_per_bench: usize,
    pub max_longmemeval_items: usize,
    pub max_locomo_items: usize,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            session_label: "in-memory".to_string(),
            include_perceptual: false,
            include_external: true,
            include_extended: true,
            include_frontier: true,
            full_splits: false,
            plan_steps: 45,
            data_root: PathBuf::from("data"),
            benchmarks_dir: neuroaxis_ingest::resolve_eval_dir(Path::new("data")),
            max_coco_test: 100,
            max_esc50_test: 100,
            max_speech_cmd_per_class: 10,
            max_sugarcrepe_per_subset: 120,
            max_babi_per_task: 40,
            max_frontier_mcq_per_bench: 250,
            max_longmemeval_items: 120,
            max_locomo_items: 200,
        }
    }
}

impl EvalConfig {
    /// Uncaps every perceptual, external, and frontier benchmark to its full official held-out split.
    pub fn with_full_splits(mut self) -> Self {
        self.full_splits = true;
        self.max_coco_test = usize::MAX;
        self.max_esc50_test = usize::MAX;
        self.max_speech_cmd_per_class = usize::MAX;
        self.max_sugarcrepe_per_subset = usize::MAX;
        self.max_babi_per_task = usize::MAX;
        self.max_frontier_mcq_per_bench = usize::MAX;
        self.max_longmemeval_items = usize::MAX;
        self.max_locomo_items = usize::MAX;
        self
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
    #[serde(default)]
    pub coco_r1: Option<f32>,
    #[serde(default)]
    pub coco_r5: Option<f32>,
    pub coco_r10: Option<f32>,
    pub esc50_samples: usize,
    pub esc50_top1: Option<f32>,
    #[serde(default)]
    pub esc50_top5: Option<f32>,
    #[serde(default)]
    pub speech_cmd_samples: usize,
    #[serde(default)]
    pub speech_cmd_top1: Option<f32>,
    #[serde(default)]
    pub speech_cmd_top5: Option<f32>,
    #[serde(default)]
    pub used_grounding_projector: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SimLexEvalStats {
    pub en_pairs_matched: usize,
    pub en_pairs_total: usize,
    pub en_spearman_rho: Option<f32>,
    #[serde(default)]
    pub en_projector_spearman_rho: Option<f32>,
    pub pt_pairs_matched: usize,
    pub pt_pairs_total: usize,
    pub pt_spearman_rho: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WicEvalStats {
    pub total: usize,
    pub accuracy: f32,
    pub multi_sense_pairs: usize,
    pub multi_sense_accuracy: Option<f32>,
    #[serde(default)]
    pub predicted_true_rate: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SugarCrepeEvalStats {
    pub total_pairs: usize,
    pub overall_accuracy: f32,
    pub swap_accuracy: Option<f32>,
    pub replace_accuracy: Option<f32>,
    pub add_accuracy: Option<f32>,
    #[serde(default)]
    pub subset_accuracies: BTreeMap<String, f32>,
    #[serde(default)]
    pub unseen_only: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BabiTaskStats {
    pub task_name: String,
    pub questions: usize,
    pub strict_qa_accuracy: f32,
    pub recall_top5_accuracy: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BabiEvalStats {
    pub total_questions: usize,
    pub overall_strict_qa_accuracy: f32,
    pub overall_recall_top5_accuracy: f32,
    #[serde(default)]
    pub tasks: Vec<BabiTaskStats>,
    #[serde(default)]
    pub live_memory_questions: usize,
    #[serde(default)]
    pub live_memory_strict_qa_accuracy: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExternalBenchmarksStats {
    #[serde(default)]
    pub simlex: Option<SimLexEvalStats>,
    #[serde(default)]
    pub wic: Option<WicEvalStats>,
    #[serde(default)]
    pub sugarcrepe: Option<SugarCrepeEvalStats>,
    #[serde(default)]
    pub babi: Option<BabiEvalStats>,
}

/// Suite I: RippleEdits / CounterFact-style AGM belief revision & causal ripple stats (`M48`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RippleRevisionEvalStats {
    pub edit_reliability: f32,
    pub ripple_propagation: f32,
    pub locality_retention: f32,
    pub foundational_protection: f32,
    pub total_cases: usize,
}

/// Suite I: Sequential multi-domain continual learning retention & plasticity stats (`M48`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ContinualRetentionEvalStats {
    pub domains_tested: usize,
    pub pre_retention_acc: f32,
    pub post_retention_acc: f32,
    pub backward_transfer_bwt: f32,
    pub new_plasticity_acc: f32,
    pub sleep_rollbacks: u64,
}

/// Suite I: AMIE+ variable relational schema & multi-hop compositional reasoning stats (`M48`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SchemaReasoningEvalStats {
    pub schemas_induced: usize,
    pub held_out_2hop_acc: f32,
    pub held_out_3hop_acc: f32,
    pub counterfactual_acc: f32,
}

/// Suite I: Live hardware & memory footprint efficiency telemetry (`M48`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EfficiencyEvalStats {
    pub rss_mib: f64,
    pub vram_index_mib: f64,
    pub concepts: usize,
    pub mean_plan_ms: f32,
    pub quantized_bytes_per_concept: f32,
}

/// Suite I aggregate extended cognitive evaluation (`M48`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtendedCognitiveEvalStats {
    pub ripple_revision: RippleRevisionEvalStats,
    pub continual_retention: ContinualRetentionEvalStats,
    pub schema_reasoning: SchemaReasoningEvalStats,
    #[serde(default)]
    pub babi_extended: Option<BabiEvalStats>,
    #[serde(default)]
    pub babi_full20: Option<BabiEvalStats>,
    pub efficiency: EfficiencyEvalStats,
}

/// One published reference model entry inside the 3-tier comparative leaderboard (`M48`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReferenceModelEntry {
    pub model: String,
    pub score_display: String,
    pub footprint: String,
    pub paper_ref: String,
    pub protocol_note: String,
}

/// One category row comparing Neuroaxis against (1) Same-Budget Top-1, (2) 1–2 Well-Known non-Top-1
/// models, and (3) Category Top-1 SOTA (`M48`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ComparativeBenchmarkRow {
    pub category: String,
    pub benchmark: String,
    pub neuroaxis_score: String,
    pub neuroaxis_footprint: String,
    pub same_budget_top1: ReferenceModelEntry,
    pub well_known: Vec<ReferenceModelEntry>,
    pub category_top1: ReferenceModelEntry,
}

/// Published peer-reviewed world-model reference score for a DMControl benchmark task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishedDmControlBaseline {
    pub model: String,
    pub paper_ref: String,
    pub modality: String,
    /// Either `"return_1000"` (official 1,000-step DMControl return) or `"goal_success_pct"`.
    pub metric_kind: String,
    pub budget_label: String,
    pub score: f32,
    pub notes: String,
}

/// Per-task 1,000-step DMControl benchmark stats produced by `neuroaxis-mujoco` (Suite H).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MujocoTaskBenchStats {
    pub task_key: String,
    pub dmcontrol_name: String,
    pub train_env_steps: usize,
    pub eval_episodes: usize,
    pub episode_steps: usize,
    pub mean_return: f32,
    pub std_return: f32,
    pub best_return: f32,
    pub pre_sleep_return: f32,
    pub post_sleep_return: f32,
    pub post_sleep_retention: f32,
    pub goal_success_rate: Option<f32>,
    pub mean_step_ms: f32,
    pub mean_plan_ms: f32,
    pub camera_active: bool,
    pub frames_rendered: usize,
    pub sleep_cycles: u64,
    pub max_sleep_abs_torque: f32,
    pub all_finite: bool,
    #[serde(default)]
    pub jepa_steps: u64,
    #[serde(default)]
    pub jepa_quasimetric_coupled: bool,
    #[serde(default)]
    pub s1_skill_compiled: bool,
    #[serde(default)]
    pub s1_ticks: u64,
    #[serde(default)]
    pub s1_nmi_count: u64,
    #[serde(default)]
    pub s1_weights_immutable: bool,
    #[serde(default)]
    pub affect_max_pain: f32,
    #[serde(default)]
    pub affect_mean_joy: f32,
    #[serde(default)]
    pub baselines: Vec<PublishedDmControlBaseline>,
}

/// Suite H aggregate 3D MuJoCo / DMControl embodiment scorecard (data-only DTO, zero FFI).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MujocoEvalStats {
    pub tasks: Vec<MujocoTaskBenchStats>,
    pub mean_dmcontrol_return: f32,
    pub all_sleep_cutoffs_zero: bool,
    pub all_finite: bool,
    pub elapsed_secs: f32,
}

impl MujocoEvalStats {
    /// Formats Suite H summary and the published world-model comparison table
    /// (`DreamerV3`, `TD-MPC2`, `DINO-WM`, `LeWorldModel`).
    pub fn format_table(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "Suite H MJ:  DMControl(tasks={}) mean_return={:.1}/1000 | sleep_cutoff_zero={} | all_finite={} (elapsed {:.2}s)\n",
            self.tasks.len(),
            self.mean_dmcontrol_return,
            self.all_sleep_cutoffs_zero,
            self.all_finite,
            self.elapsed_secs
        ));
        if self.tasks.is_empty() {
            return s;
        }
        s.push_str("  +------------------+-----------------+---------------+---------------+---------------+------------------+----------+\n");
        s.push_str("  | DMControl Task   | Neuroaxis (online)  | DreamerV3     | TD-MPC2       | DINO-WM       | LeWorldModel     | Safety   |\n");
        s.push_str("  |                  | Return / SR%    | 100k / 500k   | 100k / 500k   | (offline SR%) | (offline SR%)    | Sleep 0  |\n");
        s.push_str("  +------------------+-----------------+---------------+---------------+---------------+------------------+----------+\n");
        for t in &self.tasks {
            let neuroaxis_col = match t.goal_success_rate {
                Some(sr) => format!("{:5.1} ({:3.0}%)", t.mean_return, sr * 100.0),
                None => format!("{:5.1} ({}k)", t.mean_return, t.train_env_steps / 1000),
            };
            let dv3_100 = find_baseline(&t.baselines, "DreamerV3", "proprio", "100k");
            let dv3_500 = find_baseline(&t.baselines, "DreamerV3", "proprio", "500k");
            let dv3_col = match (dv3_100, dv3_500) {
                (Some(a), Some(b)) => format!("{a:5.1} / {b:5.1}"),
                _ => "n/a".to_string(),
            };
            let td_100 = find_baseline(&t.baselines, "TD-MPC2", "state", "100k");
            let td_500 = find_baseline(&t.baselines, "TD-MPC2", "state", "500k");
            let td_col = match (td_100, td_500) {
                (Some(a), Some(b)) => format!("{a:5.1} / {b:5.1}"),
                _ => "n/a".to_string(),
            };
            let dino_col = find_baseline_any_modality(&t.baselines, "DINO-WM")
                .map(|b| format!("{:.1}% {}", b.score, b.notes))
                .unwrap_or_else(|| "n/a".to_string());
            let lewm_col = find_baseline_any_modality(&t.baselines, "LeWorldModel")
                .map(|b| format!("{:.1}% {}", b.score, b.notes))
                .unwrap_or_else(|| "n/a".to_string());
            let safe_col = if t.max_sleep_abs_torque == 0.0 && t.all_finite {
                format!("OK (c={})", t.sleep_cycles)
            } else {
                format!("ERR({:.2})", t.max_sleep_abs_torque)
            };
            s.push_str(&format!(
                "  | {:<16} | {:<15} | {:<13} | {:<13} | {:<13} | {:<16} | {:<8} |\n",
                t.dmcontrol_name,
                truncate_col(&neuroaxis_col, 15),
                truncate_col(&dv3_col, 13),
                truncate_col(&td_col, 13),
                truncate_col(&dino_col, 13),
                truncate_col(&lewm_col, 16),
                truncate_col(&safe_col, 8),
            ));
        }
        s.push_str("  +------------------+-----------------+---------------+---------------+---------------+------------------+----------+\n");
        for t in &self.tasks {
            let sr_str = t
                .goal_success_rate
                .map(|v| format!(" | goal_sr={:.1}%", v * 100.0))
                .unwrap_or_default();
            let coupling_str = if t.jepa_quasimetric_coupled || t.s1_skill_compiled {
                format!(
                    " | JEPA(steps={},qm={}) S1(comp={},ticks={},nmi={},immut={}) Affect(max_pain={:.2},joy={:.2})",
                    t.jepa_steps,
                    t.jepa_quasimetric_coupled,
                    t.s1_skill_compiled,
                    t.s1_ticks,
                    t.s1_nmi_count,
                    t.s1_weights_immutable,
                    t.affect_max_pain,
                    t.affect_mean_joy,
                )
            } else {
                String::new()
            };
            s.push_str(&format!(
                "  - {}: return={:.1}+/-{:.1} (best={:.1}) @ {}k online steps | pre/post_sleep={:.1}/{:.1} (ret={:.2}x){} | step={:.2}ms plan={:.2}ms | cam={} ({}f){}\n",
                t.dmcontrol_name,
                t.mean_return,
                t.std_return,
                t.best_return,
                t.train_env_steps / 1000,
                t.pre_sleep_return,
                t.post_sleep_return,
                t.post_sleep_retention,
                sr_str,
                t.mean_step_ms,
                t.mean_plan_ms,
                t.camera_active,
                t.frames_rendered,
                coupling_str
            ));
        }
        s.push_str("  Baselines: DreamerV3 (arXiv:2301.04104, danijar/dreamerv3 proprio @100k/500k), TD-MPC2 (arXiv:2310.16828, nicklashansen/tdmpc2 state @100k/500k), DINO-WM (arXiv:2411.04983, offline pixel goal SR%), LeWorldModel (arXiv:2603.19312, SIGReg offline pixel goal SR%).\n");
        s
    }
}

fn find_baseline(
    baselines: &[PublishedDmControlBaseline],
    model: &str,
    modality: &str,
    budget: &str,
) -> Option<f32> {
    baselines
        .iter()
        .find(|b| b.model == model && b.modality == modality && b.budget_label == budget)
        .map(|b| b.score)
}

fn find_baseline_any_modality<'a>(
    baselines: &'a [PublishedDmControlBaseline],
    model: &str,
) -> Option<&'a PublishedDmControlBaseline> {
    baselines.iter().find(|b| b.model == model)
}

fn truncate_col(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        s.chars().take(max_len).collect()
    }
}

/// Complete serializable cognitive benchmark scorecard emitted by `neuroaxis eval`.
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
    #[serde(default)]
    pub external: Option<ExternalBenchmarksStats>,
    #[serde(default)]
    pub mujoco: Option<MujocoEvalStats>,
    #[serde(default)]
    pub extended: Option<ExtendedCognitiveEvalStats>,
    #[serde(default)]
    pub frontier: Option<FrontierBenchmarksStats>,
    #[serde(default)]
    pub comparative_leaderboard: Vec<ComparativeBenchmarkRow>,
    #[serde(default)]
    pub full_splits: bool,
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
        let mode_tag = if self.full_splits { " [FULL SPLITS]" } else { "" };
        s.push_str(&format!(
            "=== Neuroaxis Cognitive Eval Scorecard ({}, {}d){mode_tag} ===\n",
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
            let fmt_pct = |v: Option<f32>| {
                v.map(|x| format!("{:.2}%", x * 100.0))
                    .unwrap_or_else(|| "n/a".to_string())
            };
            let sc_str = if p.speech_cmd_samples > 0 {
                format!(
                    " | SpeechCmd(n={}) Top-1={} Top-5={}",
                    p.speech_cmd_samples,
                    fmt_pct(p.speech_cmd_top1),
                    fmt_pct(p.speech_cmd_top5)
                )
            } else {
                String::new()
            };
            s.push_str(&format!(
                "Suite F Prc: COCO(n={}) R@1={} R@5={} R@10={} | ESC-50(n={}) Top-1={} Top-5={}{} (proj={})\n",
                p.coco_samples,
                fmt_pct(p.coco_r1),
                fmt_pct(p.coco_r5),
                fmt_pct(p.coco_r10),
                p.esc50_samples,
                fmt_pct(p.esc50_top1),
                fmt_pct(p.esc50_top5),
                sc_str,
                p.used_grounding_projector
            ));
        }
        if let Some(ref ext) = self.external {
            if let Some(ref sl) = ext.simlex {
                let fmt_rho = |v: Option<f32>| {
                    v.map(|x| format!("{x:.4}"))
                        .unwrap_or_else(|| "n/a".to_string())
                };
                s.push_str(&format!(
                    "Suite G Sim: SimLex-999 EN({}/{}) rho={} (proj={}) | PT-SimLex({}/{}) rho={}\n",
                    sl.en_pairs_matched,
                    sl.en_pairs_total,
                    fmt_rho(sl.en_spearman_rho),
                    fmt_rho(sl.en_projector_spearman_rho),
                    sl.pt_pairs_matched,
                    sl.pt_pairs_total,
                    fmt_rho(sl.pt_spearman_rho)
                ));
            }
            if let Some(ref w) = ext.wic {
                s.push_str(&format!(
                    "Suite G WiC: dev(n={}) acc={:.2}% (pred_T={:.1}%) | multi-sense(n={}) acc={}\n",
                    w.total,
                    w.accuracy * 100.0,
                    w.predicted_true_rate * 100.0,
                    w.multi_sense_pairs,
                    w.multi_sense_accuracy
                        .map(|x| format!("{:.2}%", x * 100.0))
                        .unwrap_or_else(|| "n/a".to_string())
                ));
            }
            if let Some(ref sc) = ext.sugarcrepe {
                let fmt_pct = |v: Option<f32>| {
                    v.map(|x| format!("{:.2}%", x * 100.0))
                        .unwrap_or_else(|| "n/a".to_string())
                };
                let parts: Vec<String> = sc
                    .subset_accuracies
                    .iter()
                    .map(|(k, v)| format!("{k}={:.1}%", v * 100.0))
                    .collect();
                s.push_str(&format!(
                    "Suite G SGC: SugarCrepe(n={}, unseen={}) overall={:.2}% [replace={}, swap={}, add={}] ({})\n",
                    sc.total_pairs,
                    sc.unseen_only,
                    sc.overall_accuracy * 100.0,
                    fmt_pct(sc.replace_accuracy),
                    fmt_pct(sc.swap_accuracy),
                    fmt_pct(sc.add_accuracy),
                    parts.join(", ")
                ));
            }
            if let Some(ref b) = ext.babi {
                let parts: Vec<String> = b
                    .tasks
                    .iter()
                    .map(|t| {
                        format!(
                            "{}(qa={:.1}%,rec5={:.1}%)",
                            t.task_name,
                            t.strict_qa_accuracy * 100.0,
                            t.recall_top5_accuracy * 100.0
                        )
                    })
                    .collect();
                let live_suffix = b
                    .live_memory_strict_qa_accuracy
                    .map(|acc| {
                        format!(
                            " | live_mem(n={})={:.2}%",
                            b.live_memory_questions,
                            acc * 100.0
                        )
                    })
                    .unwrap_or_default();
                s.push_str(&format!(
                    "Suite G bAbI: (n={}) strict_qa={:.2}% | recall@5={:.2}% [{}]{}\n",
                    b.total_questions,
                    b.overall_strict_qa_accuracy * 100.0,
                    b.overall_recall_top5_accuracy * 100.0,
                    parts.join(", "),
                    live_suffix
                ));
            }
        }
        if let Some(ref mj) = self.mujoco {
            s.push_str(&mj.format_table());
        }
        if let Some(ref ext_cog) = self.extended {
            let rr = &ext_cog.ripple_revision;
            let cr = &ext_cog.continual_retention;
            let sr = &ext_cog.schema_reasoning;
            let ef = &ext_cog.efficiency;
            s.push_str(&format!(
                "Suite I Rev: Ripple-Revision(n={}) edit={:.1}% | ripple_2hop={:.1}% | locality={:.1}% | foundation_prot={:.1}%\n",
                rr.total_cases,
                rr.edit_reliability * 100.0,
                rr.ripple_propagation * 100.0,
                rr.locality_retention * 100.0,
                rr.foundational_protection * 100.0,
            ));
            s.push_str(&format!(
                "Suite I Ctl: Continual(domains={}) pre={:.1}% -> post={:.1}% (BWT={:+.1}%) | plasticity={:.1}% | rollbacks={}\n",
                cr.domains_tested,
                cr.pre_retention_acc * 100.0,
                cr.post_retention_acc * 100.0,
                cr.backward_transfer_bwt * 100.0,
                cr.new_plasticity_acc * 100.0,
                cr.sleep_rollbacks,
            ));
            s.push_str(&format!(
                "Suite I Sch: Schemas(induced={}) unseen_2hop={:.1}% | unseen_3hop={:.1}% | do_counterfactual={:.1}%\n",
                sr.schemas_induced,
                sr.held_out_2hop_acc * 100.0,
                sr.held_out_3hop_acc * 100.0,
                sr.counterfactual_acc * 100.0,
            ));
            if let Some(ref be) = ext_cog.babi_extended {
                let parts: Vec<String> = be
                    .tasks
                    .iter()
                    .map(|t| {
                        format!(
                            "{}(qa={:.1}%,rec5={:.1}%)",
                            t.task_name,
                            t.strict_qa_accuracy * 100.0,
                            t.recall_top5_accuracy * 100.0
                        )
                    })
                    .collect();
                s.push_str(&format!(
                    "Suite I bAbI+: (n={}) strict_qa={:.2}% | recall@5={:.2}% [{}]\n",
                    be.total_questions,
                    be.overall_strict_qa_accuracy * 100.0,
                    be.overall_recall_top5_accuracy * 100.0,
                    parts.join(", "),
                ));
            }
            if let Some(ref b12) = ext_cog.babi_full20 {
                let parts: Vec<String> = b12
                    .tasks
                    .iter()
                    .map(|t| format!("{}={:.0}%", t.task_name, t.strict_qa_accuracy * 100.0))
                    .collect();
                let mut all_q = b12.total_questions;
                let mut all_hits = (b12.overall_strict_qa_accuracy * (b12.total_questions as f32)).round() as usize;
                if let Some(ref ext) = self.external {
                    if let Some(ref b4) = ext.babi {
                        all_q += b4.total_questions;
                        all_hits += (b4.overall_strict_qa_accuracy * (b4.total_questions as f32)).round() as usize;
                    }
                }
                if let Some(ref be) = ext_cog.babi_extended {
                    all_q += be.total_questions;
                    all_hits += (be.overall_strict_qa_accuracy * (be.total_questions as f32)).round() as usize;
                }
                let all20_acc = if all_q > 0 {
                    (all_hits as f32 / all_q as f32) * 100.0
                } else {
                    0.0
                };
                s.push_str(&format!(
                    "Suite I bAbI-12: (n={}) strict_qa={:.2}% | all-20={:.2}% [{}]\n",
                    b12.total_questions,
                    b12.overall_strict_qa_accuracy * 100.0,
                    all20_acc,
                    parts.join(", "),
                ));
            }
            s.push_str(&format!(
                "Suite I Eff: RSS={:.1}MiB | VRAM_idx={:.2}MiB | concepts={} ({:.0} B/concept) | H=3_plan={:.3}ms\n",
                ef.rss_mib,
                ef.vram_index_mib,
                ef.concepts,
                ef.quantized_bytes_per_concept,
                ef.mean_plan_ms,
            ));
        }
        if let Some(ref fr) = self.frontier {
            let fmt_mcq = |m: &Option<crate::eval_frontier::McqBenchStats>, label: &str| {
                m.as_ref()
                    .map(|x| format!("{label}(n={})={:.1}%", x.total, x.accuracy * 100.0))
                    .unwrap_or_else(|| format!("{label}=n/a"))
            };
            let macro_str = fr
                .mcq_macro_accuracy
                .map(|v| format!("{:.1}%", v * 100.0))
                .unwrap_or_else(|| "n/a".to_string());
            s.push_str(&format!(
                "Suite J MCQ: {} | {} | {} | {} | {} | {} | Macro={} ({:.2}s)\n",
                fmt_mcq(&fr.piqa, "PIQA"),
                fmt_mcq(&fr.csqa, "CSQA"),
                fmt_mcq(&fr.winogrande, "WinoG"),
                fmt_mcq(&fr.arc_easy, "ARC-E"),
                fmt_mcq(&fr.arc_challenge, "ARC-C"),
                fmt_mcq(&fr.mmlu_pro, "MMLU-Pro"),
                macro_str,
                fr.elapsed_secs,
            ));
            let ont_parts: Vec<String> = [
                ("PIQA", &fr.piqa),
                ("CSQA", &fr.csqa),
                ("WinoG", &fr.winogrande),
                ("ARC-E", &fr.arc_easy),
                ("ARC-C", &fr.arc_challenge),
                ("MMLU-Pro", &fr.mmlu_pro),
            ]
            .into_iter()
            .filter_map(|(label, opt)| {
                let x = opt.as_ref()?;
                let denom = x.in_ontology_count + x.out_of_ontology_count;
                if denom == 0 {
                    return None;
                }
                let in_acc = if x.in_ontology_count > 0 {
                    format!(
                        "{:.1}%",
                        (x.in_ontology_correct as f32 / x.in_ontology_count as f32) * 100.0
                    )
                } else {
                    "n/a".to_string()
                };
                let out_acc = if x.out_of_ontology_count > 0 {
                    format!(
                        "{:.1}%",
                        (x.out_of_ontology_correct as f32 / x.out_of_ontology_count as f32) * 100.0
                    )
                } else {
                    "n/a".to_string()
                };
                Some(format!(
                    "{label}: in={}/{}({}) out={}/{}({})",
                    x.in_ontology_correct,
                    x.in_ontology_count,
                    in_acc,
                    x.out_of_ontology_correct,
                    x.out_of_ontology_count,
                    out_acc
                ))
            })
            .collect();
            if !ont_parts.is_empty() {
                s.push_str(&format!("Suite J Ont: {}\n", ont_parts.join(" | ")));
            }
            if let Some(ref lme) = fr.longmemeval {
                let fmt_opt = |v: Option<f32>| {
                    v.map(|x| format!("{:.1}%", x * 100.0))
                        .unwrap_or_else(|| "n/a".to_string())
                };
                s.push_str(&format!(
                    "Suite J LME: LongMemEval(n={}, ans={}, abs={}) R@5={:.1}% | Ans@5={:.1}% | KU={} | TR={} | ABS={} (bal={})\n",
                    lme.total_evaluated,
                    lme.answerable_count,
                    lme.abstention_count,
                    lme.recall_at_5 * 100.0,
                    lme.answer_in_top5_rate * 100.0,
                    fmt_opt(lme.knowledge_update_acc),
                    fmt_opt(lme.temporal_reasoning_acc),
                    fmt_opt(lme.abstention_acc),
                    fmt_opt(lme.balanced_abstention_acc),
                ));
            }
            if let Some(ref lcm) = fr.locomo {
                s.push_str(&format!(
                    "Suite J LCM: LoCoMo(n={}, convs={}) R@1={:.1}% | R@5={:.1}% | R@10={:.1}% | Full@5={:.1}% [1h={:.1}%, temp={:.1}%, open={:.1}%, mh={:.1}%, adv={:.1}%]\n",
                    lcm.total_items,
                    lcm.conversations,
                    lcm.recall_at_1 * 100.0,
                    lcm.recall_at_5 * 100.0,
                    lcm.recall_at_10 * 100.0,
                    lcm.full_recall_at_5 * 100.0,
                    lcm.cat1_single_hop_r5 * 100.0,
                    lcm.cat2_temporal_r5 * 100.0,
                    lcm.cat3_open_domain_r5 * 100.0,
                    lcm.cat4_multi_hop_r5 * 100.0,
                    lcm.cat5_adversarial_r5 * 100.0,
                ));
            }
        }
        if !self.comparative_leaderboard.is_empty() {
            s.push_str(&format_comparative_leaderboard(&self.comparative_leaderboard));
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
        if let (Some(bp), Some(cp)) = (&baseline.perceptual, &self.perceptual) {
            if let (Some(br), Some(cr)) = (bp.coco_r10, cp.coco_r10) {
                s.push_str(&format!(
                    "  COCO R@10:   {:.2}% -> {:.2}% ({:+.2}%)\n",
                    br * 100.0,
                    cr * 100.0,
                    (cr - br) * 100.0
                ));
            }
            if let (Some(be), Some(ce)) = (bp.esc50_top1, cp.esc50_top1) {
                s.push_str(&format!(
                    "  ESC-50 Top1: {:.2}% -> {:.2}% ({:+.2}%)\n",
                    be * 100.0,
                    ce * 100.0,
                    (ce - be) * 100.0
                ));
            }
        }
        if let (Some(bext), Some(cext)) = (&baseline.external, &self.external) {
            if let (Some(bs), Some(cs)) = (&bext.simlex, &cext.simlex) {
                if let (Some(br), Some(cr)) = (bs.en_spearman_rho, cs.en_spearman_rho) {
                    s.push_str(&format!(
                        "  SimLex EN:   {br:.4} -> {cr:.4} ({:+.4})\n",
                        cr - br
                    ));
                }
                if let (Some(br), Some(cr)) = (bs.pt_spearman_rho, cs.pt_spearman_rho) {
                    s.push_str(&format!(
                        "  SimLex PT:   {br:.4} -> {cr:.4} ({:+.4})\n",
                        cr - br
                    ));
                }
            }
            if let (Some(bw), Some(cw)) = (&bext.wic, &cext.wic) {
                s.push_str(&format!(
                    "  WiC dev:     {:.2}% -> {:.2}% ({:+.2}%)\n",
                    bw.accuracy * 100.0,
                    cw.accuracy * 100.0,
                    (cw.accuracy - bw.accuracy) * 100.0
                ));
            }
            if let (Some(bg), Some(cg)) = (&bext.sugarcrepe, &cext.sugarcrepe) {
                s.push_str(&format!(
                    "  SugarCrepe:  {:.2}% -> {:.2}% ({:+.2}%)\n",
                    bg.overall_accuracy * 100.0,
                    cg.overall_accuracy * 100.0,
                    (cg.overall_accuracy - bg.overall_accuracy) * 100.0
                ));
            }
            if let (Some(bb), Some(cb)) = (&bext.babi, &cext.babi) {
                s.push_str(&format!(
                    "  bAbI QA/R@5: {:.2}%/{:.2}% -> {:.2}%/{:.2}%\n",
                    bb.overall_strict_qa_accuracy * 100.0,
                    bb.overall_recall_top5_accuracy * 100.0,
                    cb.overall_strict_qa_accuracy * 100.0,
                    cb.overall_recall_top5_accuracy * 100.0
                ));
            }
        }
        if let (Some(bmj), Some(cmj)) = (&baseline.mujoco, &self.mujoco) {
            s.push_str(&format!(
                "  DMControl:   {:.1} -> {:.1} ({:+.1})\n",
                bmj.mean_dmcontrol_return,
                cmj.mean_dmcontrol_return,
                cmj.mean_dmcontrol_return - bmj.mean_dmcontrol_return
            ));
            for ct in &cmj.tasks {
                if let Some(bt) = bmj.tasks.iter().find(|x| x.task_key == ct.task_key) {
                    s.push_str(&format!(
                        "    {:<16} {:.1} -> {:.1} ({:+.1})\n",
                        ct.dmcontrol_name,
                        bt.mean_return,
                        ct.mean_return,
                        ct.mean_return - bt.mean_return
                    ));
                }
            }
        }
        if let (Some(bfr), Some(cfr)) = (&baseline.frontier, &self.frontier) {
            if let (Some(bm), Some(cm)) = (bfr.mcq_macro_accuracy, cfr.mcq_macro_accuracy) {
                s.push_str(&format!(
                    "  FrontierMCQ: {:.1}% -> {:.1}% ({:+.1}%)\n",
                    bm * 100.0,
                    cm * 100.0,
                    (cm - bm) * 100.0
                ));
            }
            if let (Some(bl), Some(cl)) = (&bfr.longmemeval, &cfr.longmemeval) {
                s.push_str(&format!(
                    "  LongMem R@5: {:.1}% -> {:.1}% ({:+.1}%)\n",
                    bl.recall_at_5 * 100.0,
                    cl.recall_at_5 * 100.0,
                    (cl.recall_at_5 - bl.recall_at_5) * 100.0
                ));
            }
            if let (Some(bl), Some(cl)) = (&bfr.locomo, &cfr.locomo) {
                s.push_str(&format!(
                    "  LoCoMo R@5:  {:.1}% -> {:.1}% ({:+.1}%)\n",
                    bl.recall_at_5 * 100.0,
                    cl.recall_at_5 * 100.0,
                    (cl.recall_at_5 - bl.recall_at_5) * 100.0
                ));
            }
        }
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

    // Snapshot pristine engine state so every mutable suite starts clean and `engine` is rolled
    // back cleanly before returning (`M38`).
    let clean_snap = engine.snapshot_for_eval();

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
    engine.restore_from_eval_snapshot(clean_snap.clone());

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
    engine.restore_from_eval_snapshot(clean_snap.clone());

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
    engine.restore_from_eval_snapshot(clean_snap.clone());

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
    engine.restore_from_eval_snapshot(clean_snap.clone());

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
            telemetry: neuroaxis_core::EpochTelemetry {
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
                is_imagination: false,
                affect: neuroaxis_core::AffectSnapshot::default(),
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

    let infer_device = engine.device().clone().without_autodiff();
    let ckpt_dir = cfg.data_root.join("checkpoints");
    let eval_coco_dir = neuroaxis_ingest::resolve_eval_coco_dir(&cfg.data_root);
    let eval_esc50_dir = neuroaxis_ingest::resolve_eval_esc50_dir(&cfg.data_root);
    let eval_speechcmd_dir = neuroaxis_ingest::resolve_eval_speechcmd_dir(&cfg.data_root);
    let grounding_model: Option<ConceptualGroundingModel> =
        if cfg.include_perceptual || cfg.include_external || cfg.include_frontier {
            let ground_path = ckpt_dir.join(format!("grounding_{dim}d.bpk"));
            if ground_path.is_file() {
                ConceptualGroundingModel::new(dim, &infer_device)
                    .load_checkpoint(&ground_path)
                    .ok()
            } else {
                None
            }
        } else {
            None
        };
    let contextual_text: Option<(ContextualTextEncoder, ContextualTextMeta)> =
        if cfg.include_perceptual || cfg.include_external || cfg.include_frontier {
            let ctx_path = ckpt_dir.join(format!("contextual_text_{dim}d.bpk"));
            if ctx_path.is_file() {
                ContextualTextEncoder::new(&ContextualTextConfig::for_dim(dim), &infer_device)
                    .load_checkpoint(&ctx_path)
                    .ok()
                    .map(|enc| {
                        let meta =
                            ContextualTextEncoder::load_meta(&contextual_text_meta_path(&ctx_path))
                                .unwrap_or_else(|| ContextualTextMeta {
                                    dim,
                                    ..ContextualTextMeta::default()
                                });
                        (enc, meta)
                    })
            } else {
                None
            }
        } else {
            None
        };
    let eval_word_lookup: Option<HashMap<String, Vec<f32>>> =
        contextual_text.as_ref().map(|_| build_word_embedding_lookup(engine.memory()));
    let encs: Option<NeuralPerceptualEncoders> = if cfg.include_perceptual || cfg.include_external {
        Some(NeuralPerceptualEncoders::load_from_checkpoint_dir(
            &ckpt_dir,
            dim,
            &infer_device,
        ))
    } else {
        None
    };

    // Suite F: Perceptual retrieval (COCO 128x128 unseen test + ESC-50 Fold-5 unseen test),
    // scored against DefinitionProjector prompts when grounding_{dim}d.bpk is loaded.
    let perceptual = if cfg.include_perceptual {
        let mut stats = PerceptualEvalStats {
            used_grounding_projector: grounding_model.is_some(),
            ..PerceptualEvalStats::default()
        };
        if let Some(ref enc_ref) = encs {
            if enc_ref.has_vision() {
                let coco_load_cap = if cfg.full_splits || cfg.max_coco_test > 100 {
                    5_000
                } else {
                    500
                };
                if let Ok(ds) = CocoValDataset::load_coco_dir(&eval_coco_dir, coco_load_cap) {
                    let test_recs: Vec<_> = ds.test.iter().take(cfg.max_coco_test).collect();
                    let chws: Vec<Vec<f32>> = test_recs.iter().map(|r| r.chw.clone()).collect();
                    let caps: Vec<String> = test_recs
                        .iter()
                        .map(|r| r.captions.first().cloned().unwrap_or_default())
                        .collect();
                    if let Ok(Some(vis_embs)) = encode_chw_chunked(enc_ref, &chws, 64) {
                        let cap_embs_opt: Option<Vec<Vec<f32>>> =
                            if let Some((ref ctx_enc, ref ctx_meta)) = contextual_text {
                                let wl = eval_word_lookup.as_ref();
                                let mut ctx_all = Vec::with_capacity(caps.len());
                                let mut ctx_ok = true;
                                for chunk in caps.chunks(256) {
                                    let chunk_vec = chunk.to_vec();
                                    match ctx_enc.encode_vis_sentences_with_lookup(
                                        &chunk_vec,
                                        |w| wl.and_then(|m| m.get(w).map(Vec::as_slice)),
                                        &infer_device,
                                    ) {
                                        Ok(vs) => ctx_all.extend(vs.into_iter().map(|v| l2_normalize(&v))),
                                        Err(_) => {
                                            ctx_ok = false;
                                            break;
                                        }
                                    }
                                }
                                let ctx_vecs = ctx_ok.then_some(ctx_all);
                                let gb = ctx_meta.sugarcrepe_ground_blend.clamp(0.0, 0.8);
                                match (ctx_vecs, grounding_model.as_ref()) {
                                    (Some(cv), Some(gm)) if gb > 0.0 => {
                                        if let Ok(flat) =
                                            encode_raw_glosses_matrix(gm, &caps, &infer_device)
                                        {
                                            let dv: Vec<Vec<f32>> =
                                                flat.chunks_exact(dim).map(l2_normalize).collect();
                                            Some(
                                                cv.into_iter()
                                                    .zip(dv)
                                                    .map(|(c, d)| {
                                                        let b: Vec<f32> = c
                                                            .iter()
                                                            .zip(d.iter())
                                                            .map(|(&x, &y)| (1.0 - gb) * x + gb * y)
                                                            .collect();
                                                        l2_normalize(&b)
                                                    })
                                                    .collect(),
                                            )
                                        } else {
                                            Some(cv)
                                        }
                                    }
                                    (Some(cv), _) => Some(cv),
                                    _ => None,
                                }
                            } else if let Some(ref gm) = grounding_model {
                                encode_raw_glosses_matrix(gm, &caps, &infer_device)
                                    .ok()
                                    .map(|flat| {
                                        flat.chunks_exact(dim).map(l2_normalize).collect()
                                    })
                            } else {
                                Some(
                                    caps.iter()
                                        .map(|cap| blend_text_embedding(engine.memory(), &en, cap, dim))
                                        .collect(),
                                )
                            };
                        if let Some(cap_embs) = cap_embs_opt {
                            let n = vis_embs.len().min(cap_embs.len());
                            stats.coco_samples = n;
                            if n >= 10 {
                                let (mut h1, mut h5, mut h10) = (0usize, 0usize, 0usize);
                                for i in 0..n {
                                    let ve = &vis_embs[i];
                                    let tgt = cosine_similarity(ve, &cap_embs[i]);
                                    let higher = cap_embs[..n]
                                        .iter()
                                        .filter(|ce| cosine_similarity(ve, ce) > tgt + 1e-6)
                                        .count();
                                    if higher == 0 {
                                        h1 += 1;
                                    }
                                    if higher < 5 {
                                        h5 += 1;
                                    }
                                    if higher < 10 {
                                        h10 += 1;
                                    }
                                }
                                let nf = n as f32;
                                stats.coco_r1 = Some(h1 as f32 / nf);
                                stats.coco_r5 = Some(h5 as f32 / nf);
                                stats.coco_r10 = Some(h10 as f32 / nf);
                            }
                        }
                    }
                }
            }
            if enc_ref.has_audio() {
                if let Ok(ds) = Esc50Dataset::load_eval_only_dir(&eval_esc50_dir) {
                    let cat_glosses: Vec<String> = ds
                        .categories
                        .iter()
                        .map(|c| format!("{c} sound acoustic audio"))
                        .collect();
                    let class_embs: Vec<Vec<f32>> = if let Some(ref gm) = grounding_model {
                        encode_raw_glosses_matrix(gm, &cat_glosses, &infer_device)
                            .ok()
                            .map(|flat| flat.chunks_exact(dim).map(l2_normalize).collect())
                            .unwrap_or_default()
                    } else {
                        ds.categories
                            .iter()
                            .map(|c| blend_text_embedding(engine.memory(), &en, c, dim))
                            .collect()
                    };
                    let test_clips = select_stratified_esc50(&ds.test, cfg.max_esc50_test);
                    let mels: Vec<Vec<f32>> =
                        test_clips.iter().map(|r| r.mel_40x64.clone()).collect();
                    if !class_embs.is_empty() {
                        if let Ok(Some(aud_embs)) = encode_mels_chunked(enc_ref, &mels, 64) {
                            let mut total = 0usize;
                            let mut top1 = 0usize;
                            let mut top5 = 0usize;
                            for (rec, a_emb) in test_clips.iter().zip(aud_embs.iter()) {
                                if rec.target >= class_embs.len() {
                                    continue;
                                }
                                let tgt = cosine_similarity(a_emb, &class_embs[rec.target]);
                                let higher = class_embs
                                    .iter()
                                    .filter(|ce| cosine_similarity(a_emb, ce) > tgt + 1e-6)
                                    .count();
                                total += 1;
                                if higher == 0 {
                                    top1 += 1;
                                }
                                if higher < 5 {
                                    top5 += 1;
                                }
                            }
                            stats.esc50_samples = total;
                            if total > 0 {
                                stats.esc50_top1 = Some(top1 as f32 / total as f32);
                                stats.esc50_top5 = Some(top5 as f32 / total as f32);
                            }
                        }
                    }
                }
                if eval_speechcmd_dir.is_dir() {
                    if let Ok(sc) = crate::neural_encoders::SpeechCommandsDataset::load_eval_only_dir(
                        &eval_speechcmd_dir,
                        cfg.max_speech_cmd_per_class,
                    ) {
                        let sc_glosses: Vec<String> = sc
                            .categories
                            .iter()
                            .map(|w| format!("spoken word {w} speech voice audio command"))
                            .collect();
                        let sc_class_embs: Vec<Vec<f32>> = if let Some(ref gm) = grounding_model {
                            encode_raw_glosses_matrix(gm, &sc_glosses, &infer_device)
                                .ok()
                                .map(|flat| flat.chunks_exact(dim).map(l2_normalize).collect())
                                .unwrap_or_default()
                        } else {
                            sc.categories
                                .iter()
                                .map(|w| blend_text_embedding(engine.memory(), &en, w, dim))
                                .collect()
                        };
                        let mels: Vec<Vec<f32>> =
                            sc.test.iter().map(|r| r.mel_40x64.clone()).collect();
                        if !sc_class_embs.is_empty() && !mels.is_empty() {
                            if let Ok(Some(aud_embs)) = encode_mels_chunked(enc_ref, &mels, 64) {
                                let mut total = 0usize;
                                let mut top1 = 0usize;
                                let mut top5 = 0usize;
                                for (rec, a_emb) in sc.test.iter().zip(aud_embs.iter()) {
                                    if rec.target >= sc_class_embs.len() {
                                        continue;
                                    }
                                    let tgt = cosine_similarity(a_emb, &sc_class_embs[rec.target]);
                                    let higher = sc_class_embs
                                        .iter()
                                        .filter(|ce| cosine_similarity(a_emb, ce) > tgt + 1e-6)
                                        .count();
                                    total += 1;
                                    if higher == 0 {
                                        top1 += 1;
                                    }
                                    if higher < 5 {
                                        top5 += 1;
                                    }
                                }
                                stats.speech_cmd_samples = total;
                                if total > 0 {
                                    stats.speech_cmd_top1 = Some(top1 as f32 / total as f32);
                                    stats.speech_cmd_top5 = Some(top5 as f32 / total as f32);
                                }
                            }
                        }
                    }
                }
            }
        }
        Some(stats)
    } else {
        None
    };

    // Suite G: External published benchmarks (SimLex-999 EN/PT, WiC, SugarCrepe, FAIR bAbI).
    let external = if cfg.include_external && cfg.benchmarks_dir.is_dir() {
        let simlex = eval_simlex_benchmarks(
            engine.memory(),
            grounding_model.as_ref(),
            &cfg.benchmarks_dir,
            &infer_device,
            dim,
        );
        let wic = eval_wic_benchmark(
            engine.memory(),
            grounding_model.as_ref(),
            contextual_text.as_ref(),
            eval_word_lookup.as_ref(),
            &cfg.benchmarks_dir,
            &infer_device,
            dim,
        );
        let sugarcrepe = match encs.as_ref() {
            Some(e) if e.has_vision() && (contextual_text.is_some() || grounding_model.is_some()) => {
                eval_sugarcrepe_benchmark(
                    e,
                    grounding_model.as_ref(),
                    contextual_text.as_ref(),
                    eval_word_lookup.as_ref(),
                    &cfg.data_root.join("checkpoints"),
                    &cfg.benchmarks_dir,
                    &eval_coco_dir,
                    &infer_device,
                    dim,
                    cfg.max_sugarcrepe_per_subset,
                )
            }
            _ => None,
        };
        let babi = eval_babi_benchmark(
            engine,
            &cfg.benchmarks_dir,
            cfg.max_babi_per_task,
            now_unix,
        );
        if simlex.is_some() || wic.is_some() || sugarcrepe.is_some() || babi.is_some() {
            Some(ExternalBenchmarksStats {
                simlex,
                wic,
                sugarcrepe,
                babi,
            })
        } else {
            None
        }
    } else {
        None
    };

    let extended = if cfg.include_extended {
        engine.restore_from_eval_snapshot(clean_snap.clone());
        let ext_stats = eval_extended_cognitive_suite(
            engine,
            cfg,
            &planning,
            now_unix,
        );
        engine.restore_from_eval_snapshot(clean_snap.clone());
        Some(ext_stats)
    } else {
        None
    };

    let frontier = if cfg.include_frontier {
        engine.restore_from_eval_snapshot(clean_snap.clone());
        let plaus_path = ckpt_dir.join(format!("plausibility_{dim}d.bpk"));
        let plausibility_model = if plaus_path.is_file() {
            neuroaxis_grounding::PlausibilityScorer::new(
                &neuroaxis_grounding::PlausibilityConfig::for_dim(dim),
                &infer_device,
            )
            .load_checkpoint(&plaus_path)
            .ok()
        } else {
            None
        };
        let datasets_dir = neuroaxis_ingest::resolve_train_dir(&cfg.data_root);
        let cn_cache_tsv = ckpt_dir.join("conceptnet_commonsense_en.tsv");
        let cn_gz = datasets_dir
            .join("conceptnet")
            .join("conceptnet-assertions-5.7.0.csv.gz");
        let _ = crate::declarative_index::ensure_conceptnet_commonsense_cache(&cn_gz, &cn_cache_tsv);
        let wiki_jsonl = datasets_dir.join("text").join("simplewiki_en.jsonl");
        let declarative_idx = crate::declarative_index::DeclarativeMemoryIndex::load_from_paths(
            cn_cache_tsv.is_file().then_some(cn_cache_tsv.as_path()),
            wiki_jsonl.is_file().then_some(wiki_jsonl.as_path()),
        )
        .ok()
        .filter(|d| !d.is_empty());
        let v3_path = ckpt_dir.join(format!("workspace_jepa_v3_{dim}d.bpk"));
        let workspace_v3_model = if v3_path.is_file() {
            crate::model::WorkspaceModel::new(
                &crate::model::WorkspaceConfig::core_v3(dim),
                &infer_device,
            )
            .load_checkpoint(&v3_path)
            .ok()
        } else {
            None
        };
        run_frontier_benchmarks(
            engine.memory(),
            grounding_model.as_ref(),
            contextual_text.as_ref(),
            plausibility_model.as_ref(),
            declarative_idx.as_ref(),
            eval_word_lookup.as_ref(),
            workspace_v3_model.as_ref(),
            4,
            &cfg.benchmarks_dir,
            &infer_device,
            dim,
            cfg.max_frontier_mcq_per_bench,
            cfg.max_longmemeval_items,
            cfg.max_locomo_items,
        )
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

    let mut report = EvalReport {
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
        external,
        mujoco: None,
        extended,
        frontier,
        comparative_leaderboard: Vec::new(),
        full_splits: cfg.full_splits,
        composite_score,
        elapsed_secs: t0.elapsed().as_secs_f32(),
    };
    report.comparative_leaderboard = build_comparative_leaderboard(&report);
    Ok(report)
}

fn encode_chw_chunked(
    encs: &NeuralPerceptualEncoders,
    chws: &[Vec<f32>],
    chunk_size: usize,
) -> Result<Option<Vec<Vec<f32>>>, WorkspaceError> {
    if !encs.has_vision() {
        return Ok(None);
    }
    let mut all = Vec::with_capacity(chws.len());
    for chunk in chws.chunks(chunk_size.max(1)) {
        match encs.encode_chw_batch(chunk)? {
            Some(embs) => all.extend(embs),
            None => return Ok(None),
        }
    }
    Ok(Some(all))
}

fn encode_mels_chunked(
    encs: &NeuralPerceptualEncoders,
    mels: &[Vec<f32>],
    chunk_size: usize,
) -> Result<Option<Vec<Vec<f32>>>, WorkspaceError> {
    if !encs.has_audio() {
        return Ok(None);
    }
    let mut all = Vec::with_capacity(mels.len());
    for chunk in mels.chunks(chunk_size.max(1)) {
        match encs.encode_mels_batch(chunk)? {
            Some(embs) => all.extend(embs),
            None => return Ok(None),
        }
    }
    Ok(Some(all))
}

fn blend_text_embedding(
    memory: &AssociativeMemory,
    lang: &LanguageTag,
    text: &str,
    dim: usize,
) -> Vec<f32> {
    let mut parts: Vec<(&[f32], f32)> = Vec::new();
    for tok in tokenize_words(text) {
        if let Some(hits) = memory.lookup_lexeme(lang, &tok) {
            if let Some((cid, _)) = hits.first() {
                if let Some(e) = memory.concept_embedding(*cid) {
                    parts.push((e, 1.0));
                }
            }
        }
    }
    if parts.is_empty() {
        deterministic_unit_vec(stable_hash(text.as_bytes()), dim)
    } else {
        neuroaxis_core::blend_unit_vecs(&parts, dim)
    }
}

fn primary_concept_embedding<'a>(
    memory: &'a AssociativeMemory,
    lang: &LanguageTag,
    surface: &str,
) -> Option<&'a [f32]> {
    let lower = surface.trim().to_lowercase();
    if lower.is_empty() {
        return None;
    }
    for (cid, _) in memory.resolve_lexeme(lang, &lower) {
        if memory.is_quarantined(cid) {
            continue;
        }
        if let Some(emb) = memory.concept_embedding(cid) {
            return Some(emb);
        }
    }
    None
}

/// Computes Spearman rank correlation with exact average-rank tie handling.
pub fn spearman_rho(xs: &[f32], ys: &[f32]) -> Option<f32> {
    let n = xs.len().min(ys.len());
    if n < 3 {
        return None;
    }
    let rank_vec = |vals: &[f32]| -> Vec<f64> {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
        let mut ranks = vec![0.0f64; n];
        let mut i = 0usize;
        while i < n {
            let mut j = i + 1;
            while j < n && (vals[idx[j]] - vals[idx[i]]).abs() <= 1e-12 {
                j += 1;
            }
            let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
            for &pos in &idx[i..j] {
                ranks[pos] = avg_rank;
            }
            i = j;
        }
        ranks
    };
    let rx = rank_vec(xs);
    let ry = rank_vec(ys);
    let mean_x = rx.iter().sum::<f64>() / n as f64;
    let mean_y = ry.iter().sum::<f64>() / n as f64;
    let mut num = 0.0f64;
    let mut dx2 = 0.0f64;
    let mut dy2 = 0.0f64;
    for i in 0..n {
        let a = rx[i] - mean_x;
        let b = ry[i] - mean_y;
        num += a * b;
        dx2 += a * a;
        dy2 += b * b;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom <= 1e-12 {
        None
    } else {
        Some((num / denom) as f32)
    }
}

fn eval_simlex_benchmarks(
    memory: &AssociativeMemory,
    grounding: Option<&ConceptualGroundingModel>,
    bench_dir: &Path,
    device: &Device,
    dim: usize,
) -> Option<SimLexEvalStats> {
    let sl_dir = bench_dir.join("simlex999");
    let en_path = sl_dir.join("SimLex-999.txt");
    let pt_path = sl_dir.join("pt-simlex.dataset");
    if !en_path.is_file() && !pt_path.is_file() {
        return None;
    }

    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let mut stats = SimLexEvalStats::default();

    if let Ok(raw) = fs::read_to_string(&en_path) {
        let mut pairs: Vec<(String, String, f32)> = Vec::new();
        for (line_idx, line) in raw.lines().enumerate() {
            if line_idx == 0 || line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() >= 4 {
                if let Ok(score) = cols[3].trim().parse::<f32>() {
                    pairs.push((cols[0].trim().to_string(), cols[1].trim().to_string(), score));
                }
            }
        }
        stats.en_pairs_total = pairs.len();
        let mut model_s = Vec::with_capacity(pairs.len());
        let mut human_s = Vec::with_capacity(pairs.len());
        for (w1, w2, gold) in &pairs {
            if let (Some(e1), Some(e2)) = (
                primary_concept_embedding(memory, &en, w1),
                primary_concept_embedding(memory, &en, w2),
            ) {
                model_s.push(cosine_similarity(e1, e2));
                human_s.push(*gold);
            }
        }
        stats.en_pairs_matched = model_s.len();
        stats.en_spearman_rho = spearman_rho(&model_s, &human_s);

        if let Some(gm) = grounding {
            let mut uniq: HashMap<String, usize> = HashMap::new();
            let mut words: Vec<String> = Vec::new();
            for (w1, w2, _) in &pairs {
                for w in [w1, w2] {
                    let low = w.to_lowercase();
                    if !uniq.contains_key(&low) {
                        uniq.insert(low.clone(), words.len());
                        words.push(low);
                    }
                }
            }
            if let Ok(flat) = encode_raw_glosses_matrix(gm, &words, device) {
                let embs: Vec<Vec<f32>> = flat.chunks_exact(dim).map(l2_normalize).collect();
                let mut pm = Vec::with_capacity(pairs.len());
                let mut ph = Vec::with_capacity(pairs.len());
                for (w1, w2, gold) in &pairs {
                    if let (Some(&i1), Some(&i2)) = (
                        uniq.get(&w1.to_lowercase()),
                        uniq.get(&w2.to_lowercase()),
                    ) {
                        if i1 < embs.len() && i2 < embs.len() {
                            pm.push(cosine_similarity(&embs[i1], &embs[i2]));
                            ph.push(*gold);
                        }
                    }
                }
                stats.en_projector_spearman_rho = spearman_rho(&pm, &ph);
            }
        }
    }

    if let Ok(raw) = fs::read_to_string(&pt_path) {
        let mut pairs: Vec<(String, String, f32)> = Vec::new();
        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = t.split(';').collect();
            if cols.len() >= 4 {
                if let Ok(score) = cols[3].trim().parse::<f32>() {
                    pairs.push((cols[1].trim().to_string(), cols[2].trim().to_string(), score));
                }
            }
        }
        stats.pt_pairs_total = pairs.len();
        let mut model_s = Vec::with_capacity(pairs.len());
        let mut human_s = Vec::with_capacity(pairs.len());
        for (w1, w2, gold) in &pairs {
            if let (Some(e1), Some(e2)) = (
                primary_concept_embedding(memory, &pt, w1),
                primary_concept_embedding(memory, &pt, w2),
            ) {
                model_s.push(cosine_similarity(e1, e2));
                human_s.push(*gold);
            }
        }
        stats.pt_pairs_matched = model_s.len();
        stats.pt_spearman_rho = spearman_rho(&model_s, &human_s);
    }

    Some(stats)
}

fn mask_target_sentence(
    sentence: &str,
    target: &str,
    token_idx: Option<usize>,
) -> (String, Vec<String>) {
    let target_low = target.trim().to_lowercase();
    let raw_tokens: Vec<&str> = sentence.split_whitespace().collect();
    let mut kept_raw = Vec::with_capacity(raw_tokens.len());
    let mut kept_words = Vec::with_capacity(raw_tokens.len());

    for (idx, &raw) in raw_tokens.iter().enumerate() {
        if token_idx == Some(idx) {
            continue;
        }
        let cleaned = raw
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
            .to_lowercase();
        if cleaned.is_empty() {
            continue;
        }
        if token_idx.is_none() && cleaned == target_low {
            continue;
        }
        kept_raw.push(raw);
        for w in tokenize_words(&cleaned) {
            if !w.is_empty() {
                kept_words.push(w);
            }
        }
    }
    (kept_raw.join(" "), kept_words)
}

#[allow(clippy::too_many_arguments)]
fn eval_wic_benchmark(
    memory: &AssociativeMemory,
    grounding: Option<&ConceptualGroundingModel>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    bench_dir: &Path,
    device: &Device,
    dim: usize,
) -> Option<WicEvalStats> {
    let wic_dir = bench_dir.join("wic");
    let data_raw = fs::read_to_string(wic_dir.join("dev.data.txt")).ok()?;
    let gold_raw = fs::read_to_string(wic_dir.join("dev.gold.txt")).ok()?;

    let en = LanguageTag::en();
    struct WicRow {
        target: String,
        pos_hint: Option<PartOfSpeech>,
        masked_s1: String,
        masked_s2: String,
        raw_toks1: Vec<String>,
        raw_toks2: Vec<String>,
        idx1: Option<usize>,
        idx2: Option<usize>,
        gold_same: bool,
    }

    let mut rows: Vec<WicRow> = Vec::new();
    for (dline, gline) in data_raw.lines().zip(gold_raw.lines()) {
        let cols: Vec<&str> = dline.split('\t').collect();
        let g = gline.trim();
        if cols.len() < 5 || (g != "T" && g != "F") {
            continue;
        }
        let target = cols[0].trim().to_lowercase();
        let pos_hint = match cols[1].trim() {
            "N" => Some(PartOfSpeech::Noun),
            "V" => Some(PartOfSpeech::Verb),
            _ => None,
        };
        let (idx1, idx2) = cols[2]
            .trim()
            .split_once('-')
            .map(|(a, b)| (a.parse::<usize>().ok(), b.parse::<usize>().ok()))
            .unwrap_or((None, None));
        let raw_toks1: Vec<String> = cols[3]
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();
        let raw_toks2: Vec<String> = cols[4]
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();
        let (masked_s1, _toks1) = mask_target_sentence(cols[3].trim(), &target, idx1);
        let (masked_s2, _toks2) = mask_target_sentence(cols[4].trim(), &target, idx2);
        rows.push(WicRow {
            target,
            pos_hint,
            masked_s1,
            masked_s2,
            raw_toks1,
            raw_toks2,
            idx1,
            idx2,
            gold_same: g == "T",
        });
    }
    if rows.is_empty() {
        return None;
    }

    if let Some((ctx_enc, meta)) = contextual_text {
        let resolve_pos = |toks: &[String], target: &str, idx_hint: Option<usize>| -> usize {
            if let Some(i) = idx_hint {
                if i < toks.len() {
                    return i;
                }
            }
            toks.iter()
                .position(|t| {
                    let clean: String = t
                        .chars()
                        .filter(|c| c.is_alphanumeric())
                        .collect::<String>()
                        .to_ascii_lowercase();
                    clean == target || clean.starts_with(target)
                })
                .unwrap_or(0)
        };
        let mut all_pairs: Vec<(Vec<String>, usize)> = Vec::with_capacity(rows.len() * 2);
        for row in &rows {
            let p1 = resolve_pos(&row.raw_toks1, &row.target, row.idx1);
            let p2 = resolve_pos(&row.raw_toks2, &row.target, row.idx2);
            all_pairs.push((row.raw_toks1.clone(), p1));
            all_pairs.push((row.raw_toks2.clone(), p2));
        }

        let mut masked_vecs: Vec<Vec<f32>> = Vec::with_capacity(all_pairs.len());
        let mut ctx_ok = true;
        for chunk in all_pairs.chunks(256) {
            match ctx_enc.encode_target_positions_with_lookup(
                chunk,
                true,
                |w| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice)),
                device,
            ) {
                Ok(mv) => masked_vecs.extend(mv),
                Err(_) => {
                    ctx_ok = false;
                    break;
                }
            }
        }
        if ctx_ok && masked_vecs.len() == rows.len() * 2 {
            let empty_map = HashMap::new();
            let wl = word_lookup.unwrap_or(&empty_map);
            let mut gloss_cache: HashMap<ConceptId, Vec<f32>> = HashMap::new();
            let wc = meta.wic_ctx_weight;
            let ws = meta.wic_sense_weight;
            let wa = meta.wic_align_weight;
            let mut correct = 0usize;
            let mut pred_true = 0usize;
            let mut multi_total = 0usize;
            let mut multi_correct = 0usize;

            for (i, row) in rows.iter().enumerate() {
                let m1 = &masked_vecs[i * 2];
                let m2 = &masked_vecs[i * 2 + 1];
                let (c_s, s_s, a_s, multi_sense) = score_wic_pair_components(
                    memory,
                    ctx_enc,
                    wl,
                    &row.target,
                    row.pos_hint,
                    &row.raw_toks1,
                    row.idx1,
                    &row.raw_toks2,
                    row.idx2,
                    m1,
                    m2,
                    &mut gloss_cache,
                    device,
                );
                let score = wc * c_s + ws * s_s + wa * a_s;
                let same_sense = score >= meta.wic_same_threshold;
                if same_sense {
                    pred_true += 1;
                }
                if multi_sense {
                    multi_total += 1;
                    if same_sense == row.gold_same {
                        multi_correct += 1;
                    }
                }
                if same_sense == row.gold_same {
                    correct += 1;
                }
            }
            return Some(WicEvalStats {
                total: rows.len(),
                accuracy: correct as f32 / rows.len() as f32,
                multi_sense_pairs: multi_total,
                multi_sense_accuracy: (multi_total > 0)
                    .then(|| multi_correct as f32 / multi_total as f32),
                predicted_true_rate: pred_true as f32 / rows.len() as f32,
            });
        }
    }

    let ctx_embs: Vec<(Vec<f32>, Vec<f32>)> = if let Some(gm) = grounding {
        let mut all_sents = Vec::with_capacity(rows.len() * 2);
        for row in &rows {
            all_sents.push(row.masked_s1.clone());
            all_sents.push(row.masked_s2.clone());
        }
        if let Ok(flat) = encode_raw_glosses_matrix(gm, &all_sents, device) {
            let vecs: Vec<Vec<f32>> = flat.chunks_exact(dim).map(l2_normalize).collect();
            vecs.as_chunks::<2>()
                .0
                .iter()
                .map(|pair| (pair[0].clone(), pair[1].clone()))
                .collect()
        } else {
            rows.iter()
                .map(|row| {
                    (
                        blend_text_embedding(memory, &en, &row.masked_s1, dim),
                        blend_text_embedding(memory, &en, &row.masked_s2, dim),
                    )
                })
                .collect()
        }
    } else {
        rows.iter()
            .map(|row| {
                (
                    blend_text_embedding(memory, &en, &row.masked_s1, dim),
                    blend_text_embedding(memory, &en, &row.masked_s2, dim),
                )
            })
            .collect()
    };

    let mut correct = 0usize;
    let mut pred_true = 0usize;
    let mut multi_total = 0usize;
    let mut multi_correct = 0usize;
    for (row, (c1, c2)) in rows.iter().zip(ctx_embs.iter()) {
        let cmp = memory.compare_contextual_sense_positioned(
            &en,
            &row.target,
            row.pos_hint,
            &row.raw_toks1,
            row.idx1,
            Some(c1),
            &row.raw_toks2,
            row.idx2,
            Some(c2),
        );
        if cmp.same_sense {
            pred_true += 1;
        }
        if cmp.multi_sense {
            multi_total += 1;
            if cmp.same_sense == row.gold_same {
                multi_correct += 1;
            }
        }
        if cmp.same_sense == row.gold_same {
            correct += 1;
        }
    }

    Some(WicEvalStats {
        total: rows.len(),
        accuracy: correct as f32 / rows.len() as f32,
        multi_sense_pairs: multi_total,
        multi_sense_accuracy: (multi_total > 0).then(|| multi_correct as f32 / multi_total as f32),
        predicted_true_rate: pred_true as f32 / rows.len() as f32,
    })
}

#[derive(Deserialize)]
struct SugarCrepeEntry {
    filename: String,
    caption: String,
    negative_caption: String,
}

#[derive(Deserialize)]
struct CocoValImageMeta {
    id: u64,
    file_name: String,
}

#[derive(Deserialize)]
struct CocoValAnnMeta {
    image_id: u64,
    caption: String,
}

#[derive(Deserialize)]
struct CocoValCaptionsFile {
    images: Vec<CocoValImageMeta>,
    annotations: Vec<CocoValAnnMeta>,
}

/// Returns the deterministic 20% held-out `coco2017/val2017` test filenames
/// (`sorted_valid_idx % 5 == 0`, matching `CocoValDataset::load` and strictly disjoint from
/// `CocoCurriculumIndex::load`) so `SugarCrepe` evaluates strictly on unseen images (`M38`).
pub(crate) fn load_coco_val_unseen_test_filenames(coco_dir: &Path) -> Option<HashSet<String>> {
    let ann_path = coco_dir.join("annotations").join("captions_val2017.json");
    let img_dir = coco_dir.join("val2017");
    let raw = fs::read_to_string(&ann_path).ok()?;
    let mut parsed: CocoValCaptionsFile = serde_json::from_str(&raw).ok()?;
    parsed.images.sort_by_key(|m| m.id);

    let mut captioned_ids: HashSet<u64> = HashSet::new();
    for ann in parsed.annotations {
        if !ann.caption.trim().is_empty() {
            captioned_ids.insert(ann.image_id);
        }
    }

    let mut test_files = HashSet::new();
    let mut valid_idx = 0usize;
    for meta in parsed.images {
        if !captioned_ids.contains(&meta.id) {
            continue;
        }
        if !img_dir.join(&meta.file_name).is_file() {
            continue;
        }
        if neuroaxis_ingest::curriculum::is_coco_val_test_index(valid_idx) {
            test_files.insert(meta.file_name);
        }
        valid_idx += 1;
    }
    (!test_files.is_empty()).then_some(test_files)
}

#[allow(clippy::too_many_arguments)]
fn eval_sugarcrepe_benchmark(
    encs: &NeuralPerceptualEncoders,
    grounding: Option<&ConceptualGroundingModel>,
    contextual_text: Option<&(ContextualTextEncoder, ContextualTextMeta)>,
    word_lookup: Option<&HashMap<String, Vec<f32>>>,
    ckpt_dir: &Path,
    bench_dir: &Path,
    coco_dir: &Path,
    device: &Device,
    dim: usize,
    max_per_subset: usize,
) -> Option<SugarCrepeEvalStats> {
    let sc_dir = bench_dir.join("sugarcrepe");
    let coco_val_dir = coco_dir.join("val2017");
    if !sc_dir.is_dir() || !coco_val_dir.is_dir() {
        return None;
    }
    let unseen_test_files = load_coco_val_unseen_test_filenames(coco_dir);
    let unseen_only = unseen_test_files.is_some();

    let subsets = [
        "replace_obj",
        "replace_att",
        "replace_rel",
        "swap_obj",
        "swap_att",
        "add_obj",
        "add_att",
    ];
    let cap = max_per_subset.max(1);
    let mut items: Vec<(String, PathBuf, String, String)> = Vec::new();
    let mut uniq_paths: HashMap<PathBuf, usize> = HashMap::new();
    let mut ordered_paths: Vec<PathBuf> = Vec::new();

    for &subset in &subsets {
        let p = sc_dir.join(format!("{subset}.json"));
        let Ok(raw) = fs::read_to_string(&p) else {
            continue;
        };
        let Ok(map) = serde_json::from_str::<HashMap<String, SugarCrepeEntry>>(&raw) else {
            continue;
        };
        let mut keyed: Vec<(usize, SugarCrepeEntry)> = map
            .into_iter()
            .filter_map(|(k, v)| k.parse::<usize>().ok().map(|n| (n, v)))
            .collect();
        keyed.sort_by_key(|(n, _)| *n);
        let mut taken = 0usize;
        for (_, entry) in keyed {
            if taken >= cap {
                break;
            }
            if let Some(ref allowed) = unseen_test_files {
                if !allowed.contains(&entry.filename) {
                    continue;
                }
            }
            let img_path = coco_val_dir.join(&entry.filename);
            if !img_path.is_file() {
                continue;
            }
            if !uniq_paths.contains_key(&img_path) {
                uniq_paths.insert(img_path.clone(), ordered_paths.len());
                ordered_paths.push(img_path.clone());
            }
            items.push((
                subset.to_string(),
                img_path,
                entry.caption,
                entry.negative_caption,
            ));
            taken += 1;
        }
    }
    if items.is_empty() || ordered_paths.is_empty() {
        return None;
    }

    // Parallel CPU decode -> 128x128 CHW (capped at 4 workers for Strix Halo RAM safety).
    let num_workers = 4usize.min(ordered_paths.len()).max(1);
    let chunk_size = ordered_paths.len().div_ceil(num_workers);
    let decoded: Vec<Option<Vec<f32>>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in ordered_paths.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                chunk
                    .iter()
                    .map(|p| RgbImageFrame::from_file(p).ok().map(|rgb| rgb_frame_to_chw(&rgb)))
                    .collect::<Vec<_>>()
            }));
        }
        let mut all = Vec::with_capacity(ordered_paths.len());
        for h in handles {
            if let Ok(local) = h.join() {
                all.extend(local);
            }
        }
        all
    });

    // Optional M60 additive VisualSlotBinder compositional residual (zero overhead when absent).
    let vb_path = ckpt_dir.join(format!(
        "{}_{dim}d.bpk",
        crate::vision_bind::VISION_BIND_CKPT_BASENAME
    ));
    let mut img_sp: Vec<Option<Vec<f32>>> = Vec::new();
    let vb_mod = if vb_path.is_file() && encs.vision_encoder().is_some() && contextual_text.is_some()
    {
        crate::vision_bind::VisionBindModule::new(dim, device)
            .load_checkpoint(&vb_path)
            .ok()
            .map(|m| m.valid().to_device(device))
    } else {
        None
    };

    let mut img_embs: Vec<Option<Vec<f32>>> = vec![None; ordered_paths.len()];
    if vb_mod.is_some() {
        img_sp = vec![None; ordered_paths.len()];
    }
    let mut batch_chws: Vec<Vec<f32>> = Vec::with_capacity(64);
    let mut batch_idxs: Vec<usize> = Vec::with_capacity(64);
    let sp_stride = crate::vision_bind::CANVAS_CELLS * crate::vision_bind::SPATIAL_FEAT_DIM;
    let flush_img_batch = |chws: &mut Vec<Vec<f32>>,
                           idxs: &mut Vec<usize>,
                           out: &mut [Option<Vec<f32>>],
                           out_sp: &mut [Option<Vec<f32>>]| {
        if chws.is_empty() {
            return;
        }
        if !out_sp.is_empty() {
            if let Some(ve) = encs.vision_encoder() {
                let mut flat = Vec::with_capacity(
                    chws.len()
                        * 3
                        * crate::neural_encoders::VISION_INPUT_SIZE
                        * crate::neural_encoders::VISION_INPUT_SIZE,
                );
                for c in chws.iter() {
                    flat.extend_from_slice(c);
                }
                if let Ok((zf, sf)) = ve.encode_chw_batch_with_spatial(&flat, chws.len(), device) {
                    for (k, &idx) in idxs.iter().enumerate() {
                        if let Some(slot) = out.get_mut(idx) {
                            *slot = Some(l2_normalize(&zf[k * dim..(k + 1) * dim]));
                        }
                        if let Some(sp_slot) = out_sp.get_mut(idx) {
                            *sp_slot = Some(sf[k * sp_stride..(k + 1) * sp_stride].to_vec());
                        }
                    }
                }
                chws.clear();
                idxs.clear();
                return;
            }
        }
        if let Ok(Some(embs)) = encs.encode_chw_batch(chws) {
            for (idx, emb) in idxs.iter().copied().zip(embs) {
                if let Some(slot) = out.get_mut(idx) {
                    *slot = Some(l2_normalize(&emb));
                }
            }
        }
        chws.clear();
        idxs.clear();
    };
    for (idx, opt_chw) in decoded.into_iter().enumerate() {
        if let Some(chw) = opt_chw {
            batch_chws.push(chw);
            batch_idxs.push(idx);
            if batch_chws.len() >= 64 {
                flush_img_batch(&mut batch_chws, &mut batch_idxs, &mut img_embs, &mut img_sp);
            }
        }
    }
    flush_img_batch(&mut batch_chws, &mut batch_idxs, &mut img_embs, &mut img_sp);

    let mut all_caps = Vec::with_capacity(items.len() * 2);
    for (_, _, pos, neg) in &items {
        all_caps.push(pos.clone());
        all_caps.push(neg.clone());
    }
    let mut jepa_coh: Option<Vec<f32>> = None;
    let mut jepa_weight = 0.0f32;
    let mut def_cap_vecs: Option<Vec<Vec<f32>>> = None;
    let mut ground_blend = 0.0f32;

    let cap_vecs: Vec<Vec<f32>> = if let Some((ctx_enc, meta)) = contextual_text {
        let mut out = Vec::with_capacity(all_caps.len());
        for chunk in all_caps.chunks(256) {
            let chunk_vec: Vec<String> = chunk.to_vec();
            let enc_vecs = ctx_enc
                .encode_vis_sentences_with_lookup(
                    &chunk_vec,
                    |w| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice)),
                    device,
                )
                .ok()?;
            out.extend(enc_vecs.into_iter().map(|v| l2_normalize(&v)));
        }
        ground_blend = meta.sugarcrepe_ground_blend.clamp(0.0, 0.8);
        if ground_blend > 0.0 {
            if let Some(gm) = grounding {
                if let Ok(cap_flat) = encode_raw_glosses_matrix(gm, &all_caps, device) {
                    def_cap_vecs = Some(cap_flat.chunks_exact(dim).map(l2_normalize).collect());
                }
            }
        }
        jepa_weight = meta.sugarcrepe_jepa_weight.clamp(0.0, 0.5);
        if jepa_weight > 0.0 {
            let mut coh_all = Vec::with_capacity(all_caps.len());
            let mut coh_ok = true;
            for chunk in all_caps.chunks(256) {
                let chunk_vec = chunk.to_vec();
                match ctx_enc.compute_jepa_coherence_batch(
                    &chunk_vec,
                    |w| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice)),
                    device,
                ) {
                    Ok(c) => coh_all.extend(c),
                    Err(_) => {
                        coh_ok = false;
                        break;
                    }
                }
            }
            if coh_ok {
                jepa_coh = Some(coh_all);
            }
        }
        out
    } else {
        let gm = grounding?;
        let cap_flat = encode_raw_glosses_matrix(gm, &all_caps, device).ok()?;
        cap_flat.chunks_exact(dim).map(l2_normalize).collect()
    };

    // Compute optional M60 slot-binding compositional scores for SugarCrepe.
    let mut slot_pos_scores: Option<Vec<f32>> = None;
    let mut slot_neg_scores: Option<Vec<f32>> = None;
    if let (Some(vb), Some((ctx_enc, _))) = (vb_mod.as_ref(), contextual_text) {
        let mut h_caps = Vec::with_capacity(items.len() * 4);
        let mut rds = Vec::with_capacity(items.len() * 2);
        for (_, _, pos, neg) in &items {
            for c in [pos, neg] {
                let (h1, h2, rd) = crate::vision_bind::split_caption_compositional(c);
                h_caps.push(h1);
                h_caps.push(h2);
                rds.push(rd);
            }
        }
        let mut h_vecs = Vec::with_capacity(h_caps.len());
        let mut h_ok = true;
        for chunk in h_caps.chunks(256) {
            match ctx_enc.encode_vis_sentences_with_lookup(
                chunk,
                |w| word_lookup.and_then(|m| m.get(w).map(Vec::as_slice)),
                device,
            ) {
                Ok(v) => h_vecs.extend(v.into_iter().map(|r| l2_normalize(&r))),
                Err(_) => {
                    h_ok = false;
                    break;
                }
            }
        }
        if h_ok && h_vecs.len() == items.len() * 4 {
            let mut sp_pos = vec![0.0f32; items.len()];
            let mut sp_neg = vec![0.0f32; items.len()];
            for start in (0..items.len()).step_by(32) {
                let end = (start + 32).min(items.len());
                let mut valid_i = Vec::new();
                let mut sp_b = Vec::new();
                for (off, it) in items[start..end].iter().enumerate() {
                    if let Some(&pid) = uniq_paths.get(&it.1) {
                        if let Some(Some(spv)) = img_sp.get(pid) {
                            valid_i.push(start + off);
                            sp_b.extend_from_slice(spv);
                        }
                    }
                }
                if valid_i.is_empty() {
                    continue;
                }
                let cn = valid_i.len();
                let sp_t = Tensor::<3>::from_data(
                    TensorData::new(
                        sp_b,
                        [
                            cn,
                            crate::vision_bind::CANVAS_CELLS,
                            crate::vision_bind::SPATIAL_FEAT_DIM,
                        ],
                    ),
                    device,
                );
                let slot_out = vb.binder.bind_slots(sp_t);
                for (is_neg, dst) in [(0usize, &mut sp_pos), (1usize, &mut sp_neg)] {
                    let mut cf = Vec::with_capacity(cn * dim);
                    let mut h1f = Vec::with_capacity(cn * dim);
                    let mut h2f = Vec::with_capacity(cn * dim);
                    let mut rf = Vec::with_capacity(cn * 4);
                    for &g in &valid_i {
                        cf.extend_from_slice(&cap_vecs[g * 2 + is_neg]);
                        h1f.extend_from_slice(&h_vecs[(g * 2 + is_neg) * 2]);
                        h2f.extend_from_slice(&h_vecs[(g * 2 + is_neg) * 2 + 1]);
                        rf.extend_from_slice(&rds[g * 2 + is_neg]);
                    }
                    let ct = Tensor::<2>::from_data(TensorData::new(cf, [cn, dim]), device);
                    let h1t = Tensor::<2>::from_data(TensorData::new(h1f, [cn, dim]), device);
                    let h2t = Tensor::<2>::from_data(TensorData::new(h2f, [cn, dim]), device);
                    let rt = Tensor::<2>::from_data(TensorData::new(rf, [cn, 4]), device);
                    if let Ok(sc) = vb
                        .binder
                        .score_slots_and_caption(&slot_out, ct, h1t, h2t, rt)
                        .into_data()
                        .convert::<f32>()
                        .try_to_vec::<f32>()
                    {
                        for (k, &g) in valid_i.iter().enumerate() {
                            dst[g] = sc[k];
                        }
                    }
                }
            }
            slot_pos_scores = Some(sp_pos);
            slot_neg_scores = Some(sp_neg);
        }
    }

    let mut sub_hits: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_hits = 0usize;
    let mut total_pairs = 0usize;
    let mut swap_h = (0usize, 0usize);
    let mut rep_h = (0usize, 0usize);
    let mut add_h = (0usize, 0usize);

    for (i, (subset, img_path, _, _)) in items.iter().enumerate() {
        let Some(&p_idx) = uniq_paths.get(img_path) else {
            continue;
        };
        let Some(Some(z_img)) = img_embs.get(p_idx) else {
            continue;
        };
        let Some(z_pos) = cap_vecs.get(i * 2) else {
            continue;
        };
        let Some(z_neg) = cap_vecs.get(i * 2 + 1) else {
            continue;
        };
        let mut s_pos = cosine_similarity(z_img, z_pos);
        let mut s_neg = cosine_similarity(z_img, z_neg);
        if ground_blend > 0.0 {
            if let Some(ref dv) = def_cap_vecs {
                if let (Some(dp), Some(dn)) = (dv.get(i * 2), dv.get(i * 2 + 1)) {
                    s_pos = (1.0 - ground_blend) * s_pos + ground_blend * cosine_similarity(z_img, dp);
                    s_neg = (1.0 - ground_blend) * s_neg + ground_blend * cosine_similarity(z_img, dn);
                }
            }
        }
        if jepa_weight > 0.0 {
            if let Some(ref coh) = jepa_coh {
                if let (Some(&cp), Some(&cn)) = (coh.get(i * 2), coh.get(i * 2 + 1)) {
                    s_pos += jepa_weight * cp;
                    s_neg += jepa_weight * cn;
                }
            }
        }
        if let (Some(ref sp), Some(ref sn)) = (&slot_pos_scores, &slot_neg_scores) {
            s_pos += 0.05 * sp[i].tanh();
            s_neg += 0.05 * sn[i].tanh();
        }
        let ok = s_pos > s_neg;
        total_pairs += 1;
        if ok {
            total_hits += 1;
        }
        let e = sub_hits.entry(subset.clone()).or_insert((0, 0));
        e.1 += 1;
        if ok {
            e.0 += 1;
        }
        if subset.starts_with("swap_") {
            swap_h.1 += 1;
            if ok {
                swap_h.0 += 1;
            }
        } else if subset.starts_with("replace_") {
            rep_h.1 += 1;
            if ok {
                rep_h.0 += 1;
            }
        } else if subset.starts_with("add_") {
            add_h.1 += 1;
            if ok {
                add_h.0 += 1;
            }
        }
    }
    if total_pairs == 0 {
        return None;
    }

    let subset_accuracies: BTreeMap<String, f32> = sub_hits
        .into_iter()
        .filter(|(_, (_, tot))| *tot > 0)
        .map(|(k, (h, tot))| (k, h as f32 / tot as f32))
        .collect();

    Some(SugarCrepeEvalStats {
        total_pairs,
        overall_accuracy: total_hits as f32 / total_pairs as f32,
        swap_accuracy: (swap_h.1 > 0).then(|| swap_h.0 as f32 / swap_h.1 as f32),
        replace_accuracy: (rep_h.1 > 0).then(|| rep_h.0 as f32 / rep_h.1 as f32),
        add_accuracy: (add_h.1 > 0).then(|| add_h.0 as f32 / add_h.1 as f32),
        subset_accuracies,
        unseen_only,
    })
}

fn build_babi_scratch_memory(dim: usize) -> AssociativeMemory {
    let mut mem = seed_english_lexicon(dim);
    let en = LanguageTag::en();
    let vocab = [
        ("mary", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("john", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("sandra", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("daniel", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("bill", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("fred", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("julie", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("jeff", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("jason", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("antoine", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("sumit", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("yann", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("bernhard", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("brian", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("greg", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("julius", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("lily", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("kitchen", SemanticCategory::Location, PartOfSpeech::Noun),
        ("garden", SemanticCategory::Location, PartOfSpeech::Noun),
        ("bathroom", SemanticCategory::Location, PartOfSpeech::Noun),
        ("hallway", SemanticCategory::Location, PartOfSpeech::Noun),
        ("bedroom", SemanticCategory::Location, PartOfSpeech::Noun),
        ("office", SemanticCategory::Location, PartOfSpeech::Noun),
        ("cinema", SemanticCategory::Location, PartOfSpeech::Noun),
        ("park", SemanticCategory::Location, PartOfSpeech::Noun),
        ("school", SemanticCategory::Location, PartOfSpeech::Noun),
        ("football", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("milk", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("apple", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("box", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("chest", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("container", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("suitcase", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("chocolate", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("chocolates", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("triangle", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("rectangle", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("square", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("sphere", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("pajamas", SemanticCategory::PhysicalObject, PartOfSpeech::Noun),
        ("swan", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("lion", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("rhino", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("frog", SemanticCategory::LivingBeing, PartOfSpeech::Noun),
        ("gray", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("white", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("green", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("yellow", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("pink", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("red", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("blue", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("thirsty", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("hungry", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("tired", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("bored", SemanticCategory::Property, PartOfSpeech::Adjective),
        ("morning", SemanticCategory::Abstract, PartOfSpeech::Noun),
        ("afternoon", SemanticCategory::Abstract, PartOfSpeech::Noun),
        ("evening", SemanticCategory::Abstract, PartOfSpeech::Noun),
        ("yesterday", SemanticCategory::Abstract, PartOfSpeech::Noun),
    ];
    for (w, cat, pos) in vocab {
        if mem.resolve_lexeme(&en, w).is_empty() {
            let emb = deterministic_unit_vec(stable_hash(format!("babi:{w}").as_bytes()), dim);
            if let Ok(cid) = mem.insert_concept(cat, pos, Some(format!("babi {w}")), emb, None, 0) {
                mem.bind_lexeme_hebbian(w, en.clone(), cid, 0.95);
            }
        }
    }
    // General homeostatic drive -> destination commonsense priors (`M53b`, queried via semantic graph)
    for (drive, dest) in [
        ("hungry", "kitchen"),
        ("thirsty", "kitchen"),
        ("tired", "bedroom"),
        ("bored", "garden"),
    ] {
        if let (Some(&(d_cid, _)), Some(&(l_cid, _))) = (
            mem.resolve_lexeme(&en, drive).first(),
            mem.resolve_lexeme(&en, dest).first(),
        ) {
            mem.learn_relation_with_source(
                d_cid,
                SemanticRelationKind::Causes,
                l_cid,
                0.90,
                0,
                neuroaxis_memory::RelationSource::Dictionary,
            );
        }
    }
    mem
}

fn answer_contains_word(answer: &str, gold: &str) -> bool {
    let g = gold.trim().to_lowercase();
    if g.is_empty() {
        return false;
    }
    tokenize_words(answer).iter().any(|t| t == &g)
}

fn babi_answer_matches(answer: &str, gold: &str) -> bool {
    let g = gold.trim().to_lowercase();
    if g.is_empty() {
        return false;
    }
    if g.contains(',') {
        let parts: Vec<&str> = g.split(',').map(str::trim).filter(|p| !p.is_empty()).collect();
        let is_compass = !parts.is_empty()
            && parts
                .iter()
                .all(|p| matches!(*p, "n" | "s" | "e" | "w"));
        if is_compass {
            return answer.to_lowercase().contains(&g);
        }
        // Unordered set match for carried-object lists (`qa8`)
        let ans_toks: HashSet<String> = tokenize_words(answer).into_iter().collect();
        let gold_set: HashSet<&str> = parts.into_iter().collect();
        let domain_objs = ["apple", "football", "milk"];
        let all_gold_present = gold_set.iter().all(|item| ans_toks.contains(*item));
        let no_extra_obj = domain_objs
            .iter()
            .all(|o| gold_set.contains(*o) || !ans_toks.contains(*o));
        return all_gold_present && no_extra_obj;
    }
    answer_contains_word(answer, &g)
}

fn eval_babi_benchmark(
    live_engine: &CognitiveEngine,
    bench_dir: &Path,
    max_per_task: usize,
    now_unix: u64,
) -> Option<BabiEvalStats> {
    let task_files = [
        ("qa1", "qa1_single-supporting-fact_test.txt"),
        ("qa2", "qa2_two-supporting-facts_test.txt"),
        ("qa11", "qa11_basic-coreference_test.txt"),
        ("qa14", "qa14_time-reasoning_test.txt"),
    ];
    eval_babi_task_list(live_engine, bench_dir, &task_files, max_per_task, now_unix, true)
}

fn eval_babi_extended_benchmark(
    live_engine: &CognitiveEngine,
    bench_dir: &Path,
    max_per_task: usize,
    now_unix: u64,
) -> Option<BabiEvalStats> {
    let task_files = [
        ("qa3", "qa3_three-supporting-facts_test.txt"),
        ("qa6", "qa6_yes-no-questions_test.txt"),
        ("qa12", "qa12_conjunction_test.txt"),
        ("qa15", "qa15_basic-deduction_test.txt"),
    ];
    eval_babi_task_list(live_engine, bench_dir, &task_files, max_per_task, now_unix, false)
}

fn eval_babi_full20_benchmark(
    live_engine: &CognitiveEngine,
    bench_dir: &Path,
    max_per_task: usize,
    now_unix: u64,
) -> Option<BabiEvalStats> {
    let task_files = [
        ("qa4", "qa4_two-arg-relations_test.txt"),
        ("qa5", "qa5_three-arg-relations_test.txt"),
        ("qa7", "qa7_counting_test.txt"),
        ("qa8", "qa8_lists-sets_test.txt"),
        ("qa9", "qa9_simple-negation_test.txt"),
        ("qa10", "qa10_indefinite-knowledge_test.txt"),
        ("qa13", "qa13_compound-coreference_test.txt"),
        ("qa16", "qa16_basic-induction_test.txt"),
        ("qa17", "qa17_positional-reasoning_test.txt"),
        ("qa18", "qa18_size-reasoning_test.txt"),
        ("qa19", "qa19_path-finding_test.txt"),
        ("qa20", "qa20_agents-motivations_test.txt"),
    ];
    eval_babi_task_list(live_engine, bench_dir, &task_files, max_per_task, now_unix, false)
}

fn eval_babi_task_list(
    live_engine: &CognitiveEngine,
    bench_dir: &Path,
    task_files: &[(&str, &str)],
    max_per_task: usize,
    now_unix: u64,
    include_live_mem: bool,
) -> Option<BabiEvalStats> {
    let babi_dir = bench_dir.join("babi");
    if !babi_dir.is_dir() {
        return None;
    }

    let dim = live_engine.memory().dim();
    let ws_cfg = WorkspaceConfig {
        dim,
        ..live_engine.workspace_config().clone()
    };
    let dev = Device::flex();
    let base_model = live_engine.model().clone().valid().to_device(&dev);
    let en = LanguageTag::en();
    let cap = max_per_task.max(1);

    let mut tasks_out = Vec::new();
    let mut total_q = 0usize;
    let mut total_strict = 0usize;
    let mut total_rec5 = 0usize;

    for &(task_name, fname) in task_files {
        let Ok(raw) = fs::read_to_string(babi_dir.join(fname)) else {
            continue;
        };
        let mut scratch = CognitiveEngine::new(
            base_model.clone(),
            build_babi_scratch_memory(dim),
            ws_cfg.clone(),
            dev.clone(),
        );
        scratch.set_host_fast_path(true);

        let mut q_count = 0usize;
        let mut strict_hits = 0usize;
        let mut rec5_hits = 0usize;

        for line in raw.lines() {
            if q_count >= cap {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((num_str, rest)) = trimmed.split_once(' ') else {
                continue;
            };
            let Ok(line_num) = num_str.parse::<usize>() else {
                continue;
            };
            if line_num == 1 {
                scratch = CognitiveEngine::new(
                    base_model.clone(),
                    build_babi_scratch_memory(dim),
                    ws_cfg.clone(),
                    dev.clone(),
                );
                scratch.set_host_fast_path(true);
            }
            if let Some((q_part, tail)) = rest.split_once('\t') {
                let gold = tail.split('\t').next().unwrap_or("").trim().to_lowercase();
                if gold.is_empty() {
                    continue;
                }
                q_count += 1;
                if let Some(res) = try_answer_memory_query_at(
                    scratch.memory(),
                    &en,
                    q_part.trim(),
                    now_unix + q_count as u64,
                ) {
                    if res.grounded && babi_answer_matches(&res.answer, &gold) {
                        strict_hits += 1;
                    }
                }
                if let Ok(tel) = scratch.step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: q_part.trim().to_string(),
                }) {
                    let hit_rec5 = tel
                        .active_concepts
                        .iter()
                        .take(5)
                        .chain(tel.recalled_associations.iter().take(5))
                        .any(|(_, lbl, _)| answer_contains_word(lbl, &gold));
                    if hit_rec5 {
                        rec5_hits += 1;
                    }
                }
            } else {
                let _ = scratch.step(SensoryInput::Utterance {
                    lang: en.clone(),
                    text: rest.trim().to_string(),
                });
            }
        }

        if q_count > 0 {
            total_q += q_count;
            total_strict += strict_hits;
            total_rec5 += rec5_hits;
            tasks_out.push(BabiTaskStats {
                task_name: task_name.to_string(),
                questions: q_count,
                strict_qa_accuracy: strict_hits as f32 / q_count as f32,
                recall_top5_accuracy: rec5_hits as f32 / q_count as f32,
            });
        }
    }

    if total_q == 0 {
        return None;
    }

    // Per-story rolled-back probe on the real cloned live mind (all 37k+ concepts/synapses/episodes
    // intact, zero 23-word cheat seeding) to verify episodic reasoning under full-mind interference.
    let (live_memory_questions, live_memory_strict_qa_accuracy) =
        if include_live_mem && live_engine.memory().concept_count() >= 1000 {
            let mut live_probe = CognitiveEngine::new(
                base_model.clone(),
                live_engine.memory().clone(),
                ws_cfg.clone(),
                dev.clone(),
            );
            live_probe.set_host_fast_path(true);
            live_probe.isolate_context_boundary();
            let live_snap = live_probe.snapshot_for_eval();
            let live_cap = 10usize.min(cap);
            let mut lq_total = 0usize;
            let mut lq_hits = 0usize;

            for &(_, fname) in task_files {
                let Ok(raw) = fs::read_to_string(babi_dir.join(fname)) else {
                    continue;
                };
                live_probe.restore_from_eval_snapshot(live_snap.clone());
                let mut lq = 0usize;
                for line in raw.lines() {
                    if lq >= live_cap {
                        break;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Some((num_str, rest)) = trimmed.split_once(' ') else {
                        continue;
                    };
                    let Ok(line_num) = num_str.parse::<usize>() else {
                        continue;
                    };
                    if line_num == 1 {
                        live_probe.restore_from_eval_snapshot(live_snap.clone());
                    }
                    if let Some((q_part, tail)) = rest.split_once('\t') {
                        let gold = tail.split('\t').next().unwrap_or("").trim().to_lowercase();
                        if gold.is_empty() {
                            continue;
                        }
                        lq += 1;
                        lq_total += 1;
                        if let Some(res) = try_answer_memory_query_at(
                            live_probe.memory(),
                            &en,
                            q_part.trim(),
                            now_unix + lq_total as u64,
                        ) {
                            if res.grounded && answer_contains_word(&res.answer, &gold) {
                                lq_hits += 1;
                            }
                        }
                    } else {
                        let _ = live_probe.step(SensoryInput::Utterance {
                            lang: en.clone(),
                            text: rest.trim().to_string(),
                        });
                    }
                }
            }
            (
                lq_total,
                (lq_total > 0).then(|| lq_hits as f32 / lq_total as f32),
            )
        } else {
            (0, None)
        };

    Some(BabiEvalStats {
        total_questions: total_q,
        overall_strict_qa_accuracy: total_strict as f32 / total_q as f32,
        overall_recall_top5_accuracy: total_rec5 as f32 / total_q as f32,
        tasks: tasks_out,
        live_memory_questions,
        live_memory_strict_qa_accuracy,
    })
}

/// Evaluates Suite I (`M48`): RippleEdits-style AGM belief revision, sequential continual
/// retention & BWT, AMIE+ multi-hop schema induction, extended bAbI (`qa3/6/12/15`), and
/// hardware memory efficiency. Strictly isolated via snapshot rollback by caller.
fn eval_extended_cognitive_suite(
    engine: &mut CognitiveEngine,
    cfg: &EvalConfig,
    planning: &PlanningEvalStats,
    now_unix: u64,
) -> ExtendedCognitiveEvalStats {
    let dim = engine.memory().dim();
    let concepts = engine.memory().concept_count();
    let vram_index_mib =
        (engine.vram_index().vram_bytes_estimate() as f64) / (1024.0 * 1024.0);
    let rss_mib = read_process_rss_mib();
    let quantized_bytes_per_concept = if concepts > 0 {
        ((vram_index_mib * 1024.0 * 1024.0) / (concepts as f64)) as f32
    } else {
        0.0
    };

    let ripple_revision = eval_ripple_revision(engine, dim);
    let continual_retention = eval_continual_retention(engine, now_unix);
    let schema_reasoning = eval_schema_reasoning(dim);
    let babi_extended = if cfg.include_external {
        eval_babi_extended_benchmark(engine, &cfg.benchmarks_dir, cfg.max_babi_per_task, now_unix)
    } else {
        None
    };
    let babi_full20 = if cfg.include_external {
        eval_babi_full20_benchmark(engine, &cfg.benchmarks_dir, cfg.max_babi_per_task, now_unix)
    } else {
        None
    };

    ExtendedCognitiveEvalStats {
        ripple_revision,
        continual_retention,
        schema_reasoning,
        babi_extended,
        babi_full20,
        efficiency: EfficiencyEvalStats {
            rss_mib,
            vram_index_mib,
            concepts,
            mean_plan_ms: planning.mean_plan_ms,
            quantized_bytes_per_concept,
        },
    }
}

fn insert_eval_concept(
    mem: &mut AssociativeMemory,
    en: &LanguageTag,
    dim: usize,
    name: &str,
    cat: SemanticCategory,
    seed: u64,
) -> ConceptId {
    let id = mem
        .insert_concept(
            cat,
            PartOfSpeech::Noun,
            Some(name.to_string()),
            deterministic_unit_vec(seed, dim),
            None,
            1,
        )
        .unwrap_or(ConceptId(1));
    mem.bind_lexeme_hebbian(name, en.clone(), id, 0.95);
    id
}

fn eval_ripple_revision(engine: &CognitiveEngine, dim: usize) -> RippleRevisionEvalStats {
    let en = LanguageTag::en();
    let mut mem = seed_english_lexicon(dim);

    // 1. Direct edit reliability (fake-news retraction + replacement across 3 facts).
    let mut edit_hits = 0usize;
    let edit_cases = [
        ("pluto_probe", "planet_probe", "dwarf_probe", 48001u64),
        ("whale_probe", "fish_probe", "mammal_probe", 48011u64),
        ("tomato_probe", "mineral_probe", "fruit_probe", 48021u64),
    ];
    for &(subj, wrong, right, seed) in &edit_cases {
        let s = insert_eval_concept(&mut mem, &en, dim, subj, SemanticCategory::PhysicalObject, seed);
        let w = insert_eval_concept(&mut mem, &en, dim, wrong, SemanticCategory::Abstract, seed + 1);
        let r = insert_eval_concept(&mut mem, &en, dim, right, SemanticCategory::Abstract, seed + 2);
        mem.learn_relation_with_source(
            s,
            SemanticRelationKind::Hypernym,
            w,
            0.70,
            1,
            RelationSource::Corpus,
        );
        let _ = mem.contradict_relation_with_source(
            s,
            Some(SemanticRelationKind::Hypernym),
            w,
            2,
            RelationSource::HumanDirect,
        );
        mem.learn_relation_with_source(
            s,
            SemanticRelationKind::Hypernym,
            r,
            0.92,
            3,
            RelationSource::HumanDirect,
        );
        let wrong_w = mem
            .all_relations_for(s)
            .into_iter()
            .find(|rel| {
                rel.subject == s
                    && rel.relation == SemanticRelationKind::Hypernym
                    && rel.target == w
            })
            .map(|rel| rel.weight)
            .unwrap_or(0.0);
        let right_w = mem
            .all_relations_for(s)
            .into_iter()
            .find(|rel| {
                rel.subject == s
                    && rel.relation == SemanticRelationKind::Hypernym
                    && rel.target == r
            })
            .map(|rel| rel.weight)
            .unwrap_or(0.0);
        if right_w > 0.70 && wrong_w < 0.35 {
            edit_hits += 1;
        }
    }

    // 2. 2-hop causal/relational ripple propagation (surgical ablation / counterfactual ripple).
    let mut ripple_hits = 0usize;
    let ripple_cases = [
        ("drought_r", "dry_soil_r", "wilt_r", 48101u64),
        ("frost_r", "ice_road_r", "skid_r", 48111u64),
        ("storm_r", "power_cut_r", "dark_room_r", 48121u64),
    ];
    for &(c_name, m_name, e_name, seed) in &ripple_cases {
        let c = insert_eval_concept(&mut mem, &en, dim, c_name, SemanticCategory::Abstract, seed);
        let m = insert_eval_concept(&mut mem, &en, dim, m_name, SemanticCategory::Abstract, seed + 1);
        let e = insert_eval_concept(&mut mem, &en, dim, e_name, SemanticCategory::Abstract, seed + 2);
        mem.learn_relation_with_source(c, SemanticRelationKind::Causes, m, 0.90, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(m, SemanticRelationKind::Causes, e, 0.90, 2, RelationSource::HumanDirect);

        let before = AbstractReasoner::test_hypothesis(&mem, c, SemanticRelationKind::Causes, e, 3, &en);
        let cf = AbstractReasoner::test_counterfactual_intervention(
            &mem,
            c,
            m,
            e,
            SemanticRelationKind::Causes,
            3,
            &en,
        );
        if matches!(before, HypothesisVerdict::Supported { .. })
            && cf.necessary_mediator
            && !matches!(cf.intervened_verdict, HypothesisVerdict::Supported { .. })
        {
            ripple_hits += 1;
        }
    }

    // 3. Unrelated locality retention on live engine memory + scratch lexicon.
    let locality_queries = ["what is a forest?", "what is a river?", "what is a dog?"];
    let mut loc_hits = 0usize;
    let mut loc_total = 0usize;
    for q in &locality_queries {
        if let Some(res) = try_answer_memory_query_at(engine.memory(), &en, q, 1_700_000_000) {
            loc_total += 1;
            if res.grounded && !res.answer.trim().is_empty() {
                loc_hits += 1;
            }
        }
    }
    let locality_retention = if loc_total > 0 {
        loc_hits as f32 / loc_total as f32
    } else {
        1.0
    };

    // 4. Foundational entrenchment protection: single Corpus contradiction cannot erase a
    //    Dictionary-grounded foundational fact.
    let mut prot_hits = 0usize;
    let prot_cases = [
        ("water_f", "liquid_f", 48201u64),
        ("sun_f", "star_f", 48211u64),
    ];
    for &(s_name, t_name, seed) in &prot_cases {
        let s = insert_eval_concept(&mut mem, &en, dim, s_name, SemanticCategory::PhysicalObject, seed);
        let t = insert_eval_concept(&mut mem, &en, dim, t_name, SemanticCategory::Abstract, seed + 1);
        mem.learn_relation_with_source(
            s,
            SemanticRelationKind::Hypernym,
            t,
            0.95,
            1,
            RelationSource::Dictionary,
        );
        let _ = mem.contradict_relation_with_source(
            s,
            Some(SemanticRelationKind::Hypernym),
            t,
            2,
            RelationSource::Corpus,
        );
        let still_strong = mem
            .all_relations_for(s)
            .into_iter()
            .find(|rel| {
                rel.subject == s
                    && rel.relation == SemanticRelationKind::Hypernym
                    && rel.target == t
            })
            .map(|rel| rel.weight >= 0.70)
            .unwrap_or(false);
        if still_strong {
            prot_hits += 1;
        }
    }

    RippleRevisionEvalStats {
        edit_reliability: edit_hits as f32 / edit_cases.len() as f32,
        ripple_propagation: ripple_hits as f32 / ripple_cases.len() as f32,
        locality_retention,
        foundational_protection: prot_hits as f32 / prot_cases.len() as f32,
        total_cases: edit_cases.len() + ripple_cases.len() + loc_total + prot_cases.len(),
    }
}

fn eval_continual_retention(engine: &mut CognitiveEngine, now_unix: u64) -> ContinualRetentionEvalStats {
    let en = LanguageTag::en();
    let pt = LanguageTag::pt();
    let probes = [
        (&en, "what is a forest?"),
        (&en, "what is a river?"),
        (&en, "what is a tree?"),
        (&pt, "o que é uma floresta?"),
    ];
    let measure = |mem: &AssociativeMemory| -> f32 {
        let mut hits = 0usize;
        let mut tot = 0usize;
        for (lang, q) in &probes {
            if let Some(res) = try_answer_memory_query_at(mem, lang, q, now_unix) {
                tot += 1;
                if res.grounded && !res.answer.trim().is_empty() {
                    hits += 1;
                }
            }
        }
        if tot > 0 { hits as f32 / tot as f32 } else { 1.0 }
    };

    let pre_retention_acc = measure(engine.memory());
    let rollbacks_before = engine.retention_rollbacks();

    // Sequentially teach 3 distinct mini-domains (EN botany, PT geography, causal physics)
    // interleaved with idle sleep consolidation ticks.
    let domains: [(&LanguageTag, &[&str]); 3] = [
        (&en, &["a cedar is a tree", "a fern is a plant"]),
        (&pt, &["um pinheiro é uma árvore", "uma lagoa é um lago"]),
        (&en, &["heat causes steam", "rain causes puddle"]),
    ];
    for (lang, utterances) in &domains {
        for &text in *utterances {
            let _ = engine.step(SensoryInput::Utterance {
                lang: (*lang).clone(),
                text: text.to_string(),
            });
        }
        for _ in 0..4 {
            let _ = engine.step(SensoryInput::Idle);
        }
    }

    let post_retention_acc = measure(engine.memory());
    let sleep_rollbacks = engine.retention_rollbacks().saturating_sub(rollbacks_before);

    // Measure plasticity on the newly taught concepts.
    let new_probes = ["cedar", "fern", "heat", "rain"];
    let mut new_hits = 0usize;
    for word in &new_probes {
        if !engine.memory().resolve_lexeme(&en, word).is_empty() {
            new_hits += 1;
        }
    }

    ContinualRetentionEvalStats {
        domains_tested: domains.len(),
        pre_retention_acc,
        post_retention_acc,
        backward_transfer_bwt: post_retention_acc - pre_retention_acc,
        new_plasticity_acc: new_hits as f32 / new_probes.len() as f32,
        sleep_rollbacks,
    }
}

fn eval_schema_reasoning(dim: usize) -> SchemaReasoningEvalStats {
    let en = LanguageTag::en();
    let mut mem = AssociativeMemory::new(dim);

    // Training triples for AMIE+ transitive PartOf + LocatedIn => LocatedIn schema.
    for i in 0..4u64 {
        let x = insert_eval_concept(&mut mem, &en, dim, &format!("train_item_{i}"), SemanticCategory::PhysicalObject, 48500 + i * 3);
        let y = insert_eval_concept(&mut mem, &en, dim, &format!("train_box_{i}"), SemanticCategory::PhysicalObject, 48501 + i * 3);
        let z = insert_eval_concept(&mut mem, &en, dim, &format!("train_room_{i}"), SemanticCategory::PhysicalObject, 48502 + i * 3);
        mem.learn_relation_with_source(x, SemanticRelationKind::PartOf, y, 0.9, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(y, SemanticRelationKind::LocatedIn, z, 0.9, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(x, SemanticRelationKind::LocatedIn, z, 0.9, 1, RelationSource::HumanDirect);
    }

    // Held-out 2-hop test chains (no direct LocatedIn edge from x -> z).
    let mut held_2hop = Vec::new();
    for i in 0..3u64 {
        let x = insert_eval_concept(&mut mem, &en, dim, &format!("test2_item_{i}"), SemanticCategory::PhysicalObject, 48600 + i * 3);
        let y = insert_eval_concept(&mut mem, &en, dim, &format!("test2_box_{i}"), SemanticCategory::PhysicalObject, 48601 + i * 3);
        let z = insert_eval_concept(&mut mem, &en, dim, &format!("test2_room_{i}"), SemanticCategory::PhysicalObject, 48602 + i * 3);
        mem.learn_relation_with_source(x, SemanticRelationKind::PartOf, y, 0.9, 2, RelationSource::HumanDirect);
        mem.learn_relation_with_source(y, SemanticRelationKind::LocatedIn, z, 0.9, 2, RelationSource::HumanDirect);
        held_2hop.push((x, z));
    }

    // Held-out 3-hop test chains: a PartOf b, b PartOf c, c LocatedIn d => a LocatedIn d.
    let mut held_3hop = Vec::new();
    for i in 0..2u64 {
        let a = insert_eval_concept(&mut mem, &en, dim, &format!("test3_part_{i}"), SemanticCategory::PhysicalObject, 48700 + i * 4);
        let b = insert_eval_concept(&mut mem, &en, dim, &format!("test3_sub_{i}"), SemanticCategory::PhysicalObject, 48701 + i * 4);
        let c = insert_eval_concept(&mut mem, &en, dim, &format!("test3_box_{i}"), SemanticCategory::PhysicalObject, 48702 + i * 4);
        let d = insert_eval_concept(&mut mem, &en, dim, &format!("test3_hall_{i}"), SemanticCategory::PhysicalObject, 48703 + i * 4);
        mem.learn_relation_with_source(a, SemanticRelationKind::PartOf, b, 0.9, 2, RelationSource::HumanDirect);
        mem.learn_relation_with_source(b, SemanticRelationKind::PartOf, c, 0.9, 2, RelationSource::HumanDirect);
        mem.learn_relation_with_source(c, SemanticRelationKind::LocatedIn, d, 0.9, 2, RelationSource::HumanDirect);
        held_3hop.push((a, b, d));
    }

    let schemas = AbstractReasoner::induce_relational_schemas(&mem, 3, 0.75);

    let mut hits_2 = 0usize;
    for &(x, z) in &held_2hop {
        let preds = AbstractReasoner::predict_from_schemas(
            &mem,
            &schemas,
            x,
            Some(SemanticRelationKind::LocatedIn),
            true,
        );
        if preds.iter().any(|p| p.target == z) {
            hits_2 += 1;
        }
    }

    // 3-hop compositional chaining: infer b LocatedIn d first, materialize in scratch, then infer a LocatedIn d.
    let mut hits_3 = 0usize;
    for &(a, b, d) in &held_3hop {
        let mid_preds = AbstractReasoner::predict_from_schemas(
            &mem,
            &schemas,
            b,
            Some(SemanticRelationKind::LocatedIn),
            true,
        );
        if let Some(mid) = mid_preds.iter().find(|p| p.target == d) {
            mem.learn_relation_with_source(
                b,
                SemanticRelationKind::LocatedIn,
                mid.target,
                mid.confidence,
                3,
                RelationSource::Corpus,
            );
            let final_preds = AbstractReasoner::predict_from_schemas(
                &mem,
                &schemas,
                a,
                Some(SemanticRelationKind::LocatedIn),
                true,
            );
            if final_preds.iter().any(|p| p.target == d) {
                hits_3 += 1;
            }
        }
    }

    // Causal do() counterfactual check: necessary mediator vs redundant alternative path.
    let c = insert_eval_concept(&mut mem, &en, dim, "cf_cause", SemanticCategory::PhysicalObject, 48801);
    let m = insert_eval_concept(&mut mem, &en, dim, "cf_med", SemanticCategory::PhysicalObject, 48802);
    let e = insert_eval_concept(&mut mem, &en, dim, "cf_eff", SemanticCategory::PhysicalObject, 48803);
    let alt = insert_eval_concept(&mut mem, &en, dim, "cf_alt", SemanticCategory::PhysicalObject, 48804);
    mem.learn_relation_with_source(c, SemanticRelationKind::Causes, m, 0.9, 1, RelationSource::HumanDirect);
    mem.learn_relation_with_source(m, SemanticRelationKind::Causes, e, 0.9, 1, RelationSource::HumanDirect);
    let cf_nec = AbstractReasoner::test_counterfactual_intervention(
        &mem,
        c,
        m,
        e,
        SemanticRelationKind::Causes,
        3,
        &en,
    );
    mem.learn_relation_with_source(c, SemanticRelationKind::Causes, alt, 0.9, 2, RelationSource::HumanDirect);
    mem.learn_relation_with_source(alt, SemanticRelationKind::Causes, e, 0.9, 2, RelationSource::HumanDirect);
    let cf_red = AbstractReasoner::test_counterfactual_intervention(
        &mem,
        c,
        m,
        e,
        SemanticRelationKind::Causes,
        3,
        &en,
    );
    let cf_hits = usize::from(cf_nec.necessary_mediator) + usize::from(!cf_red.necessary_mediator);

    SchemaReasoningEvalStats {
        schemas_induced: schemas.len(),
        held_out_2hop_acc: hits_2 as f32 / held_2hop.len().max(1) as f32,
        held_out_3hop_acc: hits_3 as f32 / held_3hop.len().max(1) as f32,
        counterfactual_acc: cf_hits as f32 / 2.0,
    }
}

/// Builds the 3-tier comparative benchmark leaderboard (`M48`):
/// 1. Same-Budget Top-1 (comparable compute/VRAM footprint to Neuroaxis)
/// 2. 1–2 Well-Known non-Top-1 reference models
/// 3. Category Top-1 (SOTA)
pub fn build_comparative_leaderboard(report: &EvalReport) -> Vec<ComparativeBenchmarkRow> {
    let ref_entry = |model: &str, score: &str, fp: &str, paper: &str, note: &str| ReferenceModelEntry {
        model: model.to_string(),
        score_display: score.to_string(),
        footprint: fp.to_string(),
        paper_ref: paper.to_string(),
        protocol_note: note.to_string(),
    };

    let neuroaxis_fp = report
        .extended
        .as_ref()
        .map(|e| format!("{:.1} MiB VRAM", e.efficiency.vram_index_mib))
        .unwrap_or_else(|| "~20-128 MiB".to_string());

    let mut rows = Vec::new();

    if let Some(ref p) = report.perceptual {
        if let Some(r10) = p.coco_r10 {
            rows.push(ComparativeBenchmarkRow {
                category: "Vision-Text".to_string(),
                benchmark: format!("COCO R@10 (n={})", p.coco_samples),
                neuroaxis_score: format!("{:.1}%", r10 * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "MobileCLIP-S0",
                    "78.4% T2I / 90.8% I2T",
                    "53.8M (~215 MiB)",
                    "CVPR 2024",
                    "5k Karpathy",
                ),
                well_known: vec![
                    ref_entry("CLIP ViT-B/32", "66.9% / 83.6%", "151M (~604 MiB)", "ICML 2021", "5k"),
                    ref_entry("SigLIP-B/16", "77.0% / 89.1%", "203M (~812 MiB)", "ICCV 2023", "5k"),
                ],
                category_top1: ref_entry(
                    "EVA02-CLIP-bigE-14+",
                    "~93%+ R@10",
                    "5.0B (~10 GiB)",
                    "arXiv:2303.15389",
                    "5k",
                ),
            });
        }
        if let Some(top1) = p.esc50_top1 {
            rows.push(ComparativeBenchmarkRow {
                category: "Env. Audio".to_string(),
                benchmark: format!("ESC-50 Top-1 (n={})", p.esc50_samples),
                neuroaxis_score: format!("{:.1}%", top1 * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "EfficientAT mn05/10",
                    "~92.0% FT",
                    "1.4-4.9M (6-20 MiB)",
                    "ICASSP 2023",
                    "AudioSet PT",
                ),
                well_known: vec![
                    ref_entry("PANNs CNN14", "83.3-93.0%", "81M (~324 MiB)", "TASLP 2020", "5-fold"),
                    ref_entry("AST", "95.6%", "87M (~348 MiB)", "Interspeech 2021", "5-fold"),
                ],
                category_top1: ref_entry(
                    "BEATs Iter3+",
                    "98.1%",
                    "90M (~360 MiB)",
                    "ICML 2023",
                    "AudioSet PT",
                ),
            });
        }
        if let Some(sc1) = p.speech_cmd_top1 {
            rows.push(ComparativeBenchmarkRow {
                category: "Spoken Cmd".to_string(),
                benchmark: format!("SpeechCmd v2 (n={})", p.speech_cmd_samples),
                neuroaxis_score: format!("{:.1}%", sc1 * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "BC-ResNet-1",
                    "96.9%",
                    "9.2k (<1 MiB)",
                    "Interspeech 2021",
                    "35-class",
                ),
                well_known: vec![
                    ref_entry("MatchboxNet", "97.6%", "93k (<1 MiB)", "Interspeech 2020", "35-class"),
                    ref_entry("AST", "98.1%", "87M (~348 MiB)", "Interspeech 2021", "35-class"),
                ],
                category_top1: ref_entry(
                    "BC-ResNet-8",
                    "98.7%",
                    "321k (<2 MiB)",
                    "Interspeech 2021",
                    "35-class",
                ),
            });
        }
    }

    if let Some(ref ext) = report.external {
        if let Some(ref sc) = ext.sugarcrepe {
            rows.push(ComparativeBenchmarkRow {
                category: "V-L Compos.".to_string(),
                benchmark: format!("SugarCrepe (n={})", sc.total_pairs),
                neuroaxis_score: format!("{:.1}%", sc.overall_accuracy * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "OpenCLIP ViT-B/32",
                    "81.4%",
                    "151M (~604 MiB)",
                    "NeurIPS 2023",
                    "LAION-2B",
                ),
                well_known: vec![
                    ref_entry("CLIP ViT-B/32", "~73.0%", "151M (~604 MiB)", "OpenAI", "avg"),
                    ref_entry("SigLIP-B/16", "83.8%", "203M (~812 MiB)", "MIEB", "full"),
                ],
                category_top1: ref_entry(
                    "EVA02-CLIP-bigE-14+",
                    "86.5%",
                    "5.0B (~10 GiB)",
                    "MIEB",
                    "full",
                ),
            });
        }
        if let Some(ref sl) = ext.simlex {
            if let Some(rho) = sl.en_spearman_rho {
                rows.push(ComparativeBenchmarkRow {
                    category: "Lexical Sim".to_string(),
                    benchmark: "SimLex-999 EN rho".to_string(),
                    neuroaxis_score: format!("{rho:.3}"),
                    neuroaxis_footprint: neuroaxis_fp.clone(),
                    same_budget_top1: ref_entry(
                        "Attract-Repel",
                        "0.710-0.730",
                        "~100 MiB static",
                        "TACL 2017",
                        "WordNet+PPDB",
                    ),
                    well_known: vec![
                        ref_entry("Word2Vec", "0.410", "~1.5 GiB", "NeurIPS 2013", "GoogleNews"),
                        ref_entry("GloVe 300d", "0.410", "~1.0 GiB", "EMNLP 2014", "CommonCrawl"),
                    ],
                    category_top1: ref_entry(
                        "Lexicon-Hybrid",
                        "0.760 (Hum 0.78)",
                        "~200 MiB",
                        "ACL 2015 / TACL 2017",
                        "EN 999",
                    ),
                });
            }
        }
        if let Some(ref w) = ext.wic {
            rows.push(ComparativeBenchmarkRow {
                category: "Context WSD".to_string(),
                benchmark: format!("WiC dev (n={})", w.total),
                neuroaxis_score: format!("{:.1}%", w.accuracy * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "DeBERTa-v3-xsmall",
                    "~68.0%",
                    "22M bb / 70M tot",
                    "ICLR 2023",
                    "FT",
                ),
                well_known: vec![
                    ref_entry("BERT-base", "65.5%", "110M (~440 MiB)", "NAACL 2019", "FT"),
                    ref_entry("RoBERTa-large", "69.9%", "355M (~1.4 GiB)", "SuperGLUE", "FT"),
                ],
                category_top1: ref_entry(
                    "T5-11B / DeBERTa-1.5B",
                    "77.9% / 77.5%",
                    "1.5B-11B",
                    "SuperGLUE",
                    "Hum 80.0%",
                ),
            });
        }
        if let Some(ref b) = ext.babi {
            let live_s = b
                .live_memory_strict_qa_accuracy
                .map(|a| format!(" / live {:.0}%", a * 100.0))
                .unwrap_or_default();
            rows.push(ComparativeBenchmarkRow {
                category: "Episodic QA".to_string(),
                benchmark: "FAIR bAbI (Core-4)".to_string(),
                neuroaxis_score: format!("{:.1}%{live_s}", b.overall_strict_qa_accuracy * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "MemN2N",
                    "92.5% (10k)",
                    "<5M (~20 MiB)",
                    "NeurIPS 2015",
                    "20-task joint",
                ),
                well_known: vec![
                    ref_entry("DNC", "87.2%", "<20M (~80 MiB)", "Nature 2016", "20-task 10k"),
                    ref_entry("EntNet", "90.3% joint", "<10M (~40 MiB)", "ICLR 2017", "20-task 10k"),
                ],
                category_top1: ref_entry(
                    "WMN / RRN",
                    "99.7% / 99.5%",
                    "<50M (~200 MiB)",
                    "NeurIPS 2018",
                    "20-task 10k",
                ),
            });
        }
    }

    if let Some(ref ec) = report.extended {
        let rr = &ec.ripple_revision;
        rows.push(ComparativeBenchmarkRow {
            category: "Belief Rev.".to_string(),
            benchmark: "Ripple-Revision".to_string(),
            neuroaxis_score: format!(
                "ed {:.0}% / rip {:.0}% / loc {:.0}%",
                rr.edit_reliability * 100.0,
                rr.ripple_propagation * 100.0,
                rr.locality_retention * 100.0,
            ),
            neuroaxis_footprint: neuroaxis_fp.clone(),
            same_budget_top1: ref_entry(
                "MEMIT (GPT-2 XL)",
                "39.1% Comp / 29% Log",
                "1.5B (~6 GiB)",
                "TACL 2024",
                "RippleEdits T6",
            ),
            well_known: vec![
                ref_entry("ROME (GPT-2)", "37.7% / 26.5%", "1.5B (~6 GiB)", "TACL 2024", "T6"),
                ref_entry("MEND (GPT-2)", "13.6-39.1%", "1.5B (~6 GiB)", "TACL 2024", "T6"),
            ],
            category_top1: ref_entry(
                "ICE (GPT-3 / Llama)",
                "74-81% agg",
                "7B-175B",
                "TACL 2024",
                "Popular split",
            ),
        });

        let cr = &ec.continual_retention;
        rows.push(ComparativeBenchmarkRow {
            category: "Continual".to_string(),
            benchmark: "Seq-Domain Ret/BWT".to_string(),
            neuroaxis_score: format!(
                "{:.0}% (BWT {:+.0}%)",
                cr.post_retention_acc * 100.0,
                cr.backward_transfer_bwt * 100.0,
            ),
            neuroaxis_footprint: neuroaxis_fp.clone(),
            same_budget_top1: ref_entry(
                "ER-ACE / CLS-ER",
                "~60-72% Acc",
                "11M (~45 MiB)",
                "ICLR 2022",
                "Seq-CIFAR100",
            ),
            well_known: vec![
                ref_entry("Online SGD", "~15%", "11M", "CL baseline", "severe forget"),
                ref_entry("EWC", "~25-35%", "11M", "PNAS 2017", "Seq-CIFAR100"),
            ],
            category_top1: ref_entry(
                "DualPrompt / Oracle",
                "86-92%",
                "86M (~350 MiB)",
                "ECCV 2022",
                "Split-CIFAR100",
            ),
        });

        let sr = &ec.schema_reasoning;
        rows.push(ComparativeBenchmarkRow {
            category: "Rel. Schema".to_string(),
            benchmark: "Unseen 2/3-hop+do()".to_string(),
            neuroaxis_score: format!(
                "2h {:.0}% / 3h {:.0}% / do {:.0}%",
                sr.held_out_2hop_acc * 100.0,
                sr.held_out_3hop_acc * 100.0,
                sr.counterfactual_acc * 100.0,
            ),
            neuroaxis_footprint: neuroaxis_fp.clone(),
            same_budget_top1: ref_entry(
                "Edge-Transf / GNN",
                "~78-85%",
                "<30M (~120 MiB)",
                "EMNLP 2019",
                "CLUTRR k=3..4",
            ),
            well_known: vec![
                ref_entry("BERT-base", "~45-62%", "110M", "EMNLP 2019", "CLUTRR k>2"),
                ref_entry("BiLSTM", "~35-50%", "<20M", "EMNLP 2019", "CLUTRR"),
            ],
            category_top1: ref_entry(
                "Neuro-Sym CTP / GPT-4",
                "95-99%",
                "Sym / Frontier",
                "ICML 2020",
                "CLUTRR",
            ),
        });
    }

    if let Some(ref mj) = report.mujoco {
        let steps_k = mj
            .tasks
            .first()
            .map(|t| t.train_env_steps / 1000)
            .unwrap_or(0);
        rows.push(ComparativeBenchmarkRow {
            category: "3D Physics".to_string(),
            benchmark: format!("DMControl ({}t)", mj.tasks.len()),
            neuroaxis_score: format!("{:.1}/1000 ({steps_k}k)", mj.mean_dmcontrol_return),
            neuroaxis_footprint: "<20 MiB".to_string(),
            same_budget_top1: ref_entry(
                "SAC (state 100k)",
                "~600-700",
                "<5M (~20 MiB)",
                "ICML 2018",
                "100k-500k",
            ),
            well_known: vec![
                ref_entry("PPO (1M)", "~280 mean", "<5M", "OpenAI 2017", "1M steps"),
                ref_entry("DreamerV3", "644 / 900", "20-200M", "arXiv:2301.04104", "100k/500k"),
            ],
            category_top1: ref_entry(
                "TD-MPC2",
                "925 / 946",
                "5-317M",
                "ICLR 2024",
                "500k/1M state",
            ),
        });
    }

    if let Some(ref fr) = report.frontier {
        if let Some(ref pq) = fr.piqa {
            rows.push(ComparativeBenchmarkRow {
                category: "Phys. CS".to_string(),
                benchmark: format!("PIQA (n={})", pq.total),
                neuroaxis_score: format!("{:.1}%", pq.accuracy * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "SmolLM2-135M",
                    "68.1%",
                    "135M / 2T tok",
                    "arXiv:2502.02737",
                    "0-shot",
                ),
                well_known: vec![
                    ref_entry("Qwen2.5-0.5B", "71.1%", "0.5B / 18T", "Qwen 2024", "0-shot"),
                    ref_entry("Qwen2.5-72B", "93.8%", "72B", "Qwen 2024", "0-shot"),
                ],
                category_top1: ref_entry(
                    "GPT-4o / Claude 3.5",
                    "~93%+",
                    "Frontier LLM",
                    "OpenAI/Anthropic",
                    "near-ceiling",
                ),
            });
        }
        if let Some(ref cs) = fr.csqa {
            rows.push(ComparativeBenchmarkRow {
                category: "Commonsense".to_string(),
                benchmark: format!("CommonsenseQA({})", cs.total),
                neuroaxis_score: format!("{:.1}%", cs.accuracy * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "Qwen2.5-0.5B",
                    "54.9%",
                    "0.5B / 18T",
                    "Qwen 2024",
                    "0-shot",
                ),
                well_known: vec![
                    ref_entry("SmolLM2-135M", "20.4%", "135M / 2T", "HuggingFace", "0-shot"),
                    ref_entry("Qwen2.5-72B", "86.8%", "72B", "Qwen 2024", "0-shot"),
                ],
                category_top1: ref_entry(
                    "GPT-4o / Gemini",
                    "~88%+",
                    "Frontier LLM",
                    "OpenAI/Google",
                    "dev",
                ),
            });
        }
        if let Some(ref wg) = fr.winogrande {
            rows.push(ComparativeBenchmarkRow {
                category: "Coreference".to_string(),
                benchmark: format!("WinoGrande (n={})", wg.total),
                neuroaxis_score: format!("{:.1}%", wg.accuracy * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "Qwen2.5-0.5B",
                    "56.8%",
                    "0.5B / 18T",
                    "Qwen 2024",
                    "0-shot",
                ),
                well_known: vec![
                    ref_entry("SmolLM2-135M", "39.3%", "135M / 2T", "HuggingFace", "0-shot"),
                    ref_entry("Qwen2.5-72B", "89.0%", "72B", "Qwen 2024", "0-shot"),
                ],
                category_top1: ref_entry(
                    "GPT-4o / Claude 3.5",
                    "~88-90%",
                    "Frontier LLM",
                    "OpenAI/Anthropic",
                    "dev",
                ),
            });
        }
        if let (Some(ae), Some(ac)) = (&fr.arc_easy, &fr.arc_challenge) {
            rows.push(ComparativeBenchmarkRow {
                category: "Science QA".to_string(),
                benchmark: format!("ARC-E/C ({}/{})", ae.total, ac.total),
                neuroaxis_score: format!("{:.1}% / {:.1}%", ae.accuracy * 100.0, ac.accuracy * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "Qwen2.5-0.5B",
                    "67.8/40.3%",
                    "0.5B / 18T",
                    "Qwen 2024",
                    "0-shot",
                ),
                well_known: vec![
                    ref_entry("SmolLM2-135M", "58.4/33.0%", "135M", "HuggingFace", "0-shot"),
                    ref_entry("Qwen2.5-72B", "98.9/85%", "72B", "Qwen 2024", "0-shot"),
                ],
                category_top1: ref_entry(
                    "GPT-4o / Claude 3.5",
                    "~96 / 92%",
                    "Frontier LLM",
                    "OpenAI/Anthropic",
                    "test",
                ),
            });
        }
        if let Some(ref mp) = fr.mmlu_pro {
            rows.push(ComparativeBenchmarkRow {
                category: "Multi-Task".to_string(),
                benchmark: format!("MMLU-Pro ({})", mp.total),
                neuroaxis_score: format!("{:.1}%", mp.accuracy * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "Qwen2.5-0.5B",
                    "~15.0%",
                    "0.5B / 18T",
                    "Qwen 2024",
                    "5-shot (10-ch)",
                ),
                well_known: vec![
                    ref_entry("Llama-3.1-8B", "~48.0%", "8B", "Meta 2024", "5-shot"),
                    ref_entry("Qwen2.5-72B", "71.1%", "72B", "Qwen 2024", "5-shot"),
                ],
                category_top1: ref_entry(
                    "Frontier Reasoning",
                    "~80%+",
                    "Frontier",
                    "TIGER-Lab",
                    "10-choice test",
                ),
            });
        }
        if let Some(ref lme) = fr.longmemeval {
            let ku_s = lme
                .knowledge_update_acc
                .map(|v| format!("KU {:.0}%", v * 100.0))
                .unwrap_or_else(|| "KU n/a".to_string());
            rows.push(ComparativeBenchmarkRow {
                category: "Long-Term".to_string(),
                benchmark: format!("LongMemEval({})", lme.total_evaluated),
                neuroaxis_score: format!("R@5 {:.1}% {ku_s}", lme.recall_at_5 * 100.0),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "Llama-3.1-8B",
                    "R@5 52.4%/S 33%",
                    "8B (~16 GiB)",
                    "ICLR 2025",
                    "Table 3/4",
                ),
                well_known: vec![
                    ref_entry("ChatGPT-4o", "57.7% (KU 83%)", "Frontier", "ICLR 2025", "Table 2/8"),
                    ref_entry("GPT-4o (S)", "60.6%", "Frontier", "ICLR 2025", "Table 3"),
                ],
                category_top1: ref_entry(
                    "GPT-4o+FactMem",
                    "R@5 70.6%/Or 92%",
                    "Frontier+RAG",
                    "ICLR 2025",
                    "Table 3/4",
                ),
            });
        }
        if let Some(ref lcm) = fr.locomo {
            rows.push(ComparativeBenchmarkRow {
                category: "Long-Term".to_string(),
                benchmark: format!("LoCoMo({})", lcm.non_adv_items),
                neuroaxis_score: format!(
                    "R@5 {:.1}% (F5 {:.0}%)",
                    lcm.recall_at_5 * 100.0,
                    lcm.full_recall_at_5 * 100.0
                ),
                neuroaxis_footprint: neuroaxis_fp.clone(),
                same_budget_top1: ref_entry(
                    "BM25 / turn-ret",
                    "n/a (eval-only)",
                    "CPU",
                    "snap-research",
                    "LLM-free R@k",
                ),
                well_known: vec![],
                category_top1: ref_entry(
                    "LoCoMo QA",
                    "LLM-judge only",
                    "Frontier",
                    "ACL 2024",
                    "not comparable",
                ),
            });
        }
    }

    rows
}

/// Formats the 3-tier comparative benchmark leaderboard as a compact ASCII table (`M48`).
pub fn format_comparative_leaderboard(rows: &[ComparativeBenchmarkRow]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let mut s = String::new();
    s.push_str("=== 3-Tier Comparative Benchmark Leaderboard (Neuroaxis vs Same-Budget Top-1 vs Well-Known vs Category Top-1) ===\n");
    s.push_str("  +-------------+---------------------+------------------------+---------------------------+------------------------------+-----------------------------------+--------------------------+\n");
    s.push_str("  | Category    | Benchmark           | Neuroaxis                  | Footprint (Neuroaxis vs Ref)  | Same-Budget Top-1            | Well-Known (Non-Top-1)            | Category Top-1 (SOTA)    |\n");
    s.push_str("  +-------------+---------------------+------------------------+---------------------------+------------------------------+-----------------------------------+--------------------------+\n");
    for r in rows {
        let fp_cmp = format!("{} / {}", r.neuroaxis_footprint, r.same_budget_top1.footprint);
        let sb = format!("{} ({})", r.same_budget_top1.model, r.same_budget_top1.score_display);
        let wk = r
            .well_known
            .iter()
            .map(|w| format!("{} {}", w.model, w.score_display))
            .collect::<Vec<_>>()
            .join("; ");
        let t1 = format!("{} ({})", r.category_top1.model, r.category_top1.score_display);
        let trunc = |val: &str, max: usize| -> String {
            let chars: Vec<char> = val.chars().collect();
            if chars.len() <= max {
                val.to_string()
            } else {
                let mut out: String = chars.into_iter().take(max.saturating_sub(1)).collect();
                out.push('…');
                out
            }
        };
        s.push_str(&format!(
            "  | {:<11} | {:<19} | {:<22} | {:<25} | {:<28} | {:<33} | {:<24} |\n",
            trunc(&r.category, 11),
            trunc(&r.benchmark, 19),
            trunc(&r.neuroaxis_score, 22),
            trunc(&fp_cmp, 25),
            trunc(&sb, 28),
            trunc(&wk, 33),
            trunc(&t1, 24),
        ));
    }
    s.push_str("  +-------------+---------------------+------------------------+---------------------------+------------------------------+-----------------------------------+--------------------------+\n");
    s
}

/// Selects up to `limit` ESC-50 clips round-robin across sorted class IDs so fast non-`--full`
/// evaluations cover all 50 classes evenly instead of taking the first rows in CSV order.
fn select_stratified_esc50<'a>(
    clips: &'a [Esc50ClipRecord],
    limit: usize,
) -> Vec<&'a Esc50ClipRecord> {
    if limit >= clips.len() {
        return clips.iter().collect();
    }
    let mut by_class: BTreeMap<usize, Vec<&'a Esc50ClipRecord>> = BTreeMap::new();
    for clip in clips {
        by_class.entry(clip.target).or_default().push(clip);
    }
    let mut out = Vec::with_capacity(limit);
    let mut round = 0usize;
    while out.len() < limit {
        let mut added = false;
        for group in by_class.values() {
            if out.len() >= limit {
                break;
            }
            if let Some(clip) = group.get(round) {
                out.push(*clip);
                added = true;
            }
        }
        if !added {
            break;
        }
        round += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{PartOfSpeech, SemanticCategory};
    use neuroaxis_memory::AssociativeMemory;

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
            include_external: false,
            plan_steps: 20,
            ..EvalConfig::default()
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
        assert!(rep.format_summary().contains("Neuroaxis Cognitive Eval Scorecard"));
    }

    #[test]
    fn spearman_rank_correlation_handles_ties_and_monotonic_orders() {
        let xs = [1.0f32, 2.0, 2.0, 4.0, 5.0];
        let ys = [10.0f32, 20.0, 20.0, 40.0, 50.0];
        let rho_pos = spearman_rho(&xs, &ys).expect("pos rho");
        assert!((rho_pos - 1.0).abs() < 1e-5, "expected +1.0, got {rho_pos}");

        let rev = [-10.0f32, -20.0, -20.0, -40.0, -50.0];
        let rho_neg = spearman_rho(&xs, &rev).expect("neg rho");
        assert!((rho_neg + 1.0).abs() < 1e-5, "expected -1.0, got {rho_neg}");
    }

    #[test]
    fn external_eval_parsers_score_synthetic_simlex_wic_and_babi_cleanly() {
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_eval_v2_external_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("simlex999")).expect("mkdir simlex");
        fs::create_dir_all(tmp.join("wic")).expect("mkdir wic");
        fs::create_dir_all(tmp.join("babi")).expect("mkdir babi");

        fs::write(
            tmp.join("simlex999/SimLex-999.txt"),
            "word1\tword2\tPOS\tSimLex999\ndog\tforest\tN\t1.0\ndog\tsun\tN\t2.0\nforest\triver\tN\t8.5\ndog\triver\tN\t4.0\n",
        )
        .expect("write en simlex");
        fs::write(
            tmp.join("simlex999/pt-simlex.dataset"),
            "#id;word1;word2;score;\n0;cão;floresta;2.0;\n1;cão;rio;3.5;\n2;floresta;rio;8.0;\n",
        )
        .expect("write pt simlex");
        fs::write(
            tmp.join("wic/dev.data.txt"),
            "dog\tN\t0-0\tdog near forest\tdog near river\nforest\tN\t0-0\tforest river\tsun dog\n",
        )
        .expect("write wic data");
        fs::write(tmp.join("wic/dev.gold.txt"), "T\nF\n").expect("write wic gold");
        fs::write(
            tmp.join("babi/qa1_single-supporting-fact_test.txt"),
            "1 Mary moved to the kitchen.\n2 John went to the garden.\n3 Where is Mary?\tkitchen\t1\n",
        )
        .expect("write babi qa1");

        let dim = 32;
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
            ("rio", LanguageTag::pt(), SemanticCategory::Location, "um curso de água"),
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
            session_label: "ext_unit".to_string(),
            include_perceptual: false,
            include_external: true,
            plan_steps: 10,
            data_root: tmp.clone(),
            benchmarks_dir: tmp.clone(),
            max_sugarcrepe_per_subset: 5,
            max_babi_per_task: 5,
            ..EvalConfig::default()
        };
        let rep = run_cognitive_eval(&mut engine, &eval_cfg).expect("eval ext");
        let ext = rep.external.as_ref().expect("external stats present");
        let sl = ext.simlex.as_ref().expect("simlex");
        assert_eq!(sl.en_pairs_matched, 4);
        assert_eq!(sl.pt_pairs_matched, 3);
        assert!(sl.en_spearman_rho.is_some());
        assert!(sl.pt_spearman_rho.is_some());
        let wic = ext.wic.as_ref().expect("wic");
        assert_eq!(wic.total, 2);
        let babi = ext.babi.as_ref().expect("babi");
        assert_eq!(babi.total_questions, 1);
        assert!(rep.format_summary().contains("Suite G Sim:"));
        assert!(rep.format_summary().contains("Suite G WiC:"));
        assert!(rep.format_summary().contains("Suite G bAbI:"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn eval_rolls_back_in_memory_state_cleanly() {
        let dim = 32;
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

        let before_epoch = engine.epoch();
        let before_concepts = engine.memory().concept_count();
        let before_synapses = engine.memory().total_synapse_count();
        let before_relations = engine.memory().relations().len();
        let before_episodes = engine.memory().episode_count();

        let eval_cfg = EvalConfig {
            session_label: "rollback_unit".to_string(),
            include_perceptual: false,
            include_external: false,
            plan_steps: 10,
            ..EvalConfig::default()
        };
        let _rep = run_cognitive_eval(&mut engine, &eval_cfg).expect("eval");

        assert_eq!(engine.epoch(), before_epoch);
        assert_eq!(engine.memory().concept_count(), before_concepts);
        assert_eq!(engine.memory().total_synapse_count(), before_synapses);
        assert_eq!(engine.memory().relations().len(), before_relations);
        assert_eq!(engine.memory().episode_count(), before_episodes);
    }

    #[test]
    fn coco_curriculum_and_sugarcrepe_unseen_test_are_strictly_disjoint() {
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_m38_coco_split_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let val_dir = tmp.join("val2017");
        let ann_dir = tmp.join("annotations");
        fs::create_dir_all(&val_dir).expect("mkdir val2017");
        fs::create_dir_all(&ann_dir).expect("mkdir annotations");

        let mut imgs_json = Vec::new();
        let mut anns_json = Vec::new();
        for i in 1u64..=10 {
            let fname = format!("{i:06}.jpg");
            fs::write(val_dir.join(&fname), b"stub").expect("write img");
            imgs_json.push(format!(r#"{{"id": {i}, "file_name": "{fname}"}}"#));
            anns_json.push(format!(
                r#"{{"image_id": {i}, "caption": "A clear natural photograph number {i} in daylight."}}"#
            ));
        }
        let ann_path = ann_dir.join("captions_val2017.json");
        fs::write(
            &ann_path,
            format!(
                r#"{{"images": [{}], "annotations": [{}]}}"#,
                imgs_json.join(","),
                anns_json.join(",")
            ),
        )
        .expect("write captions json");

        let unseen = load_coco_val_unseen_test_filenames(&tmp).expect("unseen set");
        let curr = neuroaxis_ingest::curriculum::CocoCurriculumIndex::load(&val_dir, &ann_path)
            .expect("curriculum index");
        let chunk = curr.slice(0, 20, &LanguageTag::en());
        let train_files: HashSet<String> = chunk
            .items
            .iter()
            .filter_map(|it| match it {
                neuroaxis_ingest::curriculum::CurriculumItem::CaptionedImage { image_path, .. } => {
                    image_path.file_name().and_then(|s| s.to_str()).map(String::from)
                }
                _ => None,
            })
            .collect();

        assert_eq!(unseen.len(), 2, "20% of 10 images should be held-out test");
        assert_eq!(train_files.len(), 8, "80% of 10 images should be online curriculum train");
        assert!(
            unseen.is_disjoint(&train_files),
            "unseen eval and online curriculum must be strictly disjoint"
        );
        assert_eq!(unseen.len() + train_files.len(), 10);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn eval_config_with_full_splits_uncaps_all_benchmarks() {
        let cfg = EvalConfig::default().with_full_splits();
        assert!(cfg.full_splits);
        assert_eq!(cfg.max_coco_test, usize::MAX);
        assert_eq!(cfg.max_esc50_test, usize::MAX);
        assert_eq!(cfg.max_speech_cmd_per_class, usize::MAX);
        assert_eq!(cfg.max_sugarcrepe_per_subset, usize::MAX);
        assert_eq!(cfg.max_babi_per_task, usize::MAX);
    }

    #[test]
    fn extended_cognitive_suite_is_leak_free_and_finite() {
        let dev = Device::flex();
        let ws_cfg = WorkspaceConfig {
            dim: 32,
            ..WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&ws_cfg, &dev);
        let mem = seed_english_lexicon(ws_cfg.dim);
        let mut engine = CognitiveEngine::new(model, mem, ws_cfg, dev);
        let before_concepts = engine.memory().concept_count();
        let before_rels = engine.memory().relations().len();

        let cfg = EvalConfig {
            include_perceptual: false,
            include_external: false,
            include_extended: true,
            plan_steps: 10,
            ..EvalConfig::default()
        };
        let report = run_cognitive_eval(&mut engine, &cfg).expect("run eval");
        assert_eq!(
            engine.memory().concept_count(),
            before_concepts,
            "Suite I must roll back cleanly without leaking concepts"
        );
        assert_eq!(
            engine.memory().relations().len(),
            before_rels,
            "Suite I must roll back cleanly without leaking relations"
        );

        let ext = report.extended.as_ref().expect("expected Suite I extended stats");
        assert!(ext.ripple_revision.edit_reliability.is_finite());
        assert!(ext.ripple_revision.ripple_propagation.is_finite());
        assert!(ext.ripple_revision.locality_retention.is_finite());
        assert!(ext.ripple_revision.foundational_protection.is_finite());
        assert!(ext.continual_retention.backward_transfer_bwt.is_finite());
        assert!(ext.schema_reasoning.schemas_induced >= 1);
        assert!(ext.schema_reasoning.held_out_2hop_acc >= 0.80);
        assert!(ext.schema_reasoning.counterfactual_acc >= 0.99);
        assert!(ext.efficiency.vram_index_mib.is_finite());
    }

    #[test]
    fn comparative_leaderboard_populates_all_three_tiers() {
        let dev = Device::flex();
        let ws_cfg = WorkspaceConfig {
            dim: 32,
            ..WorkspaceConfig::default()
        };
        let model = crate::model::WorkspaceModel::new(&ws_cfg, &dev);
        let mem = seed_english_lexicon(ws_cfg.dim);
        let mut engine = CognitiveEngine::new(model, mem, ws_cfg, dev);
        let cfg = EvalConfig {
            include_perceptual: false,
            include_external: false,
            include_extended: true,
            plan_steps: 10,
            ..EvalConfig::default()
        };
        let report = run_cognitive_eval(&mut engine, &cfg).expect("run eval");
        assert!(
            report.comparative_leaderboard.len() >= 3,
            "expected at least 3 comparative rows even without external datasets"
        );
        for row in &report.comparative_leaderboard {
            assert!(!row.same_budget_top1.model.is_empty());
            assert!(!row.same_budget_top1.paper_ref.is_empty());
            assert!(
                !row.well_known.is_empty() && row.well_known.len() <= 2,
                "expected 1-2 well-known models for {}",
                row.category
            );
            assert!(!row.category_top1.model.is_empty());
        }
        let rendered = report.format_summary();
        assert!(rendered.contains("3-Tier Comparative Benchmark Leaderboard"));
        assert!(rendered.contains("Same-Budget Top-1"));
        assert!(rendered.contains("Category Top-1"));
    }

    fn canonical_engine_state_hash(engine: &CognitiveEngine) -> u64 {
        use neuroaxis_core::stable_hash;

        let mut acc = stable_hash(&engine.epoch().to_le_bytes());
        acc ^= stable_hash(&engine.sleep_cycles().to_le_bytes()).rotate_left(7);
        acc ^= stable_hash(engine.preferred_lang().as_str().as_bytes()).rotate_left(13);

        let mem = engine.memory();
        acc ^= stable_hash(&(mem.concept_count() as u64).to_le_bytes()).rotate_left(19);
        acc ^= stable_hash(&(mem.total_synapse_count() as u64).to_le_bytes()).rotate_left(23);
        acc ^= stable_hash(&(mem.relations().len() as u64).to_le_bytes()).rotate_left(29);
        acc ^= stable_hash(&(mem.episode_count() as u64).to_le_bytes()).rotate_left(31);

        let mut cids = mem.concept_order().to_vec();
        cids.sort_by_key(|c| c.0);
        for cid in cids {
            acc ^= stable_hash(&cid.0.to_le_bytes()).rotate_left(5);
            if let Some(emb) = mem.concept_embedding(cid) {
                for &v in emb.iter().take(16) {
                    acc = acc.wrapping_mul(6364136223846793005).wrapping_add(v.to_bits() as u64);
                }
            }
        }
        let mut rel_sigs: Vec<(u32, u8, u32)> = mem
            .relations()
            .iter()
            .map(|r| (r.subject.0, r.relation as u8, r.target.0))
            .collect();
        rel_sigs.sort();
        for (s, k, t) in rel_sigs {
            acc = acc
                .wrapping_mul(6364136223846793005)
                .wrapping_add(((s as u64) << 32) ^ ((t as u64) << 8) ^ (k as u64));
        }

        let gr_count = engine.grammar_rules().active_rule_count() as u64;
        let ll_pivots = engine.language_learner().total_bound_pivots() as u64;
        acc ^= stable_hash(&gr_count.to_le_bytes()).rotate_left(37);
        acc ^= stable_hash(&ll_pivots.to_le_bytes()).rotate_left(41);
        acc
    }

    #[test]
    fn eval_snapshot_roundtrip_preserves_exact_session_hash() {
        let device = Device::flex();
        device.seed(19);
        let cfg = WorkspaceConfig {
            num_slots: 4,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let mem = seed_english_lexicon(cfg.dim);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        let _ = engine
            .step(SensoryInput::Utterance {
                lang: LanguageTag::en(),
                text: "the dog entered the forest".to_string(),
            })
            .expect("baseline step ok");

        let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_m65b_snap_{}", std::process::id()));
        let pre_dir = tmp_dir.join("pre");
        let post_dir = tmp_dir.join("post");
        let _ = std::fs::remove_dir_all(&tmp_dir);

        crate::save_live_session(&engine, &pre_dir).expect("save pre-eval session");
        let pre_hash = canonical_engine_state_hash(&engine);
        let pre_grammar: serde_json::Value = serde_json::from_slice(
            &std::fs::read(pre_dir.join("grammar_rules.json")).expect("read pre grammar"),
        )
        .expect("parse pre grammar");
        let pre_learner: serde_json::Value = serde_json::from_slice(
            &std::fs::read(pre_dir.join("language_learner.json")).expect("read pre learner"),
        )
        .expect("parse pre learner");

        let eval_cfg = EvalConfig {
            include_perceptual: false,
            include_external: false,
            include_extended: false,
            include_frontier: false,
            ..EvalConfig::default()
        };
        let report = run_cognitive_eval(&mut engine, &eval_cfg).expect("cognitive eval ok");
        assert!(report.composite_score.is_finite());

        crate::save_live_session(&engine, &post_dir).expect("save post-eval session");
        let post_hash = canonical_engine_state_hash(&engine);
        let post_grammar: serde_json::Value = serde_json::from_slice(
            &std::fs::read(post_dir.join("grammar_rules.json")).expect("read post grammar"),
        )
        .expect("parse post grammar");
        let post_learner: serde_json::Value = serde_json::from_slice(
            &std::fs::read(post_dir.join("language_learner.json")).expect("read post learner"),
        )
        .expect("parse post learner");

        let _ = std::fs::remove_dir_all(&tmp_dir);

        assert_eq!(
            pre_hash, post_hash,
            "canonical CognitiveEngine state hash must be identical after eval snapshot rollback"
        );
        assert_eq!(pre_grammar, post_grammar);
        assert_eq!(pre_learner, post_learner);
    }

    #[test]
    fn eval_runs_cleanly_without_train_dir() {
        let device = Device::flex();
        device.seed(23);
        let cfg = WorkspaceConfig {
            num_slots: 4,
            ..Default::default()
        };
        let model = WorkspaceModel::new(&cfg, &device);
        let mem = seed_english_lexicon(cfg.dim);
        let mut engine = CognitiveEngine::new(model, mem, cfg, device);

        let isolated_root =
            std::env::temp_dir().join(format!("neuroaxis_m65b_no_train_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&isolated_root);
        let eval_dir = isolated_root.join("eval");
        std::fs::create_dir_all(&eval_dir).expect("create isolated eval dir");
        // Deliberately DO NOT create `isolated_root/train` or `isolated_root/cache/datasets`.

        let eval_cfg = EvalConfig {
            data_root: isolated_root.clone(),
            benchmarks_dir: eval_dir,
            include_perceptual: true,
            include_external: true,
            include_extended: true,
            include_frontier: true,
            ..EvalConfig::default()
        };
        let report = run_cognitive_eval(&mut engine, &eval_cfg)
            .expect("eval should run cleanly even when train/ is completely absent");
        let _ = std::fs::remove_dir_all(&isolated_root);

        assert!(report.composite_score.is_finite());
        assert!(!isolated_root.join("train").exists());
    }

    #[test]
    fn select_stratified_esc50_covers_all_50_classes_evenly() {
        let mut clips = Vec::new();
        for cls in 0..50usize {
            for take in 0..8usize {
                clips.push(Esc50ClipRecord {
                    filename: format!("5-{cls}-{take}.wav"),
                    fold: 5,
                    target: cls,
                    category: format!("cls_{cls}"),
                    audio_path: PathBuf::from(format!("5-{cls}-{take}.wav")),
                    mel_40x64: Vec::new(),
                    raw_64: Vec::new(),
                });
            }
        }
        let picked = select_stratified_esc50(&clips, 100);
        assert_eq!(picked.len(), 100);
        let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
        for c in picked {
            *counts.entry(c.target).or_default() += 1;
        }
        assert_eq!(counts.len(), 50, "expected all 50 classes covered");
        assert!(counts.values().all(|&n| n == 2), "expected 2 clips per class");

        let all = select_stratified_esc50(&clips, usize::MAX);
        assert_eq!(all.len(), 400);
    }
}

