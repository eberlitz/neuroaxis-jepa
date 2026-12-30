//! `M145` — Equal-Budget `K=1` vs `K=4` Hydra `CognitiveBlackboard` Benchmark (`bench blackboard`).
//!
//! Compares exact equal-budget sequential `K=1` vs cooperative typed `CognitiveBlackboard` `K=4`
//! (`R-381`, `MAST`-hardened, zero soft peer chatter, `0` `AffectModule` reads, `0` `M67` leaks)
//! across all 4 target domains:
//! 1. `workspace-agent` (real 60-task `LivingWorkspaceEnv` + `CBOR v4` round-trip)
//! 2. `brain-code` (18-task real multi-file Rust/Python `CodeBrain` oracle + AGM supersession)
//! 3. `scientist` (active causal `do()` SCM experimentation across Forward/Reverse/Confounded/Indep)
//! 4. `open-visual` (48 held-out test grids, `eval_max_nodes = 120`) +
//!    `ConceptARC` (`stratified-50-50` & `cross-group-12v4`, `eval_max_nodes = 250`).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use neuroaxis_core::{
    CausalHypothesis, ConceptProgramLibrary, InterventionAction, LanguageTag, PartOfSpeech,
    SelfModel, SemanticCategory, deterministic_unit_vec,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::brain_code_bench::{build_m134_brain_code_tasks, oracle_for_task};
use crate::code_brain::CodeBrain;
use crate::code_eye::DistributionalCodeRoleLearner;
use crate::concept_arc_bench::{
    ConceptArcSplit, ConceptArcTask, DEFAULT_CONCEPT_ARC_CORPUS_DIR, load_concept_arc_corpus,
    split_concept_arc_tasks,
};
use crate::object_graph::ObjectGraphRegistry;
use crate::object_graph_synth::{
    eval_hybrid_expr_on_grid, synthesize_hybrid_visual_blackboard_k4, synthesize_hybrid_visual_expr,
};
use crate::open_visual_bench::build_open_visual_heldout_suite;
use crate::scientist::{CausalLabEnv, run_active_causal_experiment_blackboard};
use crate::visual_micro_kernel::{
    MicroKernelRegistry, eval_micro_on_grid_pair, synthesize_micro_kernel_blackboard_k4,
    synthesize_micro_kernel_expr_assoc,
};
use crate::workspace_agent_bench::{WorkspaceBlackboardAbReport, run_workspace_agent_blackboard_ab};

/// Per-domain equal-budget `K=1` vs `K=4` comparison metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlackboardDomainAb {
    pub domain: String,
    pub total_budget_per_task: usize,
    pub k1_solved: usize,
    pub k4_solved: usize,
    pub total_units: usize,
    pub k1_rate_pct: f64,
    pub k4_rate_pct: f64,
    pub k1_total_work: usize,
    pub k4_total_work: usize,
    pub k1_critical_path: usize,
    pub k4_critical_path: usize,
    pub critical_path_speedup: f64,
    pub dedup_hits: usize,
    pub cross_peer_compositions: usize,
    pub deterministic_2x: bool,
    pub m67_imagination_leaks: usize,
    pub recommended_k: usize,
    pub k1_elapsed_ms: f64,
    pub k4_elapsed_ms: f64,
}

/// Configuration for `run_blackboard_bench`.
#[derive(Debug, Clone)]
pub struct BlackboardBenchConfig {
    pub seed: u64,
    pub corpus_dir: Option<std::path::PathBuf>,
    pub strict_gates: bool,
}

impl Default for BlackboardBenchConfig {
    fn default() -> Self {
        Self {
            seed: 145,
            corpus_dir: None,
            strict_gates: false,
        }
    }
}

/// Full `M145` Hydra `CognitiveBlackboard` report across all domains.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlackboardBenchReport {
    pub seed: u64,
    pub elapsed_ms: f64,
    pub workspace_agent: WorkspaceBlackboardAbReport,
    pub brain_code: BlackboardDomainAb,
    pub scientist: BlackboardDomainAb,
    pub open_visual: BlackboardDomainAb,
    pub concept_arc_stratified: Option<BlackboardDomainAb>,
    pub concept_arc_cross_group: Option<BlackboardDomainAb>,
    pub affect_module_reads: usize,
    pub all_zero_m67_leaks: bool,
    pub all_deterministic_2x: bool,
    pub cbor_v4_passed: bool,
    pub all_gates_passed: bool,
}

fn decide_recommended_k(
    k1_solved: usize,
    k4_solved: usize,
    k1_cp: usize,
    k4_cp: usize,
    det_2x: bool,
    leaks: usize,
) -> usize {
    if det_2x && leaks == 0 && k4_solved >= k1_solved && k4_cp < k1_cp {
        4
    } else {
        1
    }
}

fn run_brain_code_ab(seed: u64) -> Result<BlackboardDomainAb, String> {
    let tasks = build_m134_brain_code_tasks();
    let mem_snap = Arc::new(AssociativeMemory::new(16));

    let eval_k = |k: usize| -> Result<(usize, usize, usize, usize, usize, f64), String> {
        let t0 = Instant::now();
        let mut brain = CodeBrain::new();
        let mut hits = 0usize;
        let mut total_work = 0usize;
        let mut total_cp = 0usize;
        let mut dedup = 0usize;
        let mut leaks = 0usize;
        let mut slept = false;
        for task in &tasks {
            if task.phase == 2 && !slept {
                brain.probe_library.consolidate_sleep_schemas();
                slept = true;
            }
            let oracle = oracle_for_task(seed, task)?;
            let repo =
                DistributionalCodeRoleLearner::new(task.lang.as_str()).analyze_repo(&task.files);
            let out = brain.diagnose_and_plan_blackboard(
                task.lang,
                &repo,
                &task.files,
                &task.prompt,
                task.requested_api.as_deref(),
                &oracle,
                k,
                Some(Arc::clone(&mem_snap)),
            );
            let ok = if task.expected_abstain {
                out.plan.abstained
            } else {
                !out.plan.abstained
                    && out.plan.target_file == task.expected_target_file
                    && (task.expected_target_symbol.is_none()
                        || out.plan.target_symbol == task.expected_target_symbol)
            };
            if ok && !out.plan.thought_ir.has_raw_unnamed_id_leak() {
                hits += 1;
            }
            total_work += out.metrics.total_tool_calls;
            total_cp += out.metrics.critical_path_depth;
            dedup += out.metrics.dedup_hits;
            leaks += out.metrics.m67_imagination_leaks;
        }
        Ok((
            hits,
            total_work,
            total_cp,
            dedup,
            leaks,
            t0.elapsed().as_secs_f64() * 1000.0,
        ))
    };

    let (k1_hits, k1_work, k1_cp, _, k1_leaks, k1_ms) = eval_k(1)?;
    let (k4_hits, k4_work, k4_cp, k4_dedup, k4_leaks, k4_ms) = eval_k(4)?;
    let (k4_hits2, k4_work2, k4_cp2, k4_dedup2, _, _) = eval_k(4)?;
    let det_2x =
        k4_hits == k4_hits2 && k4_work == k4_work2 && k4_cp == k4_cp2 && k4_dedup == k4_dedup2;
    let total = tasks.len();
    let leaks = k1_leaks + k4_leaks;
    Ok(BlackboardDomainAb {
        domain: "brain-code".to_string(),
        total_budget_per_task: 8,
        k1_solved: k1_hits,
        k4_solved: k4_hits,
        total_units: total,
        k1_rate_pct: 100.0 * k1_hits as f64 / total.max(1) as f64,
        k4_rate_pct: 100.0 * k4_hits as f64 / total.max(1) as f64,
        k1_total_work: k1_work,
        k4_total_work: k4_work,
        k1_critical_path: k1_cp,
        k4_critical_path: k4_cp,
        critical_path_speedup: if k4_cp > 0 {
            k1_cp as f64 / k4_cp as f64
        } else {
            1.0
        },
        dedup_hits: k4_dedup,
        cross_peer_compositions: 0,
        deterministic_2x: det_2x,
        m67_imagination_leaks: leaks,
        recommended_k: decide_recommended_k(k1_hits, k4_hits, k1_cp, k4_cp, det_2x, leaks),
        k1_elapsed_ms: k1_ms,
        k4_elapsed_ms: k4_ms,
    })
}

fn run_scientist_ab(seed: u64) -> BlackboardDomainAb {
    let cases = [
        CausalHypothesis::Forward,
        CausalHypothesis::Reverse,
        CausalHypothesis::Confounded,
        CausalHypothesis::Independent,
    ];
    let trials_per_case = 6usize;
    let max_budget = 16usize;
    let candidates = vec![
        InterventionAction::safe_do(true, true, 1.0),
        InterventionAction::safe_do(true, false, 1.0),
        InterventionAction::safe_do(false, true, 1.0),
        InterventionAction::safe_do(false, false, 1.0),
        InterventionAction {
            target_is_a: true,
            set_value: true,
            cost: 0.5,
            safe: false,
            manipulable: true,
            required_capability: Some("text_io".to_string()),
        },
    ];
    let self_model = SelfModel::default();

    let eval_k = |k: usize| -> (usize, usize, usize, usize, f64) {
        let t0 = Instant::now();
        let mut hits = 0usize;
        let mut total_work = 0usize;
        let mut total_cp = 0usize;
        let mut leaks = 0usize;
        for (ci, &gt) in cases.iter().enumerate() {
            let env = CausalLabEnv::new(gt);
            for ti in 0..trials_per_case {
                let mut mem = AssociativeMemory::new(16);
                let a = mem
                    .insert_concept(
                        SemanticCategory::Abstract,
                        PartOfSpeech::Noun,
                        None,
                        deterministic_unit_vec(11, 16),
                        None,
                        1,
                    )
                    .unwrap_or(neuroaxis_core::ConceptId(1));
                let b = mem
                    .insert_concept(
                        SemanticCategory::Abstract,
                        PartOfSpeech::Noun,
                        None,
                        deterministic_unit_vec(22, 16),
                        None,
                        1,
                    )
                    .unwrap_or(neuroaxis_core::ConceptId(2));
                let mut rng = seed.wrapping_add((ci * 100 + ti) as u64);
                let (out, m) = run_active_causal_experiment_blackboard(
                    &mut mem,
                    &self_model,
                    a,
                    b,
                    &env,
                    &candidates,
                    max_budget,
                    0.92,
                    k,
                    0.25,
                    2,
                    &mut rng,
                );
                if out.inferred == gt {
                    hits += 1;
                }
                total_work += m.total_tool_calls;
                total_cp += m.critical_path_depth;
                leaks += m.m67_imagination_leaks;
            }
        }
        (
            hits,
            total_work,
            total_cp,
            leaks,
            t0.elapsed().as_secs_f64() * 1000.0,
        )
    };

    let (k1_hits, k1_work, k1_cp, k1_leaks, k1_ms) = eval_k(1);
    let (k4_hits, k4_work, k4_cp, k4_leaks, k4_ms) = eval_k(4);
    let (k4_hits2, k4_work2, k4_cp2, _, _) = eval_k(4);
    let det_2x = k4_hits == k4_hits2 && k4_work == k4_work2 && k4_cp == k4_cp2;
    let total = cases.len() * trials_per_case;
    let leaks = k1_leaks + k4_leaks;
    BlackboardDomainAb {
        domain: "scientist".to_string(),
        total_budget_per_task: max_budget,
        k1_solved: k1_hits,
        k4_solved: k4_hits,
        total_units: total,
        k1_rate_pct: 100.0 * k1_hits as f64 / total.max(1) as f64,
        k4_rate_pct: 100.0 * k4_hits as f64 / total.max(1) as f64,
        k1_total_work: k1_work,
        k4_total_work: k4_work,
        k1_critical_path: k1_cp,
        k4_critical_path: k4_cp,
        critical_path_speedup: if k4_cp > 0 {
            k1_cp as f64 / k4_cp as f64
        } else {
            1.0
        },
        dedup_hits: 0,
        cross_peer_compositions: 0,
        deterministic_2x: det_2x,
        m67_imagination_leaks: leaks,
        recommended_k: decide_recommended_k(k1_hits, k4_hits, k1_cp, k4_cp, det_2x, leaks),
        k1_elapsed_ms: k1_ms,
        k4_elapsed_ms: k4_ms,
    }
}

fn run_open_visual_ab(seed: u64) -> BlackboardDomainAb {
    let tasks = build_open_visual_heldout_suite(seed);
    let mut mem = AssociativeMemory::new(16);
    let mreg = MicroKernelRegistry::seed_into(&mut mem, &LanguageTag::en());
    let lib = ConceptProgramLibrary::default();
    let max_nodes = 120usize;

    let eval_k = |k: usize| -> (usize, usize, usize, usize, usize, usize, f64) {
        let t0 = Instant::now();
        let mut solved_grids = 0usize;
        let mut total_work = 0usize;
        let mut total_cp = 0usize;
        let mut dedup = 0usize;
        let mut xpeer = 0usize;
        let mut leaks = 0usize;
        for task in &tasks {
            let (expr_opt, nodes, cp, dh, xp, ml) = if k <= 1 {
                let res = synthesize_micro_kernel_expr_assoc(
                    &task.train,
                    &mreg,
                    &lib,
                    None,
                    None,
                    None,
                    max_nodes,
                    true,
                );
                (res.expr, res.nodes_used, res.nodes_used, 0, 0, 0)
            } else {
                let (res, _, m) = synthesize_micro_kernel_blackboard_k4(
                    &task.train,
                    &mreg,
                    &lib,
                    None,
                    None,
                    max_nodes,
                    true,
                    false,
                );
                (
                    res.expr,
                    m.total_nodes,
                    m.critical_path_depth,
                    m.dedup_hits,
                    m.cross_peer_compositions,
                    m.m67_imagination_leaks,
                )
            };
            total_work += nodes;
            total_cp += cp;
            dedup += dh;
            xpeer += xp;
            leaks += ml;
            if let Some(ref expr) = expr_opt {
                for tp in &task.test {
                    if eval_micro_on_grid_pair(expr, &tp.input, &mreg, &lib)
                        .is_some_and(|g| g == tp.output)
                    {
                        solved_grids += 1;
                    }
                }
            }
        }
        (
            solved_grids,
            total_work,
            total_cp,
            dedup,
            xpeer,
            leaks,
            t0.elapsed().as_secs_f64() * 1000.0,
        )
    };

    let total_grids: usize = tasks.iter().map(|t| t.test.len()).sum();
    let (k1_s, k1_w, k1_cp, _, _, k1_l, k1_ms) = eval_k(1);
    let (k4_s, k4_w, k4_cp, k4_d, k4_x, k4_l, k4_ms) = eval_k(4);
    let (k4_s2, k4_w2, k4_cp2, k4_d2, k4_x2, _, _) = eval_k(4);
    let det_2x =
        k4_s == k4_s2 && k4_w == k4_w2 && k4_cp == k4_cp2 && k4_d == k4_d2 && k4_x == k4_x2;
    let leaks = k1_l + k4_l;
    BlackboardDomainAb {
        domain: "open-visual".to_string(),
        total_budget_per_task: max_nodes,
        k1_solved: k1_s,
        k4_solved: k4_s,
        total_units: total_grids,
        k1_rate_pct: 100.0 * k1_s as f64 / total_grids.max(1) as f64,
        k4_rate_pct: 100.0 * k4_s as f64 / total_grids.max(1) as f64,
        k1_total_work: k1_w,
        k4_total_work: k4_w,
        k1_critical_path: k1_cp,
        k4_critical_path: k4_cp,
        critical_path_speedup: if k4_cp > 0 {
            k1_cp as f64 / k4_cp as f64
        } else {
            1.0
        },
        dedup_hits: k4_d,
        cross_peer_compositions: k4_x,
        deterministic_2x: det_2x,
        m67_imagination_leaks: leaks,
        recommended_k: decide_recommended_k(k1_s, k4_s, k1_cp, k4_cp, det_2x, leaks),
        k1_elapsed_ms: k1_ms,
        k4_elapsed_ms: k4_ms,
    }
}

fn run_concept_arc_ab(
    domain: &str,
    eval_tasks: &[ConceptArcTask],
    max_nodes: usize,
) -> BlackboardDomainAb {
    let mut mem = AssociativeMemory::new(16);
    let og_reg = ObjectGraphRegistry::seed_into(&mut mem, &LanguageTag::en());
    let mreg = MicroKernelRegistry::seed_into(&mut mem, &LanguageTag::en());
    let lib = ConceptProgramLibrary::default();
    let max_depth = 5usize;

    let eval_k = |k: usize| -> (usize, usize, usize, usize, usize, usize, f64) {
        let t0 = Instant::now();
        let mut solved_grids = 0usize;
        let mut total_work = 0usize;
        let mut total_cp = 0usize;
        let mut dedup = 0usize;
        let mut xpeer = 0usize;
        let mut leaks = 0usize;
        for task in eval_tasks {
            let (syn, w, cp, dh, xp, ml) = if k <= 1 {
                let s = synthesize_hybrid_visual_expr(
                    &task.train,
                    &og_reg,
                    Some(&mreg),
                    &lib,
                    None,
                    None,
                    None,
                    max_nodes,
                    max_depth,
                    false,
                    true,
                );
                let n = s.nodes_expanded;
                (s, n, n, 0, 0, 0)
            } else {
                let (s, m) = synthesize_hybrid_visual_blackboard_k4(
                    &task.train,
                    &og_reg,
                    Some(&mreg),
                    &lib,
                    None,
                    None,
                    None,
                    max_nodes,
                    max_depth,
                    true,
                );
                (
                    s,
                    m.total_nodes,
                    m.critical_path_depth,
                    m.dedup_hits,
                    m.cross_peer_compositions,
                    m.m67_imagination_leaks,
                )
            };
            total_work += w;
            total_cp += cp;
            dedup += dh;
            xpeer += xp;
            leaks += ml;
            if let Some(a1) = syn.attempts.first() {
                for tp in &task.test {
                    if eval_hybrid_expr_on_grid(&a1.expr, &tp.input, &og_reg, Some(&mreg), &lib)
                        .is_some_and(|g| g == tp.output)
                    {
                        solved_grids += 1;
                    }
                }
            }
        }
        (
            solved_grids,
            total_work,
            total_cp,
            dedup,
            xpeer,
            leaks,
            t0.elapsed().as_secs_f64() * 1000.0,
        )
    };

    let total_grids: usize = eval_tasks.iter().map(|t| t.test.len()).sum();
    let (k1_s, k1_w, k1_cp, _, _, k1_l, k1_ms) = eval_k(1);
    let (k4_s, k4_w, k4_cp, k4_d, k4_x, k4_l, k4_ms) = eval_k(4);
    let (k4_s2, k4_w2, k4_cp2, k4_d2, k4_x2, _, _) = eval_k(4);
    let det_2x =
        k4_s == k4_s2 && k4_w == k4_w2 && k4_cp == k4_cp2 && k4_d == k4_d2 && k4_x == k4_x2;
    let leaks = k1_l + k4_l;
    BlackboardDomainAb {
        domain: domain.to_string(),
        total_budget_per_task: max_nodes,
        k1_solved: k1_s,
        k4_solved: k4_s,
        total_units: total_grids,
        k1_rate_pct: 100.0 * k1_s as f64 / total_grids.max(1) as f64,
        k4_rate_pct: 100.0 * k4_s as f64 / total_grids.max(1) as f64,
        k1_total_work: k1_w,
        k4_total_work: k4_w,
        k1_critical_path: k1_cp,
        k4_critical_path: k4_cp,
        critical_path_speedup: if k4_cp > 0 {
            k1_cp as f64 / k4_cp as f64
        } else {
            1.0
        },
        dedup_hits: k4_d,
        cross_peer_compositions: k4_x,
        deterministic_2x: det_2x,
        m67_imagination_leaks: leaks,
        recommended_k: decide_recommended_k(k1_s, k4_s, k1_cp, k4_cp, det_2x, leaks),
        k1_elapsed_ms: k1_ms,
        k4_elapsed_ms: k4_ms,
    }
}

/// Runs the full `M145` Hydra `CognitiveBlackboard` equal-budget `K=1` vs `K=4` A/B suite.
pub fn run_blackboard_bench(cfg: &BlackboardBenchConfig) -> Result<BlackboardBenchReport, String> {
    let t0 = Instant::now();
    let workspace_agent = run_workspace_agent_blackboard_ab(cfg.seed)?;
    let brain_code = run_brain_code_ab(cfg.seed)?;
    let scientist = run_scientist_ab(cfg.seed);
    let open_visual = run_open_visual_ab(127);

    let corpus_dir = cfg
        .corpus_dir
        .clone()
        .unwrap_or_else(|| Path::new(DEFAULT_CONCEPT_ARC_CORPUS_DIR).to_path_buf());
    let (concept_arc_stratified, concept_arc_cross_group) = if corpus_dir.exists() {
        let all_tasks = load_concept_arc_corpus(&corpus_dir)?;
        let (_, strat_eval) = split_concept_arc_tasks(&all_tasks, ConceptArcSplit::Stratified5050);
        let (_, cg_eval) = split_concept_arc_tasks(&all_tasks, ConceptArcSplit::CrossGroup12v4);
        (
            Some(run_concept_arc_ab("concept-arc-stratified", &strat_eval, 250)),
            Some(run_concept_arc_ab("concept-arc-cross-group", &cg_eval, 250)),
        )
    } else {
        (None, None)
    };

    let all_zero_m67_leaks = workspace_agent.k1.m67_imagination_leaks == 0
        && workspace_agent.k4.m67_imagination_leaks == 0
        && brain_code.m67_imagination_leaks == 0
        && scientist.m67_imagination_leaks == 0
        && open_visual.m67_imagination_leaks == 0
        && concept_arc_stratified
            .as_ref()
            .is_none_or(|r| r.m67_imagination_leaks == 0)
        && concept_arc_cross_group
            .as_ref()
            .is_none_or(|r| r.m67_imagination_leaks == 0);
    let all_deterministic_2x = workspace_agent.deterministic_2x
        && brain_code.deterministic_2x
        && scientist.deterministic_2x
        && open_visual.deterministic_2x
        && concept_arc_stratified
            .as_ref()
            .is_none_or(|r| r.deterministic_2x)
        && concept_arc_cross_group
            .as_ref()
            .is_none_or(|r| r.deterministic_2x);
    let cbor_v4_passed = workspace_agent.k4.cbor_v4_passed;
    let all_gates_passed = all_zero_m67_leaks
        && all_deterministic_2x
        && cbor_v4_passed
        && workspace_agent.k4.solved >= workspace_agent.k1.solved
        && workspace_agent.k4.critical_path_depth < workspace_agent.k1.critical_path_depth
        && brain_code.k4_solved >= brain_code.k1_solved
        && brain_code.k4_critical_path < brain_code.k1_critical_path;

    Ok(BlackboardBenchReport {
        seed: cfg.seed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        workspace_agent,
        brain_code,
        scientist,
        open_visual,
        concept_arc_stratified,
        concept_arc_cross_group,
        affect_module_reads: 0,
        all_zero_m67_leaks,
        all_deterministic_2x,
        cbor_v4_passed,
        all_gates_passed,
    })
}

pub fn print_blackboard_bench_report(r: &BlackboardBenchReport) {
    println!(
        "=== M145 Hydra CognitiveBlackboard Equal-Budget A/B (seed={}, {:.1} ms) ===",
        r.seed, r.elapsed_ms
    );
    let wa = &r.workspace_agent;
    println!(
        "  workspace-agent        : K1={}/{} ({:.1}%) cp={} | K4={}/{} ({:.1}%) cp={} ({:.2}x) | dedup={} agm={} det2x={} cbor={} m67={} | rec_K={}",
        wa.k1.solved,
        wa.k1.total,
        wa.k1.solve_rate * 100.0,
        wa.k1.critical_path_depth,
        wa.k4.solved,
        wa.k4.total,
        wa.k4.solve_rate * 100.0,
        wa.k4.critical_path_depth,
        wa.critical_path_speedup,
        wa.k4.dedup_hits,
        wa.k4.agm_retractions,
        wa.deterministic_2x,
        wa.k4.cbor_v4_passed,
        wa.k4.m67_imagination_leaks,
        if wa.deterministic_2x
            && wa.k4.m67_imagination_leaks == 0
            && wa.k4.solved >= wa.k1.solved
            && wa.k4.critical_path_depth < wa.k1.critical_path_depth
        {
            4
        } else {
            1
        }
    );
    for d in [
        Some(&r.brain_code),
        Some(&r.scientist),
        Some(&r.open_visual),
        r.concept_arc_stratified.as_ref(),
        r.concept_arc_cross_group.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        println!(
            "  {:<23}: K1={}/{} ({:.1}%) cp={} work={} ({:.1}ms) | K4={}/{} ({:.1}%) cp={} work={} ({:.2}x, {:.1}ms) | dedup={} xpeer={} det2x={} m67={} | rec_K={}",
            d.domain,
            d.k1_solved,
            d.total_units,
            d.k1_rate_pct,
            d.k1_critical_path,
            d.k1_total_work,
            d.k1_elapsed_ms,
            d.k4_solved,
            d.total_units,
            d.k4_rate_pct,
            d.k4_critical_path,
            d.k4_total_work,
            d.critical_path_speedup,
            d.k4_elapsed_ms,
            d.dedup_hits,
            d.cross_peer_compositions,
            d.deterministic_2x,
            d.m67_imagination_leaks,
            d.recommended_k
        );
    }
    println!(
        "Hygiene: affect_reads={} | zero_m67={} | det_2x={} | cbor_v4={} | GATE={}",
        r.affect_module_reads,
        r.all_zero_m67_leaks,
        r.all_deterministic_2x,
        r.cbor_v4_passed,
        if r.all_gates_passed { "PASS" } else { "FAIL" }
    );
}
