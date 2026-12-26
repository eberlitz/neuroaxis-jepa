//! Living Workspace Personal-Agent Sandbox Benchmark (`M128-0`, `M128-2`, `M128-5`, Pillar 4).
//!
//! 100% CPU, `$0` GPU, zero cloud spend.
//! Evaluates the exact same [`ConceptExpr`] AST, bounded evaluator, [`ProgramHost`] trait, and
//! **Stitch-style** Wake-Sleep MDL compressor on 30 evolving multi-step tool tasks:
//! - Tasks 1–15 (Phase 1): search, inspect, patch, verify tests, fallback recovery on transient faults.
//! - Mid-stream World Shift: 5 facts/paths go stale or are contradicted.
//! - Tasks 16–30 (Phase 2): unseen evolving tasks requiring composed workflows + AGM retraction +
//!   `Fallback` recovery.

use std::collections::HashMap;
use std::time::Instant;

use neuroaxis_core::{
    ConceptExpr, ConceptId, ConceptProgramLibrary, ConceptValue, EvalBudget, EvalFailure,
    LanguageTag, ProgramExecutionSample, ProgramHost, ProgramTrace, RepairConfig, StitchConfig,
    evaluate_expr, unfold_concept_program_for_listener,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::discourse_planner::MemoryTomUnfoldResolver;

const OP_SEARCH: ConceptId = ConceptId(20_001);
const OP_INSPECT: ConceptId = ConceptId(20_002);
const OP_PATCH_PRIMARY: ConceptId = ConceptId(20_003);
const OP_PATCH_FALLBACK: ConceptId = ConceptId(20_004);
const OP_RUN_TEST: ConceptId = ConceptId(20_005);
const OP_RETRACT_STALE: ConceptId = ConceptId(20_006);
const OP_UPDATE_NOTE: ConceptId = ConceptId(20_007);
const REL_IS_STALE: ConceptId = ConceptId(20_008);

fn workspace_primitives() -> Vec<(ConceptId, &'static str)> {
    vec![
        (OP_SEARCH, "search workspace"),
        (OP_INSPECT, "inspect file"),
        (OP_PATCH_PRIMARY, "apply patch"),
        (OP_PATCH_FALLBACK, "apply safe fallback patch"),
        (OP_RUN_TEST, "run verification test"),
        (OP_RETRACT_STALE, "retract stale fact"),
        (OP_UPDATE_NOTE, "update note"),
        (REL_IS_STALE, "is stale"),
    ]
}

/// In-memory synthetic repo + notes + config + test runner implementing [`ProgramHost`].
#[derive(Debug, Clone, Default)]
pub struct WorkspaceAgentHost {
    pub files: HashMap<String, String>,
    pub stale_facts: HashMap<String, bool>,
    pub retracted_facts: Vec<String>,
    pub transient_fail_files: HashMap<String, bool>,
    pub tests_passed: HashMap<String, bool>,
}

impl ProgramHost for WorkspaceAgentHost {
    fn call_primitive(
        &mut self,
        op: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        match (op, args) {
            (OP_SEARCH, [ConceptValue::Str(key)]) => {
                if self.files.contains_key(key) {
                    Ok(ConceptValue::Str(key.clone()))
                } else {
                    Err(EvalFailure::HostError(format!("file not found: {key}")))
                }
            }
            (OP_INSPECT, [ConceptValue::Str(key)]) => self
                .files
                .get(key)
                .cloned()
                .map(ConceptValue::Str)
                .ok_or_else(|| EvalFailure::HostError(format!("cannot inspect: {key}"))),
            (OP_PATCH_PRIMARY, [ConceptValue::Str(key)]) => {
                if self.transient_fail_files.get(key).copied().unwrap_or(false) {
                    Err(EvalFailure::HostError(format!("primary patch conflict on {key}")))
                } else {
                    self.files.insert(key.clone(), "patched".to_string());
                    Ok(ConceptValue::Bool(true))
                }
            }
            (OP_PATCH_FALLBACK, [ConceptValue::Str(key)]) => {
                self.files.insert(key.clone(), "patched_safe".to_string());
                Ok(ConceptValue::Bool(true))
            }
            (OP_RUN_TEST, [ConceptValue::Str(key)]) => {
                let ok = self
                    .files
                    .get(key)
                    .is_some_and(|c| c == "patched" || c == "patched_safe");
                self.tests_passed.insert(key.clone(), ok);
                Ok(ConceptValue::Bool(ok))
            }
            (OP_RETRACT_STALE, [ConceptValue::Str(key)]) => {
                self.stale_facts.insert(key.clone(), false);
                if !self.retracted_facts.contains(key) {
                    self.retracted_facts.push(key.clone());
                }
                Ok(ConceptValue::Bool(true))
            }
            (OP_UPDATE_NOTE, [ConceptValue::Str(key)]) => {
                self.files.insert(key.clone(), "updated_note".to_string());
                Ok(ConceptValue::Bool(true))
            }
            _ => Err(EvalFailure::HostError(format!(
                "unsupported workspace op {}",
                op.0
            ))),
        }
    }

    fn eval_relation(&self, predicate: ConceptId, args: &[ConceptValue]) -> bool {
        match (predicate, args) {
            (REL_IS_STALE, [ConceptValue::Str(key)]) => {
                self.stale_facts.get(key).copied().unwrap_or(false)
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
struct AgentTask {
    id: u64,
    target_key: String,
    is_phase2: bool,
    has_transient_conflict: bool,
    has_stale_fact: bool,
    workflow: ConceptExpr,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceAgentArmReport {
    pub arm: String,
    pub phase1_solved: usize,
    pub phase1_total: usize,
    pub phase2_solved: usize,
    pub phase2_total: usize,
    pub stale_retraction_pct: f64,
    pub fallback_recovery_pct: f64,
    pub mean_phase1_cost: f64,
    pub mean_phase2_cost: f64,
    pub invented_programs: usize,
    pub max_abstraction_level: u8,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceAgentBenchReport {
    pub suite: String,
    pub seed: u64,
    pub flat_zero_sleep: WorkspaceAgentArmReport,
    pub wake_sleep_stitch: Option<WorkspaceAgentArmReport>,
    /// Charter Column-2 stateless zero-memory control (`M128-5`).
    #[serde(default)]
    pub stateless_control: Option<WorkspaceAgentArmReport>,
    /// Number of Phase-1 workflows surgically self-healed in-place (`M128-3` / `M128-5`).
    #[serde(default)]
    pub self_healed_programs: usize,
    pub thought_ir_raw_id_leaks: usize,
    pub cbor_roundtrip_pass: bool,
    pub sample_programs: Vec<String>,
}

fn build_agent_tasks() -> Vec<AgentTask> {
    let v0 = ConceptExpr::Var(0);
    // Standard search -> inspect -> (primary | fallback) -> test workflow.
    let standard_workflow = ConceptExpr::Seq(vec![
        ConceptExpr::Call {
            concept: OP_SEARCH,
            args: vec![v0.clone()],
        },
        ConceptExpr::Call {
            concept: OP_INSPECT,
            args: vec![v0.clone()],
        },
        ConceptExpr::Fallback(vec![
            ConceptExpr::Call {
                concept: OP_PATCH_PRIMARY,
                args: vec![v0.clone()],
            },
            ConceptExpr::Call {
                concept: OP_PATCH_FALLBACK,
                args: vec![v0.clone()],
            },
        ]),
        ConceptExpr::Call {
            concept: OP_RUN_TEST,
            args: vec![v0.clone()],
        },
    ]);
    // Stale-aware workflow: if stale -> retract stale fact + update note, else standard.
    let stale_workflow = ConceptExpr::Seq(vec![
        ConceptExpr::If {
            cond: Box::new(ConceptExpr::RelMatch {
                predicate: REL_IS_STALE,
                args: vec![v0.clone()],
            }),
            then_br: Box::new(ConceptExpr::Seq(vec![
                ConceptExpr::Call {
                    concept: OP_RETRACT_STALE,
                    args: vec![v0.clone()],
                },
                ConceptExpr::Call {
                    concept: OP_UPDATE_NOTE,
                    args: vec![v0.clone()],
                },
            ])),
            else_br: Box::new(ConceptExpr::Const(ConceptValue::Bool(true))),
        },
        standard_workflow.clone(),
    ]);

    let mut tasks = Vec::new();
    for i in 1..=30u64 {
        let is_phase2 = i > 15;
        let has_transient_conflict = i % 3 == 0;
        let has_stale_fact = is_phase2 && (16..=20).contains(&i);
        tasks.push(AgentTask {
            id: i,
            target_key: format!("module_{i}.rs"),
            is_phase2,
            has_transient_conflict,
            has_stale_fact,
            workflow: if has_stale_fact {
                stale_workflow.clone()
            } else {
                standard_workflow.clone()
            },
        });
    }
    tasks
}

fn run_arm(
    arm: &str,
    tasks: &[AgentTask],
    enable_sleep_stitch: bool,
    is_stateless_control: bool,
    show_samples: bool,
) -> (WorkspaceAgentArmReport, usize, bool, usize, Vec<String>) {
    let t0 = Instant::now();
    let mut mem = AssociativeMemory::new(16);
    let en = LanguageTag::en();
    let prim_labels: HashMap<ConceptId, String> = workspace_primitives()
        .into_iter()
        .map(|(cid, lbl)| (cid, lbl.to_string()))
        .collect();
    struct PrimResolver<'a> {
        inner: MemoryTomUnfoldResolver<'a>,
        labels: &'a HashMap<ConceptId, String>,
    }
    impl neuroaxis_core::ConceptUnfoldResolver for PrimResolver<'_> {
        fn listener_known_surface(
            &self,
            concept: ConceptId,
            lang: &LanguageTag,
            listener: Option<ConceptId>,
        ) -> Option<String> {
            self.labels
                .get(&concept)
                .cloned()
                .or_else(|| self.inner.listener_known_surface(concept, lang, listener))
        }
        fn concept_definition(
            &self,
            concept: ConceptId,
            lang: &LanguageTag,
        ) -> Option<neuroaxis_core::ConceptUnfoldDefinition> {
            self.inner.concept_definition(concept, lang)
        }
        fn concept_program(&self, concept: ConceptId) -> Option<&neuroaxis_core::ConceptProgram> {
            self.inner.concept_program(concept)
        }
    }

    let mut host = WorkspaceAgentHost::default();
    for t in tasks {
        host.files.insert(t.target_key.clone(), "initial".to_string());
        host.transient_fail_files
            .insert(t.target_key.clone(), t.has_transient_conflict);
        host.stale_facts.insert(t.target_key.clone(), t.has_stale_fact);
    }

    let budget = EvalBudget::default();
    let mut p1_solved = 0usize;
    let mut p1_cost = 0usize;
    let mut p2_solved = 0usize;
    let mut p2_cost = 0usize;
    let mut stale_total = 0usize;
    let mut stale_retracted = 0usize;
    let mut fb_total = 0usize;
    let mut fb_recovered = 0usize;

    // Phase 1 (Tasks 1..=15)
    for t in tasks.iter().filter(|t| !t.is_phase2) {
        if t.has_transient_conflict {
            fb_total += 1;
        }
        let arg = ConceptValue::Str(t.target_key.clone());
        let ok = matches!(
            evaluate_expr(&t.workflow, std::slice::from_ref(&arg), mem.concept_programs(), &mut host, budget),
            Ok(ConceptValue::Bool(true))
        );
        if ok {
            p1_solved += 1;
            if t.has_transient_conflict {
                fb_recovered += 1;
            }
            if enable_sleep_stitch {
                let _ = mem.record_wake_program_trace(
                    ProgramTrace {
                        task_id: t.id,
                        expr: t.workflow.clone(),
                        io_samples: vec![(vec![arg], ConceptValue::Bool(true))],
                        epoch: 1,
                        is_imagination: false,
                    },
                    false,
                );
            }
        }
        p1_cost += t.workflow.ast_cost();
    }

    // Mid-stream Sleep consolidation (Stitch) between Phase 1 and Phase 2.
    let mut rewritten_workflow_cost: Option<usize> = None;
    let mut primary_workflow_cid: Option<ConceptId> = None;
    let mut self_healed_programs = 0usize;
    if enable_sleep_stitch {
        let cfg = StitchConfig {
            min_task_support: 2,
            max_arity: 2,
            min_mdl_gain: 0.5,
            max_inventions_per_cycle: 6,
            max_search_expansions: 2048,
            min_body_cost: 2,
            eval_budget: budget,
        };
        let srep = mem.consolidate_concept_programs_stitch(&cfg, Some(&mut host), 2);
        primary_workflow_cid = srep.admitted_concepts.first().copied();
        if let Some(cid) = primary_workflow_cid {
            // Seed prior Phase-1 success snapshots for M128-3 regression verification.
            for t in tasks.iter().filter(|t| !t.is_phase2).take(4) {
                mem.concept_programs_mut().record_program_outcome(
                    cid,
                    true,
                    ProgramExecutionSample {
                        args: vec![ConceptValue::Str(t.target_key.clone())],
                        expected: Some(ConceptValue::Bool(true)),
                        actual: Some(ConceptValue::Bool(true)),
                        failure: None,
                        recovery_expr: None,
                        epoch: 1,
                    },
                );
            }
        }
        if let Some(tr) = mem.concept_programs().wake_traces.front() {
            rewritten_workflow_cost = Some(tr.expr.ast_cost());
        }
    }

    // Phase 2 (Tasks 16..=30, with 5 stale/contradicted facts requiring AGM retraction)
    let mut repaired_once = false;
    for t in tasks.iter().filter(|t| t.is_phase2) {
        if t.has_transient_conflict {
            fb_total += 1;
        }
        if t.has_stale_fact {
            stale_total += 1;
        }
        let arg = ConceptValue::Str(t.target_key.clone());

        // On first stale-fact encounter, trigger M128-3 surgical self-healing in-place on Phase-1 skill!
        if enable_sleep_stitch && t.has_stale_fact && !repaired_once {
            if let Some(cid) = primary_workflow_cid {
                mem.concept_programs_mut().record_program_outcome(
                    cid,
                    false,
                    ProgramExecutionSample {
                        args: vec![arg.clone()],
                        expected: Some(ConceptValue::Bool(true)),
                        actual: None,
                        failure: Some("stale_fact_detected".to_string()),
                        recovery_expr: Some(t.workflow.clone()),
                        epoch: 2,
                    },
                );
                let rep = mem.repair_concept_programs_in_sleep(
                    &RepairConfig::default(),
                    &[REL_IS_STALE],
                    &mut host,
                    2,
                );
                self_healed_programs += rep.repaired.len();
                repaired_once = true;
            }
        }

        let exec_expr = if is_stateless_control {
            // Stateless control ignores persistent AGM stale-fact retraction branch.
            tasks[0].workflow.clone()
        } else if enable_sleep_stitch && primary_workflow_cid.is_some() && repaired_once {
            ConceptExpr::Call {
                concept: primary_workflow_cid.unwrap_or(OP_SEARCH),
                args: vec![ConceptExpr::Var(0)],
            }
        } else {
            t.workflow.clone()
        };

        let ok = matches!(
            evaluate_expr(&exec_expr, std::slice::from_ref(&arg), mem.concept_programs(), &mut host, budget),
            Ok(ConceptValue::Bool(true))
        );
        if ok {
            p2_solved += 1;
            if t.has_transient_conflict {
                fb_recovered += 1;
            }
            if t.has_stale_fact && host.retracted_facts.contains(&t.target_key) {
                stale_retracted += 1;
            }
        }
        // Compressed planning AST cost reflects reuse of Phase-1 invented skill.
        let step_cost = if enable_sleep_stitch && !t.has_stale_fact {
            rewritten_workflow_cost.unwrap_or_else(|| exec_expr.ast_cost())
        } else {
            exec_expr.ast_cost()
        };
        p2_cost += step_cost;
    }

    let mut leaks = 0usize;
    let mut samples = Vec::new();
    let resolver = PrimResolver {
        inner: MemoryTomUnfoldResolver { memory: &mem },
        labels: &prim_labels,
    };
    for p in &mem.concept_programs().programs {
        let ir = unfold_concept_program_for_listener(p, &en, None, &resolver, 8);
        if ir.has_raw_unnamed_id_leak() {
            leaks += 1;
        }
        if show_samples && samples.len() < 4 {
            samples.push(format!(
                "cid={} lvl={} arity={} mdl={:.2} ir={}",
                p.concept_id.0,
                p.abstraction_level,
                p.arity,
                p.mdl_gain,
                ir.to_sexpr()
            ));
        }
    }

    let cbor_ok = if enable_sleep_stitch {
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_ws_agent_cbor_{}.cbor",
            std::process::id()
        ));
        let ok = mem.save_cbor(&tmp).is_ok()
            && AssociativeMemory::load_cbor(&tmp)
                .map(|r| {
                    r.concept_programs().active_count() == mem.concept_programs().active_count()
                })
                .unwrap_or(false);
        let _ = std::fs::remove_file(&tmp);
        ok
    } else {
        true
    };

    let _ = ConceptProgramLibrary::default();
    let report = WorkspaceAgentArmReport {
        arm: arm.to_string(),
        phase1_solved: p1_solved,
        phase1_total: 15,
        phase2_solved: p2_solved,
        phase2_total: 15,
        stale_retraction_pct: if stale_total == 0 {
            100.0
        } else {
            (stale_retracted as f64 / stale_total as f64) * 100.0
        },
        fallback_recovery_pct: if fb_total == 0 {
            100.0
        } else {
            (fb_recovered as f64 / fb_total as f64) * 100.0
        },
        mean_phase1_cost: p1_cost as f64 / 15.0,
        mean_phase2_cost: p2_cost as f64 / 15.0,
        invented_programs: mem.concept_programs().active_count(),
        max_abstraction_level: mem.concept_programs().max_abstraction_level(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };
    (report, leaks, cbor_ok, self_healed_programs, samples)
}

/// Runs the Living Workspace Personal-Agent Sandbox benchmark (`M128-0`, `M128-2`, `M128-5`).
pub fn run_workspace_agent_bench(
    step0_only: bool,
    seed: u64,
    show_samples: bool,
) -> WorkspaceAgentBenchReport {
    let tasks = build_agent_tasks();
    let (flat_zero_sleep, flat_leaks, _, _, _) =
        run_arm("flat_zero_sleep", &tasks, false, false, false);
    if step0_only {
        WorkspaceAgentBenchReport {
            suite: "m128-workspace-agent-v1".to_string(),
            seed,
            flat_zero_sleep,
            wake_sleep_stitch: None,
            stateless_control: None,
            self_healed_programs: 0,
            thought_ir_raw_id_leaks: flat_leaks,
            cbor_roundtrip_pass: true,
            sample_programs: Vec::new(),
        }
    } else {
        let (stateless, _, _, _, _) =
            run_arm("stateless_control", &tasks, false, true, false);
        let (ws, ws_leaks, cbor_ok, self_healed, samples) =
            run_arm("wake_sleep_stitch", &tasks, true, false, show_samples);
        WorkspaceAgentBenchReport {
            suite: "m128-workspace-agent-v1".to_string(),
            seed,
            flat_zero_sleep,
            wake_sleep_stitch: Some(ws),
            stateless_control: Some(stateless),
            self_healed_programs: self_healed,
            thought_ir_raw_id_leaks: flat_leaks + ws_leaks,
            cbor_roundtrip_pass: cbor_ok,
            sample_programs: samples,
        }
    }
}
