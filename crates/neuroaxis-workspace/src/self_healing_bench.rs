//! Adversarial 5-layer self-healing probe for `M128-3` (`ConceptProgram` repair,
//! refuted tombstones, dependency-safe cascade eviction, atomic `SleepRetentionGate` rollback,
//! and `HumanDirect` `ThoughtIR` correction).

use std::time::Instant;

use neuroaxis_core::{
    AbstractionStatus, CmpOp, ConceptExpr, ConceptId, ConceptProgram, ConceptProgramLibrary,
    ConceptType, ConceptValue, EvalBudget, HumanProgramCorrection, LanguageTag, NullProgramHost,
    PartOfSpeech, ProgramExecutionSample, ProgramHost, ProgramTrace, RepairConfig,
    SemanticCategory, SkillUtilityStats, StitchConfig,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::discourse_planner::MemoryTomUnfoldResolver;
use crate::engine::CognitiveEngine;
use crate::model::{WorkspaceConfig, WorkspaceModel};
use burn::prelude::Device;
use neuroaxis_core::{SensoryInput, unfold_concept_program_for_listener};

const OP_HALF_FLOOR: ConceptId = ConceptId(80_001);
const OP_SCALE_POS: ConceptId = ConceptId(80_002);
const OP_HEAD_LEN: ConceptId = ConceptId(80_003);
const OP_FALLBACK_VAL: ConceptId = ConceptId(80_004);
const OP_BROKEN_INV: ConceptId = ConceptId(80_005);
const OP_SAFE_ALT: ConceptId = ConceptId(80_006);
const REL_IS_VALID: ConceptId = ConceptId(80_050);
const REL_IS_ACTIVE: ConceptId = ConceptId(80_051);

struct SelfHealingProbeHost;

impl ProgramHost for SelfHealingProbeHost {
    fn call_primitive(
        &mut self,
        op: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, neuroaxis_core::EvalFailure> {
        match (op, args) {
            (OP_HALF_FLOOR, [ConceptValue::Int(x)]) => {
                if *x == 0 {
                    Err(neuroaxis_core::EvalFailure::HostError("div_by_zero".to_string()))
                } else {
                    Ok(ConceptValue::Int(100 / x))
                }
            }
            (OP_SCALE_POS, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x * 2)),
            (OP_HEAD_LEN, [ConceptValue::List(xs)]) => {
                if xs.is_empty() {
                    Err(neuroaxis_core::EvalFailure::HostError("empty_list".to_string()))
                } else {
                    Ok(ConceptValue::Int(xs.len() as i64))
                }
            }
            (OP_FALLBACK_VAL, [ConceptValue::Int(_)]) => Ok(ConceptValue::Int(0)),
            (OP_SAFE_ALT, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x + 10)),
            (OP_BROKEN_INV, [ConceptValue::Int(_)]) => {
                Err(neuroaxis_core::EvalFailure::HostError("env_shift_broken".to_string()))
            }
            _ => Err(neuroaxis_core::EvalFailure::HostError("unknown_op".to_string())),
        }
    }

    fn eval_relation(&self, predicate: ConceptId, args: &[ConceptValue]) -> bool {
        match (predicate, args) {
            (REL_IS_VALID, [ConceptValue::Int(x)]) => *x > 0,
            (REL_IS_ACTIVE, [ConceptValue::Int(x)]) => *x % 2 == 0,
            _ => false,
        }
    }

    fn is_degenerate_output(&self, value: &ConceptValue) -> bool {
        value.is_empty_constant()
    }
}

/// Report emitted by `neuroaxis-cli bench self-healing` (`M128-3`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelfHealingBenchReport {
    pub suite: String,
    pub seed: u64,
    pub overgen_total: usize,
    pub overgen_repaired: usize,
    pub overgen_repaired_pct: f64,
    pub patched_precondition: usize,
    pub patched_if_branch: usize,
    pub prior_success_retention_pct: f64,
    pub unrepairable_total: usize,
    pub unrepairable_retired_tombstoned: usize,
    pub reinventions_over_10_cycles: usize,
    pub l2_parents_total: usize,
    pub l2_parents_inherited_fix: usize,
    pub l2_parents_fallback_survived: usize,
    pub l2_parents_cascade_retired: usize,
    pub orphaned_broken_parents: usize,
    pub rollback_parity: bool,
    pub human_direct_pass: bool,
    pub thought_ir_raw_id_leaks: usize,
    pub gate_passed: bool,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub samples: Vec<String>,
}

fn mk_prog(
    cid: ConceptId,
    name: &str,
    arity: u8,
    body: ConceptExpr,
    level: u8,
    successes: Vec<ProgramExecutionSample>,
    counterexamples: Vec<ProgramExecutionSample>,
) -> ConceptProgram {
    let uses = (successes.len() + counterexamples.len()) as u32;
    let ok = successes.len() as u32;
    let deps = body.referenced_concepts();
    ConceptProgram {
        concept_id: cid,
        name_hint: name.to_string(),
        arity,
        param_types: vec![ConceptType::Any; arity as usize],
        return_type: ConceptType::Any,
        preconditions: Vec::new(),
        body,
        abstraction_level: level,
        status: AbstractionStatus::Verified,
        mdl_gain: 2.5,
        support: uses as usize,
        stats: SkillUtilityStats {
            uses,
            successes: ok,
            total_steps_saved: (ok as u64) * 2,
            match_attempts: uses as u64,
            last_used_epoch: 1,
        },
        effect_delta_vec: Vec::new(),
        dependencies: deps,
        created_epoch: 1,
        success_snapshots: successes,
        counterexamples,
        procedural_skill: None,
        relational_motif: None,
    }
}

fn ok_int(x: i64, exp: i64) -> ProgramExecutionSample {
    ProgramExecutionSample {
        args: vec![ConceptValue::Int(x)],
        expected: Some(ConceptValue::Int(exp)),
        actual: Some(ConceptValue::Int(exp)),
        failure: None,
        recovery_expr: None,
        epoch: 1,
    }
}

fn cx_int(x: i64, exp: Option<i64>, failure: &str, rec: Option<ConceptExpr>) -> ProgramExecutionSample {
    ProgramExecutionSample {
        args: vec![ConceptValue::Int(x)],
        expected: exp.map(ConceptValue::Int),
        actual: None,
        failure: Some(failure.to_string()),
        recovery_expr: rec,
        epoch: 2,
    }
}

fn ok_list(xs: Vec<i64>, exp: i64) -> ProgramExecutionSample {
    let vals = xs.into_iter().map(ConceptValue::Int).collect();
    ProgramExecutionSample {
        args: vec![ConceptValue::List(vals)],
        expected: Some(ConceptValue::Int(exp)),
        actual: Some(ConceptValue::Int(exp)),
        failure: None,
        recovery_expr: None,
        epoch: 1,
    }
}

fn cx_empty_list(failure: &str) -> ProgramExecutionSample {
    ProgramExecutionSample {
        args: vec![ConceptValue::List(Vec::new())],
        expected: None,
        actual: None,
        failure: Some(failure.to_string()),
        recovery_expr: None,
        epoch: 2,
    }
}

/// Runs the adversarial 5-layer self-healing probe (`M128-3`).
pub fn run_self_healing_bench(seed: u64, show_samples: bool) -> SelfHealingBenchReport {
    let t0 = Instant::now();
    let mut lib = ConceptProgramLibrary::default();
    let mut host = SelfHealingProbeHost;
    let budget = EvalBudget::default();
    let cfg = RepairConfig::default();
    let mut samples = Vec::new();

    // Group 1: 10 over-generalized abstractions (5 precondition guards + 5 If-branch patches).
    let mut overgen_ids = Vec::new();
    for i in 0..5u32 {
        let cid = ConceptId(81_000 + i);
        let prog = match i {
            0 | 1 => mk_prog(
                cid,
                &format!("overgen_pre_pos_{i}"),
                1,
                ConceptExpr::Call {
                    concept: OP_HALF_FLOOR,
                    args: vec![ConceptExpr::Var(0)],
                },
                1,
                vec![ok_int(2, 50), ok_int(4, 25), ok_int(5, 20), ok_int(10, 10)],
                vec![cx_int(0, None, "div_by_zero", None), cx_int(-2, None, "invalid_neg", None)],
            ),
            2 => mk_prog(
                cid,
                "overgen_pre_nonempty_list",
                1,
                ConceptExpr::Call {
                    concept: OP_HEAD_LEN,
                    args: vec![ConceptExpr::Var(0)],
                },
                1,
                vec![
                    ok_list(vec![1], 1),
                    ok_list(vec![1, 2], 2),
                    ok_list(vec![1, 2, 3], 3),
                    ok_list(vec![4, 5, 6, 7], 4),
                ],
                vec![cx_empty_list("empty_list")],
            ),
            _ => mk_prog(
                cid,
                &format!("overgen_pre_rel_{i}"),
                1,
                ConceptExpr::Call {
                    concept: OP_SCALE_POS,
                    args: vec![ConceptExpr::Var(0)],
                },
                1,
                vec![ok_int(2, 4), ok_int(4, 8), ok_int(6, 12), ok_int(8, 16)],
                vec![cx_int(-1, None, "rel_invalid", None), cx_int(-3, None, "rel_invalid", None)],
            ),
        };
        lib.upsert(prog);
        overgen_ids.push(cid);
    }

    for i in 0..5u32 {
        let cid = ConceptId(81_100 + i);
        let rec = ConceptExpr::Call {
            concept: OP_FALLBACK_VAL,
            args: vec![ConceptExpr::Var(0)],
        };
        let prog = mk_prog(
            cid,
            &format!("overgen_if_{i}"),
            1,
            ConceptExpr::Call {
                concept: OP_HALF_FLOOR,
                args: vec![ConceptExpr::Var(0)],
            },
            1,
            vec![ok_int(2, 50), ok_int(4, 25), ok_int(5, 20), ok_int(10, 10)],
            vec![
                cx_int(0, Some(0), "div_by_zero", Some(rec.clone())),
                cx_int(-4, Some(0), "invalid_neg", Some(rec)),
            ],
        );
        lib.upsert(prog);
        overgen_ids.push(cid);
    }

    // Group 2: 5 environment-shift unrepairable regressions (must retire & tombstone).
    let mut unrep_ids = Vec::new();
    let mut unrep_traces = Vec::new();
    for i in 0..5u32 {
        let cid = ConceptId(82_000 + i);
        // Distinct bodies so each has a distinct canonical signature to tombstone.
        let body = if i == 0 {
            ConceptExpr::Call {
                concept: OP_BROKEN_INV,
                args: vec![ConceptExpr::Var(0)],
            }
        } else {
            ConceptExpr::Seq(vec![
                ConceptExpr::Call {
                    concept: OP_BROKEN_INV,
                    args: vec![ConceptExpr::Var(0)],
                },
                ConceptExpr::Const(ConceptValue::Int(i as i64)),
            ])
        };
        unrep_traces.push(ProgramTrace {
            task_id: 900 + i as u64,
            expr: body.clone(),
            io_samples: Vec::new(),
            epoch: 3,
            is_imagination: false,
        });
        let prog = mk_prog(
            cid,
            &format!("unrepairable_{i}"),
            1,
            body,
            1,
            Vec::new(),
            vec![
                cx_int(1, None, "env_shift_broken", None),
                cx_int(2, None, "env_shift_broken", None),
                cx_int(3, None, "env_shift_broken", None),
            ],
        );
        lib.upsert(prog);
        unrep_ids.push(cid);
    }

    // Group 3: 5 L2 parents calling broken L1 children.
    // - 2 parents call repaired L1 children (inherit fix automatically!).
    // - 1 parent guards unrepairable L1 child inside `Fallback` (cascade-demoted to Provisional, survives!).
    // - 2 parents unconditionally call unrepairable L1 children (cascade-retired!).
    let l2_inherit_0 = ConceptId(83_000);
    let l2_inherit_1 = ConceptId(83_001);
    let l2_fallback = ConceptId(83_002);
    let l2_casc_0 = ConceptId(83_003);
    let l2_casc_1 = ConceptId(83_004);
    lib.upsert(mk_prog(
        l2_inherit_0,
        "l2_inherit_if",
        1,
        ConceptExpr::Call {
            concept: ConceptId(81_100),
            args: vec![ConceptExpr::Var(0)],
        },
        2,
        vec![ok_int(2, 50), ok_int(5, 20)],
        Vec::new(),
    ));
    lib.upsert(mk_prog(
        l2_inherit_1,
        "l2_inherit_pre",
        1,
        ConceptExpr::Call {
            concept: ConceptId(81_000),
            args: vec![ConceptExpr::Var(0)],
        },
        2,
        vec![ok_int(2, 50), ok_int(10, 10)],
        Vec::new(),
    ));
    lib.upsert(mk_prog(
        l2_fallback,
        "l2_fallback_guarded",
        1,
        ConceptExpr::Fallback(vec![
            ConceptExpr::Call {
                concept: unrep_ids[0],
                args: vec![ConceptExpr::Var(0)],
            },
            ConceptExpr::Call {
                concept: OP_SAFE_ALT,
                args: vec![ConceptExpr::Var(0)],
            },
        ]),
        2,
        vec![ok_int(5, 15)],
        Vec::new(),
    ));
    lib.upsert(mk_prog(
        l2_casc_0,
        "l2_uncond_broken_0",
        1,
        ConceptExpr::Call {
            concept: unrep_ids[1],
            args: vec![ConceptExpr::Var(0)],
        },
        2,
        Vec::new(),
        Vec::new(),
    ));
    lib.upsert(mk_prog(
        l2_casc_1,
        "l2_uncond_broken_1",
        1,
        ConceptExpr::Call {
            concept: unrep_ids[2],
            args: vec![ConceptExpr::Var(0)],
        },
        2,
        Vec::new(),
        Vec::new(),
    ));

    // Save prior success snapshots of over-generalized programs for retention verification.
    let prior_checks: Vec<(ConceptId, Vec<ProgramExecutionSample>)> = overgen_ids
        .iter()
        .filter_map(|&cid| lib.get(cid).map(|p| (cid, p.success_snapshots.clone())))
        .collect();

    let report = neuroaxis_core::repair_concept_programs_in_sleep(
        &mut lib,
        &cfg,
        &[REL_IS_VALID, REL_IS_ACTIVE],
        &mut host,
        2,
    );

    let overgen_repaired = overgen_ids
        .iter()
        .filter(|&&cid| lib.get(cid).is_some_and(|p| p.status == AbstractionStatus::Patched))
        .count();

    let mut prior_total = 0usize;
    let mut prior_ok = 0usize;
    for (cid, snaps) in &prior_checks {
        for s in snaps {
            prior_total += 1;
            if let Ok(got) = neuroaxis_core::evaluate_program(*cid, &s.args, &lib, &mut host, budget) {
                if s.expected.as_ref() == Some(&got) {
                    prior_ok += 1;
                }
            }
        }
    }

    let unrepairable_retired_tombstoned = unrep_ids
        .iter()
        .filter(|&&cid| {
            lib.get(cid).is_some_and(|p| {
                p.status == AbstractionStatus::Retired
                    && lib.is_tombstoned(&p.canonical_signature())
            })
        })
        .count();

    // Test 10 subsequent Stitch sleep cycles for 0 re-inventions of tombstoned signatures.
    let mut reinventions = 0usize;
    let mut next_mint = 90_000u32;
    let stitch_cfg = StitchConfig {
        min_task_support: 2,
        max_arity: 1,
        min_mdl_gain: 0.5,
        max_inventions_per_cycle: 4,
        max_search_expansions: 512,
        min_body_cost: 2,
        eval_budget: budget,
    };
    for cycle in 0..10u64 {
        let mut traces = Vec::new();
        for (idx, tr) in unrep_traces.iter().enumerate() {
            let mut t1 = tr.clone();
            t1.task_id = cycle * 100 + idx as u64;
            t1.epoch = 3 + cycle;
            let mut t2 = tr.clone();
            t2.task_id = cycle * 100 + 50 + idx as u64;
            t2.epoch = 3 + cycle;
            traces.push(t1);
            traces.push(t2);
        }
        let rep = neuroaxis_core::stitch_compress_traces(
            &mut lib,
            &mut traces,
            &stitch_cfg,
            3 + cycle,
            None,
            |_| {
                let c = ConceptId(next_mint);
                next_mint += 1;
                Some(c)
            },
        );
        reinventions += rep.admitted_concepts.len();
    }

    let l2_inherited = usize::from(
        matches!(
            neuroaxis_core::evaluate_program(l2_inherit_0, &[ConceptValue::Int(0)], &lib, &mut host, budget),
            Ok(ConceptValue::Int(0))
        ),
    ) + usize::from(
        matches!(
            neuroaxis_core::evaluate_program(l2_inherit_1, &[ConceptValue::Int(0)], &lib, &mut host, budget),
            Err(neuroaxis_core::EvalFailure::PreconditionFailed(c)) if c == ConceptId(81_000)
        ),
    );
    let l2_fb_survived = usize::from(
        lib.get(l2_fallback)
            .is_some_and(|p| p.status == AbstractionStatus::Provisional)
            && matches!(
                neuroaxis_core::evaluate_program(l2_fallback, &[ConceptValue::Int(5)], &lib, &mut host, budget),
                Ok(ConceptValue::Int(15))
            ),
    );
    let l2_casc_retired = [l2_casc_0, l2_casc_1]
        .iter()
        .filter(|&&c| lib.get(c).is_some_and(|p| p.status == AbstractionStatus::Retired))
        .count();
    let orphaned = lib.orphaned_active_parents().len();

    // Group 4: Atomic SleepRetentionGate rollback parity inside live CognitiveEngine.
    let rollback_parity = {
        let device = Device::flex();
        let wcfg = WorkspaceConfig::compact(32);
        let mut mem = AssociativeMemory::new(32);
        mem.register_concept_program(mk_prog(
            ConceptId(84_000),
            "engine_rollback_prog",
            1,
            ConceptExpr::Call {
                concept: OP_HALF_FLOOR,
                args: vec![ConceptExpr::Var(0)],
            },
            1,
            vec![ok_int(2, 50)],
            vec![cx_int(0, None, "div_by_zero", None)],
        ));
        let model = WorkspaceModel::new(&wcfg, &device);
        let mut engine = CognitiveEngine::new(model, mem, wcfg, device);
        let pre_snapshot = engine.memory().concept_programs().clone();
        engine.inject_synthetic_sleep_drift_once();
        let sleep_after = engine.sleep_config().idle_trigger_streak;
        for _ in 0..sleep_after {
            let _ = engine.step(SensoryInput::Idle);
        }
        let rolled_back = engine.last_retention_report().is_some_and(|r| r.rolled_back);
        rolled_back && engine.memory().concept_programs() == &pre_snapshot
    };

    // Group 5: HumanDirect correction + ThoughtIR leak check.
    let (human_direct_pass, raw_leaks) = {
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let emb = neuroaxis_core::deterministic_unit_vec(42, 16);
        let prim = mem
            .insert_concept(
                SemanticCategory::PhysicalObject,
                PartOfSpeech::Verb,
                None,
                emb.clone(),
                None,
                0,
            )
            .unwrap_or(ConceptId(85_001));
        mem.set_canonical_label(prim, en.clone(), "divide");
        let cid = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                emb,
                None,
                0,
            )
            .unwrap_or(ConceptId(85_002));
        mem.register_concept_program(mk_prog(
            cid,
            "human_target",
            1,
            ConceptExpr::Call {
                concept: prim,
                args: vec![ConceptExpr::Var(0)],
            },
            1,
            vec![ok_int(2, 50)],
            Vec::new(),
        ));
        let guard = ConceptExpr::Cmp {
            op: CmpOp::Gt,
            left: Box::new(ConceptExpr::Var(0)),
            right: Box::new(ConceptExpr::Const(ConceptValue::Int(0))),
        };
        let add_ok = mem
            .correct_abstraction(
                cid,
                HumanProgramCorrection::AddGuard { predicate: guard },
                neuroaxis_memory::RelationSource::HumanDirect,
                None,
            )
            .is_ok_and(|r| r.new_status == AbstractionStatus::Patched);
        let resolver = MemoryTomUnfoldResolver { memory: &mem };
        let ir = mem
            .concept_programs()
            .get(cid)
            .map(|p| unfold_concept_program_for_listener(p, &en, None, &resolver, 6));
        let leaks = ir
            .as_ref()
            .map(|node| usize::from(node.has_raw_unnamed_id_leak()))
            .unwrap_or(1);
        if show_samples {
            if let Some(node) = &ir {
                samples.push(format!("human_patched_ir={}", node.to_sexpr()));
            }
        }
        let non_human_rejected = mem
            .correct_abstraction(
                cid,
                HumanProgramCorrection::Retract { tombstone: true },
                neuroaxis_memory::RelationSource::Corpus,
                None,
            )
            .is_err();
        let ret_ok = mem
            .correct_abstraction(
                cid,
                HumanProgramCorrection::Retract { tombstone: true },
                neuroaxis_memory::RelationSource::HumanDirect,
                Some(&mut NullProgramHost),
            )
            .is_ok_and(|r| r.new_status == AbstractionStatus::Retired && r.tombstoned);
        (add_ok && non_human_rejected && ret_ok && leaks == 0, leaks)
    };

    if show_samples {
        samples.push(format!(
            "repair_summary: repaired={} (pre={}, if={}) retired={} tombstoned={} casc_demoted={} casc_retired={}",
            report.repaired.len(),
            report.patched_precondition,
            report.patched_if_branch,
            report.retired.len(),
            report.tombstoned_signatures,
            report.cascade_demoted.len(),
            report.cascade_retired.len()
        ));
    }

    let overgen_pct = (overgen_repaired as f64 / overgen_ids.len() as f64) * 100.0;
    let retention_pct = (prior_ok as f64 / prior_total.max(1) as f64) * 100.0;
    let gate_passed = overgen_pct >= 90.0
        && (retention_pct - 100.0).abs() < 1e-6
        && unrepairable_retired_tombstoned == unrep_ids.len()
        && reinventions == 0
        && orphaned == 0
        && rollback_parity
        && human_direct_pass
        && raw_leaks == 0;

    SelfHealingBenchReport {
        suite: "m128-self-healing-v1".to_string(),
        seed,
        overgen_total: overgen_ids.len(),
        overgen_repaired,
        overgen_repaired_pct: overgen_pct,
        patched_precondition: report.patched_precondition,
        patched_if_branch: report.patched_if_branch,
        prior_success_retention_pct: retention_pct,
        unrepairable_total: unrep_ids.len(),
        unrepairable_retired_tombstoned,
        reinventions_over_10_cycles: reinventions,
        l2_parents_total: 5,
        l2_parents_inherited_fix: l2_inherited,
        l2_parents_fallback_survived: l2_fb_survived,
        l2_parents_cascade_retired: l2_casc_retired,
        orphaned_broken_parents: orphaned,
        rollback_parity,
        human_direct_pass,
        thought_ir_raw_id_leaks: raw_leaks,
        gate_passed,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        samples,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m128_3_adversarial_self_healing_gate_passes() {
        let rep = run_self_healing_bench(128, true);
        assert!(
            rep.overgen_repaired_pct >= 90.0,
            "overgen repaired {}/{} ({:.1}%)",
            rep.overgen_repaired,
            rep.overgen_total,
            rep.overgen_repaired_pct
        );
        assert_eq!(rep.prior_success_retention_pct, 100.0);
        assert_eq!(rep.unrepairable_retired_tombstoned, rep.unrepairable_total);
        assert_eq!(rep.reinventions_over_10_cycles, 0);
        assert_eq!(rep.l2_parents_inherited_fix, 2);
        assert_eq!(rep.l2_parents_fallback_survived, 1);
        assert_eq!(rep.l2_parents_cascade_retired, 2);
        assert_eq!(rep.orphaned_broken_parents, 0);
        assert!(rep.rollback_parity);
        assert!(rep.human_direct_pass);
        assert_eq!(rep.thought_ir_raw_id_leaks, 0);
        assert!(rep.gate_passed);
    }
}
