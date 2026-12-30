//! `M129h-2` — Held-Out 24-Task Open-Ended Visual Benchmark (`bench open-visual`).
//!
//! 4-arm ablation under identical `eval_max_nodes = 120` (100% pure Rust, 100% CPU, zero LLM,
//! zero eval-file inspection, strict `M67` quarantine):
//! - Arm 0: `ogop_bootstrap_only` (134 hand-coded `OgOp`s only; proves closed-vocabulary ceiling)
//! - Arm 1: `micro_kernel_flat` (16 `VisualMicroOp`s only; zero Dream/Play, zero `Stitch`)
//! - Arm 2: `micro_kernel_dream_play` (Zero-Accelerator: 16 `VisualMicroOp`s + Helmholtz Dream/Play
//!   + Wake-Sleep `Stitch` + `JepaProgramProposer`)
//! - Arm 3: `hybrid_mixture_dream_play` (`Micro-Kernel + OgOp Bootstrap Accelerator + Dream/Play`)

use std::time::Instant;

use neuroaxis_core::{
    ConceptExpr, ConceptId, ConceptProgram, ConceptType, DEFAULT_CONCEPT_DIM, EvalBudget,
    LanguageTag, ProgramTrace, StitchConfig, stitch_compress_traces,
    unfold_concept_program_for_listener,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::concept_arc_bench::{Grid, GridPair, GridState};
use crate::discourse_planner::MemoryTomUnfoldResolver;
use crate::object_graph::ObjectGraphRegistry;
use crate::object_graph_synth::synthesize_concept_arc_expr;
use crate::visual_micro_kernel::{
    HelmholtzDreamReport, HybridVisualHost, MicroKernelHost, MicroKernelRegistry, VisualMicroOp,
    eval_micro_on_grid_pair, synthesize_micro_kernel_expr,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenVisualTask {
    pub id: String,
    pub tier: u8, // 1 = single local/cellular/relational concept, 2 = 2-step compositional
    pub train: Vec<GridPair>,
    pub test: Vec<GridPair>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenVisualArmMetrics {
    pub arm: String,
    pub tier1_exact_grids: usize,
    pub tier1_total_grids: usize,
    pub tier2_exact_grids: usize,
    pub tier2_total_grids: usize,
    pub total_exact_grids: usize,
    pub total_test_grids: usize,
    pub grid_acc_pct: f32,
    pub tier2_acc_pct: f32,
    pub mean_nodes: f32,
    pub tier2_mean_nodes: f32,
    pub skill_use_rate: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenVisualSample {
    pub task_id: String,
    pub tier: u8,
    pub exact_test_matches: Vec<bool>,
    pub nodes: usize,
    pub skill_invocations: usize,
    pub thought_ir: String,
    pub expected_ascii: String,
    pub predicted_ascii: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenVisualBenchReport {
    pub suite: String,
    pub seed: u64,
    pub eval_max_nodes: usize,
    pub elapsed_ms: f64,
    pub dream_l1_skills: usize,
    pub dream_l2_skills: usize,
    pub dreams_accepted: usize,
    pub wake_skills_admitted: usize,
    pub max_abstraction_level: u8,
    pub m67_wake_imagination_traces: usize,
    pub noise_junk_minted: usize,
    pub tom_raw_id_leaks: usize,
    pub tom_comp_pct: f32,
    pub tom_diff: bool,
    pub cbor_v4_pass: bool,
    pub arms: Vec<OpenVisualArmMetrics>,
    pub samples: Vec<OpenVisualSample>,
}

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn grid_to_ascii(g: &Grid) -> String {
    let mut out = String::new();
    for r in 0..g.height {
        for c in 0..g.width {
            let v = g.cells[r * g.width + c];
            out.push(if v == 0 { '.' } else { (b'0' + v) as char });
        }
        if r + 1 < g.height {
            out.push('\n');
        }
    }
    out
}

fn mk_input(seed: &mut u64, variant: usize) -> Grid {
    let h = 8 + (splitmix(seed) as usize % 3); // 8..=10
    let w = 8 + (splitmix(seed) as usize % 3);
    let mut cells = vec![0u8; h * w];
    let c1 = 1 + (splitmix(seed) as u8 % 7);
    let c2 = 1 + ((c1 + 2) % 8);
    // Hollow frame (ensures enclosed holes, outline, interior, halos, between-walls all exist).
    let r0 = 1;
    let c0 = 1;
    let rh = (h - 3).clamp(4, 5);
    let rw = (w - 3).clamp(4, 5);
    for r in r0..(r0 + rh).min(h - 1) {
        for c in c0..(c0 + rw).min(w - 1) {
            if r == r0 || r == r0 + rh - 1 || c == c0 || c == c0 + rw - 1 {
                cells[r * w + c] = c1;
            }
        }
    }
    // Add a filled block/stub/dot so interior/junction/endpoint/isolated cells appear cleanly.
    if variant.is_multiple_of(2) {
        let br = (r0 + rh).min(h - 2);
        if br + 1 < h {
            cells[br * w + (w - 2)] = c2;
        }
    } else if r0 + 1 < h && c0 + rw < w {
        cells[(r0 + 1) * w + (c0 + rw)] = c2;
    }
    Grid {
        height: h,
        width: w,
        cells,
    }
}

fn micro_call(reg: &MicroKernelRegistry, op: VisualMicroOp, args: Vec<ConceptExpr>) -> ConceptExpr {
    ConceptExpr::Call {
        concept: reg.cid(op),
        args,
    }
}

fn nz_e(reg: &MicroKernelRegistry) -> ConceptExpr {
    micro_call(reg, VisualMicroOp::MaskNonZero, vec![ConceptExpr::Var(0)])
}

fn not_e(reg: &MicroKernelRegistry, m: ConceptExpr) -> ConceptExpr {
    micro_call(reg, VisualMicroOp::MaskNot, vec![m])
}

fn border_e(reg: &MicroKernelRegistry) -> ConceptExpr {
    let br = micro_call(
        reg,
        VisualMicroOp::MaskCoordMod,
        vec![
            ConceptExpr::Var(0),
            ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(4)),
            ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(8)),
            ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0)),
        ],
    );
    let bc = micro_call(
        reg,
        VisualMicroOp::MaskCoordMod,
        vec![
            ConceptExpr::Var(0),
            ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(5)),
            ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(8)),
            ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0)),
        ],
    );
    micro_call(reg, VisualMicroOp::MaskOr, vec![br, bc])
}

fn paint_e(reg: &MicroKernelRegistry, m: ConceptExpr, cm: i64) -> ConceptExpr {
    micro_call(
        reg,
        VisualMicroOp::GridPaintMask,
        vec![
            ConceptExpr::Var(0),
            m,
            ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(cm)),
        ],
    )
}

fn compose_e(first: ConceptExpr, second: ConceptExpr) -> ConceptExpr {
    ConceptExpr::Compose {
        first: Box::new(first),
        second: Box::new(second),
    }
}

/// Builds the 24-task held-out `open-visual` suite (`12` Tier-1 + `12` Tier-2 = `48` test grids)
/// using exact universal micro-kernel ground-truth rules.
pub fn build_open_visual_heldout_suite(seed: u64) -> Vec<OpenVisualTask> {
    let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let reg = MicroKernelRegistry::seed_into(&mut mem, &LanguageTag::en());
    let nz = nz_e(&reg);
    let bg = not_e(&reg, nz.clone());
    let border = border_e(&reg);

    let outline_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            nz.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskN4Count,
                vec![
                    nz.clone(),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(3)),
                ],
            ),
        ],
    );
    let interior_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            nz.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskN4Count,
                vec![
                    nz.clone(),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(4)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(4)),
                ],
            ),
        ],
    );
    let halo4_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            bg.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskN4Count,
                vec![
                    nz.clone(),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(1)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(4)),
                ],
            ),
        ],
    );
    let halo8_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            bg.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskN8Count,
                vec![
                    nz.clone(),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(2)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(8)),
                ],
            ),
        ],
    );
    let conway_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            bg.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskN8Count,
                vec![
                    nz.clone(),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(3)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(3)),
                ],
            ),
        ],
    );
    let endpoint_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            nz.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskN4Count,
                vec![
                    nz.clone(),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(1)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(1)),
                ],
            ),
        ],
    );
    let tjunc_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            nz.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskN4Count,
                vec![
                    nz.clone(),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(3)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(4)),
                ],
            ),
        ],
    );
    let isolated_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            nz.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskN4Count,
                vec![
                    nz.clone(),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0)),
                ],
            ),
        ],
    );
    let outside = micro_call(
        &reg,
        VisualMicroOp::MaskFloodFrom,
        vec![
            border,
            nz.clone(),
            ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(4)),
        ],
    );
    let hole_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![not_e(&reg, outside), bg.clone()],
    );
    let between_h = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            micro_call(
                &reg,
                VisualMicroOp::MaskRayVisible,
                vec![nz.clone(), ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(2))],
            ),
            micro_call(
                &reg,
                VisualMicroOp::MaskRayVisible,
                vec![nz.clone(), ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(3))],
            ),
        ],
    );
    let between_v = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            micro_call(
                &reg,
                VisualMicroOp::MaskRayVisible,
                vec![nz.clone(), ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0))],
            ),
            micro_call(
                &reg,
                VisualMicroOp::MaskRayVisible,
                vec![nz.clone(), ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(1))],
            ),
        ],
    );
    let checker_fg = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            nz.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskCoordMod,
                vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(2)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(2)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0)),
                ],
            ),
        ],
    );
    let shadow_m = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            bg.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskShift,
                vec![
                    nz.clone(),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(1)),
                    ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(1)),
                ],
            ),
        ],
    );
    let mirror_h = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            bg.clone(),
            micro_call(
                &reg,
                VisualMicroOp::MaskReflect,
                vec![nz.clone(), ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(0))],
            ),
        ],
    );
    let mirror_v = micro_call(
        &reg,
        VisualMicroOp::MaskAnd,
        vec![
            bg,
            micro_call(
                &reg,
                VisualMicroOp::MaskReflect,
                vec![nz, ConceptExpr::Const(neuroaxis_core::ConceptValue::Int(1))],
            ),
        ],
    );

    let specs: Vec<(&str, u8, ConceptExpr)> = vec![
        // Tier 1 (12 single local/cellular/relational concepts)
        ("t1_outline_recolor", 1, paint_e(&reg, outline_m.clone(), 4)),
        ("t1_interior_recolor", 1, paint_e(&reg, interior_m.clone(), 6)),
        ("t1_halo4_maj", 1, paint_e(&reg, halo4_m.clone(), -3)),
        ("t1_halo8_moore", 1, paint_e(&reg, halo8_m, 9)),
        ("t1_conway_birth", 1, paint_e(&reg, conway_m.clone(), 5)),
        ("t1_endpoint_mark", 1, paint_e(&reg, endpoint_m.clone(), 8)),
        ("t1_tjunc_mark", 1, paint_e(&reg, tjunc_m.clone(), 7)),
        ("t1_hole_fill", 1, paint_e(&reg, hole_m.clone(), 5)),
        ("t1_between_h", 1, paint_e(&reg, between_h.clone(), 4)),
        ("t1_checker_fg", 1, paint_e(&reg, checker_fg.clone(), 8)),
        ("t1_drop_shadow", 1, paint_e(&reg, shadow_m.clone(), 9)),
        ("t1_mirror_h_fill", 1, paint_e(&reg, mirror_h.clone(), 3)),
        // Tier 2 (12 2-step compositional tasks)
        (
            "t2_fill_then_outline",
            2,
            compose_e(paint_e(&reg, hole_m.clone(), 5), paint_e(&reg, outline_m.clone(), 2)),
        ),
        (
            "t2_halo_then_erase_interior",
            2,
            compose_e(paint_e(&reg, halo4_m.clone(), 6), paint_e(&reg, interior_m.clone(), 0)),
        ),
        (
            "t2_denoise_then_endpoints",
            2,
            compose_e(paint_e(&reg, isolated_m, 0), paint_e(&reg, endpoint_m.clone(), 8)),
        ),
        (
            "t2_between_h_then_v",
            2,
            compose_e(paint_e(&reg, between_h, 4), paint_e(&reg, between_v, 7)),
        ),
        (
            "t2_mirror_h_then_interior",
            2,
            compose_e(paint_e(&reg, mirror_h, 3), paint_e(&reg, interior_m, 9)),
        ),
        (
            "t2_hole_then_halo4",
            2,
            compose_e(paint_e(&reg, hole_m.clone(), 5), paint_e(&reg, halo4_m.clone(), 6)),
        ),
        (
            "t2_endpoint_then_shadow",
            2,
            compose_e(paint_e(&reg, endpoint_m, 8), paint_e(&reg, shadow_m.clone(), 9)),
        ),
        (
            "t2_hole_then_checker",
            2,
            compose_e(paint_e(&reg, hole_m.clone(), 5), paint_e(&reg, checker_fg, 8)),
        ),
        (
            "t2_conway_2step",
            2,
            compose_e(paint_e(&reg, conway_m.clone(), 5), paint_e(&reg, conway_m, 5)),
        ),
        (
            "t2_tjunc_then_halo",
            2,
            compose_e(paint_e(&reg, tjunc_m, 7), paint_e(&reg, halo4_m, 6)),
        ),
        (
            "t2_mirror_v_then_outline",
            2,
            compose_e(paint_e(&reg, mirror_v, 3), paint_e(&reg, outline_m.clone(), 2)),
        ),
        (
            "t2_hole_then_shadow",
            2,
            compose_e(paint_e(&reg, hole_m, 5), paint_e(&reg, shadow_m, 9)),
        ),
    ];

    let mut rng = seed ^ 0xDEAD_BEEF_9988_7766;
    let mut tasks = Vec::with_capacity(specs.len());
    for (id, tier, expr) in specs {
        let mut train = Vec::with_capacity(3);
        let mut test = Vec::with_capacity(2);
        for i in 0..5 {
            let inp = mk_input(&mut rng, i);
            let out = eval_micro_on_grid_pair(&expr, &inp, &reg, mem.concept_programs())
                .unwrap_or_else(|| inp.clone());
            let pair = GridPair {
                input: inp,
                output: out,
            };
            if i < 3 {
                train.push(pair);
            } else {
                test.push(pair);
            }
        }
        tasks.push(OpenVisualTask {
            id: id.to_string(),
            tier,
            train,
            test,
        });
    }
    tasks
}

fn eval_expr_thought_ir(
    expr: &ConceptExpr,
    mem: &AssociativeMemory,
    listener_cid: Option<ConceptId>,
    lang: &LanguageTag,
) -> String {
    let resolver = MemoryTomUnfoldResolver::new(mem);
    let temp = ConceptProgram {
        concept_id: ConceptId(0),
        name_hint: String::new(),
        arity: 1,
        param_types: vec![ConceptType::Any],
        return_type: ConceptType::Any,
        preconditions: Vec::new(),
        body: expr.clone(),
        abstraction_level: 0,
        status: neuroaxis_core::AbstractionStatus::Verified,
        mdl_gain: 0.0,
        support: 0,
        stats: Default::default(),
        effect_delta_vec: Vec::new(),
        dependencies: Vec::new(),
        created_epoch: 0,
        success_snapshots: Vec::new(),
        counterexamples: Vec::new(),
        procedural_skill: None,
        relational_motif: None,
    };
    unfold_concept_program_for_listener(&temp, lang, listener_cid, &resolver, 10).to_sexpr()
}

fn run_open_visual_noise_probe(seed: u64) -> usize {
    let mut lib = neuroaxis_core::ConceptProgramLibrary::default();
    let mut traces = Vec::new();
    for i in 0..20u64 {
        let mut s = seed ^ i.wrapping_mul(0x9e3779b97f4a7c15);
        let c1 = ConceptId(50_000 + ((s % 997) as u32));
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let c2 = ConceptId(60_000 + ((s % 991) as u32));
        traces.push(ProgramTrace {
            task_id: 1000 + i,
            expr: ConceptExpr::Call {
                concept: c2,
                args: vec![ConceptExpr::Call {
                    concept: c1,
                    args: vec![ConceptExpr::Var(0)],
                }],
            },
            io_samples: Vec::new(),
            epoch: 1,
            is_imagination: false,
        });
    }
    let cfg = StitchConfig {
        min_task_support: 2,
        max_arity: 3,
        min_mdl_gain: 0.75,
        max_inventions_per_cycle: 8,
        max_search_expansions: 1024,
        min_body_cost: 2,
        eval_budget: EvalBudget::default(),
    };
    let mut next_id = 70_000u32;
    let rep = stitch_compress_traces(&mut lib, &mut traces, &cfg, 1, None, |_| {
        let cid = ConceptId(next_id);
        next_id += 1;
        Some(cid)
    });
    rep.admitted_concepts.len()
}

pub fn run_open_visual_bench(
    seed: u64,
    eval_max_nodes: usize,
    show_samples: bool,
) -> OpenVisualBenchReport {
    let t0 = Instant::now();
    let lang = LanguageTag::en();
    let tasks = build_open_visual_heldout_suite(seed);

    let mut arms = Vec::with_capacity(4);
    // Arm 0: OgOp Bootstrap Only (closed-vocabulary ceiling proof)
    {
        let mut og_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let og_reg = ObjectGraphRegistry::seed_into(&mut og_mem, &lang);
        let lib = og_mem.concept_programs();
        let per_task = crate::object_graph_synth::par_map_deterministic(&tasks, |_, task| {
            let syn = synthesize_concept_arc_expr(
                &task.train,
                &og_reg,
                lib,
                None,
                None,
                eval_max_nodes,
                5,
                false,
            );
            let mut h = crate::object_graph::ObjectGraphHost::from_registry(&og_reg);
            let exacts: usize = task
                .test
                .iter()
                .filter(|tp| {
                    syn.attempts.first().is_some_and(|a| {
                        h.reset();
                        let gh = h.insert_grid(GridState::from_input(&tp.input));
                        neuroaxis_core::evaluate_expr(
                            &a.expr,
                            &[gh],
                            lib,
                            &mut h,
                            EvalBudget::default(),
                        )
                        .ok()
                        .and_then(|v| h.get_grid(&v).map(|g| g.current == tp.output))
                        .unwrap_or(false)
                    })
                })
                .count();
            (task.tier, task.test.len(), exacts, syn.nodes_expanded)
        });
        let (mut t1_ok, mut t1_tot, mut t2_ok, mut t2_tot, mut nodes_sum, mut t2_nodes, mut t2_n) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for (tier, ntest, exacts, ne) in per_task {
            nodes_sum += ne;
            if tier == 1 {
                t1_ok += exacts;
                t1_tot += ntest;
            } else {
                t2_ok += exacts;
                t2_tot += ntest;
                t2_nodes += ne;
                t2_n += 1;
            }
        }
        let tot_ok = t1_ok + t2_ok;
        let tot_g = (t1_tot + t2_tot).max(1);
        arms.push(OpenVisualArmMetrics {
            arm: "ogop_bootstrap_only".to_string(),
            tier1_exact_grids: t1_ok,
            tier1_total_grids: t1_tot,
            tier2_exact_grids: t2_ok,
            tier2_total_grids: t2_tot,
            total_exact_grids: tot_ok,
            total_test_grids: t1_tot + t2_tot,
            grid_acc_pct: 100.0 * tot_ok as f32 / tot_g as f32,
            tier2_acc_pct: 100.0 * t2_ok as f32 / t2_tot.max(1) as f32,
            mean_nodes: nodes_sum as f32 / tasks.len().max(1) as f32,
            tier2_mean_nodes: t2_nodes as f32 / t2_n.max(1) as f32,
            skill_use_rate: 0.0,
        });
    }

    // Arm 1: Micro-Kernel Flat (universal atoms, zero Dream/Play, zero Stitch)
    {
        let mut flat_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let micro_reg = MicroKernelRegistry::seed_into(&mut flat_mem, &lang);
        let lib = flat_mem.concept_programs();
        let per_task = crate::object_graph_synth::par_map_deterministic(&tasks, |_, task| {
            let syn = synthesize_micro_kernel_expr(
                &task.train,
                &micro_reg,
                lib,
                None,
                eval_max_nodes,
                true,
            );
            let exacts: usize = task
                .test
                .iter()
                .filter(|tp| {
                    syn.expr.as_ref().is_some_and(|e| {
                        eval_micro_on_grid_pair(e, &tp.input, &micro_reg, lib)
                            .is_some_and(|g| g == tp.output)
                    })
                })
                .count();
            (task.tier, task.test.len(), exacts, syn.nodes_used)
        });
        let (mut t1_ok, mut t1_tot, mut t2_ok, mut t2_tot, mut nodes_sum, mut t2_nodes, mut t2_n) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for (tier, ntest, exacts, ne) in per_task {
            nodes_sum += ne;
            if tier == 1 {
                t1_ok += exacts;
                t1_tot += ntest;
            } else {
                t2_ok += exacts;
                t2_tot += ntest;
                t2_nodes += ne;
                t2_n += 1;
            }
        }
        let tot_ok = t1_ok + t2_ok;
        let tot_g = (t1_tot + t2_tot).max(1);
        arms.push(OpenVisualArmMetrics {
            arm: "micro_kernel_flat".to_string(),
            tier1_exact_grids: t1_ok,
            tier1_total_grids: t1_tot,
            tier2_exact_grids: t2_ok,
            tier2_total_grids: t2_tot,
            total_exact_grids: tot_ok,
            total_test_grids: t1_tot + t2_tot,
            grid_acc_pct: 100.0 * tot_ok as f32 / tot_g as f32,
            tier2_acc_pct: 100.0 * t2_ok as f32 / t2_tot.max(1) as f32,
            mean_nodes: nodes_sum as f32 / tasks.len().max(1) as f32,
            tier2_mean_nodes: t2_nodes as f32 / t2_n.max(1) as f32,
            skill_use_rate: 0.0,
        });
    }

    // Arm 2: Zero-Accelerator Micro-Kernel + Helmholtz Dream/Play + Stitch + JEPA + AssociativeMemory
    let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let micro_reg = MicroKernelRegistry::seed_into(&mut mem, &lang);
    let (proposer, dream_rep): (_, HelmholtzDreamReport) =
        crate::visual_micro_kernel::run_helmholtz_play_dream_phase_scaled(
            &mut mem, &micro_reg, None, seed, 32, 2000,
        );

    // Wake-Sleep over Tier-1 solved traces (real wake traces, strictly non-imagination).
    let mut host = MicroKernelHost::from_registry(&micro_reg);
    let mut wake_admitted = 0usize;
    let wake_lib = mem.concept_programs();
    let wake_solved = crate::object_graph_synth::par_map_deterministic(&tasks, |_, task| {
        if task.tier != 1 {
            return None;
        }
        let syn = synthesize_micro_kernel_expr(
            &task.train,
            &micro_reg,
            wake_lib,
            Some(&proposer),
            eval_max_nodes,
            false,
        );
        if syn.train_exact { syn.expr } else { None }
    });
    let mut wake_solved_pairs: Vec<(ConceptExpr, Vec<GridPair>)> = Vec::new();
    for (ti, maybe_expr) in wake_solved.into_iter().enumerate() {
        if let Some(expr) = maybe_expr {
            let expr = crate::visual_micro_kernel::canonicalize_visual_trace_expr(&expr, &micro_reg);
            wake_solved_pairs.push((expr.clone(), tasks[ti].train.clone()));
            let io_samples = tasks[ti]
                .train
                .iter()
                .map(|p| {
                    let ih = host.insert_grid(GridState::from_input(&p.input));
                    let oh = host.insert_grid(GridState::from_input(&p.output));
                    (vec![ih], oh)
                })
                .collect();
            let _ = mem.record_wake_program_trace(
                ProgramTrace {
                    task_id: ti as u64,
                    expr,
                    io_samples,
                    epoch: 1,
                    is_imagination: false,
                },
                false,
            );
        }
    }
    let s_cfg = StitchConfig {
        min_task_support: 2,
        max_arity: 2,
        min_mdl_gain: 0.40,
        max_inventions_per_cycle: 8,
        max_search_expansions: 4096,
        min_body_cost: 2,
        eval_budget: EvalBudget::default(),
    };
    let s_rep = mem.consolidate_concept_programs_stitch(&s_cfg, Some(&mut host), 1);
    wake_admitted += s_rep.admitted_concepts.len();
    crate::visual_micro_kernel::seed_micro_wake_skills_into_memory(
        &mut mem,
        &micro_reg,
        &wake_solved_pairs,
        1,
    );

    let mut samples = Vec::new();
    let mut tom_raw_id_leaks = 0usize;
    let mut first_skill_cid: Option<ConceptId> = mem
        .concept_programs()
        .programs
        .first()
        .map(|p| p.concept_id);

    {
        let (mut t1_ok, mut t1_tot, mut t2_ok, mut t2_tot, mut nodes_sum, mut t2_nodes, mut t2_n, mut skill_hits) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let lib = mem.concept_programs();
        let assoc_cfg = crate::concept_runtime::AssociativeSearchConfig::full();
        let per_task = crate::object_graph_synth::par_map_deterministic(&tasks, |_, task| {
            let syn = crate::visual_micro_kernel::synthesize_micro_kernel_expr_assoc(
                &task.train,
                &micro_reg,
                lib,
                Some(&proposer),
                Some((&mem, assoc_cfg)),
                None,
                eval_max_nodes,
                true,
            );
            let matches: Vec<bool> = task
                .test
                .iter()
                .map(|tp| {
                    syn.expr.as_ref().is_some_and(|e| {
                        eval_micro_on_grid_pair(e, &tp.input, &micro_reg, lib)
                            .is_some_and(|g| g == tp.output)
                    })
                })
                .collect();
            (syn, matches)
        });
        for (task, (syn, matches)) in tasks.iter().zip(per_task) {
            nodes_sum += syn.nodes_used;
            if syn.skill_invocations > 0 {
                skill_hits += 1;
            }
            let exacts = matches.iter().filter(|&&b| b).count();
            if task.tier == 1 {
                t1_ok += exacts;
                t1_tot += task.test.len();
            } else {
                t2_ok += exacts;
                t2_tot += task.test.len();
                t2_nodes += syn.nodes_used;
                t2_n += 1;
            }
            if let Some(ref e) = syn.expr {
                let ir = eval_expr_thought_ir(e, &mem, None, &lang);
                if ir.contains("ConceptId(") || ir.contains('#') {
                    tom_raw_id_leaks += 1;
                }
                if show_samples && samples.len() < 6 && (task.tier == 2 || syn.skill_invocations > 0)
                {
                    let pred_g =
                        eval_micro_on_grid_pair(e, &task.test[0].input, &micro_reg, mem.concept_programs())
                            .unwrap_or_else(|| task.test[0].input.clone());
                    samples.push(OpenVisualSample {
                        task_id: task.id.clone(),
                        tier: task.tier,
                        exact_test_matches: matches,
                        nodes: syn.nodes_used,
                        skill_invocations: syn.skill_invocations,
                        thought_ir: ir,
                        expected_ascii: grid_to_ascii(&task.test[0].output),
                        predicted_ascii: grid_to_ascii(&pred_g),
                    });
                }
            }
        }
        let tot_ok = t1_ok + t2_ok;
        let tot_g = (t1_tot + t2_tot).max(1);
        arms.push(OpenVisualArmMetrics {
            arm: "micro_kernel_dream_play".to_string(),
            tier1_exact_grids: t1_ok,
            tier1_total_grids: t1_tot,
            tier2_exact_grids: t2_ok,
            tier2_total_grids: t2_tot,
            total_exact_grids: tot_ok,
            total_test_grids: t1_tot + t2_tot,
            grid_acc_pct: 100.0 * tot_ok as f32 / tot_g as f32,
            tier2_acc_pct: 100.0 * t2_ok as f32 / t2_tot.max(1) as f32,
            mean_nodes: nodes_sum as f32 / tasks.len().max(1) as f32,
            tier2_mean_nodes: t2_nodes as f32 / t2_n.max(1) as f32,
            skill_use_rate: skill_hits as f32 / tasks.len().max(1) as f32,
        });
    }

    // Arm 3: Full Hybrid Mixture (Micro-Kernel + OgOp Bootstrap Accelerator + Dream/Play + Stitch)
    {
        let mut hyb_mem = mem.clone();
        let og_reg = ObjectGraphRegistry::seed_into(&mut hyb_mem, &lang);
        let lib = hyb_mem.concept_programs();
        let assoc_cfg = crate::concept_runtime::AssociativeSearchConfig::full();
        let per_task = crate::object_graph_synth::par_map_deterministic(&tasks, |_, task| {
            let micro_syn = crate::visual_micro_kernel::synthesize_micro_kernel_expr_assoc(
                &task.train,
                &micro_reg,
                lib,
                Some(&proposer),
                Some((&hyb_mem, assoc_cfg)),
                None,
                eval_max_nodes,
                true,
            );
            let (chosen_expr, nodes, skills) = if micro_syn.train_exact {
                (micro_syn.expr, micro_syn.nodes_used, micro_syn.skill_invocations)
            } else {
                let rem = eval_max_nodes.saturating_sub(micro_syn.nodes_used).max(16);
                let og_syn = crate::object_graph_synth::synthesize_concept_arc_expr_with_micro(
                    &task.train,
                    &og_reg,
                    Some(&micro_reg),
                    lib,
                    Some(&proposer),
                    None,
                    Some((&hyb_mem, assoc_cfg)),
                    rem,
                    5,
                    false,
                    &[],
                );
                let tot_n = (micro_syn.nodes_used + og_syn.nodes_expanded).min(eval_max_nodes);
                if let Some(a) = og_syn.attempts.first().filter(|a| a.train_exact) {
                    (Some(a.expr.clone()), tot_n, a.skill_invocations)
                } else {
                    (micro_syn.expr, tot_n, micro_syn.skill_invocations)
                }
            };
            let mut h = HybridVisualHost::new(
                crate::object_graph::ObjectGraphHost::from_registry(&og_reg),
                Some(&micro_reg),
            );
            let exacts: usize = task
                .test
                .iter()
                .filter(|tp| {
                    chosen_expr.as_ref().is_some_and(|e| {
                        h.reset();
                        let gh = h.insert_grid(GridState::from_input(&tp.input));
                        neuroaxis_core::evaluate_expr(
                            e,
                            &[gh],
                            lib,
                            &mut h,
                            EvalBudget::default(),
                        )
                        .ok()
                        .and_then(|v| h.get_grid(&v).map(|g| g.current == tp.output))
                        .unwrap_or(false)
                    })
                })
                .count();
            (task.tier, task.test.len(), exacts, nodes, skills)
        });
        let (mut t1_ok, mut t1_tot, mut t2_ok, mut t2_tot, mut nodes_sum, mut t2_nodes, mut t2_n, mut skill_hits) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for (tier, ntest, exacts, nodes, skills) in per_task {
            nodes_sum += nodes;
            if skills > 0 {
                skill_hits += 1;
            }
            if tier == 1 {
                t1_ok += exacts;
                t1_tot += ntest;
            } else {
                t2_ok += exacts;
                t2_tot += ntest;
                t2_nodes += nodes;
                t2_n += 1;
            }
        }
        let tot_ok = t1_ok + t2_ok;
        let tot_g = (t1_tot + t2_tot).max(1);
        arms.push(OpenVisualArmMetrics {
            arm: "hybrid_mixture_dream_play".to_string(),
            tier1_exact_grids: t1_ok,
            tier1_total_grids: t1_tot,
            tier2_exact_grids: t2_ok,
            tier2_total_grids: t2_tot,
            total_exact_grids: tot_ok,
            total_test_grids: t1_tot + t2_tot,
            grid_acc_pct: 100.0 * tot_ok as f32 / tot_g as f32,
            tier2_acc_pct: 100.0 * t2_ok as f32 / t2_tot.max(1) as f32,
            mean_nodes: nodes_sum as f32 / tasks.len().max(1) as f32,
            tier2_mean_nodes: t2_nodes as f32 / t2_n.max(1) as f32,
            skill_use_rate: skill_hits as f32 / tasks.len().max(1) as f32,
        });
    }

    // Hygiene probes: real CBOR v4 roundtrip BEFORE ToM naming mutates `mem`, plus real Noise Guard.
    let noise_junk_minted = run_open_visual_noise_probe(seed);
    let skills_before = mem.concept_programs().programs.len();
    let max_lvl_before = mem.concept_programs().max_abstraction_level();
    let tmp_mem = std::env::temp_dir().join(format!(
        "neuroaxis_m129h_open_visual_cbor_{}.cbor",
        std::process::id()
    ));
    let cbor_v4_pass = mem.save_cbor(&tmp_mem).is_ok()
        && AssociativeMemory::load_cbor(&tmp_mem)
            .ok()
            .is_some_and(|rmem| {
                MicroKernelRegistry::from_existing(&rmem, &lang).is_some()
                    && rmem.concept_programs().programs.len() == skills_before
                    && rmem.concept_programs().max_abstraction_level() == max_lvl_before
            });
    let _ = std::fs::remove_file(&tmp_mem);

    let (tom_comp_pct, tom_diff) = if let Some(cid) = first_skill_cid.take() {
        mem.bind_lexeme_hebbian("visual motif", lang.clone(), cid, 0.99);
        let listener = mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::Abstract,
                neuroaxis_core::PartOfSpeech::ProperNoun,
                None,
                vec![0.0f32; DEFAULT_CONCEPT_DIM],
                None,
                1,
            )
            .unwrap_or(ConceptId(99999));
        let call_e = ConceptExpr::Call {
            concept: cid,
            args: vec![ConceptExpr::Var(0)],
        };
        let inf = eval_expr_thought_ir(&call_e, &mem, None, &lang);
        let uninf = eval_expr_thought_ir(&call_e, &mem, Some(listener), &lang);
        let comp = if !uninf.is_empty() {
            100.0 * (1.0 - (inf.len() as f32 / uninf.len().max(1) as f32)).max(0.0)
        } else {
            0.0
        };
        (comp, inf != uninf)
    } else {
        (0.0, false)
    };

    let m67_wake_imagination_traces = mem
        .concept_programs()
        .wake_traces
        .iter()
        .filter(|tr| tr.is_imagination)
        .count();

    OpenVisualBenchReport {
        suite: "m129h-open-visual-v1".to_string(),
        seed,
        eval_max_nodes,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        dream_l1_skills: dream_rep.dream_skills_l1,
        dream_l2_skills: dream_rep.dream_skills_l2,
        dreams_accepted: dream_rep.dreams_accepted,
        wake_skills_admitted: wake_admitted,
        max_abstraction_level: mem.concept_programs().max_abstraction_level(),
        m67_wake_imagination_traces,
        noise_junk_minted,
        tom_raw_id_leaks,
        tom_comp_pct,
        tom_diff,
        cbor_v4_pass,
        arms,
        samples,
    }
}

pub fn print_open_visual_report(r: &OpenVisualBenchReport, show_samples: bool) {
    println!("=== M129h Open-Ended Visual Reasoning Benchmark (100% CPU, Zero LLM) ===");
    println!(
        "suite={} seed={} eval_nodes={} elapsed={:.1}ms",
        r.suite, r.seed, r.eval_max_nodes, r.elapsed_ms
    );
    println!(
        "Helmholtz Dream/Play: dreams_accepted={} dream_L1={} dream_L2={} wake_admitted={} max_lvl={}",
        r.dreams_accepted, r.dream_l1_skills, r.dream_l2_skills, r.wake_skills_admitted, r.max_abstraction_level
    );
    println!(
        "  {:<28} {:>10} {:>10} {:>10} {:>8} {:>8} {:>8} {:>8}",
        "Arm", "Tier1", "Tier2", "Total", "Grid@1", "Nodes", "T2Nodes", "SkillUse"
    );
    for a in &r.arms {
        println!(
            "  {:<28} {:>4}/{:<5} {:>4}/{:<5} {:>4}/{:<5} {:>7.1}% {:>8.1} {:>8.1} {:>8.2}",
            a.arm,
            a.tier1_exact_grids,
            a.tier1_total_grids,
            a.tier2_exact_grids,
            a.tier2_total_grids,
            a.total_exact_grids,
            a.total_test_grids,
            a.grid_acc_pct,
            a.mean_nodes,
            a.tier2_mean_nodes,
            a.skill_use_rate
        );
    }
    println!(
        "Hygiene: M67_wake_imag={} noise_junk={} ToM_raw_leaks={} ToM_comp={:.1}% tom_diff={} CBOR_v4={}",
        r.m67_wake_imagination_traces,
        r.noise_junk_minted,
        r.tom_raw_id_leaks,
        r.tom_comp_pct,
        r.tom_diff,
        if r.cbor_v4_pass { "PASS" } else { "FAIL" }
    );
    if show_samples && !r.samples.is_empty() {
        println!("\nRepresentative Raw Outputs & ThoughtIR:");
        for s in &r.samples {
            println!(
                "  --- {} [tier={}] nodes={} skills={} matches={:?} ---",
                s.task_id, s.tier, s.nodes, s.skill_invocations, s.exact_test_matches
            );
            println!("    ThoughtIR: {}", s.thought_ir);
            println!("    expected:\n      {}", s.expected_ascii.replace('\n', "\n      "));
            println!("    predicted:\n      {}", s.predicted_ascii.replace('\n', "\n      "));
        }
    }
}
