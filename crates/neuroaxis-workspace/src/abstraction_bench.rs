//! `M125-3` Step-0 3-tier compositional abstraction benchmark (`neuroaxis-cli bench abstraction`).
//!
//! Deterministically measures whether Wake-Sleep recursive abstraction solves unseen-entity tasks
//! across three depth tiers under a strict node-expansion budget (`max_nodes = 250`):
//! - **Tier 1 (depth 3):** single motif (`A`, `B`, `C`, or `D`) — solvable by flat search.
//! - **Tier 2 (depth 6):** two chained motifs (`A -> B` or `C -> D`) — flat search fails at
//!   `max_nodes = 250`; Level-1 abstractions solve it.
//! - **Tier 3 (depth 12):** four chained motifs (`A -> B -> C -> D`) — both flat search and
//!   current flattened Level-1 search fail at `max_nodes = 250`; Level-2 abstractions solve it.
//!
//! Also runs the three mandatory hygiene probes:
//! 1. **Noise resistance:** 20 random non-repeating traces must mint `0` junk concepts.
//! 2. **`ThoughtIR` unfolding & ToM:** `0` raw unnamed `#id` leaks before naming, `>= 50%` node
//!    compression after naming for an informed listener, and ToM differentiation against an
//!    uninformed listener.
//! 3. **CBOR v4 persistence:** save -> reload -> solve unseen Tier-2/3 tasks with zero re-learning.

use std::collections::BTreeSet;
use std::time::Instant;

use neuroaxis_core::{
    ConceptId, ConceptProgramLibrary, DEFAULT_UNFOLD_MAX_DEPTH, GroundedActionStep, GroundedAtom,
    LanguageTag, PartOfSpeech, SemanticCategory, SemanticRelationKind, ThoughtIR,
    ThoughtNode, unfold_concept_for_listener,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource};
use serde::{Deserialize, Serialize};

use crate::discourse_planner::MemoryTomUnfoldResolver;
use crate::scientist::{PrimitiveOp, plan_symbolic_task};

// Disjoint symbolic predicate IDs (non-overlapping with M63 scientist_bench).
const P_KEY_AT: ConceptId = ConceptId(910_001);
const P_KEY_CLEAN: ConceptId = ConceptId(910_002);
const P_KEY_HELD: ConceptId = ConceptId(910_003);
const P_DOOR_LOCKED: ConceptId = ConceptId(910_004);
const P_DOOR_UNLOCKED: ConceptId = ConceptId(910_005);
const P_TOOL_STORED: ConceptId = ConceptId(910_006);
const P_TOOL_HELD: ConceptId = ConceptId(910_007);
const P_TOOL_CAL: ConceptId = ConceptId(910_008);
const P_BENCH_FREE: ConceptId = ConceptId(910_009);
const P_MOUNTED: ConceptId = ConceptId(910_010);
const P_STAGE1_READY: ConceptId = ConceptId(910_011);
const P_PORT_OPEN: ConceptId = ConceptId(910_012);
const P_WIRED: ConceptId = ConceptId(910_013);
const P_POWERED: ConceptId = ConceptId(910_014);
const P_MOD_READY: ConceptId = ConceptId(910_015);
const P_SYNCED: ConceptId = ConceptId(910_016);
const P_SLOT_EMPTY: ConceptId = ConceptId(910_017);
const P_LOADED: ConceptId = ConceptId(910_018);
const P_VERIFIED: ConceptId = ConceptId(910_019);
const P_SEALED: ConceptId = ConceptId(910_020);
const P_CERTIFIED: ConceptId = ConceptId(910_021);
const P_DISTRACT: ConceptId = ConceptId(910_099);

// Disjoint primitive action-kind IDs (used as defaults for standalone/legacy helpers).
const A_FETCH: ConceptId = ConceptId(920_001);
const A_CLEAN: ConceptId = ConceptId(920_002);
const A_UNLOCK: ConceptId = ConceptId(920_003);
const A_EXTRACT: ConceptId = ConceptId(920_004);
const A_CALIBRATE: ConceptId = ConceptId(920_005);
const A_MOUNT: ConceptId = ConceptId(920_006);
const A_WIRE: ConceptId = ConceptId(920_007);
const A_ENERGIZE: ConceptId = ConceptId(920_008);
const A_SYNC: ConceptId = ConceptId(920_009);
const A_LOAD: ConceptId = ConceptId(920_010);
const A_VERIFY: ConceptId = ConceptId(920_011);
const A_SEAL: ConceptId = ConceptId(920_012);
const A_DISTRACT: ConceptId = ConceptId(920_099);

#[derive(Debug, Clone, Copy)]
struct PrimitiveActions {
    fetch: ConceptId,
    clean: ConceptId,
    unlock: ConceptId,
    extract: ConceptId,
    calibrate: ConceptId,
    mount: ConceptId,
    wire: ConceptId,
    energize: ConceptId,
    sync: ConceptId,
    load: ConceptId,
    verify: ConceptId,
    seal: ConceptId,
}

impl Default for PrimitiveActions {
    fn default() -> Self {
        Self {
            fetch: A_FETCH,
            clean: A_CLEAN,
            unlock: A_UNLOCK,
            extract: A_EXTRACT,
            calibrate: A_CALIBRATE,
            mount: A_MOUNT,
            wire: A_WIRE,
            energize: A_ENERGIZE,
            sync: A_SYNC,
            load: A_LOAD,
            verify: A_VERIFY,
            seal: A_SEAL,
        }
    }
}

impl PrimitiveActions {
    fn seed_into(mem: &mut AssociativeMemory, lang: &LanguageTag) -> Self {
        Self {
            fetch: insert_named_concept(mem, "fetch", lang, 101),
            clean: insert_named_concept(mem, "clean", lang, 102),
            unlock: insert_named_concept(mem, "unlock", lang, 103),
            extract: insert_named_concept(mem, "extract", lang, 104),
            calibrate: insert_named_concept(mem, "calibrate", lang, 105),
            mount: insert_named_concept(mem, "mount", lang, 106),
            wire: insert_named_concept(mem, "wire", lang, 107),
            energize: insert_named_concept(mem, "energize", lang, 108),
            sync: insert_named_concept(mem, "sync", lang, 109),
            load: insert_named_concept(mem, "load", lang, 110),
            verify: insert_named_concept(mem, "verify", lang, 111),
            seal: insert_named_concept(mem, "seal", lang, 112),
        }
    }
}

const NOISE_ACTION_BASE: u32 = 950_000;
const NOISE_PRED_BASE: u32 = 960_000;
const NOISE_ENT_BASE: u32 = 970_000;

#[inline]
fn atom(predicate: ConceptId, args: &[ConceptId]) -> GroundedAtom {
    GroundedAtom {
        predicate,
        args: args.to_vec(),
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn deterministic_unit_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut s = seed;
    let mut v = Vec::with_capacity(dim);
    let mut norm_sq = 0.0f32;
    for _ in 0..dim {
        let u = ((splitmix64(&mut s) >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        norm_sq += u * u;
        v.push(u);
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for x in &mut v {
        *x *= inv;
    }
    v
}

#[derive(Debug, Clone)]
pub struct AbstractionBenchConfig {
    pub seed: u64,
    pub max_nodes: usize,
    pub tasks_per_tier: usize,
    pub train_tasks_per_motif: usize,
    pub show_thought_ir: bool,
}

impl Default for AbstractionBenchConfig {
    fn default() -> Self {
        Self {
            seed: 125,
            max_nodes: 250,
            tasks_per_tier: 12,
            train_tasks_per_motif: 4,
            show_thought_ir: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierMetrics {
    pub tier: u8,
    pub tasks: usize,
    pub solved: usize,
    pub solve_rate: f32,
    pub mean_nodes_expanded: f32,
    pub mean_skill_invocations: f32,
    pub mean_plan_depth: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmMetrics {
    pub name: String,
    pub tier1: TierMetrics,
    pub tier2: TierMetrics,
    pub tier3: TierMetrics,
    pub skills_count: usize,
    pub max_abstraction_level: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoiseProbeReport {
    pub traces_tested: usize,
    pub junk_concepts_minted: usize,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThoughtIrUnfoldingProbeReport {
    pub organic_l2_used: bool,
    pub pre_naming_raw_id_leaks: usize,
    pub pre_naming_nodes: usize,
    pub post_naming_informed_nodes: usize,
    pub post_naming_uninformed_nodes: usize,
    pub compression_ratio: f32,
    pub tom_differentiated: bool,
    pub pre_naming_sexpr: String,
    pub post_naming_informed_sexpr: String,
    pub post_naming_uninformed_sexpr: String,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CborPersistenceProbeReport {
    pub skills_before: usize,
    pub skills_after: usize,
    pub reloaded_tier2_solve_rate: f32,
    pub reloaded_tier3_solve_rate: f32,
    pub roundtrip_ok: bool,
    pub passed: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecognitionGuidanceProbeReport {
    pub skills_count: usize,
    pub top_k: usize,
    pub unguided_solve_rate: f32,
    pub guided_solve_rate: f32,
    pub unguided_match_checks: usize,
    pub guided_match_checks: usize,
    pub match_check_reduction_pct: f32,
    pub passed: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PredicateInventionProbeReport {
    pub chain_2hop_invented: bool,
    pub property_bundle_invented: bool,
    pub composed_l2_invented: bool,
    pub unseen_inferred: bool,
    pub raw_id_leaks: usize,
    pub tom_differentiated: bool,
    pub cbor_roundtrip_ok: bool,
    pub noise_junk_minted: usize,
    pub noise_false_derivations: usize,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbstractionBenchReport {
    pub seed: u64,
    pub max_nodes: usize,
    pub elapsed_ms: f64,
    pub flat: ArmMetrics,
    pub wake_sleep: ArmMetrics,
    pub noise_probe: NoiseProbeReport,
    pub thought_ir_probe: ThoughtIrUnfoldingProbeReport,
    pub cbor_probe: CborPersistenceProbeReport,
    pub step0_separation_verified: bool,
    pub m125_5_gate_passed: bool,
    #[serde(default)]
    pub recognition_probe: RecognitionGuidanceProbeReport,
    #[serde(default)]
    pub predicate_invention_probe: PredicateInventionProbeReport,
    #[serde(default)]
    pub m125_6_gate_passed: bool,
}

#[derive(Debug, Clone, Copy)]
enum Motif {
    A,
    B,
    C,
    D,
}

#[derive(Debug, Clone, Copy)]
enum Tier2Kind {
    AB,
    CD,
}

struct TaskInstance {
    init: BTreeSet<GroundedAtom>,
    goal: Vec<GroundedAtom>,
    ops: Vec<PrimitiveOp>,
}

fn push_distractors(
    ops: &mut Vec<PrimitiveOp>,
    anchor_atom: GroundedAtom,
    base_dummy: u32,
    count: usize,
) {
    for d in 0..count {
        let dummy = ConceptId(base_dummy + d as u32);
        ops.push(PrimitiveOp {
            step: GroundedActionStep {
                action_kind: A_DISTRACT,
                args: vec![dummy],
                pre: vec![anchor_atom.clone()],
                add: vec![atom(P_DISTRACT, &[dummy])],
                del: vec![],
            },
        });
    }
}

/// Builds a single 3-step primitive motif task (Tier 1).
/// Every entity parameter referenced in `steps`, `add`, or `del` appears in `net_pre`.
fn build_tier1_task(
    base_id: u32,
    motif: Motif,
    distractors: usize,
    acts: &PrimitiveActions,
) -> TaskInstance {
    let mut init = BTreeSet::new();
    let mut ops = Vec::new();
    let anchor;

    let goal = match motif {
        Motif::A => {
            let r = ConceptId(base_id);
            let k = ConceptId(base_id + 1);
            let d = ConceptId(base_id + 2);
            anchor = atom(P_KEY_AT, &[k, r]);
            init.insert(anchor.clone());
            init.insert(atom(P_DOOR_LOCKED, &[d]));
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.fetch,
                    args: vec![k, r],
                    pre: vec![atom(P_KEY_AT, &[k, r])],
                    add: vec![atom(P_KEY_HELD, &[k])],
                    del: vec![atom(P_KEY_AT, &[k, r])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.clean,
                    args: vec![k],
                    pre: vec![atom(P_KEY_HELD, &[k])],
                    add: vec![atom(P_KEY_CLEAN, &[k])],
                    del: vec![],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.unlock,
                    args: vec![k, d],
                    pre: vec![atom(P_KEY_CLEAN, &[k]), atom(P_DOOR_LOCKED, &[d])],
                    add: vec![atom(P_DOOR_UNLOCKED, &[d])],
                    del: vec![atom(P_DOOR_LOCKED, &[d])],
                },
            });
            vec![atom(P_DOOR_UNLOCKED, &[d])]
        }
        Motif::B => {
            let d = ConceptId(base_id);
            let t = ConceptId(base_id + 1);
            let b = ConceptId(base_id + 2);
            anchor = atom(P_DOOR_UNLOCKED, &[d]);
            init.insert(anchor.clone());
            init.insert(atom(P_TOOL_STORED, &[t, d]));
            init.insert(atom(P_BENCH_FREE, &[b]));
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.extract,
                    args: vec![t, d],
                    pre: vec![atom(P_DOOR_UNLOCKED, &[d]), atom(P_TOOL_STORED, &[t, d])],
                    add: vec![atom(P_TOOL_HELD, &[t])],
                    del: vec![atom(P_TOOL_STORED, &[t, d])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.calibrate,
                    args: vec![t],
                    pre: vec![atom(P_TOOL_HELD, &[t])],
                    add: vec![atom(P_TOOL_CAL, &[t])],
                    del: vec![],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.mount,
                    args: vec![t, b],
                    pre: vec![atom(P_TOOL_CAL, &[t]), atom(P_BENCH_FREE, &[b])],
                    add: vec![atom(P_MOUNTED, &[t, b]), atom(P_STAGE1_READY, &[b])],
                    del: vec![atom(P_BENCH_FREE, &[b])],
                },
            });
            vec![atom(P_MOUNTED, &[t, b]), atom(P_STAGE1_READY, &[b])]
        }
        Motif::C => {
            let b = ConceptId(base_id);
            let p = ConceptId(base_id + 1);
            let m = ConceptId(base_id + 2);
            let t = ConceptId(base_id + 3);
            anchor = atom(P_MOUNTED, &[t, b]);
            init.insert(anchor.clone());
            init.insert(atom(P_PORT_OPEN, &[p]));
            init.insert(atom(P_MOD_READY, &[m]));
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.wire,
                    args: vec![b, p],
                    pre: vec![atom(P_MOUNTED, &[t, b]), atom(P_PORT_OPEN, &[p])],
                    add: vec![atom(P_WIRED, &[p])],
                    del: vec![atom(P_PORT_OPEN, &[p])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.energize,
                    args: vec![p],
                    pre: vec![atom(P_WIRED, &[p])],
                    add: vec![atom(P_POWERED, &[p])],
                    del: vec![],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.sync,
                    args: vec![p, m],
                    pre: vec![atom(P_POWERED, &[p]), atom(P_MOD_READY, &[m])],
                    add: vec![atom(P_SYNCED, &[m])],
                    del: vec![atom(P_MOD_READY, &[m])],
                },
            });
            vec![atom(P_SYNCED, &[m])]
        }
        Motif::D => {
            let m = ConceptId(base_id);
            let s = ConceptId(base_id + 1);
            anchor = atom(P_SYNCED, &[m]);
            init.insert(anchor.clone());
            init.insert(atom(P_SLOT_EMPTY, &[s]));
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.load,
                    args: vec![m, s],
                    pre: vec![atom(P_SYNCED, &[m]), atom(P_SLOT_EMPTY, &[s])],
                    add: vec![atom(P_LOADED, &[s])],
                    del: vec![atom(P_SLOT_EMPTY, &[s])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.verify,
                    args: vec![s],
                    pre: vec![atom(P_LOADED, &[s])],
                    add: vec![atom(P_VERIFIED, &[s])],
                    del: vec![],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.seal,
                    args: vec![s],
                    pre: vec![atom(P_VERIFIED, &[s])],
                    add: vec![atom(P_SEALED, &[s]), atom(P_CERTIFIED, &[s])],
                    del: vec![atom(P_VERIFIED, &[s])],
                },
            });
            vec![atom(P_SEALED, &[s]), atom(P_CERTIFIED, &[s])]
        }
    };

    push_distractors(&mut ops, anchor, base_id + 10, distractors);
    TaskInstance { init, goal, ops }
}

/// Builds a 6-step compositional task (Tier 2): `A -> B` or `C -> D`.
/// Only the final step produces the goal atoms (no intermediate goal breadcrumbs).
fn build_tier2_task(
    base_id: u32,
    kind: Tier2Kind,
    distractors: usize,
    acts: &PrimitiveActions,
) -> TaskInstance {
    let mut init = BTreeSet::new();
    let mut ops = Vec::new();
    let anchor;

    let goal = match kind {
        Tier2Kind::AB => {
            let r = ConceptId(base_id);
            let k = ConceptId(base_id + 1);
            let d = ConceptId(base_id + 2);
            let t = ConceptId(base_id + 3);
            let b = ConceptId(base_id + 4);
            anchor = atom(P_KEY_AT, &[k, r]);
            init.insert(anchor.clone());
            init.insert(atom(P_DOOR_LOCKED, &[d]));
            init.insert(atom(P_TOOL_STORED, &[t, d]));
            init.insert(atom(P_BENCH_FREE, &[b]));

            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.fetch,
                    args: vec![k, r],
                    pre: vec![atom(P_KEY_AT, &[k, r])],
                    add: vec![atom(P_KEY_HELD, &[k])],
                    del: vec![atom(P_KEY_AT, &[k, r])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.clean,
                    args: vec![k],
                    pre: vec![atom(P_KEY_HELD, &[k])],
                    add: vec![atom(P_KEY_CLEAN, &[k])],
                    del: vec![],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.unlock,
                    args: vec![k, d],
                    pre: vec![atom(P_KEY_CLEAN, &[k]), atom(P_DOOR_LOCKED, &[d])],
                    add: vec![atom(P_DOOR_UNLOCKED, &[d])],
                    del: vec![atom(P_DOOR_LOCKED, &[d])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.extract,
                    args: vec![t, d],
                    pre: vec![atom(P_DOOR_UNLOCKED, &[d]), atom(P_TOOL_STORED, &[t, d])],
                    add: vec![atom(P_TOOL_HELD, &[t])],
                    del: vec![atom(P_TOOL_STORED, &[t, d])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.calibrate,
                    args: vec![t],
                    pre: vec![atom(P_TOOL_HELD, &[t])],
                    add: vec![atom(P_TOOL_CAL, &[t])],
                    del: vec![],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.mount,
                    args: vec![t, b],
                    pre: vec![atom(P_TOOL_CAL, &[t]), atom(P_BENCH_FREE, &[b])],
                    add: vec![atom(P_MOUNTED, &[t, b]), atom(P_STAGE1_READY, &[b])],
                    del: vec![atom(P_BENCH_FREE, &[b])],
                },
            });
            vec![atom(P_MOUNTED, &[t, b]), atom(P_STAGE1_READY, &[b])]
        }
        Tier2Kind::CD => {
            let t = ConceptId(base_id);
            let b = ConceptId(base_id + 1);
            let p = ConceptId(base_id + 2);
            let m = ConceptId(base_id + 3);
            let s = ConceptId(base_id + 4);
            anchor = atom(P_MOUNTED, &[t, b]);
            init.insert(anchor.clone());
            init.insert(atom(P_PORT_OPEN, &[p]));
            init.insert(atom(P_MOD_READY, &[m]));
            init.insert(atom(P_SLOT_EMPTY, &[s]));

            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.wire,
                    args: vec![b, p],
                    pre: vec![atom(P_MOUNTED, &[t, b]), atom(P_PORT_OPEN, &[p])],
                    add: vec![atom(P_WIRED, &[p])],
                    del: vec![atom(P_PORT_OPEN, &[p])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.energize,
                    args: vec![p],
                    pre: vec![atom(P_WIRED, &[p])],
                    add: vec![atom(P_POWERED, &[p])],
                    del: vec![],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.sync,
                    args: vec![p, m],
                    pre: vec![atom(P_POWERED, &[p]), atom(P_MOD_READY, &[m])],
                    add: vec![atom(P_SYNCED, &[m])],
                    del: vec![atom(P_MOD_READY, &[m])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.load,
                    args: vec![m, s],
                    pre: vec![atom(P_SYNCED, &[m]), atom(P_SLOT_EMPTY, &[s])],
                    add: vec![atom(P_LOADED, &[s])],
                    del: vec![atom(P_SLOT_EMPTY, &[s])],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.verify,
                    args: vec![s],
                    pre: vec![atom(P_LOADED, &[s])],
                    add: vec![atom(P_VERIFIED, &[s])],
                    del: vec![],
                },
            });
            ops.push(PrimitiveOp {
                step: GroundedActionStep {
                    action_kind: acts.seal,
                    args: vec![s],
                    pre: vec![atom(P_VERIFIED, &[s])],
                    add: vec![atom(P_SEALED, &[s]), atom(P_CERTIFIED, &[s])],
                    del: vec![atom(P_VERIFIED, &[s])],
                },
            });
            vec![atom(P_SEALED, &[s]), atom(P_CERTIFIED, &[s])]
        }
    };

    push_distractors(&mut ops, anchor, base_id + 10, distractors);
    TaskInstance { init, goal, ops }
}

/// Builds a 12-step compositional task (Tier 3): `A -> B -> C -> D`.
/// Only the final step (`seal`) produces the goal atoms.
fn build_tier3_task(base_id: u32, distractors: usize, acts: &PrimitiveActions) -> TaskInstance {
    let r = ConceptId(base_id);
    let k = ConceptId(base_id + 1);
    let d = ConceptId(base_id + 2);
    let t = ConceptId(base_id + 3);
    let b = ConceptId(base_id + 4);
    let p = ConceptId(base_id + 5);
    let m = ConceptId(base_id + 6);
    let s = ConceptId(base_id + 7);

    let mut init = BTreeSet::new();
    let anchor = atom(P_KEY_AT, &[k, r]);
    init.insert(anchor.clone());
    init.insert(atom(P_DOOR_LOCKED, &[d]));
    init.insert(atom(P_TOOL_STORED, &[t, d]));
    init.insert(atom(P_BENCH_FREE, &[b]));
    init.insert(atom(P_PORT_OPEN, &[p]));
    init.insert(atom(P_MOD_READY, &[m]));
    init.insert(atom(P_SLOT_EMPTY, &[s]));

    let mut ops = vec![
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.fetch,
                args: vec![k, r],
                pre: vec![atom(P_KEY_AT, &[k, r])],
                add: vec![atom(P_KEY_HELD, &[k])],
                del: vec![atom(P_KEY_AT, &[k, r])],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.clean,
                args: vec![k],
                pre: vec![atom(P_KEY_HELD, &[k])],
                add: vec![atom(P_KEY_CLEAN, &[k])],
                del: vec![],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.unlock,
                args: vec![k, d],
                pre: vec![atom(P_KEY_CLEAN, &[k]), atom(P_DOOR_LOCKED, &[d])],
                add: vec![atom(P_DOOR_UNLOCKED, &[d])],
                del: vec![atom(P_DOOR_LOCKED, &[d])],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.extract,
                args: vec![t, d],
                pre: vec![atom(P_DOOR_UNLOCKED, &[d]), atom(P_TOOL_STORED, &[t, d])],
                add: vec![atom(P_TOOL_HELD, &[t])],
                del: vec![atom(P_TOOL_STORED, &[t, d])],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.calibrate,
                args: vec![t],
                pre: vec![atom(P_TOOL_HELD, &[t])],
                add: vec![atom(P_TOOL_CAL, &[t])],
                del: vec![],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.mount,
                args: vec![t, b],
                pre: vec![atom(P_TOOL_CAL, &[t]), atom(P_BENCH_FREE, &[b])],
                add: vec![atom(P_MOUNTED, &[t, b]), atom(P_STAGE1_READY, &[b])],
                del: vec![atom(P_BENCH_FREE, &[b])],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.wire,
                args: vec![b, p],
                pre: vec![atom(P_MOUNTED, &[t, b]), atom(P_PORT_OPEN, &[p])],
                add: vec![atom(P_WIRED, &[p])],
                del: vec![atom(P_PORT_OPEN, &[p])],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.energize,
                args: vec![p],
                pre: vec![atom(P_WIRED, &[p])],
                add: vec![atom(P_POWERED, &[p])],
                del: vec![],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.sync,
                args: vec![p, m],
                pre: vec![atom(P_POWERED, &[p]), atom(P_MOD_READY, &[m])],
                add: vec![atom(P_SYNCED, &[m])],
                del: vec![atom(P_MOD_READY, &[m])],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.load,
                args: vec![m, s],
                pre: vec![atom(P_SYNCED, &[m]), atom(P_SLOT_EMPTY, &[s])],
                add: vec![atom(P_LOADED, &[s])],
                del: vec![atom(P_SLOT_EMPTY, &[s])],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.verify,
                args: vec![s],
                pre: vec![atom(P_LOADED, &[s])],
                add: vec![atom(P_VERIFIED, &[s])],
                del: vec![],
            },
        },
        PrimitiveOp {
            step: GroundedActionStep {
                action_kind: acts.seal,
                args: vec![s],
                pre: vec![atom(P_VERIFIED, &[s])],
                add: vec![atom(P_SEALED, &[s]), atom(P_CERTIFIED, &[s])],
                del: vec![atom(P_VERIFIED, &[s])],
            },
        },
    ];
    push_distractors(&mut ops, anchor, base_id + 12, distractors);
    let goal = vec![atom(P_SEALED, &[s]), atom(P_CERTIFIED, &[s])];
    TaskInstance { init, goal, ops }
}

fn eval_suite(
    tier: u8,
    tasks: &[TaskInstance],
    mut skill_lib: Option<&mut ConceptProgramLibrary>,
    max_nodes: usize,
    eta: f32,
    epoch: u64,
) -> TierMetrics {
    let mut solved = 0usize;
    let mut nodes_sum = 0usize;
    let mut skills_sum = 0usize;
    let mut depth_sum = 0usize;

    for task in tasks {
        let out = plan_symbolic_task(
            &task.init,
            &task.goal,
            &task.ops,
            skill_lib.as_deref_mut(),
            max_nodes,
            eta,
            epoch,
        );
        if out.solved {
            solved += 1;
            skills_sum += out.skill_invocations;
            depth_sum += out.actions.len();
        }
        nodes_sum += out.nodes_expanded;
    }

    let n = tasks.len().max(1) as f32;
    let solved_f = solved.max(1) as f32;
    TierMetrics {
        tier,
        tasks: tasks.len(),
        solved,
        solve_rate: solved as f32 / n,
        mean_nodes_expanded: nodes_sum as f32 / n,
        mean_skill_invocations: if solved > 0 {
            skills_sum as f32 / solved_f
        } else {
            0.0
        },
        mean_plan_depth: if solved > 0 {
            depth_sum as f32 / solved_f
        } else {
            0.0
        },
    }
}

fn build_eval_suites(
    tasks_per_tier: usize,
    distractors_t12: usize,
    distractors_t3: usize,
    acts: &PrimitiveActions,
) -> (Vec<TaskInstance>, Vec<TaskInstance>, Vec<TaskInstance>) {
    let motifs = [Motif::A, Motif::B, Motif::C, Motif::D];
    let eval_t1: Vec<TaskInstance> = (0..tasks_per_tier)
        .map(|i| {
            build_tier1_task(
                50_000 + (i as u32) * 32,
                motifs[i % motifs.len()],
                distractors_t12,
                acts,
            )
        })
        .collect();
    let eval_t2: Vec<TaskInstance> = (0..tasks_per_tier)
        .map(|i| {
            let kind = if i % 2 == 0 {
                Tier2Kind::AB
            } else {
                Tier2Kind::CD
            };
            build_tier2_task(60_000 + (i as u32) * 32, kind, distractors_t12, acts)
        })
        .collect();
    let eval_t3: Vec<TaskInstance> = (0..tasks_per_tier)
        .map(|i| build_tier3_task(70_000 + (i as u32) * 32, distractors_t3, acts))
        .collect();
    (eval_t1, eval_t2, eval_t3)
}

fn run_noise_probe(seed: u64) -> NoiseProbeReport {
    let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
    let traces_tested = 20usize;
    let mut traces = Vec::with_capacity(traces_tested);
    for i in 0..traces_tested {
        let mut tr = Vec::with_capacity(3);
        let base_e = NOISE_ENT_BASE + (i as u32) * 16;
        for step_idx in 0..3u32 {
            let act = ConceptId(NOISE_ACTION_BASE + (i as u32) * 16 + step_idx);
            let p_in = ConceptId(NOISE_PRED_BASE + (i as u32) * 16 + step_idx);
            let p_out = ConceptId(NOISE_PRED_BASE + (i as u32) * 16 + step_idx + 1);
            let e = ConceptId(base_e + ((splitmix64(&mut rng) % 4) as u32));
            tr.push(GroundedActionStep {
                action_kind: act,
                args: vec![e],
                pre: vec![atom(p_in, &[e])],
                add: vec![atom(p_out, &[e])],
                del: vec![],
            });
        }
        traces.push(tr);
    }

    let mut lib = ConceptProgramLibrary::default();
    let junk_concepts_minted = lib.extract_common_subskills_in_sleep(&traces, 1);
    NoiseProbeReport {
        traces_tested,
        junk_concepts_minted,
        passed: junk_concepts_minted == 0,
    }
}

fn insert_named_concept(mem: &mut AssociativeMemory, label: &str, lang: &LanguageTag, seed: u64) -> ConceptId {
    let cid = mem
        .insert_concept(
            SemanticCategory::Action,
            PartOfSpeech::Verb,
            None,
            deterministic_unit_vec(seed, 16),
            None,
            1,
        )
        .unwrap_or(ConceptId(0));
    mem.bind_lexeme_hebbian(label, lang.clone(), cid, 0.95);
    cid
}

fn insert_nameless_concept(mem: &mut AssociativeMemory, seed: u64) -> ConceptId {
    mem.insert_concept(
        SemanticCategory::Abstract,
        PartOfSpeech::Noun,
        None,
        deterministic_unit_vec(seed, 16),
        None,
        1,
    )
    .unwrap_or(ConceptId(0))
}

fn run_thought_ir_probe_on_memory(
    mem: &mut AssociativeMemory,
    lang: &LanguageTag,
    target_l2_cid: Option<ConceptId>,
) -> ThoughtIrUnfoldingProbeReport {
    let (l2_cid, organic_l2_used) = if let Some(cid) = target_l2_cid {
        (cid, true)
    } else {
        // Fallback synthetic probe if no organic L2 was minted.
        let fetch = insert_named_concept(mem, "fetch_fb", lang, 101);
        let clean = insert_named_concept(mem, "clean_fb", lang, 102);
        let l1_a = insert_nameless_concept(mem, 201);
        mem.learn_relation_with_source(l1_a, SemanticRelationKind::DependsOn, fetch, 0.9, 1, RelationSource::HumanDirect);
        mem.learn_relation_with_source(l1_a, SemanticRelationKind::DependsOn, clean, 0.9, 1, RelationSource::HumanDirect);
        let l2 = insert_nameless_concept(mem, 301);
        mem.learn_relation_with_source(l2, SemanticRelationKind::DependsOn, l1_a, 0.9, 2, RelationSource::HumanDirect);
        (l2, false)
    };

    let listener_informed = insert_named_concept(mem, "engineer", lang, 401);
    let listener_uninformed = insert_named_concept(mem, "novice", lang, 402);

    let node_has_leak = |n: &ThoughtNode| -> bool {
        ThoughtIR {
            nodes: vec![n.clone()],
            ..ThoughtIR::default()
        }
        .has_raw_unnamed_id_leak()
    };

    // 1. Before naming L2: full recursive unfolding with zero raw unnamed ID leaks.
    let pre_node = {
        let resolver = MemoryTomUnfoldResolver::new(mem);
        unfold_concept_for_listener(l2_cid, lang, None, &resolver, DEFAULT_UNFOLD_MAX_DEPTH)
    };
    let pre_naming_nodes = pre_node.node_count();
    let pre_naming_raw_id_leaks = usize::from(node_has_leak(&pre_node));
    let pre_naming_sexpr = pre_node.to_sexpr();

    // 2. After teaching a name for L2 and recording ToM listener knowledge.
    mem.bind_lexeme_hebbian("stage_transfer", lang.clone(), l2_cid, 0.95);
    mem.epistemic_state_mut()
        .record_agent_knows_concept(listener_informed, l2_cid);
    mem.epistemic_state_mut()
        .record_agent_lacks_concept(listener_uninformed, l2_cid);

    let (post_inf, post_uninf) = {
        let resolver = MemoryTomUnfoldResolver::new(mem);
        (
            unfold_concept_for_listener(
                l2_cid,
                lang,
                Some(listener_informed),
                &resolver,
                DEFAULT_UNFOLD_MAX_DEPTH,
            ),
            unfold_concept_for_listener(
                l2_cid,
                lang,
                Some(listener_uninformed),
                &resolver,
                DEFAULT_UNFOLD_MAX_DEPTH,
            ),
        )
    };

    let post_naming_informed_nodes = post_inf.node_count();
    let post_naming_uninformed_nodes = post_uninf.node_count();
    let leaks = pre_naming_raw_id_leaks
        + usize::from(node_has_leak(&post_inf))
        + usize::from(node_has_leak(&post_uninf));
    let compression_ratio = if pre_naming_nodes > 0 {
        1.0 - (post_naming_informed_nodes as f32 / pre_naming_nodes as f32)
    } else {
        0.0
    };
    let tom_differentiated = post_naming_uninformed_nodes > post_naming_informed_nodes;
    let passed = leaks == 0 && compression_ratio >= 0.50 && tom_differentiated;

    ThoughtIrUnfoldingProbeReport {
        organic_l2_used,
        pre_naming_raw_id_leaks: leaks,
        pre_naming_nodes,
        post_naming_informed_nodes,
        post_naming_uninformed_nodes,
        compression_ratio,
        tom_differentiated,
        pre_naming_sexpr,
        post_naming_informed_sexpr: post_inf.to_sexpr(),
        post_naming_uninformed_sexpr: post_uninf.to_sexpr(),
        passed,
    }
}

fn run_cbor_probe(
    mem: &AssociativeMemory,
    acts: &PrimitiveActions,
    seed: u64,
    max_nodes: usize,
    tasks_per_tier: usize,
    distractors_t12: usize,
    distractors_t3: usize,
) -> CborPersistenceProbeReport {
    let skills_before = mem.concept_programs().procedural_skill_count();

    let path = std::env::temp_dir().join(format!(
        "neuroaxis_m125_5_cbor_{}_{}.cbor",
        std::process::id(),
        seed
    ));
    let roundtrip_ok = if mem.save_cbor(&path).is_ok() {
        let loaded = AssociativeMemory::load_cbor(&path);
        let _ = std::fs::remove_file(&path);
        if let Ok(mut loaded_mem) = loaded {
            let skills_after = loaded_mem.concept_programs().procedural_skill_count();
            let eta = loaded_mem.concept_programs().deliberation_cost_eta;
            let eval_t2: Vec<TaskInstance> = (0..tasks_per_tier)
                .map(|i| {
                    let kind = if i % 2 == 0 {
                        Tier2Kind::AB
                    } else {
                        Tier2Kind::CD
                    };
                    build_tier2_task(80_000 + (i as u32) * 32, kind, distractors_t12, acts)
                })
                .collect();
            let eval_t3: Vec<TaskInstance> = (0..tasks_per_tier)
                .map(|i| build_tier3_task(85_000 + (i as u32) * 32, distractors_t3, acts))
                .collect();
            let m2 = eval_suite(2, &eval_t2, Some(loaded_mem.concept_programs_mut()), max_nodes, eta, 3);
            let m3 = eval_suite(3, &eval_t3, Some(loaded_mem.concept_programs_mut()), max_nodes, eta, 3);
            let ok = skills_before == skills_after && skills_after > 0;
            return CborPersistenceProbeReport {
                skills_before,
                skills_after,
                reloaded_tier2_solve_rate: m2.solve_rate,
                reloaded_tier3_solve_rate: m3.solve_rate,
                roundtrip_ok: ok,
                passed: ok && m3.solve_rate >= 0.80,
            };
        }
        false
    } else {
        let _ = std::fs::remove_file(&path);
        false
    };

    CborPersistenceProbeReport {
        skills_before,
        skills_after: 0,
        reloaded_tier2_solve_rate: 0.0,
        reloaded_tier3_solve_rate: 0.0,
        roundtrip_ok,
        passed: false,
    }
}

/// Runs the `M125-3` / `M125-5` 3-tier compositional abstraction benchmark and hygiene probes.
pub fn run_abstraction_bench(cfg: &AbstractionBenchConfig) -> AbstractionBenchReport {
    let t0 = Instant::now();
    let distractors_t12 = 8usize;
    let distractors_t3 = 6usize;
    let eta = ConceptProgramLibrary::default().deliberation_cost_eta;
    let lang = LanguageTag::new("en");

    let mut ws_mem = AssociativeMemory::new(16);
    let acts = PrimitiveActions::seed_into(&mut ws_mem, &lang);

    let (eval_t1, eval_t2, eval_t3) =
        build_eval_suites(cfg.tasks_per_tier, distractors_t12, distractors_t3, &acts);

    // 1. Flat (primitive-only) arm
    let flat = ArmMetrics {
        name: "flat_primitive".to_string(),
        tier1: eval_suite(1, &eval_t1, None, cfg.max_nodes, eta, 1),
        tier2: eval_suite(2, &eval_t2, None, cfg.max_nodes, eta, 1),
        tier3: eval_suite(3, &eval_t3, None, cfg.max_nodes, eta, 1),
        skills_count: 0,
        max_abstraction_level: 0,
    };

    // 2. Real Wake-Sleep MDL loop (Wake 1 -> Sleep 1 [L1] -> Wake 2 -> Sleep 2 [L2])
    let motifs = [Motif::A, Motif::B, Motif::C, Motif::D];
    let mut train_idx = 0u32;
    for motif in motifs {
        for _ in 0..cfg.train_tasks_per_motif {
            let task = build_tier1_task(10_000 + train_idx * 32, motif, distractors_t12, &acts);
            let out = plan_symbolic_task(&task.init, &task.goal, &task.ops, None, cfg.max_nodes, eta, 1);
            if out.solved {
                let _ = ws_mem.concept_programs_mut().record_wake_action_trace(out.actions, false);
            }
            train_idx += 1;
        }
    }
    let _sleep1 = ws_mem.consolidate_procedural_skills_mdl(1);

    for i in 0..(cfg.train_tasks_per_motif * 2) {
        let kind = if i % 2 == 0 {
            Tier2Kind::AB
        } else {
            Tier2Kind::CD
        };
        let task = build_tier2_task(20_000 + (i as u32) * 32, kind, distractors_t12, &acts);
        let out = plan_symbolic_task(
            &task.init,
            &task.goal,
            &task.ops,
            Some(ws_mem.concept_programs_mut()),
            cfg.max_nodes,
            eta,
            2,
        );
        if out.solved {
            let _ = ws_mem.concept_programs_mut().record_wake_action_trace(out.actions, false);
        }
    }
    let _sleep2 = ws_mem.consolidate_procedural_skills_mdl(2);

    let ws_max_level = ws_mem.concept_programs().max_procedural_abstraction_level();
    let ws_skills_count = ws_mem.concept_programs().procedural_skill_count();
    let wake_sleep = ArmMetrics {
        name: "wake_sleep_mdl".to_string(),
        tier1: eval_suite(1, &eval_t1, Some(ws_mem.concept_programs_mut()), cfg.max_nodes, eta, 3),
        tier2: eval_suite(2, &eval_t2, Some(ws_mem.concept_programs_mut()), cfg.max_nodes, eta, 3),
        tier3: eval_suite(3, &eval_t3, Some(ws_mem.concept_programs_mut()), cfg.max_nodes, eta, 3),
        skills_count: ws_skills_count,
        max_abstraction_level: ws_max_level,
    };

    // 3. Mandatory hygiene probes (CBOR before ThoughtIR mutates L2's name for ToM test).
    let noise_probe = run_noise_probe(cfg.seed);
    let cbor_probe = run_cbor_probe(
        &ws_mem,
        &acts,
        cfg.seed,
        cfg.max_nodes,
        cfg.tasks_per_tier,
        distractors_t12,
        distractors_t3,
    );
    let organic_l2_cid = ws_mem
        .concept_programs()
        .procedural_skills()
        .find(|s| s.abstraction_level >= 2 && s.concept_id.is_some())
        .and_then(|s| s.concept_id);
    let thought_ir_probe = run_thought_ir_probe_on_memory(&mut ws_mem, &lang, organic_l2_cid);

    let step0_separation_verified = flat.tier1.solve_rate >= 0.99
        && flat.tier2.solve_rate <= 0.01
        && flat.tier3.solve_rate <= 0.01
        && wake_sleep.tier1.solve_rate >= 0.99
        && wake_sleep.tier2.solve_rate >= 0.90;

    let m125_5_gate_passed = wake_sleep.tier1.solve_rate >= 0.99
        && wake_sleep.tier2.solve_rate >= 0.90
        && wake_sleep.tier3.solve_rate >= 0.80
        && wake_sleep.max_abstraction_level >= 2
        && noise_probe.passed
        && thought_ir_probe.passed
        && cbor_probe.passed;

    let recognition_probe = run_recognition_probe(&ws_mem, &eval_t2, &eval_t3, cfg.max_nodes, eta);
    let predicate_invention_probe = run_predicate_invention_probe(cfg.seed);
    let m125_6_gate_passed = recognition_probe.passed && predicate_invention_probe.passed;

    AbstractionBenchReport {
        seed: cfg.seed,
        max_nodes: cfg.max_nodes,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        flat,
        wake_sleep,
        noise_probe,
        thought_ir_probe,
        cbor_probe,
        step0_separation_verified,
        m125_5_gate_passed,
        recognition_probe,
        predicate_invention_probe,
        m125_6_gate_passed,
    }
}

fn run_recognition_probe(
    base_mem: &AssociativeMemory,
    eval_t2: &[TaskInstance],
    eval_t3: &[TaskInstance],
    max_nodes: usize,
    eta: f32,
) -> RecognitionGuidanceProbeReport {
    use crate::scientist::plan_symbolic_task_guided;
    use neuroaxis_core::{DEFAULT_CONCEPT_DIM, ProceduralSkill, SkillArg, SkillStep, SymbolicAtom};

    let mut rec_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let mut lib = base_mem.concept_programs().clone();
    lib.max_skills = 128;

    // Add 50 distractor skills with distinct predicates so the library has >= 50 skills.
    let next_id_start = lib.next_skill_id.max(100);
    for d in 0..50u32 {
        let dp_pre = ConceptId(500_000 + d * 2);
        let dp_add = ConceptId(500_001 + d * 2);
        lib.push_procedural_skill(ProceduralSkill {
            id: next_id_start + d as u64,
            name: format!("m125_6_distractor_{d}"),
            num_params: 1,
            preconditions: vec![SymbolicAtom {
                predicate: dp_pre,
                args: vec![SkillArg::Var(0)],
            }],
            steps: vec![SkillStep {
                action_kind: ConceptId(510_000 + d),
                args: vec![SkillArg::Var(0)],
            }],
            add_effects: vec![SymbolicAtom {
                predicate: dp_add,
                args: vec![SkillArg::Var(0)],
            }],
            del_effects: vec![SymbolicAtom {
                predicate: dp_pre,
                args: vec![SkillArg::Var(0)],
            }],
            stats: Default::default(),
            created_epoch: 1,
            rehearsed: false,
            concept_id: None,
            abstraction_level: 1,
            mdl_gain: 1.0,
            effect_delta_vec: Vec::new(),
        });
    }
    lib.next_skill_id = next_id_start + 50;

    // Every organic skill from Wake-Sleep MDL must already have a populated effect_delta_vec.
    debug_assert!(
        base_mem
            .concept_programs()
            .procedural_skills()
            .all(|sk| sk.effect_delta_vec.len() == base_mem.dim()),
        "organic MDL skills must already populate effect_delta_vec"
    );
    rec_mem.set_concept_programs(lib);
    rec_mem.refresh_skill_effect_delta_vecs();
    let lib = rec_mem.concept_programs().clone();

    let skills_count = lib.procedural_skill_count();
    let top_k = 8usize;
    let total_tasks = eval_t2.len() + eval_t3.len();

    let mut lib_u = lib.clone();
    let mut u_solved = 0usize;
    let mut u_checks = 0usize;
    for task in eval_t2.iter().chain(eval_t3.iter()) {
        let out = plan_symbolic_task(&task.init, &task.goal, &task.ops, Some(&mut lib_u), max_nodes, eta, 4);
        if out.solved {
            u_solved += 1;
        }
        u_checks += out.match_checks;
    }

    let mut lib_g = lib;
    let mut g_solved = 0usize;
    let mut g_checks = 0usize;
    for task in eval_t2.iter().chain(eval_t3.iter()) {
        let out = plan_symbolic_task_guided(
            &task.init,
            &task.goal,
            &task.ops,
            Some(&mut lib_g),
            &rec_mem,
            max_nodes,
            eta,
            top_k,
            4,
        );
        if out.solved {
            g_solved += 1;
        }
        g_checks += out.match_checks;
    }

    let unguided_solve_rate = u_solved as f32 / total_tasks.max(1) as f32;
    let guided_solve_rate = g_solved as f32 / total_tasks.max(1) as f32;
    let match_check_reduction_pct = if u_checks > 0 {
        (1.0 - (g_checks as f32 / u_checks as f32)) * 100.0
    } else {
        0.0
    };
    let passed = skills_count >= 50
        && match_check_reduction_pct >= 30.0
        && guided_solve_rate >= unguided_solve_rate;

    RecognitionGuidanceProbeReport {
        skills_count,
        top_k,
        unguided_solve_rate,
        guided_solve_rate,
        unguided_match_checks: u_checks,
        guided_match_checks: g_checks,
        match_check_reduction_pct,
        passed,
    }
}

fn run_predicate_invention_probe(seed: u64) -> PredicateInventionProbeReport {
    use crate::discourse_planner::build_thought_ir_from_relational_derivation;
    use crate::reasoning::AbstractReasoner;
    use neuroaxis_core::{
        DEFAULT_CONCEPT_DIM, LanguageTag, PartOfSpeech, RelationalMotif, SemanticCategory,
        SemanticRelationKind,
    };
    use neuroaxis_memory::RelationSource;

    let en = LanguageTag::new("en");
    let add_named = |mem: &mut AssociativeMemory, name: &str| -> Option<ConceptId> {
        let emb = neuroaxis_core::deterministic_unit_vec(
            neuroaxis_core::stable_hash(name.as_bytes()) ^ seed,
            DEFAULT_CONCEPT_DIM,
        );
        let cid = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                emb,
                None,
                1,
            )
            .ok()?;
        mem.bind_lexeme_hebbian(name, en.clone(), cid, 0.95);
        Some(cid)
    };

    let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    for i in 0..4 {
        if let (Some(x), Some(y), Some(z), Some(w), Some(u)) = (
            add_named(&mut mem, &format!("px_{i}")),
            add_named(&mut mem, &format!("py_{i}")),
            add_named(&mut mem, &format!("pz_{i}")),
            add_named(&mut mem, &format!("pw_{i}")),
            add_named(&mut mem, &format!("pu_{i}")),
        ) {
            mem.learn_relation_with_source(x, SemanticRelationKind::LocatedIn, y, 0.0, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(y, SemanticRelationKind::PartOf, z, 0.0, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(z, SemanticRelationKind::LocatedIn, w, 0.0, 1, RelationSource::HumanDirect);
            mem.learn_relation_with_source(w, SemanticRelationKind::PartOf, u, 0.0, 1, RelationSource::HumanDirect);
        }
    }
    let mut lizard_id_opt = None;
    if let (Some(warm), Some(mammal), Some(lizard)) = (
        add_named(&mut mem, "warm"),
        add_named(&mut mem, "mammal"),
        add_named(&mut mem, "lizard"),
    ) {
        lizard_id_opt = Some(lizard);
        for name in ["wolf", "fox", "lynx"] {
            if let Some(e) = add_named(&mut mem, name) {
                mem.learn_relation_with_source(e, SemanticRelationKind::HasProperty, warm, 0.0, 1, RelationSource::HumanDirect);
                mem.learn_relation_with_source(e, SemanticRelationKind::Hypernym, mammal, 0.0, 1, RelationSource::HumanDirect);
            }
        }
        mem.learn_relation_with_source(lizard, SemanticRelationKind::HasProperty, warm, 0.0, 1, RelationSource::HumanDirect);
    }

    let invented = AbstractReasoner::invent_relational_abstractions(&mut mem, 2);
    let chain_2hop_invented = invented.iter().any(|a| {
        matches!(
            a.relational_motif,
            Some(RelationalMotif::Chain2Hop {
                rel1: SemanticRelationKind::LocatedIn,
                rel2: SemanticRelationKind::PartOf
            })
        )
    });
    let property_bundle_invented = invented
        .iter()
        .any(|a| matches!(a.relational_motif, Some(RelationalMotif::PropertyBundle { .. })));
    let l2_abs = invented
        .iter()
        .find(|a| matches!(a.relational_motif, Some(RelationalMotif::ComposedChain { .. })))
        .cloned();
    let composed_l2_invented = l2_abs.as_ref().is_some_and(|a| a.abstraction_level >= 2);

    // Test CBOR v4 persistence of relational programs inside unified ConceptProgramLibrary before mutating names for ToM.
    let cbor_path = std::env::temp_dir().join(format!(
        "neuroaxis_m125_6_rel_cbor_{}_{}.cbor",
        std::process::id(),
        seed
    ));
    let cbor_roundtrip_ok = if mem.save_cbor(&cbor_path).is_ok() {
        let loaded = AssociativeMemory::load_cbor(&cbor_path);
        let _ = std::fs::remove_file(&cbor_path);
        loaded.is_ok_and(|lm| lm.relational_programs().len() == mem.relational_programs().len())
    } else {
        let _ = std::fs::remove_file(&cbor_path);
        false
    };

    // Unseen entity inference + ThoughtIR pre/post-naming ToM unfolding.
    let mut unseen_inferred = false;
    let mut raw_id_leaks = 0usize;
    let mut tom_differentiated = false;
    if let (Some(l2), Some(ux), Some(uy), Some(uz), Some(uw), Some(uu)) = (
        l2_abs,
        add_named(&mut mem, "unseen_rx"),
        add_named(&mut mem, "unseen_ry"),
        add_named(&mut mem, "unseen_rz"),
        add_named(&mut mem, "unseen_rw"),
        add_named(&mut mem, "unseen_ru"),
    ) {
        mem.learn_relation_with_source(ux, SemanticRelationKind::LocatedIn, uy, 0.0, 3, RelationSource::HumanDirect);
        mem.learn_relation_with_source(uy, SemanticRelationKind::PartOf, uz, 0.0, 3, RelationSource::HumanDirect);
        mem.learn_relation_with_source(uz, SemanticRelationKind::LocatedIn, uw, 0.0, 3, RelationSource::HumanDirect);
        mem.learn_relation_with_source(uw, SemanticRelationKind::PartOf, uu, 0.0, 3, RelationSource::HumanDirect);
        let derivs = AbstractReasoner::infer_relational_abstractions(&mem, ux);
        if let Some(d) = derivs.iter().find(|d| d.predicate_concept == l2.concept_id) {
            unseen_inferred = d.object == Some(uu);
            let ir_pre = build_thought_ir_from_relational_derivation(&mem, d, &en, None, 3);
            raw_id_leaks += usize::from(ir_pre.has_raw_unnamed_id_leak());

            mem.bind_lexeme_hebbian("deep_nested_in", en.clone(), l2.concept_id, 0.95);
            if let (Some(inf), Some(uninf)) = (
                add_named(&mut mem, "rel_listener_informed"),
                add_named(&mut mem, "rel_listener_uninformed"),
            ) {
                mem.epistemic_state_mut()
                    .record_agent_knows_concept(inf, l2.concept_id);
                mem.epistemic_state_mut()
                    .record_agent_lacks_concept(uninf, l2.concept_id);
                let ir_inf = build_thought_ir_from_relational_derivation(&mem, d, &en, Some(inf), 3);
                let ir_uninf =
                    build_thought_ir_from_relational_derivation(&mem, d, &en, Some(uninf), 3);
                raw_id_leaks += usize::from(ir_inf.has_raw_unnamed_id_leak());
                raw_id_leaks += usize::from(ir_uninf.has_raw_unnamed_id_leak());
                tom_differentiated = ir_uninf.node_count() > ir_inf.node_count();
            }
        }
    }

    // Noise graph control: 0 junk predicates and 0 false derivations.
    let mut noise_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let kinds = [
        SemanticRelationKind::Hypernym,
        SemanticRelationKind::Causes,
        SemanticRelationKind::UsedFor,
        SemanticRelationKind::Similar,
        SemanticRelationKind::Antonym,
    ];
    let mut noise_subjects = Vec::new();
    for i in 0..20usize {
        if let (Some(a), Some(b)) = (
            add_named(&mut noise_mem, &format!("rn_a_{i}")),
            add_named(&mut noise_mem, &format!("rn_b_{i}")),
        ) {
            noise_mem.learn_relation_with_source(
                a,
                kinds[i % kinds.len()],
                b,
                0.0,
                1,
                RelationSource::HumanDirect,
            );
            noise_subjects.push(a);
        }
    }
    let noise_junk_minted = AbstractReasoner::invent_relational_abstractions(&mut noise_mem, 2).len();
    let mut noise_false_derivations = 0usize;
    for s in noise_subjects {
        noise_false_derivations += AbstractReasoner::infer_relational_abstractions(&noise_mem, s).len();
    }

    // Check partial entity on main memory yields 0 false derivations.
    if let Some(lizard_id) = lizard_id_opt {
        noise_false_derivations +=
            AbstractReasoner::infer_relational_abstractions(&mem, lizard_id).len();
    }

    let passed = chain_2hop_invented
        && property_bundle_invented
        && composed_l2_invented
        && unseen_inferred
        && raw_id_leaks == 0
        && tom_differentiated
        && cbor_roundtrip_ok
        && noise_junk_minted == 0
        && noise_false_derivations == 0;

    PredicateInventionProbeReport {
        chain_2hop_invented,
        property_bundle_invented,
        composed_l2_invented,
        unseen_inferred,
        raw_id_leaks,
        tom_differentiated,
        cbor_roundtrip_ok,
        noise_junk_minted,
        noise_false_derivations,
        passed,
    }
}

pub fn print_abstraction_bench_report(report: &AbstractionBenchReport, show_thought_ir: bool) {
    println!(
        "=== M125-3 3-Tier Compositional Abstraction Benchmark (seed={}, max_nodes={}, {:.1} ms) ===",
        report.seed, report.max_nodes, report.elapsed_ms
    );
    for arm in [&report.flat, &report.wake_sleep] {
        println!(
            "  Arm: {:<20} | skills={:<2} max_lvl={}",
            arm.name, arm.skills_count, arm.max_abstraction_level
        );
        for tm in [&arm.tier1, &arm.tier2, &arm.tier3] {
            println!(
                "    Tier {}: solve={:>2}/{:<2} ({:>5.1}%) | mean_nodes={:>6.1} | mean_skills={:>4.2} | mean_depth={:>4.1}",
                tm.tier,
                tm.solved,
                tm.tasks,
                tm.solve_rate * 100.0,
                tm.mean_nodes_expanded,
                tm.mean_skill_invocations,
                tm.mean_plan_depth
            );
        }
    }
    println!(
        "  Noise probe:       {} (traces={}, junk_minted={})",
        if report.noise_probe.passed { "PASS" } else { "FAIL" },
        report.noise_probe.traces_tested,
        report.noise_probe.junk_concepts_minted
    );
    println!(
        "  ThoughtIR probe:   {} (raw_id_leaks={}, pre_nodes={}, post_informed={}, post_uninformed={}, compression={:.1}%, tom_diff={}, organic_l2={})",
        if report.thought_ir_probe.passed { "PASS" } else { "FAIL" },
        report.thought_ir_probe.pre_naming_raw_id_leaks,
        report.thought_ir_probe.pre_naming_nodes,
        report.thought_ir_probe.post_naming_informed_nodes,
        report.thought_ir_probe.post_naming_uninformed_nodes,
        report.thought_ir_probe.compression_ratio * 100.0,
        report.thought_ir_probe.tom_differentiated,
        report.thought_ir_probe.organic_l2_used
    );
    if show_thought_ir {
        println!(
            "    [pre-naming L2]          {}",
            report.thought_ir_probe.pre_naming_sexpr
        );
        println!(
            "    [post-naming informed]   {}",
            report.thought_ir_probe.post_naming_informed_sexpr
        );
        println!(
            "    [post-naming uninformed] {}",
            report.thought_ir_probe.post_naming_uninformed_sexpr
        );
    }
    println!(
        "  CBOR v4 probe:     roundtrip={} (skills={} -> {}, reloaded_t2={:.1}%, reloaded_t3={:.1}%, m125_5_gate={})",
        if report.cbor_probe.roundtrip_ok { "PASS" } else { "FAIL" },
        report.cbor_probe.skills_before,
        report.cbor_probe.skills_after,
        report.cbor_probe.reloaded_tier2_solve_rate * 100.0,
        report.cbor_probe.reloaded_tier3_solve_rate * 100.0,
        if report.cbor_probe.passed { "PASS" } else { "PENDING" }
    );
    println!(
        "  Recognition probe: {} (skills={}, top_k={}, solve={:.1}% -> {:.1}%, match_checks={} -> {}, reduction={:.1}%)",
        if report.recognition_probe.passed { "PASS" } else { "FAIL" },
        report.recognition_probe.skills_count,
        report.recognition_probe.top_k,
        report.recognition_probe.unguided_solve_rate * 100.0,
        report.recognition_probe.guided_solve_rate * 100.0,
        report.recognition_probe.unguided_match_checks,
        report.recognition_probe.guided_match_checks,
        report.recognition_probe.match_check_reduction_pct
    );
    println!(
        "  Predicate probe:   {} (chain2={}, bundle={}, l2={}, unseen={}, leaks={}, tom={}, cbor={}, noise_junk={}, false_deriv={})",
        if report.predicate_invention_probe.passed { "PASS" } else { "FAIL" },
        report.predicate_invention_probe.chain_2hop_invented,
        report.predicate_invention_probe.property_bundle_invented,
        report.predicate_invention_probe.composed_l2_invented,
        report.predicate_invention_probe.unseen_inferred,
        report.predicate_invention_probe.raw_id_leaks,
        report.predicate_invention_probe.tom_differentiated,
        report.predicate_invention_probe.cbor_roundtrip_ok,
        report.predicate_invention_probe.noise_junk_minted,
        report.predicate_invention_probe.noise_false_derivations
    );
    println!(
        "  Step-0 separation: {} | M125-5 target gate: {} | M125-6 target gate: {}",
        if report.step0_separation_verified { "VERIFIED" } else { "FAILED" },
        if report.m125_5_gate_passed { "PASS" } else { "PENDING" },
        if report.m125_6_gate_passed { "PASS" } else { "PENDING" }
    );
}

pub fn print_abstraction_bench_comparison(
    base: &AbstractionBenchReport,
    cur: &AbstractionBenchReport,
) {
    println!("=== Comparison vs Baseline ===");
    for (label, b, c) in [
        ("Wake-Sleep T1", &base.wake_sleep.tier1, &cur.wake_sleep.tier1),
        ("Wake-Sleep T2", &base.wake_sleep.tier2, &cur.wake_sleep.tier2),
        ("Wake-Sleep T3", &base.wake_sleep.tier3, &cur.wake_sleep.tier3),
    ] {
        println!(
            "  {:<14}: {:>5.1}% -> {:>5.1}% ({:>+5.1} pp) | nodes {:>5.1} -> {:>5.1}",
            label,
            b.solve_rate * 100.0,
            c.solve_rate * 100.0,
            (c.solve_rate - b.solve_rate) * 100.0,
            b.mean_nodes_expanded,
            c.mean_nodes_expanded
        );
    }
    println!(
        "  max_abstraction_level: {} -> {}",
        base.wake_sleep.max_abstraction_level, cur.wake_sleep.max_abstraction_level
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m125_5_wake_sleep_mdl_clears_recursive_abstraction_gate() {
        let cfg = AbstractionBenchConfig::default();
        let report = run_abstraction_bench(&cfg);
        assert!(
            report.flat.tier1.solve_rate >= 0.99
                && report.flat.tier2.solve_rate <= 0.01
                && report.flat.tier3.solve_rate <= 0.01,
            "flat baseline should solve T1 and fail T2/T3: T1={:.2} T2={:.2} T3={:.2}",
            report.flat.tier1.solve_rate,
            report.flat.tier2.solve_rate,
            report.flat.tier3.solve_rate,
        );
        assert!(
            report.m125_5_gate_passed,
            "M125-5 gate failed:\nws: T1={:.2} T2={:.2} T3={:.2} (nodes {:.1}/{:.1}/{:.1}, skills={}, max_lvl={})\nnoise={} (junk={})\nthought_ir={} (organic={}, leaks={}, comp={:.2}, tom={})\ncbor={} (t3={:.2})",
            report.wake_sleep.tier1.solve_rate,
            report.wake_sleep.tier2.solve_rate,
            report.wake_sleep.tier3.solve_rate,
            report.wake_sleep.tier1.mean_nodes_expanded,
            report.wake_sleep.tier2.mean_nodes_expanded,
            report.wake_sleep.tier3.mean_nodes_expanded,
            report.wake_sleep.skills_count,
            report.wake_sleep.max_abstraction_level,
            report.noise_probe.passed,
            report.noise_probe.junk_concepts_minted,
            report.thought_ir_probe.passed,
            report.thought_ir_probe.organic_l2_used,
            report.thought_ir_probe.pre_naming_raw_id_leaks,
            report.thought_ir_probe.compression_ratio,
            report.thought_ir_probe.tom_differentiated,
            report.cbor_probe.passed,
            report.cbor_probe.reloaded_tier3_solve_rate,
        );
        assert!(report.thought_ir_probe.organic_l2_used);
    }

    #[test]
    fn m125_3_oracle_l2_solves_tier3_within_budget() {
        let acts = PrimitiveActions::default();
        let mut oracle_lib = ConceptProgramLibrary::default();
        let t2_ab = build_tier2_task(90_000, Tier2Kind::AB, 0, &acts);
        let t2_cd = build_tier2_task(91_000, Tier2Kind::CD, 0, &acts);
        let ab_steps: Vec<GroundedActionStep> = t2_ab.ops.iter().map(|o| o.step.clone()).collect();
        let cd_steps: Vec<GroundedActionStep> = t2_cd.ops.iter().map(|o| o.step.clone()).collect();
        assert!(oracle_lib.compile_trace_to_skill("oracle_l2_ab", &ab_steps, 1).is_some());
        assert!(oracle_lib.compile_trace_to_skill("oracle_l2_cd", &cd_steps, 1).is_some());

        let eval_t3: Vec<TaskInstance> = (0..12)
            .map(|i| build_tier3_task(70_000 + (i as u32) * 32, 6, &acts))
            .collect();
        let eta = oracle_lib.deliberation_cost_eta;
        let m3 = eval_suite(3, &eval_t3, Some(&mut oracle_lib), 250, eta, 2);
        assert!(
            m3.solve_rate >= 0.90,
            "oracle L2 should solve >=90% of Tier-3 at max_nodes=250, got {}/{} (mean_nodes={:.1})",
            m3.solved,
            m3.tasks,
            m3.mean_nodes_expanded
        );
    }

    #[test]
    fn m125_6_full_abstraction_bench_clears_recognition_and_predicate_gates() {
        let cfg = AbstractionBenchConfig::default();
        let report = run_abstraction_bench(&cfg);
        assert!(
            report.m125_6_gate_passed,
            "M125-6 gate failed: recognition={:?} predicate={:?}",
            report.recognition_probe,
            report.predicate_invention_probe
        );
    }
}
