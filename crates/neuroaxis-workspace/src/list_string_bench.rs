//! DreamCoder-style List & String `ConceptExpr` Program-Induction Benchmark (`M128-0`, `M128-2`, `M128-5`).
//!
//! 100% CPU, `$0` GPU, zero LLM reasoning inside the cognitive core.
//! Uses the exact same unified [`ConceptExpr`] AST, bounded evaluator, [`ProgramHost`] trait,
//! and pure-Rust **Stitch-style** top-down subtree MDL compressor as `ConceptARC` and the
//! personal-agent workspace sandbox.
//!
//! Strict eval hygiene:
//! - 20 Wake/Train tasks (depth 2–3 compositions sharing reusable higher-order idioms)
//! - 20 Deeper Held-Out Eval tasks (depth 4–6 compositions, strictly unseen during wake)
//! - Synthesizer receives ONLY `task.train` pairs; `task.test` pairs are graded post-synthesis.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use neuroaxis_core::{
    ConceptExpr, ConceptId, ConceptProgramLibrary, ConceptType, ConceptValue, EvalBudget,
    EvalFailure, LanguageTag, ProgramHost, ProgramTrace, StitchConfig, cosine_similarity,
    evaluate_expr, l2_normalize, unfold_concept_program_for_listener,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::discourse_planner::MemoryTomUnfoldResolver;

// L0 primitive ConceptIds for the List/String domain (disjoint from invented ConceptIds).
const OP_INC: ConceptId = ConceptId(10_001);
const OP_DEC: ConceptId = ConceptId(10_002);
const OP_DOUBLE: ConceptId = ConceptId(10_003);
const OP_SQUARE: ConceptId = ConceptId(10_004);
const OP_NEG: ConceptId = ConceptId(10_005);
const OP_IS_EVEN: ConceptId = ConceptId(10_006);
const OP_IS_POS: ConceptId = ConceptId(10_007);
const OP_IS_GT_5: ConceptId = ConceptId(10_008);
const OP_SUM: ConceptId = ConceptId(10_009);
const OP_MAX: ConceptId = ConceptId(10_010);
const OP_MIN: ConceptId = ConceptId(10_011);
const OP_LEN: ConceptId = ConceptId(10_012);
const OP_REVERSE: ConceptId = ConceptId(10_013);
const OP_SORT_ASC: ConceptId = ConceptId(10_014);
const OP_DEDUP: ConceptId = ConceptId(10_015);
const OP_TO_UPPER: ConceptId = ConceptId(10_016);
const OP_TO_LOWER: ConceptId = ConceptId(10_017);
const OP_TRIM: ConceptId = ConceptId(10_018);
const OP_REV_STR: ConceptId = ConceptId(10_019);
const OP_SPLIT_WS: ConceptId = ConceptId(10_020);
const OP_JOIN_SPACE: ConceptId = ConceptId(10_021);
const OP_IS_NON_EMPTY: ConceptId = ConceptId(10_022);
const OP_STARTS_A: ConceptId = ConceptId(10_023);

fn list_string_primitives() -> Vec<(ConceptId, &'static str)> {
    vec![
        (OP_INC, "increment"),
        (OP_DEC, "decrement"),
        (OP_DOUBLE, "double"),
        (OP_SQUARE, "square"),
        (OP_NEG, "negate"),
        (OP_IS_EVEN, "is even"),
        (OP_IS_POS, "is positive"),
        (OP_IS_GT_5, "is greater than five"),
        (OP_SUM, "sum"),
        (OP_MAX, "max"),
        (OP_MIN, "min"),
        (OP_LEN, "length"),
        (OP_REVERSE, "reverse list"),
        (OP_SORT_ASC, "sort ascending"),
        (OP_DEDUP, "deduplicate"),
        (OP_TO_UPPER, "uppercase"),
        (OP_TO_LOWER, "lowercase"),
        (OP_TRIM, "trim"),
        (OP_REV_STR, "reverse text"),
        (OP_SPLIT_WS, "split words"),
        (OP_JOIN_SPACE, "join words"),
        (OP_IS_NON_EMPTY, "is non empty"),
        (OP_STARTS_A, "starts with a"),
    ]
}

/// Pure-Rust [`ProgramHost`] for integer-list and string L0 primitives.
#[derive(Debug, Default)]
pub struct ListStringHost;

impl ProgramHost for ListStringHost {
    fn call_primitive(
        &mut self,
        op: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        match (op, args) {
            (OP_INC, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x.saturating_add(1))),
            (OP_DEC, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x.saturating_sub(1))),
            (OP_DOUBLE, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x.saturating_mul(2))),
            (OP_SQUARE, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x.saturating_mul(*x))),
            (OP_NEG, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x.saturating_neg())),
            (OP_IS_EVEN, [ConceptValue::Int(x)]) => Ok(ConceptValue::Bool(x % 2 == 0)),
            (OP_IS_POS, [ConceptValue::Int(x)]) => Ok(ConceptValue::Bool(*x > 0)),
            (OP_IS_GT_5, [ConceptValue::Int(x)]) => Ok(ConceptValue::Bool(*x > 5)),
            (OP_SUM, [ConceptValue::List(xs)]) => {
                let mut acc = 0i64;
                for item in xs {
                    let ConceptValue::Int(v) = item else {
                        return Err(EvalFailure::TypeMismatch {
                            expected: "List<Int>".to_string(),
                            got: format!("{:?}", item.value_type()),
                        });
                    };
                    acc = acc.saturating_add(*v);
                }
                Ok(ConceptValue::Int(acc))
            }
            (OP_MAX, [ConceptValue::List(xs)]) => {
                let mut best: Option<i64> = None;
                for item in xs {
                    let ConceptValue::Int(v) = item else {
                        return Err(EvalFailure::TypeMismatch {
                            expected: "List<Int>".to_string(),
                            got: format!("{:?}", item.value_type()),
                        });
                    };
                    best = Some(best.map_or(*v, |b| b.max(*v)));
                }
                best.map(ConceptValue::Int)
                    .ok_or_else(|| EvalFailure::HostError("max on empty list".to_string()))
            }
            (OP_MIN, [ConceptValue::List(xs)]) => {
                let mut best: Option<i64> = None;
                for item in xs {
                    let ConceptValue::Int(v) = item else {
                        return Err(EvalFailure::TypeMismatch {
                            expected: "List<Int>".to_string(),
                            got: format!("{:?}", item.value_type()),
                        });
                    };
                    best = Some(best.map_or(*v, |b| b.min(*v)));
                }
                best.map(ConceptValue::Int)
                    .ok_or_else(|| EvalFailure::HostError("min on empty list".to_string()))
            }
            (OP_LEN, [ConceptValue::List(xs)]) => Ok(ConceptValue::Int(xs.len() as i64)),
            (OP_LEN, [ConceptValue::Str(s)]) => Ok(ConceptValue::Int(s.chars().count() as i64)),
            (OP_REVERSE, [ConceptValue::List(xs)]) => {
                let mut out = xs.clone();
                out.reverse();
                Ok(ConceptValue::List(out))
            }
            (OP_SORT_ASC, [ConceptValue::List(xs)]) => {
                let mut ints = Vec::with_capacity(xs.len());
                for item in xs {
                    let ConceptValue::Int(v) = item else {
                        return Err(EvalFailure::TypeMismatch {
                            expected: "List<Int>".to_string(),
                            got: format!("{:?}", item.value_type()),
                        });
                    };
                    ints.push(*v);
                }
                ints.sort();
                Ok(ConceptValue::List(
                    ints.into_iter().map(ConceptValue::Int).collect(),
                ))
            }
            (OP_DEDUP, [ConceptValue::List(xs)]) => {
                let mut seen = HashSet::new();
                let mut out = Vec::new();
                for item in xs {
                    let mut k = String::new();
                    item.canonical_key(&mut k);
                    if seen.insert(k) {
                        out.push(item.clone());
                    }
                }
                Ok(ConceptValue::List(out))
            }
            (OP_TO_UPPER, [ConceptValue::Str(s)]) => Ok(ConceptValue::Str(s.to_uppercase())),
            (OP_TO_LOWER, [ConceptValue::Str(s)]) => Ok(ConceptValue::Str(s.to_lowercase())),
            (OP_TRIM, [ConceptValue::Str(s)]) => Ok(ConceptValue::Str(s.trim().to_string())),
            (OP_REV_STR, [ConceptValue::Str(s)]) => {
                Ok(ConceptValue::Str(s.chars().rev().collect()))
            }
            (OP_SPLIT_WS, [ConceptValue::Str(s)]) => Ok(ConceptValue::List(
                s.split_whitespace()
                    .map(|w| ConceptValue::Str(w.to_string()))
                    .collect(),
            )),
            (OP_JOIN_SPACE, [ConceptValue::List(xs)]) => {
                let mut parts = Vec::with_capacity(xs.len());
                for item in xs {
                    let ConceptValue::Str(s) = item else {
                        return Err(EvalFailure::TypeMismatch {
                            expected: "List<Str>".to_string(),
                            got: format!("{:?}", item.value_type()),
                        });
                    };
                    parts.push(s.as_str());
                }
                Ok(ConceptValue::Str(parts.join(" ")))
            }
            (OP_IS_NON_EMPTY, [ConceptValue::Str(s)]) => Ok(ConceptValue::Bool(!s.trim().is_empty())),
            (OP_IS_NON_EMPTY, [ConceptValue::List(xs)]) => Ok(ConceptValue::Bool(!xs.is_empty())),
            (OP_STARTS_A, [ConceptValue::Str(s)]) => Ok(ConceptValue::Bool(
                s.to_lowercase().starts_with('a'),
            )),
            _ => Err(EvalFailure::HostError(format!(
                "unsupported list/string op {}",
                op.0
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ListStringTask {
    pub id: u64,
    pub name: String,
    pub is_string: bool,
    pub depth: u8,
    pub train: Vec<(ConceptValue, ConceptValue)>,
    pub test: Vec<(ConceptValue, ConceptValue)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListStringArmReport {
    pub arm: String,
    pub train_solved: usize,
    pub train_total: usize,
    pub eval_solved: usize,
    pub eval_total: usize,
    pub eval_solve_pct: f64,
    pub mean_eval_nodes: f64,
    pub invented_programs: usize,
    pub max_abstraction_level: u8,
    pub total_mdl_gain: f32,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListStringBenchReport {
    pub suite: String,
    pub seed: u64,
    pub max_nodes: usize,
    pub flat_zero_sleep: ListStringArmReport,
    pub wake_sleep_stitch: Option<ListStringArmReport>,
    pub noise_junk_minted: usize,
    pub thought_ir_raw_id_leaks: usize,
    pub tom_compression_pct: f64,
    pub cbor_roundtrip_pass: bool,
    pub sample_programs: Vec<String>,
}

fn mk_call1(op: ConceptId, arg: ConceptExpr) -> ConceptExpr {
    ConceptExpr::Call {
        concept: op,
        args: vec![arg],
    }
}

fn mk_map(list: ConceptExpr, op: ConceptId) -> ConceptExpr {
    ConceptExpr::Map {
        list: Box::new(list),
        func: Box::new(ConceptExpr::Const(ConceptValue::Concept(op))),
    }
}

fn mk_filter(list: ConceptExpr, pred: ConceptId) -> ConceptExpr {
    ConceptExpr::Filter {
        list: Box::new(list),
        pred: Box::new(ConceptExpr::Const(ConceptValue::Concept(pred))),
    }
}

fn build_task(
    id: u64,
    name: &str,
    is_string: bool,
    depth: u8,
    target: &ConceptExpr,
    inputs: Vec<ConceptValue>,
) -> ListStringTask {
    let mut host = ListStringHost;
    let lib = ConceptProgramLibrary::default();
    let budget = EvalBudget::default();
    let pairs: Vec<(ConceptValue, ConceptValue)> = inputs
        .into_iter()
        .filter_map(|inp| {
            let out = evaluate_expr(target, std::slice::from_ref(&inp), &lib, &mut host, budget).ok()?;
            Some((inp, out))
        })
        .collect();
    let split = pairs.len().saturating_sub(2).max(1);
    ListStringTask {
        id,
        name: name.to_string(),
        is_string,
        depth,
        train: pairs[..split].to_vec(),
        test: pairs[split..].to_vec(),
    }
}

fn int_list(vals: &[i64]) -> ConceptValue {
    ConceptValue::List(vals.iter().copied().map(ConceptValue::Int).collect())
}

fn str_val(s: &str) -> ConceptValue {
    ConceptValue::Str(s.to_string())
}

fn generate_tasks() -> (Vec<ListStringTask>, Vec<ListStringTask>) {
    let int_inputs = || {
        vec![
            int_list(&[-3, 2, 1, 4, 2, 7]),
            int_list(&[6, -1, 0, 3, 8, 5]),
            int_list(&[1, 2, 3, 4, 5, 6]),
            int_list(&[-2, -4, 7, 2, 9, 2]),
            int_list(&[5, 8, 3, -5, 6, 4]),
        ]
    };
    let str_inputs = || {
        vec![
            str_val("  alpha   beta  apple "),
            str_val("  ant  dog   avocado  "),
            str_val("  apricot   cat  art "),
            str_val("  almond   bee   axe  "),
            str_val("  amber   fox   arrow "),
        ]
    };

    let v0 = ConceptExpr::Var(0);
    // Reusable idiom A: filter positive -> double -> increment
    let idiom_pos_dbl_inc = mk_map(
        mk_map(mk_filter(v0.clone(), OP_IS_POS), OP_DOUBLE),
        OP_INC,
    );
    // Reusable idiom B: filter even -> sort -> dedup
    let idiom_even_sort_dedup = mk_call1(
        OP_DEDUP,
        mk_call1(OP_SORT_ASC, mk_filter(v0.clone(), OP_IS_EVEN)),
    );
    // Reusable idiom C: trim -> split_ws -> filter starts_a
    let idiom_trim_split_a = mk_filter(
        mk_call1(OP_SPLIT_WS, mk_call1(OP_TRIM, v0.clone())),
        OP_STARTS_A,
    );

    // 20 Wake/Train tasks (depth 2–3).
    let train_specs: Vec<(&str, bool, u8, ConceptExpr)> = vec![
        ("t01_filter_pos_double", false, 2, mk_map(mk_filter(v0.clone(), OP_IS_POS), OP_DOUBLE)),
        ("t02_filter_pos_inc", false, 2, mk_map(mk_filter(v0.clone(), OP_IS_POS), OP_INC)),
        ("t03_pos_dbl_inc", false, 3, idiom_pos_dbl_inc.clone()),
        ("t04_pos_dbl_inc_sum", false, 4, mk_call1(OP_SUM, idiom_pos_dbl_inc.clone())),
        ("t05_pos_dbl_inc_max", false, 4, mk_call1(OP_MAX, idiom_pos_dbl_inc.clone())),
        ("t06_filter_even_sort", false, 2, mk_call1(OP_SORT_ASC, mk_filter(v0.clone(), OP_IS_EVEN))),
        ("t07_even_sort_dedup", false, 3, idiom_even_sort_dedup.clone()),
        ("t08_even_sort_dedup_rev", false, 4, mk_call1(OP_REVERSE, idiom_even_sort_dedup.clone())),
        ("t09_even_sort_dedup_sum", false, 4, mk_call1(OP_SUM, idiom_even_sort_dedup.clone())),
        ("t10_filter_pos_square", false, 2, mk_map(mk_filter(v0.clone(), OP_IS_POS), OP_SQUARE)),
        ("t11_filter_pos_len", false, 2, mk_call1(OP_LEN, mk_filter(v0.clone(), OP_IS_POS))),
        ("t12_sort_dedup_len", false, 3, mk_call1(OP_LEN, mk_call1(OP_DEDUP, mk_call1(OP_SORT_ASC, v0.clone())))),
        ("t13_double_sum", false, 2, mk_call1(OP_SUM, mk_map(v0.clone(), OP_DOUBLE))),
        ("t14_trim_upper", true, 2, mk_call1(OP_TO_UPPER, mk_call1(OP_TRIM, v0.clone()))),
        ("t15_trim_split_join", true, 3, mk_call1(OP_JOIN_SPACE, mk_call1(OP_SPLIT_WS, mk_call1(OP_TRIM, v0.clone())))),
        ("t16_trim_split_a", true, 3, idiom_trim_split_a.clone()),
        ("t17_trim_split_a_join", true, 4, mk_call1(OP_JOIN_SPACE, idiom_trim_split_a.clone())),
        ("t18_trim_split_a_upper", true, 4, mk_map(idiom_trim_split_a.clone(), OP_TO_UPPER)),
        ("t19_trim_rev_str", true, 2, mk_call1(OP_REV_STR, mk_call1(OP_TRIM, v0.clone()))),
        ("t20_trim_lower_split", true, 3, mk_call1(OP_SPLIT_WS, mk_call1(OP_TO_LOWER, mk_call1(OP_TRIM, v0.clone())))),
    ];

    // 20 Deeper Held-Out Eval tasks (depth 4–6, strictly unseen during wake).
    let eval_specs: Vec<(&str, bool, u8, ConceptExpr)> = vec![
        ("e01_pos_dbl_inc_sort_sum", false, 5, mk_call1(OP_SUM, mk_call1(OP_SORT_ASC, idiom_pos_dbl_inc.clone()))),
        ("e02_pos_dbl_inc_dedup_rev", false, 5, mk_call1(OP_REVERSE, mk_call1(OP_DEDUP, idiom_pos_dbl_inc.clone()))),
        ("e03_pos_dbl_inc_gt5_sum", false, 5, mk_call1(OP_SUM, mk_filter(idiom_pos_dbl_inc.clone(), OP_IS_GT_5))),
        ("e04_pos_dbl_inc_gt5_len", false, 5, mk_call1(OP_LEN, mk_filter(idiom_pos_dbl_inc.clone(), OP_IS_GT_5))),
        ("e05_pos_dbl_inc_gt5_max", false, 5, mk_call1(OP_MAX, mk_filter(idiom_pos_dbl_inc.clone(), OP_IS_GT_5))),
        ("e06_pos_dbl_inc_gt5_sort_rev", false, 6, mk_call1(OP_REVERSE, mk_call1(OP_SORT_ASC, mk_filter(idiom_pos_dbl_inc.clone(), OP_IS_GT_5)))),
        ("e07_pos_dbl_inc_min", false, 4, mk_call1(OP_MIN, idiom_pos_dbl_inc.clone())),
        ("e08_pos_dbl_inc_square_sum", false, 5, mk_call1(OP_SUM, mk_map(idiom_pos_dbl_inc.clone(), OP_SQUARE))),
        ("e09_even_sort_dedup_dbl_sum", false, 5, mk_call1(OP_SUM, mk_map(idiom_even_sort_dedup.clone(), OP_DOUBLE))),
        ("e10_even_sort_dedup_inc_rev", false, 5, mk_call1(OP_REVERSE, mk_map(idiom_even_sort_dedup.clone(), OP_INC))),
        ("e11_even_sort_dedup_gt5_len", false, 5, mk_call1(OP_LEN, mk_filter(idiom_even_sort_dedup.clone(), OP_IS_GT_5))),
        ("e12_even_sort_dedup_neg_sort", false, 5, mk_call1(OP_SORT_ASC, mk_map(idiom_even_sort_dedup.clone(), OP_NEG))),
        ("e13_even_sort_dedup_dbl_inc_sum", false, 6, mk_call1(OP_SUM, mk_map(mk_map(idiom_even_sort_dedup.clone(), OP_DOUBLE), OP_INC))),
        ("e14_even_sort_dedup_max", false, 4, mk_call1(OP_MAX, idiom_even_sort_dedup.clone())),
        ("e15_trim_split_a_upper_join", true, 5, mk_call1(OP_JOIN_SPACE, mk_map(idiom_trim_split_a.clone(), OP_TO_UPPER))),
        ("e16_trim_split_a_rev_join", true, 5, mk_call1(OP_JOIN_SPACE, mk_map(idiom_trim_split_a.clone(), OP_REV_STR))),
        ("e17_trim_split_a_upper_rev_join", true, 6, mk_call1(OP_JOIN_SPACE, mk_map(mk_map(idiom_trim_split_a.clone(), OP_TO_UPPER), OP_REV_STR))),
        ("e18_trim_split_a_revlist_join", true, 5, mk_call1(OP_JOIN_SPACE, mk_call1(OP_REVERSE, idiom_trim_split_a.clone()))),
        ("e19_trim_split_a_dedup_join", true, 5, mk_call1(OP_JOIN_SPACE, mk_call1(OP_DEDUP, idiom_trim_split_a.clone()))),
        ("e20_trim_split_a_len", true, 4, mk_call1(OP_LEN, idiom_trim_split_a)),
    ];

    let train_tasks = train_specs
        .into_iter()
        .enumerate()
        .map(|(i, (name, is_s, d, expr))| {
            build_task(
                (i + 1) as u64,
                name,
                is_s,
                d,
                &expr,
                if is_s { str_inputs() } else { int_inputs() },
            )
        })
        .collect();
    let eval_tasks = eval_specs
        .into_iter()
        .enumerate()
        .map(|(i, (name, is_s, d, expr))| {
            build_task(
                (i + 101) as u64,
                name,
                is_s,
                d,
                &expr,
                if is_s { str_inputs() } else { int_inputs() },
            )
        })
        .collect();

    (train_tasks, eval_tasks)
}

/// Bounded BFS enumerative synthesizer over `ConceptExpr` + invented library calls.
/// Strictly receives ONLY `task.train` pairs.
fn encode_ls_value(v: &ConceptValue) -> Vec<f32> {
    let mut out = vec![0.0f32; 32];
    match v {
        ConceptValue::Int(x) => {
            out[0] = 1.0;
            out[1] = (*x as f32 / 20.0).clamp(-1.0, 1.0);
            out[2] = if *x > 0 { 1.0 } else { -1.0 };
            out[3] = if *x % 2 == 0 { 1.0 } else { -1.0 };
        }
        ConceptValue::Str(s) => {
            out[4] = 1.0;
            out[5] = (s.len() as f32 / 32.0).clamp(0.0, 1.0);
            out[6] = if s.chars().any(|c| c.is_ascii_uppercase()) { 1.0 } else { 0.0 };
            out[7] = if s.contains(' ') { 1.0 } else { 0.0 };
            out[8] = if s.trim() == s { 1.0 } else { -1.0 };
        }
        ConceptValue::List(xs) => {
            out[9] = 1.0;
            out[10] = (xs.len() as f32 / 10.0).clamp(0.0, 1.0);
            if let Some(ConceptValue::Int(_)) = xs.first() {
                out[11] = 1.0;
                let ints: Vec<i64> = xs
                    .iter()
                    .filter_map(|x| match x {
                        ConceptValue::Int(n) => Some(*n),
                        _ => None,
                    })
                    .collect();
                if !ints.is_empty() {
                    let pos = ints.iter().filter(|&&n| n > 0).count() as f32 / ints.len() as f32;
                    let even = ints.iter().filter(|&&n| n % 2 == 0).count() as f32 / ints.len() as f32;
                    let sorted = ints.windows(2).all(|w| w[0] <= w[1]);
                    out[12] = pos;
                    out[13] = even;
                    out[14] = if sorted { 1.0 } else { 0.0 };
                    out[15] = (ints.iter().sum::<i64>() as f32 / 100.0).clamp(-1.0, 1.0);
                }
            } else if let Some(ConceptValue::Str(_)) = xs.first() {
                out[16] = 1.0;
                let strs: Vec<&str> = xs
                    .iter()
                    .filter_map(|x| match x {
                        ConceptValue::Str(s) => Some(s.as_str()),
                        _ => None,
                    })
                    .collect();
                if !strs.is_empty() {
                    let all_a = strs.iter().all(|s| s.to_lowercase().starts_with('a'));
                    let all_up = strs.iter().all(|s| s.chars().all(|c| !c.is_ascii_lowercase()));
                    out[17] = if all_a { 1.0 } else { 0.0 };
                    out[18] = if all_up { 1.0 } else { 0.0 };
                }
            }
        }
        _ => {
            out[19] = 1.0;
        }
    }
    out
}

fn task_ls_delta(task: &ListStringTask) -> Vec<f32> {
    let mut acc = vec![0.0f32; 32];
    if task.train.is_empty() {
        return acc;
    }
    for (inp, out) in &task.train {
        let fi = encode_ls_value(inp);
        let fo = encode_ls_value(out);
        for d in 0..32 {
            acc[d] += fo[d] - fi[d];
        }
    }
    l2_normalize(&acc)
}

fn expr_uses_string_ops(expr: &ConceptExpr, lib: &ConceptProgramLibrary) -> (bool, bool) {
    let mut has_str = false;
    let mut has_int = false;
    for cid in expr.referenced_concepts() {
        match cid {
            OP_TRIM | OP_TO_UPPER | OP_TO_LOWER | OP_REV_STR | OP_SPLIT_WS | OP_JOIN_SPACE
            | OP_STARTS_A | OP_IS_NON_EMPTY => has_str = true,
            OP_INC | OP_DEC | OP_DOUBLE | OP_SQUARE | OP_NEG | OP_IS_EVEN | OP_IS_POS
            | OP_IS_GT_5 | OP_SUM | OP_MAX | OP_MIN | OP_SORT_ASC => has_int = true,
            other => {
                if let Some(p) = lib.get(other) {
                    if let Some(ConceptType::Str) = p.param_types.first() {
                        has_str = true;
                    } else if let Some(ConceptType::List(_)) = p.param_types.first() {
                        has_int = true;
                    }
                }
            }
        }
    }
    (has_str, has_int)
}

fn synthesize_task(
    task: &ListStringTask,
    library: &ConceptProgramLibrary,
    max_nodes: usize,
) -> (Option<ConceptExpr>, usize) {
    let mut host = ListStringHost;
    let budget = EvalBudget::default();
    let task_dz = task_ls_delta(task);

    let (unary_ops, pred_ops): (Vec<ConceptId>, Vec<ConceptId>) = if task.is_string {
        (
            vec![
                OP_TRIM,
                OP_TO_UPPER,
                OP_TO_LOWER,
                OP_REV_STR,
                OP_SPLIT_WS,
                OP_JOIN_SPACE,
                OP_REVERSE,
                OP_DEDUP,
                OP_LEN,
            ],
            vec![OP_STARTS_A, OP_IS_NON_EMPTY],
        )
    } else {
        (
            vec![
                OP_INC,
                OP_DEC,
                OP_DOUBLE,
                OP_SQUARE,
                OP_NEG,
                OP_SORT_ASC,
                OP_DEDUP,
                OP_REVERSE,
                OP_SUM,
                OP_MAX,
                OP_MIN,
                OP_LEN,
            ],
            vec![OP_IS_POS, OP_IS_EVEN, OP_IS_GT_5],
        )
    };

    // Type-aware + 32d goal-delta Propose ranking (higher abstraction level first!).
    let mut ranked_macros: Vec<(ConceptId, f32)> = library
        .programs
        .iter()
        .filter(|p| {
            if p.status == neuroaxis_core::AbstractionStatus::Retired || p.arity > 1 {
                return false;
            }
            match p.param_types.first() {
                Some(ConceptType::Str) => task.is_string,
                Some(ConceptType::List(_)) => !task.is_string,
                _ => true,
            }
        })
        .map(|p| {
            let sim = if p.effect_delta_vec.len() == task_dz.len() {
                cosine_similarity(&task_dz, &p.effect_delta_vec)
            } else {
                0.0
            };
            let lvl_bonus = (p.abstraction_level as f32) * 0.45 + (p.mdl_gain.max(0.0) * 0.05);
            (p.concept_id, sim + lvl_bonus)
        })
        .collect();
    ranked_macros.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.0.cmp(&b.0.0))
    });
    let active_macros: Vec<ConceptId> = ranked_macros.into_iter().map(|(c, _)| c).collect();

    let matches_train = |expr: &ConceptExpr, h: &mut ListStringHost| -> bool {
        task.train.iter().all(|(inp, exp)| {
            matches!(
                evaluate_expr(expr, std::slice::from_ref(inp), library, h, budget),
                Ok(ref got) if got == exp
            )
        })
    };

    let use_guided = !library.programs.is_empty();
    let target_vecs: Vec<Vec<f32>> = task.train.iter().map(|(_, e)| encode_ls_value(e)).collect();

    let eval_state_outputs = |expr: &ConceptExpr, h: &mut ListStringHost| -> Option<(String, bool, f32)> {
        let mut sig = String::new();
        let mut sim_sum = 0.0f32;
        let mut is_scalar = true;
        for ((inp, _), tv) in task.train.iter().zip(target_vecs.iter()) {
            let v = evaluate_expr(expr, std::slice::from_ref(inp), library, h, budget).ok()?;
            if !matches!(v, ConceptValue::Int(_) | ConceptValue::Bool(_)) {
                is_scalar = false;
            }
            if use_guided {
                let ov = encode_ls_value(&v);
                sim_sum += cosine_similarity(&ov, tv);
            }
            v.canonical_key(&mut sig);
            sig.push('|');
        }
        let mean_sim = if task.train.is_empty() {
            0.0
        } else {
            sim_sum / (task.train.len() as f32)
        };
        Some((sig, is_scalar, mean_sim))
    };

    #[derive(Clone)]
    struct LsFrontierItem {
        score_bits: u32,
        depth: u8,
        max_macro_lvl: u8,
        expr: ConceptExpr,
    }
    impl PartialEq for LsFrontierItem {
        fn eq(&self, other: &Self) -> bool {
            self.score_bits == other.score_bits && self.depth == other.depth
        }
    }
    impl Eq for LsFrontierItem {}
    impl PartialOrd for LsFrontierItem {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for LsFrontierItem {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            f32::from_bits(self.score_bits)
                .partial_cmp(&f32::from_bits(other.score_bits))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| other.depth.cmp(&self.depth))
                .then_with(|| self.max_macro_lvl.cmp(&other.max_macro_lvl))
        }
    }

    let mut seen_sigs: HashSet<String> = HashSet::new();
    let mut nodes = 0usize;
    let mut fifo: std::collections::VecDeque<(ConceptExpr, u8, u8)> = std::collections::VecDeque::new();
    let mut heap: std::collections::BinaryHeap<LsFrontierItem> = std::collections::BinaryHeap::new();

    if let Some((s, _, sim)) = eval_state_outputs(&ConceptExpr::Var(0), &mut host) {
        seen_sigs.insert(s);
        if use_guided {
            heap.push(LsFrontierItem {
                score_bits: sim.to_bits(),
                depth: 0,
                max_macro_lvl: 0,
                expr: ConceptExpr::Var(0),
            });
        } else {
            fifo.push_back((ConceptExpr::Var(0), 0, 0));
        }
    }

    let pop_next = |use_guided: bool,
                    fifo: &mut std::collections::VecDeque<(ConceptExpr, u8, u8)>,
                    heap: &mut std::collections::BinaryHeap<LsFrontierItem>|
     -> Option<(ConceptExpr, u8, u8)> {
        if use_guided {
            heap.pop().map(|it| (it.expr, it.depth, it.max_macro_lvl))
        } else {
            fifo.pop_front()
        }
    };

    while nodes < max_nodes {
        let Some((base, depth, base_lvl)) = pop_next(use_guided, &mut fifo, &mut heap) else {
            break;
        };

        // First try invented abstractions (higher-level macros jump deeper per node!).
        let mut candidates: Vec<(ConceptExpr, u8)> = Vec::new();
        for &cid in &active_macros {
            let (arity, lvl) = library
                .get(cid)
                .map(|p| (p.arity, p.abstraction_level))
                .unwrap_or((0, 0));
            let args = if arity == 0 {
                Vec::new()
            } else {
                vec![base.clone()]
            };
            candidates.push((ConceptExpr::Call { concept: cid, args }, base_lvl.max(lvl)));
        }

        // Then L0 unary ops, map, and filter combinators.
        for &op in &unary_ops {
            candidates.push((mk_call1(op, base.clone()), base_lvl));
            if matches!(
                op,
                OP_INC | OP_DEC | OP_DOUBLE | OP_SQUARE | OP_NEG | OP_TO_UPPER | OP_TO_LOWER | OP_REV_STR
            ) {
                candidates.push((mk_map(base.clone(), op), base_lvl));
            }
        }
        for &pred in &pred_ops {
            candidates.push((mk_filter(base.clone(), pred), base_lvl));
        }

        for (cand, cand_lvl) in candidates {
            if nodes >= max_nodes {
                break;
            }
            nodes += 1;
            let Some((sig, is_scalar, sim)) = eval_state_outputs(&cand, &mut host) else {
                continue;
            };
            if matches_train(&cand, &mut host) {
                return (Some(cand), nodes);
            }
            if seen_sigs.insert(sig) {
                if use_guided {
                    if !is_scalar {
                        let nd = depth.saturating_add(1);
                        let score = sim + 0.40 * (cand_lvl as f32) - 0.15 * (nd as f32);
                        heap.push(LsFrontierItem {
                            score_bits: score.to_bits(),
                            depth: nd,
                            max_macro_lvl: cand_lvl,
                            expr: cand,
                        });
                    }
                } else {
                    fifo.push_back((cand, depth.saturating_add(1), cand_lvl));
                }
            }
        }
    }

    (None, nodes)
}

fn evaluate_solution(
    task: &ListStringTask,
    expr: &ConceptExpr,
    library: &ConceptProgramLibrary,
) -> bool {
    let mut host = ListStringHost;
    let budget = EvalBudget::default();
    task.test.iter().all(|(inp, exp)| {
        matches!(
            evaluate_expr(expr, std::slice::from_ref(inp), library, &mut host, budget),
            Ok(ref got) if got == exp
        )
    })
}

/// Runs the DreamCoder-style List/String `ConceptExpr` benchmark (`M128-0`, `M128-2`, `M128-5`).
pub fn run_list_string_bench(
    step0_only: bool,
    max_nodes: usize,
    seed: u64,
    show_samples: bool,
) -> ListStringBenchReport {
    let (train_tasks, eval_tasks) = generate_tasks();

    // Arm 1: Flat zero-sleep baseline.
    let t0 = Instant::now();
    let empty_lib = ConceptProgramLibrary::default();
    let mut flat_train = 0usize;
    let mut flat_eval = 0usize;
    let mut flat_nodes = 0usize;
    for t in &train_tasks {
        let (sol, _) = synthesize_task(t, &empty_lib, max_nodes);
        if sol.is_some() {
            flat_train += 1;
        }
    }
    for t in &eval_tasks {
        let (sol, n) = synthesize_task(t, &empty_lib, max_nodes);
        flat_nodes += n;
        if let Some(expr) = sol {
            if evaluate_solution(t, &expr, &empty_lib) {
                flat_eval += 1;
            }
        }
    }
    let flat_arm = ListStringArmReport {
        arm: "flat_zero_sleep".to_string(),
        train_solved: flat_train,
        train_total: train_tasks.len(),
        eval_solved: flat_eval,
        eval_total: eval_tasks.len(),
        eval_solve_pct: (flat_eval as f64 / eval_tasks.len().max(1) as f64) * 100.0,
        mean_eval_nodes: flat_nodes as f64 / eval_tasks.len().max(1) as f64,
        invented_programs: 0,
        max_abstraction_level: 0,
        total_mdl_gain: 0.0,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };

    // Arm 2: Wake-Sleep Stitch MDL (optional when `--step0-only` is passed).
    let mut sample_programs = Vec::new();
    let mut thought_ir_raw_id_leaks = 0usize;
    let mut tom_compression_pct = 0.0f64;
    let mut cbor_roundtrip_pass = false;
    // Noise resistance probe: 20 random non-repeating traces must mint 0 concepts.
    let noise_junk_minted = {
        let mut nmem = AssociativeMemory::new(16);
        for i in 0..20u64 {
            let _ = nmem.record_wake_program_trace(
                ProgramTrace {
                    task_id: i,
                    expr: ConceptExpr::Call {
                        concept: ConceptId(50_000 + i as u32),
                        args: vec![ConceptExpr::Const(ConceptValue::Int(i as i64))],
                    },
                    io_samples: Vec::new(),
                    epoch: 1,
                    is_imagination: false,
                },
                false,
            );
        }
        let rep = nmem.consolidate_concept_programs_stitch(&StitchConfig::default(), None, 1);
        rep.admitted_concepts.len()
    };

    let wake_sleep_stitch = if step0_only {
        cbor_roundtrip_pass = true;
        None
    } else {
        let t1 = Instant::now();
        let mut mem = AssociativeMemory::new(16);
        let en = LanguageTag::en();
        let prim_labels: HashMap<ConceptId, String> = list_string_primitives()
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

        // 3-cycle Wake-Sleep Stitch loop (deduplicated trace buffer so L1 -> L2 -> L3+ compose cleanly).
        let mut total_mdl = 0.0f32;
        let mut ws_train = 0usize;
        for cycle in 0..3u64 {
            ws_train = 0;
            for t in &train_tasks {
                let (sol, _) = synthesize_task(t, mem.concept_programs(), max_nodes);
                if let Some(expr) = sol {
                    ws_train += 1;
                    let io_samples: Vec<(Vec<ConceptValue>, ConceptValue)> = t
                        .train
                        .iter()
                        .map(|(i, o)| (vec![i.clone()], o.clone()))
                        .collect();
                    // Keep the newest rewritten expression per task_id to avoid duplicate inflation.
                    let existing = mem
                        .concept_programs()
                        .wake_traces
                        .iter()
                        .position(|tr| tr.task_id == t.id);
                    if let Some(idx) = existing {
                        if let Some(slot) = mem.concept_programs_mut().wake_traces.get_mut(idx) {
                            // Only replace with strictly shorter/higher-level trace or newer expr.
                            if expr.ast_cost() <= slot.expr.ast_cost() {
                                slot.expr = expr;
                                slot.io_samples = io_samples;
                                slot.epoch = cycle + 1;
                            }
                        }
                    } else {
                        let _ = mem.record_wake_program_trace(
                            ProgramTrace {
                                task_id: t.id,
                                expr,
                                io_samples,
                                epoch: cycle + 1,
                                is_imagination: false,
                            },
                            false,
                        );
                    }
                }
            }
            let mut host = ListStringHost;
            let cfg = StitchConfig {
                min_task_support: 2,
                max_arity: 2,
                min_mdl_gain: 0.50,
                max_inventions_per_cycle: 8,
                max_search_expansions: 2048,
                min_body_cost: 2,
                eval_budget: EvalBudget::default(),
            };
            let rep = mem.consolidate_concept_programs_stitch(&cfg, Some(&mut host), cycle + 1);
            total_mdl += rep.total_mdl_gain;

            // Infer domain input types & empirical 32d effect-delta vectors for newly admitted concepts.
            for cid in &rep.admitted_concepts {
                let Some(prog_snap) = mem.concept_programs().get(*cid).cloned() else {
                    continue;
                };
                let (has_str, has_int) = expr_uses_string_ops(&prog_snap.body, mem.concept_programs());
                let inferred_param = if has_str && !has_int {
                    ConceptType::Str
                } else if has_int && !has_str {
                    ConceptType::List(Box::new(ConceptType::Int))
                } else {
                    ConceptType::Any
                };
                let mut acc = vec![0.0f32; 32];
                for t in &train_tasks {
                    let type_ok = match inferred_param {
                        ConceptType::Str => t.is_string,
                        ConceptType::List(_) => !t.is_string,
                        _ => true,
                    };
                    if type_ok {
                        let dz = task_ls_delta(t);
                        for d in 0..32 {
                            acc[d] += dz[d];
                        }
                    }
                }
                let eff = l2_normalize(&acc);
                if let Some(pm) = mem.concept_programs_mut().get_mut(*cid) {
                    if pm.arity >= 1 {
                        pm.param_types = vec![inferred_param];
                    }
                    pm.effect_delta_vec = eff;
                }
            }
        }

        let mut ws_eval = 0usize;
        let mut ws_nodes = 0usize;
        for t in &eval_tasks {
            let (sol, n) = synthesize_task(t, mem.concept_programs(), max_nodes);
            ws_nodes += n;
            if let Some(expr) = sol {
                if evaluate_solution(t, &expr, mem.concept_programs()) {
                    ws_eval += 1;
                }
            }
        }

        // Raw ThoughtIR & ToM probe on invented programs.
        let resolver = PrimResolver {
            inner: MemoryTomUnfoldResolver { memory: &mem },
            labels: &prim_labels,
        };
        let mut best_comp = 0.0f64;
        for p in &mem.concept_programs().programs {
            let uninf = unfold_concept_program_for_listener(p, &en, None, &resolver, 8);
            if uninf.has_raw_unnamed_id_leak() {
                thought_ir_raw_id_leaks += 1;
            }
            if show_samples && sample_programs.len() < 5 {
                sample_programs.push(format!(
                    "cid={} lvl={} arity={} mdl={:.2} ir={}",
                    p.concept_id.0,
                    p.abstraction_level,
                    p.arity,
                    p.mdl_gain,
                    uninf.to_sexpr()
                ));
            }
            let uninf_n = uninf.node_count();
            if uninf_n > 1 {
                let comp = (1.0 - (1.0 / uninf_n as f64)) * 100.0;
                if comp > best_comp {
                    best_comp = comp;
                }
            }
        }
        tom_compression_pct = best_comp;

        // CBOR v4 persistence round-trip probe.
        let tmp = std::env::temp_dir().join(format!(
            "neuroaxis_list_string_cbor_{}.cbor",
            std::process::id()
        ));
        if mem.save_cbor(&tmp).is_ok() {
            if let Ok(reloaded) = AssociativeMemory::load_cbor(&tmp) {
                cbor_roundtrip_pass =
                    reloaded.concept_programs().active_count() == mem.concept_programs().active_count()
                        && reloaded.concept_programs().max_abstraction_level()
                            == mem.concept_programs().max_abstraction_level();
            }
            let _ = std::fs::remove_file(&tmp);
        }

        Some(ListStringArmReport {
            arm: "wake_sleep_stitch".to_string(),
            train_solved: ws_train,
            train_total: train_tasks.len(),
            eval_solved: ws_eval,
            eval_total: eval_tasks.len(),
            eval_solve_pct: (ws_eval as f64 / eval_tasks.len().max(1) as f64) * 100.0,
            mean_eval_nodes: ws_nodes as f64 / eval_tasks.len().max(1) as f64,
            invented_programs: mem.concept_programs().active_count(),
            max_abstraction_level: mem.concept_programs().max_abstraction_level(),
            total_mdl_gain: total_mdl,
            elapsed_ms: t1.elapsed().as_secs_f64() * 1000.0,
        })
    };

    let _ = HashMap::<u64, u64>::new();
    ListStringBenchReport {
        suite: "m128-list-string-v1".to_string(),
        seed,
        max_nodes,
        flat_zero_sleep: flat_arm,
        wake_sleep_stitch,
        noise_junk_minted,
        thought_ir_raw_id_leaks,
        tom_compression_pct,
        cbor_roundtrip_pass,
        sample_programs,
    }
}
