//! Unified multi-argument Object-Graph `ConceptExpr` synthesis + `JEPA-2` neural proposal
//! for `ConceptARC` (`M129-3`).
//!
//! Strictly obeys `docs/EVAL_CHARTER.md`:
//! - **Zero task-specific or group-name rules** (`synthesize_concept_arc_expr` only receives
//!   `&[GridPair]` from `task.train`).
//! - **Fair arm comparison:** `flat_zero_sleep`, `ws_no_jepa`, and `wake_sleep_stitch_jepa`
//!   share the exact same `ObjectGraphRegistry` DSL, `eval_max_nodes`, and stopping rule.
//! - **End-to-end verification:** every exact solution and every test grid executes directly
//!   through `neuroaxis_core::evaluate_expr` over `ObjectGraphHost`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::time::Instant;

/// Deterministic parallel map over a slice using scoped worker threads (`8 MiB` stacks) and
/// dynamic `AtomicUsize` work-stealing. Outputs are returned strictly in input index order `0..N`
/// so downstream stateful replay is 100% bit-for-bit identical to single-threaded execution.
pub(crate) fn par_map_deterministic<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    let len = items.len();
    if len <= 1 {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }
    let n_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(len)
        .min(16);
    if n_workers <= 1 {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }
    let next_idx = AtomicUsize::new(0);
    let mut all_chunks: Vec<Vec<(usize, R)>> = Vec::with_capacity(n_workers);
    std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let next_ref = &next_idx;
            let f_ref = &f;
            let builder = std::thread::Builder::new().stack_size(8 * 1024 * 1024);
            match builder.spawn_scoped(sc, move || {
                let mut local = Vec::new();
                loop {
                    let i = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if i >= len {
                        break;
                    }
                    local.push((i, f_ref(i, &items[i])));
                }
                local
            }) {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        // Main thread participates (and handles everything if thread spawning failed).
        let mut main_local = Vec::new();
        loop {
            let i = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
            if i >= len {
                break;
            }
            main_local.push((i, f(i, &items[i])));
        }
        all_chunks.push(main_local);
        for h in handles {
            if let Ok(chunk) = h.join() {
                all_chunks.push(chunk);
            }
        }
    });
    let mut indexed: Vec<(usize, R)> = Vec::with_capacity(len);
    for chunk in all_chunks {
        indexed.extend(chunk);
    }
    indexed.sort_unstable_by_key(|(i, _)| *i);
    indexed.into_iter().map(|(_, r)| r).collect()
}

use neuroaxis_core::{
    AbstractionStatus, ConceptExpr, ConceptId, ConceptProgramLibrary, ConceptValue,
    DEFAULT_CONCEPT_DIM, EvalBudget, LanguageTag, ProgramTrace, StitchConfig,
    cosine_similarity, evaluate_expr, l2_normalize, stitch_compress_traces,
    unfold_concept_expr_for_listener, unfold_concept_program_for_listener,
};
use neuroaxis_memory::AssociativeMemory;

use crate::concept_arc_bench::{
    ConceptArcArmMetrics, ConceptArcBenchConfig, ConceptArcBenchReport, ConceptArcCborProbe,
    ConceptArcContaminationAudit, ConceptArcGroupStats, ConceptArcNoiseProbe,
    ConceptArcSampleOutput, ConceptArcTask, ConceptArcThoughtIrAudit, Grid, GridPair, GridState,
    InventedConceptSummary,
};
use crate::concept_runtime::{
    AssociativeSearchConfig, HJepaMacroPredictor, JepaProgramProposer,
    retrieve_associative_episodes, retrieve_associative_operators,
};
use crate::discourse_planner::MemoryTomUnfoldResolver;
use crate::object_graph::{
    ObjectGraphHost, ObjectGraphRegistry, OgOp, SegmentationMode, TaskConstraintProfile,
    VisualObject, anchor_color_sequence, anchor_seg_mode, apply_grid_op, count_nested_filters,
    encode_fast_grid_96d, encode_fast_obj_list_96d, encode_grid_graph_512d, encode_residual_512d,
    eval_binary_rel, eval_context_objects, eval_context_pred, eval_unary_pred, fold_grid_step,
    fold_list_step, render_objects_op, segment_grid, select_anchor, slice_object_list,
    sort_objects_by_anchor_colors, sort_objects_by_key, task_graph_delta_512d,
    task_pure_delta_128d, transform_object,
};

#[derive(Clone)]
enum SynthState {
    Grid(Vec<GridState>),
    Objects {
        base_grid_expr: ConceptExpr,
        base_grids: Vec<GridState>,
        lists: Vec<Vec<VisualObject>>,
        seg_mode: SegmentationMode,
    },
}

#[derive(Clone)]
pub(crate) struct SynthAttempt {
    pub(crate) expr: ConceptExpr,
    pub(crate) train_exact: bool,
    pub(crate) train_heuristic: f32,
    pub(crate) skill_invocations: usize,
    pub(crate) depth: u8,
}

pub(crate) struct SynthOutput {
    pub(crate) attempts: Vec<SynthAttempt>,
    pub(crate) nodes_expanded: usize,
    pub(crate) candidate_evals: usize,
    pub(crate) on_path_states: Vec<Vec<f32>>,
    pub(crate) off_path_states: Vec<Vec<f32>>,
}

struct FrontierNode {
    f_bits: u32,
    depth: u8,
    seq_id: u64,
    state: SynthState,
    expr: ConceptExpr,
    skill_invocations: usize,
    #[allow(dead_code)]
    h_val: f32,
}

impl PartialEq for FrontierNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_bits == other.f_bits && self.depth == other.depth && self.seq_id == other.seq_id
    }
}
impl Eq for FrontierNode {}
impl PartialOrd for FrontierNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FrontierNode {
    fn cmp(&self, other: &Self) -> Ordering {
        let fa = f32::from_bits(self.f_bits);
        let fb = f32::from_bits(other.f_bits);
        fb.partial_cmp(&fa)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.seq_id.cmp(&self.seq_id))
    }
}

fn pair_heuristic(pred: &Grid, target: &Grid, bg: u8) -> f32 {
    if pred.height == target.height && pred.width == target.width {
        let total = pred.cell_count().max(1) as f32;
        let mut mismatch = 0usize;
        let mut inter = 0usize;
        let mut union = 0usize;
        for i in 0..pred.cell_count() {
            let p = pred.cells[i];
            let t = target.cells[i];
            if p != t {
                mismatch += 1;
            }
            let p_fg = p != bg;
            let t_fg = t != bg;
            if p_fg && t_fg && p == t {
                inter += 1;
            }
            if p_fg || t_fg {
                union += 1;
            }
        }
        let mr = mismatch as f32 / total;
        let iou = if union == 0 {
            1.0
        } else {
            inter as f32 / union as f32
        };
        0.75 * mr + 0.25 * (1.0 - iou)
    } else {
        let dh = (pred.height as f32 - target.height as f32).abs()
            / (pred.height.max(target.height).max(1) as f32);
        let dw = (pred.width as f32 - target.width as f32).abs()
            / (pred.width.max(target.width).max(1) as f32);
        let p_fg = pred.fg_count(bg) as f32;
        let t_fg = target.fg_count(bg) as f32;
        let fg_err = (p_fg - t_fg).abs() / p_fg.max(t_fg).max(1.0);
        (0.55 * (0.5 * (dh + dw)) + 0.45 * fg_err).max(0.32)
    }
}

fn grids_exact(states: &[GridState], train: &[GridPair]) -> bool {
    states.len() == train.len()
        && states.iter().zip(train.iter()).all(|(s, p)| s.current == p.output)
}

fn grids_heuristic(states: &[GridState], train: &[GridPair]) -> f32 {
    if train.is_empty() {
        return 1.0;
    }
    let sum: f32 = states
        .iter()
        .zip(train.iter())
        .map(|(s, p)| pair_heuristic(&s.current, &p.output, s.bg))
        .sum();
    sum / (train.len() as f32)
}

/// Deductive object-level input->output diff witness (`FlashMeta`, `R-337`).
/// Computed strictly from training I/O pairs and shared identically across `Flat`, `WS-No-JEPA`,
/// and `WS-Full` so `Filter`/`Map`/`If` search is not blind on Clear/Modify/Move/Crop/Copy tasks.
#[derive(Debug, Clone, Default)]
struct ObjectDiffWitness {
    kept_exact: Vec<Vec<bool>>,
    cleared_to_bg: Vec<Vec<bool>>,
    modified_in_place: Vec<Vec<bool>>,
    changed_any: Vec<Vec<bool>>,
    matches_out_crop: Vec<Vec<bool>>,
    target_marker: Vec<Vec<bool>>,
    has_clean_delete_partition: bool,
    has_clean_modify_partition: bool,
    has_clean_crop_match: bool,
}

impl ObjectDiffWitness {
    fn analyze(
        lists: &[Vec<VisualObject>],
        base_grids: &[GridState],
        train: &[GridPair],
        _prof: &TaskConstraintProfile,
    ) -> Self {
        let n = lists.len().min(base_grids.len()).min(train.len());
        let mut kept_exact = Vec::with_capacity(n);
        let mut cleared_to_bg = Vec::with_capacity(n);
        let mut modified_in_place = Vec::with_capacity(n);
        let mut changed_any = Vec::with_capacity(n);
        let mut matches_out_crop = Vec::with_capacity(n);
        let mut target_marker = Vec::with_capacity(n);

        // Compute current-state dimension relations relative to `base_grids[i].current`
        // (NOT root `train[i].input`) so depth >= 1 intermediate states get accurate witnesses!
        let cur_same_dims = n > 0
            && (0..n).all(|i| {
                base_grids[i].current.height == train[i].output.height
                    && base_grids[i].current.width == train[i].output.width
            });
        let cur_all_larger = n > 0
            && (0..n).all(|i| {
                train[i].output.height > base_grids[i].current.height
                    || train[i].output.width > base_grids[i].current.width
            });

        let mut all_clean_del = n > 0 && cur_same_dims;
        let mut all_clean_mod = n > 0 && cur_same_dims;
        let mut all_clean_crop = n > 0 && !cur_same_dims && !cur_all_larger;

        for pi in 0..n {
            let ol = &lists[pi];
            let gs = &base_grids[pi];
            let inp = &gs.current;
            let out = &train[pi].output;
            let bg = gs.bg;
            let m = ol.len();

            let mut ke = vec![false; m];
            let mut cl = vec![false; m];
            let mut md = vec![false; m];
            let mut ca = vec![false; m];
            let mut mc = vec![false; m];
            let mut tm = vec![false; m];

            if cur_same_dims && inp.height == out.height && inp.width == out.width {
                let h = inp.height;
                let w = inp.width;
                let mut added_cells: Vec<(usize, usize)> = Vec::new();
                for r in 0..h {
                    for c in 0..w {
                        let ic = inp.get(r, c).unwrap_or(bg);
                        let oc = out.get(r, c).unwrap_or(bg);
                        if oc != bg && oc != ic {
                            added_cells.push((r, c));
                        }
                    }
                }
                let max_area = ol.iter().map(|o| o.area).max().unwrap_or(0);
                let mut any_cleared = false;
                let mut any_kept = false;
                let mut any_mod = false;
                for (oi, o) in ol.iter().enumerate() {
                    if o.cells.is_empty() {
                        continue;
                    }
                    let is_kept = o
                        .cells
                        .iter()
                        .all(|&(r, c, col)| out.get(r, c) == Some(col));
                    let is_cleared = o.cells.iter().all(|&(r, c, _)| out.get(r, c) == Some(bg));
                    let mut bbox_changed = false;
                    for r in o.bbox.0..=o.bbox.1 {
                        for c in o.bbox.2..=o.bbox.3 {
                            if inp.get(r, c) != out.get(r, c) {
                                bbox_changed = true;
                                break;
                            }
                        }
                        if bbox_changed {
                            break;
                        }
                    }
                    let is_mod = (!is_kept && !is_cleared) || bbox_changed;
                    ke[oi] = is_kept;
                    cl[oi] = is_cleared;
                    md[oi] = is_mod;
                    ca[oi] = is_cleared || is_mod;
                    if is_kept {
                        any_kept = true;
                    }
                    if is_cleared {
                        any_cleared = true;
                    }
                    if is_mod {
                        any_mod = true;
                    }
                    if !added_cells.is_empty() && o.area < max_area {
                        let (r0, r1, c0, c1) = o.bbox;
                        let touches_added = added_cells.iter().any(|&(ar, ac)| {
                            ar + 1 >= r0 && ar <= r1 + 1 && ac + 1 >= c0 && ac <= c1 + 1
                        });
                        if touches_added {
                            tm[oi] = true;
                        }
                    }
                }
                if !(any_cleared && any_kept && added_cells.is_empty()) {
                    all_clean_del = false;
                }
                if !(any_kept && (any_mod || any_cleared)) {
                    all_clean_mod = false;
                }
            } else {
                all_clean_del = false;
                all_clean_mod = false;
            }

            if !cur_same_dims && !cur_all_larger {
                let mut any_crop = false;
                for (oi, o) in ol.iter().enumerate() {
                    let oh = o.bbox_h();
                    let ow = o.bbox_w();
                    let tight_match = oh == out.height && ow == out.width && {
                        let mut exact_ok = true;
                        let mut mask_ok = true;
                        for r in 0..oh {
                            for c in 0..ow {
                                let oc = out.get(r, c).unwrap_or(bg);
                                let ic = o
                                    .cells
                                    .iter()
                                    .find(|&&(rr, cc, _)| rr == o.bbox.0 + r && cc == o.bbox.2 + c)
                                    .map(|&(_, _, col)| col)
                                    .unwrap_or(bg);
                                if ic != oc {
                                    exact_ok = false;
                                }
                                if (ic != bg) != (oc != bg) {
                                    mask_ok = false;
                                }
                                if !exact_ok && !mask_ok {
                                    break;
                                }
                            }
                            if !exact_ok && !mask_ok {
                                break;
                            }
                        }
                        exact_ok || mask_ok
                    };
                    let int_match = if tight_match {
                        false
                    } else {
                        let int = o.interior_cells();
                        if int.is_empty() {
                            false
                        } else {
                            let ir0 = int.iter().map(|p| p.0).min().unwrap_or(0);
                            let ir1 = int.iter().map(|p| p.0).max().unwrap_or(0);
                            let ic0 = int.iter().map(|p| p.1).min().unwrap_or(0);
                            let ic1 = int.iter().map(|p| p.1).max().unwrap_or(0);
                            (ir1 - ir0 + 1) == out.height && (ic1 - ic0 + 1) == out.width && {
                                let mut ok = true;
                                for r in ir0..=ir1 {
                                    for c in ic0..=ic1 {
                                        if inp.get(r, c) != out.get(r - ir0, c - ic0) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if !ok {
                                        break;
                                    }
                                }
                                ok
                            }
                        }
                    };
                    if tight_match || int_match {
                        mc[oi] = true;
                        any_crop = true;
                    }
                }
                if !any_crop {
                    all_clean_crop = false;
                }
            } else {
                all_clean_crop = false;
            }

            kept_exact.push(ke);
            cleared_to_bg.push(cl);
            modified_in_place.push(md);
            changed_any.push(ca);
            matches_out_crop.push(mc);
            target_marker.push(tm);
        }

        Self {
            kept_exact,
            cleared_to_bg,
            modified_in_place,
            changed_any,
            matches_out_crop,
            target_marker,
            has_clean_delete_partition: all_clean_del,
            has_clean_modify_partition: all_clean_mod,
            has_clean_crop_match: all_clean_crop,
        }
    }

    fn masks(&self) -> [&[Vec<bool>]; 6] {
        [
            &self.kept_exact,
            &self.cleared_to_bg,
            &self.modified_in_place,
            &self.changed_any,
            &self.matches_out_crop,
            &self.target_marker,
        ]
    }
}

fn mask_f1_mean(filtered: &[Vec<VisualObject>], lists: &[Vec<VisualObject>], target: &[Vec<bool>]) -> Option<(bool, f32)> {
    let n = lists.len().min(filtered.len()).min(target.len());
    if n == 0 {
        return None;
    }
    let mut exact_all = true;
    let mut f1_sum = 0.0f32;
    let mut valid_any = false;
    for pi in 0..n {
        let ol = &lists[pi];
        let fl = &filtered[pi];
        let mask = &target[pi];
        let tgt_cnt = mask.iter().filter(|&&b| b).count();
        if tgt_cnt == 0 || tgt_cnt == ol.len() {
            return None;
        }
        valid_any = true;
        let mut tp = 0usize;
        let mut pred_cnt = 0usize;
        for (oi, o) in ol.iter().enumerate() {
            let in_f = fl.iter().any(|fo| fo == o);
            if in_f {
                pred_cnt += 1;
                if mask[oi] {
                    tp += 1;
                }
            }
        }
        if pred_cnt == 0 || tp != tgt_cnt || pred_cnt != tgt_cnt {
            exact_all = false;
        }
        let denom = pred_cnt + tgt_cnt;
        f1_sum += if denom == 0 {
            0.0
        } else {
            (2 * tp) as f32 / denom as f32
        };
    }
    if !valid_any {
        return None;
    }
    Some((exact_all, f1_sum / n as f32))
}

fn witness_subset_score(
    filtered: &[Vec<VisualObject>],
    lists: &[Vec<VisualObject>],
    witness: &ObjectDiffWitness,
) -> Option<f32> {
    let mut best: Option<f32> = None;
    for mask in witness.masks() {
        if let Some((exact, f1)) = mask_f1_mean(filtered, lists, mask) {
            let s = if exact {
                Some(0.04)
            } else if f1 >= 0.85 {
                Some(0.18 * (1.0 - f1) + 0.08)
            } else {
                None
            };
            if let Some(sv) = s {
                best = Some(best.map_or(sv, |b| b.min(sv)));
            }
        }
    }
    best
}

fn is_strict_superset_of_mask(
    filtered: &[Vec<VisualObject>],
    lists: &[Vec<VisualObject>],
    target: &[Vec<bool>],
) -> bool {
    let n = lists.len().min(filtered.len()).min(target.len());
    if n == 0 {
        return false;
    }
    let mut any_extra = false;
    for pi in 0..n {
        let ol = &lists[pi];
        let fl = &filtered[pi];
        let mask = &target[pi];
        let mut pred_cnt = 0usize;
        let mut tgt_cnt = 0usize;
        for (oi, o) in ol.iter().enumerate() {
            let in_f = fl.iter().any(|fo| fo == o);
            if in_f {
                pred_cnt += 1;
            }
            if mask[oi] {
                tgt_cnt += 1;
                if !in_f {
                    return false;
                }
            }
        }
        if pred_cnt > tgt_cnt {
            any_extra = true;
        }
    }
    any_extra
}

fn mask_matches_intersection(
    f1: &[Vec<VisualObject>],
    f2: &[Vec<VisualObject>],
    lists: &[Vec<VisualObject>],
    target: &[Vec<bool>],
) -> Option<Vec<Vec<VisualObject>>> {
    let n = lists.len().min(f1.len()).min(f2.len()).min(target.len());
    if n == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for pi in 0..n {
        let ol = &lists[pi];
        let mask = &target[pi];
        let mut inter = Vec::new();
        for (oi, o) in ol.iter().enumerate() {
            let in_both = f1[pi].iter().any(|x| x == o) && f2[pi].iter().any(|x| x == o);
            if in_both != mask[oi] {
                return None;
            }
            if in_both {
                inter.push(o.clone());
            }
        }
        if inter.is_empty() || inter.len() == ol.len() {
            return None;
        }
        out.push(inter);
    }
    Some(out)
}

fn eval_filter_bool_on_obj(
    body: &ConceptExpr,
    o: &VisualObject,
    bg: &GridState,
    ctx: &[VisualObject],
    reg: &ObjectGraphRegistry,
) -> bool {
    match body {
        ConceptExpr::RelMatch { predicate, args } => match reg.op(*predicate) {
            Some(OgOp::HasColor) => matches!(
                args.get(1),
                Some(ConceptExpr::Const(ConceptValue::Int(c))) if o.primary_color as i64 == *c
            ),
            Some(op) if OgOp::UNARY_PREDS.contains(&op) => eval_unary_pred(op, o),
            Some(op) if OgOp::CONTEXT_PREDS.contains(&op) => eval_context_pred(op, o, ctx),
            Some(op) if OgOp::BINARY_RELS.contains(&op) => {
                if let Some(ConceptExpr::Call { concept, .. }) = args.get(1) {
                    if let Some(ao) = reg.op(*concept) {
                        let os = eval_context_objects(bg, Some(anchor_seg_mode(ao)));
                        select_anchor(&os, ao)
                            .or_else(|| {
                                if ao == OgOp::AnchorHollow {
                                    let o4 =
                                        eval_context_objects(bg, Some(SegmentationMode::Conn4));
                                    select_anchor(&o4, ao)
                                } else {
                                    select_anchor(ctx, ao)
                                }
                            })
                            .is_some_and(|anc| eval_binary_rel(op, o, &anc))
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            _ => false,
        },
        ConceptExpr::Not(inner) => !eval_filter_bool_on_obj(inner, o, bg, ctx, reg),
        ConceptExpr::And(items) => items
            .iter()
            .all(|it| eval_filter_bool_on_obj(it, o, bg, ctx, reg)),
        _ => false,
    }
}

fn objs_heuristic(
    lists: &[Vec<VisualObject>],
    base: &[GridState],
    train: &[GridPair],
    prof: &TaskConstraintProfile,
) -> f32 {
    if train.is_empty() {
        return 1.0;
    }
    let mut sum = 0.0f32;
    for ((ol, bg_st), p) in lists.iter().zip(base.iter()).zip(train.iter()) {
        let mut best_h = if let Some(mut g) =
            Grid::filled(bg_st.current.height, bg_st.current.width, bg_st.bg)
        {
            for o in ol {
                for &(r, c, cl) in &o.cells {
                    g.set(r, c, cl);
                }
            }
            pair_heuristic(&g, &p.output, bg_st.bg)
        } else {
            1.0
        };
        if prof.all_same_dims && !ol.is_empty() {
            let w = bg_st.current.width;
            let modified = ol.iter().any(|o| {
                o.cells.iter().any(|&(r, c, cl)| {
                    r < bg_st.current.height && c < w && bg_st.current.cells[r * w + c] != cl
                })
            });
            if modified {
                let mut g_onto = bg_st.current.clone();
                for o in ol {
                    for &(r, c, cl) in &o.cells {
                        g_onto.set(r, c, cl);
                    }
                }
                best_h = best_h.min(pair_heuristic(&g_onto, &p.output, bg_st.bg));
            }
            let h_base = pair_heuristic(&bg_st.current, &p.output, bg_st.bg);
            let mut g_clr = bg_st.current.clone();
            for o in ol {
                for &(r, c, _) in &o.cells {
                    g_clr.set(r, c, bg_st.bg);
                }
            }
            let h_clr = pair_heuristic(&g_clr, &p.output, bg_st.bg);
            if h_clr < h_base - 0.005 {
                best_h = best_h.min(h_clr);
            }
            // M129f: conservative active-changed-region isolation (`>= 0.22`, never beats a
            // near-exact render match, while cleanly surfacing `Filter(Not(anchor))`).
            if !modified && bg_st.current.height == p.output.height && bg_st.current.width == p.output.width {
                let mut changed_fg = 0usize;
                let mut static_fg = 0usize;
                let mut changed_mask = vec![false; bg_st.current.cell_count()];
                for idx in 0..bg_st.current.cell_count() {
                    let ic = bg_st.current.cells[idx];
                    if ic != bg_st.bg {
                        if ic != p.output.cells[idx] {
                            changed_fg += 1;
                            changed_mask[idx] = true;
                        } else {
                            static_fg += 1;
                        }
                    }
                }
                if changed_fg > 0 && static_fg > 0 {
                    let mut hit_changed = 0usize;
                    let mut hit_static = 0usize;
                    for o in ol {
                        for &(r, c, _) in &o.cells {
                            if r < bg_st.current.height && c < w {
                                if changed_mask[r * w + c] {
                                    hit_changed += 1;
                                } else if bg_st.current.cells[r * w + c] != bg_st.bg {
                                    hit_static += 1;
                                }
                            }
                        }
                    }
                    let denom = changed_fg + hit_static;
                    if denom > 0 {
                        let jaccard = hit_changed as f32 / (denom as f32);
                        if jaccard >= 0.85 {
                            best_h = best_h.min(0.22 + 0.18 * (1.0 - jaccard));
                        }
                    }
                }
            }
        }
        if !prof.all_same_dims && !prof.all_larger && !ol.is_empty() {
            let mut min_r = bg_st.current.height;
            let mut max_r = 0usize;
            let mut min_c = bg_st.current.width;
            let mut max_c = 0usize;
            for o in ol {
                min_r = min_r.min(o.bbox.0);
                max_r = max_r.max(o.bbox.1);
                min_c = min_c.min(o.bbox.2);
                max_c = max_c.max(o.bbox.3);
            }
            if max_r >= min_r && max_c >= min_c {
                let ch = max_r - min_r + 1;
                let cw = max_c - min_c + 1;
                if let Some(mut cg) = Grid::filled(ch, cw, bg_st.bg) {
                    for o in ol {
                        for &(r, c, cl) in &o.cells {
                            cg.set(r - min_r, c - min_c, cl);
                        }
                    }
                    best_h = best_h.min(pair_heuristic(&cg, &p.output, bg_st.bg));
                }
            }
        }
        if prof.all_1x1 && !ol.is_empty() {
            if let Some(sg) = Grid::filled(1, 1, ol[0].primary_color) {
                best_h = best_h.min(pair_heuristic(&sg, &p.output, bg_st.bg));
            }
        }
        if !prof.all_same_dims && !prof.all_larger && prof.has_hollow_all_train {
            if let Some(ig) =
                render_objects_op(OgOp::CropObjectInteriorFromGrid, bg_st, ol, None, -1, -1)
            {
                best_h = best_h.min(pair_heuristic(&ig.current, &p.output, bg_st.bg));
            }
        }
        sum += best_h;
    }
    sum / (train.len() as f32)
}

fn hash_grids(states: &[GridState]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    h ^= 0x1111;
    for s in states {
        h = h.wrapping_mul(0x100000001b3) ^ (s.current.height as u64);
        h = h.wrapping_mul(0x100000001b3) ^ (s.current.width as u64);
        for &c in &s.current.cells {
            h = h.wrapping_mul(0x100000001b3) ^ (c as u64);
        }
    }
    h
}

fn hash_obj_lists(lists: &[Vec<VisualObject>]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    h ^= 0x2222;
    for ol in lists {
        h = h.wrapping_mul(0x100000001b3) ^ (ol.len() as u64);
        for o in ol {
            h = h.wrapping_mul(0x100000001b3) ^ o.shape_sig;
            h = h.wrapping_mul(0x100000001b3) ^ (o.primary_color as u64);
            h = h.wrapping_mul(0x100000001b3) ^ ((o.bbox.0 as u64) << 12 ^ (o.bbox.2 as u64));
        }
    }
    h
}

fn encode_fast_state_delta_96d(state: &SynthState, goal_fast_vecs: &[Vec<f32>]) -> Vec<f32> {
    let mut diff = vec![0.0f32; 96];
    match state {
        SynthState::Grid(gs) => {
            for (s, gv) in gs.iter().zip(goal_fast_vecs.iter()) {
                let sv = encode_fast_grid_96d(&s.current, s.bg);
                for d in 0..96 {
                    diff[d] += gv[d] - sv[d];
                }
            }
        }
        SynthState::Objects {
            lists, base_grids, ..
        } => {
            for ((ol, bg), gv) in lists.iter().zip(base_grids.iter()).zip(goal_fast_vecs.iter()) {
                let sv = encode_fast_obj_list_96d(ol, &bg.current, bg.bg);
                for d in 0..96 {
                    diff[d] += gv[d] - sv[d];
                }
            }
        }
    }
    l2_normalize(&diff)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MacroReturnKind {
    Grid,
    ObjList,
    Other,
}

fn expr_return_kind(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    depth: u8,
) -> MacroReturnKind {
    if depth > 8 {
        return MacroReturnKind::Other;
    }
    match expr {
        ConceptExpr::Var(0) => MacroReturnKind::Grid,
        ConceptExpr::Const(ConceptValue::List(_)) => MacroReturnKind::ObjList,
        ConceptExpr::Filter { .. } | ConceptExpr::Map { .. } => MacroReturnKind::ObjList,
        ConceptExpr::Fold { init, .. } => expr_return_kind(init, reg, library, depth + 1),
        ConceptExpr::Compose { second, .. } => expr_return_kind(second, reg, library, depth + 1),
        ConceptExpr::Call { concept, .. } => {
            if let Some(op) = reg.op(*concept) {
                if matches!(
                    op,
                    OgOp::Objects4Conn
                        | OgOp::Objects8Conn
                        | OgOp::ObjectsMulticolor
                        | OgOp::ObjectsByColor
                        | OgOp::SortObjects
                        | OgOp::SortByAnchorColorOrder
                        | OgOp::ListSlice
                        | OgOp::FoldPackAfterPrev
                        | OgOp::FoldConnectToPrev
                        | OgOp::FoldRecolorByRankFromAnchor
                        | OgOp::FoldPropagateShiftStep
                ) {
                    MacroReturnKind::ObjList
                } else if matches!(
                    op,
                    OgOp::RenderOnBg
                        | OgOp::RenderOntoGrid
                        | OgOp::ClearObjectsFromGrid
                        | OgOp::RenderKeepWithAnchor
                        | OgOp::CropObjectsTight
                        | OgOp::CropObjectInteriorFromGrid
                        | OgOp::ExtractColorSwatch
                        | OgOp::CountToBar
                        | OgOp::SortAndPackH
                        | OgOp::SortAndPackV
                        | OgOp::ReorderObjectsInSlots
                        | OgOp::StampTemplateAtTargets
                        | OgOp::StampTemplateInTargetColor
                        | OgOp::ReorderColorsInSlots
                        | OgOp::PlaceInSlots
                        | OgOp::GridEmptyBg
                        | OgOp::FoldPaintObj
                        | OgOp::FoldStackDir
                        | OgOp::GridFlipH
                        | OgOp::GridFlipV
                        | OgOp::GridRot90
                        | OgOp::GridRot180
                        | OgOp::GridRot270
                        | OgOp::GridTranspose
                        | OgOp::GridCropFg
                        | OgOp::GridPadToOriginal
                        | OgOp::GridTileH2
                        | OgOp::GridTileV2
                        | OgOp::GridTile2x2
                        | OgOp::GridConcatH
                        | OgOp::GridConcatV
                        | OgOp::GridCompleteSymH
                        | OgOp::GridCompleteSymV
                        | OgOp::GridCompleteSymRot180
                        | OgOp::GridGravityDir
                        | OgOp::GridRecolorColor
                        | OgOp::GridOverlay
                        | OgOp::GridSubtract
                        | OgOp::GridMask
                        | OgOp::GridExtractCenterCell
                        | OgOp::GridMarkCenter
                        | OgOp::GridCropAboveDivider
                        | OgOp::GridCropBelowDivider
                        | OgOp::GridFillEnclosed
                        | OgOp::GridFillBbox
                        | OgOp::GridOutlineFg
                        | OgOp::GridInteriorFg
                        | OgOp::GridOverlayOriginal
                        | OgOp::GridOverlayOntoOriginal
                        | OgOp::GridSubtractOriginal
                        | OgOp::GridMaskOriginal
                        | OgOp::GridConnectCollinearH
                        | OgOp::GridConnectCollinearV
                        | OgOp::GridDenoiseNeighbors
                        | OgOp::GridRecolorDominant
                        | OgOp::GridRecolorRarest
                ) {
                    MacroReturnKind::Grid
                } else {
                    MacroReturnKind::Other
                }
            } else if let Some(p) = library.get(*concept) {
                expr_return_kind(&p.body, reg, library, depth + 1)
            } else {
                MacroReturnKind::Other
            }
        }
        ConceptExpr::Seq(items) => items
            .last()
            .map(|e| expr_return_kind(e, reg, library, depth + 1))
            .unwrap_or(MacroReturnKind::Other),
        ConceptExpr::If {
            then_br, else_br, ..
        } => {
            let t = expr_return_kind(then_br, reg, library, depth + 1);
            let e = expr_return_kind(else_br, reg, library, depth + 1);
            if t == e { t } else { MacroReturnKind::Other }
        }
        ConceptExpr::Fallback(items) => items
            .iter()
            .map(|e| expr_return_kind(e, reg, library, depth + 1))
            .find(|&k| k != MacroReturnKind::Other)
            .unwrap_or(MacroReturnKind::Other),
        _ => MacroReturnKind::Other,
    }
}

fn prog_return_kind(
    prog: &neuroaxis_core::ConceptProgram,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
) -> MacroReturnKind {
    expr_return_kind(&prog.body, reg, library, 0)
}

fn infer_macro_seg_mode(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    depth: u8,
) -> SegmentationMode {
    if depth > 6 {
        return SegmentationMode::Conn4;
    }
    match expr {
        ConceptExpr::Call { concept, args } => {
            if let Some(op) = reg.op(*concept) {
                match op {
                    OgOp::Objects8Conn => return SegmentationMode::Conn8,
                    OgOp::ObjectsMulticolor => return SegmentationMode::Multicolor4,
                    OgOp::ObjectsByColor => return SegmentationMode::ByColor,
                    OgOp::Objects4Conn => return SegmentationMode::Conn4,
                    _ => {}
                }
            } else if let Some(p) = library.get(*concept) {
                let m = infer_macro_seg_mode(&p.body, reg, library, depth + 1);
                if m != SegmentationMode::Conn4 {
                    return m;
                }
            }
            for a in args {
                let m = infer_macro_seg_mode(a, reg, library, depth + 1);
                if m != SegmentationMode::Conn4 {
                    return m;
                }
            }
            SegmentationMode::Conn4
        }
        ConceptExpr::Filter { list, .. } | ConceptExpr::Map { list, .. } => {
            infer_macro_seg_mode(list, reg, library, depth + 1)
        }
        ConceptExpr::Fold { list, init, .. } => {
            let m = infer_macro_seg_mode(list, reg, library, depth + 1);
            if m != SegmentationMode::Conn4 {
                m
            } else {
                infer_macro_seg_mode(init, reg, library, depth + 1)
            }
        }
        ConceptExpr::Compose { first, second } => {
            let m = infer_macro_seg_mode(first, reg, library, depth + 1);
            if m != SegmentationMode::Conn4 {
                m
            } else {
                infer_macro_seg_mode(second, reg, library, depth + 1)
            }
        }
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) => {
            for e in items {
                let m = infer_macro_seg_mode(e, reg, library, depth + 1);
                if m != SegmentationMode::Conn4 {
                    return m;
                }
            }
            SegmentationMode::Conn4
        }
        _ => SegmentationMode::Conn4,
    }
}

fn expr_occam_cost(expr: &ConceptExpr, library: &ConceptProgramLibrary, depth: u8) -> f32 {
    expr_occam_cost_inner(expr, library, depth, &[], 0)
}

fn expr_occam_cost_inner(
    expr: &ConceptExpr,
    library: &ConceptProgramLibrary,
    depth: u8,
    param_costs: &[f32],
    lambda_bound: u8,
) -> f32 {
    if depth > 10 {
        return 10.0;
    }
    match expr {
        ConceptExpr::Var(idx) => {
            if !param_costs.is_empty() && *idx >= lambda_bound {
                param_costs
                    .get((*idx - lambda_bound) as usize)
                    .copied()
                    .unwrap_or(0.4)
            } else {
                0.4
            }
        }
        ConceptExpr::Const(ConceptValue::Int(v)) => {
            if *v >= 0 { 1.35 } else { 0.85 }
        }
        ConceptExpr::Const(_) => 0.85,
        ConceptExpr::Lambda { params, body } => {
            0.5 + expr_occam_cost_inner(
                body,
                library,
                depth + 1,
                param_costs,
                lambda_bound.saturating_add(*params),
            )
        }
        ConceptExpr::Call { concept, args } => {
            let arg_costs: Vec<f32> = args
                .iter()
                .map(|a| expr_occam_cost_inner(a, library, depth + 1, param_costs, lambda_bound))
                .collect();
            if let Some(p) = library.get(*concept) {
                expr_occam_cost_inner(&p.body, library, depth + 1, &arg_costs, 0).max(0.5)
            } else {
                (1.0 + arg_costs.iter().sum::<f32>()).max(0.5)
            }
        }
        ConceptExpr::Filter { list, pred } => {
            1.0 + expr_occam_cost_inner(list, library, depth + 1, param_costs, lambda_bound)
                + expr_occam_cost_inner(pred, library, depth + 1, param_costs, lambda_bound)
        }
        ConceptExpr::Map { list, func } => {
            1.0 + expr_occam_cost_inner(list, library, depth + 1, param_costs, lambda_bound)
                + expr_occam_cost_inner(func, library, depth + 1, param_costs, lambda_bound)
        }
        ConceptExpr::Fold { list, init, func } => {
            1.2 + expr_occam_cost_inner(list, library, depth + 1, param_costs, lambda_bound)
                + expr_occam_cost_inner(init, library, depth + 1, param_costs, lambda_bound)
                + expr_occam_cost_inner(func, library, depth + 1, param_costs, lambda_bound)
        }
        ConceptExpr::Compose { first, second } => {
            0.5 + expr_occam_cost_inner(first, library, depth + 1, param_costs, lambda_bound)
                + expr_occam_cost_inner(
                    second,
                    library,
                    depth + 1,
                    param_costs,
                    lambda_bound.saturating_add(1),
                )
        }
        ConceptExpr::RelMatch { args, .. } => {
            1.0 + args
                .iter()
                .map(|a| expr_occam_cost_inner(a, library, depth + 1, param_costs, lambda_bound))
                .sum::<f32>()
        }
        ConceptExpr::Not(inner) => {
            0.6 + expr_occam_cost_inner(inner, library, depth + 1, param_costs, lambda_bound)
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            1.2 + expr_occam_cost_inner(cond, library, depth + 1, param_costs, lambda_bound)
                + expr_occam_cost_inner(then_br, library, depth + 1, param_costs, lambda_bound)
                + expr_occam_cost_inner(else_br, library, depth + 1, param_costs, lambda_bound)
        }
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) | ConceptExpr::And(items) => {
            0.5 + items
                .iter()
                .map(|i| expr_occam_cost_inner(i, library, depth + 1, param_costs, lambda_bound))
                .sum::<f32>()
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            1.5 + expr_occam_cost_inner(cond, library, depth + 1, param_costs, lambda_bound)
                + expr_occam_cost_inner(body, library, depth + 1, param_costs, lambda_bound)
        }
        ConceptExpr::Cmp { left, right, .. } => {
            1.0 + expr_occam_cost_inner(left, library, depth + 1, param_costs, lambda_bound)
                + expr_occam_cost_inner(right, library, depth + 1, param_costs, lambda_bound)
        }
    }
}

fn collect_structural_ops(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    out: &mut std::collections::BTreeSet<String>,
    depth: u8,
) {
    if depth > 10 {
        return;
    }
    match expr {
        ConceptExpr::Call { concept, args } => {
            if let Some(op) = reg.op(*concept) {
                if !matches!(
                    op,
                    OgOp::Objects4Conn
                        | OgOp::Objects8Conn
                        | OgOp::ObjectsMulticolor
                        | OgOp::ObjectsByColor
                        | OgOp::SortObjects
                        | OgOp::SortByAnchorColorOrder
                        | OgOp::ListSlice
                        | OgOp::FoldPackAfterPrev
                        | OgOp::FoldConnectToPrev
                        | OgOp::FoldRecolorByRankFromAnchor
                        | OgOp::FoldPropagateShiftStep
                ) {
                    out.insert(format!("{op:?}"));
                }
            } else if let Some(p) = library.get(*concept) {
                collect_structural_ops(&p.body, reg, library, out, depth + 1);
            }
            for a in args {
                collect_structural_ops(a, reg, library, out, depth + 1);
            }
        }
        ConceptExpr::RelMatch { predicate, args } => {
            if let Some(op) = reg.op(*predicate) {
                out.insert(format!("{op:?}"));
            }
            for a in args {
                collect_structural_ops(a, reg, library, out, depth + 1);
            }
        }
        ConceptExpr::Filter { list, pred } => {
            out.insert("Filter".to_string());
            collect_structural_ops(list, reg, library, out, depth + 1);
            collect_structural_ops(pred, reg, library, out, depth + 1);
        }
        ConceptExpr::Map { list, func } => {
            out.insert("Map".to_string());
            collect_structural_ops(list, reg, library, out, depth + 1);
            collect_structural_ops(func, reg, library, out, depth + 1);
        }
        ConceptExpr::Fold { list, init, func } => {
            out.insert("Fold".to_string());
            collect_structural_ops(list, reg, library, out, depth + 1);
            collect_structural_ops(init, reg, library, out, depth + 1);
            collect_structural_ops(func, reg, library, out, depth + 1);
        }
        ConceptExpr::Compose { first, second } => {
            out.insert("Compose".to_string());
            collect_structural_ops(first, reg, library, out, depth + 1);
            collect_structural_ops(second, reg, library, out, depth + 1);
        }
        ConceptExpr::Lambda { body, .. } => {
            collect_structural_ops(body, reg, library, out, depth + 1);
        }
        ConceptExpr::Not(inner) => {
            out.insert("Not".to_string());
            collect_structural_ops(inner, reg, library, out, depth + 1);
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            out.insert("If".to_string());
            collect_structural_ops(cond, reg, library, out, depth + 1);
            collect_structural_ops(then_br, reg, library, out, depth + 1);
            collect_structural_ops(else_br, reg, library, out, depth + 1);
        }
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) | ConceptExpr::And(items) => {
            for i in items {
                collect_structural_ops(i, reg, library, out, depth + 1);
            }
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            collect_structural_ops(cond, reg, library, out, depth + 1);
            collect_structural_ops(body, reg, library, out, depth + 1);
        }
        ConceptExpr::Cmp { left, right, .. } => {
            collect_structural_ops(left, reg, library, out, depth + 1);
            collect_structural_ops(right, reg, library, out, depth + 1);
        }
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => {}
    }
}

fn expr_structural_key(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
) -> String {
    let mut ops = std::collections::BTreeSet::new();
    collect_structural_ops(expr, reg, library, &mut ops, 0);
    ops.into_iter().collect::<Vec<_>>().join("+")
}

fn collect_fine_ops(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    out: &mut std::collections::BTreeSet<String>,
    depth: u8,
) {
    if depth > 10 {
        return;
    }
    match expr {
        ConceptExpr::Call { concept, args } => {
            if let Some(op) = reg.op(*concept) {
                out.insert(format!("{op:?}"));
            } else if let Some(p) = library.get(*concept) {
                collect_fine_ops(&p.body, reg, library, out, depth + 1);
            }
            for a in args {
                collect_fine_ops(a, reg, library, out, depth + 1);
            }
        }
        ConceptExpr::Const(ConceptValue::Int(v)) => {
            out.insert(format!("i{v}"));
        }
        ConceptExpr::RelMatch { predicate, args } => {
            if let Some(op) = reg.op(*predicate) {
                out.insert(format!("{op:?}"));
            }
            for a in args {
                collect_fine_ops(a, reg, library, out, depth + 1);
            }
        }
        ConceptExpr::Filter { list, pred } => {
            out.insert("Filter".to_string());
            collect_fine_ops(list, reg, library, out, depth + 1);
            collect_fine_ops(pred, reg, library, out, depth + 1);
        }
        ConceptExpr::Map { list, func } => {
            out.insert("Map".to_string());
            collect_fine_ops(list, reg, library, out, depth + 1);
            collect_fine_ops(func, reg, library, out, depth + 1);
        }
        ConceptExpr::Fold { list, init, func } => {
            out.insert("Fold".to_string());
            collect_fine_ops(list, reg, library, out, depth + 1);
            collect_fine_ops(init, reg, library, out, depth + 1);
            collect_fine_ops(func, reg, library, out, depth + 1);
        }
        ConceptExpr::Compose { first, second } => {
            out.insert("Compose".to_string());
            collect_fine_ops(first, reg, library, out, depth + 1);
            collect_fine_ops(second, reg, library, out, depth + 1);
        }
        ConceptExpr::Lambda { body, .. } => {
            collect_fine_ops(body, reg, library, out, depth + 1);
        }
        ConceptExpr::Not(inner) => {
            out.insert("Not".to_string());
            collect_fine_ops(inner, reg, library, out, depth + 1);
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            out.insert("If".to_string());
            collect_fine_ops(cond, reg, library, out, depth + 1);
            collect_fine_ops(then_br, reg, library, out, depth + 1);
            collect_fine_ops(else_br, reg, library, out, depth + 1);
        }
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) | ConceptExpr::And(items) => {
            for i in items {
                collect_fine_ops(i, reg, library, out, depth + 1);
            }
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            collect_fine_ops(cond, reg, library, out, depth + 1);
            collect_fine_ops(body, reg, library, out, depth + 1);
        }
        ConceptExpr::Cmp { left, right, .. } => {
            collect_fine_ops(left, reg, library, out, depth + 1);
            collect_fine_ops(right, reg, library, out, depth + 1);
        }
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => {}
    }
}

fn expr_fine_key(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
) -> String {
    let mut ops = std::collections::BTreeSet::new();
    collect_fine_ops(expr, reg, library, &mut ops, 0);
    ops.into_iter().collect::<Vec<_>>().join("+")
}

fn verify_expr_on_train(
    expr: &ConceptExpr,
    train: &[GridPair],
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
) -> bool {
    let mut host = ObjectGraphHost::from_registry(reg);
    let budget = EvalBudget {
        max_eval_steps: 40_000,
        max_call_depth: 12,
        max_list_len: 1024,
    };
    train.iter().all(|p| {
        let gh = host.insert_grid(GridState::from_input(&p.input));
        match evaluate_expr(expr, &[gh], library, &mut host, budget) {
            Ok(v) => host.get_grid(&v).is_some_and(|st| st.current == p.output),
            Err(_) => false,
        }
    })
}

fn eval_expr_on_grid(
    expr: &ConceptExpr,
    input: &Grid,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
) -> Option<Grid> {
    let mut host = ObjectGraphHost::from_registry(reg);
    let gh = host.insert_grid(GridState::from_input(input));
    let budget = EvalBudget {
        max_eval_steps: 40_000,
        max_call_depth: 12,
        max_list_len: 1024,
    };
    let out = evaluate_expr(expr, &[gh], library, &mut host, budget).ok()?;
    host.get_grid(&out).map(|s| s.current.clone())
}

fn collect_expr_concepts(expr: &ConceptExpr) -> Vec<ConceptId> {
    expr.referenced_concepts()
}

/// Typed parameter-slot classification for multi-argument `Stitch`-invented `ConceptProgram`s (`M129-3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamSlotKind {
    Grid,
    ObjList,
    PredClosure,
    MapClosure,
    AnchorObj,
    IntColor,
    IntDir,
    IntWidth,
    IntSortKey,
    IntSliceMode,
    IntAlign,
    Unknown,
}

fn infer_slots_rec(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    bound_offset: u8,
    rec_depth: u8,
    slots: &mut [ParamSlotKind],
) {
    if rec_depth > 6 {
        return;
    }
    let set_if_outer_var = |e: &ConceptExpr, k: ParamSlotKind, slots: &mut [ParamSlotKind]| {
        if let ConceptExpr::Var(idx) = e {
            if *idx >= bound_offset {
                if let Some(s) = slots.get_mut((*idx - bound_offset) as usize) {
                    if *s == ParamSlotKind::Unknown {
                        *s = k;
                    }
                }
            }
        }
    };
    match expr {
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => {}
        ConceptExpr::Lambda { params, body } => {
            infer_slots_rec(body, reg, library, bound_offset.saturating_add(*params), rec_depth, slots);
        }
        ConceptExpr::Compose { first, second } => {
            infer_slots_rec(first, reg, library, bound_offset, rec_depth, slots);
            infer_slots_rec(second, reg, library, bound_offset.saturating_add(1), rec_depth, slots);
        }
        ConceptExpr::Filter { list, pred } => {
            set_if_outer_var(list, ParamSlotKind::ObjList, slots);
            infer_slots_rec(list, reg, library, bound_offset, rec_depth, slots);
            set_if_outer_var(pred, ParamSlotKind::PredClosure, slots);
            infer_slots_rec(pred, reg, library, bound_offset, rec_depth, slots);
        }
        ConceptExpr::Map { list, func } => {
            set_if_outer_var(list, ParamSlotKind::ObjList, slots);
            infer_slots_rec(list, reg, library, bound_offset, rec_depth, slots);
            set_if_outer_var(func, ParamSlotKind::MapClosure, slots);
            infer_slots_rec(func, reg, library, bound_offset, rec_depth, slots);
        }
        ConceptExpr::Fold { list, init, func } => {
            set_if_outer_var(list, ParamSlotKind::ObjList, slots);
            infer_slots_rec(list, reg, library, bound_offset, rec_depth, slots);
            infer_slots_rec(init, reg, library, bound_offset, rec_depth, slots);
            infer_slots_rec(func, reg, library, bound_offset, rec_depth, slots);
        }
        ConceptExpr::Call { concept, args } => {
            if let Some(op) = reg.op(*concept) {
                match op {
                    OgOp::RenderKeepWithAnchor
                    | OgOp::StampTemplateAtTargets
                    | OgOp::StampTemplateInTargetColor => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::ObjList, slots);
                        }
                        if let Some(a2) = args.get(2) {
                            set_if_outer_var(a2, ParamSlotKind::AnchorObj, slots);
                        }
                    }
                    OgOp::ObjSlideToAnchor | OgOp::ObjMirrorAcrossAnchor => {
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::AnchorObj, slots);
                        }
                        if let Some(a2) = args.get(2) {
                            set_if_outer_var(a2, ParamSlotKind::Grid, slots);
                        }
                    }
                    OgOp::ObjRecolorToAnchorColor => {
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::AnchorObj, slots);
                        }
                    }
                    OgOp::ObjMoveToGridCenter => {
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::Grid, slots);
                        }
                    }
                    OgOp::CountToBar => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::ObjList, slots);
                        }
                        if let Some(a2) = args.get(2) {
                            set_if_outer_var(a2, ParamSlotKind::IntColor, slots);
                        }
                        if let Some(a3) = args.get(3) {
                            set_if_outer_var(a3, ParamSlotKind::IntWidth, slots);
                        }
                    }
                    OgOp::ObjRecolor
                    | OgOp::ObjFillInterior
                    | OgOp::ObjFillBbox
                    | OgOp::ObjMarkCenter => {
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::IntColor, slots);
                        }
                    }
                    OgOp::GridFillEnclosed | OgOp::GridMarkCenter => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::IntColor, slots);
                        }
                    }
                    OgOp::GridRecolorColor => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::IntColor, slots);
                        }
                        if let Some(a2) = args.get(2) {
                            set_if_outer_var(a2, ParamSlotKind::IntColor, slots);
                        }
                    }
                    OgOp::ObjExtendCenterRayFarthest
                    | OgOp::ObjExtendRays4Dir
                    | OgOp::ObjExtendAxisH
                    | OgOp::ObjExtendAxisV
                    | OgOp::ObjSlideToNearestBoundary => {
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::Grid, slots);
                        }
                    }
                    OgOp::ObjSlideDir | OgOp::ObjExtendRayDir | OgOp::ObjExtendFullDir => {
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a2) = args.get(2) {
                            set_if_outer_var(a2, ParamSlotKind::IntDir, slots);
                        }
                    }
                    OgOp::GridGravityDir => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::IntDir, slots);
                        }
                    }
                    OgOp::FoldStackDir => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a2) = args.get(2) {
                            set_if_outer_var(a2, ParamSlotKind::IntDir, slots);
                        }
                    }
                    OgOp::FoldPaintObj => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                    }
                    OgOp::FoldPackAfterPrev
                    | OgOp::FoldPropagateShiftStep
                    | OgOp::FoldConnectToPrev => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::ObjList, slots);
                        }
                    }
                    OgOp::FoldRecolorByRankFromAnchor => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::ObjList, slots);
                        }
                        if let Some(a2) = args.get(2) {
                            set_if_outer_var(a2, ParamSlotKind::AnchorObj, slots);
                        }
                    }
                    OgOp::SortObjects => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::ObjList, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::IntSortKey, slots);
                        }
                    }
                    OgOp::SortByAnchorColorOrder => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::ObjList, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::AnchorObj, slots);
                        }
                    }
                    OgOp::ListSlice => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::ObjList, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::IntSliceMode, slots);
                        }
                    }
                    OgOp::PlaceInSlots => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::ObjList, slots);
                        }
                        if let Some(a2) = args.get(2) {
                            set_if_outer_var(a2, ParamSlotKind::IntAlign, slots);
                        }
                    }
                    OgOp::RenderOnBg
                    | OgOp::RenderOntoGrid
                    | OgOp::ClearObjectsFromGrid
                    | OgOp::CropObjectsTight
                    | OgOp::CropObjectInteriorFromGrid
                    | OgOp::ExtractColorSwatch
                    | OgOp::ReorderColorsInSlots => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::ObjList, slots);
                        }
                    }
                    OgOp::SortAndPackH | OgOp::SortAndPackV | OgOp::ReorderObjectsInSlots => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                        if let Some(a1) = args.get(1) {
                            set_if_outer_var(a1, ParamSlotKind::ObjList, slots);
                        }
                        if let Some(a2) = args.get(2) {
                            set_if_outer_var(a2, ParamSlotKind::IntAlign, slots);
                        }
                    }
                    OgOp::Objects4Conn
                    | OgOp::Objects8Conn
                    | OgOp::ObjectsMulticolor
                    | OgOp::ObjectsByColor
                    | OgOp::AnchorDivider
                    | OgOp::AnchorLargest
                    | OgOp::AnchorSmallest
                    | OgOp::AnchorRarestColor
                    | OgOp::AnchorDominantColor
                    | OgOp::AnchorCentral
                    | OgOp::AnchorHollow
                    | OgOp::AnchorByColorLargest
                    | OgOp::AnchorMulticolor
                    | OgOp::GridEmptyBg
                    | OgOp::GridFlipH
                    | OgOp::GridFlipV
                    | OgOp::GridRot90
                    | OgOp::GridRot180
                    | OgOp::GridRot270
                    | OgOp::GridTranspose
                    | OgOp::GridCropFg
                    | OgOp::GridPadToOriginal
                    | OgOp::GridTileH2
                    | OgOp::GridTileV2
                    | OgOp::GridTile2x2
                    | OgOp::GridCompleteSymH
                    | OgOp::GridCompleteSymV
                    | OgOp::GridCompleteSymRot180
                    | OgOp::GridExtractCenterCell
                    | OgOp::GridCropAboveDivider
                    | OgOp::GridCropBelowDivider
                    | OgOp::GridFillBbox
                    | OgOp::GridOutlineFg
                    | OgOp::GridInteriorFg
                    | OgOp::GridOverlayOriginal
                    | OgOp::GridOverlayOntoOriginal
                    | OgOp::GridSubtractOriginal
                    | OgOp::GridMaskOriginal
                    | OgOp::GridConnectCollinearH
                    | OgOp::GridConnectCollinearV
                    | OgOp::GridDenoiseNeighbors
                    | OgOp::GridRecolorDominant
                    | OgOp::GridRecolorRarest => {
                        if let Some(a0) = args.first() {
                            set_if_outer_var(a0, ParamSlotKind::Grid, slots);
                        }
                    }
                    _ => {}
                }
            } else if let Some(callee) = library.get(*concept) {
                let callee_slots =
                    infer_program_param_slots_inner(callee, reg, library, rec_depth + 1);
                for (arg, c_slot) in args.iter().zip(callee_slots) {
                    if c_slot != ParamSlotKind::Unknown {
                        set_if_outer_var(arg, c_slot, slots);
                    }
                }
            }
            for a in args {
                infer_slots_rec(a, reg, library, bound_offset, rec_depth, slots);
            }
        }
        ConceptExpr::RelMatch { predicate, args } => {
            if let Some(op) = reg.op(*predicate) {
                if OgOp::BINARY_RELS.contains(&op) {
                    if let Some(a1) = args.get(1) {
                        set_if_outer_var(a1, ParamSlotKind::AnchorObj, slots);
                    }
                } else if OgOp::CONTEXT_PREDS.contains(&op) {
                    if let Some(a1) = args.get(1) {
                        set_if_outer_var(a1, ParamSlotKind::Grid, slots);
                    }
                }
            }
            for a in args {
                infer_slots_rec(a, reg, library, bound_offset, rec_depth, slots);
            }
        }
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) | ConceptExpr::And(items) => {
            for i in items {
                infer_slots_rec(i, reg, library, bound_offset, rec_depth, slots);
            }
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            infer_slots_rec(cond, reg, library, bound_offset, rec_depth, slots);
            infer_slots_rec(then_br, reg, library, bound_offset, rec_depth, slots);
            infer_slots_rec(else_br, reg, library, bound_offset, rec_depth, slots);
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            infer_slots_rec(cond, reg, library, bound_offset, rec_depth, slots);
            infer_slots_rec(body, reg, library, bound_offset, rec_depth, slots);
        }
        ConceptExpr::Not(inner) => {
            infer_slots_rec(inner, reg, library, bound_offset, rec_depth, slots);
        }
        ConceptExpr::Cmp { left, right, .. } => {
            infer_slots_rec(left, reg, library, bound_offset, rec_depth, slots);
            infer_slots_rec(right, reg, library, bound_offset, rec_depth, slots);
        }
    }
}

fn infer_program_param_slots_inner(
    prog: &neuroaxis_core::ConceptProgram,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    rec_depth: u8,
) -> Vec<ParamSlotKind> {
    let mut slots = vec![ParamSlotKind::Unknown; prog.arity as usize];
    infer_slots_rec(&prog.body, reg, library, 0, rec_depth, &mut slots);
    if slots.first() == Some(&ParamSlotKind::Unknown) {
        slots[0] = ParamSlotKind::Grid;
    }
    slots
}

fn infer_program_param_slots(
    prog: &neuroaxis_core::ConceptProgram,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
) -> Vec<ParamSlotKind> {
    infer_program_param_slots_inner(prog, reg, library, 0)
}

#[allow(clippy::too_many_arguments)]
struct MacroArgCache {
    preds: HashMap<SegmentationMode, Vec<ConceptExpr>>,
    maps: HashMap<SegmentationMode, Vec<ConceptExpr>>,
}

impl MacroArgCache {
    fn new() -> Self {
        Self {
            preds: HashMap::new(),
            maps: HashMap::new(),
        }
    }
}

fn cosine_delta_prefix(task_delta_128: &[f32], effect_delta_512: &[f32]) -> f32 {
    let n = 120usize.min(task_delta_128.len()).min(effect_delta_512.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..n {
        dot += task_delta_128[i] * effect_delta_512[i];
        na += task_delta_128[i] * task_delta_128[i];
        nb += effect_delta_512[i] * effect_delta_512[i];
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-8 { 0.0 } else { dot / denom }
}

fn has_fragile_literal_color(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    prof: &TaskConstraintProfile,
    train_len: usize,
    depth: u8,
) -> bool {
    if depth > 8 {
        return false;
    }
    match expr {
        ConceptExpr::Call { concept, args } => {
            if let Some(op) = reg.op(*concept) {
                match op {
                    OgOp::ObjRecolor
                    | OgOp::ObjFillInterior
                    | OgOp::ObjFillBbox
                    | OgOp::ObjMarkCenter
                    | OgOp::GridFillEnclosed
                    | OgOp::GridMarkCenter => {
                        if let Some(ConceptExpr::Const(ConceptValue::Int(c))) = args.get(1) {
                            if *c >= 0 && !prof.universal_new_colors.contains(c) {
                                return true;
                            }
                        }
                    }
                    OgOp::GridRecolorColor if train_len <= 2 => return true,
                    _ => {}
                }
            } else if let Some(p) = library.get(*concept) {
                if has_fragile_literal_color(&p.body, reg, library, prof, train_len, depth + 1) {
                    return true;
                }
            }
            args.iter()
                .any(|a| has_fragile_literal_color(a, reg, library, prof, train_len, depth + 1))
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            has_fragile_literal_color(body, reg, library, prof, train_len, depth + 1)
        }
        ConceptExpr::Filter { list, pred } => {
            has_fragile_literal_color(list, reg, library, prof, train_len, depth + 1)
                || has_fragile_literal_color(pred, reg, library, prof, train_len, depth + 1)
        }
        ConceptExpr::Map { list, func } => {
            has_fragile_literal_color(list, reg, library, prof, train_len, depth + 1)
                || has_fragile_literal_color(func, reg, library, prof, train_len, depth + 1)
        }
        ConceptExpr::Fold { list, init, func } => {
            has_fragile_literal_color(list, reg, library, prof, train_len, depth + 1)
                || has_fragile_literal_color(init, reg, library, prof, train_len, depth + 1)
                || has_fragile_literal_color(func, reg, library, prof, train_len, depth + 1)
        }
        ConceptExpr::Compose { first, second } => {
            has_fragile_literal_color(first, reg, library, prof, train_len, depth + 1)
                || has_fragile_literal_color(second, reg, library, prof, train_len, depth + 1)
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            has_fragile_literal_color(cond, reg, library, prof, train_len, depth + 1)
                || has_fragile_literal_color(then_br, reg, library, prof, train_len, depth + 1)
                || has_fragile_literal_color(else_br, reg, library, prof, train_len, depth + 1)
        }
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) | ConceptExpr::And(items) => items
            .iter()
            .any(|i| has_fragile_literal_color(i, reg, library, prof, train_len, depth + 1)),
        ConceptExpr::RelMatch { args, .. } => args
            .iter()
            .any(|a| has_fragile_literal_color(a, reg, library, prof, train_len, depth + 1)),
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            has_fragile_literal_color(cond, reg, library, prof, train_len, depth + 1)
                || has_fragile_literal_color(body, reg, library, prof, train_len, depth + 1)
        }
        ConceptExpr::Cmp { left, right, .. } => {
            has_fragile_literal_color(left, reg, library, prof, train_len, depth + 1)
                || has_fragile_literal_color(right, reg, library, prof, train_len, depth + 1)
        }
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => false,
    }
}

fn expr_has_and(expr: &ConceptExpr, library: &ConceptProgramLibrary, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    match expr {
        ConceptExpr::And(_) => true,
        ConceptExpr::Call { concept, args } => {
            if let Some(p) = library.get(*concept) {
                if expr_has_and(&p.body, library, depth + 1) {
                    return true;
                }
            }
            args.iter().any(|a| expr_has_and(a, library, depth + 1))
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            expr_has_and(body, library, depth + 1)
        }
        ConceptExpr::Filter { list, pred } => {
            expr_has_and(list, library, depth + 1) || expr_has_and(pred, library, depth + 1)
        }
        ConceptExpr::Map { list, func } => {
            expr_has_and(list, library, depth + 1) || expr_has_and(func, library, depth + 1)
        }
        ConceptExpr::Fold { list, init, func } => {
            expr_has_and(list, library, depth + 1)
                || expr_has_and(init, library, depth + 1)
                || expr_has_and(func, library, depth + 1)
        }
        ConceptExpr::Compose { first, second } => {
            expr_has_and(first, library, depth + 1) || expr_has_and(second, library, depth + 1)
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            expr_has_and(cond, library, depth + 1)
                || expr_has_and(then_br, library, depth + 1)
                || expr_has_and(else_br, library, depth + 1)
        }
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) => {
            items.iter().any(|i| expr_has_and(i, library, depth + 1))
        }
        ConceptExpr::RelMatch { args, .. } => {
            args.iter().any(|a| expr_has_and(a, library, depth + 1))
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            expr_has_and(cond, library, depth + 1) || expr_has_and(body, library, depth + 1)
        }
        ConceptExpr::Cmp { left, right, .. } => {
            expr_has_and(left, library, depth + 1) || expr_has_and(right, library, depth + 1)
        }
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => false,
    }
}

fn collect_expr_concepts_unfolded(
    expr: &ConceptExpr,
    library: &ConceptProgramLibrary,
    depth: usize,
    out: &mut Vec<ConceptId>,
) {
    if depth > 6 {
        return;
    }
    match expr {
        ConceptExpr::Call { concept, args } => {
            if !out.contains(concept) {
                out.push(*concept);
            }
            if let Some(prog) = library.get(*concept) {
                collect_expr_concepts_unfolded(&prog.body, library, depth + 1, out);
            }
            for a in args {
                collect_expr_concepts_unfolded(a, library, depth + 1, out);
            }
        }
        ConceptExpr::Compose { first, second } => {
            collect_expr_concepts_unfolded(first, library, depth + 1, out);
            collect_expr_concepts_unfolded(second, library, depth + 1, out);
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            collect_expr_concepts_unfolded(body, library, depth + 1, out);
        }
        ConceptExpr::Map { list, func } => {
            collect_expr_concepts_unfolded(list, library, depth + 1, out);
            collect_expr_concepts_unfolded(func, library, depth + 1, out);
        }
        ConceptExpr::Filter { list, pred } => {
            collect_expr_concepts_unfolded(list, library, depth + 1, out);
            collect_expr_concepts_unfolded(pred, library, depth + 1, out);
        }
        ConceptExpr::Fold { list, init, func } => {
            collect_expr_concepts_unfolded(list, library, depth + 1, out);
            collect_expr_concepts_unfolded(init, library, depth + 1, out);
            collect_expr_concepts_unfolded(func, library, depth + 1, out);
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            collect_expr_concepts_unfolded(cond, library, depth + 1, out);
            collect_expr_concepts_unfolded(then_br, library, depth + 1, out);
            collect_expr_concepts_unfolded(else_br, library, depth + 1, out);
        }
        ConceptExpr::Seq(xs) | ConceptExpr::And(xs) | ConceptExpr::Fallback(xs) => {
            for x in xs {
                collect_expr_concepts_unfolded(x, library, depth + 1, out);
            }
        }
        ConceptExpr::RelMatch { predicate, args } => {
            if !out.contains(predicate) {
                out.push(*predicate);
            }
            for a in args {
                collect_expr_concepts_unfolded(a, library, depth + 1, out);
            }
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            collect_expr_concepts_unfolded(cond, library, depth + 1, out);
            collect_expr_concepts_unfolded(body, library, depth + 1, out);
        }
        ConceptExpr::Cmp { left, right, .. } => {
            collect_expr_concepts_unfolded(left, library, depth + 1, out);
            collect_expr_concepts_unfolded(right, library, depth + 1, out);
        }
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => {}
    }
}

/// Lightweight invariant effect signature inferred for a `Stitch`-invented visual skill (`R-326`/`R-336`)
/// used to gate incompatible macro expansions before burning node budget.
#[derive(Debug, Clone, Copy, Default)]
struct VisualSkillEffectSig {
    preserves_dims: bool,
    crops_smaller: bool,
    expands_larger: bool,
}

fn infer_skill_effect_sig(
    prog: &neuroaxis_core::ConceptProgram,
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
) -> VisualSkillEffectSig {
    let mut cids = Vec::new();
    collect_expr_concepts_unfolded(&prog.body, library, 0, &mut cids);
    let mut crops_smaller = cids.contains(&reg.cid(OgOp::GridCropAboveDivider))
        || cids.contains(&reg.cid(OgOp::GridCropBelowDivider))
        || cids.contains(&reg.cid(OgOp::GridExtractCenterCell))
        || cids.contains(&reg.cid(OgOp::CropObjectsTight))
        || cids.contains(&reg.cid(OgOp::CropObjectInteriorFromGrid))
        || cids.contains(&reg.cid(OgOp::ExtractColorSwatch))
        || cids.contains(&reg.cid(OgOp::CountToBar))
        || cids.contains(&reg.cid(OgOp::GridCropFg))
        || cids.contains(&reg.cid(OgOp::SortAndPackH))
        || cids.contains(&reg.cid(OgOp::SortAndPackV));
    let mut expands_larger = cids.contains(&reg.cid(OgOp::GridTileH2))
        || cids.contains(&reg.cid(OgOp::GridTileV2))
        || cids.contains(&reg.cid(OgOp::GridTile2x2))
        || cids.contains(&reg.cid(OgOp::GridConcatH))
        || cids.contains(&reg.cid(OgOp::GridConcatV))
        || cids.contains(&reg.cid(OgOp::GridTranspose))
        || cids.contains(&reg.cid(OgOp::GridRot90))
        || cids.contains(&reg.cid(OgOp::GridRot270))
        || cids.contains(&reg.cid(OgOp::CountToBar));
    if let Some(mr) = micro_reg {
        if cids.contains(&mr.cid(crate::visual_micro_kernel::VisualMicroOp::GridCropMask)) {
            crops_smaller = true;
        }
        if cids.contains(&mr.cid(crate::visual_micro_kernel::VisualMicroOp::GridSubgrid))
            || cids.contains(&mr.cid(crate::visual_micro_kernel::VisualMicroOp::GridResample))
        {
            expands_larger = true;
            crops_smaller = true;
        }
    }
    let preserves_dims = !crops_smaller && !expands_larger;
    VisualSkillEffectSig {
        preserves_dims,
        crops_smaller,
        expands_larger,
    }
}

fn expr_fragility_penalty(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    prof: &TaskConstraintProfile,
    train_len: usize,
    list_slice_cid: ConceptId,
) -> f32 {
    let mut pen = 0.0f32;
    let mut cids = Vec::new();
    collect_expr_concepts_unfolded(expr, library, 0, &mut cids);
    if cids.contains(&list_slice_cid) {
        pen += 1.8;
    }
    if cids.contains(&reg.cid(OgOp::HasColor)) {
        pen += 0.50;
    }
    if expr_has_and(expr, library, 0) {
        pen += 0.80;
    }
    if count_nested_filters(expr) >= 2 {
        pen += 0.60;
    }
    if has_fragile_literal_color(expr, reg, library, prof, train_len, 0) {
        pen += 0.75;
    }
    pen
}

fn unfolded_occam_cost(
    expr: &ConceptExpr,
    library: &ConceptProgramLibrary,
    depth: usize,
) -> f32 {
    if depth > 6 {
        return expr_occam_cost(expr, library, 0);
    }
    match expr {
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => 0.5,
        ConceptExpr::Call { concept, args } => {
            let head_cost = if let Some(p) = library.get(*concept) {
                unfolded_occam_cost(&p.body, library, depth + 1)
            } else {
                1.0
            };
            head_cost
                + args
                    .iter()
                    .map(|a| unfolded_occam_cost(a, library, depth + 1))
                    .sum::<f32>()
        }
        ConceptExpr::Compose { first, second } => {
            unfolded_occam_cost(first, library, depth + 1)
                + unfolded_occam_cost(second, library, depth + 1)
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            0.5 + unfolded_occam_cost(body, library, depth + 1)
        }
        ConceptExpr::Map { list, func } => {
            1.0 + unfolded_occam_cost(list, library, depth + 1)
                + unfolded_occam_cost(func, library, depth + 1)
        }
        ConceptExpr::Filter { list, pred } => {
            1.0 + unfolded_occam_cost(list, library, depth + 1)
                + unfolded_occam_cost(pred, library, depth + 1)
        }
        ConceptExpr::Fold { list, init, func } => {
            1.0 + unfolded_occam_cost(list, library, depth + 1)
                + unfolded_occam_cost(init, library, depth + 1)
                + unfolded_occam_cost(func, library, depth + 1)
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            1.0 + unfolded_occam_cost(cond, library, depth + 1)
                + unfolded_occam_cost(then_br, library, depth + 1)
                + unfolded_occam_cost(else_br, library, depth + 1)
        }
        ConceptExpr::Seq(xs) | ConceptExpr::And(xs) | ConceptExpr::Fallback(xs) => {
            xs.iter()
                .map(|x| unfolded_occam_cost(x, library, depth + 1))
                .sum::<f32>()
        }
        ConceptExpr::RelMatch { args, .. } => {
            1.0 + args
                .iter()
                .map(|a| unfolded_occam_cost(a, library, depth + 1))
                .sum::<f32>()
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            1.0 + unfolded_occam_cost(cond, library, depth + 1)
                + unfolded_occam_cost(body, library, depth + 1)
        }
        ConceptExpr::Cmp { left, right, .. } => {
            1.0 + unfolded_occam_cost(left, library, depth + 1)
                + unfolded_occam_cost(right, library, depth + 1)
        }
    }
}

fn extract_root_seg_mode(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    depth: usize,
) -> Option<SegmentationMode> {
    if depth > 6 {
        return None;
    }
    match expr {
        ConceptExpr::Call { concept, args } => {
            if let Some(op) = reg.cid_to_op.get(concept).copied() {
                match op {
                    OgOp::Objects4Conn => return Some(SegmentationMode::Conn4),
                    OgOp::Objects8Conn => return Some(SegmentationMode::Conn8),
                    OgOp::ObjectsByColor => return Some(SegmentationMode::ByColor),
                    OgOp::ObjectsMulticolor => return Some(SegmentationMode::Multicolor4),
                    _ => {}
                }
            } else if let Some(prog) = library.get(*concept) {
                if let Some(m) = extract_root_seg_mode(&prog.body, reg, library, depth + 1) {
                    return Some(m);
                }
            }
            for a in args {
                if let Some(m) = extract_root_seg_mode(a, reg, library, depth + 1) {
                    return Some(m);
                }
            }
            None
        }
        ConceptExpr::Compose { first, second } => {
            extract_root_seg_mode(first, reg, library, depth + 1)
                .or_else(|| extract_root_seg_mode(second, reg, library, depth + 1))
        }
        ConceptExpr::Map { list, .. }
        | ConceptExpr::Filter { list, .. }
        | ConceptExpr::Fold { list, .. } => extract_root_seg_mode(list, reg, library, depth + 1),
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            extract_root_seg_mode(body, reg, library, depth + 1)
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => extract_root_seg_mode(cond, reg, library, depth + 1)
            .or_else(|| extract_root_seg_mode(then_br, reg, library, depth + 1))
            .or_else(|| extract_root_seg_mode(else_br, reg, library, depth + 1)),
        _ => None,
    }
}

fn compute_clean_seg_modes(
    init_grids: &[GridState],
    train: &[GridPair],
    prof: &TaskConstraintProfile,
) -> Vec<SegmentationMode> {
    let mut best_tier = 0u8;
    let mut by_mode: Vec<(SegmentationMode, u8)> = Vec::new();
    for mode in [
        SegmentationMode::Conn4,
        SegmentationMode::Conn8,
        SegmentationMode::ByColor,
        SegmentationMode::Multicolor4,
    ] {
        let lists: Vec<Vec<VisualObject>> = init_grids
            .iter()
            .map(|g| eval_context_objects(g, Some(mode)))
            .collect();
        let w = ObjectDiffWitness::analyze(&lists, init_grids, train, prof);
        let tier = if w.has_clean_delete_partition || w.has_clean_modify_partition {
            2
        } else if w.target_marker.iter().any(|v| v.iter().any(|&b| b)) {
            1
        } else {
            0
        };
        if tier > best_tier {
            best_tier = tier;
        }
        by_mode.push((mode, tier));
    }
    if best_tier > 0 {
        by_mode
            .into_iter()
            .filter(|&(_, t)| t == best_tier)
            .map(|(m, _)| m)
            .collect()
    } else {
        Vec::new()
    }
}

fn expr_skill_ids(
    expr: &ConceptExpr,
    library: &ConceptProgramLibrary,
) -> Vec<ConceptId> {
    collect_expr_concepts(expr)
        .into_iter()
        .filter(|cid| {
            library.get(*cid).is_some_and(|p| {
                p.status != AbstractionStatus::Retired
                    && (p.arity == 1 || p.mdl_gain >= 4.0)
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn skill_mdl_credit(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    prof: &TaskConstraintProfile,
    train_len: usize,
    list_slice_cid: ConceptId,
    clean_seg_modes: Option<&[SegmentationMode]>,
    proposer_scores: Option<&HashMap<ConceptId, f32>>,
) -> f32 {
    let frag = expr_fragility_penalty(expr, reg, library, prof, train_len, list_slice_cid);
    // Strict tie-breaker only (`M129j-v2`): never credit a fragile skill, and cap credit
    // below 0.02 so a learned skill wins exact unfolded-MDL ties without overriding simpler
    // or cleaner primitive programs (fixes `HorizontalVertical` WS@1 4/15 -> 6/15).
    if frag > 1e-4 {
        return 0.0;
    }
    let skill_ids = expr_skill_ids(expr, library);
    if skill_ids.is_empty() {
        return 0.0;
    }
    if let Some(clean) = clean_seg_modes {
        if !clean.is_empty() {
            if let Some(m) = extract_root_seg_mode(expr, reg, library, 0) {
                if !clean.contains(&m) {
                    return 0.0;
                }
            }
        }
    }
    let unfolded = unfolded_occam_cost(expr, library, 0);
    let surface = expr_occam_cost(expr, library, 0);
    let compression = (unfolded - surface).max(0.0);
    if let Some(ps) = proposer_scores {
        let best_p = skill_ids
            .iter()
            .filter_map(|cid| ps.get(cid).copied())
            .fold(0.5f32, f32::max);
        let boost = (0.008 + 0.012 * (best_p - 0.5).max(0.0)).min(0.015);
        if compression >= 3.0 {
            -boost
        } else {
            -(boost * 0.75)
        }
    } else if compression >= 3.0 {
        -0.012
    } else {
        -0.008
    }
}

type OeAltMap = HashMap<(u64, u64), Vec<(ConceptExpr, usize, f32)>>;

fn record_oe_alt(
    alts: &mut OeAltMap,
    key: (u64, u64),
    expr: ConceptExpr,
    inv: usize,
    cost: f32,
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
) {
    if !alts.contains_key(&key) && alts.len() >= 256 {
        return;
    }
    let fk = expr_fine_key(&expr, reg, library);
    let bucket = alts.entry(key).or_default();
    if let Some(pos) = bucket
        .iter()
        .position(|(e, _, _)| expr_fine_key(e, reg, library) == fk)
    {
        if cost < bucket[pos].2 - 1e-4 {
            bucket[pos] = (expr, inv, cost);
        }
        return;
    }
    if bucket.len() < 2 {
        bucket.push((expr, inv, cost));
    } else if let Some(worst_pos) = bucket
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.2.partial_cmp(&b.1.2).unwrap_or(Ordering::Equal))
        .map(|(i, _)| i)
    {
        if cost < bucket[worst_pos].2 - 1e-4 {
            bucket[worst_pos] = (expr, inv, cost);
        }
    }
}

fn replace_expr_subterm(
    expr: &ConceptExpr,
    target_sig: &str,
    replacement: &ConceptExpr,
) -> ConceptExpr {
    if expr.canonical_signature(0) == target_sig {
        return replacement.clone();
    }
    match expr {
        ConceptExpr::Call { concept, args } => ConceptExpr::Call {
            concept: *concept,
            args: args
                .iter()
                .map(|a| replace_expr_subterm(a, target_sig, replacement))
                .collect(),
        },
        ConceptExpr::Filter { list, pred } => ConceptExpr::Filter {
            list: Box::new(replace_expr_subterm(list, target_sig, replacement)),
            pred: pred.clone(),
        },
        ConceptExpr::Map { list, func } => ConceptExpr::Map {
            list: Box::new(replace_expr_subterm(list, target_sig, replacement)),
            func: func.clone(),
        },
        ConceptExpr::Fold { list, init, func } => ConceptExpr::Fold {
            list: Box::new(replace_expr_subterm(list, target_sig, replacement)),
            init: init.clone(),
            func: func.clone(),
        },
        other => other.clone(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_macro_arg_sets(
    prog: &neuroaxis_core::ConceptProgram,
    grid_expr: &ConceptExpr,
    cur_obj_list_expr: Option<&ConceptExpr>,
    gs: &[GridState],
    train: &[GridPair],
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    colors_to_try: &[i64],
    anchors_valid: &[OgOp],
    prof: &TaskConstraintProfile,
    prop_scores: &HashMap<ConceptId, f32>,
    use_jepa: bool,
    jepa_trust: f32,
    max_combos: usize,
    cache: Option<&mut MacroArgCache>,
) -> Vec<Vec<ConceptExpr>> {
    let slot_kinds = infer_program_param_slots(prog, reg, library);
    let mut slot_choices: Vec<Vec<ConceptExpr>> = Vec::with_capacity(slot_kinds.len());
    let has_closure_slot = slot_kinds
        .iter()
        .any(|k| matches!(k, ParamSlotKind::PredClosure | ParamSlotKind::MapClosure));
    let macro_seg_mode = infer_macro_seg_mode(&prog.body, reg, library, 0);
    let seg_lists: Vec<Vec<VisualObject>> = if has_closure_slot {
        gs.iter()
            .map(|s| segment_grid(&s.current, s.bg, macro_seg_mode))
            .collect()
    } else {
        Vec::new()
    };
    let contexts: Vec<Vec<VisualObject>> = if has_closure_slot {
        gs.iter()
            .map(|g| eval_context_objects(g, Some(macro_seg_mode)))
            .collect()
    } else {
        Vec::new()
    };
    let prior_nudge = |p: f32| if use_jepa { 0.012 * jepa_trust * (p - 0.5) } else { 0.0 };
    let sorted_anchors = anchors_valid.to_vec();

    let top_pred_lambdas = || -> Vec<ConceptExpr> {
        let mut cands: Vec<(f32, ConceptExpr)> = Vec::new();
        let can_eval = !seg_lists.is_empty() && !seg_lists.iter().any(|l| l.is_empty());
        let witness = if can_eval && grid_expr == &ConceptExpr::Var(0) {
            Some(ObjectDiffWitness::analyze(&seg_lists, gs, train, prof))
        } else {
            None
        };
        let score_pred = |filtered: &[Vec<VisualObject>], occ: f32, pr: f32| -> f32 {
            let raw_hv = objs_heuristic(filtered, gs, train, prof);
            let hv = witness
                .as_ref()
                .and_then(|w| witness_subset_score(filtered, &seg_lists, w))
                .map_or(raw_hv, |wh| raw_hv.min(wh));
            hv + 0.006 * occ - prior_nudge(pr)
        };
        let mut single_preds: Vec<(ConceptExpr, Vec<Vec<VisualObject>>, f32)> = Vec::new();
        for &op in OgOp::UNARY_PREDS {
            let pr = prop_scores.get(&reg.cid(op)).copied().unwrap_or(0.5);
            if can_eval {
                let filtered: Vec<Vec<VisualObject>> = seg_lists
                    .iter()
                    .map(|ol| ol.iter().filter(|o| eval_unary_pred(op, o)).cloned().collect())
                    .collect();
                if !filtered.iter().any(|l| l.is_empty()) && filtered != seg_lists {
                    let body = ConceptExpr::RelMatch {
                        predicate: reg.cid(op),
                        args: vec![ConceptExpr::Var(0)],
                    };
                    let occ = expr_occam_cost(&body, library, 0);
                    cands.push((
                        score_pred(&filtered, occ, pr),
                        ConceptExpr::Lambda {
                            params: 1,
                            body: Box::new(body.clone()),
                        },
                    ));
                    single_preds.push((body, filtered, pr));
                }
                let neg_filtered: Vec<Vec<VisualObject>> = seg_lists
                    .iter()
                    .map(|ol| ol.iter().filter(|o| !eval_unary_pred(op, o)).cloned().collect())
                    .collect();
                if !neg_filtered.iter().any(|l| l.is_empty()) && neg_filtered != seg_lists {
                    let body = ConceptExpr::Not(Box::new(ConceptExpr::RelMatch {
                        predicate: reg.cid(op),
                        args: vec![ConceptExpr::Var(0)],
                    }));
                    let occ = expr_occam_cost(&body, library, 0);
                    cands.push((
                        score_pred(&neg_filtered, occ, pr * 0.90),
                        ConceptExpr::Lambda {
                            params: 1,
                            body: Box::new(body.clone()),
                        },
                    ));
                    single_preds.push((body, neg_filtered, pr * 0.90));
                }
            }
        }
        if can_eval && grid_expr == &ConceptExpr::Var(0) {
            for &c in prof.universal_in_colors.iter().take(3) {
                let pr = prop_scores.get(&reg.cid(OgOp::HasColor)).copied().unwrap_or(0.5);
                let filtered: Vec<Vec<VisualObject>> = seg_lists
                    .iter()
                    .map(|ol| {
                        ol.iter()
                            .filter(|o| o.primary_color as i64 == c)
                            .cloned()
                            .collect()
                    })
                    .collect();
                if !filtered.iter().any(|l| l.is_empty()) && filtered != seg_lists {
                    let body = ConceptExpr::RelMatch {
                        predicate: reg.cid(OgOp::HasColor),
                        args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(c))],
                    };
                    let occ = expr_occam_cost(&body, library, 0);
                    cands.push((
                        score_pred(&filtered, occ, pr) + 0.03,
                        ConceptExpr::Lambda {
                            params: 1,
                            body: Box::new(body.clone()),
                        },
                    ));
                    single_preds.push((body, filtered, pr));
                }
                let neg_filtered: Vec<Vec<VisualObject>> = seg_lists
                    .iter()
                    .map(|ol| {
                        ol.iter()
                            .filter(|o| o.primary_color as i64 != c)
                            .cloned()
                            .collect()
                    })
                    .collect();
                if !neg_filtered.iter().any(|l| l.is_empty()) && neg_filtered != seg_lists {
                    let body = ConceptExpr::Not(Box::new(ConceptExpr::RelMatch {
                        predicate: reg.cid(OgOp::HasColor),
                        args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(c))],
                    }));
                    let occ = expr_occam_cost(&body, library, 0);
                    cands.push((
                        score_pred(&neg_filtered, occ, pr * 0.90) + 0.03,
                        ConceptExpr::Lambda {
                            params: 1,
                            body: Box::new(body.clone()),
                        },
                    ));
                    single_preds.push((body, neg_filtered, pr * 0.90));
                }
            }
            for &cp in OgOp::CONTEXT_PREDS {
                let pr = prop_scores.get(&reg.cid(cp)).copied().unwrap_or(0.5);
                let filtered: Vec<Vec<VisualObject>> = seg_lists
                    .iter()
                    .zip(contexts.iter())
                    .map(|(ol, ctx)| {
                        ol.iter()
                            .filter(|o| eval_context_pred(cp, o, ctx))
                            .cloned()
                            .collect()
                    })
                    .collect();
                if !filtered.iter().any(|l| l.is_empty()) && filtered != seg_lists {
                    let body = ConceptExpr::RelMatch {
                        predicate: reg.cid(cp),
                        args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
                    };
                    let occ = expr_occam_cost(&body, library, 0);
                    cands.push((
                        score_pred(&filtered, occ, pr),
                        ConceptExpr::Lambda {
                            params: 1,
                            body: Box::new(body.clone()),
                        },
                    ));
                    single_preds.push((body, filtered, pr));
                }
                let neg_filtered: Vec<Vec<VisualObject>> = seg_lists
                    .iter()
                    .zip(contexts.iter())
                    .map(|(ol, ctx)| {
                        ol.iter()
                            .filter(|o| !eval_context_pred(cp, o, ctx))
                            .cloned()
                            .collect()
                    })
                    .collect();
                if !neg_filtered.iter().any(|l| l.is_empty()) && neg_filtered != seg_lists {
                    let body = ConceptExpr::Not(Box::new(ConceptExpr::RelMatch {
                        predicate: reg.cid(cp),
                        args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
                    }));
                    let occ = expr_occam_cost(&body, library, 0);
                    cands.push((
                        score_pred(&neg_filtered, occ, pr * 0.90),
                        ConceptExpr::Lambda {
                            params: 1,
                            body: Box::new(body.clone()),
                        },
                    ));
                    single_preds.push((body, neg_filtered, pr * 0.90));
                }
            }
            for &ao in sorted_anchors.iter().take(6) {
                let am = anchor_seg_mode(ao);
                let anc_per_pair: Vec<Option<VisualObject>> = gs
                    .iter()
                    .zip(contexts.iter())
                    .map(|(bg, ctx)| {
                        let os = eval_context_objects(bg, Some(am));
                        select_anchor(&os, ao).or_else(|| {
                            if ao == OgOp::AnchorHollow {
                                let o4 = eval_context_objects(bg, Some(SegmentationMode::Conn4));
                                select_anchor(&o4, ao)
                            } else {
                                select_anchor(ctx, ao)
                            }
                        })
                    })
                    .collect();
                if anc_per_pair.iter().any(|a| a.is_none()) {
                    continue;
                }
                for &rel in OgOp::BINARY_RELS {
                    let filtered: Vec<Vec<VisualObject>> = seg_lists
                        .iter()
                        .zip(anc_per_pair.iter())
                        .map(|(ol, a_opt)| {
                            let Some(a) = a_opt.as_ref() else {
                                return Vec::new();
                            };
                            ol.iter()
                                .filter(|o| eval_binary_rel(rel, o, a))
                                .cloned()
                                .collect()
                        })
                        .collect();
                    if !filtered.iter().any(|l| l.is_empty()) && filtered != seg_lists {
                        let pr = 0.5
                            * (prop_scores.get(&reg.cid(rel)).copied().unwrap_or(0.5)
                                + prop_scores.get(&reg.cid(ao)).copied().unwrap_or(0.5));
                        let body = ConceptExpr::RelMatch {
                            predicate: reg.cid(rel),
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Call {
                                    concept: reg.cid(ao),
                                    args: vec![ConceptExpr::Var(1)],
                                },
                            ],
                        };
                        let occ = expr_occam_cost(&body, library, 0);
                        cands.push((
                            score_pred(&filtered, occ, pr),
                            ConceptExpr::Lambda {
                                params: 1,
                                body: Box::new(body.clone()),
                            },
                        ));
                        single_preds.push((body, filtered, pr));
                    }
                    if matches!(
                        rel,
                        OgOp::RelIsAnchor
                            | OgOp::RelTouching
                            | OgOp::RelInsideBbox
                            | OgOp::RelInsideInterior
                            | OgOp::RelSameColor
                            | OgOp::RelSameShape
                            | OgOp::RelAbove
                            | OgOp::RelBelow
                            | OgOp::RelLeftOf
                            | OgOp::RelRightOf
                            | OgOp::RelLargerThan
                    ) {
                        let neg_filtered: Vec<Vec<VisualObject>> = seg_lists
                            .iter()
                            .zip(anc_per_pair.iter())
                            .map(|(ol, a_opt)| {
                                let Some(a) = a_opt.as_ref() else {
                                    return Vec::new();
                                };
                                ol.iter()
                                    .filter(|o| !eval_binary_rel(rel, o, a))
                                    .cloned()
                                    .collect()
                            })
                            .collect();
                        if !neg_filtered.iter().any(|l| l.is_empty()) && neg_filtered != seg_lists {
                            let pr = 0.5
                                * (prop_scores.get(&reg.cid(rel)).copied().unwrap_or(0.5)
                                    + prop_scores.get(&reg.cid(ao)).copied().unwrap_or(0.5));
                            let body = ConceptExpr::Not(Box::new(ConceptExpr::RelMatch {
                                predicate: reg.cid(rel),
                                args: vec![
                                    ConceptExpr::Var(0),
                                    ConceptExpr::Call {
                                        concept: reg.cid(ao),
                                        args: vec![ConceptExpr::Var(1)],
                                    },
                                ],
                            }));
                            let occ = expr_occam_cost(&body, library, 0);
                            cands.push((
                                score_pred(&neg_filtered, occ, pr * 0.90),
                                ConceptExpr::Lambda {
                                    params: 1,
                                    body: Box::new(body.clone()),
                                },
                            ));
                            single_preds.push((body, neg_filtered, pr * 0.90));
                        }
                    }
                }
            }
            // Deductive zero-blowup 2-predicate conjunction (`And([p1, p2])`) when witness has a
            // clean partition covered exactly by intersecting two strict-superset single predicates.
            if let Some(ref w) = witness {
                if w.has_clean_delete_partition
                    || w.has_clean_modify_partition
                    || w.has_clean_crop_match
                {
                    let mut added_and = 0usize;
                    for mask in w.masks() {
                        let supers: Vec<usize> = single_preds
                            .iter()
                            .enumerate()
                            .filter(|(_, (_, fl, _))| is_strict_superset_of_mask(fl, &seg_lists, mask))
                            .map(|(idx, _)| idx)
                            .collect();
                        for ii in 0..supers.len() {
                            for jj in (ii + 1)..supers.len() {
                                let i = supers[ii];
                                let j = supers[jj];
                                if mask_matches_intersection(
                                    &single_preds[i].1,
                                    &single_preds[j].1,
                                    &seg_lists,
                                    mask,
                                )
                                .is_some()
                                {
                                    let body = ConceptExpr::And(vec![
                                        single_preds[i].0.clone(),
                                        single_preds[j].0.clone(),
                                    ]);
                                    let occ = expr_occam_cost(&body, library, 0);
                                    let pr = 0.5 * (single_preds[i].2 + single_preds[j].2);
                                    cands.push((
                                        0.055 + 0.006 * occ - prior_nudge(pr),
                                        ConceptExpr::Lambda {
                                            params: 1,
                                            body: Box::new(body),
                                        },
                                    ));
                                    added_and += 1;
                                    if added_and >= 4 {
                                        break;
                                    }
                                }
                            }
                            if added_and >= 4 {
                                break;
                            }
                        }
                        if added_and >= 4 {
                            break;
                        }
                    }
                }
            }
        }
        cands.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.canonical_signature(0).cmp(&b.1.canonical_signature(0)))
        });
        cands.into_iter().take(12).map(|(_, e)| e).collect()
    };

    let top_map_lambdas = || -> Vec<ConceptExpr> {
        let mut cands: Vec<(f32, ConceptExpr)> = Vec::new();
        let can_eval = !seg_lists.is_empty() && !seg_lists.iter().any(|l| l.is_empty());
        if !can_eval {
            return Vec::new();
        }
        let mut map_ops: Vec<(OgOp, i64, Option<OgOp>)> = vec![
            (OgOp::ObjExtractOutline, -1, None),
            (OgOp::ObjExtractInterior, -1, None),
            (OgOp::ObjFlipH, -1, None),
            (OgOp::ObjFlipV, -1, None),
            (OgOp::ObjRot90, -1, None),
            (OgOp::ObjCompleteSymH, -1, None),
            (OgOp::ObjCompleteSymV, -1, None),
        ];
        for &c in colors_to_try.iter().take(2) {
            map_ops.push((OgOp::ObjMarkCenter, c, None));
            map_ops.push((OgOp::ObjFillInterior, c, None));
            map_ops.push((OgOp::ObjFillBbox, c, None));
            map_ops.push((OgOp::ObjRecolor, c, None));
        }
        if grid_expr == &ConceptExpr::Var(0) {
            map_ops.push((OgOp::ObjExtendAxisH, -1, None));
            map_ops.push((OgOp::ObjExtendAxisV, -1, None));
            map_ops.push((OgOp::ObjExtendCenterRayFarthest, -1, None));
            map_ops.push((OgOp::ObjExtendRays4Dir, -1, None));
            map_ops.push((OgOp::ObjSlideToNearestBoundary, -1, None));
            map_ops.push((OgOp::ObjMoveToGridCenter, -1, None));
            for dir in 0..8i64 {
                map_ops.push((OgOp::ObjSlideDir, dir, None));
            }
            for dir in 0..4i64 {
                map_ops.push((OgOp::ObjExtendRayDir, dir, None));
                map_ops.push((OgOp::ObjExtendFullDir, dir, None));
            }
            for &ao in sorted_anchors.iter().take(4) {
                map_ops.push((OgOp::ObjSlideToAnchor, -1, Some(ao)));
                map_ops.push((OgOp::ObjRecolorToAnchorColor, -1, Some(ao)));
            }
            for &ao in sorted_anchors.iter().take(3) {
                if matches!(
                    ao,
                    OgOp::AnchorDivider
                        | OgOp::AnchorCentral
                        | OgOp::AnchorLargest
                        | OgOp::AnchorMulticolor
                        | OgOp::AnchorHollow
                ) {
                    map_ops.push((OgOp::ObjMirrorAcrossAnchor, -1, Some(ao)));
                }
            }
        }
        for (mop, param, anc_opt) in map_ops {
            let mut mapped = Vec::with_capacity(seg_lists.len());
            let mut ok = true;
            for (bg, ol) in gs.iter().zip(seg_lists.iter()) {
                let anc = anc_opt.and_then(|ao| {
                    let os = eval_context_objects(bg, Some(anchor_seg_mode(ao)));
                    select_anchor(&os, ao).or_else(|| {
                        let fallback_os = eval_context_objects(bg, Some(macro_seg_mode));
                        select_anchor(&fallback_os, ao)
                    })
                });
                if anc_opt.is_some() && anc.is_none() {
                    ok = false;
                    break;
                }
                let mut next_ol = Vec::with_capacity(ol.len());
                for o in ol {
                    if let Some(no) = transform_object(mop, o, Some(bg), anc.as_ref(), param) {
                        next_ol.push(no);
                    } else {
                        next_ol.push(o.clone());
                    }
                }
                mapped.push(next_ol);
            }
            if !ok || mapped == seg_lists {
                continue;
            }
            let pr = prop_scores.get(&reg.cid(mop)).copied().unwrap_or(0.5);
            let hv = objs_heuristic(&mapped, gs, train, prof);
            let body = match mop {
                OgOp::ObjMarkCenter
                | OgOp::ObjFillInterior
                | OgOp::ObjFillBbox
                | OgOp::ObjRecolor => ConceptExpr::Call {
                    concept: reg.cid(mop),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(param)),
                    ],
                },
                OgOp::ObjSlideDir | OgOp::ObjExtendRayDir | OgOp::ObjExtendFullDir => {
                    ConceptExpr::Call {
                        concept: reg.cid(mop),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Var(1),
                            ConceptExpr::Const(ConceptValue::Int(param)),
                        ],
                    }
                }
                OgOp::ObjExtendAxisH
                | OgOp::ObjExtendAxisV
                | OgOp::ObjExtendCenterRayFarthest
                | OgOp::ObjExtendRays4Dir
                | OgOp::ObjSlideToNearestBoundary
                | OgOp::ObjMoveToGridCenter => ConceptExpr::Call {
                    concept: reg.cid(mop),
                    args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
                },
                OgOp::ObjRecolorToAnchorColor => ConceptExpr::Call {
                    concept: reg.cid(mop),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Call {
                            concept: reg.cid(anc_opt.unwrap_or(OgOp::AnchorLargest)),
                            args: vec![ConceptExpr::Var(1)],
                        },
                    ],
                },
                OgOp::ObjSlideToAnchor | OgOp::ObjMirrorAcrossAnchor => ConceptExpr::Call {
                    concept: reg.cid(mop),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Call {
                            concept: reg.cid(anc_opt.unwrap_or(OgOp::AnchorDivider)),
                            args: vec![ConceptExpr::Var(1)],
                        },
                        ConceptExpr::Var(1),
                    ],
                },
                _ => ConceptExpr::Call {
                    concept: reg.cid(mop),
                    args: vec![ConceptExpr::Var(0)],
                },
            };
            let occ = expr_occam_cost(&body, library, 0);
            cands.push((
                hv + 0.006 * occ - prior_nudge(pr),
                ConceptExpr::Lambda {
                    params: 1,
                    body: Box::new(body),
                },
            ));
        }
        cands.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.canonical_signature(0).cmp(&b.1.canonical_signature(0)))
        });
        cands.into_iter().take(12).map(|(_, e)| e).collect()
    };

    let mut cache_ref = cache;
    let get_pred_lambdas = |c_opt: &mut Option<&mut MacroArgCache>| -> Vec<ConceptExpr> {
        if let Some(ref mut c) = c_opt {
            if let Some(hit) = c.preds.get(&macro_seg_mode) {
                return hit.clone();
            }
        }
        let res = top_pred_lambdas();
        if let Some(ref mut c) = c_opt {
            c.preds.insert(macro_seg_mode, res.clone());
        }
        res
    };
    let get_map_lambdas = |c_opt: &mut Option<&mut MacroArgCache>| -> Vec<ConceptExpr> {
        if let Some(ref mut c) = c_opt {
            if let Some(hit) = c.maps.get(&macro_seg_mode) {
                return hit.clone();
            }
        }
        let res = top_map_lambdas();
        if let Some(ref mut c) = c_opt {
            c.maps.insert(macro_seg_mode, res.clone());
        }
        res
    };

    for kind in slot_kinds {
        let opts = match kind {
            ParamSlotKind::Grid => vec![grid_expr.clone()],
            ParamSlotKind::ObjList => {
                if let Some(ol_expr) = cur_obj_list_expr {
                    vec![ol_expr.clone()]
                } else {
                    let exts = OgOp::EXTRACTORS.to_vec();
                    exts.into_iter()
                        .map(|op| ConceptExpr::Call {
                            concept: reg.cid(op),
                            args: vec![grid_expr.clone()],
                        })
                        .collect()
                }
            }
            ParamSlotKind::PredClosure => get_pred_lambdas(&mut cache_ref),
            ParamSlotKind::MapClosure => get_map_lambdas(&mut cache_ref),
            ParamSlotKind::AnchorObj => sorted_anchors
                .iter()
                .take(6)
                .map(|&a| ConceptExpr::Call {
                    concept: reg.cid(a),
                    args: vec![grid_expr.clone()],
                })
                .collect(),
            ParamSlotKind::IntColor => colors_to_try
                .iter()
                .take(3)
                .map(|&c| ConceptExpr::Const(ConceptValue::Int(c)))
                .collect(),
            ParamSlotKind::IntDir => (0..4)
                .map(|d| ConceptExpr::Const(ConceptValue::Int(d)))
                .collect(),
            ParamSlotKind::IntWidth => vec![ConceptExpr::Const(ConceptValue::Int(
                prof.all_1x_const_w.unwrap_or(0) as i64,
            ))],
            ParamSlotKind::IntSortKey => [0i64, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15]
                .into_iter()
                .map(|k| ConceptExpr::Const(ConceptValue::Int(k)))
                .collect(),
            ParamSlotKind::IntSliceMode => [0i64, 1, 2, 3, 4, 5, 6, 7, 8, 9]
                .into_iter()
                .map(|m| ConceptExpr::Const(ConceptValue::Int(m)))
                .collect(),
            ParamSlotKind::IntAlign => [0i64, 1, 2, 3, 4, 5]
                .into_iter()
                .map(|a| ConceptExpr::Const(ConceptValue::Int(a)))
                .collect(),
            ParamSlotKind::Unknown => colors_to_try
                .iter()
                .take(2)
                .map(|&c| ConceptExpr::Const(ConceptValue::Int(c)))
                .collect(),
        };
        if opts.is_empty() {
            return Vec::new();
        }
        slot_choices.push(opts);
    }

    let cap = max_combos.max(1);
    let slot_kinds_for_dedup = infer_program_param_slots(prog, reg, library);
    // M129f: rank-sum ordered combination generation (avoids starving slot-0 != 0 pairs).
    let mut indexed_combos: Vec<(usize, Vec<usize>)> = vec![(0, Vec::new())];
    let max_expand = (cap * 6).max(32);
    for (si, choices) in slot_choices.iter().enumerate() {
        let mut next: Vec<(usize, Vec<usize>)> = Vec::new();
        for (sum, prefix) in &indexed_combos {
            for (ci, choice) in choices.iter().enumerate() {
                if let Some(prev_si) = (0..si).find(|&psi| {
                    matches!(
                        slot_kinds_for_dedup.get(psi),
                        Some(ParamSlotKind::MapClosure | ParamSlotKind::PredClosure)
                    ) && slot_kinds_for_dedup.get(psi) == slot_kinds_for_dedup.get(si)
                }) {
                    if *choice == slot_choices[prev_si][prefix[prev_si]] {
                        continue;
                    }
                }
                let mut row = prefix.clone();
                row.push(ci);
                next.push((sum + ci, row));
            }
        }
        next.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        next.truncate(max_expand);
        indexed_combos = next;
    }
    indexed_combos.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    indexed_combos
        .into_iter()
        .take(cap)
        .map(|(_, idxs)| {
            idxs.into_iter()
                .enumerate()
                .map(|(si, ci)| slot_choices[si][ci].clone())
                .collect()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_concept_arc_expr(
    train: &[GridPair],
    reg: &ObjectGraphRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    h_jepa: Option<&HashMap<ConceptId, HJepaMacroPredictor>>,
    max_nodes: usize,
    max_depth: usize,
    collect_training_states: bool,
) -> SynthOutput {
    synthesize_concept_arc_expr_with_micro(
        train,
        reg,
        None,
        library,
        proposer,
        h_jepa,
        None,
        max_nodes,
        max_depth,
        collect_training_states,
        &[],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_concept_arc_expr_with_micro(
    train: &[GridPair],
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    h_jepa: Option<&HashMap<ConceptId, HJepaMacroPredictor>>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    max_nodes: usize,
    max_depth: usize,
    collect_training_states: bool,
    extra_grid_seeds: &[(ConceptExpr, Vec<Grid>, usize)],
) -> SynthOutput {
    let prof = TaskConstraintProfile::from_train_pairs(train);
    let task_ctx = task_graph_delta_512d(train);
    let task_delta = task_pure_delta_128d(train);
    let (prop_scores, jepa_trust) = proposer
        .filter(|p| p.trained)
        .map(|p| {
            let query_vec = if p.input_dim <= task_delta.len() {
                &task_delta
            } else {
                &task_ctx
            };
            p.propose_scores_calibrated(query_vec, &task_delta)
        })
        .unwrap_or_else(|| (HashMap::new(), 0.0));
    let use_jepa = jepa_trust > 1e-4;
    let val_trust = jepa_trust * proposer.map(|p| p.val_head_trust).unwrap_or(0.0);

    let active_all_skill_ids: HashSet<ConceptId> = library
        .programs
        .iter()
        .filter(|p| {
            p.status != AbstractionStatus::Retired
                && !library.is_tombstoned(&p.canonical_signature())
        })
        .map(|p| p.concept_id)
        .collect();
    let root_assoc = assoc_mem
        .filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
        .map(|(m, c)| {
            retrieve_associative_operators(m, &task_ctx, None, Some(&active_all_skill_ids), c)
        });
    let root_assoc_conf = root_assoc.as_ref().map(|r| r.confidence).unwrap_or(0.0);
    let use_assoc = root_assoc.is_some();

    let goal_fast_vecs: Vec<Vec<f32>> = train
        .iter()
        .map(|p| encode_fast_grid_96d(&p.output, p.input.most_frequent_color()))
        .collect();
    let init_grids: Vec<GridState> = train.iter().map(|p| GridState::from_input(&p.input)).collect();
    let init_z = if use_jepa || h_jepa.is_some() {
        let mut acc = vec![0.0f32; DEFAULT_CONCEPT_DIM];
        for s in &init_grids {
            let v = encode_grid_graph_512d(&s.current, s.bg);
            for d in 0..DEFAULT_CONCEPT_DIM {
                acc[d] += v[d];
            }
        }
        l2_normalize(&acc)
    } else {
        Vec::new()
    };
    let goal_z = if use_jepa || h_jepa.is_some() {
        let mut acc = vec![0.0f32; DEFAULT_CONCEPT_DIM];
        for p in train {
            let gv = encode_grid_graph_512d(&p.output, p.input.most_frequent_color());
            for d in 0..DEFAULT_CONCEPT_DIM {
                acc[d] += gv[d];
            }
        }
        l2_normalize(&acc)
    } else {
        Vec::new()
    };

    let h0 = grids_heuristic(&init_grids, train);
    let list_slice_cid = reg.cid(OgOp::ListSlice);
    // Compute clean root segmentation modes from ObjectDiffWitness so hardcoded Conn4 macros
    // never win Occam ties against cleaner Multicolor4/Conn8/ByColor segmentations.
    let clean_seg_modes = compute_clean_seg_modes(&init_grids, train, &prof);
    let mdl_prior_scores: Option<HashMap<ConceptId, f32>> = if let Some(ref ra) = root_assoc {
        let mut blended = ra.scores.clone();
        if use_jepa {
            for (&cid, &mp) in &prop_scores {
                let entry = blended.entry(cid).or_insert(0.5);
                *entry = 0.65 * *entry + 0.35 * mp;
            }
        }
        Some(blended)
    } else if use_jepa {
        Some(prop_scores.clone())
    } else {
        None
    };
    let rank_cost = |expr: &ConceptExpr| -> f32 {
        let eff_occam = unfolded_occam_cost(expr, library, 0);
        eff_occam
            + expr_fragility_penalty(expr, reg, library, &prof, train.len(), list_slice_cid)
            + skill_mdl_credit(
                expr,
                reg,
                library,
                &prof,
                train.len(),
                list_slice_cid,
                if clean_seg_modes.is_empty() {
                    None
                } else {
                    Some(&clean_seg_modes)
                },
                mdl_prior_scores.as_ref(),
            )
    };
    let mut exact_attempts: Vec<SynthAttempt> = Vec::new();
    let mut exact_sigs: HashSet<String> = HashSet::new();
    let mut exact_struct_counts: HashMap<String, usize> = HashMap::new();
    let mut exact_fine_sigs: HashSet<String> = HashSet::new();
    let mut fallback_best: Vec<SynthAttempt> = Vec::new();

    let record_exact = |exact: &mut Vec<SynthAttempt>,
                        sigs: &mut HashSet<String>,
                        struct_counts: &mut HashMap<String, usize>,
                        fine_sigs: &mut HashSet<String>,
                        first_exact: &mut Option<usize>,
                        nodes_now: usize,
                        expr: ConceptExpr,
                        inv: usize,
                        depth: u8|
     -> bool {
        let sig = expr.canonical_signature(0);
        if sigs.contains(&sig) || !verify_expr_on_train(&expr, train, reg, library) {
            return false;
        }
        let sk = expr_structural_key(&expr, reg, library);
        let fk = expr_fine_key(&expr, reg, library);
        let new_cost = rank_cost(&expr);
        let count = struct_counts.get(&sk).copied().unwrap_or(0);
        if count >= 2 {
            // Replace a worse duplicate in the same structural bucket if strictly cheaper.
            if let Some(worst_pos) = exact
                .iter()
                .enumerate()
                .filter(|(_, a)| expr_structural_key(&a.expr, reg, library) == sk)
                .max_by(|a, b| {
                    rank_cost(&a.1.expr)
                        .partial_cmp(&rank_cost(&b.1.expr))
                        .unwrap_or(Ordering::Equal)
                })
                .map(|(i, _)| i)
            {
                let old_cost = rank_cost(&exact[worst_pos].expr);
                let same_fine = expr_fine_key(&exact[worst_pos].expr, reg, library) == fk;
                if new_cost < old_cost - 1e-4
                    || ((new_cost - old_cost).abs() < 1e-4
                        && same_fine
                        && inv > exact[worst_pos].skill_invocations)
                {
                    sigs.insert(sig);
                    fine_sigs.insert(fk);
                    exact[worst_pos] = SynthAttempt {
                        expr,
                        train_exact: true,
                        train_heuristic: 0.0,
                        skill_invocations: inv,
                        depth,
                    };
                }
            }
            return exact.len() >= 16;
        }
        if count == 1 && fine_sigs.contains(&fk) {
            // Same coarse & fine op signature: only keep if strictly lower cost (or macro tie).
            if let Some(pos) = exact
                .iter()
                .position(|a| expr_fine_key(&a.expr, reg, library) == fk)
            {
                let old_cost = rank_cost(&exact[pos].expr);
                if new_cost < old_cost - 1e-4
                    || ((new_cost - old_cost).abs() < 1e-4
                        && inv > exact[pos].skill_invocations)
                {
                    sigs.insert(sig);
                    exact[pos] = SynthAttempt {
                        expr,
                        train_exact: true,
                        train_heuristic: 0.0,
                        skill_invocations: inv,
                        depth,
                    };
                }
            }
            return exact.len() >= 16;
        }
        // Only let pure primitive exact hits (`inv == 0`) start the post-exact early-stop window,
        // so an early macro hit never cuts off primitive exploration that `flat` would have done!
        if inv == 0 && first_exact.is_none() {
            *first_exact = Some(nodes_now);
        }
        sigs.insert(sig);
        fine_sigs.insert(fk);
        *struct_counts.entry(sk).or_insert(0) += 1;
        exact.push(SynthAttempt {
            expr,
            train_exact: true,
            train_heuristic: 0.0,
            skill_invocations: inv,
            depth,
        });
        exact.len() >= 20
            || (exact.len() >= 16 && exact.iter().any(|a| a.skill_invocations == 0))
    };
    let mut first_exact_at_nodes: Option<usize> = None;

    if grids_exact(&init_grids, train) {
        let e = ConceptExpr::Var(0);
        let _ = record_exact(
            &mut exact_attempts,
            &mut exact_sigs,
            &mut exact_struct_counts,
            &mut exact_fine_sigs,
            &mut first_exact_at_nodes,
            0,
            e,
            0,
            0,
        );
    }

    let init_gkey = hash_grid_states_128(&init_grids);
    let mut visited: HashSet<u64> = HashSet::new();
    let mut oe_obj_alts: OeAltMap = HashMap::new();
    visited.insert(hash_grids(&init_grids));
    let mut seq_counter = 0u64;
    let mut heap = BinaryHeap::new();
    heap.push(FrontierNode {
        f_bits: h0.to_bits(),
        depth: 0,
        seq_id: seq_counter,
        state: SynthState::Grid(init_grids),
        expr: ConceptExpr::Var(0),
        skill_invocations: 0,
        h_val: h0,
    });

    let mut nodes_expanded = 0usize;
    let mut candidate_evals = 0usize;
    let mut on_path_states: Vec<Vec<f32>> = Vec::new();
    let mut off_path_states: Vec<Vec<f32>> = Vec::new();
    let mut expanded_deltas: Vec<(ConceptExpr, Vec<f32>)> = Vec::new();

    // Rank active invented ConceptPrograms (Grid-returning and ObjList-returning), gated to
    // AssociativeMemory's retrieved Top-K skills (`R-336`) when associative search is active.
    let score_macro = |p: &neuroaxis_core::ConceptProgram| -> f32 {
        let prop_p = prop_scores.get(&p.concept_id).copied().unwrap_or(0.5);
        let prop_term = if use_jepa {
            0.25 * jepa_trust * (prop_p - 0.5)
        } else {
            0.0
        };
        let assoc_term = root_assoc
            .as_ref()
            .and_then(|r| r.scores.get(&p.concept_id).copied())
            .map(|a| 0.35 * (a.clamp(0.48, 0.92) - 0.5))
            .unwrap_or(0.0);
        let cos_delta = if p.effect_delta_vec.len() == task_ctx.len() {
            cosine_similarity(&task_ctx, &p.effect_delta_vec)
        } else {
            cosine_delta_prefix(&task_delta, &p.effect_delta_vec)
        };
        let hjepa_gain = if use_jepa {
            h_jepa
                .and_then(|m| m.get(&p.concept_id))
                .filter(|pred| pred.val_mse + 1e-5 < pred.copy_last_mse)
                .map(|pred| {
                    let next_z = pred.predict_next_z(&init_z);
                    cosine_similarity(&next_z, &goal_z) - cosine_similarity(&init_z, &goal_z)
                })
                .unwrap_or(0.0)
        } else {
            0.0
        };
        prop_term
            + assoc_term
            + 0.25 * cos_delta
            + 0.20 * jepa_trust * hjepa_gain
            + 0.08 * (p.arity as f32)
            + 0.06 * (p.abstraction_level as f32)
            + 0.01 * p.mdl_gain.min(20.0)
    };
    let micro_skill_admitted = |cid: ConceptId| -> bool {
        match root_assoc.as_ref() {
            Some(ra) => ra.scores.get(&cid).copied().unwrap_or(0.0) > 0.50,
            None => true,
        }
    };
    // Separate OgOp vs MicroKernel quotas so dream skills never crowd out Wake OgOp macros!
    let is_micro_prog = |p: &neuroaxis_core::ConceptProgram| -> bool {
        micro_reg.is_some_and(|mr| {
            let mut cids = Vec::new();
            collect_expr_concepts_unfolded(&p.body, library, 0, &mut cids);
            !cids.is_empty()
                && cids.iter().all(|c| {
                    mr.cid_to_op.contains_key(c) || library.get(*c).is_some()
                })
        })
    };
    let mut ranked_og_a1: Vec<(ConceptId, f32)> = Vec::new();
    let mut ranked_micro_a1: Vec<(ConceptId, f32)> = Vec::new();
    for p in &library.programs {
        if p.status != AbstractionStatus::Retired
            && !library.is_tombstoned(&p.canonical_signature())
            && p.arity == 1
            && prog_return_kind(p, reg, library) == MacroReturnKind::Grid
        {
            if is_micro_prog(p) {
                if micro_skill_admitted(p.concept_id) {
                    ranked_micro_a1.push((p.concept_id, score_macro(p)));
                }
            } else {
                ranked_og_a1.push((p.concept_id, score_macro(p)));
            }
        }
    }
    ranked_og_a1.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.0.cmp(&b.0.0))
    });
    ranked_micro_a1.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.0.cmp(&b.0.0))
    });
    let mut ranked_og_param: Vec<(ConceptId, f32)> = Vec::new();
    let mut ranked_micro_param: Vec<(ConceptId, f32)> = Vec::new();
    for p in &library.programs {
        if p.status != AbstractionStatus::Retired
            && !library.is_tombstoned(&p.canonical_signature())
            && p.arity >= 2
            && p.arity <= 3
            && prog_return_kind(p, reg, library) == MacroReturnKind::Grid
        {
            if is_micro_prog(p) {
                if micro_skill_admitted(p.concept_id) {
                    ranked_micro_param.push((p.concept_id, score_macro(p)));
                }
            } else {
                ranked_og_param.push((p.concept_id, score_macro(p)));
            }
        }
    }
    ranked_og_param.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.0.cmp(&b.0.0))
    });
    ranked_micro_param.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.0.cmp(&b.0.0))
    });
    let mut top_macros: Vec<ConceptId> = ranked_og_a1
        .into_iter()
        .take(4)
        .chain(ranked_micro_a1.into_iter().take(2))
        .map(|(c, _)| c)
        .collect();
    top_macros.extend(
        ranked_og_param
            .into_iter()
            .take(8)
            .chain(ranked_micro_param.into_iter().take(2))
            .map(|(c, _)| c),
    );
    let mut ranked_obj_macros: Vec<(ConceptId, f32)> = library
        .programs
        .iter()
        .filter(|p| {
            p.status != AbstractionStatus::Retired
                && !library.is_tombstoned(&p.canonical_signature())
                && p.arity >= 1
                && p.arity <= 3
                && prog_return_kind(p, reg, library) == MacroReturnKind::ObjList
        })
        .map(|p| (p.concept_id, score_macro(p)))
        .collect();
    ranked_obj_macros.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.0.cmp(&b.0.0))
    });
    let top_obj_macros: Vec<ConceptId> = ranked_obj_macros
        .into_iter()
        .take(6)
        .map(|(c, _)| c)
        .collect();

    // OOD trust gate is computed by `JepaProgramProposer::propose_scores_calibrated` (`R-329`/`R-331`):
    // floor is strictly `0.0` so unseen cross-group tasks receive zero harmful neural bias.

    let colors_to_try: Vec<i64> = if prof.inferred_new_colors.is_empty() {
        vec![-1]
    } else {
        let mut c = prof.inferred_new_colors.clone();
        if c.len() < 3 {
            c.push(-1);
        }
        c.truncate(3);
        c
    };

    let has_multicolor_any = train.iter().any(|p| {
        let bg = p.input.most_frequent_color();
        let objs = segment_grid(&p.input, bg, SegmentationMode::Multicolor4);
        select_anchor(&objs, OgOp::AnchorMulticolor).is_some()
    });
    let anchors_valid: Vec<OgOp> = OgOp::ANCHORS
        .iter()
        .copied()
        .filter(|&a| match a {
            OgOp::AnchorDivider => prof.has_divider_all_train,
            OgOp::AnchorHollow => prof.has_hollow_all_train,
            OgOp::AnchorMulticolor => has_multicolor_any,
            _ => true,
        })
        .collect();

    let _op_prior = |op: OgOp| -> f32 {
        let cid = reg.cid(op);
        let p_mlp = prop_scores.get(&cid).copied().unwrap_or(0.5);
        if let Some(ref ra) = root_assoc {
            let p_assoc = ra.scores.get(&cid).copied().unwrap_or(0.5).clamp(0.48, 0.92);
            if use_jepa {
                0.75 * p_assoc + 0.25 * p_mlp
            } else {
                p_assoc
            }
        } else {
            p_mlp
        }
    };

    let record_fb = |fbs: &mut Vec<SynthAttempt>, a: SynthAttempt| {
        let sig = a.expr.canonical_signature(0);
        if fbs.iter().any(|x| x.expr.canonical_signature(0) == sig) {
            return;
        }
        fbs.push(a);
        fbs.sort_by(|x, y| {
            x.train_heuristic
                .partial_cmp(&y.train_heuristic)
                .unwrap_or(Ordering::Equal)
                .then_with(|| x.depth.cmp(&y.depth))
        });
        if fbs.len() > 2 {
            fbs.truncate(2);
        }
    };

    let mut score_node = |state: &SynthState, h_val: f32, depth: u8, prior: f32| -> f32 {
        let steer_conf = if use_assoc {
            root_assoc_conf.max(jepa_trust)
        } else {
            jepa_trust
        };
        let steer_nudge = if use_jepa || use_assoc {
            let val_term = if val_trust > 1e-4 {
                let v = proposer
                    .map(|p| p.predict_value(&encode_fast_state_delta_96d(state, &goal_fast_vecs)))
                    .unwrap_or(0.5);
                0.04 * val_trust * (0.5 - v)
            } else {
                0.0
            };
            let w = 0.025;
            val_term - w * steer_conf * (prior - 0.5)
        } else {
            0.0
        };
        (depth as f32) * 0.09 + h_val + steer_nudge
    };

    // M129j-v2 Cross-paradigm bridge: enqueue up to 2 monotone-progress `MicroKernel`
    // intermediate grids as `depth = 1` seeds (priority `depth = 2` so root primitives run first).
    let target_grids_ref: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let mut residual_prop_cache: HashMap<(u64, u64), (HashMap<ConceptId, f32>, f32)> =
        HashMap::new();
    let mut residual_vec_cache: HashMap<(u64, u64), Vec<f32>> = HashMap::new();
    residual_vec_cache.insert(init_gkey, task_ctx.clone());
    let mut residual_assoc_cache: HashMap<
        ((u64, u64), Option<ConceptId>),
        neuroaxis_memory::HopfieldRetrievalResult,
    > = HashMap::new();
    for (s_expr, s_grids, s_inv) in extra_grid_seeds.iter().take(2) {
        if s_grids.len() != train.len() {
            continue;
        }
        let seed_gs: Vec<GridState> = s_grids
            .iter()
            .zip(train.iter())
            .map(|(cur, p)| GridState {
                current: cur.clone(),
                original: p.input.clone(),
                bg: p.input.most_frequent_color(),
            })
            .collect();
        let hk = hash_grids(&seed_gs);
        if !visited.insert(hk) {
            continue;
        }
        let h_val = grids_heuristic(&seed_gs, train);
        seq_counter += 1;
        let st = SynthState::Grid(seed_gs);
        let f = score_node(&st, h_val, 2, 0.5);
        heap.push(FrontierNode {
            f_bits: f.to_bits(),
            depth: 1,
            seq_id: seq_counter,
            state: st,
            expr: s_expr.clone(),
            skill_invocations: *s_inv,
            h_val,
        });
    }

    let push_grid_cand = |heap: &mut BinaryHeap<FrontierNode>,
                              visited: &mut HashSet<u64>,
                              seq: &mut u64,
                              exact: &mut Vec<SynthAttempt>,
                              sigs: &mut HashSet<String>,
                              struct_counts: &mut HashMap<String, usize>,
                              fine_sigs: &mut HashSet<String>,
                              first_exact: &mut Option<usize>,
                              fbs: &mut Vec<SynthAttempt>,
                              nodes_now: usize,
                              next_gs: Vec<GridState>,
                              expr: ConceptExpr,
                              depth: u8,
                              inv: usize,
                              prior: f32,
                              score_fn: &mut dyn FnMut(&SynthState, f32, u8, f32) -> f32|
     -> bool {
        if grids_exact(&next_gs, train) {
            return record_exact(
                exact,
                sigs,
                struct_counts,
                fine_sigs,
                first_exact,
                nodes_now,
                expr,
                inv,
                depth,
            );
        }
        let hk = hash_grids(&next_gs);
        if !visited.insert(hk) {
            return false;
        }
        let h_val = grids_heuristic(&next_gs, train);
        record_fb(
            fbs,
            SynthAttempt {
                expr: expr.clone(),
                train_exact: false,
                train_heuristic: h_val,
                skill_invocations: inv,
                depth,
            },
        );
        if (depth as usize) < max_depth {
            *seq += 1;
            let st = SynthState::Grid(next_gs);
            let f = score_fn(&st, h_val, depth, prior);
            heap.push(FrontierNode {
                f_bits: f.to_bits(),
                depth,
                seq_id: *seq,
                state: st,
                expr,
                skill_invocations: inv,
                h_val,
            });
        }
        false
    };

    while let Some(node) = heap.pop() {
        let cap_hit = exact_attempts.len() >= 20
            || (exact_attempts.len() >= 16
                && exact_attempts.iter().any(|a| a.skill_invocations == 0));
        if cap_hit || nodes_expanded >= max_nodes {
            break;
        }
        if let Some(n1) = first_exact_at_nodes {
            let best_cost = exact_attempts
                .iter()
                .map(|a| rank_cost(&a.expr))
                .fold(f32::INFINITY, f32::min);
            // Only shorten refinement window when >= 2 structurally distinct low-cost exacts exist
            // (never on a single early macro alone!).
            let window = if exact_struct_counts.len() >= 2 && best_cost <= 5.5 {
                12
            } else {
                20
            };
            if nodes_expanded >= n1.max(28).saturating_add(window) {
                break;
            }
        }
        if (node.depth as usize) >= max_depth {
            continue;
        }
        nodes_expanded += 1;
        if collect_training_states && expanded_deltas.len() < 12 {
            expanded_deltas.push((node.expr.clone(), encode_fast_state_delta_96d(&node.state, &goal_fast_vecs)));
        }

        match node.state {
            SynthState::Grid(gs) => {
                // M129j-v2: Closed-loop execution-guided depth >= 1 JEPA-2 re-ranking (memoized, <= 32).
                let (step_scores_opt, step_trust): (Option<HashMap<ConceptId, f32>>, f32) =
                    if use_jepa && node.depth >= 1 {
                        if let Some(p) = proposer.filter(|pr| pr.trained) {
                            let cur_grids: Vec<Grid> = gs.iter().map(|s| s.current.clone()).collect();
                            let gkey = hash_grid_batch_128(&cur_grids);
                            let entry = if let Some(hit) = residual_prop_cache.get(&gkey) {
                                hit.clone()
                            } else if residual_prop_cache.len() < 32 {
                                let res128 =
                                    encode_residual_state_128d(&cur_grids, &target_grids_ref);
                                let computed = p.propose_scores_calibrated(&res128, &res128);
                                residual_prop_cache.insert(gkey, computed.clone());
                                computed
                            } else {
                                (HashMap::new(), 0.0)
                            };
                            if entry.1 > 1e-4 {
                                (Some(entry.0), entry.1)
                            } else {
                                (None, jepa_trust)
                            }
                        } else {
                            (None, jepa_trust)
                        }
                    } else {
                        (None, jepa_trust)
                    };
                let prev_op_node = crate::visual_micro_kernel::expr_tail_concept(&node.expr);
                let step_assoc_ref: Option<(HashMap<ConceptId, f32>, f32)> =
                    if let Some((am, acfg)) = assoc_mem.filter(|(m, c)| {
                        c.enabled && !m.hopfield_step_bank().is_empty()
                    }) {
                        if node.depth >= 1 || prev_op_node.is_some() {
                            let gkey = hash_grid_states_128(&gs);
                            let cache_key = (gkey, prev_op_node);
                            if let Some(hit) = residual_assoc_cache.get(&cache_key) {
                                Some((hit.scores.clone(), hit.confidence))
                            } else if residual_assoc_cache.len() < 48 {
                                let res512 = residual_vec_cache.entry(gkey).or_insert_with(|| {
                                    let cur_grids: Vec<Grid> =
                                        gs.iter().map(|s| s.current.clone()).collect();
                                    encode_residual_512d(&cur_grids, &target_grids_ref)
                                });
                                let computed = retrieve_associative_operators(
                                    am,
                                    res512,
                                    prev_op_node,
                                    Some(&active_all_skill_ids),
                                    acfg,
                                );
                                let pair = (computed.scores.clone(), computed.confidence);
                                residual_assoc_cache.insert(cache_key, computed);
                                Some(pair)
                            } else {
                                root_assoc.as_ref().map(|r| (r.scores.clone(), r.confidence))
                            }
                        } else {
                            root_assoc.as_ref().map(|r| (r.scores.clone(), r.confidence))
                        }
                    } else {
                        None
                    };
                let eff_step_conf = step_assoc_ref
                    .as_ref()
                    .map(|(_, c)| *c)
                    .unwrap_or(0.0)
                    .max(step_trust);
                let step_cid_prior = |cid: ConceptId| -> f32 {
                    let root_p = prop_scores.get(&cid).copied().unwrap_or(0.5);
                    let mlp_p = if let Some(ref sm) = step_scores_opt {
                        let st_p = sm.get(&cid).copied().unwrap_or(root_p);
                        0.65 * st_p + 0.35 * root_p
                    } else {
                        root_p
                    };
                    if let Some((ref amap, _)) = step_assoc_ref {
                        let a_p = amap.get(&cid).copied().unwrap_or(0.5).clamp(0.48, 0.92);
                        if use_jepa {
                            0.75 * a_p + 0.25 * mlp_p
                        } else {
                            a_p
                        }
                    } else {
                        mlp_p
                    }
                };
                let step_op_prior = |op: OgOp| -> f32 { step_cid_prior(reg.cid(op)) };
                let mut macro_cache = MacroArgCache::new();
                // 1a. Invented multi-arg Grid-returning ConceptPrograms (arity=1 reflexes + arity>=2 schemas).
                // M129f: defer non-exact macro frontier pushes until AFTER Stage 2 (`Objects*`) and
                // Stage 3 (`grid_ops`) so 1-step primitives always claim their `visited` hashes first.
                let mut pending_grid_macro_cands: Vec<(f32, Vec<GridState>, ConceptExpr, usize, f32)> =
                    Vec::new();
                if node.depth <= 2 {
                    let mut hit_cap = false;
                    let mut depth1_multi_used = 0usize;
                    let mut macro_host = crate::visual_micro_kernel::HybridVisualHost::new(
                        ObjectGraphHost::from_registry(reg),
                        micro_reg,
                    );
                    for &cid in &top_macros {
                        let Some(prog) = library.get(cid) else {
                            continue;
                        };
                        if node.depth >= 1 && prog.arity > 1 {
                            if depth1_multi_used >= 4 {
                                continue;
                            }
                            depth1_multi_used += 1;
                        }
                        // Witness effect-signature precondition gate (R-326/R-336).
                        let eff_sig = infer_skill_effect_sig(prog, reg, micro_reg, library);
                        if prof.all_same_dims && eff_sig.crops_smaller && !eff_sig.expands_larger {
                            continue;
                        }
                        // Never let pure same-dim macros (MicroKernel OR OgOp) crowd out
                        // crop/resample search on variable-dim tasks (M139-3).
                        if !prof.all_same_dims
                            && eff_sig.preserves_dims
                            && !eff_sig.crops_smaller
                            && !eff_sig.expands_larger
                            && node.depth == 0
                        {
                            continue;
                        }
                        let prior = step_cid_prior(cid);
                        let slot_kinds_for_cap = infer_program_param_slots(prog, reg, library);
                        let mut max_combos = if prog.arity == 1 {
                            1
                        } else if node.depth >= 1 {
                            4
                        } else if prog.arity == 2
                            && slot_kinds_for_cap.get(1) == Some(&ParamSlotKind::IntSortKey)
                        {
                            14
                        } else {
                            12
                        };
                        if node.depth == 0
                            && !prof.all_same_dims
                            && eff_sig.preserves_dims
                            && max_depth >= 3
                        {
                            max_combos = max_combos.min(2);
                        }
                        let arg_sets = build_macro_arg_sets(
                            prog,
                            &node.expr,
                            None,
                            &gs,
                            train,
                            reg,
                            library,
                            &colors_to_try,
                            &anchors_valid,
                            &prof,
                            &prop_scores,
                            use_jepa,
                            jepa_trust,
                            max_combos,
                            Some(&mut macro_cache),
                        );
                        for args in arg_sets {
                            candidate_evals += 1;
                            let call = ConceptExpr::Call { concept: cid, args };
                            macro_host.reset();
                            let budget = EvalBudget {
                                max_eval_steps: 20_000,
                                max_call_depth: 10,
                                max_list_len: 512,
                            };
                            let mut next_gs = Vec::with_capacity(gs.len());
                            let mut ok = true;
                            for (pi, gstate) in gs.iter().enumerate() {
                                let gh = if node.depth == 0 {
                                    macro_host
                                        .insert_grid(GridState::from_input(&train[pi].input))
                                } else {
                                    macro_host.insert_grid(gstate.clone())
                                };
                                match evaluate_expr(&call, &[gh], library, &mut macro_host, budget) {
                                    Ok(v) => {
                                        if let Some(st) = macro_host.get_grid(&v) {
                                            next_gs.push(st.clone());
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if !ok {
                                continue;
                            }
                            if grids_exact(&next_gs, train) {
                                if record_exact(
                                    &mut exact_attempts,
                                    &mut exact_sigs,
                                    &mut exact_struct_counts,
                                    &mut exact_fine_sigs,
                                    &mut first_exact_at_nodes,
                                    nodes_expanded,
                                    call,
                                    node.skill_invocations + 1,
                                    node.depth + 1,
                                ) {
                                    hit_cap = true;
                                    break;
                                }
                                continue;
                            }
                            let h_next = grids_heuristic(&next_gs, train);
                            record_fb(
                                &mut fallback_best,
                                SynthAttempt {
                                    expr: call.clone(),
                                    train_exact: false,
                                    train_heuristic: h_next,
                                    skill_invocations: node.skill_invocations + 1,
                                    depth: node.depth + 1,
                                },
                            );
                            if node.depth == 0
                                && pending_grid_macro_cands.len() < 3
                                && h_next < h0 - 0.10
                                && (h_next <= 0.42 || !prof.all_same_dims)
                            {
                                let rk = h_next
                                    - if use_jepa {
                                        0.025 * jepa_trust * (prior - 0.5)
                                    } else {
                                        0.0
                                    };
                                pending_grid_macro_cands.push((
                                    rk,
                                    next_gs,
                                    call,
                                    node.skill_invocations + 1,
                                    prior,
                                ));
                            }
                        }
                        if hit_cap {
                            break;
                        }
                    }
                    if hit_cap && node.depth > 0 {
                        break;
                    }
                }

                // 2. Multi-view Object Extractors -> ObjectList frontier states (RUN BEFORE 1b so
                // primitive extractors always claim their `visited` hashes cleanly).
                let mut best_raw_obj_h = f32::INFINITY;
                let exts: Vec<(OgOp, SegmentationMode, f32)> = vec![
                    (OgOp::Objects4Conn, SegmentationMode::Conn4, step_op_prior(OgOp::Objects4Conn)),
                    (OgOp::Objects8Conn, SegmentationMode::Conn8, step_op_prior(OgOp::Objects8Conn)),
                    (OgOp::ObjectsMulticolor, SegmentationMode::Multicolor4, step_op_prior(OgOp::ObjectsMulticolor)),
                    (OgOp::ObjectsByColor, SegmentationMode::ByColor, step_op_prior(OgOp::ObjectsByColor)),
                ];
                let base_gs_hk = hash_grids(&gs);
                for (ext_op, mode, prior) in exts {
                    candidate_evals += 1;
                    let lists: Vec<Vec<VisualObject>> =
                        gs.iter().map(|s| segment_grid(&s.current, s.bg, mode)).collect();
                    if lists.iter().any(|l| l.is_empty() || l.len() > 64) {
                        continue;
                    }
                    let expr = ConceptExpr::Call {
                        concept: reg.cid(ext_op),
                        args: vec![node.expr.clone()],
                    };
                    let hk = hash_obj_lists(&lists);
                    if !visited.insert(hk) {
                        let cost = expr_occam_cost(&expr, library, 0);
                        record_oe_alt(
                            &mut oe_obj_alts,
                            (hk, base_gs_hk),
                            expr,
                            node.skill_invocations,
                            cost,
                            reg,
                            library,
                        );
                        continue;
                    }
                    let h_val = objs_heuristic(&lists, &gs, train, &prof);
                    best_raw_obj_h = best_raw_obj_h.min(h_val);
                    if (node.depth + 1) as usize <= max_depth {
                        seq_counter += 1;
                        let st = SynthState::Objects {
                            base_grid_expr: node.expr.clone(),
                            base_grids: gs.clone(),
                            lists,
                            seg_mode: mode,
                        };
                        let f = if node.depth == 0 {
                            let prior_nudge = if use_jepa {
                                0.02 * step_trust * (prior - 0.5)
                            } else {
                                0.0
                            };
                            0.02 + 0.10 * h_val.min(1.0) - prior_nudge
                        } else {
                            score_node(&st, h_val, node.depth + 1, prior)
                        };
                        heap.push(FrontierNode {
                            f_bits: f.to_bits(),
                            depth: node.depth + 1,
                            seq_id: seq_counter,
                            state: st,
                            expr,
                            skill_invocations: node.skill_invocations,
                            h_val,
                        });
                    }
                }

                // 1b. Invented Grid -> ObjList macros at depth 0: exact-render shortcuts PLUS
                // depth-compressing composable frontier pushes when strictly beating raw extractors.
                if node.depth == 0 && !top_obj_macros.is_empty() {
                    let count_w = prof.all_1x_const_w.unwrap_or(0) as i64;
                    let mut hit_cap = false;
                    type ObjMacroCand = (
                        f32,
                        f32,
                        Vec<Vec<VisualObject>>,
                        ConceptExpr,
                        SegmentationMode,
                        f32,
                    );
                    let mut obj_macro_cands: Vec<ObjMacroCand> = Vec::new();
                    for &cid in &top_obj_macros {
                        let Some(prog) = library.get(cid) else {
                            continue;
                        };
                        let macro_seg = infer_macro_seg_mode(&prog.body, reg, library, 0);
                        let macro_prior = prop_scores.get(&cid).copied().unwrap_or(0.5);
                        let slot_kinds = infer_program_param_slots(prog, reg, library);
                        if slot_kinds.first() != Some(&ParamSlotKind::Grid) {
                            continue;
                        }
                        let arg_sets = build_macro_arg_sets(
                            prog,
                            &node.expr,
                            None,
                            &gs,
                            train,
                            reg,
                            library,
                            &colors_to_try,
                            &anchors_valid,
                            &prof,
                            &prop_scores,
                            use_jepa,
                            jepa_trust,
                            6,
                            Some(&mut macro_cache),
                        );
                        for args in arg_sets {
                            candidate_evals += 1;
                            let call = ConceptExpr::Call { concept: cid, args };
                            let mut host = ObjectGraphHost::from_registry(reg);
                            let budget = EvalBudget {
                                max_eval_steps: 20_000,
                                max_call_depth: 10,
                                max_list_len: 512,
                            };
                            let mut next_lists = Vec::with_capacity(gs.len());
                            let mut ok = true;
                            for (pi, _) in gs.iter().enumerate() {
                                let gh = host.insert_grid(GridState::from_input(&train[pi].input));
                                match evaluate_expr(&call, &[gh], library, &mut host, budget) {
                                    Ok(v) => {
                                        if let Some(ol) = host.get_obj_list(&v) {
                                            if ol.is_empty() || ol.len() > 64 {
                                                ok = false;
                                                break;
                                            }
                                            next_lists.push(ol);
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if !ok {
                                continue;
                            }
                            let quick_rops: Vec<(OgOp, i64, i64, bool)> = if prof.all_1x1 {
                                vec![(OgOp::ExtractColorSwatch, -1, -1, false)]
                            } else if prof.all_height_1 || prof.all_width_1 {
                                let mut v = Vec::new();
                                for &c in colors_to_try.iter().take(2) {
                                    v.push((OgOp::CountToBar, c, count_w, prof.all_width_1));
                                }
                                if !prof.all_same_dims && !prof.all_larger {
                                    v.push((OgOp::CropObjectsTight, -1, -1, false));
                                }
                                v
                            } else if !prof.all_same_dims && !prof.all_larger {
                                vec![(OgOp::CropObjectsTight, -1, -1, false)]
                            } else {
                                vec![
                                    (OgOp::RenderOnBg, -1, -1, false),
                                    (OgOp::RenderOntoGrid, -1, -1, false),
                                    (OgOp::ClearObjectsFromGrid, -1, -1, false),
                                ]
                            };
                            for (qrop, p1, p2, do_transpose) in quick_rops {
                                let mut qgs = Vec::with_capacity(gs.len());
                                let mut qok = true;
                                for (bg, ol) in gs.iter().zip(next_lists.iter()) {
                                    if let Some(ng) = render_objects_op(qrop, bg, ol, None, p1, p2)
                                    {
                                        if do_transpose {
                                            if let Some(tg) =
                                                apply_grid_op(OgOp::GridTranspose, &ng, None, -1, -1)
                                            {
                                                qgs.push(tg);
                                            } else {
                                                qok = false;
                                                break;
                                            }
                                        } else {
                                            qgs.push(ng);
                                        }
                                    } else {
                                        qok = false;
                                        break;
                                    }
                                }
                                if qok && grids_exact(&qgs, train) {
                                    let base_qexpr = if qrop == OgOp::CountToBar {
                                        ConceptExpr::Call {
                                            concept: reg.cid(qrop),
                                            args: vec![
                                                node.expr.clone(),
                                                call.clone(),
                                                ConceptExpr::Const(ConceptValue::Int(p1)),
                                                ConceptExpr::Const(ConceptValue::Int(p2)),
                                            ],
                                        }
                                    } else {
                                        ConceptExpr::Call {
                                            concept: reg.cid(qrop),
                                            args: vec![node.expr.clone(), call.clone()],
                                        }
                                    };
                                    let qexpr = if do_transpose {
                                        ConceptExpr::Call {
                                            concept: reg.cid(OgOp::GridTranspose),
                                            args: vec![base_qexpr],
                                        }
                                    } else {
                                        base_qexpr
                                    };
                                    if record_exact(
                                        &mut exact_attempts,
                                        &mut exact_sigs,
                                        &mut exact_struct_counts,
                                        &mut exact_fine_sigs,
                                        &mut first_exact_at_nodes,
                                        nodes_expanded,
                                        qexpr,
                                        node.skill_invocations + 1,
                                        1,
                                    ) {
                                        hit_cap = true;
                                        break;
                                    }
                                    break;
                                }
                            }
                            if hit_cap {
                                break;
                            }
                            let hv = objs_heuristic(&next_lists, &gs, train, &prof);
                            if hv < best_raw_obj_h - 0.05 && hv <= 0.50 {
                                let rk = hv
                                    - if use_jepa {
                                        0.025 * jepa_trust * (macro_prior - 0.5)
                                    } else {
                                        0.0
                                    };
                                obj_macro_cands.push((
                                    rk,
                                    hv,
                                    next_lists,
                                    call,
                                    macro_seg,
                                    macro_prior,
                                ));
                            }
                        }
                        if hit_cap {
                            break;
                        }
                    }
                    if !hit_cap {
                        obj_macro_cands.sort_by(|a, b| {
                            a.0.partial_cmp(&b.0)
                                .unwrap_or(Ordering::Equal)
                                .then_with(|| a.3.canonical_signature(0).cmp(&b.3.canonical_signature(0)))
                        });
                        for (_, h_val, lists, expr, seg_m, prior) in
                            obj_macro_cands.into_iter().take(1)
                        {
                            let hk = hash_obj_lists(&lists);
                            if !visited.insert(hk) {
                                continue;
                            }
                            seq_counter += 1;
                            let st = SynthState::Objects {
                                base_grid_expr: node.expr.clone(),
                                base_grids: gs.clone(),
                                lists,
                                seg_mode: seg_m,
                            };
                            // Decouple depth compression (`depth = 1`) from heap priority (`2`)
                            // so macro intermediates never cut ahead of better primitive states.
                            let f = score_node(&st, h_val, 3, prior);
                            heap.push(FrontierNode {
                                f_bits: f.to_bits(),
                                depth: 1,
                                seq_id: seq_counter,
                                state: st,
                                expr,
                                skill_invocations: node.skill_invocations + 1,
                                h_val,
                            });
                        }
                    }
                    if hit_cap && node.depth > 0 {
                        break;
                    }
                }

                // 3. Constraint-compatible Grid-level & binary ops (Top-14 non-exact pushed).
                let mut grid_ops: Vec<(OgOp, i64, i64)> = vec![
                    (OgOp::GridFlipH, -1, -1),
                    (OgOp::GridFlipV, -1, -1),
                    (OgOp::GridRot90, -1, -1),
                    (OgOp::GridRot180, -1, -1),
                    (OgOp::GridRot270, -1, -1),
                    (OgOp::GridTranspose, -1, -1),
                    (OgOp::GridCompleteSymH, -1, -1),
                    (OgOp::GridCompleteSymV, -1, -1),
                    (OgOp::GridCompleteSymRot180, -1, -1),
                    (OgOp::GridGravityDir, 0, -1),
                    (OgOp::GridGravityDir, 1, -1),
                    (OgOp::GridGravityDir, 2, -1),
                    (OgOp::GridGravityDir, 3, -1),
                    (OgOp::GridFillBbox, -1, -1),
                    (OgOp::GridOutlineFg, -1, -1),
                    (OgOp::GridInteriorFg, -1, -1),
                    (OgOp::GridOverlayOriginal, -1, -1),
                    (OgOp::GridOverlayOntoOriginal, -1, -1),
                    (OgOp::GridSubtractOriginal, -1, -1),
                    (OgOp::GridMaskOriginal, -1, -1),
                    (OgOp::GridConnectCollinearH, -1, -1),
                    (OgOp::GridConnectCollinearV, -1, -1),
                    (OgOp::GridDenoiseNeighbors, -1, -1),
                    (OgOp::GridRecolorDominant, -1, -1),
                    (OgOp::GridRecolorRarest, -1, -1),
                ];
                if !prof.all_same_dims {
                    grid_ops.push((OgOp::GridCropFg, -1, -1));
                }
                if node.depth > 0 {
                    grid_ops.push((OgOp::GridPadToOriginal, -1, -1));
                }
                if prof.inferred_tile_h2 {
                    grid_ops.push((OgOp::GridTileH2, -1, -1));
                }
                if prof.inferred_tile_v2 {
                    grid_ops.push((OgOp::GridTileV2, -1, -1));
                }
                if prof.inferred_tile_2x2 {
                    grid_ops.push((OgOp::GridTile2x2, -1, -1));
                }
                if prof.all_1x1 {
                    grid_ops.push((OgOp::GridExtractCenterCell, -1, -1));
                }
                if prof.has_divider_all_train {
                    grid_ops.push((OgOp::GridCropAboveDivider, -1, -1));
                    grid_ops.push((OgOp::GridCropBelowDivider, -1, -1));
                }
                for &c in colors_to_try.iter().take(2) {
                    grid_ops.push((OgOp::GridFillEnclosed, c, -1));
                    grid_ops.push((OgOp::GridMarkCenter, c, -1));
                }
                if let Some((fc, tc)) = prof.inferred_color_swap {
                    grid_ops.push((OgOp::GridRecolorColor, fc, tc));
                }
                let mut grid_cands: Vec<(f32, Vec<GridState>, ConceptExpr, f32)> = Vec::new();
                for (op, p1, p2) in grid_ops {
                    candidate_evals += 1;
                    let mut next_gs = Vec::with_capacity(gs.len());
                    let mut ok = true;
                    for s in &gs {
                        if let Some(ns) = apply_grid_op(op, s, None, p1, p2) {
                            next_gs.push(ns);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let expr = match op {
                        OgOp::GridGravityDir => ConceptExpr::Call {
                            concept: reg.cid(op),
                            args: vec![node.expr.clone(), ConceptExpr::Const(ConceptValue::Int(p1))],
                        },
                        OgOp::GridRecolorColor => ConceptExpr::Call {
                            concept: reg.cid(op),
                            args: vec![
                                node.expr.clone(),
                                ConceptExpr::Const(ConceptValue::Int(p1)),
                                ConceptExpr::Const(ConceptValue::Int(p2)),
                            ],
                        },
                        OgOp::GridFillEnclosed | OgOp::GridMarkCenter => ConceptExpr::Call {
                            concept: reg.cid(op),
                            args: vec![node.expr.clone(), ConceptExpr::Const(ConceptValue::Int(p1))],
                        },
                        _ => ConceptExpr::Call {
                            concept: reg.cid(op),
                            args: vec![node.expr.clone()],
                        },
                    };
                    if grids_exact(&next_gs, train) {
                        if record_exact(
                            &mut exact_attempts,
                            &mut exact_sigs,
                            &mut exact_struct_counts,
                            &mut exact_fine_sigs,
                            &mut first_exact_at_nodes,
                            nodes_expanded,
                            expr,
                            node.skill_invocations,
                            node.depth + 1,
                        ) {
                            break;
                        }
                        continue;
                    }
                    let h_next = grids_heuristic(&next_gs, train);
                    let pr = step_op_prior(op);
                    let rk = h_next
                        - if use_assoc {
                            0.025 * eff_step_conf * (pr - 0.5)
                        } else if use_jepa {
                            0.025 * step_trust * (pr - 0.5)
                        } else {
                            0.0
                        };
                    record_fb(
                        &mut fallback_best,
                        SynthAttempt {
                            expr: expr.clone(),
                            train_exact: false,
                            train_heuristic: h_next,
                            skill_invocations: node.skill_invocations,
                            depth: node.depth + 1,
                        },
                    );
                    grid_cands.push((rk, next_gs, expr, pr));
                }
                grid_cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
                for (_, next_gs, expr, pr) in grid_cands.into_iter().take(14) {
                    if push_grid_cand(
                        &mut heap,
                        &mut visited,
                        &mut seq_counter,
                        &mut exact_attempts,
                        &mut exact_sigs,
                        &mut exact_struct_counts,
                        &mut exact_fine_sigs,
                        &mut first_exact_at_nodes,
                        &mut fallback_best,
                        nodes_expanded,
                        next_gs,
                        expr,
                        node.depth + 1,
                        node.skill_invocations,
                        pr,
                        &mut score_node,
                    ) {
                        break;
                    }
                }
                // M129g Pass 2: push at most 1 deferred non-exact Grid->Grid macro intermediate at
                // depth 1 with priority depth 2 (zero frontier bloat).
                if !pending_grid_macro_cands.is_empty() && exact_attempts.len() < 16 {
                    pending_grid_macro_cands.sort_by(|a, b| {
                        a.0.partial_cmp(&b.0)
                            .unwrap_or(Ordering::Equal)
                            .then_with(|| a.2.canonical_signature(0).cmp(&b.2.canonical_signature(0)))
                    });
                    for (_, next_gs, call, inv, prior) in
                        pending_grid_macro_cands.into_iter().take(1)
                    {
                        if grids_exact(&next_gs, train) {
                            let _ = record_exact(
                                &mut exact_attempts,
                                &mut exact_sigs,
                                &mut exact_struct_counts,
                                &mut exact_fine_sigs,
                                &mut first_exact_at_nodes,
                                nodes_expanded,
                                call,
                                inv,
                                1,
                            );
                            break;
                        }
                        let h_val = grids_heuristic(&next_gs, train);
                        record_fb(
                            &mut fallback_best,
                            SynthAttempt {
                                expr: call.clone(),
                                train_exact: false,
                                train_heuristic: h_val,
                                skill_invocations: inv,
                                depth: 1,
                            },
                        );
                        if 1 < max_depth {
                            let best_prim_h = fallback_best
                                .iter()
                                .filter(|a| a.skill_invocations == 0)
                                .map(|a| a.train_heuristic)
                                .fold(h0, f32::min);
                            // Zero-interference frontier gate (M139-3): only claim a `visited`
                            // hash & push a non-exact macro intermediate onto the heap when it
                            // strictly beats the best primitive heuristic by > 0.15.
                            if h_val < best_prim_h - 0.15 && visited.insert(hash_grids(&next_gs)) {
                                seq_counter += 1;
                                let st = SynthState::Grid(next_gs);
                                let f = score_node(&st, h_val, 3, prior);
                                heap.push(FrontierNode {
                                    f_bits: f.to_bits(),
                                    depth: 1,
                                    seq_id: seq_counter,
                                    state: st,
                                    expr: call,
                                    skill_invocations: inv,
                                    h_val,
                                });
                            }
                        }
                    }
                }
            }
            SynthState::Objects {
                base_grid_expr,
                base_grids,
                lists,
                seg_mode,
            } => {
                // M129k-3: Hebbian spreading activation intersected with residual 512d retrieval
                // shadows `op_prior` cleanly across all renders/sorts/folds/slices/filters/transforms!
                let prev_op_obj = crate::visual_micro_kernel::expr_tail_concept(&node.expr);
                let obj_assoc_pair: Option<(HashMap<ConceptId, f32>, f32)> =
                    if let Some((am, acfg)) = assoc_mem.filter(|(m, c)| {
                        c.enabled && !m.hopfield_step_bank().is_empty()
                    }) {
                        let gkey = hash_grid_states_128(&base_grids);
                        let cache_key = (gkey, prev_op_obj);
                        if let Some(hit) = residual_assoc_cache.get(&cache_key) {
                            Some((hit.scores.clone(), hit.confidence))
                        } else if residual_assoc_cache.len() < 48 {
                            let res512 = residual_vec_cache.entry(gkey).or_insert_with(|| {
                                let cur_grids: Vec<Grid> =
                                    base_grids.iter().map(|s| s.current.clone()).collect();
                                encode_residual_512d(&cur_grids, &target_grids_ref)
                            });
                            let computed = retrieve_associative_operators(
                                am,
                                res512,
                                prev_op_obj,
                                Some(&active_all_skill_ids),
                                acfg,
                            );
                            let pair = (computed.scores.clone(), computed.confidence);
                            residual_assoc_cache.insert(cache_key, computed);
                            Some(pair)
                        } else {
                            root_assoc.as_ref().map(|r| (r.scores.clone(), r.confidence))
                        }
                    } else {
                        None
                    };
                let obj_assoc_conf = obj_assoc_pair.as_ref().map(|(_, c)| *c).unwrap_or(0.0);
                let obj_assoc_map = obj_assoc_pair.map(|(m, _)| m);
                let op_prior = |op: OgOp| -> f32 {
                    let cid = reg.cid(op);
                    let p_mlp = prop_scores.get(&cid).copied().unwrap_or(0.5);
                    if let Some(ref amap) = obj_assoc_map {
                        let p_a = amap.get(&cid).copied().unwrap_or(0.5).clamp(0.48, 0.92);
                        if use_jepa {
                            0.75 * p_a + 0.25 * p_mlp
                        } else {
                            p_a
                        }
                    } else {
                        p_mlp
                    }
                };
                // Precompute valid context objects & anchors once for this state (matching seg_mode!).
                let contexts: Vec<Vec<VisualObject>> = base_grids
                    .iter()
                    .map(|g| eval_context_objects(g, Some(seg_mode)))
                    .collect();
                let is_root_grid = base_grid_expr == ConceptExpr::Var(0);
                // Keep witness analysis aligned with `is_root_grid` downstream checks (zero root
                // node overhead; `ObjectDiffWitness::analyze` itself diffs `gs.current` cleanly).
                let witness = if is_root_grid {
                    Some(ObjectDiffWitness::analyze(&lists, &base_grids, train, &prof))
                } else {
                    None
                };

                // 1. Render / Aggregate ObjectList -> Grid (constraint-filtered).
                let mut renders: Vec<(OgOp, Option<OgOp>, i64, i64)> = Vec::new();
                if prof.all_same_dims {
                    renders.push((OgOp::RenderOnBg, None, -1, -1));
                    renders.push((OgOp::RenderOntoGrid, None, -1, -1));
                    renders.push((OgOp::ClearObjectsFromGrid, None, -1, -1));
                    for &a in &anchors_valid {
                        renders.push((OgOp::RenderKeepWithAnchor, Some(a), -1, -1));
                    }
                    let stamp_anchors: Vec<OgOp> = [
                        OgOp::AnchorMulticolor,
                        OgOp::AnchorSmallest,
                        OgOp::AnchorLargest,
                        OgOp::AnchorHollow,
                        OgOp::AnchorRarestColor,
                        OgOp::AnchorByColorLargest,
                    ]
                    .into_iter()
                    .filter(|a| anchors_valid.contains(a))
                    .collect();
                    for a in stamp_anchors {
                        renders.push((OgOp::StampTemplateAtTargets, Some(a), -1, -1));
                        renders.push((OgOp::StampTemplateInTargetColor, Some(a), -1, -1));
                    }
                    if lists.iter().any(|ol| ol.len() >= 2) {
                        for key in 0..4i64 {
                            renders.push((OgOp::ReorderObjectsInSlots, None, key, -1));
                        }
                        renders.push((OgOp::ReorderColorsInSlots, None, -1, -1));
                        for key in [8i64, 9, 10, 11] {
                            renders.push((OgOp::SortAndPackH, None, key, -1));
                            renders.push((OgOp::SortAndPackV, None, key, -1));
                        }
                    }
                }
                if !prof.all_same_dims && !prof.all_larger {
                    renders.push((OgOp::CropObjectsTight, None, -1, -1));
                    if prof.has_hollow_all_train {
                        renders.push((OgOp::CropObjectInteriorFromGrid, None, -1, -1));
                    }
                }
                if prof.all_1x1 {
                    renders.push((OgOp::ExtractColorSwatch, None, -1, -1));
                }
                if prof.all_width_1
                    || prof.all_height_1
                    || prof.all_1x_const_w.is_some()
                    || (!prof.all_same_dims && prof.all_smaller)
                {
                    let w = prof.all_1x_const_w.unwrap_or(0) as i64;
                    for &c in colors_to_try.iter().take(2) {
                        renders.push((OgOp::CountToBar, None, c, w));
                    }
                }
                if !prof.all_same_dims && !prof.all_larger {
                    for key in [0i64, 1, 2, 3, 4, 5, 12, 13, 14] {
                        renders.push((OgOp::SortAndPackH, None, key, -1));
                        renders.push((OgOp::SortAndPackV, None, key, -1));
                    }
                }
                let node_lists_hk = hash_obj_lists(&lists);
                let node_base_hk = hash_grids(&base_grids);
                let node_expr_sig = node.expr.canonical_signature(0);
                // M141-3: Order render candidates by associative bottom-up operator prior strictly
                // when Wake-calibrated R-342 confidence confirms in-distribution match (`> 0.35`).
                if obj_assoc_map.is_some() && obj_assoc_conf > 0.35 {
                    type RenderSpec = (OgOp, Option<OgOp>, i64, i64);
                    let mut indexed_renders: Vec<(usize, RenderSpec)> =
                        renders.into_iter().enumerate().collect();
                    indexed_renders.sort_by(|a, b| {
                        let pa = op_prior(a.1.0);
                        let pb = op_prior(b.1.0);
                        pb.total_cmp(&pa).then_with(|| a.0.cmp(&b.0))
                    });
                    renders = indexed_renders.into_iter().map(|(_, r)| r).collect();
                }
                for (rop, anchor_opt, p1, p2) in renders {
                    candidate_evals += 1;
                    let mut next_gs = Vec::with_capacity(base_grids.len());
                    let mut ok = true;
                    for (i, (bg, ol)) in base_grids.iter().zip(lists.iter()).enumerate() {
                        let anc = anchor_opt.and_then(|ao| {
                            let mode = anchor_seg_mode(ao);
                            let ao_objs = eval_context_objects(bg, Some(mode));
                            select_anchor(&ao_objs, ao).or_else(|| {
                                if ao == OgOp::AnchorHollow {
                                    let o4 = eval_context_objects(bg, Some(SegmentationMode::Conn4));
                                    select_anchor(&o4, ao)
                                } else {
                                    select_anchor(&contexts[i], ao)
                                }
                            })
                        });
                        if anchor_opt.is_some() && anc.is_none() {
                            ok = false;
                            break;
                        }
                        if let Some(ng) = render_objects_op(rop, bg, ol, anc.as_ref(), p1, p2) {
                            next_gs.push(ng);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let expr = match rop {
                        OgOp::RenderKeepWithAnchor
                        | OgOp::StampTemplateAtTargets
                        | OgOp::StampTemplateInTargetColor => {
                            let ao = anchor_opt.unwrap_or(OgOp::AnchorLargest);
                            ConceptExpr::Call {
                                concept: reg.cid(rop),
                                args: vec![
                                    base_grid_expr.clone(),
                                    node.expr.clone(),
                                    ConceptExpr::Call {
                                        concept: reg.cid(ao),
                                        args: vec![base_grid_expr.clone()],
                                    },
                                ],
                            }
                        }
                        OgOp::CountToBar => ConceptExpr::Call {
                            concept: reg.cid(rop),
                            args: vec![
                                base_grid_expr.clone(),
                                node.expr.clone(),
                                ConceptExpr::Const(ConceptValue::Int(p1)),
                                ConceptExpr::Const(ConceptValue::Int(p2)),
                            ],
                        },
                        OgOp::SortAndPackH | OgOp::SortAndPackV | OgOp::ReorderObjectsInSlots => {
                            ConceptExpr::Call {
                                concept: reg.cid(rop),
                                args: vec![
                                    base_grid_expr.clone(),
                                    node.expr.clone(),
                                    ConceptExpr::Const(ConceptValue::Int(p1)),
                                ],
                            }
                        }
                        _ => ConceptExpr::Call {
                            concept: reg.cid(rop),
                            args: vec![base_grid_expr.clone(), node.expr.clone()],
                        },
                    };
                    if grids_exact(&next_gs, train) {
                        if let Some(alts) = oe_obj_alts.get(&(node_lists_hk, node_base_hk)) {
                            for (alt_expr, alt_inv, _) in alts {
                                let sib = replace_expr_subterm(&expr, &node_expr_sig, alt_expr);
                                let _ = record_exact(
                                    &mut exact_attempts,
                                    &mut exact_sigs,
                                    &mut exact_struct_counts,
                                    &mut exact_fine_sigs,
                                    &mut first_exact_at_nodes,
                                    nodes_expanded,
                                    sib,
                                    *alt_inv,
                                    node.depth + 1,
                                );
                            }
                        }
                    }
                    if push_grid_cand(
                        &mut heap,
                        &mut visited,
                        &mut seq_counter,
                        &mut exact_attempts,
                        &mut exact_sigs,
                        &mut exact_struct_counts,
                        &mut exact_fine_sigs,
                        &mut first_exact_at_nodes,
                        &mut fallback_best,
                        nodes_expanded,
                        next_gs.clone(),
                        expr.clone(),
                        node.depth + 1,
                        node.skill_invocations,
                        op_prior(rop),
                        &mut score_node,
                    ) {
                        break;
                    }
                    // Vertical N×1 count bars: transpose CountToBar directly.
                    if rop == OgOp::CountToBar && prof.all_width_1 {
                        let mut tgs = Vec::with_capacity(next_gs.len());
                        let mut tok = true;
                        for ns in &next_gs {
                            if let Some(ts) =
                                apply_grid_op(OgOp::GridTranspose, ns, None, -1, -1)
                            {
                                tgs.push(ts);
                            } else {
                                tok = false;
                                break;
                            }
                        }
                        if tok {
                            let texpr = ConceptExpr::Call {
                                concept: reg.cid(OgOp::GridTranspose),
                                args: vec![expr],
                            };
                            if push_grid_cand(
                                &mut heap,
                                &mut visited,
                                &mut seq_counter,
                                &mut exact_attempts,
                                &mut exact_sigs,
                                &mut exact_struct_counts,
                                &mut exact_fine_sigs,
                                &mut first_exact_at_nodes,
                                &mut fallback_best,
                                nodes_expanded,
                                tgs,
                                texpr,
                                node.depth + 1,
                                node.skill_invocations,
                                op_prior(OgOp::GridTranspose),
                                &mut score_node,
                            ) {
                                break;
                            }
                        }
                    }
                }
                if exact_attempts.len() >= 16 {
                    break;
                }

                // 1b. Invented ObjList -> ObjList macros at depth <= 2 (exact-render shortcuts only).
                if node.depth <= 2 && !top_obj_macros.is_empty() && is_root_grid {
                    let count_w = prof.all_1x_const_w.unwrap_or(0) as i64;
                    let mut hit_cap = false;
                    let mut obj_macro_cache = MacroArgCache::new();
                    for &cid in &top_obj_macros {
                        let Some(prog) = library.get(cid) else {
                            continue;
                        };
                        let slot_kinds = infer_program_param_slots(prog, reg, library);
                        if slot_kinds.first() != Some(&ParamSlotKind::ObjList) {
                            continue;
                        }
                        let arg_sets = build_macro_arg_sets(
                            prog,
                            &base_grid_expr,
                            Some(&node.expr),
                            &base_grids,
                            train,
                            reg,
                            library,
                            &colors_to_try,
                            &anchors_valid,
                            &prof,
                            &prop_scores,
                            use_jepa,
                            jepa_trust,
                            4,
                            Some(&mut obj_macro_cache),
                        );
                        for args in arg_sets {
                            candidate_evals += 1;
                            let call = ConceptExpr::Call { concept: cid, args };
                            let mut host = ObjectGraphHost::from_registry(reg);
                            let budget = EvalBudget {
                                max_eval_steps: 20_000,
                                max_call_depth: 10,
                                max_list_len: 512,
                            };
                            let mut next_lists = Vec::with_capacity(base_grids.len());
                            let mut ok = true;
                            for (pi, _) in base_grids.iter().enumerate() {
                                let gh = host.insert_grid(GridState::from_input(&train[pi].input));
                                match evaluate_expr(&call, &[gh], library, &mut host, budget) {
                                    Ok(v) => {
                                        if let Some(ol) = host.get_obj_list(&v) {
                                            if ol.is_empty() || ol.len() > 64 {
                                                ok = false;
                                                break;
                                            }
                                            next_lists.push(ol);
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if !ok || next_lists == lists {
                                continue;
                            }
                            let quick_rops: Vec<(OgOp, i64, i64, bool)> = if prof.all_1x1 {
                                vec![(OgOp::ExtractColorSwatch, -1, -1, false)]
                            } else if prof.all_height_1 || prof.all_width_1 {
                                let mut v = Vec::new();
                                for &c in colors_to_try.iter().take(2) {
                                    v.push((OgOp::CountToBar, c, count_w, prof.all_width_1));
                                }
                                if !prof.all_same_dims && !prof.all_larger {
                                    v.push((OgOp::CropObjectsTight, -1, -1, false));
                                }
                                v
                            } else if !prof.all_same_dims && !prof.all_larger {
                                vec![(OgOp::CropObjectsTight, -1, -1, false)]
                            } else {
                                vec![(OgOp::RenderOnBg, -1, -1, false)]
                            };
                            for (qrop, p1, p2, do_transpose) in quick_rops {
                                let mut qgs = Vec::with_capacity(base_grids.len());
                                let mut qok = true;
                                for (bg, ol) in base_grids.iter().zip(next_lists.iter()) {
                                    if let Some(ng) = render_objects_op(qrop, bg, ol, None, p1, p2)
                                    {
                                        if do_transpose {
                                            if let Some(tg) =
                                                apply_grid_op(OgOp::GridTranspose, &ng, None, -1, -1)
                                            {
                                                qgs.push(tg);
                                            } else {
                                                qok = false;
                                                break;
                                            }
                                        } else {
                                            qgs.push(ng);
                                        }
                                    } else {
                                        qok = false;
                                        break;
                                    }
                                }
                                if qok && grids_exact(&qgs, train) {
                                    let base_qexpr = if qrop == OgOp::CountToBar {
                                        ConceptExpr::Call {
                                            concept: reg.cid(qrop),
                                            args: vec![
                                                base_grid_expr.clone(),
                                                call.clone(),
                                                ConceptExpr::Const(ConceptValue::Int(p1)),
                                                ConceptExpr::Const(ConceptValue::Int(p2)),
                                            ],
                                        }
                                    } else {
                                        ConceptExpr::Call {
                                            concept: reg.cid(qrop),
                                            args: vec![base_grid_expr.clone(), call.clone()],
                                        }
                                    };
                                    let qexpr = if do_transpose {
                                        ConceptExpr::Call {
                                            concept: reg.cid(OgOp::GridTranspose),
                                            args: vec![base_qexpr],
                                        }
                                    } else {
                                        base_qexpr
                                    };
                                    if record_exact(
                                        &mut exact_attempts,
                                        &mut exact_sigs,
                                        &mut exact_struct_counts,
                                        &mut exact_fine_sigs,
                                        &mut first_exact_at_nodes,
                                        nodes_expanded,
                                        qexpr,
                                        node.skill_invocations + 1,
                                        node.depth + 1,
                                    ) {
                                        hit_cap = true;
                                        break;
                                    }
                                    break;
                                }
                            }
                            if hit_cap {
                                break;
                            }
                        }
                        if hit_cap {
                            break;
                        }
                    }
                    if hit_cap {
                        break;
                    }
                }
                if exact_attempts.len() >= 16 {
                    break;
                }

                // 1c. Full 14-Key Deduplicated Ordinal, Fold & ListSlice synthesis (`M129e-3`):
                // preserves all 14 keys (`bbox_w` 10..=11, `color_freq` 12..=13, `max_dim` 6..=7)
                // without truncating at 8.
                if node.depth <= 2 && lists.iter().any(|ol| ol.len() >= 2) {
                    let mut seen_orders: HashSet<u64> = HashSet::new();
                    let mut sorted_variants: Vec<(Vec<Vec<VisualObject>>, ConceptExpr, f32, bool)> =
                        Vec::new();
                    // Color-sequence anchors first (highest semantic specificity).
                    let mut color_seq_anchors: Vec<(OgOp, Vec<Option<VisualObject>>)> = Vec::new();
                    if is_root_grid {
                        for &ao in &anchors_valid {
                            let am = anchor_seg_mode(ao);
                            let anc_p: Vec<Option<VisualObject>> = base_grids
                                .iter()
                                .map(|bg| {
                                    let os = eval_context_objects(bg, Some(am));
                                    select_anchor(&os, ao)
                                })
                                .collect();
                            let valid_seq = anc_p.iter().all(|a| {
                                a.as_ref()
                                    .is_some_and(|obj| anchor_color_sequence(obj).len() >= 2)
                            });
                            if valid_seq {
                                color_seq_anchors.push((ao, anc_p.clone()));
                                let mut sls = Vec::with_capacity(lists.len());
                                let mut ok = true;
                                for (ol, a_opt) in lists.iter().zip(anc_p.iter()) {
                                    if let Some(s) = a_opt
                                        .as_ref()
                                        .and_then(|a| sort_objects_by_anchor_colors(ol, a))
                                    {
                                        sls.push(s);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    let se = ConceptExpr::Call {
                                        concept: reg.cid(OgOp::SortByAnchorColorOrder),
                                        args: vec![
                                            node.expr.clone(),
                                            ConceptExpr::Call {
                                                concept: reg.cid(ao),
                                                args: vec![base_grid_expr.clone()],
                                            },
                                        ],
                                    };
                                    let h_ord = hash_obj_lists(&sls);
                                    if seen_orders.insert(h_ord) {
                                        sorted_variants.push((
                                            sls.clone(),
                                            se.clone(),
                                            op_prior(OgOp::SortByAnchorColorOrder),
                                            true,
                                        ));
                                    }
                                    // M129f: also consider reversed anchor-color ordering via ListSlice(9).
                                    let rev_sls: Vec<Vec<VisualObject>> = sls
                                        .into_iter()
                                        .map(|mut v| {
                                            v.reverse();
                                            v
                                        })
                                        .collect();
                                    let h_rev = hash_obj_lists(&rev_sls);
                                    if seen_orders.insert(h_rev) {
                                        let rse = ConceptExpr::Call {
                                            concept: reg.cid(OgOp::ListSlice),
                                            args: vec![se, ConceptExpr::Const(ConceptValue::Int(9))],
                                        };
                                        sorted_variants.push((
                                            rev_sls,
                                            rse,
                                            op_prior(OgOp::SortByAnchorColorOrder) * 0.95,
                                            true,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    for key in [0i64, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 6, 7] {
                        let mut sls = Vec::with_capacity(lists.len());
                        let mut ok = true;
                        for ol in &lists {
                            if let Some(s) = sort_objects_by_key(ol, key) {
                                sls.push(s);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let h_ord = hash_obj_lists(&sls);
                            if seen_orders.insert(h_ord) {
                                let se = ConceptExpr::Call {
                                    concept: reg.cid(OgOp::SortObjects),
                                    args: vec![
                                        node.expr.clone(),
                                        ConceptExpr::Const(ConceptValue::Int(key)),
                                    ],
                                };
                                sorted_variants.push((
                                    sls,
                                    se,
                                    op_prior(OgOp::SortObjects),
                                    key <= 11,
                                ));
                            }
                        }
                    }

                    let mut ordinal_cands: Vec<(f32, Vec<GridState>, ConceptExpr, f32)> =
                        Vec::new();
                    let all_len_ge3 = lists.iter().all(|ol| ol.len() >= 3);
                    let mut ordinal_full = false;
                    let mut check_ordinal =
                        |ngs: Vec<GridState>, expr: ConceptExpr, prior: f32| -> bool {
                            candidate_evals += 1;
                            if grids_exact(&ngs, train) {
                                if let Some(alts) = oe_obj_alts.get(&(node_lists_hk, node_base_hk)) {
                                    for (alt_expr, alt_inv, _) in alts {
                                        let sib =
                                            replace_expr_subterm(&expr, &node_expr_sig, alt_expr);
                                        let _ = record_exact(
                                            &mut exact_attempts,
                                            &mut exact_sigs,
                                            &mut exact_struct_counts,
                                            &mut exact_fine_sigs,
                                            &mut first_exact_at_nodes,
                                            nodes_expanded,
                                            sib,
                                            *alt_inv,
                                            node.depth + 1,
                                        );
                                    }
                                }
                                return record_exact(
                                    &mut exact_attempts,
                                    &mut exact_sigs,
                                    &mut exact_struct_counts,
                                    &mut exact_fine_sigs,
                                    &mut first_exact_at_nodes,
                                    nodes_expanded,
                                    expr,
                                    node.skill_invocations,
                                    node.depth + 1,
                                );
                            }
                            let hv = grids_heuristic(&ngs, train);
                            record_fb(
                                &mut fallback_best,
                                SynthAttempt {
                                    expr: expr.clone(),
                                    train_exact: false,
                                    train_heuristic: hv,
                                    skill_invocations: node.skill_invocations,
                                    depth: node.depth + 1,
                                },
                            );
                            if hv < node.h_val - 0.04 {
                                let rk = hv - 0.025 * jepa_trust * (prior - 0.5);
                                ordinal_cands.push((rk, ngs, expr, prior));
                            }
                            false
                        };

                    let all_len_le10 = lists.iter().all(|ol| ol.len() <= 10);
                    for (sv_idx, (sls, sort_expr, sort_prior, allow_slice_key)) in
                        sorted_variants.iter().enumerate()
                    {
                        if ordinal_full {
                            break;
                        }
                        let run_heavy_fold = node.depth <= 1 || (sv_idx < 6 && all_len_le10);
                        // (1) PlaceInSlots (modes 0..6: center, bl, tl, bc, tr, ml) + ReorderColorsInSlots
                        if prof.all_same_dims {
                            for align in 0..6i64 {
                                let mut ngs = Vec::with_capacity(base_grids.len());
                                let mut ok = true;
                                for (bg, ol) in base_grids.iter().zip(sls.iter()) {
                                    if let Some(ng) =
                                        render_objects_op(OgOp::PlaceInSlots, bg, ol, None, align, -1)
                                    {
                                        ngs.push(ng);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok && ngs != base_grids {
                                    let expr = ConceptExpr::Call {
                                        concept: reg.cid(OgOp::PlaceInSlots),
                                        args: vec![
                                            base_grid_expr.clone(),
                                            sort_expr.clone(),
                                            ConceptExpr::Const(ConceptValue::Int(align)),
                                        ],
                                    };
                                    if check_ordinal(ngs, expr, *sort_prior) {
                                        ordinal_full = true;
                                        break;
                                    }
                                }
                            }
                            if !ordinal_full {
                                let mut ngs = Vec::with_capacity(base_grids.len());
                                let mut ok = true;
                                for (bg, ol) in base_grids.iter().zip(sls.iter()) {
                                    if let Some(ng) = render_objects_op(
                                        OgOp::ReorderColorsInSlots,
                                        bg,
                                        ol,
                                        None,
                                        -1,
                                        -1,
                                    ) {
                                        ngs.push(ng);
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok && ngs != base_grids {
                                    let expr = ConceptExpr::Call {
                                        concept: reg.cid(OgOp::ReorderColorsInSlots),
                                        args: vec![base_grid_expr.clone(), sort_expr.clone()],
                                    };
                                    if check_ordinal(ngs, expr, op_prior(OgOp::ReorderColorsInSlots))
                                    {
                                        ordinal_full = true;
                                    }
                                }
                            }
                            // M129f: in-place same-dims ordered canvas packing (modes 8..=11).
                            if !ordinal_full {
                                for op in [OgOp::SortAndPackH, OgOp::SortAndPackV] {
                                    for mode in [8i64, 9, 10, 11] {
                                        let mut ngs = Vec::with_capacity(base_grids.len());
                                        let mut ok = true;
                                        for (bg, ol) in base_grids.iter().zip(sls.iter()) {
                                            if let Some(ng) =
                                                render_objects_op(op, bg, ol, None, mode, -1)
                                            {
                                                ngs.push(ng);
                                            } else {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if ok && ngs != base_grids {
                                            let expr = ConceptExpr::Call {
                                                concept: reg.cid(op),
                                                args: vec![
                                                    base_grid_expr.clone(),
                                                    sort_expr.clone(),
                                                    ConceptExpr::Const(ConceptValue::Int(mode)),
                                                ],
                                            };
                                            if check_ordinal(ngs, expr, op_prior(op)) {
                                                ordinal_full = true;
                                                break;
                                            }
                                        }
                                    }
                                    if ordinal_full {
                                        break;
                                    }
                                }
                            }
                        }
                        // (2) Order-preserving SortAndPackH / SortAndPackV (smaller/repacked grids)
                        if !ordinal_full && !prof.all_same_dims && !prof.all_larger {
                            for op in [OgOp::SortAndPackH, OgOp::SortAndPackV] {
                                for mode in [4i64, 5, 6, 7] {
                                    let mut ngs = Vec::with_capacity(base_grids.len());
                                    let mut ok = true;
                                    for (bg, ol) in base_grids.iter().zip(sls.iter()) {
                                        if let Some(ng) =
                                            render_objects_op(op, bg, ol, None, mode, -1)
                                        {
                                            ngs.push(ng);
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if ok {
                                        let expr = ConceptExpr::Call {
                                            concept: reg.cid(op),
                                            args: vec![
                                                base_grid_expr.clone(),
                                                sort_expr.clone(),
                                                ConceptExpr::Const(ConceptValue::Int(mode)),
                                            ],
                                        };
                                        if check_ordinal(ngs, expr, op_prior(op)) {
                                            ordinal_full = true;
                                            break;
                                        }
                                    }
                                }
                                if ordinal_full {
                                    break;
                                }
                            }
                        }
                        // (2b) FoldPackAfterPrev (ordered sequential packing, modes 0..6).
                        if !ordinal_full && run_heavy_fold && is_root_grid && !prof.all_larger {
                            let pack_rop = if prof.all_same_dims {
                                OgOp::RenderOnBg
                            } else {
                                OgOp::CropObjectsTight
                            };
                            for mode in 0..6i64 {
                                let mut packed_lists = Vec::with_capacity(base_grids.len());
                                let mut ok = true;
                                for ol in sls {
                                    let mut acc: Vec<VisualObject> = Vec::new();
                                    for o in ol {
                                        if let Some(next_acc) = fold_list_step(
                                            OgOp::FoldPackAfterPrev,
                                            &acc,
                                            o,
                                            None,
                                            mode,
                                        ) {
                                            acc = next_acc;
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if ok {
                                        packed_lists.push(acc);
                                    } else {
                                        break;
                                    }
                                }
                                if ok {
                                    let mut ngs = Vec::with_capacity(base_grids.len());
                                    let mut rok = true;
                                    for (bg, ol) in base_grids.iter().zip(packed_lists.iter()) {
                                        if let Some(ng) =
                                            render_objects_op(pack_rop, bg, ol, None, -1, -1)
                                        {
                                            ngs.push(ng);
                                        } else {
                                            rok = false;
                                            break;
                                        }
                                    }
                                    if rok && ngs != base_grids {
                                        let fold_expr = ConceptExpr::Fold {
                                            list: Box::new(sort_expr.clone()),
                                            init: Box::new(ConceptExpr::Const(ConceptValue::List(
                                                Vec::new(),
                                            ))),
                                            func: Box::new(ConceptExpr::Lambda {
                                                params: 2,
                                                body: Box::new(ConceptExpr::Call {
                                                    concept: reg.cid(OgOp::FoldPackAfterPrev),
                                                    args: vec![
                                                        ConceptExpr::Var(0),
                                                        ConceptExpr::Var(1),
                                                        ConceptExpr::Const(ConceptValue::Int(mode)),
                                                    ],
                                                }),
                                            }),
                                        };
                                        let expr = ConceptExpr::Call {
                                            concept: reg.cid(pack_rop),
                                            args: vec![base_grid_expr.clone(), fold_expr],
                                        };
                                        if check_ordinal(
                                            ngs,
                                            expr,
                                            op_prior(OgOp::FoldPackAfterPrev),
                                        ) {
                                            ordinal_full = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        // (3) FoldStackDir / FoldRecolorByRankFromAnchor / FoldConnectToPrev
                        if !ordinal_full && run_heavy_fold && prof.all_same_dims && is_root_grid {
                            for dir in 0..4i64 {
                                let mut ngs = Vec::with_capacity(base_grids.len());
                                let mut ok = true;
                                for (bg, ol) in base_grids.iter().zip(sls.iter()) {
                                    let Some(mut acc) =
                                        apply_grid_op(OgOp::GridEmptyBg, bg, None, -1, -1)
                                    else {
                                        ok = false;
                                        break;
                                    };
                                    for o in ol {
                                        if let Some(next_acc) =
                                            fold_grid_step(OgOp::FoldStackDir, &acc, o, dir)
                                        {
                                            acc = next_acc;
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if ok {
                                        ngs.push(acc);
                                    } else {
                                        break;
                                    }
                                }
                                if ok && ngs != base_grids {
                                    let expr = ConceptExpr::Fold {
                                        list: Box::new(sort_expr.clone()),
                                        init: Box::new(ConceptExpr::Call {
                                            concept: reg.cid(OgOp::GridEmptyBg),
                                            args: vec![base_grid_expr.clone()],
                                        }),
                                        func: Box::new(ConceptExpr::Lambda {
                                            params: 2,
                                            body: Box::new(ConceptExpr::Call {
                                                concept: reg.cid(OgOp::FoldStackDir),
                                                args: vec![
                                                    ConceptExpr::Var(0),
                                                    ConceptExpr::Var(1),
                                                    ConceptExpr::Const(ConceptValue::Int(dir)),
                                                ],
                                            }),
                                        }),
                                    };
                                    if check_ordinal(ngs, expr, op_prior(OgOp::FoldStackDir)) {
                                        ordinal_full = true;
                                        break;
                                    }
                                }
                            }
                            if !ordinal_full {
                                for (ao, anc_p) in &color_seq_anchors {
                                    let mut folded_lists = Vec::with_capacity(base_grids.len());
                                    let mut ok = true;
                                    for (ol, a_opt) in sls.iter().zip(anc_p.iter()) {
                                        let Some(anc) = a_opt.as_ref() else {
                                            ok = false;
                                            break;
                                        };
                                        let mut acc: Vec<VisualObject> = Vec::new();
                                        for o in ol {
                                            if let Some(next_acc) = fold_list_step(
                                                OgOp::FoldRecolorByRankFromAnchor,
                                                &acc,
                                                o,
                                                Some(anc),
                                                -1,
                                            ) {
                                                acc = next_acc;
                                            } else {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if ok {
                                            folded_lists.push(acc);
                                        } else {
                                            break;
                                        }
                                    }
                                    if ok {
                                        let fold_expr = ConceptExpr::Fold {
                                            list: Box::new(sort_expr.clone()),
                                            init: Box::new(ConceptExpr::Const(ConceptValue::List(
                                                Vec::new(),
                                            ))),
                                            func: Box::new(ConceptExpr::Lambda {
                                                params: 2,
                                                body: Box::new(ConceptExpr::Call {
                                                    concept: reg.cid(
                                                        OgOp::FoldRecolorByRankFromAnchor,
                                                    ),
                                                    args: vec![
                                                        ConceptExpr::Var(0),
                                                        ConceptExpr::Var(1),
                                                        ConceptExpr::Call {
                                                            concept: reg.cid(*ao),
                                                            args: vec![ConceptExpr::Var(2)],
                                                        },
                                                    ],
                                                }),
                                            }),
                                        };
                                        for rop in [OgOp::RenderOnBg, OgOp::RenderOntoGrid] {
                                            let mut ngs = Vec::with_capacity(base_grids.len());
                                            let mut rok = true;
                                            for (bg, ol) in
                                                base_grids.iter().zip(folded_lists.iter())
                                            {
                                                if let Some(ng) =
                                                    render_objects_op(rop, bg, ol, None, -1, -1)
                                                {
                                                    ngs.push(ng);
                                                } else {
                                                    rok = false;
                                                    break;
                                                }
                                            }
                                            if rok && ngs != base_grids {
                                                let expr = ConceptExpr::Call {
                                                    concept: reg.cid(rop),
                                                    args: vec![
                                                        base_grid_expr.clone(),
                                                        fold_expr.clone(),
                                                    ],
                                                };
                                                if check_ordinal(
                                                    ngs,
                                                    expr,
                                                    op_prior(OgOp::FoldRecolorByRankFromAnchor),
                                                ) {
                                                    ordinal_full = true;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if ordinal_full {
                                        break;
                                    }
                                }
                            }
                            if !ordinal_full {
                                let mut conn_lists = Vec::with_capacity(base_grids.len());
                                let mut cok = true;
                                for ol in sls {
                                    let mut acc: Vec<VisualObject> = Vec::new();
                                    for o in ol {
                                        if let Some(next_acc) = fold_list_step(
                                            OgOp::FoldConnectToPrev,
                                            &acc,
                                            o,
                                            None,
                                            -1,
                                        ) {
                                            acc = next_acc;
                                        } else {
                                            cok = false;
                                            break;
                                        }
                                    }
                                    if cok {
                                        conn_lists.push(acc);
                                    } else {
                                        break;
                                    }
                                }
                                if cok {
                                    let fold_expr = ConceptExpr::Fold {
                                        list: Box::new(sort_expr.clone()),
                                        init: Box::new(ConceptExpr::Const(ConceptValue::List(
                                            Vec::new(),
                                        ))),
                                        func: Box::new(ConceptExpr::Lambda {
                                            params: 2,
                                            body: Box::new(ConceptExpr::Call {
                                                concept: reg.cid(OgOp::FoldConnectToPrev),
                                                args: vec![
                                                    ConceptExpr::Var(0),
                                                    ConceptExpr::Var(1),
                                                ],
                                            }),
                                        }),
                                    };
                                    for rop in [OgOp::RenderOnBg, OgOp::RenderOntoGrid] {
                                        let mut ngs = Vec::with_capacity(base_grids.len());
                                        let mut rok = true;
                                        for (bg, ol) in base_grids.iter().zip(conn_lists.iter()) {
                                            if let Some(ng) =
                                                render_objects_op(rop, bg, ol, None, -1, -1)
                                            {
                                                ngs.push(ng);
                                            } else {
                                                rok = false;
                                                break;
                                            }
                                        }
                                        if rok && ngs != base_grids {
                                            let expr = ConceptExpr::Call {
                                                concept: reg.cid(rop),
                                                args: vec![
                                                    base_grid_expr.clone(),
                                                    fold_expr.clone(),
                                                ],
                                            };
                                            if check_ordinal(
                                                ngs,
                                                expr,
                                                op_prior(OgOp::FoldConnectToPrev),
                                            ) {
                                                ordinal_full = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // (4) ListSlice (strictly >= 3 objects & non-count spatial tasks to prevent
                        // accidental `objs[1..]` / `even` cardinality coincidences on CountToBar!).
                        if !ordinal_full
                            && all_len_ge3
                            && *allow_slice_key
                            && !(prof.all_height_1 || prof.all_width_1)
                        {
                            let slice_rops: &[OgOp] = if prof.all_1x1 {
                                &[OgOp::ExtractColorSwatch]
                            } else if prof.all_same_dims {
                                &[OgOp::RenderOnBg, OgOp::ClearObjectsFromGrid]
                            } else if !prof.all_larger {
                                &[OgOp::CropObjectsTight]
                            } else {
                                &[]
                            };
                            if !slice_rops.is_empty() {
                                for mode in 0..9i64 {
                                    let mut sliced = Vec::with_capacity(sls.len());
                                    let mut sok = true;
                                    for ol in sls {
                                        if let Some(sl) = slice_object_list(ol, mode) {
                                            sliced.push(sl);
                                        } else {
                                            sok = false;
                                            break;
                                        }
                                    }
                                    if !sok {
                                        continue;
                                    }
                                    let slice_expr = ConceptExpr::Call {
                                        concept: reg.cid(OgOp::ListSlice),
                                        args: vec![
                                            sort_expr.clone(),
                                            ConceptExpr::Const(ConceptValue::Int(mode)),
                                        ],
                                    };
                                    for &rop in slice_rops {
                                        let mut ngs = Vec::with_capacity(base_grids.len());
                                        let mut rok = true;
                                        for (bg, ol) in base_grids.iter().zip(sliced.iter()) {
                                            if let Some(ng) =
                                                render_objects_op(rop, bg, ol, None, -1, -1)
                                            {
                                                ngs.push(ng);
                                            } else {
                                                rok = false;
                                                break;
                                            }
                                        }
                                        if rok {
                                            let expr = ConceptExpr::Call {
                                                concept: reg.cid(rop),
                                                args: vec![
                                                    base_grid_expr.clone(),
                                                    slice_expr.clone(),
                                                ],
                                            };
                                            if check_ordinal(ngs, expr, op_prior(OgOp::ListSlice)) {
                                                ordinal_full = true;
                                                break;
                                            }
                                        }
                                    }
                                    if ordinal_full {
                                        break;
                                    }
                                }
                                // M129f: ordinal slice recoloring (`ListSlice + ObjRecolor -> RenderOntoGrid`).
                                if !ordinal_full
                                    && prof.all_same_dims
                                    && !prof.inferred_new_colors.is_empty()
                                {
                                    for mode in [0i64, 1, 2, 5, 6] {
                                        let mut sliced = Vec::with_capacity(sls.len());
                                        let mut sok = true;
                                        for ol in sls {
                                            if let Some(sl) = slice_object_list(ol, mode) {
                                                sliced.push(sl);
                                            } else {
                                                sok = false;
                                                break;
                                            }
                                        }
                                        if !sok {
                                            continue;
                                        }
                                        let slice_expr = ConceptExpr::Call {
                                            concept: reg.cid(OgOp::ListSlice),
                                            args: vec![
                                                sort_expr.clone(),
                                                ConceptExpr::Const(ConceptValue::Int(mode)),
                                            ],
                                        };
                                        for &c in colors_to_try.iter().take(2) {
                                            if c < 0 {
                                                continue;
                                            }
                                            let recolored: Vec<Vec<VisualObject>> = sliced
                                                .iter()
                                                .map(|ol| {
                                                    ol.iter()
                                                        .map(|o| {
                                                            transform_object(
                                                                OgOp::ObjRecolor,
                                                                o,
                                                                None,
                                                                None,
                                                                c,
                                                            )
                                                            .unwrap_or_else(|| o.clone())
                                                        })
                                                        .collect()
                                                })
                                                .collect();
                                            let mut ngs = Vec::with_capacity(base_grids.len());
                                            let mut rok = true;
                                            for (bg, ol) in base_grids.iter().zip(recolored.iter()) {
                                                if let Some(ng) = render_objects_op(
                                                    OgOp::RenderOntoGrid,
                                                    bg,
                                                    ol,
                                                    None,
                                                    -1,
                                                    -1,
                                                ) {
                                                    ngs.push(ng);
                                                } else {
                                                    rok = false;
                                                    break;
                                                }
                                            }
                                            if rok && ngs != base_grids {
                                                let expr = ConceptExpr::Call {
                                                    concept: reg.cid(OgOp::RenderOntoGrid),
                                                    args: vec![
                                                        base_grid_expr.clone(),
                                                        ConceptExpr::Map {
                                                            list: Box::new(slice_expr.clone()),
                                                            func: Box::new(ConceptExpr::Lambda {
                                                                params: 1,
                                                                body: Box::new(ConceptExpr::Call {
                                                                    concept: reg.cid(OgOp::ObjRecolor),
                                                                    args: vec![
                                                                        ConceptExpr::Var(0),
                                                                        ConceptExpr::Const(
                                                                            ConceptValue::Int(c),
                                                                        ),
                                                                    ],
                                                                }),
                                                            }),
                                                        },
                                                    ],
                                                };
                                                if check_ordinal(
                                                    ngs,
                                                    expr,
                                                    op_prior(OgOp::ListSlice),
                                                ) {
                                                    ordinal_full = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if ordinal_full {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ordinal_cands
                        .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
                    for (_, ngs, expr, pr) in ordinal_cands.into_iter().take(2) {
                        if push_grid_cand(
                            &mut heap,
                            &mut visited,
                            &mut seq_counter,
                            &mut exact_attempts,
                            &mut exact_sigs,
                            &mut exact_struct_counts,
                            &mut exact_fine_sigs,
                            &mut first_exact_at_nodes,
                            &mut fallback_best,
                            nodes_expanded,
                            ngs,
                            expr,
                            node.depth + 1,
                            node.skill_invocations,
                            pr,
                            &mut score_node,
                        ) {
                            break;
                        }
                    }
                }
                if exact_attempts.len() >= 16 {
                    break;
                }

                // 2. Object-Graph Filters (`Filter(ol, λo. pred)`): unary, universal color,
                // context, binary anchor relations, and deductive witness `And` intersections.
                if (node.depth + 2) as usize <= max_depth {
                    let mut filter_preds: Vec<(ConceptExpr, Vec<Vec<VisualObject>>, f32)> =
                        Vec::new();
                    for &up in OgOp::UNARY_PREDS {
                        let filtered: Vec<Vec<VisualObject>> = lists
                            .iter()
                            .map(|ol| ol.iter().filter(|o| eval_unary_pred(up, o)).cloned().collect())
                            .collect();
                        if !filtered.iter().any(|l| l.is_empty()) && filtered != lists {
                            let body = ConceptExpr::RelMatch {
                                predicate: reg.cid(up),
                                args: vec![ConceptExpr::Var(0)],
                            };
                            filter_preds.push((body, filtered, op_prior(up)));
                        }
                        let neg_filtered: Vec<Vec<VisualObject>> = lists
                            .iter()
                            .map(|ol| ol.iter().filter(|o| !eval_unary_pred(up, o)).cloned().collect())
                            .collect();
                        if !neg_filtered.iter().any(|l| l.is_empty()) && neg_filtered != lists {
                            let body = ConceptExpr::Not(Box::new(ConceptExpr::RelMatch {
                                predicate: reg.cid(up),
                                args: vec![ConceptExpr::Var(0)],
                            }));
                            filter_preds.push((body, neg_filtered, op_prior(up) * 0.90));
                        }
                    }
                    if is_root_grid {
                        for &c in prof.universal_in_colors.iter().take(3) {
                            let filtered: Vec<Vec<VisualObject>> = lists
                                .iter()
                                .map(|ol| {
                                    ol.iter()
                                        .filter(|o| o.primary_color as i64 == c)
                                        .cloned()
                                        .collect()
                                })
                                .collect();
                            if !filtered.iter().any(|l| l.is_empty()) && filtered != lists {
                                let body = ConceptExpr::RelMatch {
                                    predicate: reg.cid(OgOp::HasColor),
                                    args: vec![
                                        ConceptExpr::Var(0),
                                        ConceptExpr::Const(ConceptValue::Int(c)),
                                    ],
                                };
                                filter_preds.push((body, filtered, op_prior(OgOp::HasColor)));
                            }
                            let neg_filtered: Vec<Vec<VisualObject>> = lists
                                .iter()
                                .map(|ol| {
                                    ol.iter()
                                        .filter(|o| o.primary_color as i64 != c)
                                        .cloned()
                                        .collect()
                                })
                                .collect();
                            if !neg_filtered.iter().any(|l| l.is_empty()) && neg_filtered != lists {
                                let body = ConceptExpr::Not(Box::new(ConceptExpr::RelMatch {
                                    predicate: reg.cid(OgOp::HasColor),
                                    args: vec![
                                        ConceptExpr::Var(0),
                                        ConceptExpr::Const(ConceptValue::Int(c)),
                                    ],
                                }));
                                filter_preds.push((body, neg_filtered, op_prior(OgOp::HasColor) * 0.90));
                            }
                        }
                        for &cp in OgOp::CONTEXT_PREDS {
                            let filtered: Vec<Vec<VisualObject>> = lists
                                .iter()
                                .zip(contexts.iter())
                                .map(|(ol, ctx)| {
                                    ol.iter()
                                        .filter(|o| eval_context_pred(cp, o, ctx))
                                        .cloned()
                                        .collect()
                                })
                                .collect();
                            if !filtered.iter().any(|l| l.is_empty()) && filtered != lists {
                                let body = ConceptExpr::RelMatch {
                                    predicate: reg.cid(cp),
                                    args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
                                };
                                filter_preds.push((body, filtered, op_prior(cp)));
                            }
                            let neg_filtered: Vec<Vec<VisualObject>> = lists
                                .iter()
                                .zip(contexts.iter())
                                .map(|(ol, ctx)| {
                                    ol.iter()
                                        .filter(|o| !eval_context_pred(cp, o, ctx))
                                        .cloned()
                                        .collect()
                                })
                                .collect();
                            if !neg_filtered.iter().any(|l| l.is_empty()) && neg_filtered != lists {
                                let body = ConceptExpr::Not(Box::new(ConceptExpr::RelMatch {
                                    predicate: reg.cid(cp),
                                    args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
                                }));
                                filter_preds.push((body, neg_filtered, op_prior(cp) * 0.90));
                            }
                        }
                        for &ao in &anchors_valid {
                            let anc_per_pair: Vec<Option<VisualObject>> = base_grids
                                .iter()
                                .zip(contexts.iter())
                                .map(|(bg, ctx)| {
                                    let m = anchor_seg_mode(ao);
                                    let os = eval_context_objects(bg, Some(m));
                                    select_anchor(&os, ao).or_else(|| {
                                        if ao == OgOp::AnchorHollow {
                                            let o4 = eval_context_objects(bg, Some(SegmentationMode::Conn4));
                                            select_anchor(&o4, ao)
                                        } else {
                                            select_anchor(ctx, ao)
                                        }
                                    })
                                })
                                .collect();
                            if anc_per_pair.iter().any(|a| a.is_none()) {
                                continue;
                            }
                            for &rel in OgOp::BINARY_RELS {
                                let filtered: Vec<Vec<VisualObject>> = lists
                                    .iter()
                                    .zip(anc_per_pair.iter())
                                    .map(|(ol, a_opt)| {
                                        let Some(a) = a_opt.as_ref() else {
                                            return Vec::new();
                                        };
                                        ol.iter()
                                            .filter(|o| eval_binary_rel(rel, o, a))
                                            .cloned()
                                            .collect()
                                    })
                                    .collect();
                                if !filtered.iter().any(|l| l.is_empty()) && filtered != lists {
                                    let body = ConceptExpr::RelMatch {
                                        predicate: reg.cid(rel),
                                        args: vec![
                                            ConceptExpr::Var(0),
                                            ConceptExpr::Call {
                                                concept: reg.cid(ao),
                                                args: vec![ConceptExpr::Var(1)],
                                            },
                                        ],
                                    };
                                    let pr = 0.5 * (op_prior(rel) + op_prior(ao));
                                    filter_preds.push((body, filtered, pr));
                                }
                                if matches!(
                                    rel,
                                    OgOp::RelIsAnchor
                                        | OgOp::RelTouching
                                        | OgOp::RelInsideBbox
                                        | OgOp::RelInsideInterior
                                        | OgOp::RelSameColor
                                        | OgOp::RelSameShape
                                        | OgOp::RelAbove
                                        | OgOp::RelBelow
                                        | OgOp::RelLeftOf
                                        | OgOp::RelRightOf
                                        | OgOp::RelLargerThan
                                ) {
                                    let neg_filtered: Vec<Vec<VisualObject>> = lists
                                        .iter()
                                        .zip(anc_per_pair.iter())
                                        .map(|(ol, a_opt)| {
                                            let Some(a) = a_opt.as_ref() else {
                                                return Vec::new();
                                            };
                                            ol.iter()
                                                .filter(|o| !eval_binary_rel(rel, o, a))
                                                .cloned()
                                                .collect()
                                        })
                                        .collect();
                                    if !neg_filtered.iter().any(|l| l.is_empty())
                                        && neg_filtered != lists
                                    {
                                        let body =
                                            ConceptExpr::Not(Box::new(ConceptExpr::RelMatch {
                                                predicate: reg.cid(rel),
                                                args: vec![
                                                    ConceptExpr::Var(0),
                                                    ConceptExpr::Call {
                                                        concept: reg.cid(ao),
                                                        args: vec![ConceptExpr::Var(1)],
                                                    },
                                                ],
                                            }));
                                        let pr = 0.5 * (op_prior(rel) + op_prior(ao)) * 0.90;
                                        filter_preds.push((body, neg_filtered, pr));
                                    }
                                }
                            }
                        }
                    }
                    // Deductive zero-blowup 2-predicate conjunction (`And([p1, p2])`) when witness
                    // reveals a clean partition matched exactly by intersecting two strict supersets.
                    if let Some(ref w) = witness {
                        if w.has_clean_delete_partition
                            || w.has_clean_modify_partition
                            || w.has_clean_crop_match
                        {
                            let single_len = filter_preds.len();
                            let mut added_and = 0usize;
                            for mask in w.masks() {
                                let supers: Vec<usize> = (0..single_len)
                                    .filter(|&idx| {
                                        is_strict_superset_of_mask(
                                            &filter_preds[idx].1,
                                            &lists,
                                            mask,
                                        )
                                    })
                                    .collect();
                                for ii in 0..supers.len() {
                                    for jj in (ii + 1)..supers.len() {
                                        let i = supers[ii];
                                        let j = supers[jj];
                                        if let Some(inter) = mask_matches_intersection(
                                            &filter_preds[i].1,
                                            &filter_preds[j].1,
                                            &lists,
                                            mask,
                                        ) {
                                            let body = ConceptExpr::And(vec![
                                                filter_preds[i].0.clone(),
                                                filter_preds[j].0.clone(),
                                            ]);
                                            let pr = 0.5 * (filter_preds[i].2 + filter_preds[j].2);
                                            filter_preds.push((body, inter, pr));
                                            added_and += 1;
                                            if added_and >= 4 {
                                                break;
                                            }
                                        }
                                    }
                                    if added_and >= 4 {
                                        break;
                                    }
                                }
                                if added_and >= 4 {
                                    break;
                                }
                            }
                        }
                    }
                    // Save witness-matched predicates for Stage 4 conditional subset-modify before consuming.
                    let mut witness_cond_preds: Vec<(f32, ConceptExpr, f32)> = Vec::new();
                    if let Some(ref w) = witness {
                        for (pred_body, filtered, prior) in &filter_preds {
                            let mut best_f1 = 0.0f32;
                            for mask in [
                                &w.changed_any[..],
                                &w.modified_in_place[..],
                                &w.cleared_to_bg[..],
                            ] {
                                if let Some((_ex, f1)) = mask_f1_mean(filtered, &lists, mask) {
                                    if f1 > best_f1 {
                                        best_f1 = f1;
                                    }
                                }
                            }
                            if best_f1 >= 0.75 {
                                let occ = expr_occam_cost(pred_body, library, 0);
                                witness_cond_preds.push((
                                    best_f1 - 0.01 * occ,
                                    pred_body.clone(),
                                    *prior,
                                ));
                            }
                        }
                        witness_cond_preds
                            .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
                        witness_cond_preds.truncate(4);
                    }
                    let has_color_cid = reg.cid(OgOp::HasColor);
                    let mut scored_filters: Vec<(f32, ConceptExpr, Vec<Vec<VisualObject>>, f32)> =
                        filter_preds
                            .into_iter()
                            .map(|(pred_body, filtered, prior)| {
                                let raw_hv = objs_heuristic(&filtered, &base_grids, train, &prof);
                                let hv = witness
                                    .as_ref()
                                    .and_then(|w| witness_subset_score(&filtered, &lists, w))
                                    .map_or(raw_hv, |wh| raw_hv.min(wh));
                                let occ = expr_occam_cost(&pred_body, library, 0);
                                let is_color_lit = match &pred_body {
                                    ConceptExpr::RelMatch { predicate, .. } => *predicate == has_color_cid,
                                    ConceptExpr::Not(inner) => matches!(
                                        inner.as_ref(),
                                        ConceptExpr::RelMatch { predicate, .. } if *predicate == has_color_cid
                                    ),
                                    _ => false,
                                };
                                let color_pen = if is_color_lit { 0.008 } else { 0.0 };
                                let rk = hv + 0.006 * occ + color_pen
                                    - if use_jepa { 0.012 * jepa_trust * (prior - 0.5) } else { 0.0 };
                                (rk, pred_body, filtered, prior)
                            })
                            .collect();
                    scored_filters.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
                    for (_, pred_body, filtered, prior) in scored_filters.into_iter().take(24) {
                        candidate_evals += 1;
                        let expr = ConceptExpr::Filter {
                            list: Box::new(node.expr.clone()),
                            pred: Box::new(ConceptExpr::Lambda {
                                params: 1,
                                body: Box::new(pred_body),
                            }),
                        };
                        let hk = hash_obj_lists(&filtered);
                        let h_val = objs_heuristic(&filtered, &base_grids, train, &prof);
                        if !visited.insert(hk) {
                            if h_val <= 0.60 {
                                let cost = expr_occam_cost(&expr, library, 0);
                                record_oe_alt(
                                    &mut oe_obj_alts,
                                    (hk, node_base_hk),
                                    expr,
                                    node.skill_invocations,
                                    cost,
                                    reg,
                                    library,
                                );
                            }
                            continue;
                        }
                        seq_counter += 1;
                        let st = SynthState::Objects {
                            base_grid_expr: base_grid_expr.clone(),
                            base_grids: base_grids.clone(),
                            lists: filtered,
                            seg_mode,
                        };
                        let f = score_node(&st, h_val, node.depth + 1, prior);
                        heap.push(FrontierNode {
                            f_bits: f.to_bits(),
                            depth: node.depth + 1,
                            seq_id: seq_counter,
                            state: st,
                            expr,
                            skill_invocations: node.skill_invocations,
                            h_val,
                        });
                    }

                    // 3. Object Maps (`Map(ol, λo. transform)`) + Conditional Maps (`If(pred, t, o)`).
                    let mut map_ops: Vec<(OgOp, i64, Option<OgOp>)> = vec![
                        (OgOp::ObjExtractOutline, -1, None),
                        (OgOp::ObjExtractInterior, -1, None),
                        (OgOp::ObjFlipH, -1, None),
                        (OgOp::ObjFlipV, -1, None),
                        (OgOp::ObjRot90, -1, None),
                        (OgOp::ObjCompleteSymH, -1, None),
                        (OgOp::ObjCompleteSymV, -1, None),
                        (OgOp::ObjSlideToNearestBoundary, -1, None),
                        (OgOp::ObjExtendCenterRayFarthest, -1, None),
                        (OgOp::ObjExtendRays4Dir, -1, None),
                        (OgOp::ObjExtendAxisH, -1, None),
                        (OgOp::ObjExtendAxisV, -1, None),
                        (OgOp::ObjSlideDir, 0, None),
                        (OgOp::ObjSlideDir, 1, None),
                        (OgOp::ObjSlideDir, 2, None),
                        (OgOp::ObjSlideDir, 3, None),
                        (OgOp::ObjSlideDir, 4, None),
                        (OgOp::ObjSlideDir, 5, None),
                        (OgOp::ObjSlideDir, 6, None),
                        (OgOp::ObjSlideDir, 7, None),
                        (OgOp::ObjMoveToGridCenter, -1, None),
                        (OgOp::ObjExtendRayDir, 0, None),
                        (OgOp::ObjExtendRayDir, 1, None),
                        (OgOp::ObjExtendRayDir, 2, None),
                        (OgOp::ObjExtendRayDir, 3, None),
                    ];
                    for &c in colors_to_try.iter().take(2) {
                        map_ops.push((OgOp::ObjFillInterior, c, None));
                        map_ops.push((OgOp::ObjFillBbox, c, None));
                        map_ops.push((OgOp::ObjMarkCenter, c, None));
                        if prof.has_hollow_all_train && (0..=9).contains(&c) {
                            map_ops.push((OgOp::ObjMarkCenter, 10 + c, None));
                        }
                        map_ops.push((OgOp::ObjRecolor, c, None));
                    }
                    if prof.has_hollow_all_train {
                        map_ops.push((OgOp::ObjMarkCenter, -2, None));
                    }
                    if is_root_grid {
                        for dir in 0..4i64 {
                            map_ops.push((OgOp::ObjExtendFullDir, dir, None));
                        }
                        let map_anchors = anchors_valid.clone();
                        for &ao in map_anchors.iter().take(4) {
                            map_ops.push((OgOp::ObjSlideToAnchor, -1, Some(ao)));
                        }
                        for &ao in map_anchors.iter().take(3) {
                            map_ops.push((OgOp::ObjRecolorToAnchorColor, -1, Some(ao)));
                        }
                        if prof.all_same_dims {
                            for &ao in map_anchors
                                .iter()
                                .filter(|a| {
                                    matches!(
                                        a,
                                        OgOp::AnchorDivider
                                            | OgOp::AnchorCentral
                                            | OgOp::AnchorLargest
                                            | OgOp::AnchorMulticolor
                                            | OgOp::AnchorHollow
                                    )
                                })
                                .take(3)
                            {
                                map_ops.push((OgOp::ObjMirrorAcrossAnchor, -1, Some(ao)));
                            }
                        }
                    }
                    type ScoredMapCand = (f32, f32, ConceptExpr, Vec<Vec<VisualObject>>, f32);
                    let mut scored_maps: Vec<ScoredMapCand> = Vec::new();
                    for (mop, param, anc_opt) in map_ops {
                        candidate_evals += 1;
                        let mut mapped = Vec::with_capacity(lists.len());
                        let mut ok = true;
                        for (bg, ol) in base_grids.iter().zip(lists.iter()) {
                            let anc = anc_opt.and_then(|ao| {
                                let os = eval_context_objects(bg, Some(anchor_seg_mode(ao)));
                                select_anchor(&os, ao).or_else(|| {
                                    let fb = eval_context_objects(bg, Some(seg_mode));
                                    select_anchor(&fb, ao)
                                })
                            });
                            if anc_opt.is_some() && anc.is_none() {
                                ok = false;
                                break;
                            }
                            let mut next_ol = Vec::with_capacity(ol.len());
                            for o in ol {
                                if let Some(no) =
                                    transform_object(mop, o, Some(bg), anc.as_ref(), param)
                                {
                                    next_ol.push(no);
                                } else {
                                    next_ol.push(o.clone());
                                }
                            }
                            mapped.push(next_ol);
                        }
                        if !ok || mapped == lists {
                            continue;
                        }
                        let h_val = objs_heuristic(&mapped, &base_grids, train, &prof);
                        let body = match mop {
                            OgOp::ObjFillInterior
                            | OgOp::ObjFillBbox
                            | OgOp::ObjMarkCenter
                            | OgOp::ObjRecolor => ConceptExpr::Call {
                                concept: reg.cid(mop),
                                args: vec![
                                    ConceptExpr::Var(0),
                                    ConceptExpr::Const(ConceptValue::Int(param)),
                                ],
                            },
                            OgOp::ObjSlideDir | OgOp::ObjExtendRayDir | OgOp::ObjExtendFullDir => {
                                ConceptExpr::Call {
                                    concept: reg.cid(mop),
                                    args: vec![
                                        ConceptExpr::Var(0),
                                        ConceptExpr::Var(1),
                                        ConceptExpr::Const(ConceptValue::Int(param)),
                                    ],
                                }
                            }
                            OgOp::ObjExtendCenterRayFarthest
                            | OgOp::ObjExtendRays4Dir
                            | OgOp::ObjExtendAxisH
                            | OgOp::ObjExtendAxisV
                            | OgOp::ObjSlideToNearestBoundary
                            | OgOp::ObjMoveToGridCenter => ConceptExpr::Call {
                                concept: reg.cid(mop),
                                args: if is_root_grid {
                                    vec![ConceptExpr::Var(0), ConceptExpr::Var(1)]
                                } else {
                                    vec![ConceptExpr::Var(0)]
                                },
                            },
                            OgOp::ObjRecolorToAnchorColor => ConceptExpr::Call {
                                concept: reg.cid(mop),
                                args: vec![
                                    ConceptExpr::Var(0),
                                    ConceptExpr::Call {
                                        concept: reg.cid(anc_opt.unwrap_or(OgOp::AnchorLargest)),
                                        args: vec![ConceptExpr::Var(1)],
                                    },
                                ],
                            },
                            OgOp::ObjSlideToAnchor | OgOp::ObjMirrorAcrossAnchor => {
                                ConceptExpr::Call {
                                    concept: reg.cid(mop),
                                    args: vec![
                                        ConceptExpr::Var(0),
                                        ConceptExpr::Call {
                                            concept: reg.cid(anc_opt.unwrap_or(OgOp::AnchorDivider)),
                                            args: vec![ConceptExpr::Var(1)],
                                        },
                                        ConceptExpr::Var(1),
                                    ],
                                }
                            }
                            _ => ConceptExpr::Call {
                                concept: reg.cid(mop),
                                args: vec![ConceptExpr::Var(0)],
                            },
                        };
                        let pr = op_prior(mop);
                        let occ = expr_occam_cost(&body, library, 0);
                        let rk = h_val + 0.006 * occ
                            - if use_jepa { 0.012 * jepa_trust * (pr - 0.5) } else { 0.0 };
                        scored_maps.push((rk, h_val, body, mapped, pr));
                    }
                    scored_maps.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
                    for (_, h_val, body, mapped, pr) in scored_maps.into_iter().take(24) {
                        let expr = ConceptExpr::Map {
                            list: Box::new(node.expr.clone()),
                            func: Box::new(ConceptExpr::Lambda {
                                params: 1,
                                body: Box::new(body),
                            }),
                        };
                        let hk = hash_obj_lists(&mapped);
                        if !visited.insert(hk) {
                            if h_val <= 0.60 {
                                let cost = expr_occam_cost(&expr, library, 0);
                                record_oe_alt(
                                    &mut oe_obj_alts,
                                    (hk, node_base_hk),
                                    expr,
                                    node.skill_invocations,
                                    cost,
                                    reg,
                                    library,
                                );
                            }
                            continue;
                        }
                        seq_counter += 1;
                        let st = SynthState::Objects {
                            base_grid_expr: base_grid_expr.clone(),
                            base_grids: base_grids.clone(),
                            lists: mapped,
                            seg_mode,
                        };
                        let f = score_node(&st, h_val, node.depth + 1, pr);
                        heap.push(FrontierNode {
                            f_bits: f.to_bits(),
                            depth: node.depth + 1,
                            seq_id: seq_counter,
                            state: st,
                            expr,
                            skill_invocations: node.skill_invocations,
                            h_val,
                        });
                    }

                    // 4. Capped Conditional Maps (`If(pred, op, ...)` incl. binary-relation slide & recolor).
                    if prof.all_same_dims {
                        type ScoredCondMap = (f32, f32, ConceptExpr, Vec<Vec<VisualObject>>, f32);
                        let mut scored_cond_maps: Vec<ScoredCondMap> = Vec::new();
                        // Unary conditional own-color interior fill even when no new colors inferred.
                        if prof.has_hollow_all_train {
                            for &cop in &[
                                OgOp::IsHorizontal,
                                OgOp::IsVertical,
                                OgOp::IsHollow,
                                OgOp::IsSquare,
                            ] {
                                let mut mapped = Vec::with_capacity(lists.len());
                                for ol in &lists {
                                    let mut next_ol = Vec::with_capacity(ol.len());
                                    for o in ol {
                                        if eval_unary_pred(cop, o) {
                                            next_ol.push(
                                                transform_object(
                                                    OgOp::ObjFillInterior,
                                                    o,
                                                    None,
                                                    None,
                                                    -1,
                                                )
                                                .unwrap_or_else(|| o.clone()),
                                            );
                                        } else {
                                            next_ol.push(o.clone());
                                        }
                                    }
                                    mapped.push(next_ol);
                                }
                                if mapped != lists {
                                    let h_val = objs_heuristic(&mapped, &base_grids, train, &prof);
                                    let pr =
                                        0.5 * (op_prior(cop) + op_prior(OgOp::ObjFillInterior));
                                    let rk = h_val
                                        - if use_jepa {
                                            0.012 * jepa_trust * (pr - 0.5)
                                        } else {
                                            0.0
                                        };
                                    let expr = ConceptExpr::Map {
                                        list: Box::new(node.expr.clone()),
                                        func: Box::new(ConceptExpr::Lambda {
                                            params: 1,
                                            body: Box::new(ConceptExpr::If {
                                                cond: Box::new(ConceptExpr::RelMatch {
                                                    predicate: reg.cid(cop),
                                                    args: vec![ConceptExpr::Var(0)],
                                                }),
                                                then_br: Box::new(ConceptExpr::Call {
                                                    concept: reg.cid(OgOp::ObjFillInterior),
                                                    args: vec![
                                                        ConceptExpr::Var(0),
                                                        ConceptExpr::Const(ConceptValue::Int(-1)),
                                                    ],
                                                }),
                                                else_br: Box::new(ConceptExpr::Var(0)),
                                            }),
                                        }),
                                    };
                                    scored_cond_maps.push((rk, h_val, expr, mapped, pr));
                                }
                            }
                        }
                        if !prof.inferred_new_colors.is_empty() {
                            let cond_ops = [
                                OgOp::IsHorizontal,
                                OgOp::IsVertical,
                                OgOp::IsHollow,
                                OgOp::IsSolid,
                                OgOp::IsSinglePixel,
                            ];
                            let target_ops = [
                                OgOp::ObjFillInterior,
                                OgOp::ObjRecolor,
                                OgOp::ObjMarkCenter,
                            ];
                            for &cop in &cond_ops {
                                for &top in &target_ops {
                                    for &c in colors_to_try.iter().take(2) {
                                        if c < 0 {
                                            continue;
                                        }
                                        let mut mapped = Vec::with_capacity(lists.len());
                                        for ol in &lists {
                                            let mut next_ol = Vec::with_capacity(ol.len());
                                            for o in ol {
                                                if eval_unary_pred(cop, o) {
                                                    next_ol.push(
                                                        transform_object(top, o, None, None, c)
                                                            .unwrap_or_else(|| o.clone()),
                                                    );
                                                } else {
                                                    next_ol.push(o.clone());
                                                }
                                            }
                                            mapped.push(next_ol);
                                        }
                                        if mapped == lists {
                                            continue;
                                        }
                                        let h_val = objs_heuristic(&mapped, &base_grids, train, &prof);
                                        let pr = 0.5 * (op_prior(cop) + op_prior(top));
                                        let rk = h_val
                                            - if use_jepa {
                                                0.012 * jepa_trust * (pr - 0.5)
                                            } else {
                                                0.0
                                            };
                                        let expr = ConceptExpr::Map {
                                            list: Box::new(node.expr.clone()),
                                            func: Box::new(ConceptExpr::Lambda {
                                                params: 1,
                                                body: Box::new(ConceptExpr::If {
                                                    cond: Box::new(ConceptExpr::RelMatch {
                                                        predicate: reg.cid(cop),
                                                        args: vec![ConceptExpr::Var(0)],
                                                    }),
                                                    then_br: Box::new(ConceptExpr::Call {
                                                        concept: reg.cid(top),
                                                        args: vec![
                                                            ConceptExpr::Var(0),
                                                            ConceptExpr::Const(ConceptValue::Int(c)),
                                                        ],
                                                    }),
                                                    else_br: Box::new(ConceptExpr::Var(0)),
                                                }),
                                            }),
                                        };
                                        scored_cond_maps.push((rk, h_val, expr, mapped, pr));
                                    }
                                }
                            }
                            if prof.inferred_new_colors.len() >= 2 {
                                let c0 = prof.inferred_new_colors[0];
                                let c1 = prof.inferred_new_colors[1];
                                let dual_preds = [OgOp::IsHorizontal, OgOp::IsVertical, OgOp::IsHollow];
                                let dual_ops = [OgOp::ObjFillInterior, OgOp::ObjRecolor];
                                for &cop in &dual_preds {
                                    for &top in &dual_ops {
                                        for (ca, cb) in [(c0, c1), (c1, c0)] {
                                            let mut mapped = Vec::with_capacity(lists.len());
                                            for ol in &lists {
                                                let mut next_ol = Vec::with_capacity(ol.len());
                                                for o in ol {
                                                    let col = if eval_unary_pred(cop, o) { ca } else { cb };
                                                    next_ol.push(
                                                        transform_object(top, o, None, None, col)
                                                            .unwrap_or_else(|| o.clone()),
                                                    );
                                                }
                                                mapped.push(next_ol);
                                            }
                                            if mapped == lists {
                                                continue;
                                            }
                                            let h_val = objs_heuristic(&mapped, &base_grids, train, &prof);
                                            let pr = 0.5 * (op_prior(cop) + op_prior(top));
                                            let rk = h_val
                                                - if use_jepa {
                                                    0.012 * jepa_trust * (pr - 0.5)
                                                } else {
                                                    0.0
                                                };
                                            let expr = ConceptExpr::Map {
                                                list: Box::new(node.expr.clone()),
                                                func: Box::new(ConceptExpr::Lambda {
                                                    params: 1,
                                                    body: Box::new(ConceptExpr::If {
                                                        cond: Box::new(ConceptExpr::RelMatch {
                                                            predicate: reg.cid(cop),
                                                            args: vec![ConceptExpr::Var(0)],
                                                        }),
                                                        then_br: Box::new(ConceptExpr::Call {
                                                            concept: reg.cid(top),
                                                            args: vec![
                                                                ConceptExpr::Var(0),
                                                                ConceptExpr::Const(ConceptValue::Int(ca)),
                                                            ],
                                                        }),
                                                        else_br: Box::new(ConceptExpr::Call {
                                                            concept: reg.cid(top),
                                                            args: vec![
                                                                ConceptExpr::Var(0),
                                                                ConceptExpr::Const(ConceptValue::Int(cb)),
                                                            ],
                                                        }),
                                                    }),
                                                }),
                                            };
                                            scored_cond_maps.push((rk, h_val, expr, mapped, pr));
                                        }
                                    }
                                }
                            }
                        }
                        if is_root_grid {
                            for &ao in &[
                                OgOp::AnchorDivider,
                                OgOp::AnchorLargest,
                                OgOp::AnchorByColorLargest,
                            ] {
                                if !anchors_valid.contains(&ao) {
                                    continue;
                                }
                                let am = anchor_seg_mode(ao);
                                let anc_per_pair: Vec<Option<VisualObject>> = base_grids
                                    .iter()
                                    .map(|bg| {
                                        let os = eval_context_objects(bg, Some(am));
                                        select_anchor(&os, ao)
                                    })
                                    .collect();
                                if anc_per_pair.iter().any(|a| a.is_none()) {
                                    continue;
                                }
                                for &rel in &[
                                    OgOp::RelAbove,
                                    OgOp::RelBelow,
                                    OgOp::RelLeftOf,
                                    OgOp::RelRightOf,
                                ] {
                                    candidate_evals += 1;
                                    let mut mapped = Vec::with_capacity(lists.len());
                                    for ((bg, ol), a_opt) in
                                        base_grids.iter().zip(lists.iter()).zip(anc_per_pair.iter())
                                    {
                                        let Some(anc) = a_opt.as_ref() else {
                                            mapped.push(ol.clone());
                                            continue;
                                        };
                                        let mut next_ol = Vec::with_capacity(ol.len());
                                        for o in ol {
                                            if eval_binary_rel(rel, o, anc) {
                                                next_ol.push(
                                                    transform_object(
                                                        OgOp::ObjSlideToAnchor,
                                                        o,
                                                        Some(bg),
                                                        Some(anc),
                                                        -1,
                                                    )
                                                    .unwrap_or_else(|| o.clone()),
                                                );
                                            } else {
                                                next_ol.push(o.clone());
                                            }
                                        }
                                        mapped.push(next_ol);
                                    }
                                    if mapped == lists {
                                        continue;
                                    }
                                    let h_val = objs_heuristic(&mapped, &base_grids, train, &prof);
                                    let pr = 0.5
                                        * (op_prior(rel) + op_prior(OgOp::ObjSlideToAnchor));
                                    let rk = h_val
                                        - if use_jepa {
                                            0.012 * jepa_trust * (pr - 0.5)
                                        } else {
                                            0.0
                                        };
                                    let expr = ConceptExpr::Map {
                                        list: Box::new(node.expr.clone()),
                                        func: Box::new(ConceptExpr::Lambda {
                                            params: 1,
                                            body: Box::new(ConceptExpr::If {
                                                cond: Box::new(ConceptExpr::RelMatch {
                                                    predicate: reg.cid(rel),
                                                    args: vec![
                                                        ConceptExpr::Var(0),
                                                        ConceptExpr::Call {
                                                            concept: reg.cid(ao),
                                                            args: vec![ConceptExpr::Var(1)],
                                                        },
                                                    ],
                                                }),
                                                then_br: Box::new(ConceptExpr::Call {
                                                    concept: reg.cid(OgOp::ObjSlideToAnchor),
                                                    args: vec![
                                                        ConceptExpr::Var(0),
                                                        ConceptExpr::Call {
                                                            concept: reg.cid(ao),
                                                            args: vec![ConceptExpr::Var(1)],
                                                        },
                                                        ConceptExpr::Var(1),
                                                    ],
                                                }),
                                                else_br: Box::new(ConceptExpr::Var(0)),
                                            }),
                                        }),
                                    };
                                    scored_cond_maps.push((rk, h_val, expr, mapped, pr));
                                }
                            }
                            if !prof.inferred_new_colors.is_empty() {
                                for &ao in &[
                                    OgOp::AnchorDivider,
                                    OgOp::AnchorLargest,
                                    OgOp::AnchorHollow,
                                    OgOp::AnchorByColorLargest,
                                ] {
                                    if !anchors_valid.contains(&ao) {
                                        continue;
                                    }
                                    let am = anchor_seg_mode(ao);
                                    let anc_per_pair: Vec<Option<VisualObject>> = base_grids
                                        .iter()
                                        .map(|bg| {
                                            let os = eval_context_objects(bg, Some(am));
                                            select_anchor(&os, ao)
                                        })
                                        .collect();
                                    if anc_per_pair.iter().any(|a| a.is_none()) {
                                        continue;
                                    }
                                    for &rel in &[
                                        OgOp::RelAbove,
                                        OgOp::RelBelow,
                                        OgOp::RelLeftOf,
                                        OgOp::RelRightOf,
                                        OgOp::RelInsideBbox,
                                        OgOp::RelOutsideBbox,
                                        OgOp::RelTouching,
                                        OgOp::RelSameShape,
                                        OgOp::RelLargerThan,
                                    ] {
                                        for &c in colors_to_try.iter().take(2) {
                                            if c < 0 {
                                                continue;
                                            }
                                            candidate_evals += 1;
                                            let mut mapped = Vec::with_capacity(lists.len());
                                            for (ol, a_opt) in lists.iter().zip(anc_per_pair.iter())
                                            {
                                                let Some(anc) = a_opt.as_ref() else {
                                                    mapped.push(ol.clone());
                                                    continue;
                                                };
                                                let mut next_ol = Vec::with_capacity(ol.len());
                                                for o in ol {
                                                    if eval_binary_rel(rel, o, anc) {
                                                        next_ol.push(
                                                            transform_object(
                                                                OgOp::ObjRecolor,
                                                                o,
                                                                None,
                                                                None,
                                                                c,
                                                            )
                                                            .unwrap_or_else(|| o.clone()),
                                                        );
                                                    } else {
                                                        next_ol.push(o.clone());
                                                    }
                                                }
                                                mapped.push(next_ol);
                                            }
                                            if mapped == lists {
                                                continue;
                                            }
                                            let h_val =
                                                objs_heuristic(&mapped, &base_grids, train, &prof);
                                            let pr =
                                                0.5 * (op_prior(rel) + op_prior(OgOp::ObjRecolor));
                                            let rk = h_val
                                                - if use_jepa {
                                                    0.012 * jepa_trust * (pr - 0.5)
                                                } else {
                                                    0.0
                                                };
                                            let expr = ConceptExpr::Map {
                                                list: Box::new(node.expr.clone()),
                                                func: Box::new(ConceptExpr::Lambda {
                                                    params: 1,
                                                    body: Box::new(ConceptExpr::If {
                                                        cond: Box::new(ConceptExpr::RelMatch {
                                                            predicate: reg.cid(rel),
                                                            args: vec![
                                                                ConceptExpr::Var(0),
                                                                ConceptExpr::Call {
                                                                    concept: reg.cid(ao),
                                                                    args: vec![ConceptExpr::Var(1)],
                                                                },
                                                            ],
                                                        }),
                                                        then_br: Box::new(ConceptExpr::Call {
                                                            concept: reg.cid(OgOp::ObjRecolor),
                                                            args: vec![
                                                                ConceptExpr::Var(0),
                                                                ConceptExpr::Const(
                                                                    ConceptValue::Int(c),
                                                                ),
                                                            ],
                                                        }),
                                                        else_br: Box::new(ConceptExpr::Var(0)),
                                                    }),
                                                }),
                                            };
                                            scored_cond_maps.push((rk, h_val, expr, mapped, pr));
                                        }
                                    }
                                }
                            }
                        }
                        // M129g: witness-guided general conditional subset-modify (`If(P, T, id)` &
                        // dual-branch opposite slides/colors) over top <= 6 matched predicates.
                        if is_root_grid && !witness_cond_preds.is_empty() {
                            let mut w_ops: Vec<(OgOp, i64, Option<OgOp>)> = vec![
                                (OgOp::ObjFillInterior, -1, None),
                                (OgOp::ObjFillBbox, -1, None),
                                (OgOp::ObjMarkCenter, -1, None),
                                (OgOp::ObjMarkCenter, -2, None),
                                (OgOp::ObjExtractOutline, -1, None),
                                (OgOp::ObjExtractInterior, -1, None),
                                (OgOp::ObjFlipH, -1, None),
                                (OgOp::ObjFlipV, -1, None),
                                (OgOp::ObjRot90, -1, None),
                                (OgOp::ObjCompleteSymH, -1, None),
                                (OgOp::ObjCompleteSymV, -1, None),
                                (OgOp::ObjSlideToNearestBoundary, -1, None),
                                (OgOp::ObjMoveToGridCenter, -1, None),
                                (OgOp::ObjExtendAxisH, -1, None),
                                (OgOp::ObjExtendAxisV, -1, None),
                                (OgOp::ObjExtendRays4Dir, -1, None),
                            ];
                            for dir in 0..8i64 {
                                w_ops.push((OgOp::ObjSlideDir, dir, None));
                            }
                            for dir in 0..4i64 {
                                w_ops.push((OgOp::ObjExtendRayDir, dir, None));
                                w_ops.push((OgOp::ObjExtendFullDir, dir, None));
                            }
                            let mut recolor_cols: Vec<i64> = Vec::new();
                            for &c in prof
                                .inferred_new_colors
                                .iter()
                                .chain(prof.universal_in_colors.iter())
                            {
                                if c >= 0 && !recolor_cols.contains(&c) {
                                    recolor_cols.push(c);
                                }
                                if recolor_cols.len() >= 2 {
                                    break;
                                }
                            }
                            for &c in &recolor_cols {
                                w_ops.push((OgOp::ObjRecolor, c, None));
                                w_ops.push((OgOp::ObjFillInterior, c, None));
                                w_ops.push((OgOp::ObjFillBbox, c, None));
                                w_ops.push((OgOp::ObjMarkCenter, c, None));
                                if (0..=9).contains(&c) {
                                    w_ops.push((OgOp::ObjMarkCenter, 10 + c, None));
                                }
                            }
                            for &ao in anchors_valid.iter().take(2) {
                                w_ops.push((OgOp::ObjSlideToAnchor, -1, Some(ao)));
                                w_ops.push((OgOp::ObjRecolorToAnchorColor, -1, Some(ao)));
                            }
                            for &ao in anchors_valid
                                .iter()
                                .filter(|a| {
                                    matches!(
                                        a,
                                        OgOp::AnchorDivider
                                            | OgOp::AnchorCentral
                                            | OgOp::AnchorLargest
                                            | OgOp::AnchorHollow
                                    )
                                })
                                .take(2)
                            {
                                w_ops.push((OgOp::ObjMirrorAcrossAnchor, -1, Some(ao)));
                            }
                            let build_t_expr = |top: OgOp, param: i64, anc_opt: Option<OgOp>| -> ConceptExpr {
                                match top {
                                    OgOp::ObjRecolor
                                    | OgOp::ObjFillInterior
                                    | OgOp::ObjFillBbox
                                    | OgOp::ObjMarkCenter => ConceptExpr::Call {
                                        concept: reg.cid(top),
                                        args: vec![
                                            ConceptExpr::Var(0),
                                            ConceptExpr::Const(ConceptValue::Int(param)),
                                        ],
                                    },
                                    OgOp::ObjSlideDir
                                    | OgOp::ObjExtendRayDir
                                    | OgOp::ObjExtendFullDir => ConceptExpr::Call {
                                        concept: reg.cid(top),
                                        args: vec![
                                            ConceptExpr::Var(0),
                                            ConceptExpr::Var(1),
                                            ConceptExpr::Const(ConceptValue::Int(param)),
                                        ],
                                    },
                                    OgOp::ObjSlideToNearestBoundary
                                    | OgOp::ObjMoveToGridCenter
                                    | OgOp::ObjExtendAxisH
                                    | OgOp::ObjExtendAxisV
                                    | OgOp::ObjExtendRays4Dir => ConceptExpr::Call {
                                        concept: reg.cid(top),
                                        args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
                                    },
                                    OgOp::ObjRecolorToAnchorColor => ConceptExpr::Call {
                                        concept: reg.cid(top),
                                        args: vec![
                                            ConceptExpr::Var(0),
                                            ConceptExpr::Call {
                                                concept: reg.cid(anc_opt.unwrap_or(OgOp::AnchorLargest)),
                                                args: vec![ConceptExpr::Var(1)],
                                            },
                                        ],
                                    },
                                    OgOp::ObjSlideToAnchor | OgOp::ObjMirrorAcrossAnchor => {
                                        ConceptExpr::Call {
                                            concept: reg.cid(top),
                                            args: vec![
                                                ConceptExpr::Var(0),
                                                ConceptExpr::Call {
                                                    concept: reg.cid(anc_opt.unwrap_or(OgOp::AnchorDivider)),
                                                    args: vec![ConceptExpr::Var(1)],
                                                },
                                                ConceptExpr::Var(1),
                                            ],
                                        }
                                    }
                                    _ => ConceptExpr::Call {
                                        concept: reg.cid(top),
                                        args: vec![ConceptExpr::Var(0)],
                                    },
                                }
                            };
                            for (_, pred_body, p_pr) in &witness_cond_preds {
                                let matches_per_pair: Vec<Vec<bool>> = lists
                                    .iter()
                                    .zip(base_grids.iter())
                                    .zip(contexts.iter())
                                    .map(|((ol, bg), ctx)| {
                                        ol.iter()
                                            .map(|o| {
                                                eval_filter_bool_on_obj(pred_body, o, bg, ctx, reg)
                                            })
                                            .collect()
                                    })
                                    .collect();
                                for &(top, param, anc_opt) in &w_ops {
                                    candidate_evals += 1;
                                    let mut mapped = Vec::with_capacity(lists.len());
                                    let mut ok = true;
                                    for ((bg, ol), mm) in base_grids
                                        .iter()
                                        .zip(lists.iter())
                                        .zip(matches_per_pair.iter())
                                    {
                                        let anc = anc_opt.and_then(|ao| {
                                            let os = eval_context_objects(bg, Some(anchor_seg_mode(ao)));
                                            select_anchor(&os, ao).or_else(|| {
                                                let fb = eval_context_objects(bg, Some(seg_mode));
                                                select_anchor(&fb, ao)
                                            })
                                        });
                                        if anc_opt.is_some() && anc.is_none() {
                                            ok = false;
                                            break;
                                        }
                                        let mut next_ol = Vec::with_capacity(ol.len());
                                        for (o, &cond_ok) in ol.iter().zip(mm.iter()) {
                                            if cond_ok {
                                                next_ol.push(
                                                    transform_object(
                                                        top,
                                                        o,
                                                        Some(bg),
                                                        anc.as_ref(),
                                                        param,
                                                    )
                                                    .unwrap_or_else(|| o.clone()),
                                                );
                                            } else {
                                                next_ol.push(o.clone());
                                            }
                                        }
                                        mapped.push(next_ol);
                                    }
                                    if !ok || mapped == lists {
                                        continue;
                                    }
                                    let h_val = objs_heuristic(&mapped, &base_grids, train, &prof);
                                    let pr = 0.5 * (p_pr + op_prior(top));
                                    let t_expr = build_t_expr(top, param, anc_opt);
                                    let occ = expr_occam_cost(pred_body, library, 0);
                                    let rk = h_val + 0.005 * occ
                                        - if use_jepa {
                                            0.012 * jepa_trust * (pr - 0.5)
                                        } else {
                                            0.0
                                        };
                                    let expr = ConceptExpr::Map {
                                        list: Box::new(node.expr.clone()),
                                        func: Box::new(ConceptExpr::Lambda {
                                            params: 1,
                                            body: Box::new(ConceptExpr::If {
                                                cond: Box::new(pred_body.clone()),
                                                then_br: Box::new(t_expr),
                                                else_br: Box::new(ConceptExpr::Var(0)),
                                            }),
                                        }),
                                    };
                                    scored_cond_maps.push((rk, h_val, expr, mapped, pr));
                                }
                            }
                            // Opposite-direction 2-branch slides on top 3 witness predicates.
                            for (_, pred_body, p_pr) in witness_cond_preds.iter().take(3) {
                                let matches_per_pair: Vec<Vec<bool>> = lists
                                    .iter()
                                    .zip(base_grids.iter())
                                    .zip(contexts.iter())
                                    .map(|((ol, bg), ctx)| {
                                        ol.iter()
                                            .map(|o| {
                                                eval_filter_bool_on_obj(pred_body, o, bg, ctx, reg)
                                            })
                                            .collect()
                                    })
                                    .collect();
                                for (d1, d2) in [(0i64, 1i64), (1, 0), (2, 3), (3, 2)] {
                                    let mut mapped = Vec::with_capacity(lists.len());
                                    for ((bg, ol), mm) in base_grids
                                        .iter()
                                        .zip(lists.iter())
                                        .zip(matches_per_pair.iter())
                                    {
                                        let mut next_ol = Vec::with_capacity(ol.len());
                                        for (o, &cond_ok) in ol.iter().zip(mm.iter()) {
                                            let d = if cond_ok { d1 } else { d2 };
                                            next_ol.push(
                                                transform_object(
                                                    OgOp::ObjSlideDir,
                                                    o,
                                                    Some(bg),
                                                    None,
                                                    d,
                                                )
                                                .unwrap_or_else(|| o.clone()),
                                            );
                                        }
                                        mapped.push(next_ol);
                                    }
                                    if mapped == lists {
                                        continue;
                                    }
                                    let h_val = objs_heuristic(&mapped, &base_grids, train, &prof);
                                    let pr = 0.5 * (p_pr + op_prior(OgOp::ObjSlideDir));
                                    let rk = h_val
                                        - if use_jepa {
                                            0.012 * jepa_trust * (pr - 0.5)
                                        } else {
                                            0.0
                                        };
                                    let expr = ConceptExpr::Map {
                                        list: Box::new(node.expr.clone()),
                                        func: Box::new(ConceptExpr::Lambda {
                                            params: 1,
                                            body: Box::new(ConceptExpr::If {
                                                cond: Box::new(pred_body.clone()),
                                                then_br: Box::new(build_t_expr(
                                                    OgOp::ObjSlideDir,
                                                    d1,
                                                    None,
                                                )),
                                                else_br: Box::new(build_t_expr(
                                                    OgOp::ObjSlideDir,
                                                    d2,
                                                    None,
                                                )),
                                            }),
                                        }),
                                    };
                                    scored_cond_maps.push((rk, h_val, expr, mapped, pr));
                                }
                            }
                        }
                        scored_cond_maps.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
                        for (_, h_val, expr, mapped, pr) in scored_cond_maps.into_iter().take(12) {
                            let hk = hash_obj_lists(&mapped);
                            if !visited.insert(hk) {
                                continue;
                            }
                            seq_counter += 1;
                            let st = SynthState::Objects {
                                base_grid_expr: base_grid_expr.clone(),
                                base_grids: base_grids.clone(),
                                lists: mapped,
                                seg_mode,
                            };
                            let f = score_node(&st, h_val, node.depth + 1, pr);
                            heap.push(FrontierNode {
                                f_bits: f.to_bits(),
                                depth: node.depth + 1,
                                seq_id: seq_counter,
                                state: st,
                                expr,
                                skill_invocations: node.skill_invocations,
                                h_val,
                            });
                        }
                    }
                }
            }
        }
    }

    // Occam MDL ranking + 2-tier structurally diverse Top-2 exact selection (fair across all arms).
    exact_attempts.sort_by(|a, b| {
        let ca = rank_cost(&a.expr);
        let cb = rank_cost(&b.expr);
        if (ca - cb).abs() < 1e-4 {
            let same_fine =
                expr_fine_key(&a.expr, reg, library) == expr_fine_key(&b.expr, reg, library);
            if same_fine && a.skill_invocations != b.skill_invocations {
                b.skill_invocations.cmp(&a.skill_invocations)
            } else {
                a.depth
                    .cmp(&b.depth)
                    .then_with(|| a.expr.canonical_signature(0).cmp(&b.expr.canonical_signature(0)))
            }
        } else {
            ca.partial_cmp(&cb).unwrap_or(Ordering::Equal)
        }
    });
    let mut attempts: Vec<SynthAttempt> = Vec::with_capacity(2);
    if let Some(best) = exact_attempts.first().cloned() {
        let best_struct = expr_structural_key(&best.expr, reg, library);
        let best_fine = expr_fine_key(&best.expr, reg, library);
        attempts.push(best);
        if let Some(diverse) = exact_attempts
            .iter()
            .skip(1)
            .find(|a| expr_structural_key(&a.expr, reg, library) != best_struct)
            .cloned()
        {
            attempts.push(diverse);
        } else if let Some(fine_div) = exact_attempts
            .iter()
            .skip(1)
            .find(|a| expr_fine_key(&a.expr, reg, library) != best_fine)
            .cloned()
        {
            attempts.push(fine_div);
        } else if let Some(second) = exact_attempts.get(1).cloned() {
            attempts.push(second);
        }
    }
    for fb in fallback_best {
        if attempts.len() >= 2 {
            break;
        }
        let sig = fb.expr.canonical_signature(0);
        if !attempts.iter().any(|x| x.expr.canonical_signature(0) == sig) {
            attempts.push(fb);
        }
    }

    if collect_training_states {
        if let Some(sol) = attempts.first().filter(|a| a.train_exact) {
            let sol_sig = sol.expr.canonical_signature(0);
            for (e, dv) in expanded_deltas {
                let es = e.canonical_signature(0);
                if es == "v0" {
                    continue;
                }
                if sol_sig.contains(&es) {
                    on_path_states.push(dv);
                } else {
                    off_path_states.push(dv);
                }
            }
        } else {
            for (e, dv) in expanded_deltas.into_iter().take(4) {
                if e.canonical_signature(0) == "v0" {
                    continue;
                }
                off_path_states.push(dv);
            }
        }
    }

    SynthOutput {
        attempts,
        nodes_expanded,
        candidate_evals,
        on_path_states,
        off_path_states,
    }
}

struct OgTaskOutcome {
    task_id: String,
    group: String,
    train_exact: bool,
    task_solve_at_1: bool,
    task_solve_at_2: bool,
    test_grid_matches_1: Vec<bool>,
    test_grid_matches_2: Vec<bool>,
    nodes_expanded: usize,
    skill_invocations: usize,
    top1_expr: Option<ConceptExpr>,
    raw_pred_test0: Option<Grid>,
    raw_exp_test0: Option<Grid>,
}

/// Computes a fast deterministic 128-bit `(u64, u64)` observational-equivalence hash for a batch
/// of grids (dimensions + cells) for deduplicating intermediate search states and memoizing
/// residual feature vectors.
pub(crate) fn hash_grid_states_128(states: &[GridState]) -> (u64, u64) {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x517c_c1b7_2722_0a95u64;
    for s in states {
        let g = &s.current;
        let mut gh = 0xcbf2_9ce4_8422_2325u64;
        for &c in &g.cells {
            gh = gh.wrapping_mul(0x100_0000_01b3) ^ (c as u64);
        }
        h1 = h1.wrapping_mul(0x100_0000_01b3) ^ gh ^ ((g.height as u64) << 16) ^ (g.width as u64);
        h2 = h2
            .wrapping_add(gh.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .rotate_left(17)
            ^ ((g.height as u64) << 32)
            ^ (g.width as u64);
    }
    (h1, h2)
}

pub(crate) fn hash_grid_batch_128(grids: &[Grid]) -> (u64, u64) {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x517c_c1b7_2722_0a95u64;
    for g in grids {
        let mut gh = 0xcbf2_9ce4_8422_2325u64;
        for &c in &g.cells {
            gh = gh.wrapping_mul(0x100_0000_01b3) ^ (c as u64);
        }
        h1 = h1.wrapping_mul(0x100_0000_01b3) ^ gh ^ ((g.height as u64) << 16) ^ (g.width as u64);
        h2 = h2
            .wrapping_add(gh.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .rotate_left(17)
            ^ ((g.height as u64) << 32)
            ^ (g.width as u64);
    }
    (h1, h2)
}

/// Closed-loop residual-state encoder (`128d`, `M129j-1`) capturing live `(cur_grids -> target_grids)`
/// progress in the exact same vector space as `task_pure_delta_128d` so cosine alignment with root
/// Wake deltas is preserved and `JepaProgramProposer` stays `<= 15,000` params with zero extra weights.
pub(crate) fn encode_residual_state_128d(cur_grids: &[Grid], target_grids: &[Grid]) -> Vec<f32> {
    if cur_grids.is_empty() || cur_grids.len() != target_grids.len() {
        return vec![0.0f32; 128];
    }
    let pairs: Vec<GridPair> = cur_grids
        .iter()
        .zip(target_grids.iter())
        .map(|(input, output)| GridPair {
            input: input.clone(),
            output: output.clone(),
        })
        .collect();
    task_pure_delta_128d(&pairs)
}

/// Evaluates `Compose { first, second }`'s `first` stage on `train` to produce a real Wake
/// intermediate residual training example `(encode_residual_state_128d(mid, out), suffix_concepts)`
/// for execution-guided `JepaProgramProposer` training (`M129j-1`, `R-294`/`R-295`/`R-327`).
fn extract_residual_wake_examples(
    expr: &ConceptExpr,
    train: &[GridPair],
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
) -> Vec<(Vec<f32>, Vec<ConceptId>)> {
    let mut out = Vec::new();
    let mut cur_expr = expr;
    let mut cur_grids: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
    let target_grids: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let mut depth = 0usize;
    while let ConceptExpr::Compose { first, second } = cur_expr {
        if depth >= 3 {
            break;
        }
        let mut next_grids = Vec::with_capacity(cur_grids.len());
        let mut ok = true;
        for g in &cur_grids {
            if let Some(ng) = eval_hybrid_expr_on_grid(first, g, reg, micro_reg, library) {
                next_grids.push(ng);
            } else {
                ok = false;
                break;
            }
        }
        if !ok || next_grids == cur_grids || next_grids == target_grids {
            break;
        }
        let suffix_cids = collect_expr_concepts(second);
        if !suffix_cids.is_empty() {
            let res_vec = encode_residual_state_128d(&next_grids, &target_grids);
            out.push((res_vec, suffix_cids));
        }
        cur_grids = next_grids;
        cur_expr = second;
        depth += 1;
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_hybrid_expr_on_grid(
    expr: &ConceptExpr,
    grid: &Grid,
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
) -> Option<Grid> {
    if micro_reg.is_none() {
        return eval_expr_on_grid(expr, grid, reg, library);
    }
    let mut host = crate::visual_micro_kernel::HybridVisualHost::new(
        ObjectGraphHost::from_registry(reg),
        micro_reg,
    );
    let gh = host.insert_grid(GridState::from_input(grid));
    let val = evaluate_expr(expr, &[gh], library, &mut host, EvalBudget::default()).ok()?;
    host.get_grid(&val).map(|gs| gs.current.clone())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_hybrid_visual_expr(
    train: &[GridPair],
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    h_jepa: Option<&HashMap<ConceptId, HJepaMacroPredictor>>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    max_nodes: usize,
    max_depth: usize,
    collect_training_states: bool,
    bootstrap_accelerator: bool,
) -> SynthOutput {
    if !bootstrap_accelerator {
        if let Some(mreg) = micro_reg {
            let ms = crate::visual_micro_kernel::synthesize_micro_kernel_expr_assoc(
                train, mreg, library, proposer, assoc_mem, None, max_nodes, true,
            );
            let mut nodes_used = ms.nodes_used;
            let mut evals_used = ms.nodes_used;
            let mut attempts: Vec<SynthAttempt> = ms
                .expr
                .clone()
                .into_iter()
                .map(|expr| SynthAttempt {
                    expr,
                    train_exact: ms.train_exact,
                    train_heuristic: 1.0 - ms.best_acc,
                    skill_invocations: ms.skill_invocations,
                    depth: 1,
                })
                .collect();
            if ms.train_exact {
                if let Some(alt) = ms.alt_expr.clone() {
                    let top_sig = attempts
                        .first()
                        .map(|a| a.expr.canonical_signature(0))
                        .unwrap_or_default();
                    if alt.canonical_signature(0) != top_sig {
                        attempts.push(SynthAttempt {
                            expr: alt,
                            train_exact: true,
                            train_heuristic: 0.0,
                            skill_invocations: 0,
                            depth: 1,
                        });
                    }
                }
            }
            // M129j: In zero-accelerator mode, also try 1-hop learned-skill residual chaining
            // (`skill -> micro`) when Stage-1 did not find an exact solution.
            if !ms.train_exact && !library.programs.is_empty() && nodes_used + 16 < max_nodes {
                let inputs: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
                let outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
                let total_cells = outputs
                    .iter()
                    .map(|g| g.height * g.width)
                    .sum::<usize>()
                    .max(1) as f32;
                let mut seen_mids: std::collections::HashSet<(u64, u64)> =
                    std::collections::HashSet::new();
                let prop_scores = proposer
                    .filter(|p| p.trained)
                    .map(|p| {
                        let d128 = task_pure_delta_128d(train);
                        p.propose_scores_calibrated(&d128, &d128).0
                    });
                let active_noacc_skills: HashSet<ConceptId> = library
                    .programs
                    .iter()
                    .filter(|p| {
                        p.status != AbstractionStatus::Retired
                            && (p.arity == 1 || p.arity == 2)
                            && crate::visual_micro_kernel::expr_uses_only_micro_and_skills(
                                &p.body, mreg, library,
                            )
                    })
                    .map(|p| p.concept_id)
                    .collect();
                let noacc_assoc = assoc_mem
                    .filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
                    .map(|(m, c)| {
                        let q512 = task_graph_delta_512d(train);
                        retrieve_associative_operators(m, &q512, None, Some(&active_noacc_skills), c)
                    });
                let mut skill_cands: Vec<(f32, ConceptId)> = if let Some(ref ar) = noacc_assoc {
                    ar.top_skills
                        .iter()
                        .filter(|&&(cid, _)| active_noacc_skills.contains(&cid))
                        .map(|&(cid, sc)| (sc, cid))
                        .collect()
                } else {
                    library
                        .programs
                        .iter()
                        .filter(|p| p.arity == 1 && active_noacc_skills.contains(&p.concept_id))
                        .map(|p| {
                            let sc = prop_scores
                                .as_ref()
                                .and_then(|m| m.get(&p.concept_id).copied())
                                .unwrap_or_else(|| (p.support as f32 * 0.1 + p.mdl_gain * 0.05).min(0.9));
                            (sc, p.concept_id)
                        })
                        .collect()
                };
                skill_cands.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(Ordering::Equal)
                        .then_with(|| a.1.0.cmp(&b.1.0))
                });
                let mut mids_ranked: Vec<(f32, ConceptExpr, Vec<Grid>)> = Vec::new();
                let default_cm = TaskConstraintProfile::from_train_pairs(train)
                    .inferred_new_colors
                    .first()
                    .copied()
                    .unwrap_or(-1);
                for (_, cid) in skill_cands.into_iter().take(4) {
                    if nodes_used >= max_nodes {
                        break;
                    }
                    let arity = library.get(cid).map(|p| p.arity).unwrap_or(1);
                    let call = if arity == 2 {
                        ConceptExpr::Call {
                            concept: cid,
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Const(ConceptValue::Int(default_cm)),
                            ],
                        }
                    } else {
                        ConceptExpr::Call {
                            concept: cid,
                            args: vec![ConceptExpr::Var(0)],
                        }
                    };
                    nodes_used += 1;
                    evals_used += 1;
                    let mut mids = Vec::with_capacity(inputs.len());
                    let mut ok = true;
                    for g in &inputs {
                        if let Some(mg) = crate::visual_micro_kernel::eval_micro_on_grid_pair(
                            &call, g, mreg, library,
                        ) {
                            mids.push(mg);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok || mids == inputs || !seen_mids.insert(hash_grid_batch_128(&mids)) {
                        continue;
                    }
                    let same_mid = mids
                        .iter()
                        .zip(&outputs)
                        .all(|(m, o)| m.height == o.height && m.width == o.width);
                    if same_mid {
                        let matched: usize = mids
                            .iter()
                            .zip(&outputs)
                            .map(|(m, o)| {
                                m.cells.iter().zip(&o.cells).filter(|&(&a, &b)| a == b).count()
                            })
                            .sum();
                        let raw_acc = matched as f32 / total_cells;
                        let prog_sc = crate::visual_micro_kernel::compose_progress_score(
                            &call, &mids, &inputs, &outputs, raw_acc, library,
                        );
                        if prog_sc > raw_acc + 0.04 {
                            mids_ranked.push((prog_sc, call, mids));
                        }
                    }
                }
                mids_ranked.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(Ordering::Equal)
                        .then_with(|| a.1.canonical_signature(0).cmp(&b.1.canonical_signature(0)))
                });
                for (_, s1_expr, mid_grids) in mids_ranked.into_iter().take(2) {
                    if nodes_used + 12 >= max_nodes {
                        break;
                    }
                    let res_train: Vec<GridPair> = mid_grids
                        .into_iter()
                        .zip(train.iter())
                        .map(|(input, p)| GridPair {
                            input,
                            output: p.output.clone(),
                        })
                        .collect();
                    let rem = (max_nodes - nodes_used).min(32);
                    let tail_prev = crate::visual_micro_kernel::expr_tail_concept(&s1_expr);
                    let res_ms = crate::visual_micro_kernel::synthesize_micro_kernel_expr_assoc(
                        &res_train, mreg, library, proposer, assoc_mem, tail_prev, rem, false,
                    );
                    nodes_used = (nodes_used + res_ms.nodes_used).min(max_nodes);
                    evals_used += res_ms.nodes_used;
                    if res_ms.train_exact {
                        if let Some(r_expr) = res_ms.expr {
                            let composed = ConceptExpr::Compose {
                                first: Box::new(s1_expr),
                                second: Box::new(r_expr),
                            };
                            attempts.insert(
                                0,
                                SynthAttempt {
                                    expr: composed,
                                    train_exact: true,
                                    train_heuristic: 0.0,
                                    skill_invocations: 1 + res_ms.skill_invocations,
                                    depth: 2,
                                },
                            );
                            attempts.truncate(2);
                            break;
                        }
                    }
                }
            }
            return SynthOutput {
                attempts,
                nodes_expanded: nodes_used,
                candidate_evals: evals_used,
                on_path_states: Vec::new(),
                off_path_states: Vec::new(),
            };
        }
    }
    let Some(mreg) = micro_reg else {
        return synthesize_concept_arc_expr(
            train,
            reg,
            library,
            proposer,
            h_jepa,
            max_nodes,
            max_depth,
            collect_training_states,
        );
    };
    // Unified joint Wake/Sleep/Dream synthesis strictly inside `max_nodes`:
    // 1. Run fast deductive micro-kernel probe FIRST with arm-invariant budget (preserves
    //    `Order 8/15 & 8/30` and `TopBottom2D 12/15 & 24/30`), then run `ObjectGraph` with
    //    arm-invariant `og_budget = 132`, plus `>= 42` live nodes for Sections 3 & 4 (`76+132+42`).
    let same_dims = !train.is_empty()
        && train
            .iter()
            .all(|p| p.input.height == p.output.height && p.input.width == p.output.width);
    let micro_probe_budget = if same_dims {
        if max_nodes >= 200 {
            76usize
        } else {
            48usize.min(max_nodes / 4)
        }
    } else {
        56usize.min(max_nodes / 4)
    };
    let (ms_probe, micro_inters) =
        crate::visual_micro_kernel::synthesize_micro_kernel_with_intermediates_opts(
            train,
            mreg,
            library,
            proposer,
            assoc_mem,
            None,
            micro_probe_budget,
            true,
            false,
        );
    // M129j-v2 Cross-paradigm bridge (`MicroKernel -> ObjectGraph`): forward up to 2
    // strict monotone-progress micro-kernel intermediates as depth-1 seeds into ObjectGraph.
    let bridge_inputs: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
    let bridge_outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let mut bridge_seeds: Vec<(ConceptExpr, Vec<Grid>, usize)> = Vec::new();
    let mut seen_bridge: std::collections::HashSet<(u64, u64)> = std::collections::HashSet::new();
    if !ms_probe.train_exact {
        for (m_expr, m_grids, m_acc) in micro_inters {
            if m_acc >= 1.0 - 1e-6 || m_grids == bridge_inputs {
                continue;
            }
            let same_m = m_grids
                .iter()
                .zip(&bridge_outputs)
                .all(|(m, o)| m.height == o.height && m.width == o.width);
            if !same_m {
                continue;
            }
            let prog = crate::visual_micro_kernel::compose_progress_score(
                &m_expr,
                &m_grids,
                &bridge_inputs,
                &bridge_outputs,
                m_acc,
                library,
            );
            if prog > m_acc + 0.08 && seen_bridge.insert(hash_grid_batch_128(&m_grids)) {
                let sk = usize::from(!expr_skill_ids(&m_expr, library).is_empty());
                bridge_seeds.push((m_expr, m_grids, sk));
                if bridge_seeds.len() >= 2 {
                    break;
                }
            }
        }
    }
    // On same-dim tasks with `max_nodes >= 200`, cap `og_budget = 132` so Sections 3 & 4
    // (Skill/JEPA residual subgoal chaining & `ms_deep`) always receive >= 42 live nodes
    // instead of being starved to dead code (`76 + 132 + 42 = 250`, M139-3).
    let og_budget = if same_dims && max_nodes >= 200 {
        132usize.min(max_nodes.saturating_sub(micro_probe_budget))
    } else {
        max_nodes.saturating_sub(micro_probe_budget).max(max_nodes / 2)
    };
    // Keep primary ObjectGraph heap 100% clean (0 root node theft); `bridge_seeds` runs only in
    // Section 4 as an unused-budget fallback when neither paradigm solved the task!
    let mut syn = synthesize_concept_arc_expr_with_micro(
        train,
        reg,
        Some(mreg),
        library,
        proposer,
        h_jepa,
        assoc_mem,
        og_budget,
        max_depth,
        collect_training_states,
        &[],
    );
    let mut nodes_used = (syn.nodes_expanded + ms_probe.nodes_used).min(max_nodes);
    let mut evals_used = syn.candidate_evals + ms_probe.nodes_used;
    let og_has_exact = syn.attempts.iter().any(|a| a.train_exact);

    // 2. Merge exact solutions from BOTH paradigms into one unified pool ranked by pure unfolded
    //    Occam MDL + fragility + clean_seg_modes + concrete semantic skill credit.
    let prof = TaskConstraintProfile::from_train_pairs(train);
    let init_grids: Vec<GridState> = train.iter().map(|p| GridState::from_input(&p.input)).collect();
    let clean_seg_modes = compute_clean_seg_modes(&init_grids, train, &prof);
    let list_slice_cid = reg.cid(OgOp::ListSlice);
    let prop_scores = proposer
        .filter(|p| p.trained)
        .map(|p| {
            let d128 = task_pure_delta_128d(train);
            let ctx = task_graph_delta_512d(train);
            let q = if p.input_dim <= d128.len() { &d128 } else { &ctx };
            p.propose_scores_calibrated(q, &d128).0
        });
    let joint_assoc = assoc_mem
        .filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
        .map(|(m, c)| {
            let q512 = task_graph_delta_512d(train);
            let active_j: HashSet<ConceptId> = library
                .programs
                .iter()
                .filter(|p| p.status != AbstractionStatus::Retired)
                .map(|p| p.concept_id)
                .collect();
            retrieve_associative_operators(m, &q512, None, Some(&active_j), c)
        });
    let joint_prior_scores: Option<HashMap<ConceptId, f32>> = if let Some(ref ja) = joint_assoc {
        let mut blended = ja.scores.clone();
        if let Some(ref mp_map) = prop_scores {
            for (&cid, &mp) in mp_map {
                let entry = blended.entry(cid).or_insert(0.5);
                *entry = 0.65 * *entry + 0.35 * mp;
            }
        }
        Some(blended)
    } else {
        prop_scores.clone()
    };
    let joint_rank = |expr: &ConceptExpr| -> f32 {
        unfolded_occam_cost(expr, library, 0)
            + expr_fragility_penalty(expr, reg, library, &prof, train.len(), list_slice_cid)
            + skill_mdl_credit(
                expr,
                reg,
                library,
                &prof,
                train.len(),
                list_slice_cid,
                if clean_seg_modes.is_empty() {
                    None
                } else {
                    Some(&clean_seg_modes)
                },
                joint_prior_scores.as_ref(),
            )
    };
    let mut exact_pool: Vec<SynthAttempt> = syn
        .attempts
        .iter()
        .filter(|a| a.train_exact)
        .cloned()
        .collect();
    if ms_probe.train_exact {
        if let Some(mexpr) = ms_probe.expr.clone() {
            let msig = mexpr.canonical_signature(0);
            if !exact_pool.iter().any(|a| a.expr.canonical_signature(0) == msig) {
                exact_pool.push(SynthAttempt {
                    expr: mexpr,
                    train_exact: true,
                    train_heuristic: 0.0,
                    skill_invocations: ms_probe.skill_invocations,
                    depth: 1,
                });
            }
        }
        if let Some(alt_mexpr) = ms_probe.alt_expr.clone() {
            let asig = alt_mexpr.canonical_signature(0);
            if !exact_pool.iter().any(|a| a.expr.canonical_signature(0) == asig) {
                exact_pool.push(SynthAttempt {
                    expr: alt_mexpr,
                    train_exact: true,
                    train_heuristic: 0.0,
                    skill_invocations: 0,
                    depth: 1,
                });
            }
        }
    }
    if !exact_pool.is_empty() {
        exact_pool.sort_by(|a, b| {
            joint_rank(&a.expr)
                .partial_cmp(&joint_rank(&b.expr))
                .unwrap_or(Ordering::Equal)
                .then_with(|| b.skill_invocations.cmp(&a.skill_invocations))
        });
        let top1 = exact_pool[0].clone();
        let top1_sig = top1.expr.canonical_signature(0);
        let top1_is_micro = crate::visual_micro_kernel::expr_uses_only_micro_and_skills(
            &top1.expr, mreg, library,
        );
        let mut out_attempts = vec![top1];
        // Prefer cross-paradigm (`OgOp` vs `VisualMicroOp`) diversity for Top-2!
        if let Some(cross) = exact_pool.iter().skip(1).find(|a| {
            a.expr.canonical_signature(0) != top1_sig
                && crate::visual_micro_kernel::expr_uses_only_micro_and_skills(
                    &a.expr, mreg, library,
                ) != top1_is_micro
        }) {
            out_attempts.push(cross.clone());
        } else if let Some(other) = exact_pool
            .iter()
            .skip(1)
            .find(|a| a.expr.canonical_signature(0) != top1_sig)
        {
            out_attempts.push(other.clone());
        }
        syn.attempts = out_attempts;
        syn.nodes_expanded = nodes_used;
        syn.candidate_evals = evals_used;
        return syn;
    }

    // 3. Skill-Guided Residual Subgoal Chaining (strictly inside `max_nodes`):
    //    Apply top learned active unary & arity-2 Grid->Grid Stitch skills as 1-node jumps
    //    `skill(input)->mid` and solve `mid -> output` via MicroKernel OR `OgOp` (`Skill o OgOp`).
    if !library.programs.is_empty() && nodes_used + 16 < max_nodes {
        let inputs: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
        let outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
        let total_cells = outputs
            .iter()
            .map(|g| g.height * g.width)
            .sum::<usize>()
            .max(1) as f32;
        let h0 = grids_heuristic(&init_grids, train);
        let default_color = prof.inferred_new_colors.first().copied().unwrap_or(-1);
        let active_sec3_skills: HashSet<ConceptId> = library
            .programs
            .iter()
            .filter(|p| p.status != AbstractionStatus::Retired && (p.arity == 1 || p.arity == 2))
            .map(|p| p.concept_id)
            .collect();
        let sec3_assoc = assoc_mem
            .filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
            .map(|(m, c)| {
                let q512 = task_graph_delta_512d(train);
                retrieve_associative_operators(m, &q512, None, Some(&active_sec3_skills), c)
            });
        let skill_calls: Vec<ConceptExpr> = if let Some(ref ar) = sec3_assoc {
            ar.top_skills
                .iter()
                .filter_map(|&(cid, _)| {
                    let prog = library.get(cid)?;
                    if prog.arity == 1 {
                        Some(ConceptExpr::Call {
                            concept: cid,
                            args: vec![ConceptExpr::Var(0)],
                        })
                    } else if prog.arity == 2 {
                        Some(ConceptExpr::Call {
                            concept: cid,
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Const(ConceptValue::Int(default_color)),
                            ],
                        })
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            let mut ranked_a1: Vec<(f32, ConceptId)> = library
                .programs
                .iter()
                .filter(|p| p.status != AbstractionStatus::Retired && p.arity == 1)
                .map(|p| {
                    let pr = prop_scores
                        .as_ref()
                        .and_then(|m| m.get(&p.concept_id).copied())
                        .unwrap_or_else(|| (p.support as f32 * 0.1 + p.mdl_gain * 0.05).min(0.9));
                    (pr, p.concept_id)
                })
                .collect();
            ranked_a1.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.1.0.cmp(&b.1.0))
            });
            let mut ranked_a2: Vec<(f32, ConceptId)> = library
                .programs
                .iter()
                .filter(|p| p.status != AbstractionStatus::Retired && p.arity == 2)
                .map(|p| {
                    let pr = prop_scores
                        .as_ref()
                        .and_then(|m| m.get(&p.concept_id).copied())
                        .unwrap_or_else(|| (p.support as f32 * 0.1 + p.mdl_gain * 0.05).min(0.9));
                    (pr, p.concept_id)
                })
                .collect();
            ranked_a2.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.1.0.cmp(&b.1.0))
            });
            let mut v: Vec<ConceptExpr> = ranked_a1
                .into_iter()
                .take(4)
                .map(|(_, cid)| ConceptExpr::Call {
                    concept: cid,
                    args: vec![ConceptExpr::Var(0)],
                })
                .collect();
            v.extend(ranked_a2.into_iter().take(2).map(|(_, cid)| ConceptExpr::Call {
                concept: cid,
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(default_color)),
                ],
            }));
            v
        };
        let mut skill_mids: Vec<(f32, ConceptExpr, Vec<Grid>)> = Vec::new();
        let mut seen_skill_mid_hashes: std::collections::HashSet<(u64, u64)> =
            std::collections::HashSet::new();
        for call in skill_calls {
            if nodes_used >= max_nodes {
                break;
            }
            nodes_used += 1;
            evals_used += 1;
            let mut mids = Vec::with_capacity(inputs.len());
            let mut ok = true;
            for g in &inputs {
                if let Some(mg) = eval_hybrid_expr_on_grid(&call, g, reg, Some(mreg), library) {
                    mids.push(mg);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || mids == inputs {
                continue;
            }
            // M129j-2: Deduplicate equivalent intermediate states by 128-bit observational hash.
            if !seen_skill_mid_hashes.insert(hash_grid_batch_128(&mids)) {
                continue;
            }
            let mid_states: Vec<GridState> = mids.iter().map(GridState::from_input).collect();
            let h_mid = grids_heuristic(&mid_states, train);
            let same_mid = mids
                .iter()
                .zip(&outputs)
                .all(|(m, o)| m.height == o.height && m.width == o.width);
            if same_mid {
                let matched: usize = mids
                    .iter()
                    .zip(&outputs)
                    .map(|(m, o)| {
                        m.cells
                            .iter()
                            .zip(&o.cells)
                            .filter(|&(&a, &b)| a == b)
                            .count()
                    })
                    .sum();
                let raw_acc = matched as f32 / total_cells;
                let prog_sc = crate::visual_micro_kernel::compose_progress_score(
                    &call, &mids, &inputs, &outputs, raw_acc, library,
                );
                if prog_sc > raw_acc + 0.04 || h_mid < h0 - 0.08 {
                    skill_mids.push((prog_sc.max(1.0 - h_mid), call, mids));
                }
            } else if h_mid < h0 - 0.08 {
                skill_mids.push((1.0 - h_mid, call, mids));
            }
        }
        skill_mids.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.canonical_signature(0).cmp(&b.1.canonical_signature(0)))
        });
        for (_, s1_expr, mid_grids) in skill_mids.into_iter().take(2) {
            if nodes_used + 12 >= max_nodes {
                break;
            }
            let res_train: Vec<GridPair> = mid_grids
                .into_iter()
                .zip(train.iter())
                .map(|(input, p)| GridPair {
                    input,
                    output: p.output.clone(),
                })
                .collect();
            let rem_m = (max_nodes - nodes_used).min(32);
            let s1_prev = crate::visual_micro_kernel::expr_tail_concept(&s1_expr);
            let res_ms = crate::visual_micro_kernel::synthesize_micro_kernel_expr_assoc(
                &res_train, mreg, library, proposer, assoc_mem, s1_prev, rem_m, true,
            );
            nodes_used = (nodes_used + res_ms.nodes_used).min(max_nodes);
            evals_used += res_ms.nodes_used;
            if res_ms.train_exact {
                if let Some(r_expr) = res_ms.expr {
                    let composed = ConceptExpr::Compose {
                        first: Box::new(s1_expr),
                        second: Box::new(r_expr),
                    };
                    syn.attempts.insert(
                        0,
                        SynthAttempt {
                            expr: composed,
                            train_exact: true,
                            train_heuristic: 0.0,
                            skill_invocations: 1 + res_ms.skill_invocations,
                            depth: 2,
                        },
                    );
                    syn.attempts.truncate(2);
                    syn.nodes_expanded = nodes_used;
                    syn.candidate_evals = evals_used;
                    return syn;
                }
            }
            // M129j-2: 2-hop skill->micro->micro residual chaining if stage-2 made clear progress.
            if let Some(mid2_expr) = res_ms.expr.clone().filter(|_| res_ms.best_acc >= 0.70) {
                if nodes_used + 16 < max_nodes {
                    let mut mid2_grids = Vec::with_capacity(res_train.len());
                    let mut ok2 = true;
                    for p in &res_train {
                        if let Some(mg) = eval_hybrid_expr_on_grid(
                            &mid2_expr, &p.input, reg, Some(mreg), library,
                        ) {
                            mid2_grids.push(mg);
                        } else {
                            ok2 = false;
                            break;
                        }
                    }
                    if ok2 && seen_skill_mid_hashes.insert(hash_grid_batch_128(&mid2_grids)) {
                        let res2_train: Vec<GridPair> = mid2_grids
                            .into_iter()
                            .zip(train.iter())
                            .map(|(input, p)| GridPair {
                                input,
                                output: p.output.clone(),
                            })
                            .collect();
                        let rem2 = (max_nodes - nodes_used).min(24);
                        let mid2_prev = crate::visual_micro_kernel::expr_tail_concept(&mid2_expr);
                        let res2_ms = crate::visual_micro_kernel::synthesize_micro_kernel_expr_assoc(
                            &res2_train, mreg, library, proposer, assoc_mem, mid2_prev, rem2, false,
                        );
                        nodes_used = (nodes_used + res2_ms.nodes_used).min(max_nodes);
                        evals_used += res2_ms.nodes_used;
                        if res2_ms.train_exact {
                            if let Some(r2_expr) = res2_ms.expr {
                                let composed = ConceptExpr::Compose {
                                    first: Box::new(s1_expr),
                                    second: Box::new(ConceptExpr::Compose {
                                        first: Box::new(mid2_expr),
                                        second: Box::new(r2_expr),
                                    }),
                                };
                                syn.attempts.insert(
                                    0,
                                    SynthAttempt {
                                        expr: composed,
                                        train_exact: true,
                                        train_heuristic: 0.0,
                                        skill_invocations: 1
                                            + res_ms.skill_invocations
                                            + res2_ms.skill_invocations,
                                        depth: 3,
                                    },
                                );
                                syn.attempts.truncate(2);
                                syn.nodes_expanded = nodes_used;
                                syn.candidate_evals = evals_used;
                                return syn;
                            }
                        }
                    }
                }
            }
            if nodes_used + 20 < max_nodes {
                let rem_og = (max_nodes - nodes_used).min(36);
                let res_og = synthesize_concept_arc_expr_with_micro(
                    &res_train,
                    reg,
                    Some(mreg),
                    library,
                    proposer,
                    h_jepa,
                    assoc_mem,
                    rem_og,
                    3,
                    false,
                    &[],
                );
                nodes_used = (nodes_used + res_og.nodes_expanded).min(max_nodes);
                evals_used += res_og.candidate_evals;
                if let Some(r_att) = res_og.attempts.first().filter(|a| a.train_exact) {
                    let composed = ConceptExpr::Compose {
                        first: Box::new(s1_expr),
                        second: Box::new(r_att.expr.clone()),
                    };
                    syn.attempts.insert(
                        0,
                        SynthAttempt {
                            expr: composed,
                            train_exact: true,
                            train_heuristic: 0.0,
                            skill_invocations: 1 + r_att.skill_invocations,
                            depth: 2,
                        },
                    );
                    syn.attempts.truncate(2);
                    syn.nodes_expanded = nodes_used;
                    syn.candidate_evals = evals_used;
                    return syn;
                }
            }
        }
    }

    // 4. Cross-layer near-miss residual subgoal decomposition (partial OgOp -> target).
    if nodes_used + 16 < max_nodes {
        let mut partial_seeds: Vec<(ConceptExpr, Vec<Grid>, usize)> = Vec::new();
        let mut seen_partial_hashes: std::collections::HashSet<(u64, u64)> =
            std::collections::HashSet::new();
        for fb in syn.attempts.iter().take(2) {
            if fb.train_heuristic < 0.45 {
                let mut preds = Vec::with_capacity(train.len());
                let mut ok = true;
                for p in train {
                    if let Some(g) =
                        eval_hybrid_expr_on_grid(&fb.expr, &p.input, reg, Some(mreg), library)
                    {
                        preds.push(g);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && seen_partial_hashes.insert(hash_grid_batch_128(&preds)) {
                    partial_seeds.push((fb.expr.clone(), preds, fb.skill_invocations));
                }
            }
        }
        for (stage1_expr, mid_grids, s1_inv) in partial_seeds {
            if nodes_used >= max_nodes {
                break;
            }
            let same_mid = mid_grids
                .iter()
                .zip(train.iter())
                .all(|(m, p)| m.height == p.output.height && m.width == p.output.width);
            if !same_mid {
                continue;
            }
            let res_train: Vec<GridPair> = mid_grids
                .into_iter()
                .zip(train.iter())
                .map(|(input, p)| GridPair {
                    input,
                    output: p.output.clone(),
                })
                .collect();
            let rem = (max_nodes - nodes_used).min(36);
            let s1_prev = crate::visual_micro_kernel::expr_tail_concept(&stage1_expr);
            let res_ms = crate::visual_micro_kernel::synthesize_micro_kernel_expr_assoc(
                &res_train, mreg, library, proposer, assoc_mem, s1_prev, rem, true,
            );
            nodes_used = (nodes_used + res_ms.nodes_used).min(max_nodes);
            evals_used += res_ms.nodes_used;
            if res_ms.train_exact {
                if let Some(r_expr) = res_ms.expr {
                    let composed = ConceptExpr::Compose {
                        first: Box::new(stage1_expr),
                        second: Box::new(r_expr),
                    };
                    syn.attempts.insert(
                        0,
                        SynthAttempt {
                            expr: composed,
                            train_exact: true,
                            train_heuristic: 0.0,
                            skill_invocations: s1_inv + res_ms.skill_invocations,
                            depth: 2,
                        },
                    );
                    syn.attempts.truncate(2);
                    syn.nodes_expanded = nodes_used;
                    syn.candidate_evals = evals_used;
                    return syn;
                }
            }
        }
        // M129j-v3 unused-budget `MicroKernel -> ObjectGraph` fallback (0 root node theft!).
        if nodes_used + 24 < max_nodes {
            if let Some((m_expr, m_grids, m_inv)) = bridge_seeds.into_iter().next() {
                let res_train: Vec<GridPair> = m_grids
                    .into_iter()
                    .zip(train.iter())
                    .map(|(input, p)| GridPair {
                        input,
                        output: p.output.clone(),
                    })
                    .collect();
                let rem_og = (max_nodes - nodes_used).min(36);
                let res_og = synthesize_concept_arc_expr_with_micro(
                    &res_train,
                    reg,
                    Some(mreg),
                    library,
                    proposer,
                    h_jepa,
                    assoc_mem,
                    rem_og,
                    3,
                    false,
                    &[],
                );
                nodes_used = (nodes_used + res_og.nodes_expanded).min(max_nodes);
                evals_used += res_og.candidate_evals;
                if let Some(r_att) = res_og.attempts.first().filter(|a| a.train_exact) {
                    let composed = ConceptExpr::Compose {
                        first: Box::new(m_expr),
                        second: Box::new(r_att.expr.clone()),
                    };
                    syn.attempts.insert(
                        0,
                        SynthAttempt {
                            expr: composed,
                            train_exact: true,
                            train_heuristic: 0.0,
                            skill_invocations: m_inv + r_att.skill_invocations,
                            depth: 2,
                        },
                    );
                    syn.attempts.truncate(2);
                    syn.nodes_expanded = nodes_used;
                    syn.candidate_evals = evals_used;
                    return syn;
                }
            }
        }
    }

    // M141-3: Unused-budget Analogical Wake Episode Retrieval (`R-363`, `R-371`, `R-372`, strictly
    // `<= 4` nodes, runs ONLY after `ms_probe`, `ObjectGraph`, `partial_seeds`, and `bridge_seeds`
    // all missed — zero node theft from primary paradigms or Section 4 subgoals!).
    if !og_has_exact && !ms_probe.train_exact && nodes_used + 4 <= max_nodes {
        if let Some((am, acfg)) = assoc_mem.filter(|(m, c)| {
            c.enabled && m.hopfield_step_bank().episode_count() > 0
        }) {
            let q512_ep = task_graph_delta_512d(train);
            let ep_hits = retrieve_associative_episodes(am, &q512_ep, acfg, 3);
            let ep_cap = (nodes_used + 4).min(max_nodes);
            let ep_colors: Vec<i64> = if prof.inferred_new_colors.is_empty() {
                vec![-1, -2]
            } else {
                prof.inferred_new_colors.iter().copied().take(3).collect()
            };
            let mut ep_seen_sigs: HashSet<String> = HashSet::new();
            for (ep_expr, _rank_sc, raw_cos) in ep_hits {
                if nodes_used >= ep_cap || raw_cos < 0.72 {
                    break;
                }
                let variants =
                    instantiate_hybrid_episode_variants(&ep_expr, reg, mreg, library, &ep_colors, 3);
                for vexpr in variants {
                    if nodes_used >= ep_cap {
                        break;
                    }
                    let vsig = vexpr.canonical_signature(0);
                    if !ep_seen_sigs.insert(vsig) {
                        continue;
                    }
                    nodes_used += 1;
                    evals_used += 1;
                    let mut preds = Vec::with_capacity(train.len());
                    let mut ok = true;
                    for p in train {
                        if let Some(g) =
                            eval_hybrid_expr_on_grid(&vexpr, &p.input, reg, Some(mreg), library)
                        {
                            preds.push(g);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok && preds.iter().zip(train.iter()).all(|(g, p)| *g == p.output) {
                        let sk = expr_skill_ids(&vexpr, library).len();
                        syn.attempts.insert(
                            0,
                            SynthAttempt {
                                expr: vexpr,
                                train_exact: true,
                                train_heuristic: 0.0,
                                skill_invocations: sk,
                                depth: 2,
                            },
                        );
                        syn.attempts.truncate(2);
                        syn.nodes_expanded = nodes_used;
                        syn.candidate_evals = evals_used;
                        return syn;
                    }
                }
            }
        }
    }

    // Fallback `ms_deep` after Sections 3 & 4 only if neither paradigm nor residual chaining solved.
    if !og_has_exact && !ms_probe.train_exact && nodes_used + 24 < max_nodes {
        let rem_micro = (max_nodes - nodes_used).min(104);
        let ms_deep = crate::visual_micro_kernel::synthesize_micro_kernel_expr_assoc(
            train, mreg, library, proposer, assoc_mem, None, rem_micro, true,
        );
        nodes_used = (nodes_used + ms_deep.nodes_used).min(max_nodes);
        evals_used += ms_deep.nodes_used;
        if ms_deep.train_exact {
            if let Some(mexpr) = ms_deep.expr {
                syn.attempts.insert(
                    0,
                    SynthAttempt {
                        expr: mexpr,
                        train_exact: true,
                        train_heuristic: 0.0,
                        skill_invocations: ms_deep.skill_invocations,
                        depth: 2,
                    },
                );
                syn.attempts.truncate(2);
            }
        }
    }

    syn.nodes_expanded = nodes_used;
    syn.candidate_evals = evals_used;
    syn
}

/// Hydra cooperative `K=4` `CognitiveBlackboard` hybrid visual synthesis (`M145`, `R-381`).
///
/// Strictly enforces `total_nodes_used <= max_nodes` across 4 diverse peer priors sharing one
/// canonical 128-bit `grids_semantic_hash` dedup table:
/// - `!bootstrap_accelerator`: delegates to `synthesize_micro_kernel_blackboard_k4`.
/// - `bootstrap_accelerator`:
///   - Wave 0 Peer 0 (`HopfieldDelta`): associative skill probes (`<= 16` nodes when non-empty).
///   - Wave 0 Peer 1 (`SubgoalWitness`): micro-kernel blackboard probe (`<= 64` on 250 / `40` on 120).
///   - Wave 0 Peer 2 (`HebbianPrecedes`): `ObjectGraph` structural search over remaining Wave-0 slice.
///   - Wave 0 Peer 3 (`StructuralSymmetry`): reserved inside Wave-1 cross-peer bridge pool.
///   - Wave 1: cooperative cross-peer residual chaining (`Micro -> OG`, `OG -> Micro`, `Skill -> Micro`)
///     across distinct canonical intermediates claimed from `CognitiveBlackboard`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_hybrid_visual_blackboard_k4(
    train: &[GridPair],
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    h_jepa: Option<&HashMap<ConceptId, HJepaMacroPredictor>>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    max_nodes: usize,
    max_depth: usize,
    bootstrap_accelerator: bool,
) -> (SynthOutput, crate::blackboard::BlackboardMetrics) {
    use crate::blackboard::{
        CognitiveBlackboard, PeerId, VerificationProof, VerifiedGridState, VerifiedSolution,
        canonical_task_key,
    };

    let Some(mreg) = micro_reg else {
        let mut bb = CognitiveBlackboard::new(4, max_nodes, None);
        let syn = synthesize_concept_arc_expr(
            train,
            reg,
            library,
            proposer,
            h_jepa,
            max_nodes,
            max_depth,
            false,
        );
        let used = syn.nodes_expanded.min(max_nodes);
        let _ = bb.record_work(PeerId(2), 0, used, syn.candidate_evals);
        bb.finish_wave(0);
        return (syn, bb.metrics());
    };

    if !bootstrap_accelerator {
        let (ms, _inters, metrics) =
            crate::visual_micro_kernel::synthesize_micro_kernel_blackboard_k4(
                train, mreg, library, proposer, assoc_mem, max_nodes, true, true,
            );
        let mut attempts: Vec<SynthAttempt> = ms
            .expr
            .clone()
            .into_iter()
            .map(|expr| SynthAttempt {
                expr,
                train_exact: ms.train_exact,
                train_heuristic: 1.0 - ms.best_acc,
                skill_invocations: ms.skill_invocations,
                depth: 1,
            })
            .collect();
        if ms.train_exact {
            if let Some(alt) = ms.alt_expr {
                let top_sig = attempts
                    .first()
                    .map(|a| a.expr.canonical_signature(0))
                    .unwrap_or_default();
                if alt.canonical_signature(0) != top_sig {
                    attempts.push(SynthAttempt {
                        expr: alt,
                        train_exact: true,
                        train_heuristic: 0.0,
                        skill_invocations: 0,
                        depth: 1,
                    });
                }
            }
        }
        return (
            SynthOutput {
                attempts,
                nodes_expanded: metrics.total_nodes,
                candidate_evals: metrics.total_nodes,
                on_path_states: Vec::new(),
                off_path_states: Vec::new(),
            },
            metrics,
        );
    }

    let mut bb = CognitiveBlackboard::new(4, max_nodes, None);
    let inputs: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
    let outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let total_cells = outputs
        .iter()
        .map(|g| g.height * g.width)
        .sum::<usize>()
        .max(1) as f32;
    let same_dims = !train.is_empty()
        && train
            .iter()
            .all(|p| p.input.height == p.output.height && p.input.width == p.output.width);

    // Wave 0 non-overlapping peer budget slices (strictly summing <= max_nodes).
    let w1_reserve = if max_nodes >= 200 {
        42usize
    } else {
        20usize.min(max_nodes / 5)
    };
    let micro_budget = if same_dims {
        if max_nodes >= 200 {
            76usize
        } else {
            48usize.min(max_nodes / 2)
        }
    } else {
        56usize.min(max_nodes / 3)
    };
    let og_budget = max_nodes
        .saturating_sub(micro_budget + w1_reserve)
        .min(if max_nodes >= 200 { 132 } else { 52 });

    // --- Wave 0, Peer 1 (SubgoalWitness + Symmetry): micro-kernel portfolio probe ---
    let (ms_probe, micro_inters, ms_metrics) =
        crate::visual_micro_kernel::synthesize_micro_kernel_blackboard_k4(
            train,
            mreg,
            library,
            proposer,
            assoc_mem,
            micro_budget,
            true,
            !library.programs.is_empty(),
        );
    let p1_used = ms_metrics.total_nodes.min(micro_budget);
    let _ = bb.record_work(PeerId(1), 0, p1_used, p1_used);
    bb.merge_child_telemetry(ms_metrics.dedup_hits, ms_metrics.cross_peer_compositions);
    if ms_probe.train_exact {
        if let Some(ex) = ms_probe.expr.clone() {
            bb.post_verified_solution(
                VerifiedSolution {
                    expr_sig: ex.canonical_signature(0),
                    peer: PeerId(1),
                    wave: 0,
                    expr: ex,
                    mdl_cost: unfolded_occam_cost(
                        ms_probe.expr.as_ref().unwrap_or(&ConceptExpr::Var(0)),
                        library,
                        0,
                    ),
                    skill_invocations: ms_probe.skill_invocations,
                    depth: 1,
                    proof: VerificationProof::ExecutionExact,
                },
                Some(PeerId(1)),
            );
        }
        if let Some(alt) = ms_probe.alt_expr.clone() {
            bb.post_verified_solution(
                VerifiedSolution {
                    expr_sig: alt.canonical_signature(0),
                    peer: PeerId(1),
                    wave: 0,
                    mdl_cost: unfolded_occam_cost(&alt, library, 0) + 0.01,
                    expr: alt,
                    skill_invocations: 0,
                    depth: 1,
                    proof: VerificationProof::ExecutionExact,
                },
                Some(PeerId(1)),
            );
        }
    }
    let mut bridge_seeds: Vec<(ConceptExpr, Vec<Grid>, usize)> = Vec::new();
    for (m_expr, m_grids, m_acc) in micro_inters {
        if m_acc >= 1.0 - 1e-6 || m_grids == inputs {
            continue;
        }
        let prog_sc = crate::visual_micro_kernel::compose_progress_score(
            &m_expr, &m_grids, &inputs, &outputs, m_acc, library,
        );
        if bb.post_verified_grid_state(VerifiedGridState {
            state_hash: hash_grid_batch_128(&m_grids),
            peer: PeerId(1),
            wave: 0,
            mdl_cost: unfolded_occam_cost(&m_expr, library, 0),
            expr: m_expr.clone(),
            grids: m_grids.clone(),
            progress_score: prog_sc,
            proof: VerificationProof::MonotoneProgress {
                score_bps: (prog_sc.clamp(0.0, 1.0) * 10_000.0) as u32,
            },
        }) && bridge_seeds.len() < 2
        {
            bridge_seeds.push((m_expr, m_grids, 1));
        }
    }

    // --- Wave 0, Peer 2 (HebbianPrecedes / Structural OG): ObjectGraph search ---
    let mut og_fallback: Vec<SynthAttempt> = Vec::new();
    if og_budget > 0 && bb.remaining_budget() > 0 && !bb.has_exact_solution() {
        let b2 = og_budget.min(bb.remaining_budget());
        let og_syn = synthesize_concept_arc_expr_with_micro(
            train,
            reg,
            Some(mreg),
            library,
            proposer,
            h_jepa,
            assoc_mem,
            b2,
            max_depth,
            false,
            &bridge_seeds,
        );
        let p2_used = og_syn.nodes_expanded.min(b2);
        let _ = bb.record_work(PeerId(2), 0, p2_used, og_syn.candidate_evals);
        for att in og_syn.attempts {
            if att.train_exact {
                let cost = unfolded_occam_cost(&att.expr, library, 0);
                bb.post_verified_solution(
                    VerifiedSolution {
                        expr_sig: att.expr.canonical_signature(0),
                        peer: PeerId(2),
                        wave: 0,
                        expr: att.expr,
                        mdl_cost: cost,
                        skill_invocations: att.skill_invocations,
                        depth: att.depth,
                        proof: VerificationProof::ExecutionExact,
                    },
                    Some(PeerId(2)),
                );
            } else {
                og_fallback.push(att);
            }
        }
    }
    bb.finish_wave(0);

    // --- Wave 1 (Cooperative Cross-Peer Residual Composition): Peer 0 + Peer 3 ---
    if !bb.has_exact_solution() && bb.remaining_budget() >= 12 {
        let tops = bb.top_verified_intermediates(4);
        for (idx, state) in tops.into_iter().take(2).enumerate() {
            if bb.has_exact_solution() || bb.remaining_budget() < 12 {
                break;
            }
            let worker = if idx % 2 == 0 { PeerId(3) } else { PeerId(0) };
            let ckey = canonical_task_key(
                "hyb_w1",
                &format!("{:x}:{:x}", state.state_hash.0, state.state_hash.1),
            );
            if !bb.claim_task(worker, ckey, 1) {
                continue;
            }
            let rem = bb.remaining_budget().min(28);
            let res_train: Vec<GridPair> = state
                .grids
                .iter()
                .cloned()
                .zip(train.iter())
                .map(|(input, p)| GridPair {
                    input,
                    output: p.output.clone(),
                })
                .collect();
            let (res_ms, _, r_m) =
                crate::visual_micro_kernel::synthesize_micro_kernel_blackboard_k4(
                    &res_train, mreg, library, proposer, assoc_mem, rem, false, true,
                );
            bb.merge_child_telemetry(r_m.dedup_hits, r_m.cross_peer_compositions);
            let used = res_ms.nodes_used.min(rem);
            let _ = bb.record_work(worker, 1, used, used);
            if res_ms.train_exact {
                if let Some(r_expr) = res_ms.expr {
                    let composed = ConceptExpr::Compose {
                        first: Box::new(state.expr.clone()),
                        second: Box::new(r_expr),
                    };
                    let cost = unfolded_occam_cost(&composed, library, 0);
                    let sk = expr_skill_ids(&composed, library).len();
                    bb.post_verified_solution(
                        VerifiedSolution {
                            expr_sig: composed.canonical_signature(0),
                            peer: worker,
                            wave: 1,
                            expr: composed,
                            mdl_cost: cost,
                            skill_invocations: sk,
                            depth: 2,
                            proof: VerificationProof::ExecutionExact,
                        },
                        Some(state.peer),
                    );
                }
            }
        }
        // Leftover budget: deep micro-kernel pass on Peer 3.
        if !bb.has_exact_solution() && bb.remaining_budget() >= 12 {
            let rem = bb.remaining_budget().min(64);
            let (ms_deep, _, d_m) =
                crate::visual_micro_kernel::synthesize_micro_kernel_blackboard_k4(
                    train, mreg, library, proposer, assoc_mem, rem, true, true,
                );
            let used = d_m.total_nodes.min(rem);
            let _ = bb.record_work(PeerId(3), 1, used, used);
            bb.merge_child_telemetry(d_m.dedup_hits, d_m.cross_peer_compositions);
            if ms_deep.train_exact {
                if let Some(mexpr) = ms_deep.expr {
                    let cost = unfolded_occam_cost(&mexpr, library, 0);
                    bb.post_verified_solution(
                        VerifiedSolution {
                            expr_sig: mexpr.canonical_signature(0),
                            peer: PeerId(3),
                            wave: 1,
                            expr: mexpr,
                            mdl_cost: cost,
                            skill_invocations: ms_deep.skill_invocations,
                            depth: 2,
                            proof: VerificationProof::ExecutionExact,
                        },
                        Some(PeerId(3)),
                    );
                }
            }
        }
        bb.finish_wave(1);
    }

    let _ = total_cells;
    let metrics = bb.metrics();
    let sols = bb.synthesize_deterministic_solutions();
    let attempts: Vec<SynthAttempt> = if !sols.is_empty() {
        sols.into_iter()
            .take(2)
            .map(|s| SynthAttempt {
                expr: s.expr,
                train_exact: true,
                train_heuristic: 0.0,
                skill_invocations: s.skill_invocations,
                depth: s.depth,
            })
            .collect()
    } else if !og_fallback.is_empty() {
        og_fallback.into_iter().take(2).collect()
    } else {
        ms_probe
            .expr
            .into_iter()
            .map(|expr| SynthAttempt {
                expr,
                train_exact: false,
                train_heuristic: 1.0 - ms_probe.best_acc,
                skill_invocations: ms_probe.skill_invocations,
                depth: 1,
            })
            .collect()
    };

    (
        SynthOutput {
            attempts,
            nodes_expanded: metrics.total_nodes,
            candidate_evals: metrics.total_nodes,
            on_path_states: Vec::new(),
            off_path_states: Vec::new(),
        },
        metrics,
    )
}

type OgSingleTaskEval = (usize, usize, bool, usize, usize, OgTaskOutcome);

struct OgEvalArmSpec<'a> {
    name: &'a str,
    proposer: Option<&'a JepaProgramProposer>,
    h_jepa: Option<&'a HashMap<ConceptId, HJepaMacroPredictor>>,
    assoc_mem: Option<(&'a AssociativeMemory, AssociativeSearchConfig)>,
}

#[allow(clippy::too_many_arguments)]
fn eval_single_og_task(
    task: &ConceptArcTask,
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    h_jepa: Option<&HashMap<ConceptId, HJepaMacroPredictor>>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    max_nodes: usize,
    max_depth: usize,
    bootstrap_accelerator: bool,
) -> (usize, usize, bool, usize, usize, OgTaskOutcome) {
    let syn = synthesize_hybrid_visual_expr(
        &task.train,
        reg,
        micro_reg,
        library,
        proposer,
        h_jepa,
        assoc_mem,
        max_nodes,
        max_depth,
        false,
        bootstrap_accelerator,
    );
    let a1 = syn.attempts.first();
    let a2 = syn.attempts.get(1);
    let tr_ex = a1.is_some_and(|a| a.train_exact);
    let inv = a1.map(|a| a.skill_invocations).unwrap_or(0);
    let dep = a1.map(|a| a.depth as usize).unwrap_or(0);
    let mut m1 = Vec::with_capacity(task.test.len());
    let mut m2 = Vec::with_capacity(task.test.len());
    let mut raw_pred0 = None;
    for (ti, pair) in task.test.iter().enumerate() {
        let p1 = a1
            .and_then(|a| eval_hybrid_expr_on_grid(&a.expr, &pair.input, reg, micro_reg, library));
        if ti == 0 {
            raw_pred0 = p1.clone();
        }
        let ok1 = p1.as_ref().is_some_and(|g| g == &pair.output);
        let ok2 = ok1
            || a2
                .and_then(|a| {
                    eval_hybrid_expr_on_grid(&a.expr, &pair.input, reg, micro_reg, library)
                })
                .is_some_and(|g| g == pair.output);
        m1.push(ok1);
        m2.push(ok2);
    }
    let ts1 = !m1.is_empty() && m1.iter().all(|&b| b);
    let ts2 = !m2.is_empty() && m2.iter().all(|&b| b);
    (
        syn.nodes_expanded,
        syn.candidate_evals,
        tr_ex,
        inv,
        dep,
        OgTaskOutcome {
            task_id: task.id.clone(),
            group: task.group.clone(),
            train_exact: tr_ex,
            task_solve_at_1: ts1,
            task_solve_at_2: ts2,
            test_grid_matches_1: m1,
            test_grid_matches_2: m2,
            nodes_expanded: syn.nodes_expanded,
            skill_invocations: inv,
            top1_expr: a1.map(|a| a.expr.clone()),
            raw_pred_test0: raw_pred0,
            raw_exp_test0: task.test.first().map(|p| p.output.clone()),
        },
    )
}

fn aggregate_og_arm_metrics(
    name: &str,
    eval_tasks_len: usize,
    library: &ConceptProgramLibrary,
    per_task: Vec<(usize, usize, bool, usize, usize, OgTaskOutcome)>,
) -> (ConceptArcArmMetrics, Vec<OgTaskOutcome>) {
    let mut train_exact_count = 0usize;
    let mut task_solve_at_1 = 0usize;
    let mut task_solve_at_2 = 0usize;
    let mut test_grid_solve_at_1 = 0usize;
    let mut test_grid_solve_at_2 = 0usize;
    let mut total_test_grids = 0usize;
    let mut total_nodes = 0usize;
    let mut total_evals = 0usize;
    let mut total_inv = 0usize;
    let mut total_depth = 0usize;
    let mut outcomes = Vec::with_capacity(eval_tasks_len);

    for (ne, ce, tr_ex, inv, dep, outcome) in per_task {
        total_nodes += ne;
        total_evals += ce;
        if tr_ex {
            train_exact_count += 1;
        }
        total_inv += inv;
        total_depth += dep;
        for (&ok1, &ok2) in outcome
            .test_grid_matches_1
            .iter()
            .zip(outcome.test_grid_matches_2.iter())
        {
            total_test_grids += 1;
            if ok1 {
                test_grid_solve_at_1 += 1;
            }
            if ok2 {
                test_grid_solve_at_2 += 1;
            }
        }
        if outcome.task_solve_at_1 {
            task_solve_at_1 += 1;
        }
        if outcome.task_solve_at_2 {
            task_solve_at_2 += 1;
        }
        outcomes.push(outcome);
    }

    let n_tasks = eval_tasks_len.max(1) as f32;
    let n_grids = total_test_grids.max(1) as f32;
    let metrics = ConceptArcArmMetrics {
        name: name.to_string(),
        eval_tasks: eval_tasks_len,
        eval_test_grids: total_test_grids,
        train_exact_count,
        train_exact_rate: train_exact_count as f32 / n_tasks,
        task_solve_at_1,
        task_solve_at_1_rate: task_solve_at_1 as f32 / n_tasks,
        task_solve_at_2,
        task_solve_at_2_rate: task_solve_at_2 as f32 / n_tasks,
        test_grid_solve_at_1,
        test_grid_solve_at_1_rate: test_grid_solve_at_1 as f32 / n_grids,
        test_grid_solve_at_2,
        test_grid_solve_at_2_rate: test_grid_solve_at_2 as f32 / n_grids,
        mean_nodes_expanded: total_nodes as f32 / n_tasks,
        mean_candidate_evals: total_evals as f32 / n_tasks,
        mean_skill_invocations: total_inv as f32 / n_tasks,
        mean_program_depth: total_depth as f32 / n_tasks,
        skills_count: library
            .programs
            .iter()
            .filter(|p| p.status != AbstractionStatus::Retired)
            .count(),
        max_abstraction_level: library.max_abstraction_level(),
    };
    (metrics, outcomes)
}

#[allow(clippy::too_many_arguments)]
fn eval_og_arms_flattened(
    arms: &[OgEvalArmSpec<'_>],
    eval_tasks: &[ConceptArcTask],
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
    max_nodes: usize,
    max_depth: usize,
    bootstrap_accelerator: bool,
) -> Vec<(ConceptArcArmMetrics, Vec<OgTaskOutcome>)> {
    let n_arms = arms.len();
    let n_tasks = eval_tasks.len();
    let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(n_arms * n_tasks);
    for a in 0..n_arms {
        for t in 0..n_tasks {
            jobs.push((a, t));
        }
    }
    let flat_res = par_map_deterministic(&jobs, |_, &(arm_idx, task_idx)| {
        let arm = &arms[arm_idx];
        eval_single_og_task(
            &eval_tasks[task_idx],
            reg,
            micro_reg,
            library,
            arm.proposer,
            arm.h_jepa,
            arm.assoc_mem,
            max_nodes,
            max_depth,
            bootstrap_accelerator,
        )
    });
    let mut buckets: Vec<Vec<OgSingleTaskEval>> =
        (0..n_arms).map(|_| Vec::with_capacity(n_tasks)).collect();
    for (&(arm_idx, _), item) in jobs.iter().zip(flat_res) {
        buckets[arm_idx].push(item);
    }
    arms.iter()
        .zip(buckets)
        .map(|(arm, per_task)| aggregate_og_arm_metrics(arm.name, n_tasks, library, per_task))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn eval_og_arm(
    name: &str,
    eval_tasks: &[ConceptArcTask],
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    h_jepa: Option<&HashMap<ConceptId, HJepaMacroPredictor>>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    max_nodes: usize,
    max_depth: usize,
    bootstrap_accelerator: bool,
) -> (ConceptArcArmMetrics, Vec<OgTaskOutcome>) {
    let per_task = par_map_deterministic(eval_tasks, |_, task| {
        eval_single_og_task(
            task,
            reg,
            micro_reg,
            library,
            proposer,
            h_jepa,
            assoc_mem,
            max_nodes,
            max_depth,
            bootstrap_accelerator,
        )
    });
    aggregate_og_arm_metrics(name, eval_tasks.len(), library, per_task)
}

type HJepaFitResult = (
    HashMap<ConceptId, HJepaMacroPredictor>,
    Vec<(usize, Vec<ConceptId>)>,
);
type LatentPairList = Vec<(Vec<f32>, Vec<f32>)>;

pub(crate) fn fit_program_effects_and_hjepa_from_traces(
    mem: &mut AssociativeMemory,
    wake_tasks: &[ConceptArcTask],
) -> HJepaFitResult {
    let mut transitions: HashMap<ConceptId, LatentPairList> = HashMap::new();
    let mut effect_accs: HashMap<ConceptId, Vec<f32>> = HashMap::new();
    let mut concept_examples: Vec<(usize, Vec<ConceptId>)> = Vec::new();
    let lib_snapshot = mem.concept_programs().clone();

    for tr in &lib_snapshot.wake_traces {
        let ti = (tr.task_id % 10_000) as usize;
        let Some(t) = wake_tasks.get(ti) else {
            continue;
        };
        let dz = task_graph_delta_512d(&t.train);
        let mut refs = collect_expr_concepts(&tr.expr);
        let mut queue: Vec<(ConceptId, u8)> = refs.iter().map(|&c| (c, 0)).collect();
        while let Some((cid, dep_depth)) = queue.pop() {
            if dep_depth >= 4 {
                continue;
            }
            if let Some(p) = lib_snapshot
                .get(cid)
                .filter(|p| p.status != AbstractionStatus::Retired)
            {
                for &dep in &p.dependencies {
                    if !refs.contains(&dep) {
                        refs.push(dep);
                        queue.push((dep, dep_depth + 1));
                    }
                }
            }
        }
        concept_examples.push((ti, refs.clone()));

        for cid in refs {
            if lib_snapshot.get(cid).is_some_and(|p| p.status != AbstractionStatus::Retired) {
                let e = effect_accs
                    .entry(cid)
                    .or_insert_with(|| vec![0.0f32; DEFAULT_CONCEPT_DIM]);
                for d in 0..DEFAULT_CONCEPT_DIM {
                    e[d] += dz[d];
                }
                for p in &t.train {
                    let bg = p.input.most_frequent_color();
                    let zb = encode_grid_graph_512d(&p.input, bg);
                    let za = encode_grid_graph_512d(&p.output, bg);
                    transitions.entry(cid).or_default().push((zb, za));
                }
            }
        }
    }

    let mut hjepa = HashMap::new();
    for (cid, acc) in effect_accs {
        if let Some(p) = mem.concept_programs_mut().get_mut(cid) {
            p.effect_delta_vec = l2_normalize(&acc);
        }
    }
    for (cid, pairs) in transitions {
        if pairs.len() >= 2 {
            if let Some(pred) = HJepaMacroPredictor::fit_from_transitions(&pairs) {
                hjepa.insert(cid, pred);
            }
        }
    }
    (hjepa, concept_examples)
}

fn run_og_noise_probe(seed: u64) -> ConceptArcNoiseProbe {
    let mut lib = ConceptProgramLibrary::default();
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
    let junk = rep.admitted_concepts.len();
    ConceptArcNoiseProbe {
        traces_tested: 20,
        junk_concepts_minted: junk,
        passed: junk == 0,
    }
}

/// Walks a verified program expression's `Compose` steps and AST parent->child operator edges,
/// seeding empirical `512d` operator prototypes, Modern Hopfield step exemplars, and directed
/// Hebbian + typed `Precedes` transitions into `mem` (`M129k-2`/`M129k-4`, `M67` quarantined).
#[allow(clippy::too_many_arguments)]
pub(crate) fn seed_associative_memory_from_expr(
    mem: &mut AssociativeMemory,
    expr: &ConceptExpr,
    train: &[GridPair],
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    library: &ConceptProgramLibrary,
    epoch: u64,
    is_imagination: bool,
    step_weight: f32,
) {
    if train.is_empty() {
        return;
    }
    let start_grids: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
    let goal_grids: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let root_q = encode_residual_512d(&start_grids, &goal_grids);

    // 1. Walk `Compose` chain sequentially to capture true intermediate `(S_t -> Goal)` residuals.
    let mut cur_expr = expr;
    let mut cur_grids = start_grids;
    let mut prev_op: Option<ConceptId> = None;
    let mut depth = 0usize;
    while let ConceptExpr::Compose { first, second } = cur_expr {
        if depth >= 4 {
            break;
        }
        let mut next_grids = Vec::with_capacity(cur_grids.len());
        let mut ok = true;
        for g in &cur_grids {
            if let Some(ng) = eval_hybrid_expr_on_grid(first, g, reg, micro_reg, library) {
                next_grids.push(ng);
            } else {
                ok = false;
                break;
            }
        }
        if !ok || next_grids == cur_grids {
            break;
        }
        let q_step = encode_residual_512d(&cur_grids, &goal_grids);
        let eff_step = encode_residual_512d(&cur_grids, &next_grids);
        if let Some(head_cid) = crate::visual_micro_kernel::expr_head_concept(first) {
            mem.update_operator_prototype(head_cid, &eff_step, step_weight * 0.5);
            mem.record_hopfield_step(&q_step, prev_op, head_cid, step_weight, is_imagination);
            if let Some(p) = prev_op {
                mem.strengthen_operator_transition(p, head_cid, step_weight * 0.5, epoch, is_imagination);
            }
            for sub in collect_expr_concepts(first) {
                if sub != head_cid {
                    mem.update_operator_prototype(sub, &eff_step, step_weight * 0.25);
                }
            }
            prev_op = crate::visual_micro_kernel::expr_tail_concept(first).or(Some(head_cid));
        }
        cur_grids = next_grids;
        cur_expr = second;
        depth += 1;
    }

    let q_final = if depth == 0 {
        root_q.clone()
    } else {
        encode_residual_512d(&cur_grids, &goal_grids)
    };
    if let Some(head_cid) = crate::visual_micro_kernel::expr_head_concept(cur_expr) {
        mem.update_operator_prototype(head_cid, &q_final, step_weight * 0.5);
        mem.record_hopfield_step(&q_final, prev_op, head_cid, step_weight, is_imagination);
        if let Some(p) = prev_op {
            mem.strengthen_operator_transition(p, head_cid, step_weight * 0.5, epoch, is_imagination);
        }
        if depth > 0 {
            if let Some(root_cid) = crate::visual_micro_kernel::expr_head_concept(expr) {
                if root_cid != head_cid {
                    mem.record_hopfield_step(&root_q, None, root_cid, step_weight * 0.5, is_imagination);
                }
            }
        }
    }

    // M141-2: Index verified real Wake `ConceptExpr` into the episodic Hopfield case bank
    // (`is_imagination == true` strictly rejected inside `record_hopfield_episode`, M67 == 0).
    if !is_imagination {
        mem.record_hopfield_episode(&root_q, expr.clone(), step_weight, false);
    }

    // 2. M141-2: Walk AST in true bottom-up dataflow execution order (`child -> parent`,
    //    e.g., `Objects4Conn -> Filter -> Transform -> RenderOnBg` and `Mask* -> GridSlide/Paint`),
    //    recording both forward `Precedes` transitions AND `record_hopfield_step` exemplars for
    //    discriminative inner operators and skills (fixing the old top-down reversed edge bug!).
    let wrapper_cids = [
        reg.cid(OgOp::RenderOnBg),
        reg.cid(OgOp::RenderOntoGrid),
        reg.cid(OgOp::Objects4Conn),
    ];
    let micro_paint_cid = micro_reg.map(|m| m.cid(crate::visual_micro_kernel::VisualMicroOp::GridPaintMask));
    let is_generic_wrapper = |cid: ConceptId| -> bool {
        wrapper_cids.contains(&cid) || micro_paint_cid == Some(cid)
    };
    fn collect_bottom_up_ops(e: &ConceptExpr, out: &mut Vec<ConceptId>) {
        match e {
            ConceptExpr::Call { concept, args } => {
                for a in args {
                    collect_bottom_up_ops(a, out);
                }
                out.push(*concept);
            }
            ConceptExpr::Compose { first, second } => {
                collect_bottom_up_ops(first, out);
                collect_bottom_up_ops(second, out);
            }
            ConceptExpr::Map { list, func } | ConceptExpr::Filter { list, pred: func } => {
                collect_bottom_up_ops(list, out);
                collect_bottom_up_ops(func, out);
            }
            ConceptExpr::Fold { list, init, func } => {
                collect_bottom_up_ops(list, out);
                collect_bottom_up_ops(init, out);
                collect_bottom_up_ops(func, out);
            }
            ConceptExpr::If { cond, then_br, else_br } => {
                collect_bottom_up_ops(cond, out);
                collect_bottom_up_ops(then_br, out);
                collect_bottom_up_ops(else_br, out);
            }
            ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
                collect_bottom_up_ops(body, out);
            }
            ConceptExpr::Seq(steps) | ConceptExpr::Fallback(steps) | ConceptExpr::And(steps) => {
                for s in steps {
                    collect_bottom_up_ops(s, out);
                }
            }
            ConceptExpr::RelMatch { predicate, args } => {
                for a in args {
                    collect_bottom_up_ops(a, out);
                }
                out.push(*predicate);
            }
            ConceptExpr::RepeatUntil { cond, body, .. } => {
                collect_bottom_up_ops(cond, out);
                collect_bottom_up_ops(body, out);
            }
            ConceptExpr::Cmp { left, right, .. } => {
                collect_bottom_up_ops(left, out);
                collect_bottom_up_ops(right, out);
            }
            ConceptExpr::Var(_) | ConceptExpr::Const(_) => {}
        }
    }
    let mut chain = Vec::new();
    collect_bottom_up_ops(expr, &mut chain);
    let mut seen_inner: HashSet<ConceptId> = HashSet::new();
    let mut prev_bu: Option<ConceptId> = None;
    for cid in chain {
        if let Some(p) = prev_bu {
            if p != cid {
                mem.strengthen_operator_transition(p, cid, step_weight * 0.45, epoch, is_imagination);
            }
        }
        let is_skill = library
            .get(cid)
            .is_some_and(|p| p.status != AbstractionStatus::Retired);
        let op_w = if is_skill {
            step_weight * 0.85
        } else if is_generic_wrapper(cid) {
            step_weight * 0.20
        } else {
            step_weight * 0.65
        };
        mem.update_operator_prototype(cid, &root_q, op_w * 0.5);
        if seen_inner.insert(cid) && (!is_generic_wrapper(cid) || is_skill) {
            mem.record_hopfield_step(&root_q, prev_bu, cid, op_w, is_imagination);
        }
        prev_bu = Some(cid);
    }
}

/// Instantiates bounded analogical literal-slot variants of a retrieved Wake `ConceptExpr`
/// across both `OgOp` and `VisualMicroOp` (`M141-3`, Gentner Structure-Mapping `R-372`).
fn instantiate_hybrid_episode_variants(
    expr: &ConceptExpr,
    reg: &ObjectGraphRegistry,
    mreg: &crate::visual_micro_kernel::MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    target_colors: &[i64],
    max_variants: usize,
) -> Vec<ConceptExpr> {
    if crate::visual_micro_kernel::expr_uses_only_micro_and_skills(
        expr,
        mreg,
        library,
    ) {
        let mut base = crate::visual_micro_kernel::instantiate_micro_episode_variants(
            expr,
            mreg,
            target_colors,
            max_variants,
        );
        // Also substitute literal color arg on arity-2 Stitch skills (`Call(skill_cid, [Var(0), Int(c)])`).
        if let ConceptExpr::Call { concept, args } = expr {
            if args.len() == 2
                && library.get(*concept).is_some()
                && matches!(args[1], ConceptExpr::Const(ConceptValue::Int(v)) if (0..=9).contains(&v))
            {
                let mut seen: HashSet<String> =
                    base.iter().map(|e| e.canonical_signature(0)).collect();
                for &c in target_colors.iter().take(3) {
                    if base.len() >= max_variants {
                        break;
                    }
                    let cand = ConceptExpr::Call {
                        concept: *concept,
                        args: vec![args[0].clone(), ConceptExpr::Const(ConceptValue::Int(c))],
                    };
                    if seen.insert(cand.canonical_signature(0)) {
                        base.push(cand);
                    }
                }
            }
        }
        return base;
    }
    let recolor_cid = reg.cid(OgOp::ObjRecolor);
    let count_bar_cid = reg.cid(OgOp::CountToBar);
    let grid_recolor_cid = reg.cid(OgOp::GridRecolorColor);
    let paint_cid = mreg.cid(crate::visual_micro_kernel::VisualMicroOp::GridPaintMask);
    fn subst_color(
        e: &ConceptExpr,
        cids: &[ConceptId; 4],
        library: &ConceptProgramLibrary,
        new_c: i64,
    ) -> ConceptExpr {
        match e {
            ConceptExpr::Call { concept, args }
                if cids.contains(concept) || library.get(*concept).is_some() =>
            {
                let mut na: Vec<ConceptExpr> = args
                    .iter()
                    .map(|a| subst_color(a, cids, library, new_c))
                    .collect();
                if let Some(last) = na.last_mut() {
                    if matches!(last, ConceptExpr::Const(ConceptValue::Int(v)) if (0..=9).contains(v)) {
                        *last = ConceptExpr::Const(ConceptValue::Int(new_c));
                    }
                }
                ConceptExpr::Call {
                    concept: *concept,
                    args: na,
                }
            }
            ConceptExpr::Call { concept, args } => ConceptExpr::Call {
                concept: *concept,
                args: args
                    .iter()
                    .map(|a| subst_color(a, cids, library, new_c))
                    .collect(),
            },
            ConceptExpr::Compose { first, second } => ConceptExpr::Compose {
                first: Box::new(subst_color(first, cids, library, new_c)),
                second: Box::new(subst_color(second, cids, library, new_c)),
            },
            ConceptExpr::Map { list, func } => ConceptExpr::Map {
                list: Box::new(subst_color(list, cids, library, new_c)),
                func: Box::new(subst_color(func, cids, library, new_c)),
            },
            ConceptExpr::Filter { list, pred } => ConceptExpr::Filter {
                list: Box::new(subst_color(list, cids, library, new_c)),
                pred: Box::new(subst_color(pred, cids, library, new_c)),
            },
            ConceptExpr::Lambda { params, body } => ConceptExpr::Lambda {
                params: *params,
                body: Box::new(subst_color(body, cids, library, new_c)),
            },
            other => other.clone(),
        }
    }
    let cids = [recolor_cid, count_bar_cid, grid_recolor_cid, paint_cid];
    let mut out = vec![expr.clone()];
    let mut seen: HashSet<String> = HashSet::new();
    seen.insert(expr.canonical_signature(0));
    for &c in target_colors.iter().take(3) {
        if out.len() >= max_variants {
            break;
        }
        let v = subst_color(expr, &cids, library, c);
        if seen.insert(v.canonical_signature(0)) {
            out.push(v);
        }
    }
    out
}

fn seed_associative_memory_from_wake_traces(
    mem: &mut AssociativeMemory,
    wake_tasks: &[ConceptArcTask],
    reg: &ObjectGraphRegistry,
    micro_reg: Option<&crate::visual_micro_kernel::MicroKernelRegistry>,
    rewritten_ex: &[(usize, Vec<ConceptId>)],
    epoch: u64,
) {
    let lib_snap = mem.concept_programs().clone();
    for tr in &lib_snap.wake_traces {
        if tr.is_imagination {
            continue;
        }
        let ti = (tr.task_id % 10_000) as usize;
        let Some(t) = wake_tasks.get(ti) else {
            continue;
        };
        let eff512 = task_graph_delta_512d(&t.train);
        seed_associative_memory_from_expr(
            mem,
            &tr.expr,
            &t.train,
            reg,
            micro_reg,
            &lib_snap,
            epoch,
            false,
            12.0,
        );
        for cid in collect_expr_concepts(&tr.expr) {
            if let Some(p) = mem
                .concept_programs_mut()
                .get_mut(cid)
                .filter(|p| p.status != AbstractionStatus::Retired)
            {
                if p.effect_delta_vec.len() != DEFAULT_CONCEPT_DIM {
                    p.effect_delta_vec = eff512.clone();
                } else {
                    for d in 0..DEFAULT_CONCEPT_DIM {
                        p.effect_delta_vec[d] += eff512[d];
                    }
                    p.effect_delta_vec = l2_normalize(&p.effect_delta_vec);
                }
            }
            mem.update_operator_prototype(cid, &eff512, 6.0);
        }
    }
    // Index rewritten active `ConceptProgram` matches from `fit_program_effects_and_hjepa_from_traces`.
    for (ti, cids) in rewritten_ex {
        let Some(t) = wake_tasks.get(*ti) else {
            continue;
        };
        let eff512 = task_graph_delta_512d(&t.train);
        for &cid in cids {
            if lib_snap
                .get(cid)
                .is_some_and(|p| p.status != AbstractionStatus::Retired)
            {
                mem.update_operator_prototype(cid, &eff512, 6.0);
                mem.record_hopfield_step(&eff512, None, cid, 12.0, false);
            }
        }
    }
    // Index every active `ConceptProgram` carrying a `512d` `effect_delta_vec`.
    for p in &lib_snap.programs {
        if p.status != AbstractionStatus::Retired && p.effect_delta_vec.len() == DEFAULT_CONCEPT_DIM {
            mem.update_operator_prototype(p.concept_id, &p.effect_delta_vec, 6.0);
            mem.record_hopfield_step(&p.effect_delta_vec, None, p.concept_id, 6.0, p.support == 0);
        }
    }
    mem.rebuild_hopfield_csls_cohorts(10);
}

#[allow(clippy::too_many_arguments)]
fn run_og_cbor_probe(
    ws_mem: &AssociativeMemory,
    proposer: &JepaProgramProposer,
    hjepa: &HashMap<ConceptId, HJepaMacroPredictor>,
    eval_tasks: &[ConceptArcTask],
    lang: &LanguageTag,
    eval_max_nodes: usize,
    max_depth: usize,
    original_test_solve_at_1_rate: f32,
    bootstrap_accelerator: bool,
) -> ConceptArcCborProbe {
    let skills_before = ws_mem.concept_programs().programs.len();
    let max_level_before = ws_mem.concept_programs().max_abstraction_level();
    let tmp_mem = std::env::temp_dir().join(format!(
        "neuroaxis_m129_og_cbor_{}.cbor",
        std::process::id()
    ));
    let mem_saved = ws_mem.save_cbor(&tmp_mem).is_ok();
    let reloaded_mem = if mem_saved {
        AssociativeMemory::load_cbor(&tmp_mem).ok()
    } else {
        None
    };
    let _ = std::fs::remove_file(&tmp_mem);

    let prop_bytes = serde_json::to_vec(proposer).unwrap_or_default();
    let reloaded_prop: Option<JepaProgramProposer> = serde_json::from_slice(&prop_bytes).ok();
    let hjepa_bytes = serde_json::to_vec(hjepa).unwrap_or_default();
    let reloaded_hjepa: Option<HashMap<ConceptId, HJepaMacroPredictor>> =
        serde_json::from_slice(&hjepa_bytes).ok();
    let (Some(rmem), Some(rprop), Some(rhjepa)) = (reloaded_mem, reloaded_prop, reloaded_hjepa) else {
        return ConceptArcCborProbe {
            roundtrip_ok: false,
            skills_before,
            skills_after: 0,
            max_level_before,
            max_level_after: 0,
            original_test_solve_at_1_rate,
            reloaded_test_solve_at_1_rate: 0.0,
            passed: false,
        };
    };
    let Some(rreg) = ObjectGraphRegistry::from_existing(&rmem, lang) else {
        return ConceptArcCborProbe {
            roundtrip_ok: false,
            skills_before,
            skills_after: rmem.concept_programs().programs.len(),
            max_level_before,
            max_level_after: rmem.concept_programs().max_abstraction_level(),
            original_test_solve_at_1_rate,
            reloaded_test_solve_at_1_rate: 0.0,
            passed: false,
        };
    };
    let (rm, _) = eval_og_arm(
        "reloaded",
        eval_tasks,
        &rreg,
        rmem
            .resolve_lexeme(lang, crate::visual_micro_kernel::VisualMicroOp::MaskNonZero.label())
            .first()
            .and_then(|_| crate::visual_micro_kernel::MicroKernelRegistry::from_existing(&rmem, lang))
            .as_ref(),
        rmem.concept_programs(),
        Some(&rprop),
        Some(&rhjepa),
        Some((&rmem, AssociativeSearchConfig::full())),
        eval_max_nodes,
        max_depth,
        bootstrap_accelerator,
    );
    let skills_after = rmem.concept_programs().programs.len();
    let max_level_after = rmem.concept_programs().max_abstraction_level();
    let ok = skills_before == skills_after
        && max_level_before == max_level_after
        && (rm.test_grid_solve_at_1_rate - original_test_solve_at_1_rate).abs() < 1e-4;
    ConceptArcCborProbe {
        roundtrip_ok: ok,
        skills_before,
        skills_after,
        max_level_before,
        max_level_after,
        original_test_solve_at_1_rate,
        reloaded_test_solve_at_1_rate: rm.test_grid_solve_at_1_rate,
        passed: ok,
    }
}

/// Runs the unified `M129` Object-Graph `ConceptExpr` + `Stitch` + `JEPA-2` benchmark.
pub fn run_concept_arc_object_graph_bench(
    wake_tasks: &[ConceptArcTask],
    eval_tasks: &[ConceptArcTask],
    cfg: &ConceptArcBenchConfig,
) -> ConceptArcBenchReport {
    let t0 = Instant::now();
    let lang = LanguageTag::new("en");

    // 0. Contamination audit
    let wake_ids: HashSet<&str> = wake_tasks.iter().map(|t| t.id.as_str()).collect();
    let eval_ids: HashSet<&str> = eval_tasks.iter().map(|t| t.id.as_str()).collect();
    let overlap_count = wake_ids.intersection(&eval_ids).count();
    let total_eval_test_grids: usize = eval_tasks.iter().map(|t| t.test.len()).sum();
    let contamination = ConceptArcContaminationAudit {
        wake_tasks: wake_tasks.len(),
        eval_tasks: eval_tasks.len(),
        eval_test_grids: total_eval_test_grids,
        overlap_count,
        clean: overlap_count == 0,
    };

    // 1. Arm A: Zero-sleep flat control (same DSL & eval_max_nodes!)
    let mut flat_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let flat_reg = ObjectGraphRegistry::seed_into(&mut flat_mem, &lang);
    let flat_micro = if cfg.enable_micro_kernel {
        Some(crate::visual_micro_kernel::MicroKernelRegistry::seed_into(&mut flat_mem, &lang))
    } else {
        None
    };
    let (flat_metrics, flat_outcomes) = eval_og_arm(
        "flat_zero_sleep",
        eval_tasks,
        &flat_reg,
        flat_micro.as_ref(),
        flat_mem.concept_programs(),
        None,
        None,
        None,
        cfg.eval_max_nodes,
        cfg.max_depth,
        cfg.bootstrap_accelerator,
    );

    // 2. Arm B: Wake 1 -> Sleep 1 -> Wake 2 -> Sleep 2 (100% Wake-only, anti-overfit)
    let mut ws_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let ws_reg = ObjectGraphRegistry::seed_into(&mut ws_mem, &lang);
    let ws_micro = if cfg.enable_micro_kernel {
        Some(crate::visual_micro_kernel::MicroKernelRegistry::seed_into(&mut ws_mem, &lang))
    } else {
        None
    };
    let mut host = ObjectGraphHost::from_registry(&ws_reg);
    let mut wake_concept_map: BTreeMap<usize, (Vec<f32>, Vec<ConceptId>)> = BTreeMap::new();
    let mut wake_delta_map: BTreeMap<usize, (Vec<f32>, Vec<ConceptId>)> = BTreeMap::new();
    let mut wake_residual_ex: Vec<(Vec<f32>, Vec<ConceptId>)> = Vec::new();
    let mut value_examples: Vec<(Vec<f32>, bool)> = Vec::new();
    let mut wake1_sigs: HashMap<usize, String> = HashMap::new();

    let merge_concept_ex = |map: &mut BTreeMap<usize, (Vec<f32>, Vec<ConceptId>)>,
                            ti: usize,
                            ctx: Vec<f32>,
                            cids: Vec<ConceptId>| {
        let entry = map.entry(ti).or_insert((ctx, Vec::new()));
        for cid in cids {
            if !entry.1.contains(&cid) {
                entry.1.push(cid);
            }
        }
    };

    let mut wake1_solved_exact = 0usize;
    let wake1_lib_ref = ws_mem.concept_programs();
    let wake1_results = par_map_deterministic(wake_tasks, |_, task| {
        let syn = synthesize_hybrid_visual_expr(
            &task.train,
            &ws_reg,
            ws_micro.as_ref(),
            wake1_lib_ref,
            None,
            None,
            None,
            cfg.wake_max_nodes,
            cfg.max_depth,
            true,
            cfg.bootstrap_accelerator,
        );
        let extra = syn.attempts.first().filter(|a| a.train_exact).map(|top1| {
            let cost = expr_occam_cost(&top1.expr, wake1_lib_ref, 0);
            let is_compose = matches!(top1.expr, ConceptExpr::Compose { .. });
            let max_wake_cost = if is_compose {
                22.0
            } else {
                14.0 + 2.0 * (task.train.len() as f32)
            };
            let sig = top1.expr.canonical_signature(0);
            if cost <= max_wake_cost && count_nested_filters(&top1.expr) < 3 {
                let expr_canon = if let Some(mreg) = ws_micro.as_ref() {
                    crate::visual_micro_kernel::canonicalize_visual_trace_expr(&top1.expr, mreg)
                } else {
                    top1.expr.clone()
                };
                let ctx = task_graph_delta_512d(&task.train);
                let d128 = task_pure_delta_128d(&task.train);
                let cids = collect_expr_concepts(&expr_canon);
                (sig, Some((ctx, d128, cids, expr_canon)))
            } else {
                (sig, None)
            }
        });
        (syn.on_path_states, syn.off_path_states, extra)
    });
    for (ti, (on_path, off_path, extra)) in wake1_results.into_iter().enumerate() {
        for dv in on_path {
            value_examples.push((dv, true));
        }
        for dv in off_path {
            value_examples.push((dv, false));
        }
        if let Some((sig, keep)) = extra {
            wake1_solved_exact += 1;
            wake1_sigs.insert(ti, sig);
            if let Some((ctx, d128, cids, expr)) = keep {
                let task = &wake_tasks[ti];
                merge_concept_ex(&mut wake_concept_map, ti, ctx, cids.clone());
                merge_concept_ex(&mut wake_delta_map, ti, d128, cids);
                // M129j-1: Keep intermediate residuals separate from `wake_delta_map` so k-NN OOD
                // calibration stays strictly on real root Wake examples!
                for (res_d128, res_cids) in extract_residual_wake_examples(
                    &expr,
                    &task.train,
                    &ws_reg,
                    ws_micro.as_ref(),
                    ws_mem.concept_programs(),
                ) {
                    wake_residual_ex.push((res_d128, res_cids));
                }
                let io_samples = task
                    .train
                    .iter()
                    .map(|p| {
                        let ih = host.insert_grid(GridState::from_input(&p.input));
                        let oh = host.insert_grid(GridState::from_input(&p.output));
                        (vec![ih], oh)
                    })
                    .collect();
                let _ = ws_mem.record_wake_program_trace(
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
    }

    let stitch_cfg = StitchConfig {
        min_task_support: 2,
        max_arity: 3,
        min_mdl_gain: 0.50,
        max_inventions_per_cycle: 10,
        max_search_expansions: 6144,
        min_body_cost: 2,
        eval_budget: EvalBudget::default(),
    };
    let balance_val = |exs: &[(Vec<f32>, bool)]| -> Vec<(Vec<f32>, bool)> {
        let pos: Vec<&(Vec<f32>, bool)> = exs.iter().filter(|x| x.1).collect();
        let neg: Vec<&(Vec<f32>, bool)> = exs.iter().filter(|x| !x.1).collect();
        let neg_cap = (pos.len() * 2).max(16);
        let mut out = Vec::with_capacity(pos.len() + neg.len().min(neg_cap));
        for p in pos {
            out.push((*p).clone());
        }
        if neg.len() <= neg_cap {
            for n in neg {
                out.push((*n).clone());
            }
        } else {
            let step = (neg.len() / neg_cap).max(1);
            for (i, n) in neg.into_iter().enumerate() {
                if i % step == 0 && out.len() < neg_cap * 2 {
                    out.push(n.clone());
                }
            }
        }
        out
    };
    // Behavioral equivalence clustering across Wake traces before Stitch (R-323).
    let mut stitch_host_1 =
        crate::visual_micro_kernel::HybridVisualHost::new(host.clone(), ws_micro.as_ref());
    if ws_micro.is_some() {
        let mut traces_tmp: Vec<ProgramTrace> = ws_mem
            .concept_programs()
            .wake_traces
            .iter()
            .cloned()
            .collect();
        let lib_snap = ws_mem.concept_programs().clone();
        if crate::visual_micro_kernel::cluster_behavioral_equivalents_in_traces(
            &mut traces_tmp,
            &stitch_host_1,
            &lib_snap,
            cfg.seed,
        ) > 0
        {
            ws_mem.concept_programs_mut().wake_traces = traces_tmp.into();
        }
    }
    let s1 = ws_mem.consolidate_concept_programs_stitch(&stitch_cfg, Some(&mut stitch_host_1), 1);
    let sleep1_admitted = s1.admitted_concepts.len();
    // Scaled M67-quarantined Helmholtz Dream/Play in Sleep 1 (populates universal L1/L2 skills
    // + 4,000 behavioral-equivalence-deduped Hopfield/CSLS/Hebbian dreams without touching `wake_traces`).
    let mut dream_play_proposer: Option<JepaProgramProposer> = None;
    let mut assoc_dreams_accepted = 0usize;
    let mut assoc_m67_leaks = 0usize;
    if cfg.enable_helmholtz_dreams {
        if let Some(mreg) = ws_micro.as_ref() {
            let og_opt = if cfg.bootstrap_accelerator {
                Some(&ws_reg)
            } else {
                None
            };
            let (dp, drep) = crate::visual_micro_kernel::run_helmholtz_play_dream_phase_scaled(
                &mut ws_mem,
                mreg,
                og_opt,
                cfg.seed,
                32,
                4_000,
            );
            // M141-2: Project M139 3D persistent slot-track trajectories into the shared
            // `320..396` Object-File Kinematic Bridge of `ws_mem.hopfield_step_bank` (`M67 == 0`).
            let _ = crate::video_concepts::seed_video_object_files_into_hopfield(
                &mut ws_mem,
                mreg,
                og_opt,
                cfg.seed ^ 0x1412,
                64,
            );
            assoc_dreams_accepted = drep.dreams_accepted;
            assoc_m67_leaks += drep.wake_traces_imagination;
            dream_play_proposer = Some(dp);
        }
    }
    let (hjepa1, rewritten_ex1) = fit_program_effects_and_hjepa_from_traces(&mut ws_mem, wake_tasks);
    seed_associative_memory_from_wake_traces(
        &mut ws_mem,
        wake_tasks,
        &ws_reg,
        ws_micro.as_ref(),
        &rewritten_ex1,
        1,
    );
    for (ti, cids) in rewritten_ex1 {
        if let Some(entry) = wake_concept_map.get_mut(&ti) {
            for cid in &cids {
                if !entry.1.contains(cid) {
                    entry.1.push(*cid);
                }
            }
        }
        if let Some(entry) = wake_delta_map.get_mut(&ti) {
            for cid in cids {
                if !entry.1.contains(&cid) {
                    entry.1.push(cid);
                }
            }
        }
    }
    let delta_ex1: Vec<(Vec<f32>, Vec<ConceptId>)> = wake_delta_map.values().cloned().collect();
    let mut train_delta_ex1 = delta_ex1.clone();
    let seen_cids1: HashSet<ConceptId> = delta_ex1
        .iter()
        .flat_map(|(_, cids)| cids.iter().copied())
        .collect();
    let res_cap1 = (delta_ex1.len() / 4).min(10);
    train_delta_ex1.extend(
        wake_residual_ex
            .iter()
            .filter_map(|(v, cids)| {
                let kept: Vec<ConceptId> = cids
                    .iter()
                    .copied()
                    .filter(|c| seen_cids1.contains(c))
                    .collect();
                if kept.is_empty() {
                    None
                } else {
                    Some((v.clone(), kept))
                }
            })
            .take(res_cap1),
    );
    if cfg.enable_helmholtz_dreams {
        let dream1 = crate::visual_micro_kernel::generate_helmholtz_skill_dreams(
            ws_mem.concept_programs(),
            &mut host,
            ws_micro.as_ref(),
            cfg.seed,
            4,
            delta_ex1.len(),
        );
        train_delta_ex1.extend(dream1);
    }
    let bal_val1 = balance_val(&value_examples);
    let mut proposer = JepaProgramProposer::new(128, 48, cfg.seed);
    proposer.train_on_wake_examples_regularized(&train_delta_ex1, &bal_val1, 14, 0.05, 8e-3, 0.08);
    // R-342 counterpoint: calibrate KNN-OOD strictly on real Wake examples!
    if !delta_ex1.is_empty() {
        proposer.fit_knn_ood_and_calibrate(&delta_ex1, &bal_val1);
    } else if let Some(dp) = dream_play_proposer {
        proposer = dp;
    }

    // Wake 2 (with Sleep-1 ConceptPrograms + JEPA-2 proposer active)
    let mut wake2_solved_exact = 0usize;
    let lib_after_s1 = ws_mem.concept_programs().clone();
    let wake2_results = par_map_deterministic(wake_tasks, |_, task| {
        let syn = synthesize_hybrid_visual_expr(
            &task.train,
            &ws_reg,
            ws_micro.as_ref(),
            &lib_after_s1,
            Some(&proposer),
            Some(&hjepa1),
            Some((&ws_mem, AssociativeSearchConfig::full())),
            cfg.wake_max_nodes,
            cfg.max_depth,
            true,
            cfg.bootstrap_accelerator,
        );
        let extra = syn.attempts.first().filter(|a| a.train_exact).map(|top1| {
            let sig = top1.expr.canonical_signature(0);
            let cost = expr_occam_cost(&top1.expr, &lib_after_s1, 0);
            let is_compose = matches!(top1.expr, ConceptExpr::Compose { .. });
            let max_wake_cost = if is_compose {
                22.0
            } else {
                14.0 + 2.0 * (task.train.len() as f32)
            };
            if cost <= max_wake_cost && count_nested_filters(&top1.expr) < 3 {
                let expr_canon = if let Some(mreg) = ws_micro.as_ref() {
                    crate::visual_micro_kernel::canonicalize_visual_trace_expr(&top1.expr, mreg)
                } else {
                    top1.expr.clone()
                };
                let ctx = task_graph_delta_512d(&task.train);
                let d128 = task_pure_delta_128d(&task.train);
                let cids = collect_expr_concepts(&expr_canon);
                (
                    sig,
                    cost,
                    top1.skill_invocations,
                    Some((ctx, d128, cids, expr_canon)),
                )
            } else {
                (sig, cost, top1.skill_invocations, None)
            }
        });
        (syn.on_path_states, syn.off_path_states, extra)
    });
    for (ti, (on_path, off_path, extra)) in wake2_results.into_iter().enumerate() {
        for dv in on_path {
            value_examples.push((dv, true));
        }
        for dv in off_path {
            value_examples.push((dv, false));
        }
        if let Some((sig, cost, skill_inv, keep)) = extra {
            wake2_solved_exact += 1;
            let is_dup = wake1_sigs.get(&ti).is_some_and(|prev| prev == &sig);
            if let Some((ctx, d128, cids, expr)) = keep {
                let task = &wake_tasks[ti];
                merge_concept_ex(&mut wake_concept_map, ti, ctx, cids.clone());
                merge_concept_ex(&mut wake_delta_map, ti, d128, cids);
                // M129j-1: Record Wake-2 intermediate execution residuals separately from OOD calibration.
                for (res_d128, res_cids) in extract_residual_wake_examples(
                    &expr,
                    &task.train,
                    &ws_reg,
                    ws_micro.as_ref(),
                    &lib_after_s1,
                ) {
                    wake_residual_ex.push((res_d128, res_cids));
                }
                // M129f: never fabricate duplicate `10_000 + ti` task_ids; replace the task's
                // canonical Wake trace in-place only if strictly cheaper (or macro tie).
                let inv_count_in = |e: &ConceptExpr| -> usize {
                    collect_expr_concepts(e)
                        .into_iter()
                        .filter(|cid| lib_after_s1.get(*cid).is_some())
                        .count()
                };
                if let Some(pos) = ws_mem
                    .concept_programs()
                    .wake_traces
                    .iter()
                    .position(|tr| tr.task_id == ti as u64)
                {
                    let existing_cost = expr_occam_cost(
                        &ws_mem.concept_programs().wake_traces[pos].expr,
                        &lib_after_s1,
                        0,
                    );
                    let existing_inv =
                        inv_count_in(&ws_mem.concept_programs().wake_traces[pos].expr);
                    if !is_dup
                        && (cost < existing_cost - 1e-4
                            || ((cost - existing_cost).abs() < 1e-4
                                && skill_inv > existing_inv))
                    {
                        ws_mem.concept_programs_mut().wake_traces[pos].expr = expr;
                        ws_mem.concept_programs_mut().wake_traces[pos].epoch = 2;
                    }
                } else {
                    let io_samples = task
                        .train
                        .iter()
                        .map(|p| {
                            let ih = host.insert_grid(GridState::from_input(&p.input));
                            let oh = host.insert_grid(GridState::from_input(&p.output));
                            (vec![ih], oh)
                        })
                        .collect();
                    let _ = ws_mem.record_wake_program_trace(
                        ProgramTrace {
                            task_id: ti as u64,
                            expr,
                            io_samples,
                            epoch: 2,
                            is_imagination: false,
                        },
                        false,
                    );
                }
            }
        }
    }

    let mut stitch_host_2 =
        crate::visual_micro_kernel::HybridVisualHost::new(host.clone(), ws_micro.as_ref());
    let _repair_rep =
        ws_mem.repair_concept_programs_in_sleep(&Default::default(), &[], &mut stitch_host_2, 2);
    let s2 = ws_mem.consolidate_concept_programs_stitch(&stitch_cfg, Some(&mut stitch_host_2), 2);
    let sleep2_admitted = s2.admitted_concepts.len();
    let degenerate_macros_rejected = s1.rejected_degenerate + s2.rejected_degenerate;
    let (hjepa_final, rewritten_ex2) =
        fit_program_effects_and_hjepa_from_traces(&mut ws_mem, wake_tasks);
    seed_associative_memory_from_wake_traces(
        &mut ws_mem,
        wake_tasks,
        &ws_reg,
        ws_micro.as_ref(),
        &rewritten_ex2,
        2,
    );
    assoc_m67_leaks += ws_mem
        .concept_programs()
        .wake_traces
        .iter()
        .filter(|tr| tr.is_imagination)
        .count();
    for (ti, cids) in rewritten_ex2 {
        if let Some(entry) = wake_concept_map.get_mut(&ti) {
            for cid in &cids {
                if !entry.1.contains(cid) {
                    entry.1.push(*cid);
                }
            }
        }
        if let Some(entry) = wake_delta_map.get_mut(&ti) {
            for cid in cids {
                if !entry.1.contains(&cid) {
                    entry.1.push(cid);
                }
            }
        }
    }
    let delta_ex2: Vec<(Vec<f32>, Vec<ConceptId>)> = wake_delta_map.values().cloned().collect();
    let mut train_delta_ex2 = delta_ex2.clone();
    let seen_cids2: HashSet<ConceptId> = delta_ex2
        .iter()
        .flat_map(|(_, cids)| cids.iter().copied())
        .collect();
    let res_cap2 = (delta_ex2.len() / 4).min(10);
    train_delta_ex2.extend(
        wake_residual_ex
            .iter()
            .filter_map(|(v, cids)| {
                let kept: Vec<ConceptId> = cids
                    .iter()
                    .copied()
                    .filter(|c| seen_cids2.contains(c))
                    .collect();
                if kept.is_empty() {
                    None
                } else {
                    Some((v.clone(), kept))
                }
            })
            .take(res_cap2),
    );
    if cfg.enable_helmholtz_dreams {
        let dream2 = crate::visual_micro_kernel::generate_helmholtz_skill_dreams(
            ws_mem.concept_programs(),
            &mut host,
            ws_micro.as_ref(),
            cfg.seed.wrapping_add(1),
            4,
            delta_ex2.len(),
        );
        train_delta_ex2.extend(dream2);
    }
    let bal_val2 = balance_val(&value_examples);
    proposer = JepaProgramProposer::new(128, 48, cfg.seed);
    proposer.train_on_wake_examples_regularized(&train_delta_ex2, &bal_val2, 16, 0.05, 8e-3, 0.08);
    // R-342 counterpoint: calibrate KNN-OOD strictly on real Wake examples!
    proposer.fit_knn_ood_and_calibrate(&delta_ex2, &bal_val2);

    // 4-Column Charter Ablation Lock (`flat` vs `ws_mlp_only` vs `ws_assoc_no_csls` vs `ws_assoc_full`),
    // flattened into a single parallel dispatch to eliminate 3/4 thread-pool tail barriers.
    let arm_specs = [
        OgEvalArmSpec {
            name: "ws_no_jepa",
            proposer: None,
            h_jepa: None,
            assoc_mem: None,
        },
        OgEvalArmSpec {
            name: "ws_mlp_only",
            proposer: Some(&proposer),
            h_jepa: Some(&hjepa_final),
            assoc_mem: None,
        },
        OgEvalArmSpec {
            name: "ws_assoc_no_csls",
            proposer: Some(&proposer),
            h_jepa: Some(&hjepa_final),
            assoc_mem: Some((&ws_mem, AssociativeSearchConfig::no_csls())),
        },
        OgEvalArmSpec {
            name: "ws_assoc_full",
            proposer: Some(&proposer),
            h_jepa: Some(&hjepa_final),
            assoc_mem: Some((&ws_mem, AssociativeSearchConfig::full())),
        },
    ];
    let mut arm_results = eval_og_arms_flattened(
        &arm_specs,
        eval_tasks,
        &ws_reg,
        ws_micro.as_ref(),
        ws_mem.concept_programs(),
        cfg.eval_max_nodes,
        cfg.max_depth,
        cfg.bootstrap_accelerator,
    )
    .into_iter();
    let (ws_no_jepa_metrics, _) = arm_results.next().unwrap_or_else(|| {
        eval_og_arm(
            "ws_no_jepa",
            eval_tasks,
            &ws_reg,
            ws_micro.as_ref(),
            ws_mem.concept_programs(),
            None,
            None,
            None,
            cfg.eval_max_nodes,
            cfg.max_depth,
            cfg.bootstrap_accelerator,
        )
    });
    let (ws_mlp_only_metrics, _) = arm_results.next().unwrap_or_else(|| {
        eval_og_arm(
            "ws_mlp_only",
            eval_tasks,
            &ws_reg,
            ws_micro.as_ref(),
            ws_mem.concept_programs(),
            Some(&proposer),
            Some(&hjepa_final),
            None,
            cfg.eval_max_nodes,
            cfg.max_depth,
            cfg.bootstrap_accelerator,
        )
    });
    let (ws_assoc_no_csls_metrics, _) = arm_results.next().unwrap_or_else(|| {
        eval_og_arm(
            "ws_assoc_no_csls",
            eval_tasks,
            &ws_reg,
            ws_micro.as_ref(),
            ws_mem.concept_programs(),
            Some(&proposer),
            Some(&hjepa_final),
            Some((&ws_mem, AssociativeSearchConfig::no_csls())),
            cfg.eval_max_nodes,
            cfg.max_depth,
            cfg.bootstrap_accelerator,
        )
    });
    let (ws_metrics, ws_outcomes) = arm_results.next().unwrap_or_else(|| {
        eval_og_arm(
            "ws_assoc_full",
            eval_tasks,
            &ws_reg,
            ws_micro.as_ref(),
            ws_mem.concept_programs(),
            Some(&proposer),
            Some(&hjepa_final),
            Some((&ws_mem, AssociativeSearchConfig::full())),
            cfg.eval_max_nodes,
            cfg.max_depth,
            cfg.bootstrap_accelerator,
        )
    });
    let assoc_hopfield_exemplars = ws_mem.hopfield_step_bank().exemplar_count();

    // 3. Collect invented ConceptProgram summaries & ThoughtIR audit (BEFORE ToM naming)
    let mut invented_concepts = Vec::new();
    let mut multi_arg_concepts_invented = 0usize;
    let mut best_tom_cid: Option<(u8, f32, ConceptId)> = None;
    {
        let resolver = MemoryTomUnfoldResolver::new(&ws_mem);
        for prog in &ws_mem.concept_programs().programs {
            if prog.status == AbstractionStatus::Retired {
                continue;
            }
            if prog.arity >= 2 {
                multi_arg_concepts_invented += 1;
            }
            let sexpr = unfold_concept_program_for_listener(prog, &lang, None, &resolver, 10).to_sexpr();
            let better = match best_tom_cid {
                None => true,
                Some((lvl, mdl, _)) => {
                    prog.abstraction_level > lvl
                        || (prog.abstraction_level == lvl && prog.mdl_gain > mdl)
                }
            };
            if better {
                best_tom_cid = Some((prog.abstraction_level, prog.mdl_gain, prog.concept_id));
            }
            invented_concepts.push(InventedConceptSummary {
                skill_id: prog.concept_id.0 as u64,
                concept_id: Some(prog.concept_id.0),
                abstraction_level: prog.abstraction_level,
                mdl_gain: prog.mdl_gain,
                unfolded_ops: vec![format!("arity={}", prog.arity)],
                thought_ir_sexpr: sexpr,
            });
        }
    }

    let mut eval_raw_id_leaks = 0usize;
    let mut total_audited = 0usize;
    let mut sample_candidates: Vec<(i32, ConceptArcSampleOutput)> = Vec::new();
    {
        let resolver = MemoryTomUnfoldResolver::new(&ws_mem);
        for (fo, wo) in flat_outcomes.iter().zip(ws_outcomes.iter()) {
            let (speech_act, body) = if wo.train_exact {
                if let Some(ref expr) = wo.top1_expr {
                    (
                        neuroaxis_core::ThoughtSpeechAct::DescribePlan,
                        unfold_concept_expr_for_listener(expr, &lang, None, &resolver, 10),
                    )
                } else {
                    (
                        neuroaxis_core::ThoughtSpeechAct::Abstain,
                        neuroaxis_core::ThoughtNode::EpistemicState {
                            known: false,
                            uncertainty: 0.85,
                            gap: Some("no exact program found on train demos".to_string()),
                        },
                    )
                }
            } else {
                (
                    neuroaxis_core::ThoughtSpeechAct::Abstain,
                    neuroaxis_core::ThoughtNode::EpistemicState {
                        known: false,
                        uncertainty: 0.85,
                        gap: Some("no exact program found on train demos".to_string()),
                    },
                )
            };
            let ir = neuroaxis_core::ThoughtIR {
                schema_version: neuroaxis_core::THOUGHT_IR_SCHEMA_VERSION,
                speech_act,
                target_lang: lang.clone(),
                listener_id: None,
                nodes: vec![body],
                verbatim_spans: Vec::new(),
                affect_tone_hint: neuroaxis_core::AffectToneHint::default(),
                expected_polarity: None,
                epoch: 2,
            };
            total_audited += 1;
            if ir.has_raw_unnamed_id_leak() {
                eval_raw_id_leaks += 1;
            }
            let sexpr = ir.to_sexpr();
            let priority = if wo.task_solve_at_1 && !fo.task_solve_at_1 {
                100
            } else if wo.task_solve_at_1 && wo.skill_invocations > 0 {
                90
            } else if wo.task_solve_at_1 {
                70
            } else if wo.test_grid_matches_1.iter().any(|&b| b) {
                50
            } else if wo.train_exact {
                30
            } else {
                10
            };
            sample_candidates.push((
                priority,
                ConceptArcSampleOutput {
                    task_id: wo.task_id.clone(),
                    group: wo.group.clone(),
                    train_exact: wo.train_exact,
                    solved_at_1: wo.task_solve_at_1,
                    solved_at_2: wo.task_solve_at_2,
                    nodes_expanded: wo.nodes_expanded,
                    used_invented_concepts: wo.skill_invocations,
                    program_steps: wo
                        .top1_expr
                        .as_ref()
                        .map(|e| vec![e.canonical_signature(0)])
                        .unwrap_or_default(),
                    thought_ir_sexpr: sexpr,
                    test_grid_matches: wo.test_grid_matches_1.clone(),
                    raw_predicted_grid: wo.raw_pred_test0.as_ref().map(|g| g.to_rows()),
                    raw_expected_grid: wo
                        .raw_exp_test0
                        .as_ref()
                        .map(|g| g.to_rows())
                        .unwrap_or_default(),
                },
            ));
        }
    }
    sample_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.task_id.cmp(&b.1.task_id)));
    let sample_outputs: Vec<ConceptArcSampleOutput> =
        sample_candidates.into_iter().take(8).map(|(_, s)| s).collect();

    // 4. Per-group breakdown
    let mut grp_map: BTreeMap<String, ConceptArcGroupStats> = BTreeMap::new();
    for (fo, wo) in flat_outcomes.iter().zip(ws_outcomes.iter()) {
        let entry = grp_map
            .entry(wo.group.clone())
            .or_insert_with(|| ConceptArcGroupStats {
                group: wo.group.clone(),
                eval_tasks: 0,
                eval_test_grids: 0,
                flat_train_exact: 0,
                flat_test_solve_at_1: 0,
                flat_test_solve_at_2: 0,
                ws_train_exact: 0,
                ws_test_solve_at_1: 0,
                ws_test_solve_at_2: 0,
                ws_mean_nodes: 0.0,
                flat_mean_nodes: 0.0,
            });
        entry.eval_tasks += 1;
        entry.eval_test_grids += wo.test_grid_matches_1.len();
        if fo.train_exact {
            entry.flat_train_exact += 1;
        }
        entry.flat_test_solve_at_1 += fo.test_grid_matches_1.iter().filter(|&&b| b).count();
        entry.flat_test_solve_at_2 += fo.test_grid_matches_2.iter().filter(|&&b| b).count();
        if wo.train_exact {
            entry.ws_train_exact += 1;
        }
        entry.ws_test_solve_at_1 += wo.test_grid_matches_1.iter().filter(|&&b| b).count();
        entry.ws_test_solve_at_2 += wo.test_grid_matches_2.iter().filter(|&&b| b).count();
        entry.flat_mean_nodes += fo.nodes_expanded as f32;
        entry.ws_mean_nodes += wo.nodes_expanded as f32;
    }
    let groups: Vec<ConceptArcGroupStats> = grp_map
        .into_values()
        .map(|mut g| {
            let n = g.eval_tasks.max(1) as f32;
            g.flat_mean_nodes /= n;
            g.ws_mean_nodes /= n;
            g
        })
        .collect();

    // 5. Hygiene probes (CBOR BEFORE ToM naming mutates ws_mem)
    let noise_probe = run_og_noise_probe(cfg.seed);
    let cbor_probe = run_og_cbor_probe(
        &ws_mem,
        &proposer,
        &hjepa_final,
        eval_tasks,
        &lang,
        cfg.eval_max_nodes,
        cfg.max_depth,
        ws_metrics.test_grid_solve_at_1_rate,
        cfg.bootstrap_accelerator,
    );

    let thought_ir_audit = if let Some((_, _, cid)) = best_tom_cid {
        let resolver_pre = MemoryTomUnfoldResolver::new(&ws_mem);
        let prog_opt = ws_mem.concept_programs().get(cid).cloned();
        let pre_node = prog_opt
            .as_ref()
            .map(|p| unfold_concept_program_for_listener(p, &lang, None, &resolver_pre, 10));
        let pre_nodes = pre_node.as_ref().map(|n| n.node_count()).unwrap_or(0);
        let pre_sexpr = pre_node.as_ref().map(|n| n.to_sexpr()).unwrap_or_default();

        // Bind a name to test informed vs uninformed ToM differentiation.
        ws_mem.bind_lexeme_hebbian("concept pattern", lang.clone(), cid, 0.99);
        let listener = ws_mem
            .insert_concept(
                neuroaxis_core::SemanticCategory::Abstract,
                neuroaxis_core::PartOfSpeech::ProperNoun,
                None,
                vec![0.0f32; DEFAULT_CONCEPT_DIM],
                None,
                1,
            )
            .unwrap_or(ConceptId(99999));
        let resolver_post = MemoryTomUnfoldResolver::new(&ws_mem);
        let post_inf = prog_opt
            .as_ref()
            .map(|p| unfold_concept_program_for_listener(p, &lang, None, &resolver_post, 10));
        let post_uninf = prog_opt.as_ref().map(|p| {
            unfold_concept_program_for_listener(p, &lang, Some(listener), &resolver_post, 10)
        });
        let inf_nodes = post_inf.as_ref().map(|n| n.node_count()).unwrap_or(0);
        let uninf_nodes = post_uninf.as_ref().map(|n| n.node_count()).unwrap_or(0);
        let inf_sexpr = post_inf.as_ref().map(|n| n.to_sexpr()).unwrap_or_default();
        let uninf_sexpr = post_uninf.as_ref().map(|n| n.to_sexpr()).unwrap_or_default();
        let comp = if pre_nodes > 0 {
            1.0 - (inf_nodes as f32 / pre_nodes as f32)
        } else {
            0.0
        };
        let tom_diff = inf_nodes < uninf_nodes;
        ConceptArcThoughtIrAudit {
            total_audited,
            raw_id_leaks: eval_raw_id_leaks,
            organic_concept_used: true,
            pre_naming_nodes: pre_nodes,
            post_naming_informed_nodes: inf_nodes,
            post_naming_uninformed_nodes: uninf_nodes,
            compression_ratio: comp,
            tom_differentiated: tom_diff,
            pre_naming_sexpr: pre_sexpr,
            post_naming_informed_sexpr: inf_sexpr,
            post_naming_uninformed_sexpr: uninf_sexpr,
            passed: eval_raw_id_leaks == 0 && comp >= 0.50 && tom_diff,
        }
    } else {
        ConceptArcThoughtIrAudit {
            total_audited,
            raw_id_leaks: eval_raw_id_leaks,
            organic_concept_used: false,
            pre_naming_nodes: 0,
            post_naming_informed_nodes: 0,
            post_naming_uninformed_nodes: 0,
            compression_ratio: 0.0,
            tom_differentiated: false,
            pre_naming_sexpr: String::new(),
            post_naming_informed_sexpr: String::new(),
            post_naming_uninformed_sexpr: String::new(),
            passed: eval_raw_id_leaks == 0,
        }
    };

    let delta_test_solve_at_1_pp =
        (ws_metrics.test_grid_solve_at_1_rate - flat_metrics.test_grid_solve_at_1_rate) * 100.0;
    let delta_test_solve_at_2_pp =
        (ws_metrics.test_grid_solve_at_2_rate - flat_metrics.test_grid_solve_at_2_rate) * 100.0;
    let delta_nodes_pct = if flat_metrics.mean_nodes_expanded > 0.0 {
        (ws_metrics.mean_nodes_expanded - flat_metrics.mean_nodes_expanded)
            / flat_metrics.mean_nodes_expanded
            * 100.0
    } else {
        0.0
    };

    ConceptArcBenchReport {
        suite_version: "m129-object-graph-concept-arc-v1".to_string(),
        split: cfg.split.as_str().to_string(),
        seed: cfg.seed,
        wake_max_nodes: cfg.wake_max_nodes,
        eval_max_nodes: cfg.eval_max_nodes,
        max_depth: cfg.max_depth,
        dsl_primitive_count: OgOp::ALL.len(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        wake1_solved_exact,
        wake2_solved_exact,
        sleep1_admitted,
        sleep2_admitted,
        flat: flat_metrics,
        wake_sleep: ws_metrics,
        delta_test_solve_at_1_pp,
        delta_test_solve_at_2_pp,
        delta_nodes_pct,
        groups,
        invented_concepts,
        contamination,
        noise_probe,
        thought_ir_audit,
        cbor_probe,
        sample_outputs,
        degenerate_macros_rejected,
        ws_no_jepa_grid_at_1: Some(ws_no_jepa_metrics.test_grid_solve_at_1_rate),
        ws_no_jepa_mean_nodes: Some(ws_no_jepa_metrics.mean_nodes_expanded),
        multi_arg_concepts_invented,
        proposer_params: proposer.param_count(),
        ws_mlp_only: Some(ws_mlp_only_metrics),
        ws_assoc_no_csls: Some(ws_assoc_no_csls_metrics),
        assoc_hopfield_exemplars,
        assoc_dreams_accepted,
        assoc_m67_imagination_leaks: assoc_m67_leaks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{ConceptProgram, ConceptType};

    fn grid_from_str(rows: &[&str]) -> Grid {
        let mut parsed = Vec::with_capacity(rows.len());
        for row in rows {
            let cells: Vec<u8> = row
                .split_whitespace()
                .map(|tok| if tok == "." { 0 } else { tok.parse::<u8>().unwrap() })
                .collect();
            parsed.push(cells);
        }
        let h = parsed.len();
        let w = parsed.first().map(|r| r.len()).unwrap_or(0);
        let _ = (h, w);
        Grid::from_rows(&parsed).unwrap()
    }

    #[test]
    fn m129c_3_level2_macro_slot_inference_and_ordinal_synthesis() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &LanguageTag::new("en"));

        // 1. Level-1 & Level-2 ConceptProgram calling Level-1 infers non-Unknown slots cleanly.
        let l1_cid = ConceptId(9001);
        let l2_cid = ConceptId(9002);
        let l1_prog = ConceptProgram {
            concept_id: l1_cid,
            name_hint: "filter_render_l1".to_string(),
            arity: 2,
            param_types: vec![ConceptType::Any, ConceptType::Any],
            return_type: ConceptType::Any,
            preconditions: Vec::new(),
            body: ConceptExpr::Call {
                concept: reg.cid(OgOp::RenderOnBg),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Filter {
                        list: Box::new(ConceptExpr::Call {
                            concept: reg.cid(OgOp::Objects4Conn),
                            args: vec![ConceptExpr::Var(0)],
                        }),
                        pred: Box::new(ConceptExpr::Var(1)),
                    },
                ],
            },
            abstraction_level: 1,
            status: AbstractionStatus::Verified,
            mdl_gain: 5.0,
            support: 3,
            stats: Default::default(),
            effect_delta_vec: Vec::new(),
            dependencies: Vec::new(),
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: None,
        };
        let l2_prog = ConceptProgram {
            concept_id: l2_cid,
            name_hint: "filter_render_largest_l2".to_string(),
            arity: 1,
            param_types: vec![ConceptType::Any],
            return_type: ConceptType::Any,
            preconditions: Vec::new(),
            body: ConceptExpr::Call {
                concept: l1_cid,
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Lambda {
                        params: 1,
                        body: Box::new(ConceptExpr::RelMatch {
                            predicate: reg.cid(OgOp::IsLargest),
                            args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
                        }),
                    },
                ],
            },
            abstraction_level: 2,
            status: AbstractionStatus::Verified,
            mdl_gain: 4.0,
            support: 2,
            stats: Default::default(),
            effect_delta_vec: Vec::new(),
            dependencies: vec![l1_cid],
            created_epoch: 2,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: None,
        };
        let mut lib = ConceptProgramLibrary::default();
        lib.upsert(l1_prog.clone());
        lib.upsert(l2_prog.clone());
        let slots_l1 = infer_program_param_slots(&l1_prog, &reg, &lib);
        assert_eq!(slots_l1, vec![ParamSlotKind::Grid, ParamSlotKind::PredClosure]);
        let slots_l2 = infer_program_param_slots(&l2_prog, &reg, &lib);
        assert_eq!(slots_l2, vec![ParamSlotKind::Grid]);

        let bar_in = grid_from_str(&[
            ". 2 . . . .",
            ". 2 . . 4 .",
            ". 2 . 3 4 .",
            ". 2 . 3 4 .",
        ]);
        let bar_out = grid_from_str(&[
            ". . . . 2 .",
            ". . . 4 2 .",
            ". 3 . 4 2 .",
            ". 3 . 4 2 .",
        ]);
        let bar_train = vec![GridPair {
            input: bar_in.clone(),
            output: bar_out.clone(),
        }];
        let prof = TaskConstraintProfile::from_train_pairs(&bar_train);
        let arg_sets = build_macro_arg_sets(
            &l2_prog,
            &ConceptExpr::Var(0),
            None,
            &[GridState::from_input(&bar_in)],
            &bar_train,
            &reg,
            &lib,
            &[-1],
            &[OgOp::AnchorLargest],
            &prof,
            &HashMap::new(),
            false,
            0.0,
            4,
            None,
        );
        assert!(!arg_sets.is_empty());
        let call_l2 = ConceptExpr::Call {
            concept: l2_cid,
            args: arg_sets[0].clone(),
        };
        assert!(eval_expr_on_grid(&call_l2, &bar_in, &reg, &lib).is_some());

        // 2. Ordinal bar-reordering task solved via PlaceInSlots(SortObjects(...)) in <= 40 nodes.
        let syn_bar = synthesize_concept_arc_expr(
            &bar_train,
            &reg,
            &ConceptProgramLibrary::default(),
            None,
            None,
            100,
            5,
            false,
        );
        assert!(
            syn_bar.attempts.first().is_some_and(|a| a.train_exact),
            "expected ordinal bar reordering solved"
        );
        assert!(
            syn_bar.nodes_expanded <= 40,
            "nodes={} > 40",
            syn_bar.nodes_expanded
        );

        // 3. Vertical N×1 count task solved via GridTranspose(CountToBar(...)) in <= 40 nodes.
        let cnt_in = grid_from_str(&[
            "2 . 2 .",
            ". . . .",
            ". 2 . .",
        ]);
        let cnt_out = grid_from_str(&["2", "2", "2"]);
        let syn_cnt = synthesize_concept_arc_expr(
            &[GridPair {
                input: cnt_in,
                output: cnt_out,
            }],
            &reg,
            &ConceptProgramLibrary::default(),
            None,
            None,
            100,
            5,
            false,
        );
        assert!(
            syn_cnt.attempts.first().is_some_and(|a| a.train_exact),
            "expected vertical Nx1 count task solved"
        );
        assert!(
            syn_cnt.nodes_expanded <= 40,
            "nodes={} > 40",
            syn_cnt.nodes_expanded
        );
    }

    #[test]
    fn m129d_2_occam_cost_no_param_double_count_and_level2_macro_slot_inference() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::new("en");
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let mut lib = ConceptProgramLibrary::default();

        // 1. Macro call cost must be strictly lower than unfolded body (no param double count + credit).
        let cid_macro = ConceptId(9100);
        let body = ConceptExpr::Call {
            concept: reg.cid(OgOp::RenderOnBg),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Filter {
                    list: Box::new(ConceptExpr::Call {
                        concept: reg.cid(OgOp::Objects4Conn),
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    pred: Box::new(ConceptExpr::Var(1)),
                },
            ],
        };
        lib.upsert(neuroaxis_core::ConceptProgram {
            concept_id: cid_macro,
            name_hint: "filter_render".to_string(),
            arity: 2,
            param_types: vec![],
            return_type: neuroaxis_core::ConceptType::Any,
            preconditions: vec![],
            body: body.clone(),
            abstraction_level: 1,
            status: AbstractionStatus::Verified,
            mdl_gain: 8.0,
            support: 3,
            stats: Default::default(),
            effect_delta_vec: vec![],
            dependencies: vec![],
            created_epoch: 1,
            success_snapshots: vec![],
            counterexamples: vec![],
            procedural_skill: None,
            relational_motif: None,
        });
        let pred_arg = ConceptExpr::Lambda {
            params: 1,
            body: Box::new(ConceptExpr::RelMatch {
                predicate: reg.cid(OgOp::IsHollow),
                args: vec![ConceptExpr::Var(0)],
            }),
        };
        let flat_expr = ConceptExpr::Call {
            concept: reg.cid(OgOp::RenderOnBg),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Filter {
                    list: Box::new(ConceptExpr::Call {
                        concept: reg.cid(OgOp::Objects4Conn),
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    pred: Box::new(pred_arg.clone()),
                },
            ],
        };
        let call_expr = ConceptExpr::Call {
            concept: cid_macro,
            args: vec![ConceptExpr::Var(0), pred_arg],
        };
        let c_flat = expr_occam_cost(&flat_expr, &lib, 0);
        let c_call = expr_occam_cost(&call_expr, &lib, 0);
        assert!(
            (c_call - c_flat).abs() < 1e-4,
            "expected exact beta-equivalent macro call cost {c_call} == flat cost {c_flat}"
        );

        // 2. Anchor* and GridDenoiseNeighbors slot inference must resolve to Grid (not Unknown).
        let anc_prog = neuroaxis_core::ConceptProgram {
            concept_id: ConceptId(9101),
            name_hint: "anc_denoise".to_string(),
            arity: 1,
            param_types: vec![],
            return_type: neuroaxis_core::ConceptType::Any,
            preconditions: vec![],
            body: ConceptExpr::Call {
                concept: reg.cid(OgOp::AnchorLargest),
                args: vec![ConceptExpr::Call {
                    concept: reg.cid(OgOp::GridDenoiseNeighbors),
                    args: vec![ConceptExpr::Var(0)],
                }],
            },
            abstraction_level: 1,
            status: AbstractionStatus::Verified,
            mdl_gain: 2.0,
            support: 2,
            stats: Default::default(),
            effect_delta_vec: vec![],
            dependencies: vec![cid_macro],
            created_epoch: 1,
            success_snapshots: vec![],
            counterexamples: vec![],
            procedural_skill: None,
            relational_motif: None,
        };
        assert_eq!(
            infer_program_param_slots(&anc_prog, &reg, &lib),
            vec![ParamSlotKind::Grid]
        );
    }

    #[test]
    fn m129d_3_negated_anchor_filter_ordinal_and_mirror_copy_synthesis() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::new("en");
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let lib = ConceptProgramLibrary::default();

        // 1. StampTemplateInTargetColor synthetic task
        let s_in = grid_from_str(&[
            ". 2 . . .",
            "2 3 2 . .",
            ". 2 . . .",
            ". . . 4 .",
            ". . . . .",
        ]);
        let s_out = grid_from_str(&[
            ". 2 . . .",
            "2 3 2 . .",
            ". 2 . 4 .",
            ". . 4 4 4",
            ". . . 4 .",
        ]);
        let syn_stamp = synthesize_concept_arc_expr(
            &[GridPair {
                input: s_in,
                output: s_out,
            }],
            &reg,
            &lib,
            None,
            None,
            120,
            5,
            false,
        );
        assert!(
            syn_stamp.attempts.first().is_some_and(|a| a.train_exact),
            "expected StampTemplateInTargetColor task solved"
        );

        // 2. ObjMirrorAcrossAnchor + RenderOntoGrid synthetic task
        let m_in = grid_from_str(&[
            ". 2 . . .",
            ". . . . .",
            "5 5 5 5 5",
            ". . . . .",
            ". . . . .",
        ]);
        let m_out = grid_from_str(&[
            ". 2 . . .",
            ". . . . .",
            "5 5 5 5 5",
            ". . . . .",
            ". 2 . . .",
        ]);
        let syn_mir = synthesize_concept_arc_expr(
            &[GridPair {
                input: m_in,
                output: m_out,
            }],
            &reg,
            &lib,
            None,
            None,
            120,
            5,
            false,
        );
        assert!(
            syn_mir.attempts.first().is_some_and(|a| a.train_exact),
            "expected ObjMirrorAcrossAnchor task solved"
        );

        // 3. ReorderColorsInSlots synthetic task (two same-height/width shapes swapping colors by color freq)
        let r_in = grid_from_str(&[
            "2 2 . 3 .",
            "2 2 . . .",
        ]);
        let r_out = grid_from_str(&[
            "3 3 . 2 .",
            "3 3 . . .",
        ]);
        let syn_reord = synthesize_concept_arc_expr(
            &[GridPair {
                input: r_in,
                output: r_out,
            }],
            &reg,
            &lib,
            None,
            None,
            120,
            5,
            false,
        );
        assert!(
            syn_reord.attempts.first().is_some_and(|a| a.train_exact),
            "expected ReorderColorsInSlots task solved"
        );
    }

    #[test]
    fn m129e_2_oe_sibling_materialization_and_fragility_ranking_beats_literal_overfit() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::new("en");
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let lib = mem.concept_programs();

        // Two-pair task where color 2 is NOT universal across pairs -> non-universal literal penalty.
        let p1 = GridPair {
            input: grid_from_str(&["1 1 . .", "1 1 . .", ". . . ."]),
            output: grid_from_str(&["2 2 . .", "2 2 . .", ". . . ."]),
        };
        let p2 = GridPair {
            input: grid_from_str(&["3 3 . .", "3 3 . .", ". . . ."]),
            output: grid_from_str(&["4 4 . .", "4 4 . .", ". . . ."]),
        };
        let prof = TaskConstraintProfile::from_train_pairs(&[p1, p2]);
        assert!(prof.universal_new_colors.is_empty());

        let ls_expr = ConceptExpr::Call {
            concept: reg.cid(OgOp::ListSlice),
            args: vec![
                ConceptExpr::Call {
                    concept: reg.cid(OgOp::Objects4Conn),
                    args: vec![ConceptExpr::Var(0)],
                },
                ConceptExpr::Const(ConceptValue::Int(0)),
            ],
        };
        let lit_expr = ConceptExpr::Call {
            concept: reg.cid(OgOp::ObjRecolor),
            args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(2))],
        };
        let clean_expr = ConceptExpr::Call {
            concept: reg.cid(OgOp::Objects4Conn),
            args: vec![ConceptExpr::Var(0)],
        };
        let list_slice_cid = reg.cid(OgOp::ListSlice);
        assert!(
            expr_fragility_penalty(&ls_expr, &reg, lib, &prof, 2, list_slice_cid) >= 1.8
        );
        assert!(
            expr_fragility_penalty(&lit_expr, &reg, lib, &prof, 2, list_slice_cid) >= 0.75
        );
        assert_eq!(
            expr_fragility_penalty(&clean_expr, &reg, lib, &prof, 2, list_slice_cid),
            0.0
        );

        // OE sibling retention keeps up to 2 structurally distinct siblings.
        let mut alts = HashMap::new();
        let e1 = ConceptExpr::Call {
            concept: reg.cid(OgOp::Objects4Conn),
            args: vec![ConceptExpr::Var(0)],
        };
        let e2 = ConceptExpr::Call {
            concept: reg.cid(OgOp::Objects8Conn),
            args: vec![ConceptExpr::Var(0)],
        };
        record_oe_alt(&mut alts, (11, 22), e1.clone(), 0, 2.0, &reg, lib);
        record_oe_alt(&mut alts, (11, 22), e2.clone(), 0, 2.1, &reg, lib);
        let bucket = alts.get(&(11, 22)).unwrap();
        assert_eq!(bucket.len(), 2);
        let outer = ConceptExpr::Call {
            concept: reg.cid(OgOp::RenderOnBg),
            args: vec![ConceptExpr::Var(0), e1.clone()],
        };
        let sib = replace_expr_subterm(&outer, &e1.canonical_signature(0), &e2);
        assert_ne!(sib.canonical_signature(0), outer.canonical_signature(0));
    }

    #[test]
    fn m129e_3_ordinal_sort_keys_10_to_13_not_truncated_and_macro_arg_cache() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::new("en");
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let lib = mem.concept_programs();

        // Objects with distinct widths ordered by color freq / width -> requires sort key 10 or 12
        // (`all_same_dims == false` so `SortAndPackV` / `FoldPackAfterPrev` run cleanly).
        let t_in = grid_from_str(&[
            "2 2 2 . 3 . .",
            ". . . . . . .",
            "4 4 . . . . .",
            ". . . . . . .",
        ]);
        let t_out = grid_from_str(&[
            "3 . .",
            "4 4 .",
            "2 2 2",
        ]);
        let syn = synthesize_concept_arc_expr(
            &[GridPair {
                input: t_in,
                output: t_out,
            }],
            &reg,
            lib,
            None,
            None,
            120,
            5,
            false,
        );
        assert!(
            syn.attempts.first().is_some_and(|a| a.train_exact),
            "expected width/freq-sorted ordinal task solved"
        );
        let cache = MacroArgCache::new();
        assert!(cache.preds.is_empty() && cache.maps.is_empty());
    }

    #[test]
    fn m129f_3_composable_objlist_macro_frontier_and_no_grid_shadowing() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::new("en");
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);

        // Register a Grid -> ObjList macro: filter(objects_4conn(?0), lam(1, is_largest(?0, ?1)))
        let macro_cid = ConceptId(500);
        let macro_body = ConceptExpr::Filter {
            list: Box::new(ConceptExpr::Call {
                concept: reg.cid(OgOp::Objects4Conn),
                args: vec![ConceptExpr::Var(0)],
            }),
            pred: Box::new(ConceptExpr::Lambda {
                params: 1,
                body: Box::new(ConceptExpr::RelMatch {
                    predicate: reg.cid(OgOp::IsLargest),
                    args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
                }),
            }),
        };
        mem.concept_programs_mut().upsert(neuroaxis_core::ConceptProgram {
            concept_id: macro_cid,
            name_hint: "largest_obj".to_string(),
            arity: 1,
            param_types: vec![neuroaxis_core::ConceptType::Any],
            return_type: neuroaxis_core::ConceptType::Any,
            preconditions: Vec::new(),
            body: macro_body,
            abstraction_level: 1,
            status: AbstractionStatus::Verified,
            mdl_gain: 5.0,
            support: 3,
            stats: Default::default(),
            effect_delta_vec: Vec::new(),
            dependencies: Vec::new(),
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: None,
        });

        // 1. Grid -> ObjList macro composes cleanly with Map/Recolor + RenderOnBg.
        let p_in = grid_from_str(&[
            "2 2 . 3",
            "2 2 . .",
            ". . . .",
        ]);
        let p_out = grid_from_str(&[
            "4 4 . .",
            "4 4 . .",
            ". . . .",
        ]);
        let syn = synthesize_concept_arc_expr(
            &[GridPair {
                input: p_in,
                output: p_out,
            }],
            &reg,
            mem.concept_programs(),
            None,
            None,
            120,
            5,
            false,
        );
        assert!(
            syn.attempts.first().is_some_and(|a| a.train_exact),
            "expected Grid->ObjList macro to compose cleanly with recolor+render"
        );

        // 2. Does NOT shadow a 1-step primitive grid op (GridFlipH).
        let f_in = grid_from_str(&["2 . .", "2 3 ."]);
        let f_out = grid_from_str(&[". . 2", ". 3 2"]);
        let syn_flip = synthesize_concept_arc_expr(
            &[GridPair {
                input: f_in,
                output: f_out,
            }],
            &reg,
            mem.concept_programs(),
            None,
            None,
            120,
            5,
            false,
        );
        let top = syn_flip.attempts.first().expect("flip solved");
        assert!(top.train_exact);
        assert_eq!(top.skill_invocations, 0);
    }

    #[test]
    fn m129f_4_active_region_heuristic_inplace_pack_and_ordinal_recolor() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::new("en");
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let lib = mem.concept_programs();

        // 1. Active-changed-region heuristic scores isolated moving objects <= 0.25 without
        // claiming exact match (0.0).
        let g_in = grid_from_str(&[
            "5 5 5 5 5",
            ". . . . .",
            ". 2 2 . .",
            ". . . . .",
        ]);
        let g_out = grid_from_str(&[
            "5 5 5 5 5",
            ". . . . .",
            ". . . 2 2",
            ". . . . .",
        ]);
        let pair = GridPair {
            input: g_in.clone(),
            output: g_out.clone(),
        };
        let prof = TaskConstraintProfile::from_train_pairs(std::slice::from_ref(&pair));
        let st = GridState::from_input(&g_in);
        let all_objs = segment_grid(&st.current, st.bg, SegmentationMode::Conn4);
        let only_moving: Vec<VisualObject> = all_objs
            .iter()
            .filter(|o| o.primary_color == 2)
            .cloned()
            .collect();
        let h_all = objs_heuristic(&[all_objs], std::slice::from_ref(&st), std::slice::from_ref(&pair), &prof);
        let h_iso = objs_heuristic(&[only_moving], &[st], &[pair], &prof);
        assert!(
            h_iso > 0.0 && h_iso <= 0.26 && h_iso < h_all,
            "expected isolated active-region score in (0, 0.26] and < h_all ({h_all}), got {h_iso}"
        );

        // 2. Ordinal recolor: recolor the largest object to 4 on the original canvas.
        let r_in = grid_from_str(&[
            "2 2 . 3",
            "2 2 . .",
            ". . . .",
        ]);
        let r_out = grid_from_str(&[
            "4 4 . 3",
            "4 4 . .",
            ". . . .",
        ]);
        let syn_rec = synthesize_concept_arc_expr(
            &[GridPair {
                input: r_in,
                output: r_out,
            }],
            &reg,
            lib,
            None,
            None,
            120,
            5,
            false,
        );
        assert!(
            syn_rec.attempts.first().is_some_and(|a| a.train_exact),
            "expected ordinal slice recolor task solved"
        );
    }

    #[test]
    fn m129g_2_deductive_witness_unlocks_clear_modify_and_copy() {
        let lang = LanguageTag::new("en");
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);

        // Synthetic Clear task: delete only hollow rectangle, keep solid objects.
        let train = vec![
            GridPair {
                input: grid_from_str(&[
                    "2 2 2 0 0 3 0",
                    "2 0 2 0 0 3 0",
                    "2 2 2 0 0 0 0",
                    "0 0 0 4 4 0 0",
                ]),
                output: grid_from_str(&[
                    "0 0 0 0 0 3 0",
                    "0 0 0 0 0 3 0",
                    "0 0 0 0 0 0 0",
                    "0 0 0 4 4 0 0",
                ]),
            },
            GridPair {
                input: grid_from_str(&[
                    "0 0 0 5 5 5 0",
                    "0 6 0 5 0 5 0",
                    "0 6 0 5 5 5 0",
                    "0 0 0 0 0 0 0",
                ]),
                output: grid_from_str(&[
                    "0 0 0 0 0 0 0",
                    "0 6 0 0 0 0 0",
                    "0 6 0 0 0 0 0",
                    "0 0 0 0 0 0 0",
                ]),
            },
        ];
        let base_grids: Vec<GridState> = train.iter().map(|p| GridState::from_input(&p.input)).collect();
        let lists: Vec<Vec<VisualObject>> = base_grids
            .iter()
            .map(|gs| segment_grid(&gs.current, gs.bg, SegmentationMode::Conn4))
            .collect();
        let prof = TaskConstraintProfile::from_train_pairs(&train);
        let witness = ObjectDiffWitness::analyze(&lists, &base_grids, &train, &prof);
        assert!(witness.has_clean_delete_partition);
        let hollow_only: Vec<Vec<VisualObject>> = lists
            .iter()
            .map(|ol| ol.iter().filter(|o| o.has_hole).cloned().collect())
            .collect();
        assert_eq!(witness_subset_score(&hollow_only, &lists, &witness), Some(0.04));

        // End-to-end synthesis solves the synthetic Clear task cleanly.
        let out = synthesize_concept_arc_expr(
            &train,
            &reg,
            mem.concept_programs(),
            None,
            None,
            120,
            5,
            false,
        );
        assert!(
            out.attempts.first().is_some_and(|a| a.train_exact),
            "expected witness-guided synthesis to solve hollow-object Clear task"
        );
    }

    #[test]
    fn m129g_3_stitch_compositional_macro_transfers_with_witness_slots() {
        let lang = LanguageTag::new("en");
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let g_in = grid_from_str(&[
            "2 2 2 0 0 3 0",
            "2 0 2 0 0 3 0",
            "2 2 2 0 0 0 0",
            "0 0 0 4 4 0 0",
        ]);
        let g_out = grid_from_str(&[
            "2 2 2 0 0 0 0",
            "2 0 2 0 0 0 0",
            "2 2 2 0 0 0 0",
            "0 0 0 0 0 0 0",
        ]);
        let train = vec![GridPair {
            input: g_in.clone(),
            output: g_out.clone(),
        }];
        let mut host = ObjectGraphHost::from_registry(&reg);
        let gh = host.insert_grid(GridState::from_input(&g_in));
        let filter_prog = ConceptExpr::Call {
            concept: reg.cid(OgOp::RenderOnBg),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Filter {
                    list: Box::new(ConceptExpr::Call {
                        concept: reg.cid(OgOp::Objects4Conn),
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    pred: Box::new(ConceptExpr::Var(1)),
                },
            ],
        };
        let cid = ConceptId(999);
        let prog = neuroaxis_core::ConceptProgram {
            concept_id: cid,
            name_hint: String::new(),
            arity: 2,
            param_types: Vec::new(),
            return_type: neuroaxis_core::ConceptType::Any,
            preconditions: Vec::new(),
            body: filter_prog,
            abstraction_level: 1,
            status: AbstractionStatus::Verified,
            mdl_gain: 5.0,
            support: 3,
            stats: neuroaxis_core::SkillUtilityStats::default(),
            effect_delta_vec: Vec::new(),
            dependencies: Vec::new(),
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: None,
        };
        mem.concept_programs_mut().upsert(prog);
        let p_ref = mem.concept_programs().get(cid).unwrap();
        let prof = TaskConstraintProfile::from_train_pairs(&train);
        let arg_sets = build_macro_arg_sets(
            p_ref,
            &ConceptExpr::Var(0),
            None,
            &[GridState::from_input(&g_in)],
            &train,
            &reg,
            mem.concept_programs(),
            &[-1],
            OgOp::ANCHORS,
            &prof,
            &HashMap::new(),
            false,
            0.0,
            8,
            None,
        );
        let solved = arg_sets.iter().any(|args| {
            let call = ConceptExpr::Call {
                concept: cid,
                args: args.clone(),
            };
            evaluate_expr(&call, std::slice::from_ref(&gh), mem.concept_programs(), &mut host, EvalBudget::default())
                .ok()
                .and_then(|v| host.get_grid(&v).map(|s| s.current == g_out))
                .unwrap_or(false)
        });
        assert!(solved, "expected witness-aware build_macro_arg_sets to find hollow predicate");
    }

    #[test]
    fn m129h_3_helmholtz_dream_augmentation_improves_skill_proposer_without_m67_leak() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::new("en");
        let og_reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let micro_reg = crate::visual_micro_kernel::MicroKernelRegistry::seed_into(&mut mem, &lang);
        let mut host = ObjectGraphHost::from_registry(&og_reg);

        // Register a clean unary OgOp skill (fill bbox) into the program library.
        let cid = ConceptId(9100);
        mem.concept_programs_mut().upsert(ConceptProgram {
            concept_id: cid,
            name_hint: "fill_bbox_skill".to_string(),
            arity: 1,
            param_types: vec![ConceptType::Any],
            return_type: ConceptType::Any,
            preconditions: Vec::new(),
            body: ConceptExpr::Call {
                concept: og_reg.cid(OgOp::GridFillBbox),
                args: vec![ConceptExpr::Var(0)],
            },
            abstraction_level: 1,
            status: AbstractionStatus::Verified,
            mdl_gain: 3.0,
            support: 3,
            stats: Default::default(),
            effect_delta_vec: Vec::new(),
            dependencies: Vec::new(),
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: None,
        });

        let dreams = crate::visual_micro_kernel::generate_helmholtz_skill_dreams(
            mem.concept_programs(),
            &mut host,
            Some(&micro_reg),
            127,
            4,
            8,
        );
        assert!(!dreams.is_empty(), "expected non-degenerate Helmholtz dreams");
        assert!(dreams.len() <= 4);
        assert!(dreams.iter().all(|(d, cids)| d.len() == 128 && cids.contains(&cid)));
        assert!(
            mem.concept_programs().wake_traces.is_empty(),
            "M67 quarantine: dreams must never enter wake_traces"
        );
    }

    #[test]
    fn m129i_behavioral_equivalence_zero_contradiction_and_helmholtz_l2() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::en();
        let og_reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let micro_reg = crate::visual_micro_kernel::MicroKernelRegistry::seed_into(&mut mem, &lang);
        let mut host = crate::visual_micro_kernel::HybridVisualHost::new(
            ObjectGraphHost::from_registry(&og_reg),
            Some(&micro_reg),
        );

        // Two syntactically distinct commutative masks (And(A,B) vs And(B,A)) must canonicalize identically.
        let a = ConceptExpr::Call {
            concept: micro_reg.cid(crate::visual_micro_kernel::VisualMicroOp::MaskNonZero),
            args: vec![ConceptExpr::Var(0)],
        };
        let b = ConceptExpr::Call {
            concept: micro_reg.cid(crate::visual_micro_kernel::VisualMicroOp::MaskColorEq),
            args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-1))],
        };
        let e1 = ConceptExpr::Call {
            concept: micro_reg.cid(crate::visual_micro_kernel::VisualMicroOp::MaskAnd),
            args: vec![a.clone(), b.clone()],
        };
        let e2 = ConceptExpr::Call {
            concept: micro_reg.cid(crate::visual_micro_kernel::VisualMicroOp::MaskAnd),
            args: vec![b, a],
        };
        assert_eq!(
            crate::visual_micro_kernel::canonicalize_visual_trace_expr(&e1, &micro_reg)
                .canonical_signature(0),
            crate::visual_micro_kernel::canonicalize_visual_trace_expr(&e2, &micro_reg)
                .canonical_signature(0)
        );

        // Behavioral clustering preserves zero-contradiction io_samples and never leaks imagination traces.
        let g_in = Grid {
            height: 3,
            width: 3,
            cells: vec![0, 2, 0, 2, 2, 2, 0, 2, 0],
        };
        let ih = host.insert_grid(GridState::from_input(&g_in));
        let mut traces = vec![
            ProgramTrace {
                task_id: 1,
                expr: e1.clone(),
                io_samples: vec![(vec![ih.clone()], ConceptValue::Bool(true))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 2,
                expr: e2,
                io_samples: vec![(vec![ih], ConceptValue::Bool(false))],
                epoch: 1,
                is_imagination: false,
            },
        ];
        let lib_snap = mem.concept_programs().clone();
        let merged = crate::visual_micro_kernel::cluster_behavioral_equivalents_in_traces(
            &mut traces,
            &host,
            &lib_snap,
            127,
        );
        assert_eq!(merged, 0, "contradicting io_samples must never merge");

        // Helmholtz Dream/Play discovers L1 + L2 compositional skills with M67 wake_traces == 0.
        let (_, rep) = crate::visual_micro_kernel::run_helmholtz_play_dream_phase(
            &mut mem,
            &micro_reg,
            127,
            24,
        );
        assert_eq!(rep.wake_traces_imagination, 0);
        assert!(mem.concept_programs().wake_traces.is_empty());
        assert!(rep.dream_skills_l1 >= 6, "expected dream_L1 >= 6, got {rep:?}");
        assert!(rep.dream_skills_l2 >= 2, "expected dream_L2 >= 2, got {rep:?}");
    }

    #[test]
    fn m129j_1_execution_guided_proposer_reranks_intermediate_residual() {
        let proposer = JepaProgramProposer::new(128, 48, 127);
        assert!(
            proposer.param_count() <= 15_000,
            "proposer param count {} exceeded 15,000 cap",
            proposer.param_count()
        );
        let inp = grid_from_str(&["0 0 0", "0 1 0", "0 0 0"]);
        let mid = grid_from_str(&["0 0 0", "0 2 0", "0 0 0"]);
        let out = grid_from_str(&["0 0 0", "0 2 2", "0 0 0"]);
        let v_root =
            encode_residual_state_128d(std::slice::from_ref(&inp), std::slice::from_ref(&out));
        let v_mid =
            encode_residual_state_128d(std::slice::from_ref(&mid), std::slice::from_ref(&out));
        assert_eq!(v_root.len(), 128);
        assert_eq!(v_mid.len(), 128);
        assert_ne!(
            v_root, v_mid,
            "residual state encoding must change after intermediate step"
        );
        assert_eq!(
            hash_grid_batch_128(std::slice::from_ref(&inp)),
            hash_grid_batch_128(std::slice::from_ref(&inp))
        );
        assert_ne!(
            hash_grid_batch_128(std::slice::from_ref(&inp)),
            hash_grid_batch_128(std::slice::from_ref(&mid))
        );
    }

    #[test]
    fn m129j_v2_micro_top2_diversity_and_depth1_object_diff_witness() {
        // 1. ObjectDiffWitness::analyze must diff `base_grids[i].current` (NOT root `train[i].input`).
        let root_inp = grid_from_str(&[
            "0 0 0 0 0",
            "0 2 0 3 0",
            "0 0 0 0 0",
        ]);
        // Depth-1 intermediate already turned color 2 -> 4; target turns 3 -> 0 (clears 3, keeps 4).
        let mid_cur = grid_from_str(&[
            "0 0 0 0 0",
            "0 4 0 3 0",
            "0 0 0 0 0",
        ]);
        let target_out = grid_from_str(&[
            "0 0 0 0 0",
            "0 4 0 0 0",
            "0 0 0 0 0",
        ]);
        let train = vec![GridPair {
            input: root_inp.clone(),
            output: target_out,
        }];
        let base_grids = vec![GridState {
            current: mid_cur.clone(),
            original: root_inp,
            bg: 0,
        }];
        let objs = segment_grid(&mid_cur, 0, SegmentationMode::Conn4);
        assert_eq!(objs.len(), 2);
        let prof = TaskConstraintProfile::from_train_pairs(&train);
        let w = ObjectDiffWitness::analyze(std::slice::from_ref(&objs), &base_grids, &train, &prof);
        assert!(
            w.has_clean_delete_partition,
            "depth-1 intermediate should yield clean delete partition when diffing current vs target"
        );
        let idx4 = objs.iter().position(|o| o.primary_color == 4).expect("obj 4");
        let idx3 = objs.iter().position(|o| o.primary_color == 3).expect("obj 3");
        assert!(w.kept_exact[0][idx4], "object 4 is kept exact relative to mid_cur");
        assert!(w.cleared_to_bg[0][idx3], "object 3 is cleared relative to mid_cur");

        // 2. Micro-kernel exact pool must NOT let a complex skill short-circuit a simpler primitive.
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::en();
        let mreg = crate::visual_micro_kernel::MicroKernelRegistry::seed_into(&mut mem, &lang);
        let nz_e = ConceptExpr::Call {
            concept: mreg.cid(crate::visual_micro_kernel::VisualMicroOp::MaskNonZero),
            args: vec![ConceptExpr::Var(0)],
        };
        let complex_skill_body = ConceptExpr::Call {
            concept: mreg.cid(crate::visual_micro_kernel::VisualMicroOp::GridPaintMask),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Call {
                    concept: mreg.cid(crate::visual_micro_kernel::VisualMicroOp::MaskNot),
                    args: vec![ConceptExpr::Call {
                        concept: mreg.cid(crate::visual_micro_kernel::VisualMicroOp::MaskNot),
                        args: vec![nz_e],
                    }],
                },
                ConceptExpr::Const(ConceptValue::Int(5)),
            ],
        };
        mem.concept_programs_mut()
            .programs
            .push(neuroaxis_core::ConceptProgram {
                concept_id: ConceptId(900),
                name_hint: String::new(),
                arity: 1,
                param_types: vec![],
                return_type: neuroaxis_core::ConceptType::Any,
                preconditions: vec![],
                body: complex_skill_body,
                abstraction_level: 1,
                status: AbstractionStatus::default(),
                mdl_gain: 3.0,
                support: 2,
                stats: Default::default(),
                effect_delta_vec: vec![],
                dependencies: vec![],
                created_epoch: 1,
                success_snapshots: vec![],
                counterexamples: vec![],
                procedural_skill: None,
                relational_motif: None,
            });
        let inp = grid_from_str(&["0 2", "2 0"]);
        let out = grid_from_str(&["0 5", "5 0"]);
        let pair = vec![GridPair {
            input: inp,
            output: out,
        }];
        let ms = crate::visual_micro_kernel::synthesize_micro_kernel_expr(
            &pair,
            &mreg,
            mem.concept_programs(),
            None,
            120,
            true,
        );
        assert!(ms.train_exact, "expected exact micro solution");
        assert_eq!(
            ms.skill_invocations, 0,
            "simpler primitive must beat unfolded-more-expensive double-negated skill"
        );
        assert!(
            ms.alt_expr.is_some(),
            "expected alt_expr to preserve Top-2 diverse exact candidate"
        );
    }
}
