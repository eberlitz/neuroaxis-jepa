//! `M129h` — Hybrid Visual Micro-Kernel (16 Irreducible Universal 2D-Grid/Mask Atoms)
//! + Helmholtz Dream/Play Auto-Discovery (`R-341`, `R-342` counterpoint, `R-343`).
//!
//! Pure-Rust, 100% CPU, zero-LLM, panic-free (`Result`/Option) visual reasoning floor:
//! - `VisualMicroOp`: 16 universal cell/mask/neighborhood/ray/flood/boolean/shift/reflect/compose
//!   atoms — zero ARC-specific hardcoding.
//! - `MicroKernelHost`: air-gapped standalone `ProgramHost` (zero `OgOp`s) proving unaccelerated
//!   auto-discovery via `Stitch` + Helmholtz Play/Dream.
//! - `HybridVisualHost`: composes `ObjectGraphHost` (`OgOp` bootstrap accelerator) and
//!   `VisualMicroOp` over a shared `grids` table and single `ConceptProgramLibrary`.
//! - `synthesize_micro_kernel_expr`: deductive witness-mask synthesizer with `Stitch` skill
//!   expansion, `JepaProgramProposer` ordering, and Stage-3 `ConceptExpr::Compose`.
//! - `run_helmholtz_play_dream_phase`: procedural synthetic grid generator + 2-round Play-Dream
//!   novelty-filtered `Stitch` compression (strictly `is_imagination: true`, `M67` quarantined).

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::Arc;

use neuroaxis_core::{
    AbstractionStatus, ConceptExpr, ConceptId, ConceptProgramLibrary, ConceptValue, EvalBudget,
    EvalFailure, LanguageTag, PartOfSpeech, ProgramHost, ProgramTrace, SemanticCategory,
    StitchConfig, evaluate_expr, l2_normalize,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::concept_arc_bench::{Grid, GridPair, GridState, MAX_GRID_DIM};
use crate::concept_runtime::{
    AssociativeSearchConfig, JepaProgramProposer, associative_value_to_go,
    retrieve_associative_episodes, retrieve_associative_operators,
};
use crate::object_graph::{
    ObjectGraphHost, ObjectGraphRegistry, OgOp, SegmentationMode, apply_grid_op,
    encode_residual_512d, render_objects_op, segment_grid, task_pure_delta_128d,
    transform_object,
};

// ---------------------------------------------------------------------------
// 1. Structural Boolean Mask
// ---------------------------------------------------------------------------

/// Dense 2D boolean mask over a grid (structural equality & canonical key for `Stitch`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GridMask {
    pub h: usize,
    pub w: usize,
    pub bits: Vec<bool>,
}

impl GridMask {
    pub fn empty(h: usize, w: usize) -> Option<Self> {
        if h == 0 || w == 0 || h > MAX_GRID_DIM || w > MAX_GRID_DIM {
            return None;
        }
        Some(Self {
            h,
            w,
            bits: vec![false; h * w],
        })
    }

    pub fn from_bits(h: usize, w: usize, bits: Vec<bool>) -> Option<Self> {
        if h == 0 || w == 0 || h > MAX_GRID_DIM || w > MAX_GRID_DIM || bits.len() != h * w {
            return None;
        }
        Some(Self { h, w, bits })
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> bool {
        if r < self.h && c < self.w {
            self.bits[r * self.w + c]
        } else {
            false
        }
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: bool) {
        if r < self.h && c < self.w {
            self.bits[r * self.w + c] = val;
        }
    }

    pub fn count_true(&self) -> usize {
        self.bits.iter().filter(|&&b| b).count()
    }

    pub fn is_empty_mask(&self) -> bool {
        self.bits.iter().all(|&b| !b)
    }

    pub fn hash_u64(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        h = h.wrapping_mul(0x100000001b3) ^ (self.h as u64);
        h = h.wrapping_mul(0x100000001b3) ^ (self.w as u64);
        for &b in &self.bits {
            h = h.wrapping_mul(0x100000001b3) ^ (b as u64);
        }
        h
    }

    pub fn canonical_key(&self, out: &mut String) {
        let _ = write!(out, "M:{}x{}:{:x}", self.h, self.w, self.hash_u64());
    }
}

// ---------------------------------------------------------------------------
// 2. Irreducible 16-Atom Universal Visual Micro-Kernel
// ---------------------------------------------------------------------------

/// 25 universal, non-ARC-specific 2D-grid / boolean-mask / stencil / ray / flood / compose /
/// symmetry / periodic-tile / spatial-relation atoms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisualMicroOp {
    /// `(grid) -> mask`: cells != 0
    MaskNonZero,
    /// `(grid, color_mode) -> mask`: `-1` dominant fg, `-2` rarest fg, `0..=9` exact
    MaskColorEq,
    /// `(grid, axis, modulus, rem) -> mask`:
    /// `axis`: `0=r, 1=c, 2=r+c, 3=r-c (mod m), 4=min(r,H-1-r), 5=min(c,W-1-c)`
    MaskCoordMod,
    /// `(mask, min_cnt, max_cnt) -> mask`: 4-neighbor true-count in `[min_cnt, max_cnt]`
    MaskN4Count,
    /// `(mask, min_cnt, max_cnt) -> mask`: 8-neighbor true-count in `[min_cnt, max_cnt]`
    MaskN8Count,
    /// `(mask, dir) -> mask`: cells strictly seeing a true cell along `dir` (`0..=7`)
    MaskRayVisible,
    /// `(mask) -> mask`: logical NOT
    MaskNot,
    /// `(mask, mask) -> mask`: logical AND
    MaskAnd,
    /// `(mask, mask) -> mask`: logical OR
    MaskOr,
    /// `(mask, mask) -> mask`: logical XOR
    MaskXor,
    /// `(mask, dr, dc) -> mask`: clamped `-2..=2`, zero-padded
    MaskShift,
    /// `(mask, axis) -> mask`: `0=H, 1=V, 2=Rot180, 3=Transpose`
    MaskReflect,
    /// `(seed_mask, barrier_mask, conn) -> mask`: bounded BFS (`conn=4` or `8`)
    MaskFloodFrom,
    /// `(grid, mask, color_mode) -> grid`:
    /// `0..=9` exact, `-1` dominant fg, `-2` rarest fg, `-3` maj N4 fg, `-4` maj N8 fg, `-5` nearest ray fg
    GridPaintMask,
    /// `(grid, dr, dc) -> grid`: clamped `-2..=2`, zero-padded
    GridShift,
    /// `(base_grid, overlay_grid, mask) -> grid`: per-cell `if mask { overlay } else { base }`
    GridCompose,
    /// `(grid, conn_and_mode, rank_key) -> mask`:
    /// `conn_and_mode`: `0=4c same-col, 1=8c same-col, 2=4c any-nz, 3=8c any-nz`;
    /// `rank_key`: `0=largest, 1=smallest, 2=unique/rarest col, 3=unique area, 4=top, 5=bot,
    /// `6=left, 7=right, 8=center, 9=has-hole, 10=non-rect, 11=rect, 12=area>=2`.
    MaskComponentSelect,
    /// `(grid, mask) -> grid`: crop tightly to bbox of `true` cells in `mask`
    GridCropMask,
    /// `(grid, mode, param) -> grid`:
    /// `0=auto divider panel select`, `1=half-panel combine`, `2=tile/mirror-tile/kronecker`
    GridSubgrid,
    /// `(grid, mode, factor) -> grid`:
    /// `0=integer upscale`, `1=block-majority downsample`, `2=1D count/color/projection strip`
    GridResample,
    /// `(grid, mask, dir_and_mode) -> grid`:
    /// `0..4=slide/gravity`, `4..8=ray-extend`, `8..12=pack flush to edge`
    GridSlideMask,
    /// `(seed_mask, obstacle_mask, dir_mode) -> mask`:
    /// extend seed cells along rays (`0..=7` single dir, `8` all 4 cardinal, `9` all 8 dirs)
    /// stopping before hitting an obstacle cell or grid border.
    MaskRayCast,
    /// `(mask, axis_mode) -> mask`:
    /// return symmetric-completion cells needed to make `mask` symmetric around
    /// `0=auto-best H/V/D1/D2`, `1=H`, `2=V`, `3=main-diag`, `4=anti-diag`.
    MaskSymmetryAxis,
    /// `(grid, mode) -> grid`:
    /// infer minimal non-trivial repeat period `(pr, pc)` from foreground/non-empty rows/cols:
    /// `0=complete-missing-in-place`, `1=tile-repeat`, `2=mirror-periodic-complete`.
    GridPeriodicTile,
    /// `(mask_a, mask_b, rel_mode) -> mask`:
    /// decompose `mask_a` into 4-connected components and select those satisfying relation
    /// relative to `mask_b`: `0=above`, `1=below`, `2=left`, `3=right`, `4=adjacent-4`,
    /// `5=adjacent-8`, `6=enclosed-by/inside-bbox-of`, `7=aligned-row-or-col`.
    MaskSpatialRelation,
}

impl VisualMicroOp {
    pub const ALL: [VisualMicroOp; 25] = [
        Self::MaskNonZero,
        Self::MaskColorEq,
        Self::MaskCoordMod,
        Self::MaskN4Count,
        Self::MaskN8Count,
        Self::MaskRayVisible,
        Self::MaskNot,
        Self::MaskAnd,
        Self::MaskOr,
        Self::MaskXor,
        Self::MaskShift,
        Self::MaskReflect,
        Self::MaskFloodFrom,
        Self::GridPaintMask,
        Self::GridShift,
        Self::GridCompose,
        Self::MaskComponentSelect,
        Self::GridCropMask,
        Self::GridSubgrid,
        Self::GridResample,
        Self::GridSlideMask,
        Self::MaskRayCast,
        Self::MaskSymmetryAxis,
        Self::GridPeriodicTile,
        Self::MaskSpatialRelation,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MaskNonZero => "mask nonzero cells",
            Self::MaskColorEq => "mask cells of color",
            Self::MaskCoordMod => "mask coordinate modulo",
            Self::MaskN4Count => "mask 4-neighbor count",
            Self::MaskN8Count => "mask 8-neighbor count",
            Self::MaskRayVisible => "mask ray visible",
            Self::MaskNot => "invert mask",
            Self::MaskAnd => "intersect masks",
            Self::MaskOr => "union masks",
            Self::MaskXor => "xor masks",
            Self::MaskShift => "shift mask",
            Self::MaskReflect => "reflect mask",
            Self::MaskFloodFrom => "flood fill mask",
            Self::GridPaintMask => "paint masked cells",
            Self::GridShift => "shift grid",
            Self::GridCompose => "compose grids by mask",
            Self::MaskComponentSelect => "select connected component mask",
            Self::GridCropMask => "crop grid to mask",
            Self::GridSubgrid => "transform subgrid panels",
            Self::GridResample => "resample or summarize grid",
            Self::GridSlideMask => "slide or extend masked cells",
            Self::MaskRayCast => "cast rays until obstacle",
            Self::MaskSymmetryAxis => "complete mask symmetry",
            Self::GridPeriodicTile => "complete or tile periodic grid",
            Self::MaskSpatialRelation => "select components by spatial relation",
        }
    }

    pub fn arity(self) -> usize {
        match self {
            Self::MaskNonZero | Self::MaskNot => 1,
            Self::MaskColorEq
            | Self::MaskRayVisible
            | Self::MaskAnd
            | Self::MaskOr
            | Self::MaskXor
            | Self::MaskReflect
            | Self::GridCropMask
            | Self::MaskSymmetryAxis
            | Self::GridPeriodicTile => 2,
            Self::MaskN4Count
            | Self::MaskN8Count
            | Self::MaskShift
            | Self::MaskFloodFrom
            | Self::GridPaintMask
            | Self::GridShift
            | Self::GridCompose
            | Self::MaskComponentSelect
            | Self::GridSubgrid
            | Self::GridResample
            | Self::GridSlideMask
            | Self::MaskRayCast
            | Self::MaskSpatialRelation => 3,
            Self::MaskCoordMod => 4,
        }
    }

    pub fn returns_grid(self) -> bool {
        matches!(
            self,
            Self::GridPaintMask
                | Self::GridShift
                | Self::GridCompose
                | Self::GridCropMask
                | Self::GridSubgrid
                | Self::GridResample
                | Self::GridSlideMask
                | Self::GridPeriodicTile
        )
    }
}

/// Deterministic unit vector offset disjoint from `OgOp` (`30_000 + idx`).
fn micro_unit_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e3779b97f4a7c15) ^ 0x517cc1b727220a95;
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        s = s.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        let x = ((z >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
        v.push(x);
    }
    l2_normalize(&v)
}

#[derive(Debug, Clone)]
pub struct MicroKernelRegistry {
    pub op_to_cid: HashMap<VisualMicroOp, ConceptId>,
    pub cid_to_op: Arc<HashMap<ConceptId, VisualMicroOp>>,
}

impl MicroKernelRegistry {
    /// Seeds all 16 universal micro-kernel atoms into `mem` at unit-vector offset `40_000 + idx`.
    pub fn seed_into(mem: &mut AssociativeMemory, lang: &LanguageTag) -> Self {
        let dim = mem.dim();
        let mut op_to_cid = HashMap::with_capacity(VisualMicroOp::ALL.len());
        let mut cid_to_op = HashMap::with_capacity(VisualMicroOp::ALL.len());
        for (idx, &op) in VisualMicroOp::ALL.iter().enumerate() {
            let cid = mem
                .insert_concept(
                    SemanticCategory::Action,
                    PartOfSpeech::Verb,
                    None,
                    micro_unit_vec(40_000 + idx as u64, dim),
                    None,
                    1,
                )
                .unwrap_or(ConceptId(40_000 + idx as u32));
            mem.bind_lexeme_hebbian(op.label(), lang.clone(), cid, 0.95);
            op_to_cid.insert(op, cid);
            cid_to_op.insert(cid, op);
        }
        Self {
            op_to_cid,
            cid_to_op: Arc::new(cid_to_op),
        }
    }

    #[inline]
    pub fn cid(&self, op: VisualMicroOp) -> ConceptId {
        self.op_to_cid
            .get(&op)
            .copied()
            .unwrap_or(ConceptId(40_000 + op as u32))
    }

    /// Reconstructs a `MicroKernelRegistry` from an existing CBOR-reloaded `AssociativeMemory`.
    pub fn from_existing(mem: &AssociativeMemory, lang: &LanguageTag) -> Option<Self> {
        let mut op_to_cid = HashMap::with_capacity(VisualMicroOp::ALL.len());
        let mut cid_to_op = HashMap::with_capacity(VisualMicroOp::ALL.len());
        for &op in &VisualMicroOp::ALL {
            let cid = mem.resolve_lexeme(lang, op.label()).first()?.0;
            op_to_cid.insert(op, cid);
            cid_to_op.insert(cid, op);
        }
        Some(Self {
            op_to_cid,
            cid_to_op: Arc::new(cid_to_op),
        })
    }
}

// ---------------------------------------------------------------------------
// 3. Shared Micro-Kernel Evaluation Semantics
// ---------------------------------------------------------------------------

const DIRS_4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const DIRS_8: [(isize, isize); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
];

fn color_freq_fg(grid: &Grid, bg: u8) -> [usize; 10] {
    let mut cnt = [0usize; 10];
    for &c in &grid.cells {
        if c != bg && (c as usize) < 10 {
            cnt[c as usize] += 1;
        }
    }
    cnt
}

fn dominant_fg(grid: &Grid, bg: u8) -> u8 {
    let cnt = color_freq_fg(grid, bg);
    let mut best_c = if bg == 0 { 1u8 } else { 0u8 };
    let mut best_n = 0usize;
    for (c, &n) in cnt.iter().enumerate() {
        if c as u8 != bg && n > best_n {
            best_n = n;
            best_c = c as u8;
        }
    }
    if best_n > 0 { best_c } else { bg }
}

fn rarest_fg(grid: &Grid, bg: u8) -> u8 {
    let cnt = color_freq_fg(grid, bg);
    let mut best_c = bg;
    let mut best_n = usize::MAX;
    for (c, &n) in cnt.iter().enumerate() {
        if c as u8 != bg && n > 0 && n < best_n {
            best_n = n;
            best_c = c as u8;
        }
    }
    if best_n < usize::MAX { best_c } else { bg }
}

fn majority_neighbor_fg(grid: &Grid, bg: u8, r: usize, c: usize, dirs: &[(isize, isize)]) -> u8 {
    let mut cnt = [0usize; 10];
    for &(dr, dc) in dirs {
        let nr = r as isize + dr;
        let nc = c as isize + dc;
        if nr >= 0 && nc >= 0 && (nr as usize) < grid.height && (nc as usize) < grid.width {
            let v = grid.cells[nr as usize * grid.width + nc as usize];
            if v != bg && (v as usize) < 10 {
                cnt[v as usize] += 1;
            }
        }
    }
    let mut best_c = bg;
    let mut best_n = 0usize;
    for (col, &n) in cnt.iter().enumerate() {
        if col as u8 != bg && n > best_n {
            best_n = n;
            best_c = col as u8;
        }
    }
    if best_n > 0 { best_c } else { dominant_fg(grid, bg) }
}

fn nearest_ray_fg(grid: &Grid, bg: u8, r: usize, c: usize) -> u8 {
    let mut best_c = bg;
    let mut best_d = usize::MAX;
    for &(dr, dc) in &DIRS_4 {
        let mut nr = r as isize + dr;
        let mut nc = c as isize + dc;
        let mut d = 1usize;
        while nr >= 0 && nc >= 0 && (nr as usize) < grid.height && (nc as usize) < grid.width {
            let v = grid.cells[nr as usize * grid.width + nc as usize];
            if v != bg {
                if d < best_d {
                    best_d = d;
                    best_c = v;
                }
                break;
            }
            nr += dr;
            nc += dc;
            d += 1;
        }
    }
    if best_c != bg { best_c } else { dominant_fg(grid, bg) }
}

pub fn eval_micro_op(
    op: VisualMicroOp,
    args: &[ConceptValue],
    grids: &mut Vec<GridState>,
    masks: &mut Vec<GridMask>,
) -> Result<ConceptValue, EvalFailure> {
    let err = |m: &str| EvalFailure::HostError(m.to_string());
    let get_g = |gs: &[GridState], v: &ConceptValue| -> Option<GridState> {
        match v {
            ConceptValue::Handle { domain, id } if domain == "grid" => {
                gs.get(*id as usize).cloned()
            }
            _ => None,
        }
    };
    let get_m = |ms: &[GridMask], v: &ConceptValue| -> Option<GridMask> {
        match v {
            ConceptValue::Handle { domain, id } if domain == "mask" => {
                ms.get(*id as usize).cloned()
            }
            _ => None,
        }
    };
    let get_i = |v: &ConceptValue| -> Option<i64> {
        match v {
            ConceptValue::Int(x) => Some(*x),
            _ => None,
        }
    };
    let ins_g = |gs: &mut Vec<GridState>, g: GridState| -> ConceptValue {
        let id = gs.len() as u64;
        gs.push(g);
        ConceptValue::Handle {
            domain: "grid".to_string(),
            id,
        }
    };
    let ins_m = |ms: &mut Vec<GridMask>, m: GridMask| -> ConceptValue {
        let id = ms.len() as u64;
        ms.push(m);
        ConceptValue::Handle {
            domain: "mask".to_string(),
            id,
        }
    };

    match op {
        VisualMicroOp::MaskNonZero => {
            let [gv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 1,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("MaskNonZero expected grid"))?;
            let bits = g.current.cells.iter().map(|&c| c != g.bg).collect();
            let m = GridMask::from_bits(g.current.height, g.current.width, bits)
                .ok_or_else(|| err("invalid grid dims"))?;
            Ok(ins_m(masks, m))
        }
        VisualMicroOp::MaskColorEq => {
            let [gv, cv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 2,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("MaskColorEq expected grid"))?;
            let mode = get_i(cv).ok_or_else(|| err("MaskColorEq expected int mode"))?;
            let target = match mode {
                -1 => dominant_fg(&g.current, g.bg),
                -2 => rarest_fg(&g.current, g.bg),
                -6 => g.bg,
                0..=9 => mode as u8,
                _ => return Err(err("MaskColorEq color mode out of range")),
            };
            let bits = g.current.cells.iter().map(|&c| c == target).collect();
            let m = GridMask::from_bits(g.current.height, g.current.width, bits)
                .ok_or_else(|| err("invalid grid dims"))?;
            Ok(ins_m(masks, m))
        }
        VisualMicroOp::MaskCoordMod => {
            let [gv, axv, mv, rv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 4,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("MaskCoordMod expected grid"))?;
            let axis = get_i(axv).ok_or_else(|| err("MaskCoordMod expected axis"))?;
            let modulus = get_i(mv).ok_or_else(|| err("MaskCoordMod expected modulus"))?;
            let rem = get_i(rv).ok_or_else(|| err("MaskCoordMod expected rem"))?;
            if !(1..=8).contains(&modulus) {
                return Err(err("MaskCoordMod modulus must be 1..=8"));
            }
            let (h, w) = (g.current.height, g.current.width);
            let mut bits = vec![false; h * w];
            for r in 0..h {
                for c in 0..w {
                    if axis == 6 {
                        // Parity-symmetric grid center cell(s): 1x1 for odd dims, 2x2/1x2/2x1 for even.
                        let cr0 = h.saturating_sub(1) / 2;
                        let cr1 = h / 2;
                        let cc0 = w.saturating_sub(1) / 2;
                        let cc1 = w / 2;
                        if (cr0..=cr1).contains(&r) && (cc0..=cc1).contains(&c) {
                            bits[r * w + c] = true;
                        }
                        continue;
                    }
                    let coord = match axis {
                        0 => r as i64,
                        1 => c as i64,
                        2 => (r + c) as i64,
                        3 => (r as i64) - (c as i64),
                        4 => r.min(h.saturating_sub(1).saturating_sub(r)) as i64,
                        5 => c.min(w.saturating_sub(1).saturating_sub(c)) as i64,
                        _ => return Err(err("MaskCoordMod axis out of range")),
                    };
                    if coord.rem_euclid(modulus) == rem.rem_euclid(modulus) {
                        bits[r * w + c] = true;
                    }
                }
            }
            let m = GridMask::from_bits(h, w, bits).ok_or_else(|| err("invalid grid dims"))?;
            Ok(ins_m(masks, m))
        }
        VisualMicroOp::MaskN4Count | VisualMicroOp::MaskN8Count => {
            let [mv, minv, maxv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let m = get_m(masks, mv).ok_or_else(|| err("MaskNCount expected mask"))?;
            let min_c = get_i(minv).ok_or_else(|| err("MaskNCount expected min_cnt"))?;
            let max_c = get_i(maxv).ok_or_else(|| err("MaskNCount expected max_cnt"))?;
            let dirs: &[(isize, isize)] = if matches!(op, VisualMicroOp::MaskN4Count) {
                &DIRS_4
            } else {
                &DIRS_8
            };
            let mut bits = vec![false; m.h * m.w];
            for r in 0..m.h {
                for c in 0..m.w {
                    let mut cnt = 0i64;
                    for &(dr, dc) in dirs {
                        let nr = r as isize + dr;
                        let nc = c as isize + dc;
                        if nr >= 0 && nc >= 0 && (nr as usize) < m.h && (nc as usize) < m.w && m.bits[nr as usize * m.w + nc as usize] {
                            cnt += 1;
                        }
                    }
                    bits[r * m.w + c] = cnt >= min_c && cnt <= max_c;
                }
            }
            let out = GridMask::from_bits(m.h, m.w, bits).ok_or_else(|| err("invalid dims"))?;
            Ok(ins_m(masks, out))
        }
        VisualMicroOp::MaskRayVisible => {
            let [mv, dv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 2,
                    got: args.len(),
                });
            };
            let m = get_m(masks, mv).ok_or_else(|| err("MaskRayVisible expected mask"))?;
            let d = get_i(dv).ok_or_else(|| err("MaskRayVisible expected dir"))?;
            if !(0..=7).contains(&d) {
                return Err(err("MaskRayVisible dir must be 0..=7"));
            }
            let (dr, dc) = DIRS_8[d as usize];
            let mut bits = vec![false; m.h * m.w];
            for r in 0..m.h {
                for c in 0..m.w {
                    let mut nr = r as isize + dr;
                    let mut nc = c as isize + dc;
                    let mut seen = false;
                    while nr >= 0 && nc >= 0 && (nr as usize) < m.h && (nc as usize) < m.w {
                        if m.bits[nr as usize * m.w + nc as usize] {
                            seen = true;
                            break;
                        }
                        nr += dr;
                        nc += dc;
                    }
                    bits[r * m.w + c] = seen;
                }
            }
            let out = GridMask::from_bits(m.h, m.w, bits).ok_or_else(|| err("invalid dims"))?;
            Ok(ins_m(masks, out))
        }
        VisualMicroOp::MaskNot => {
            let [mv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 1,
                    got: args.len(),
                });
            };
            let m = get_m(masks, mv).ok_or_else(|| err("MaskNot expected mask"))?;
            let bits = m.bits.iter().map(|&b| !b).collect();
            let out = GridMask::from_bits(m.h, m.w, bits).ok_or_else(|| err("invalid dims"))?;
            Ok(ins_m(masks, out))
        }
        VisualMicroOp::MaskAnd | VisualMicroOp::MaskOr | VisualMicroOp::MaskXor => {
            let [av, bv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 2,
                    got: args.len(),
                });
            };
            let a = get_m(masks, av).ok_or_else(|| err("mask bool expected mask 1"))?;
            let b = get_m(masks, bv).ok_or_else(|| err("mask bool expected mask 2"))?;
            if a.h != b.h || a.w != b.w {
                return Err(err("mask dimension mismatch"));
            }
            let bits = a
                .bits
                .iter()
                .zip(b.bits.iter())
                .map(|(&x, &y)| match op {
                    VisualMicroOp::MaskAnd => x && y,
                    VisualMicroOp::MaskOr => x || y,
                    _ => x ^ y,
                })
                .collect();
            let out = GridMask::from_bits(a.h, a.w, bits).ok_or_else(|| err("invalid dims"))?;
            Ok(ins_m(masks, out))
        }
        VisualMicroOp::MaskShift => {
            let [mv, drv, dcv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let m = get_m(masks, mv).ok_or_else(|| err("MaskShift expected mask"))?;
            let dr = get_i(drv).ok_or_else(|| err("MaskShift expected dr"))?.clamp(-2, 2) as isize;
            let dc = get_i(dcv).ok_or_else(|| err("MaskShift expected dc"))?.clamp(-2, 2) as isize;
            let mut bits = vec![false; m.h * m.w];
            for r in 0..m.h {
                for c in 0..m.w {
                    let sr = r as isize - dr;
                    let sc = c as isize - dc;
                    if sr >= 0 && sc >= 0 && (sr as usize) < m.h && (sc as usize) < m.w {
                        bits[r * m.w + c] = m.bits[sr as usize * m.w + sc as usize];
                    }
                }
            }
            let out = GridMask::from_bits(m.h, m.w, bits).ok_or_else(|| err("invalid dims"))?;
            Ok(ins_m(masks, out))
        }
        VisualMicroOp::MaskReflect => {
            let [mv, axv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 2,
                    got: args.len(),
                });
            };
            let m = get_m(masks, mv).ok_or_else(|| err("MaskReflect expected mask"))?;
            let axis = get_i(axv).ok_or_else(|| err("MaskReflect expected axis"))?;
            let (oh, ow) = if axis == 3 { (m.w, m.h) } else { (m.h, m.w) };
            let mut bits = vec![false; oh * ow];
            for r in 0..m.h {
                for c in 0..m.w {
                    let (nr, nc) = match axis {
                        0 => (r, m.w - 1 - c),           // H-flip
                        1 => (m.h - 1 - r, c),           // V-flip
                        2 => (m.h - 1 - r, m.w - 1 - c), // Rot180
                        3 => (c, r),                     // Transpose
                        _ => return Err(err("MaskReflect axis must be 0..=3")),
                    };
                    bits[nr * ow + nc] = m.bits[r * m.w + c];
                }
            }
            let out = GridMask::from_bits(oh, ow, bits).ok_or_else(|| err("invalid dims"))?;
            Ok(ins_m(masks, out))
        }
        VisualMicroOp::MaskFloodFrom => {
            let [sv, bv, cv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let seed = get_m(masks, sv).ok_or_else(|| err("MaskFloodFrom expected seed mask"))?;
            let barrier =
                get_m(masks, bv).ok_or_else(|| err("MaskFloodFrom expected barrier mask"))?;
            let conn = get_i(cv).ok_or_else(|| err("MaskFloodFrom expected conn"))?;
            if seed.h != barrier.h || seed.w != barrier.w {
                return Err(err("MaskFloodFrom dimension mismatch"));
            }
            let dirs: &[(isize, isize)] = if conn == 8 { &DIRS_8 } else { &DIRS_4 };
            let mut visited = vec![false; seed.h * seed.w];
            let mut q = VecDeque::new();
            for r in 0..seed.h {
                for c in 0..seed.w {
                    let idx = r * seed.w + c;
                    if seed.bits[idx] && !barrier.bits[idx] {
                        visited[idx] = true;
                        q.push_back((r, c));
                    }
                }
            }
            while let Some((r, c)) = q.pop_front() {
                for &(dr, dc) in dirs {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nc >= 0 && (nr as usize) < seed.h && (nc as usize) < seed.w {
                        let idx = nr as usize * seed.w + nc as usize;
                        if !visited[idx] && !barrier.bits[idx] {
                            visited[idx] = true;
                            q.push_back((nr as usize, nc as usize));
                        }
                    }
                }
            }
            let out =
                GridMask::from_bits(seed.h, seed.w, visited).ok_or_else(|| err("invalid dims"))?;
            Ok(ins_m(masks, out))
        }
        VisualMicroOp::GridPaintMask => {
            let [gv, mv, cv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("GridPaintMask expected grid"))?;
            let m = get_m(masks, mv).ok_or_else(|| err("GridPaintMask expected mask"))?;
            let mode = get_i(cv).ok_or_else(|| err("GridPaintMask expected color_mode"))?;
            if g.current.height != m.h || g.current.width != m.w {
                return Err(err("GridPaintMask dimension mismatch"));
            }
            let dom = dominant_fg(&g.current, g.bg);
            let rar = rarest_fg(&g.current, g.bg);
            let mut next = g.current.clone();
            for r in 0..m.h {
                for c in 0..m.w {
                    let idx = r * m.w + c;
                    if m.bits[idx] {
                        let col = match mode {
                            0..=9 => mode as u8,
                            -1 => dom,
                            -2 => rar,
                            -3 => majority_neighbor_fg(&g.current, g.bg, r, c, &DIRS_4),
                            -4 => majority_neighbor_fg(&g.current, g.bg, r, c, &DIRS_8),
                            -5 => nearest_ray_fg(&g.current, g.bg, r, c),
                            -6 => g.bg,
                            _ => return Err(err("GridPaintMask invalid color_mode")),
                        };
                        next.cells[idx] = col;
                    }
                }
            }
            Ok(ins_g(
                grids,
                GridState {
                    current: next,
                    original: g.original,
                    bg: g.bg,
                },
            ))
        }
        VisualMicroOp::GridShift => {
            let [gv, drv, dcv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("GridShift expected grid"))?;
            let dr = get_i(drv).ok_or_else(|| err("GridShift expected dr"))?.clamp(-2, 2) as isize;
            let dc = get_i(dcv).ok_or_else(|| err("GridShift expected dc"))?.clamp(-2, 2) as isize;
            let (h, w) = (g.current.height, g.current.width);
            let mut cells = vec![g.bg; h * w];
            for r in 0..h {
                for c in 0..w {
                    let sr = r as isize - dr;
                    let sc = c as isize - dc;
                    if sr >= 0 && sc >= 0 && (sr as usize) < h && (sc as usize) < w {
                        cells[r * w + c] = g.current.cells[sr as usize * w + sc as usize];
                    }
                }
            }
            Ok(ins_g(
                grids,
                GridState {
                    current: Grid {
                        height: h,
                        width: w,
                        cells,
                    },
                    original: g.original,
                    bg: g.bg,
                },
            ))
        }
        VisualMicroOp::GridCompose => {
            let [bv, ov, mv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let base = get_g(grids, bv).ok_or_else(|| err("GridCompose expected base grid"))?;
            let overlay =
                get_g(grids, ov).ok_or_else(|| err("GridCompose expected overlay grid"))?;
            let m = get_m(masks, mv).ok_or_else(|| err("GridCompose expected mask"))?;
            if base.current.height != overlay.current.height
                || base.current.width != overlay.current.width
                || base.current.height != m.h
                || base.current.width != m.w
            {
                return Err(err("GridCompose dimension mismatch"));
            }
            let cells = base
                .current
                .cells
                .iter()
                .zip(overlay.current.cells.iter())
                .zip(m.bits.iter())
                .map(|((&bc, &oc), &flag)| if flag { oc } else { bc })
                .collect();
            Ok(ins_g(
                grids,
                GridState {
                    current: Grid {
                        height: base.current.height,
                        width: base.current.width,
                        cells,
                    },
                    original: base.original,
                    bg: base.bg,
                },
            ))
        }
        VisualMicroOp::MaskComponentSelect => {
            let [gv, cmv, rkv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("MaskComponentSelect expected grid"))?;
            let conn_mode =
                get_i(cmv).ok_or_else(|| err("MaskComponentSelect expected conn_mode"))?;
            let rank_key =
                get_i(rkv).ok_or_else(|| err("MaskComponentSelect expected rank_key"))?;
            let m = eval_component_select_mask(&g.current, g.bg, conn_mode, rank_key)
                .ok_or_else(|| err("MaskComponentSelect failed"))?;
            Ok(ins_m(masks, m))
        }
        VisualMicroOp::GridCropMask => {
            let [gv, mv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 2,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("GridCropMask expected grid"))?;
            let m = get_m(masks, mv).ok_or_else(|| err("GridCropMask expected mask"))?;
            let cropped = eval_crop_to_mask(&g.current, &m, g.bg)
                .ok_or_else(|| err("GridCropMask empty or mismatch"))?;
            Ok(ins_g(
                grids,
                GridState {
                    current: cropped,
                    original: g.original,
                    bg: g.bg,
                },
            ))
        }
        VisualMicroOp::GridSubgrid => {
            let [gv, modev, paramv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("GridSubgrid expected grid"))?;
            let mode = get_i(modev).ok_or_else(|| err("GridSubgrid expected mode"))?;
            let param = get_i(paramv).ok_or_else(|| err("GridSubgrid expected param"))?;
            let out = eval_grid_subgrid(&g.current, g.bg, mode, param)
                .ok_or_else(|| err("GridSubgrid invalid"))?;
            Ok(ins_g(
                grids,
                GridState {
                    current: out,
                    original: g.original,
                    bg: g.bg,
                },
            ))
        }
        VisualMicroOp::GridResample => {
            let [gv, modev, factorv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("GridResample expected grid"))?;
            let mode = get_i(modev).ok_or_else(|| err("GridResample expected mode"))?;
            let factor = get_i(factorv).ok_or_else(|| err("GridResample expected factor"))?;
            let out = eval_grid_resample(&g.current, g.bg, mode, factor)
                .ok_or_else(|| err("GridResample invalid"))?;
            Ok(ins_g(
                grids,
                GridState {
                    current: out,
                    original: g.original,
                    bg: g.bg,
                },
            ))
        }
        VisualMicroOp::GridSlideMask => {
            let [gv, mv, dmv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("GridSlideMask expected grid"))?;
            let m = get_m(masks, mv).ok_or_else(|| err("GridSlideMask expected mask"))?;
            let dm = get_i(dmv).ok_or_else(|| err("GridSlideMask expected dir_and_mode"))?;
            let out = eval_grid_slide_mask(&g.current, &m, g.bg, dm)
                .ok_or_else(|| err("GridSlideMask invalid"))?;
            Ok(ins_g(
                grids,
                GridState {
                    current: out,
                    original: g.original,
                    bg: g.bg,
                },
            ))
        }
        VisualMicroOp::MaskRayCast => {
            let [sv, ov, dv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let seed = get_m(masks, sv).ok_or_else(|| err("MaskRayCast expected seed mask"))?;
            let obs = get_m(masks, ov).ok_or_else(|| err("MaskRayCast expected obstacle mask"))?;
            let dir_mode = get_i(dv).ok_or_else(|| err("MaskRayCast expected dir_mode"))?;
            let out = eval_mask_ray_cast(&seed, &obs, dir_mode)
                .ok_or_else(|| err("MaskRayCast invalid"))?;
            Ok(ins_m(masks, out))
        }
        VisualMicroOp::MaskSymmetryAxis => {
            let [mv, av] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 2,
                    got: args.len(),
                });
            };
            let m = get_m(masks, mv).ok_or_else(|| err("MaskSymmetryAxis expected mask"))?;
            let axis_mode = get_i(av).ok_or_else(|| err("MaskSymmetryAxis expected axis_mode"))?;
            let out = eval_mask_symmetry_axis(&m, axis_mode)
                .ok_or_else(|| err("MaskSymmetryAxis invalid"))?;
            Ok(ins_m(masks, out))
        }
        VisualMicroOp::GridPeriodicTile => {
            let [gv, mv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 2,
                    got: args.len(),
                });
            };
            let g = get_g(grids, gv).ok_or_else(|| err("GridPeriodicTile expected grid"))?;
            let mode = get_i(mv).ok_or_else(|| err("GridPeriodicTile expected mode"))?;
            let out = eval_grid_periodic_tile(&g.current, g.bg, mode)
                .ok_or_else(|| err("GridPeriodicTile invalid"))?;
            Ok(ins_g(
                grids,
                GridState {
                    current: out,
                    original: g.original,
                    bg: g.bg,
                },
            ))
        }
        VisualMicroOp::MaskSpatialRelation => {
            let [av, bv, rv] = args else {
                return Err(EvalFailure::ArityMismatch {
                    expected: 3,
                    got: args.len(),
                });
            };
            let ma = get_m(masks, av).ok_or_else(|| err("MaskSpatialRelation expected mask_a"))?;
            let mb = get_m(masks, bv).ok_or_else(|| err("MaskSpatialRelation expected mask_b"))?;
            let rel_mode = get_i(rv).ok_or_else(|| err("MaskSpatialRelation expected rel_mode"))?;
            let out = eval_mask_spatial_relation(&ma, &mb, rel_mode)
                .ok_or_else(|| err("MaskSpatialRelation invalid"))?;
            Ok(ins_m(masks, out))
        }
    }
}

#[derive(Clone)]
struct MicroComp {
    cells: Vec<(usize, usize)>,
    color: u8,
    min_r: usize,
    max_r: usize,
    min_c: usize,
    max_c: usize,
    is_rect: bool,
    has_hole: bool,
}

fn extract_micro_components(g: &Grid, bg: u8, conn_mode: i64) -> Vec<MicroComp> {
    let (h, w) = (g.height, g.width);
    let same_col = conn_mode == 0 || conn_mode == 1;
    let diag = conn_mode == 1 || conn_mode == 3;
    let dirs: &[(isize, isize)] = if diag {
        &[(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    } else {
        &[(-1, 0), (1, 0), (0, -1), (0, 1)]
    };
    let mut vis = vec![false; h * w];
    let mut comps = Vec::new();
    let mut q = VecDeque::new();
    for r in 0..h {
        for c in 0..w {
            let idx = r * w + c;
            let col = g.cells[idx];
            if vis[idx] || col == bg {
                continue;
            }
            vis[idx] = true;
            q.clear();
            q.push_back((r, c));
            let mut cells = Vec::new();
            let (mut min_r, mut max_r, mut min_c, mut max_c) = (r, r, c, c);
            while let Some((cr, cc)) = q.pop_front() {
                cells.push((cr, cc));
                min_r = min_r.min(cr);
                max_r = max_r.max(cr);
                min_c = min_c.min(cc);
                max_c = max_c.max(cc);
                for &(dr, dc) in dirs {
                    let nr = cr as isize + dr;
                    let nc = cc as isize + dc;
                    if nr < 0 || nc < 0 || (nr as usize) >= h || (nc as usize) >= w {
                        continue;
                    }
                    let (ur, uc) = (nr as usize, nc as usize);
                    let nidx = ur * w + uc;
                    let ncol = g.cells[nidx];
                    if !vis[nidx] && ncol != bg && (!same_col || ncol == col) {
                        vis[nidx] = true;
                        q.push_back((ur, uc));
                    }
                }
            }
            let bh = max_r - min_r + 1;
            let bw = max_c - min_c + 1;
            let is_rect = cells.len() == bh * bw;
            let has_hole = if is_rect || bh < 3 || bw < 3 {
                false
            } else {
                let mut occ = vec![false; bh * bw];
                let mut reach = vec![false; bh * bw];
                for &(cr, cc) in &cells {
                    occ[(cr - min_r) * bw + (cc - min_c)] = true;
                }
                let mut bq = VecDeque::new();
                for lr in 0..bh {
                    for lc in 0..bw {
                        if (lr == 0 || lc == 0 || lr + 1 == bh || lc + 1 == bw)
                            && !occ[lr * bw + lc]
                        {
                            reach[lr * bw + lc] = true;
                            bq.push_back((lr, lc));
                        }
                    }
                }
                while let Some((lr, lc)) = bq.pop_front() {
                    for &(dr, dc) in &[(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let nr = lr as isize + dr;
                        let nc = lc as isize + dc;
                        if nr >= 0 && nc >= 0 && (nr as usize) < bh && (nc as usize) < bw {
                            let ni = nr as usize * bw + nc as usize;
                            if !occ[ni] && !reach[ni] {
                                reach[ni] = true;
                                bq.push_back((nr as usize, nc as usize));
                            }
                        }
                    }
                }
                (0..bh * bw).any(|i| !occ[i] && !reach[i])
            };
            comps.push(MicroComp {
                cells,
                color: col,
                min_r,
                max_r,
                min_c,
                max_c,
                is_rect,
                has_hole,
            });
        }
    }
    comps
}

fn eval_component_select_mask(g: &Grid, bg: u8, conn_mode: i64, rank_key: i64) -> Option<GridMask> {
    let (h, w) = (g.height, g.width);
    let mut bits = vec![false; h * w];
    let comps = extract_micro_components(g, bg, conn_mode);
    if comps.is_empty() {
        return GridMask::from_bits(h, w, bits);
    }
    let mark = |bits: &mut [bool], c: &MicroComp| {
        for &(r, col) in &c.cells {
            bits[r * w + col] = true;
        }
    };
    match rank_key {
        0 => {
            if let Some(mx) = comps.iter().map(|c| c.cells.len()).max() {
                for c in comps.iter().filter(|c| c.cells.len() == mx) {
                    mark(&mut bits, c);
                }
            }
        }
        1 => {
            if let Some(mn) = comps.iter().map(|c| c.cells.len()).min() {
                for c in comps.iter().filter(|c| c.cells.len() == mn) {
                    mark(&mut bits, c);
                }
            }
        }
        2 => {
            let mut cnt = [0usize; 10];
            for c in &comps {
                if (c.color as usize) < 10 {
                    cnt[c.color as usize] += 1;
                }
            }
            let min_c = comps
                .iter()
                .filter(|c| (c.color as usize) < 10)
                .map(|c| cnt[c.color as usize])
                .min()
                .unwrap_or(0);
            for c in comps
                .iter()
                .filter(|c| (c.color as usize) < 10 && cnt[c.color as usize] == min_c)
            {
                mark(&mut bits, c);
            }
        }
        3 => {
            let mut acnt: HashMap<usize, usize> = HashMap::new();
            for c in &comps {
                *acnt.entry(c.cells.len()).or_insert(0) += 1;
            }
            let min_f = acnt.values().copied().min().unwrap_or(0);
            if min_f < comps.len() {
                for c in comps.iter().filter(|c| acnt.get(&c.cells.len()) == Some(&min_f)) {
                    mark(&mut bits, c);
                }
            }
        }
        4 => {
            if let Some(v) = comps.iter().map(|c| c.min_r).min() {
                for c in comps.iter().filter(|c| c.min_r == v) {
                    mark(&mut bits, c);
                }
            }
        }
        5 => {
            if let Some(v) = comps.iter().map(|c| c.max_r).max() {
                for c in comps.iter().filter(|c| c.max_r == v) {
                    mark(&mut bits, c);
                }
            }
        }
        6 => {
            if let Some(v) = comps.iter().map(|c| c.min_c).min() {
                for c in comps.iter().filter(|c| c.min_c == v) {
                    mark(&mut bits, c);
                }
            }
        }
        7 => {
            if let Some(v) = comps.iter().map(|c| c.max_c).max() {
                for c in comps.iter().filter(|c| c.max_c == v) {
                    mark(&mut bits, c);
                }
            }
        }
        8 => {
            let gr = (h as f32 - 1.0) * 0.5;
            let gc = (w as f32 - 1.0) * 0.5;
            if let Some(best) = comps.iter().min_by(|a, b| {
                let da = ((a.min_r + a.max_r) as f32 * 0.5 - gr).powi(2)
                    + ((a.min_c + a.max_c) as f32 * 0.5 - gc).powi(2);
                let db = ((b.min_r + b.max_r) as f32 * 0.5 - gr).powi(2)
                    + ((b.min_c + b.max_c) as f32 * 0.5 - gc).powi(2);
                da.partial_cmp(&db).unwrap_or(Ordering::Equal)
            }) {
                mark(&mut bits, best);
            }
        }
        9 => {
            for c in comps.iter().filter(|c| c.has_hole) {
                mark(&mut bits, c);
            }
        }
        10 => {
            for c in comps.iter().filter(|c| !c.is_rect) {
                mark(&mut bits, c);
            }
        }
        11 => {
            for c in comps.iter().filter(|c| c.is_rect) {
                mark(&mut bits, c);
            }
        }
        12 => {
            for c in comps.iter().filter(|c| c.cells.len() >= 2) {
                mark(&mut bits, c);
            }
        }
        13 => {
            // Strictly inside another component's bounding box (InsideOutside).
            for (i, c) in comps.iter().enumerate() {
                let inside = comps.iter().enumerate().any(|(j, o)| {
                    j != i
                        && o.min_r < c.min_r
                        && o.max_r > c.max_r
                        && o.min_c < c.min_c
                        && o.max_c > c.max_c
                });
                if inside {
                    mark(&mut bits, c);
                }
            }
        }
        14 => {
            // Outer / unenclosed components.
            for (i, c) in comps.iter().enumerate() {
                let inside = comps.iter().enumerate().any(|(j, o)| {
                    j != i
                        && o.min_r < c.min_r
                        && o.max_r > c.max_r
                        && o.min_c < c.min_c
                        && o.max_c > c.max_c
                });
                if !inside {
                    mark(&mut bits, c);
                }
            }
        }
        15 | 16 => {
            // Unique (15) or repeated (16) normalized shape signature.
            let norm_sig = |c: &MicroComp| -> Vec<(usize, usize)> {
                let mut pts: Vec<(usize, usize)> = c
                    .cells
                    .iter()
                    .map(|&(r, col)| (r - c.min_r, col - c.min_c))
                    .collect();
                pts.sort_unstable();
                pts
            };
            let sigs: Vec<Vec<(usize, usize)>> = comps.iter().map(norm_sig).collect();
            let mut cnts: HashMap<Vec<(usize, usize)>, usize> = HashMap::new();
            for s in &sigs {
                *cnts.entry(s.clone()).or_insert(0) += 1;
            }
            for (c, s) in comps.iter().zip(&sigs) {
                let f = cnts.get(s).copied().unwrap_or(0);
                if (rank_key == 15 && f == 1) || (rank_key == 16 && f >= 2) {
                    mark(&mut bits, c);
                }
            }
        }
        17 => {
            // Horizontal-aspect components (bw > bh).
            for c in comps
                .iter()
                .filter(|c| (c.max_c - c.min_c) > (c.max_r - c.min_r))
            {
                mark(&mut bits, c);
            }
        }
        18 => {
            // Vertical-aspect components (bh > bw).
            for c in comps
                .iter()
                .filter(|c| (c.max_r - c.min_r) > (c.max_c - c.min_c))
            {
                mark(&mut bits, c);
            }
        }
        19 => {
            // 2nd-largest component area.
            let mut areas: Vec<usize> = comps.iter().map(|c| c.cells.len()).collect();
            areas.sort_unstable();
            areas.dedup();
            if areas.len() >= 2 {
                let second = areas[areas.len() - 2];
                for c in comps.iter().filter(|c| c.cells.len() == second) {
                    mark(&mut bits, c);
                }
            }
        }
        20 => {
            // Interior bbox cells of hollow components.
            for c in comps.iter().filter(|c| c.has_hole) {
                for r in (c.min_r + 1)..c.max_r {
                    for col in (c.min_c + 1)..c.max_c {
                        bits[r * w + col] = true;
                    }
                }
            }
        }
        21 => {
            // Per-component parity-symmetric geometric center cell(s).
            for c in &comps {
                let cr0 = (c.min_r + c.max_r) / 2;
                let cr1 = (c.min_r + c.max_r).div_ceil(2);
                let cc0 = (c.min_c + c.max_c) / 2;
                let cc1 = (c.min_c + c.max_c).div_ceil(2);
                for r in cr0..=cr1 {
                    for col in cc0..=cc1 {
                        if r < h && col < w {
                            bits[r * w + col] = true;
                        }
                    }
                }
            }
        }
        22 => {
            // Solid components without enclosed holes.
            for c in comps.iter().filter(|c| !c.has_hole) {
                mark(&mut bits, c);
            }
        }
        23 | 24 => {
            // Morphological 2x2 foreground opening: cells in any solid 2x2 block (23)
            // vs 1px barnacles / isolated speckles outside any 2x2 block (24).
            let same_col = conn_mode == 1 || conn_mode == 3;
            let mut in_2x2 = vec![false; h * w];
            for r in 0..h.saturating_sub(1) {
                for col in 0..w.saturating_sub(1) {
                    let c0 = g.cells[r * w + col];
                    let c1 = g.cells[r * w + col + 1];
                    let c2 = g.cells[(r + 1) * w + col];
                    let c3 = g.cells[(r + 1) * w + col + 1];
                    let ok = c0 != bg
                        && c1 != bg
                        && c2 != bg
                        && c3 != bg
                        && (!same_col || (c0 == c1 && c0 == c2 && c0 == c3));
                    if ok {
                        in_2x2[r * w + col] = true;
                        in_2x2[r * w + col + 1] = true;
                        in_2x2[(r + 1) * w + col] = true;
                        in_2x2[(r + 1) * w + col + 1] = true;
                    }
                }
            }
            for i in 0..(h * w) {
                bits[i] = if rank_key == 23 {
                    in_2x2[i]
                } else {
                    g.cells[i] != bg && !in_2x2[i]
                };
            }
        }
        _ => {
            for c in comps.iter().filter(|c| c.cells.len() >= 2) {
                mark(&mut bits, c);
            }
        }
    }
    GridMask::from_bits(h, w, bits)
}

fn eval_crop_to_mask(g: &Grid, m: &GridMask, _bg: u8) -> Option<Grid> {
    if g.height != m.h || g.width != m.w {
        return None;
    }
    let (mut min_r, mut max_r, mut min_c, mut max_c) = (m.h, 0usize, m.w, 0usize);
    let mut any = false;
    for r in 0..m.h {
        for c in 0..m.w {
            if m.bits[r * m.w + c] {
                any = true;
                min_r = min_r.min(r);
                max_r = max_r.max(r);
                min_c = min_c.min(c);
                max_c = max_c.max(c);
            }
        }
    }
    if !any {
        return None;
    }
    let nh = max_r - min_r + 1;
    let nw = max_c - min_c + 1;
    let mut cells = Vec::with_capacity(nh * nw);
    for r in min_r..=max_r {
        for c in min_c..=max_c {
            cells.push(g.cells[r * g.width + c]);
        }
    }
    Some(Grid {
        height: nh,
        width: nw,
        cells,
    })
}

fn dom_fg_color(g: &Grid, bg: u8) -> u8 {
    let mut cnt = [0usize; 10];
    for &c in &g.cells {
        if c != bg && (c as usize) < 10 {
            cnt[c as usize] += 1;
        }
    }
    cnt.iter()
        .enumerate()
        .max_by_key(|&(_, &v)| v)
        .map(|(i, &v)| if v > 0 { i as u8 } else { 1 })
        .unwrap_or(1)
}

fn split_spans(len: usize, seps: &[usize]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0usize;
    for &s in seps {
        if s > start {
            spans.push((start, s));
        }
        start = s + 1;
    }
    if start < len {
        spans.push((start, len));
    }
    spans
}

fn eval_grid_subgrid(g: &Grid, bg: u8, mode: i64, param: i64) -> Option<Grid> {
    let (h, w) = (g.height, g.width);
    match mode {
        0 => {
            if param == 4 {
                // Parity-symmetric grid center subgrid (1x1, 1x2, 2x1, or 2x2).
                let cr0 = h.saturating_sub(1) / 2;
                let cr1 = h / 2;
                let cc0 = w.saturating_sub(1) / 2;
                let cc1 = w / 2;
                let ph = cr1 - cr0 + 1;
                let pw = cc1 - cc0 + 1;
                let mut cells = Vec::with_capacity(ph * pw);
                for r in cr0..=cr1 {
                    for c in cc0..=cc1 {
                        cells.push(g.cells[r * w + c]);
                    }
                }
                return Some(Grid {
                    height: ph,
                    width: pw,
                    cells,
                });
            }
            // Auto-detect uniform full-span divider lines (row or col of a single color != bg).
            let mut h_seps = Vec::new();
            for r in 1..h.saturating_sub(1) {
                let c0 = g.cells[r * w];
                if c0 != bg && (1..w).all(|c| g.cells[r * w + c] == c0) {
                    h_seps.push(r);
                }
            }
            let mut v_seps = Vec::new();
            for c in 1..w.saturating_sub(1) {
                let c0 = g.cells[c];
                if c0 != bg && (1..h).all(|r| g.cells[r * w + c] == c0) {
                    v_seps.push(c);
                }
            }
            if h_seps.is_empty() && v_seps.is_empty() {
                return None;
            }
            let rsp = split_spans(h, &h_seps);
            let csp = split_spans(w, &v_seps);
            let mut panels = Vec::new();
            for &(r0, r1) in &rsp {
                for &(c0, c1) in &csp {
                    let ph = r1 - r0;
                    let pw = c1 - c0;
                    let mut cells = Vec::with_capacity(ph * pw);
                    for r in r0..r1 {
                        for c in c0..c1 {
                            cells.push(g.cells[r * w + c]);
                        }
                    }
                    panels.push(Grid {
                        height: ph,
                        width: pw,
                        cells,
                    });
                }
            }
            if panels.is_empty() {
                return None;
            }
            match param {
                -1 => panels
                    .into_iter()
                    .max_by_key(|p| p.cells.iter().filter(|&&c| c != bg).count()),
                -2 => panels
                    .into_iter()
                    .min_by_key(|p| p.cells.iter().filter(|&&c| c != bg).count()),
                k if k >= 0 => panels.into_iter().nth(k as usize),
                _ => None,
            }
        }
        1 => {
            // Half-panel boolean/overlay combination:
            // param / 4: 0 = auto (H if h>=w && h even else W), 1 = top/bottom, 2 = left/right.
            let axis = match param / 4 {
                1 => 0,
                2 => 1,
                _ => {
                    if h >= w && h % 2 == 0 {
                        0
                    } else {
                        1
                    }
                }
            };
            let op = param.rem_euclid(4);
            let (p1, p2, ph, pw) = if axis == 0 && h >= 2 {
                let half = h / 2;
                let off = if h % 2 == 1 { half + 1 } else { half };
                (
                    g.cells[..half * w].to_vec(),
                    g.cells[off * w..(off + half) * w].to_vec(),
                    half,
                    w,
                )
            } else if axis == 1 && w >= 2 {
                let half = w / 2;
                let off = if w % 2 == 1 { half + 1 } else { half };
                let mut a = Vec::with_capacity(h * half);
                let mut b = Vec::with_capacity(h * half);
                for r in 0..h {
                    for c in 0..half {
                        a.push(g.cells[r * w + c]);
                        b.push(g.cells[r * w + off + c]);
                    }
                }
                (a, b, h, half)
            } else {
                return None;
            };
            let dom = dom_fg_color(g, bg);
            let cells = p1
                .into_iter()
                .zip(p2)
                .map(|(a, b)| {
                    let fa = a != bg;
                    let fb = b != bg;
                    match op {
                        0 => {
                            if fa {
                                a
                            } else {
                                b
                            }
                        }
                        1 => {
                            if fa && fb {
                                dom
                            } else {
                                bg
                            }
                        }
                        2 => {
                            if fa ^ fb {
                                dom
                            } else {
                                bg
                            }
                        }
                        _ => {
                            if !fa && !fb {
                                dom
                            } else {
                                bg
                            }
                        }
                    }
                })
                .collect();
            Some(Grid {
                height: ph,
                width: pw,
                cells,
            })
        }
        2 => {
            // Tiling / mirror-tiling / Kronecker fractal.
            match param {
                0 => {
                    let (nh, nw) = (h * 2, w * 2);
                    if nh > MAX_GRID_DIM || nw > MAX_GRID_DIM {
                        return None;
                    }
                    let mut cells = vec![bg; nh * nw];
                    for r in 0..nh {
                        for c in 0..nw {
                            cells[r * nw + c] = g.cells[(r % h) * w + (c % w)];
                        }
                    }
                    Some(Grid {
                        height: nh,
                        width: nw,
                        cells,
                    })
                }
                1 => {
                    let (nh, nw) = (h * 2, w * 2);
                    if nh > MAX_GRID_DIM || nw > MAX_GRID_DIM {
                        return None;
                    }
                    let mut cells = vec![bg; nh * nw];
                    for r in 0..h {
                        for c in 0..w {
                            let v = g.cells[r * w + c];
                            cells[r * nw + c] = v;
                            cells[r * nw + (nw - 1 - c)] = v;
                            cells[(nh - 1 - r) * nw + c] = v;
                            cells[(nh - 1 - r) * nw + (nw - 1 - c)] = v;
                        }
                    }
                    Some(Grid {
                        height: nh,
                        width: nw,
                        cells,
                    })
                }
                2 => {
                    let nw = w * 2;
                    if nw > MAX_GRID_DIM {
                        return None;
                    }
                    let mut cells = vec![bg; h * nw];
                    for r in 0..h {
                        for c in 0..w {
                            let v = g.cells[r * w + c];
                            cells[r * nw + c] = v;
                            cells[r * nw + (nw - 1 - c)] = v;
                        }
                    }
                    Some(Grid {
                        height: h,
                        width: nw,
                        cells,
                    })
                }
                3 => {
                    let nh = h * 2;
                    if nh > MAX_GRID_DIM {
                        return None;
                    }
                    let mut cells = vec![bg; nh * w];
                    for r in 0..h {
                        for c in 0..w {
                            let v = g.cells[r * w + c];
                            cells[r * w + c] = v;
                            cells[(nh - 1 - r) * w + c] = v;
                        }
                    }
                    Some(Grid {
                        height: nh,
                        width: w,
                        cells,
                    })
                }
                4 => {
                    let (nh, nw) = (h * h, w * w);
                    if nh > MAX_GRID_DIM || nw > MAX_GRID_DIM {
                        return None;
                    }
                    let mut cells = vec![bg; nh * nw];
                    for br in 0..h {
                        for bc in 0..w {
                            if g.cells[br * w + bc] == bg {
                                continue;
                            }
                            for r in 0..h {
                                for c in 0..w {
                                    cells[(br * h + r) * nw + (bc * w + c)] = g.cells[r * w + c];
                                }
                            }
                        }
                    }
                    Some(Grid {
                        height: nh,
                        width: nw,
                        cells,
                    })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn eval_grid_resample(g: &Grid, bg: u8, mode: i64, factor: i64) -> Option<Grid> {
    let (h, w) = (g.height, g.width);
    match mode {
        0 => {
            let (fy, fx) = match factor {
                2 => (2, 2),
                3 => (3, 3),
                4 => (1, 2),
                5 => (2, 1),
                _ => return None,
            };
            let (nh, nw) = (h * fy, w * fx);
            if nh > MAX_GRID_DIM || nw > MAX_GRID_DIM {
                return None;
            }
            let mut cells = vec![bg; nh * nw];
            for r in 0..nh {
                for c in 0..nw {
                    cells[r * nw + c] = g.cells[(r / fy) * w + (c / fx)];
                }
            }
            Some(Grid {
                height: nh,
                width: nw,
                cells,
            })
        }
        1 => {
            let f = if factor == 0 {
                // Auto-detect uniform block factor (try 2, 3, 4).
                let mut found = None;
                for k in [2usize, 3, 4] {
                    if h % k == 0 && w % k == 0 && h / k >= 1 && w / k >= 1 {
                        let ok = (0..(h / k)).all(|br| {
                            (0..(w / k)).all(|bc| {
                                let c0 = g.cells[(br * k) * w + bc * k];
                                (0..k).all(|dr| {
                                    (0..k).all(|dc| {
                                        g.cells[(br * k + dr) * w + bc * k + dc] == c0
                                    })
                                })
                            })
                        });
                        if ok {
                            found = Some(k);
                            break;
                        }
                    }
                }
                found?
            } else {
                factor as usize
            };
            if f < 2 || h % f != 0 || w % f != 0 {
                return None;
            }
            let (nh, nw) = (h / f, w / f);
            let mut cells = Vec::with_capacity(nh * nw);
            for br in 0..nh {
                for bc in 0..nw {
                    let mut cnt = [0usize; 10];
                    for dr in 0..f {
                        for dc in 0..f {
                            let c = g.cells[(br * f + dr) * w + bc * f + dc];
                            if (c as usize) < 10 {
                                cnt[c as usize] += 1;
                            }
                        }
                    }
                    let maj = cnt
                        .iter()
                        .enumerate()
                        .max_by_key(|&(col, &v)| (v, usize::from(col as u8 != bg)))
                        .map(|(col, _)| col as u8)
                        .unwrap_or(bg);
                    cells.push(maj);
                }
            }
            Some(Grid {
                height: nh,
                width: nw,
                cells,
            })
        }
        2 => match factor {
            0 => {
                let comps = extract_micro_components(g, bg, 2);
                let n = comps.len().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: 1,
                    width: n,
                    cells: vec![dom; n],
                })
            }
            1 => {
                let mut cnt = [0usize; 10];
                for &c in &g.cells {
                    if c != bg && (c as usize) < 10 {
                        cnt[c as usize] += 1;
                    }
                }
                let mut cols: Vec<(usize, u8)> = cnt
                    .iter()
                    .enumerate()
                    .filter(|&(c, &v)| c as u8 != bg && v > 0)
                    .map(|(c, &v)| (v, c as u8))
                    .collect();
                cols.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                if cols.is_empty() {
                    return None;
                }
                let n = cols.len().min(MAX_GRID_DIM);
                Some(Grid {
                    height: 1,
                    width: n,
                    cells: cols.into_iter().take(n).map(|(_, c)| c).collect(),
                })
            }
            2 => {
                let keep_r: Vec<usize> = (0..h)
                    .filter(|&r| (0..w).any(|c| g.cells[r * w + c] != bg))
                    .collect();
                let keep_c: Vec<usize> = (0..w)
                    .filter(|&c| (0..h).any(|r| g.cells[r * w + c] != bg))
                    .collect();
                if keep_r.is_empty() || keep_c.is_empty() {
                    return None;
                }
                let mut cells = Vec::with_capacity(keep_r.len() * keep_c.len());
                for &r in &keep_r {
                    for &c in &keep_c {
                        cells.push(g.cells[r * w + c]);
                    }
                }
                Some(Grid {
                    height: keep_r.len(),
                    width: keep_c.len(),
                    cells,
                })
            }
            3 => {
                let n = extract_micro_components(g, bg, 2).len().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: n,
                    width: 1,
                    cells: vec![dom; n],
                })
            }
            4 => {
                let n = extract_micro_components(g, bg, 0).len().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: 1,
                    width: n,
                    cells: vec![dom; n],
                })
            }
            5 => {
                let n = extract_micro_components(g, bg, 0).len().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: n,
                    width: 1,
                    cells: vec![dom; n],
                })
            }
            6 => {
                let n = extract_micro_components(g, bg, 3).len().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: 1,
                    width: n,
                    cells: vec![dom; n],
                })
            }
            7 => {
                let n = extract_micro_components(g, bg, 2).len().min(h * w);
                let dom = dom_fg_color(g, bg);
                let mut cells = vec![bg; h * w];
                for dst in cells.iter_mut().take(n) {
                    *dst = dom;
                }
                Some(Grid {
                    height: h,
                    width: w,
                    cells,
                })
            }
            8 => {
                // 1x1 dominant non-bg color swatch.
                if !g.cells.iter().any(|&c| c != bg) {
                    return None;
                }
                Some(Grid {
                    height: 1,
                    width: 1,
                    cells: vec![dom_fg_color(g, bg)],
                })
            }
            9 => {
                // 1x1 exact center cell.
                if h == 0 || w == 0 {
                    return None;
                }
                Some(Grid {
                    height: 1,
                    width: 1,
                    cells: vec![g.cells[(h / 2) * w + (w / 2)]],
                })
            }
            10..=40 => {
                // Fixed-width 1 x fw 8-conn component count bar.
                let fw = (factor - 10) as usize;
                if fw == 0 || fw > MAX_GRID_DIM {
                    return None;
                }
                let n = extract_micro_components(g, bg, 2).len().min(fw);
                let dom = dom_fg_color(g, bg);
                let mut cells = vec![bg; fw];
                for dst in cells.iter_mut().take(n) {
                    *dst = dom;
                }
                Some(Grid {
                    height: 1,
                    width: fw,
                    cells,
                })
            }
            41 => {
                // Variable n x 1 same-color 8-conn component count bar.
                let n = extract_micro_components(g, bg, 3).len().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: n,
                    width: 1,
                    cells: vec![dom; n],
                })
            }
            42 => {
                // Variable 1 x n same-color 4-conn component count bar.
                let n = extract_micro_components(g, bg, 1).len().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: 1,
                    width: n,
                    cells: vec![dom; n],
                })
            }
            43 => {
                // Variable n x 1 same-color 4-conn component count bar.
                let n = extract_micro_components(g, bg, 1).len().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: n,
                    width: 1,
                    cells: vec![dom; n],
                })
            }
            44 => {
                // Variable 1 x n_px non-bg pixel count bar.
                let n = g.cells.iter().filter(|&&c| c != bg).count().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: 1,
                    width: n,
                    cells: vec![dom; n],
                })
            }
            45 => {
                // Variable n_px x 1 non-bg pixel count bar.
                let n = g.cells.iter().filter(|&&c| c != bg).count().clamp(1, MAX_GRID_DIM);
                let dom = dom_fg_color(g, bg);
                Some(Grid {
                    height: n,
                    width: 1,
                    cells: vec![dom; n],
                })
            }
            100..=130 => {
                // Fixed-height fh x 1 8-conn component count bar.
                let fh = (factor - 100) as usize;
                if fh == 0 || fh > MAX_GRID_DIM {
                    return None;
                }
                let n = extract_micro_components(g, bg, 2).len().min(fh);
                let dom = dom_fg_color(g, bg);
                let mut cells = vec![bg; fh];
                for dst in cells.iter_mut().take(n) {
                    *dst = dom;
                }
                Some(Grid {
                    height: fh,
                    width: 1,
                    cells,
                })
            }
            200..=230 => {
                // Fixed-width 1 x fw 4-conn component count bar.
                let fw = (factor - 200) as usize;
                if fw == 0 || fw > MAX_GRID_DIM {
                    return None;
                }
                let n = extract_micro_components(g, bg, 0).len().min(fw);
                let dom = dom_fg_color(g, bg);
                let mut cells = vec![bg; fw];
                for dst in cells.iter_mut().take(n) {
                    *dst = dom;
                }
                Some(Grid {
                    height: 1,
                    width: fw,
                    cells,
                })
            }
            300..=330 => {
                // Fixed-width 1 x fw same-color 8-conn component count bar.
                let fw = (factor - 300) as usize;
                if fw == 0 || fw > MAX_GRID_DIM {
                    return None;
                }
                let n = extract_micro_components(g, bg, 3).len().min(fw);
                let dom = dom_fg_color(g, bg);
                let mut cells = vec![bg; fw];
                for dst in cells.iter_mut().take(n) {
                    *dst = dom;
                }
                Some(Grid {
                    height: 1,
                    width: fw,
                    cells,
                })
            }
            _ => None,
        },
        _ => None,
    }
}

fn eval_grid_slide_mask(g: &Grid, m: &GridMask, bg: u8, dir_and_mode: i64) -> Option<Grid> {
    if g.height != m.h || g.width != m.w {
        return None;
    }
    let (h, w) = (g.height, g.width);
    if dir_and_mode == 12 {
        // Translate selected mask's bbox center to grid center (parity-safe).
        let sel: Vec<(usize, usize, u8)> = (0..h)
            .flat_map(|r| (0..w).map(move |c| (r, c)))
            .filter(|&(r, c)| m.bits[r * w + c] && g.cells[r * w + c] != bg)
            .map(|(r, c)| (r, c, g.cells[r * w + c]))
            .collect();
        if sel.is_empty() {
            return Some(g.clone());
        }
        let min_r = sel.iter().map(|x| x.0).min()?;
        let max_r = sel.iter().map(|x| x.0).max()?;
        let min_c = sel.iter().map(|x| x.1).min()?;
        let max_c = sel.iter().map(|x| x.1).max()?;
        let bh = max_r - min_r + 1;
        let bw = max_c - min_c + 1;
        let target_r = h.saturating_sub(bh) / 2;
        let target_c = w.saturating_sub(bw) / 2;
        let mut cells = g.cells.clone();
        for &(r, c, _) in &sel {
            cells[r * w + c] = bg;
        }
        for &(r, c, col) in &sel {
            let nr = target_r + (r - min_r);
            let nc = target_c + (c - min_c);
            if nr < h && nc < w {
                cells[nr * w + nc] = col;
            }
        }
        return Some(Grid {
            height: h,
            width: w,
            cells,
        });
    }
    if (13..=16).contains(&dir_and_mode) {
        // Per-component rigid gravity slide sorted front-to-back along (dr, dc).
        // Build masked grid strictly over cells where `m` is true so unselected touching shapes
        // never merge into the moving component!
        let (dr, dc): (isize, isize) = match dir_and_mode - 13 {
            0 => (-1, 0),
            1 => (1, 0),
            2 => (0, -1),
            _ => (0, 1),
        };
        let masked_cells: Vec<u8> = g
            .cells
            .iter()
            .zip(&m.bits)
            .map(|(&c, &flag)| if flag { c } else { bg })
            .collect();
        let masked_g = Grid {
            height: h,
            width: w,
            cells: masked_cells,
        };
        let mut all_comps = extract_micro_components(&masked_g, bg, 0);
        if all_comps.is_empty() {
            return Some(g.clone());
        }
        let mut working = g.cells.clone();
        for comp in &all_comps {
            for &(r, col) in &comp.cells {
                working[r * w + col] = bg;
            }
        }
        all_comps.sort_by_key(|c| match (dr, dc) {
            (-1, 0) => (c.min_r as isize, c.min_c as isize),
            (1, 0) => (-(c.max_r as isize), c.min_c as isize),
            (0, -1) => (c.min_c as isize, c.min_r as isize),
            _ => (-(c.max_c as isize), c.min_r as isize),
        });
        for comp in &all_comps {
            let mut steps = 0isize;
            'slide: loop {
                let ns = steps + 1;
                for &(r, col) in &comp.cells {
                    let nr = r as isize + dr * ns;
                    let nc = col as isize + dc * ns;
                    if nr < 0 || nc < 0 || (nr as usize) >= h || (nc as usize) >= w {
                        break 'slide;
                    }
                    if working[nr as usize * w + nc as usize] != bg {
                        break 'slide;
                    }
                }
                steps = ns;
                if steps as usize > h.max(w) {
                    break;
                }
            }
            for &(r, col) in &comp.cells {
                let nr = (r as isize + dr * steps) as usize;
                let nc = (col as isize + dc * steps) as usize;
                working[nr * w + nc] = g.cells[r * w + col];
            }
        }
        return Some(Grid {
            height: h,
            width: w,
            cells: working,
        });
    }
    let dir = dir_and_mode.rem_euclid(4);
    let mode = dir_and_mode.div_euclid(4);
    let (dr, dc): (isize, isize) = match dir {
        0 => (-1, 0),
        1 => (1, 0),
        2 => (0, -1),
        _ => (0, 1),
    };
    let mut cells = g.cells.clone();
    match mode {
        0 => {
            // Slide selected cells together as a rigid object until boundary or unselected fg barrier.
            let sel: Vec<(usize, usize, u8)> = (0..h)
                .flat_map(|r| (0..w).map(move |c| (r, c)))
                .filter(|&(r, c)| m.bits[r * w + c] && g.cells[r * w + c] != bg)
                .map(|(r, c)| (r, c, g.cells[r * w + c]))
                .collect();
            if sel.is_empty() {
                return Some(Grid {
                    height: h,
                    width: w,
                    cells,
                });
            }
            let mut steps = 0isize;
            'outer: loop {
                let next_s = steps + 1;
                for &(r, c, _) in &sel {
                    let nr = r as isize + dr * next_s;
                    let nc = c as isize + dc * next_s;
                    if nr < 0 || nc < 0 || (nr as usize) >= h || (nc as usize) >= w {
                        break 'outer;
                    }
                    let ni = nr as usize * w + nc as usize;
                    if !m.bits[ni] && g.cells[ni] != bg {
                        break 'outer;
                    }
                }
                steps = next_s;
                if steps as usize > h.max(w) {
                    break;
                }
            }
            for &(r, c, _) in &sel {
                cells[r * w + c] = bg;
            }
            for &(r, c, col) in &sel {
                let nr = (r as isize + dr * steps) as usize;
                let nc = (c as isize + dc * steps) as usize;
                cells[nr * w + nc] = col;
            }
        }
        1 => {
            // Ray-extend each selected fg cell along `dir` until boundary or any fg barrier.
            for r in 0..h {
                for c in 0..w {
                    if !m.bits[r * w + c] {
                        continue;
                    }
                    let col = g.cells[r * w + c];
                    if col == bg {
                        continue;
                    }
                    let mut nr = r as isize + dr;
                    let mut nc = c as isize + dc;
                    while nr >= 0 && nc >= 0 && (nr as usize) < h && (nc as usize) < w {
                        let ni = nr as usize * w + nc as usize;
                        if g.cells[ni] != bg {
                            break;
                        }
                        cells[ni] = col;
                        nr += dr;
                        nc += dc;
                    }
                }
            }
        }
        _ => {
            // Pack selected cells flush against `dir` edge, preserving order along each row/col.
            if dr != 0 {
                for c in 0..w {
                    let mut vals = Vec::new();
                    for r in 0..h {
                        if m.bits[r * w + c] && g.cells[r * w + c] != bg {
                            vals.push(g.cells[r * w + c]);
                            cells[r * w + c] = bg;
                        }
                    }
                    if dr < 0 {
                        let mut wr = 0usize;
                        for v in vals {
                            while wr < h && cells[wr * w + c] != bg {
                                wr += 1;
                            }
                            if wr < h {
                                cells[wr * w + c] = v;
                                wr += 1;
                            }
                        }
                    } else {
                        let mut wr = h as isize - 1;
                        for v in vals.into_iter().rev() {
                            while wr >= 0 && cells[wr as usize * w + c] != bg {
                                wr -= 1;
                            }
                            if wr >= 0 {
                                cells[wr as usize * w + c] = v;
                                wr -= 1;
                            }
                        }
                    }
                }
            } else {
                for r in 0..h {
                    let mut vals = Vec::new();
                    for c in 0..w {
                        if m.bits[r * w + c] && g.cells[r * w + c] != bg {
                            vals.push(g.cells[r * w + c]);
                            cells[r * w + c] = bg;
                        }
                    }
                    if dc < 0 {
                        let mut wc = 0usize;
                        for v in vals {
                            while wc < w && cells[r * w + wc] != bg {
                                wc += 1;
                            }
                            if wc < w {
                                cells[r * w + wc] = v;
                                wc += 1;
                            }
                        }
                    } else {
                        let mut wc = w as isize - 1;
                        for v in vals.into_iter().rev() {
                            while wc >= 0 && cells[r * w + wc as usize] != bg {
                                wc -= 1;
                            }
                            if wc >= 0 {
                                cells[r * w + wc as usize] = v;
                                wc -= 1;
                            }
                        }
                    }
                }
            }
        }
    }
    Some(Grid {
        height: h,
        width: w,
        cells,
    })
}

/// Extends seed cells along cardinal/diagonal rays until hitting an obstacle cell or border.
/// `dir_mode`: `0..=7` single direction (`DIRS_8`), `8` all 4 cardinal, `9` all 8 directions.
fn eval_mask_ray_cast(seed: &GridMask, obstacle: &GridMask, dir_mode: i64) -> Option<GridMask> {
    if seed.h != obstacle.h || seed.w != obstacle.w || seed.h == 0 || seed.w == 0 {
        return None;
    }
    let (h, w) = (seed.h, seed.w);
    let mut out = vec![false; h * w];
    let dir_indices: &[usize] = match dir_mode {
        0 => &[0],
        1 => &[1],
        2 => &[2],
        3 => &[3],
        4 => &[4],
        5 => &[5],
        6 => &[6],
        7 => &[7],
        8 => &[0, 1, 2, 3],
        9 => &[0, 1, 2, 3, 4, 5, 6, 7],
        _ => return None,
    };
    for r in 0..h {
        for c in 0..w {
            if !seed.bits[r * w + c] {
                continue;
            }
            for &di in dir_indices {
                let (dr, dc) = DIRS_8[di];
                let mut nr = r as isize + dr;
                let mut nc = c as isize + dc;
                while nr >= 0 && nr < h as isize && nc >= 0 && nc < w as isize {
                    let idx = nr as usize * w + nc as usize;
                    if obstacle.bits[idx] {
                        break;
                    }
                    out[idx] = true;
                    nr += dr;
                    nc += dc;
                }
            }
        }
    }
    Some(GridMask { h, w, bits: out })
}

/// Returns the symmetric-completion cells needed to make `m` symmetric around an axis.
/// `axis_mode`: `0=auto-best (H/V/D1/D2)`, `1=H` (mirror top/bottom), `2=V` (mirror left/right),
/// `3=main-diag` (`r,c <-> c,r`), `4=anti-diag` (`r,c <-> h-1-c, w-1-r`).
fn eval_mask_symmetry_axis(m: &GridMask, axis_mode: i64) -> Option<GridMask> {
    let (h, w) = (m.h, m.w);
    if h == 0 || w == 0 {
        return None;
    }
    let build_delta = |ax: i64| -> Option<(GridMask, usize, usize)> {
        let mut bits = vec![false; h * w];
        let mut added = 0usize;
        let mut matched = 0usize;
        for r in 0..h {
            for c in 0..w {
                if !m.bits[r * w + c] {
                    continue;
                }
                let target = match ax {
                    1 => Some((h - 1 - r, c)),
                    2 => Some((r, w - 1 - c)),
                    3 if h == w => Some((c, r)),
                    4 if h == w => Some((w - 1 - c, h - 1 - r)),
                    _ => None,
                };
                let Some((tr, tc)) = target else {
                    continue;
                };
                if tr < h && tc < w {
                    let idx = tr * w + tc;
                    if m.bits[idx] {
                        matched += 1;
                    } else if !bits[idx] {
                        bits[idx] = true;
                        added += 1;
                    }
                }
            }
        }
        Some((GridMask { h, w, bits }, matched, added))
    };

    match axis_mode {
        1 | 2 => build_delta(axis_mode).map(|(dm, _, _)| dm),
        3 | 4 if h == w => build_delta(axis_mode).map(|(dm, _, _)| dm),
        3 | 4 => GridMask::empty(h, w),
        0 => {
            let candidates: &[i64] = if h == w { &[1, 2, 3, 4] } else { &[1, 2] };
            let mut best: Option<(GridMask, f32)> = None;
            for &ax in candidates {
                if let Some((dm, matched, added)) = build_delta(ax) {
                    let denom = (matched + added).max(1) as f32;
                    let score = matched as f32 / denom;
                    // Prefer axis with highest existing symmetry ratio that still has completions to add.
                    let adj = if added == 0 { -1.0 } else { score };
                    if best.as_ref().is_none_or(|(_, bs)| adj > *bs + 1e-6) {
                        best = Some((dm, adj));
                    }
                }
            }
            best.map(|(dm, _)| dm)
        }
        _ => None,
    }
}

/// Returns `true` if `g` has a non-trivial row or column repeat period (`pr < h || pc < w`).
fn grid_has_nontrivial_period(g: &Grid, bg: u8) -> bool {
    let (h, w) = (g.height, g.width);
    if h == 0 || w == 0 || g.cells.len() != h * w {
        return false;
    }
    let has_period = |is_row: bool| -> bool {
        let len = if is_row { h } else { w };
        let other = if is_row { w } else { h };
        if len < 2 {
            return false;
        }
        let max_p = len / 2;
        for p in 1..=max_p {
            let mut matches = 0usize;
            let mut conflicts = 0usize;
            for i in p..len {
                for j in 0..other {
                    let (r1, c1) = if is_row { (i, j) } else { (j, i) };
                    let (r2, c2) = if is_row { (i % p, j) } else { (j, i % p) };
                    let a = g.cells[r1 * w + c1];
                    let b = g.cells[r2 * w + c2];
                    if a == bg || b == bg {
                        continue;
                    }
                    if a == b {
                        matches += 1;
                    } else {
                        conflicts += 1;
                    }
                }
            }
            if matches > 0 && conflicts == 0 {
                return true;
            }
        }
        false
    };
    has_period(true) || has_period(false)
}

/// Infers minimal non-trivial repeat period `(pr, pc)` from foreground/non-empty rows/cols.
/// `mode`: `0=complete-missing-in-place`, `1=tile-repeat` (fill grid from minimal tile),
/// `2=mirror-periodic-complete`.
fn eval_grid_periodic_tile(g: &Grid, bg: u8, mode: i64) -> Option<Grid> {
    let (h, w) = (g.height, g.width);
    if h == 0 || w == 0 || g.cells.len() != h * w {
        return None;
    }
    let find_period = |is_row: bool| -> usize {
        let len = if is_row { h } else { w };
        let other = if is_row { w } else { h };
        let max_p = (len / 2).max(1);
        for p in 1..=max_p {
            let mut matches = 0usize;
            let mut conflicts = 0usize;
            for i in 0..len {
                for j in 0..other {
                    let (r1, c1) = if is_row { (i, j) } else { (j, i) };
                    let (r2, c2) = if is_row { (i % p, j) } else { (j, i % p) };
                    if i < p {
                        continue;
                    }
                    let a = g.cells[r1 * w + c1];
                    let b = g.cells[r2 * w + c2];
                    if a == bg || b == bg {
                        continue;
                    }
                    if a == b {
                        matches += 1;
                    } else {
                        conflicts += 1;
                    }
                }
            }
            if matches > 0 && conflicts == 0 {
                return p;
            }
        }
        len
    };
    let pr = find_period(true);
    let pc = find_period(false);
    if pr == h && pc == w {
        return Some(g.clone());
    }
    let mut out = g.cells.clone();
    match mode {
        0 => {
            // Complete missing `bg` cells from agreeing non-`bg` cells in the same residue class.
            for rr in 0..pr {
                for cc in 0..pc {
                    let mut agreed: Option<u8> = None;
                    let mut conflict = false;
                    let mut r = rr;
                    while r < h {
                        let mut c = cc;
                        while c < w {
                            let v = g.cells[r * w + c];
                            if v != bg {
                                if let Some(prev) = agreed {
                                    if prev != v {
                                        conflict = true;
                                    }
                                } else {
                                    agreed = Some(v);
                                }
                            }
                            c += pc;
                        }
                        r += pr;
                    }
                    if !conflict {
                        if let Some(fill) = agreed {
                            let mut r = rr;
                            while r < h {
                                let mut c = cc;
                                while c < w {
                                    if out[r * w + c] == bg {
                                        out[r * w + c] = fill;
                                    }
                                    c += pc;
                                }
                                r += pr;
                            }
                        }
                    }
                }
            }
        }
        1 => {
            // Strictly tile the inferred `(pr, pc)` top-left patch across the full frame.
            for r in 0..h {
                for c in 0..w {
                    out[r * w + c] = g.cells[(r % pr) * w + (c % pc)];
                }
            }
        }
        2 => {
            // Mirror-periodic fill from non-`bg` values across mirrored residues.
            for r in 0..h {
                for c in 0..w {
                    if out[r * w + c] != bg {
                        continue;
                    }
                    let mr = if (r / pr) % 2 == 0 {
                        r % pr
                    } else {
                        pr - 1 - (r % pr)
                    };
                    let mc = if (c / pc) % 2 == 0 {
                        c % pc
                    } else {
                        pc - 1 - (c % pc)
                    };
                    let cand = g.cells[mr * w + mc];
                    if cand != bg {
                        out[r * w + c] = cand;
                    } else {
                        let alt = g.cells[(r % pr) * w + (c % pc)];
                        if alt != bg {
                            out[r * w + c] = alt;
                        }
                    }
                }
            }
        }
        _ => return None,
    }
    Some(Grid {
        height: h,
        width: w,
        cells: out,
    })
}

/// Decomposes `mask_a` into 4-connected components and selects those satisfying `rel_mode`
/// relative to `mask_b`: `0=above`, `1=below`, `2=left`, `3=right`, `4=adjacent-4`,
/// `5=adjacent-8`, `6=enclosed-by/inside-bbox-of`, `7=aligned-row-or-col`.
fn eval_mask_spatial_relation(ma: &GridMask, mb: &GridMask, rel_mode: i64) -> Option<GridMask> {
    if ma.h != mb.h || ma.w != mb.w || ma.h == 0 || ma.w == 0 {
        return None;
    }
    let (h, w) = (ma.h, ma.w);
    if mb.is_empty_mask() || ma.is_empty_mask() {
        return GridMask::empty(h, w);
    }
    // Compute bbox of `mb`.
    let mut b_min_r = h;
    let mut b_max_r = 0usize;
    let mut b_min_c = w;
    let mut b_max_c = 0usize;
    for r in 0..h {
        for c in 0..w {
            if mb.bits[r * w + c] {
                b_min_r = b_min_r.min(r);
                b_max_r = b_max_r.max(r);
                b_min_c = b_min_c.min(c);
                b_max_c = b_max_c.max(c);
            }
        }
    }
    let mut visited = vec![false; h * w];
    let mut out = vec![false; h * w];
    for sr in 0..h {
        for sc in 0..w {
            let sidx = sr * w + sc;
            if !ma.bits[sidx] || visited[sidx] {
                continue;
            }
            let mut stack = vec![(sr, sc)];
            visited[sidx] = true;
            let mut cells = Vec::new();
            let (mut min_r, mut max_r, mut min_c, mut max_c) = (sr, sr, sc, sc);
            while let Some((r, c)) = stack.pop() {
                cells.push((r, c));
                min_r = min_r.min(r);
                max_r = max_r.max(r);
                min_c = min_c.min(c);
                max_c = max_c.max(c);
                for (dr, dc) in DIRS_4 {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nr < h as isize && nc >= 0 && nc < w as isize {
                        let nidx = nr as usize * w + nc as usize;
                        if ma.bits[nidx] && !visited[nidx] {
                            visited[nidx] = true;
                            stack.push((nr as usize, nc as usize));
                        }
                    }
                }
            }
            let keep = match rel_mode {
                0 => max_r < b_min_r,
                1 => min_r > b_max_r,
                2 => max_c < b_min_c,
                3 => min_c > b_max_c,
                4 => cells.iter().any(|&(r, c)| {
                    DIRS_4.iter().any(|&(dr, dc)| {
                        let nr = r as isize + dr;
                        let nc = c as isize + dc;
                        nr >= 0
                            && nr < h as isize
                            && nc >= 0
                            && nc < w as isize
                            && mb.bits[nr as usize * w + nc as usize]
                    })
                }),
                5 => cells.iter().any(|&(r, c)| {
                    DIRS_8.iter().any(|&(dr, dc)| {
                        let nr = r as isize + dr;
                        let nc = c as isize + dc;
                        nr >= 0
                            && nr < h as isize
                            && nc >= 0
                            && nc < w as isize
                            && mb.bits[nr as usize * w + nc as usize]
                    })
                }),
                6 => min_r >= b_min_r && max_r <= b_max_r && min_c >= b_min_c && max_c <= b_max_c,
                7 => {
                    (min_r <= b_max_r && max_r >= b_min_r)
                        || (min_c <= b_max_c && max_c >= b_min_c)
                }
                _ => return None,
            };
            if keep {
                for (r, c) in cells {
                    out[r * w + c] = true;
                }
            }
        }
    }
    Some(GridMask { h, w, bits: out })
}

fn shared_value_equal(
    grids: &[GridState],
    masks: &[GridMask],
    a: &ConceptValue,
    b: &ConceptValue,
) -> Option<bool> {
    match (a, b) {
        (
            ConceptValue::Handle {
                domain: da,
                id: ia,
            },
            ConceptValue::Handle {
                domain: db,
                id: ib,
            },
        ) if da == "grid" && db == "grid" => match (grids.get(*ia as usize), grids.get(*ib as usize))
        {
            (Some(ga), Some(gb)) => Some(ga.current == gb.current),
            _ => Some(false),
        },
        (
            ConceptValue::Handle {
                domain: da,
                id: ia,
            },
            ConceptValue::Handle {
                domain: db,
                id: ib,
            },
        ) if da == "mask" && db == "mask" => match (masks.get(*ia as usize), masks.get(*ib as usize))
        {
            (Some(ma), Some(mb)) => Some(ma == mb),
            _ => Some(false),
        },
        _ => None,
    }
}

fn shared_value_semantic_key(
    grids: &[GridState],
    masks: &[GridMask],
    v: &ConceptValue,
    out: &mut String,
) -> bool {
    match v {
        ConceptValue::Handle { domain, id } if domain == "grid" => {
            if let Some(g) = grids.get(*id as usize) {
                let mut h = 0xcbf29ce484222325u64;
                for &c in &g.current.cells {
                    h = h.wrapping_mul(0x100000001b3) ^ (c as u64);
                }
                let _ = write!(out, "G:{}x{}:{h:x}", g.current.height, g.current.width);
                return true;
            }
            false
        }
        ConceptValue::Handle { domain, id } if domain == "mask" => {
            if let Some(m) = masks.get(*id as usize) {
                m.canonical_key(out);
                return true;
            }
            false
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// 4. Standalone MicroKernelHost (Zero OgOp) & HybridVisualHost
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MicroKernelHost {
    pub grids: Vec<GridState>,
    pub masks: Vec<GridMask>,
    pub cid_to_op: Arc<HashMap<ConceptId, VisualMicroOp>>,
}

impl MicroKernelHost {
    pub fn from_registry(reg: &MicroKernelRegistry) -> Self {
        Self {
            grids: Vec::new(),
            masks: Vec::new(),
            cid_to_op: Arc::clone(&reg.cid_to_op),
        }
    }

    pub fn insert_grid(&mut self, gs: GridState) -> ConceptValue {
        let id = self.grids.len() as u64;
        self.grids.push(gs);
        ConceptValue::Handle {
            domain: "grid".to_string(),
            id,
        }
    }

    pub fn get_grid(&self, v: &ConceptValue) -> Option<&GridState> {
        match v {
            ConceptValue::Handle { domain, id } if domain == "grid" => {
                self.grids.get(*id as usize)
            }
            _ => None,
        }
    }

    pub fn get_mask(&self, v: &ConceptValue) -> Option<&GridMask> {
        match v {
            ConceptValue::Handle { domain, id } if domain == "mask" => {
                self.masks.get(*id as usize)
            }
            _ => None,
        }
    }

    pub fn reset(&mut self) {
        self.grids.clear();
        self.masks.clear();
    }
}

impl ProgramHost for MicroKernelHost {
    fn call_primitive(
        &mut self,
        op_cid: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        let op = self
            .cid_to_op
            .get(&op_cid)
            .copied()
            .ok_or_else(|| EvalFailure::HostError(format!("unknown micro op {op_cid:?}")))?;
        eval_micro_op(op, args, &mut self.grids, &mut self.masks)
    }

    fn is_degenerate_output(&self, value: &ConceptValue) -> bool {
        if let Some(g) = self.get_grid(value) {
            return g.current.cells.iter().all(|&c| c == 0);
        }
        if let Some(m) = self.get_mask(value) {
            return m.is_empty_mask() || m.count_true() == m.bits.len();
        }
        value.is_empty_constant()
    }

    fn values_equal(&self, a: &ConceptValue, b: &ConceptValue) -> bool {
        shared_value_equal(&self.grids, &self.masks, a, b).unwrap_or_else(|| match (a, b) {
            (ConceptValue::List(la), ConceptValue::List(lb)) => {
                la.len() == lb.len()
                    && la
                        .iter()
                        .zip(lb.iter())
                        .all(|(x, y)| self.values_equal(x, y))
            }
            _ => a == b,
        })
    }

    fn value_semantic_key(&self, v: &ConceptValue, out: &mut String) {
        if shared_value_semantic_key(&self.grids, &self.masks, v, out) {
            return;
        }
        if let ConceptValue::List(items) = v {
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                self.value_semantic_key(it, out);
            }
            out.push(']');
        } else {
            v.canonical_key(out);
        }
    }

    fn reject_stitch_abstraction(
        &self,
        body: &ConceptExpr,
        arity: u8,
        support: usize,
        _mdl_gain: f32,
    ) -> bool {
        if arity == 0 {
            return true;
        }
        if matches!(
            body,
            ConceptExpr::Lambda { .. }
                | ConceptExpr::RelMatch { .. }
                | ConceptExpr::Not(_)
                | ConceptExpr::If { .. }
                | ConceptExpr::Cmp { .. }
        ) {
            return true;
        }
        if body.ast_cost() > 12 && support < 2 {
            return true;
        }
        // Only allow abstractions whose root is a micro op or Compose/Call returning a grid or mask.
        false
    }
}

/// Unified host combining `ObjectGraphHost` (`OgOp` bootstrap accelerator) and `VisualMicroOp`
/// over one shared `grids` arena.
#[derive(Debug, Clone)]
pub struct HybridVisualHost {
    pub og: ObjectGraphHost,
    pub masks: Vec<GridMask>,
    pub micro_cid_to_op: Arc<HashMap<ConceptId, VisualMicroOp>>,
}

impl HybridVisualHost {
    pub fn new(og: ObjectGraphHost, micro_reg: Option<&MicroKernelRegistry>) -> Self {
        Self {
            og,
            masks: Vec::new(),
            micro_cid_to_op: micro_reg
                .map(|r| Arc::clone(&r.cid_to_op))
                .unwrap_or_default(),
        }
    }

    pub fn insert_grid(&mut self, gs: GridState) -> ConceptValue {
        self.og.insert_grid(gs)
    }

    pub fn get_grid(&self, v: &ConceptValue) -> Option<&GridState> {
        self.og.get_grid(v)
    }

    pub fn reset(&mut self) {
        self.og.grids.clear();
        self.og.objects.clear();
        self.og.seg_cache.clear();
        self.masks.clear();
    }
}

impl ProgramHost for HybridVisualHost {
    fn call_primitive(
        &mut self,
        op_cid: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        if let Some(&mop) = self.micro_cid_to_op.get(&op_cid) {
            return eval_micro_op(mop, args, &mut self.og.grids, &mut self.masks);
        }
        self.og.call_primitive(op_cid, args)
    }

    fn eval_relation(&self, predicate: ConceptId, args: &[ConceptValue]) -> bool {
        self.og.eval_relation(predicate, args)
    }

    fn is_degenerate_output(&self, value: &ConceptValue) -> bool {
        if let Some(m) = match value {
            ConceptValue::Handle { domain, id } if domain == "mask" => {
                self.masks.get(*id as usize)
            }
            _ => None,
        } {
            return m.is_empty_mask() || m.count_true() == m.bits.len();
        }
        self.og.is_degenerate_output(value)
    }

    fn values_equal(&self, a: &ConceptValue, b: &ConceptValue) -> bool {
        shared_value_equal(&self.og.grids, &self.masks, a, b)
            .unwrap_or_else(|| self.og.values_equal(a, b))
    }

    fn value_semantic_key(&self, v: &ConceptValue, out: &mut String) {
        if shared_value_semantic_key(&self.og.grids, &self.masks, v, out) {
            return;
        }
        self.og.value_semantic_key(v, out);
    }

    fn reject_stitch_abstraction(
        &self,
        body: &ConceptExpr,
        arity: u8,
        support: usize,
        mdl_gain: f32,
    ) -> bool {
        if arity == 0 {
            return true;
        }
        if matches!(body, ConceptExpr::Compose { .. }) {
            return body.ast_cost() > 14 && support < 2;
        }
        if let ConceptExpr::Call { concept, .. } = body {
            if !self.og.cid_to_op.contains_key(concept) {
                return body.ast_cost() > 14 && support < 2;
            }
        }
        self.og
            .reject_stitch_abstraction(body, arity, support, mdl_gain)
    }
}

// ---------------------------------------------------------------------------
// 5. Expression Helpers & Evaluation Utility
// ---------------------------------------------------------------------------

pub fn eval_micro_on_grid_pair(
    expr: &ConceptExpr,
    grid: &Grid,
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
) -> Option<Grid> {
    let mut host = MicroKernelHost::from_registry(reg);
    let gh = host.insert_grid(GridState::from_input(grid));
    let val = evaluate_expr(expr, &[gh], library, &mut host, EvalBudget::default()).ok()?;
    host.get_grid(&val).map(|gs| gs.current.clone())
}

#[allow(dead_code)]
fn eval_expr_on_inputs(
    expr: &ConceptExpr,
    inputs: &[Grid],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
) -> Option<Vec<ConceptValue>> {
    let mut out = Vec::with_capacity(inputs.len());
    for g in inputs {
        let mut host = MicroKernelHost::from_registry(reg);
        let gh = host.insert_grid(GridState::from_input(g));
        let val = evaluate_expr(expr, &[gh], library, &mut host, EvalBudget::default()).ok()?;
        out.push(val);
    }
    Some(out)
}

fn expr_collect_concepts(expr: &ConceptExpr, out: &mut Vec<ConceptId>) {
    match expr {
        ConceptExpr::Call { concept, args } => {
            if !out.contains(concept) {
                out.push(*concept);
            }
            for a in args {
                expr_collect_concepts(a, out);
            }
        }
        ConceptExpr::Compose { first, second } => {
            expr_collect_concepts(first, out);
            expr_collect_concepts(second, out);
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            expr_collect_concepts(body, out);
        }
        ConceptExpr::Seq(xs) | ConceptExpr::Fallback(xs) | ConceptExpr::And(xs) => {
            for x in xs {
                expr_collect_concepts(x, out);
            }
        }
        ConceptExpr::RelMatch { predicate, args } => {
            if !out.contains(predicate) {
                out.push(*predicate);
            }
            for a in args {
                expr_collect_concepts(a, out);
            }
        }
        _ => {}
    }
}

fn expr_count_skills(expr: &ConceptExpr, library: &ConceptProgramLibrary) -> usize {
    let mut cids = Vec::new();
    expr_collect_concepts(expr, &mut cids);
    cids.into_iter()
        .filter(|cid| library.get(*cid).is_some())
        .count()
}

/// Returns `true` iff `expr` (recursing into `Call`/`Compose`/skill bodies, bounded `depth <= 4`)
/// contains a dimension-changing micro-op (`GridCropMask`, `GridSubgrid`, `GridResample`).
fn expr_can_change_dims(
    expr: &ConceptExpr,
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    depth: usize,
) -> bool {
    if depth > 4 {
        return false;
    }
    match expr {
        ConceptExpr::Call { concept, args } => {
            if let Some(op) = reg.cid_to_op.get(concept) {
                if matches!(
                    op,
                    VisualMicroOp::GridCropMask
                        | VisualMicroOp::GridSubgrid
                        | VisualMicroOp::GridResample
                ) {
                    return true;
                }
            } else if let Some(prog) = library.get(*concept) {
                if expr_can_change_dims(&prog.body, reg, library, depth + 1) {
                    return true;
                }
            }
            args.iter()
                .any(|a| expr_can_change_dims(a, reg, library, depth))
        }
        ConceptExpr::Compose { first, second } => {
            expr_can_change_dims(first, reg, library, depth)
                || expr_can_change_dims(second, reg, library, depth)
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            expr_can_change_dims(body, reg, library, depth)
        }
        ConceptExpr::Seq(xs) | ConceptExpr::Fallback(xs) | ConceptExpr::And(xs) => xs
            .iter()
            .any(|x| expr_can_change_dims(x, reg, library, depth)),
        _ => false,
    }
}

pub(crate) fn expr_uses_only_micro_and_skills(
    expr: &ConceptExpr,
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
) -> bool {
    match expr {
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => true,
        ConceptExpr::Call { concept, args } => {
            let ok_head = reg.cid_to_op.contains_key(concept)
                || library
                    .get(*concept)
                    .is_some_and(|p| expr_uses_only_micro_and_skills(&p.body, reg, library));
            ok_head
                && args
                    .iter()
                    .all(|a| expr_uses_only_micro_and_skills(a, reg, library))
        }
        ConceptExpr::Compose { first, second } => {
            expr_uses_only_micro_and_skills(first, reg, library)
                && expr_uses_only_micro_and_skills(second, reg, library)
        }
        ConceptExpr::Lambda { body, .. } => expr_uses_only_micro_and_skills(body, reg, library),
        _ => false,
    }
}

fn grids_diff_fraction(a: &Grid, b: &Grid) -> f32 {
    if a.height != b.height || a.width != b.width || a.cells.is_empty() {
        return 1.0;
    }
    let diff = a
        .cells
        .iter()
        .zip(b.cells.iter())
        .filter(|(x, y)| x != y)
        .count();
    diff as f32 / a.cells.len() as f32
}

fn mask_f1_single(pred: &GridMask, target: &GridMask) -> f32 {
    if pred.h != target.h || pred.w != target.w {
        return 0.0;
    }
    let (mut tp, mut fp, mut fn_) = (0usize, 0usize, 0usize);
    for (&p, &t) in pred.bits.iter().zip(target.bits.iter()) {
        match (p, t) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => {}
        }
    }
    if tp == 0 {
        return if fp == 0 && fn_ == 0 { 1.0 } else { 0.0 };
    }
    (2.0 * tp as f32) / (2.0 * tp as f32 + fp as f32 + fn_ as f32)
}

fn mask_f1_mean(preds: &[GridMask], targets: &[GridMask]) -> f32 {
    if preds.is_empty() || preds.len() != targets.len() {
        return 0.0;
    }
    let sum: f32 = preds
        .iter()
        .zip(targets.iter())
        .map(|(p, t)| mask_f1_single(p, t))
        .sum();
    sum / preds.len() as f32
}

fn grid_matches_count(preds: &[Grid], targets: &[Grid]) -> usize {
    preds
        .iter()
        .zip(targets.iter())
        .map(|(p, t)| {
            if p.height != t.height || p.width != t.width {
                return 0;
            }
            p.cells
                .iter()
                .zip(t.cells.iter())
                .filter(|(a, b)| a == b)
                .count()
        })
        .sum()
}

fn grid_total_cells(targets: &[Grid]) -> usize {
    targets.iter().map(|t| t.cells.len()).sum()
}

fn masks_semantic_hash(masks: &[GridMask]) -> (u64, u64) {
    let mut h1 = 0xcbf29ce484222325u64;
    let mut h2 = 0x517cc1b727220a95u64;
    for m in masks {
        let mh = m.hash_u64();
        h1 = h1.wrapping_mul(0x100000001b3) ^ mh ^ ((m.h as u64) << 16) ^ (m.w as u64);
        h2 = h2
            .wrapping_add(mh.wrapping_mul(0x9e3779b97f4a7c15))
            .rotate_left(17)
            ^ ((m.h as u64) << 32)
            ^ (m.w as u64);
    }
    (h1, h2)
}

fn grids_semantic_hash(grids: &[Grid]) -> (u64, u64) {
    let mut h1 = 0xcbf29ce484222325u64;
    let mut h2 = 0x517cc1b727220a95u64;
    for g in grids {
        let mut gh = 0xcbf29ce484222325u64;
        for &c in &g.cells {
            gh = gh.wrapping_mul(0x100000001b3) ^ (c as u64);
        }
        h1 = h1.wrapping_mul(0x100000001b3) ^ gh ^ ((g.height as u64) << 16) ^ (g.width as u64);
        h2 = h2
            .wrapping_add(gh.wrapping_mul(0x9e3779b97f4a7c15))
            .rotate_left(17)
            ^ ((g.height as u64) << 32)
            ^ (g.width as u64);
    }
    (h1, h2)
}

fn grids_semantic_key(grids: &[Grid]) -> String {
    let mut s = String::new();
    for (i, g) in grids.iter().enumerate() {
        if i > 0 {
            s.push('|');
        }
        let mut h = 0xcbf29ce484222325u64;
        for &c in &g.cells {
            h = h.wrapping_mul(0x100000001b3) ^ (c as u64);
        }
        let _ = write!(s, "{}x{}:{h:x}", g.height, g.width);
    }
    s
}

// ---------------------------------------------------------------------------
// 6. Deductive Witness-Mask Synthesizer (with Stitch Skill Expansion + Compose)
// ---------------------------------------------------------------------------

/// Output of `synthesize_micro_kernel_expr`.
#[derive(Debug, Clone)]
pub struct MicroSynthResult {
    pub expr: Option<ConceptExpr>,
    /// Optional structurally distinct second-best exact candidate for Top-2 diversity (`Grid@2`).
    pub alt_expr: Option<ConceptExpr>,
    pub train_exact: bool,
    pub best_acc: f32,
    pub nodes_used: usize,
    pub skill_invocations: usize,
}

/// Counts unfolded primitive AST nodes across `Stitch` skill bodies (bounded `depth <= 6`) so a
/// complex multi-op skill is never treated as `cost = 1` when competing against simple primitives.
fn unfolded_micro_cost(
    expr: &ConceptExpr,
    library: &ConceptProgramLibrary,
    depth: usize,
) -> usize {
    if depth > 6 {
        return 16;
    }
    match expr {
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => 1,
        ConceptExpr::Call { concept, args } => {
            let head = if let Some(prog) = library.get(*concept) {
                unfolded_micro_cost(&prog.body, library, depth + 1)
            } else {
                1
            };
            head + args
                .iter()
                .map(|a| unfolded_micro_cost(a, library, depth))
                .sum::<usize>()
        }
        ConceptExpr::Compose { first, second } => {
            unfolded_micro_cost(first, library, depth)
                + unfolded_micro_cost(second, library, depth)
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            1 + unfolded_micro_cost(body, library, depth)
        }
        ConceptExpr::Seq(xs) | ConceptExpr::Fallback(xs) | ConceptExpr::And(xs) => {
            1 + xs
                .iter()
                .map(|x| unfolded_micro_cost(x, library, depth))
                .sum::<usize>()
        }
        ConceptExpr::RelMatch { args, .. } => {
            1 + args
                .iter()
                .map(|a| unfolded_micro_cost(a, library, depth))
                .sum::<usize>()
        }
        _ => 1,
    }
}

/// Counts unfolded non-negative integer literals (hardcoded colors/indices/ranks; dynamic `-1`,
/// `-2`, `-3`, `-6` modes count as `0`) so tie-breaking strictly prefers more general programs.
fn expr_literal_const_count(
    expr: &ConceptExpr,
    library: &ConceptProgramLibrary,
    depth: usize,
) -> usize {
    if depth > 6 {
        return 0;
    }
    match expr {
        ConceptExpr::Const(ConceptValue::Int(v)) => usize::from(*v >= 0),
        ConceptExpr::Call { concept, args } => {
            let head = if let Some(prog) = library.get(*concept) {
                expr_literal_const_count(&prog.body, library, depth + 1)
            } else {
                0
            };
            head + args
                .iter()
                .map(|a| expr_literal_const_count(a, library, depth))
                .sum::<usize>()
        }
        ConceptExpr::Compose { first, second } => {
            expr_literal_const_count(first, library, depth)
                + expr_literal_const_count(second, library, depth)
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            expr_literal_const_count(body, library, depth)
        }
        ConceptExpr::Seq(xs) | ConceptExpr::Fallback(xs) | ConceptExpr::And(xs) => xs
            .iter()
            .map(|x| expr_literal_const_count(x, library, depth))
            .sum(),
        ConceptExpr::RelMatch { args, .. } => args
            .iter()
            .map(|a| expr_literal_const_count(a, library, depth))
            .sum(),
        _ => 0,
    }
}

/// Returns the head concept's calibrated proposer score (if any) for a micro-kernel expression.
fn expr_head_proposer_score(
    expr: &ConceptExpr,
    proposer_scores: &HashMap<ConceptId, f32>,
) -> f32 {
    match expr {
        ConceptExpr::Call { concept, .. } => proposer_scores.get(concept).copied().unwrap_or(0.5),
        ConceptExpr::Compose { first, .. } => expr_head_proposer_score(first, proposer_scores),
        _ => 0.5,
    }
}

/// Returns the final (rightmost) operator concept invoked by `expr`, used as `prev_op` for
/// Hebbian spreading activation (`R-365`) on residual subgoals.
pub(crate) fn expr_tail_concept(expr: &ConceptExpr) -> Option<ConceptId> {
    match expr {
        ConceptExpr::Call { concept, .. } => Some(*concept),
        ConceptExpr::Compose { second, .. } => expr_tail_concept(second),
        ConceptExpr::Map { func, .. }
        | ConceptExpr::Filter { pred: func, .. }
        | ConceptExpr::Fold { func, .. } => expr_tail_concept(func),
        ConceptExpr::Lambda { body, .. } => expr_tail_concept(body),
        _ => None,
    }
}

/// Returns the leading (leftmost) operator concept invoked by `expr`.
pub(crate) fn expr_head_concept(expr: &ConceptExpr) -> Option<ConceptId> {
    match expr {
        ConceptExpr::Call { concept, .. } => Some(*concept),
        ConceptExpr::Compose { first, .. } => expr_head_concept(first),
        _ => None,
    }
}

#[derive(Clone)]
struct MaskCand {
    expr: ConceptExpr,
    masks: Vec<GridMask>,
    score: f32,
    cost: usize,
}

fn eval_mask_expr_batch(
    expr: &ConceptExpr,
    inputs: &[Grid],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
) -> Option<Vec<GridMask>> {
    let mut host = MicroKernelHost::from_registry(reg);
    let mut out = Vec::with_capacity(inputs.len());
    for g in inputs {
        host.reset();
        let gh = host.insert_grid(GridState::from_input(g));
        let val = evaluate_expr(expr, &[gh], library, &mut host, EvalBudget::default()).ok()?;
        let m = host.get_mask(&val)?.clone();
        out.push(m);
    }
    Some(out)
}

fn eval_grid_expr_batch(
    expr: &ConceptExpr,
    inputs: &[Grid],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
) -> Option<Vec<Grid>> {
    let mut host = MicroKernelHost::from_registry(reg);
    let mut out = Vec::with_capacity(inputs.len());
    for g in inputs {
        host.reset();
        let gh = host.insert_grid(GridState::from_input(g));
        let val = evaluate_expr(expr, &[gh], library, &mut host, EvalBudget::default()).ok()?;
        let res = host.get_grid(&val)?.current.clone();
        out.push(res);
    }
    Some(out)
}

fn infer_witness_color_modes(train: &[GridPair]) -> Vec<i64> {
    let mut modes = Vec::new();
    let mut painted_counts = [0usize; 10];
    let mut all_same_color: Option<u8> = None;
    let mut saw_paint = false;
    let mut saw_erase_to_bg = false;
    let mut saw_non_zero_bg = false;
    for p in train {
        if p.input.height != p.output.height || p.input.width != p.output.width {
            continue;
        }
        let out_bg = GridState::from_input(&p.output).bg;
        if out_bg != 0 {
            saw_non_zero_bg = true;
        }
        for (&ic, &oc) in p.input.cells.iter().zip(p.output.cells.iter()) {
            if ic != oc {
                saw_paint = true;
                if (oc as usize) < 10 {
                    painted_counts[oc as usize] += 1;
                }
                if oc == out_bg {
                    saw_erase_to_bg = true;
                }
                if all_same_color.is_none() {
                    all_same_color = Some(oc);
                } else if all_same_color != Some(oc) {
                    all_same_color = Some(255);
                }
            }
        }
    }
    let mut painted_sorted: Vec<(usize, u8)> = painted_counts
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n > 0)
        .map(|(c, &n)| (n, c as u8))
        .collect();
    painted_sorted.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let erase_mode = if saw_non_zero_bg { -6i64 } else { 0i64 };
    if let Some(c) = all_same_color.filter(|&x| x <= 9) {
        if saw_erase_to_bg && saw_non_zero_bg {
            modes.push(-6);
        }
        modes.push(c as i64);
    } else if all_same_color == Some(255) {
        // Interleave top painted literal colors with dynamic relational modes so BOTH
        // 2-step literal-color compositions (`Tier2`) AND multi-color dynamic rules (`-3/-4/-5`)
        // always appear inside Pass 2a's top-4 color sweep!
        let mut lit_iter = painted_sorted.iter().map(|&(_, c)| c as i64);
        if let Some(c1) = lit_iter.next() {
            modes.push(c1);
        }
        modes.push(-3);
        if let Some(c2) = lit_iter.next() {
            if !modes.contains(&c2) {
                modes.push(c2);
            }
        }
        if !modes.contains(&-4) {
            modes.push(-4);
        }
        if saw_erase_to_bg && !modes.contains(&erase_mode) {
            modes.push(erase_mode);
        }
        for m in [-5i64, -1, -2] {
            if !modes.contains(&m) {
                modes.push(m);
            }
        }
    }
    for &(_, c) in &painted_sorted {
        if c <= 9 && !modes.contains(&(c as i64)) {
            modes.push(c as i64);
        }
    }
    if saw_erase_to_bg && !modes.contains(&erase_mode) {
        let pos = modes.len().min(2);
        modes.insert(pos, erase_mode);
    }
    // Always consider dynamic color modes (dominant/rarest/maj-N4/maj-N8/ray) + bg erase.
    for m in [-1i64, -2, -3, -4, -5, -6, 0] {
        if !modes.contains(&m) {
            modes.push(m);
        }
    }
    if !saw_paint {
        modes.truncate(3);
    }
    modes.truncate(10);
    modes
}

fn compute_witness_mask_sets(train: &[GridPair]) -> Vec<(Vec<GridMask>, f32, bool)> {
    let mut out = Vec::new();
    let mut changed = Vec::with_capacity(train.len());
    let mut painted_fg = Vec::with_capacity(train.len());
    let mut erased = Vec::with_capacity(train.len());
    let mut fg_out = Vec::with_capacity(train.len());
    let mut colors_seen: BTreeSet<u8> = BTreeSet::new();
    let out_bgs: Vec<u8> = train
        .iter()
        .map(|p| GridState::from_input(&p.output).bg)
        .collect();
    for (p, &obg) in train.iter().zip(&out_bgs) {
        let (h, w) = (p.input.height, p.input.width);
        let mut ch = vec![false; h * w];
        let mut pf = vec![false; h * w];
        let mut er = vec![false; h * w];
        let mut fo = vec![false; h * w];
        for (i, (&ic, &oc)) in p.input.cells.iter().zip(p.output.cells.iter()).enumerate() {
            if ic != oc {
                ch[i] = true;
                if oc != obg {
                    pf[i] = true;
                    colors_seen.insert(oc);
                } else {
                    er[i] = true;
                }
            }
            if oc != obg {
                fo[i] = true;
            }
        }
        changed.push(GridMask { h, w, bits: ch });
        painted_fg.push(GridMask { h, w, bits: pf });
        erased.push(GridMask { h, w, bits: er });
        fg_out.push(GridMask { h, w, bits: fo });
    }
    if changed.iter().any(|m| !m.is_empty_mask()) {
        out.push((changed, 1.0, true));
    }
    if painted_fg.iter().any(|m| !m.is_empty_mask()) {
        out.push((painted_fg, 1.0, true));
    }
    if erased.iter().any(|m| !m.is_empty_mask()) {
        out.push((erased, 1.0, true));
    }
    if fg_out.iter().any(|m| !m.is_empty_mask()) {
        out.push((fg_out, 0.72, false));
    }
    for col in colors_seen.into_iter().take(4) {
        let by_c: Vec<GridMask> = train
            .iter()
            .map(|p| {
                let bits = p
                    .input
                    .cells
                    .iter()
                    .zip(p.output.cells.iter())
                    .map(|(&ic, &oc)| ic != oc && oc == col)
                    .collect();
                GridMask {
                    h: p.input.height,
                    w: p.input.width,
                    bits,
                }
            })
            .collect();
        if by_c.iter().any(|m| !m.is_empty_mask()) {
            out.push((by_c, 1.0, true));
        }
    }
    out
}

fn best_witness_f1(masks: &[GridMask], targets: &[(Vec<GridMask>, f32, bool)]) -> f32 {
    targets
        .iter()
        .map(|(t, wt, _)| mask_f1_mean(masks, t) * *wt)
        .fold(0.0f32, f32::max)
}

fn best_delta_witness_f1(masks: &[GridMask], targets: &[(Vec<GridMask>, f32, bool)]) -> f32 {
    targets
        .iter()
        .filter(|(_, _, is_delta)| *is_delta)
        .map(|(t, _, _)| mask_f1_mean(masks, t))
        .fold(0.0f32, f32::max)
}

#[allow(clippy::too_many_arguments)]
fn synthesize_micro_single_stage(
    train: &[GridPair],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    prev_op: Option<ConceptId>,
    budget: usize,
    allow_p0_skills: bool,
    precomputed_q512: Option<&[f32]>,
) -> (MicroSynthResult, Vec<(ConceptExpr, Vec<Grid>, f32)>) {
    let inputs: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
    let outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let total_cells = grid_total_cells(&outputs).max(1) as f32;
    let targets = compute_witness_mask_sets(train);
    let color_modes = infer_witness_color_modes(train);
    let (proposer_scores, jepa_trust): (HashMap<ConceptId, f32>, f32) =
        if let Some(p) = proposer.filter(|pr| pr.trained) {
            // M129j-1: Use closed-loop residual encoder so Stage-2/Stage-3 calls re-rank dynamically.
            let res128 = crate::object_graph_synth::encode_residual_state_128d(&inputs, &outputs);
            p.propose_scores_calibrated(&res128, &res128)
        } else {
            (HashMap::new(), 0.0)
        };
    let active_micro_skill_ids: HashSet<ConceptId> = library
        .programs
        .iter()
        .filter(|p| {
            p.status != AbstractionStatus::Retired
                && (p.arity == 1 || p.arity == 2)
                && expr_uses_only_micro_and_skills(&p.body, reg, library)
        })
        .map(|p| p.concept_id)
        .collect();
    let assoc_res = assoc_mem
        .filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
        .map(|(m, c)| {
            let owned_q512;
            let q512 = if let Some(pq) = precomputed_q512 {
                pq
            } else {
                owned_q512 = encode_residual_512d(&inputs, &outputs);
                &owned_q512
            };
            retrieve_associative_operators(m, q512, prev_op, Some(&active_micro_skill_ids), c)
        });
    let assoc_conf = assoc_res.as_ref().map(|r| r.confidence).unwrap_or(0.0);
    let assoc_score = |cid: ConceptId| -> f32 {
        assoc_res
            .as_ref()
            .and_then(|r| r.scores.get(&cid).copied())
            .unwrap_or(0.5)
    };

    let mut nodes_used = 0usize;
    let mut best_expr: Option<ConceptExpr> = None;
    let mut best_acc = 0.0f32;
    let mut best_cost = usize::MAX;
    let mut best_skills = 0usize;
    let mut exact_pool: Vec<(ConceptExpr, usize, usize, usize, String)> = Vec::new();
    let mut first_exact_at: Option<usize> = None;
    let mut seen_masks: HashSet<(u64, u64)> = HashSet::new();
    let mut seen_grids: HashSet<(u64, u64)> = HashSet::new();
    let mut pool: Vec<MaskCand> = Vec::new();
    let mut intermediates: Vec<(ConceptExpr, Vec<Grid>, f32)> = Vec::new();

    let mut consider_grid = |expr: ConceptExpr, preds: &[Grid], cost: usize, nodes_now: usize| {
        let matched = grid_matches_count(preds, &outputs) as f32;
        let acc = matched / total_cells;
        let exact = preds == outputs.as_slice();
        let skills = expr_count_skills(&expr, library);
        if exact {
            let ucost = unfolded_micro_cost(&expr, library, 0);
            let lits = expr_literal_const_count(&expr, library, 0);
            let sig = expr.canonical_signature(0);
            if first_exact_at.is_none() {
                first_exact_at = Some(nodes_now);
            }
            if !exact_pool.iter().any(|(_, _, _, _, s)| s == &sig) {
                exact_pool.push((expr.clone(), ucost, lits, skills, sig));
            }
            if best_acc < 1.0 - 1e-6
                || ucost < best_cost
                || (ucost == best_cost && skills > best_skills)
            {
                best_acc = 1.0;
                best_expr = Some(expr.clone());
                best_cost = ucost;
                best_skills = skills;
            }
        } else if best_acc < 1.0 - 1e-6
            && (acc > best_acc + 1e-5 || ((acc - best_acc).abs() <= 1e-5 && cost < best_cost))
        {
            best_acc = acc;
            best_expr = Some(expr.clone());
            best_cost = cost;
            best_skills = skills;
        }
        let gkey = grids_semantic_hash(preds);
        if seen_grids.insert(gkey) {
            intermediates.push((expr, preds.to_vec(), acc));
        }
        // Zero-overhead primitive short-circuit (`skills == 0`) returns immediately while
        // preserving any earlier Priority-0 skill hit in `exact_pool` ranked by unfolded MDL.
        // Only continue refining (+16 nodes) when we have seen a skill match and no primitive yet.
        if exact {
            if skills == 0 {
                return true;
            }
            if let Some(n0) = first_exact_at {
                if nodes_now >= n0.saturating_add(16).max(32) {
                    return true;
                }
            }
            return false;
        }
        if let Some(n0) = first_exact_at {
            if nodes_now >= n0.saturating_add(16).max(32) {
                return true;
            }
        }
        false
    };

    let finalize_single = |exact_pool: &mut Vec<(ConceptExpr, usize, usize, usize, String)>,
                           best_expr: Option<ConceptExpr>,
                           best_acc: f32,
                           nodes_used: usize,
                           best_skills: usize|
     -> MicroSynthResult {
        if !exact_pool.is_empty() {
            exact_pool.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| b.3.cmp(&a.3))
                    .then_with(|| a.4.cmp(&b.4))
            });
            let (top1, _, _, sk1, _) = exact_pool[0].clone();
            let alt = exact_pool.get(1).map(|x| x.0.clone());
            return MicroSynthResult {
                expr: Some(top1),
                alt_expr: alt,
                train_exact: true,
                best_acc: 1.0,
                nodes_used,
                skill_invocations: sk1,
            };
        }
        MicroSynthResult {
            expr: best_expr,
            alt_expr: None,
            train_exact: best_acc >= 1.0 - 1e-6,
            best_acc,
            nodes_used,
            skill_invocations: best_skills,
        }
    };

    // Priority 0: Try top-ranked unary AND arity-2 Stitch skills directly, tightly bounded
    // so learned skills never starve Stage-1a/2 primitives (and never push low-progress noise!).
    let skill_cap = if !allow_p0_skills || budget <= 6 {
        0
    } else if budget <= 56 {
        3
    } else {
        (budget / 8).clamp(4, 6)
    };
    let mut skill_order: Vec<(f32, ConceptId, u8)> = if let Some(ref ar) = assoc_res {
        // Zero-crowding Top-K gate (M129k-3, R-336): unretrieved Grid->Grid skills consume 0 nodes.
        let mut out: Vec<(f32, ConceptId, u8)> = ar
            .top_skills
            .iter()
            .filter_map(|&(cid, sc)| {
                let prog = library.get(cid)?;
                if prog.status == AbstractionStatus::Retired
                    || !(prog.arity == 1 || prog.arity == 2)
                    || !active_micro_skill_ids.contains(&cid)
                {
                    return None;
                }
                Some((sc, cid, prog.arity))
            })
            .collect();
        // Keep up to 6 zero-cost unary mask-returning skills (`body_is_mask == true` consumes
        // 0 frontier nodes in Priority 0) available alongside `ar.top_skills`.
        let mut mask_skills: Vec<(f32, ConceptId, u8)> = library
            .programs
            .iter()
            .filter(|p| {
                p.arity == 1
                    && active_micro_skill_ids.contains(&p.concept_id)
                    && !out.iter().any(|&(_, c, _)| c == p.concept_id)
                    && {
                        let mut cur = &p.body;
                        while let ConceptExpr::Compose { second, .. } = cur {
                            cur = second;
                        }
                        match cur {
                            ConceptExpr::Call { concept, .. } => reg
                                .cid_to_op
                                .get(concept)
                                .is_some_and(|op| !op.returns_grid()),
                            _ => false,
                        }
                    }
            })
            .map(|p| {
                let sc = ar.scores.get(&p.concept_id).copied().unwrap_or_else(|| {
                    proposer_scores.get(&p.concept_id).copied().unwrap_or(0.5)
                });
                (sc, p.concept_id, p.arity)
            })
            .collect();
        mask_skills.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.0.cmp(&b.1.0))
        });
        out.extend(mask_skills.into_iter().take(6));
        out
    } else {
        library
            .programs
            .iter()
            .filter(|p| active_micro_skill_ids.contains(&p.concept_id))
            .map(|p| {
                let pr = proposer_scores.get(&p.concept_id).copied().unwrap_or(0.5);
                (pr, p.concept_id, p.arity)
            })
            .collect()
    };
    skill_order.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.0.cmp(&b.1.0))
    });

    for (_, cid, arity) in &skill_order {
        if nodes_used >= skill_cap {
            break;
        }
        // Skip dimension-changing skills on same-dim tasks (`M129j` Pass 3); never hard-drop
        // low-prior skills since `skill_order` is already proposer-sorted.
        if library
            .get(*cid)
            .is_some_and(|p| expr_can_change_dims(&p.body, reg, library, 0))
        {
            continue;
        }
        let body_is_mask = library.get(*cid).is_some_and(|p| {
            let mut cur = &p.body;
            while let ConceptExpr::Compose { second, .. } = cur {
                cur = second;
            }
            match cur {
                ConceptExpr::Call { concept, .. } => reg
                    .cid_to_op
                    .get(concept)
                    .is_some_and(|op| !op.returns_grid()),
                _ => false,
            }
        });
        if *arity == 1 {
            let expr = ConceptExpr::Call {
                concept: *cid,
                args: vec![ConceptExpr::Var(0)],
            };
            if body_is_mask {
                if let Some(ms) = eval_mask_expr_batch(&expr, &inputs, reg, library) {
                    if ms.iter().any(|m| !m.is_empty_mask()) {
                        let mk = masks_semantic_hash(&ms);
                        if seen_masks.insert(mk) {
                            let sc = best_delta_witness_f1(&ms, &targets);
                            pool.push(MaskCand {
                                expr,
                                masks: ms,
                                score: sc,
                                cost: 1,
                            });
                        }
                    }
                }
                continue;
            }
            nodes_used += 1;
            if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                if consider_grid(expr.clone(), &preds, 1, nodes_used) {
                    return (
                        finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                        intermediates,
                    );
                }
            } else if let Some(ms) = eval_mask_expr_batch(&expr, &inputs, reg, library) {
                let mk = masks_semantic_hash(&ms);
                if seen_masks.insert(mk) {
                    let sc = best_delta_witness_f1(&ms, &targets);
                    pool.push(MaskCand {
                        expr,
                        masks: ms,
                        score: sc,
                        cost: 1,
                    });
                }
            }
        } else {
            // Arity-2 skill: try top inferred color modes as arg 2 (handles color-abstracted skills!).
            for &cm in color_modes.iter().take(4) {
                if nodes_used >= skill_cap {
                    break;
                }
                nodes_used += 1;
                let expr = ConceptExpr::Call {
                    concept: *cid,
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(cm)),
                    ],
                };
                if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                    if consider_grid(expr, &preds, 1, nodes_used) {
                        return (
                            finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                            intermediates,
                        );
                    }
                } else {
                    break;
                }
            }
        }
    }

    // Also try painting directly with any high-delta-witness-matching Stitch mask skill!
    for mc in &pool {
        if mc.score >= 0.92 && nodes_used < budget {
            for &cm in color_modes.iter().take(4) {
                if nodes_used >= budget {
                    break;
                }
                nodes_used += 1;
                let expr = ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::GridPaintMask),
                    args: vec![
                        ConceptExpr::Var(0),
                        mc.expr.clone(),
                        ConceptExpr::Const(ConceptValue::Int(cm)),
                    ],
                };
                if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                    if consider_grid(expr, &preds, mc.cost + 1, nodes_used) {
                        return (
                            finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                            intermediates,
                        );
                    }
                }
            }
        }
    }

    // Stage 1a: Seed base masks (NonZero, ColorEq, CoordMod, Border).
    let target_has_full = targets
        .iter()
        .any(|(ts, _, _)| ts.iter().all(|m| m.count_true() == m.bits.len()));
    type FgBgPair<'a> = (&'a ConceptExpr, &'a Option<Vec<GridMask>>, &'a ConceptExpr, &'a Option<Vec<GridMask>>);
    let mut add_mask_opt = |expr: ConceptExpr, cost: usize, pair_with: Option<FgBgPair<'_>>| {
        if let Some(ms) = eval_mask_expr_batch(&expr, &inputs, reg, library) {
            let all_full = ms.iter().all(|m| m.count_true() == m.bits.len());
            if ms.iter().any(|m| !m.is_empty_mask()) && (!all_full || target_has_full) {
                let mk = masks_semantic_hash(&ms);
                if seen_masks.insert(mk) {
                    let sc = best_witness_f1(&ms, &targets);
                    pool.push(MaskCand {
                        expr: expr.clone(),
                        masks: ms.clone(),
                        score: sc,
                        cost,
                    });
                }
            }
            if let Some((e_nz, c_nz, e_bg, c_bg)) = pair_with {
                for (tag_expr, tag_ms_opt) in [(e_nz, c_nz), (e_bg, c_bg)] {
                    let Some(t_ms) = tag_ms_opt else {
                        continue;
                    };
                    if t_ms.len() != ms.len() {
                        continue;
                    }
                    let mut inter = Vec::with_capacity(ms.len());
                    let mut ok = true;
                    for (a, b) in t_ms.iter().zip(&ms) {
                        if a.h != b.h || a.w != b.w {
                            ok = false;
                            break;
                        }
                        inter.push(GridMask {
                            h: a.h,
                            w: a.w,
                            bits: a.bits.iter().zip(&b.bits).map(|(&x, &y)| x && y).collect(),
                        });
                    }
                    if ok {
                        let af = inter.iter().all(|m| m.count_true() == m.bits.len());
                        if inter.iter().any(|m| !m.is_empty_mask()) && (!af || target_has_full) {
                            let mk = masks_semantic_hash(&inter);
                            if seen_masks.insert(mk) {
                                let sc = best_witness_f1(&inter, &targets);
                                pool.push(MaskCand {
                                    expr: ConceptExpr::Call {
                                        concept: reg.cid(VisualMicroOp::MaskAnd),
                                        args: vec![tag_expr.clone(), expr.clone()],
                                    },
                                    masks: inter,
                                    score: sc,
                                    cost: cost + 1,
                                });
                            }
                        }
                    }
                }
            }
        }
    };

    let base_nz = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNonZero),
        args: vec![ConceptExpr::Var(0)],
    };
    add_mask_opt(base_nz.clone(), 1, None);
    let base_bg = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNot),
        args: vec![base_nz.clone()],
    };
    add_mask_opt(base_bg.clone(), 2, None);
    // Border mask: min(r,H-1-r)==0 OR min(c,W-1-c)==0
    let b_row = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskCoordMod),
        args: vec![
            ConceptExpr::Var(0),
            ConceptExpr::Const(ConceptValue::Int(4)),
            ConceptExpr::Const(ConceptValue::Int(8)),
            ConceptExpr::Const(ConceptValue::Int(0)),
        ],
    };
    let b_col = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskCoordMod),
        args: vec![
            ConceptExpr::Var(0),
            ConceptExpr::Const(ConceptValue::Int(5)),
            ConceptExpr::Const(ConceptValue::Int(8)),
            ConceptExpr::Const(ConceptValue::Int(0)),
        ],
    };
    let border = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskOr),
        args: vec![b_row, b_col],
    };
    add_mask_opt(border.clone(), 3, None);
    // Pre-cache base_nz and base_bg masks so stencil/ray/shift/reflect masks immediately
    // generate `base_nz & s` and `base_bg & s` in memory with ZERO extra AST evals!
    let nz_cached = eval_mask_expr_batch(&base_nz, &inputs, reg, library);
    let bg_cached = eval_mask_expr_batch(&base_bg, &inputs, reg, library);
    let fg_bg = Some((&base_nz, &nz_cached, &base_bg, &bg_cached));
    // Checkerboard parity mask: (r+c) % 2 == 0 and == 1
    for rem in [0i64, 1] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskCoordMod),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(2)),
                    ConceptExpr::Const(ConceptValue::Int(2)),
                    ConceptExpr::Const(ConceptValue::Int(rem)),
                ],
            },
            1,
            fg_bg,
        );
    }
    // Common fg colors from input grids (dom/rarest + top 2 exact).
    for cm in [-1i64, -2] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskColorEq),
                args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(cm))],
            },
            1,
            None,
        );
    }

    // Key derived universal masks from `base_nz` & `border` (cheap & high-signal):
    // - 4-neighbor & 8-neighbor counts (outline, interior, halo, Conway birth, endpoints, junctions)
    for (op, lo, hi) in [
        (VisualMicroOp::MaskN4Count, 0i64, 3i64), // touches bg (outline when & fg)
        (VisualMicroOp::MaskN4Count, 4, 4),       // strictly interior (when & fg)
        (VisualMicroOp::MaskN4Count, 1, 4),       // dilated 4-halo (when & bg)
        (VisualMicroOp::MaskN4Count, 1, 1),       // endpoint / isolated adj
        (VisualMicroOp::MaskN4Count, 3, 4),       // T-junction / hub
        (VisualMicroOp::MaskN4Count, 0, 0),       // isolated pixel
        (VisualMicroOp::MaskN8Count, 2, 8),       // Moore halo >= 2
        (VisualMicroOp::MaskN8Count, 3, 3),       // Conway birth == 3
        (VisualMicroOp::MaskN8Count, 0, 0),       // strictly isolated 8-conn
    ] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(op),
                args: vec![
                    base_nz.clone(),
                    ConceptExpr::Const(ConceptValue::Int(lo)),
                    ConceptExpr::Const(ConceptValue::Int(hi)),
                ],
            },
            2,
            fg_bg,
        );
    }
    // Enclosed holes: !flood(border, fg, 4) & !fg
    let outside_4 = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskFloodFrom),
        args: vec![
            border.clone(),
            base_nz.clone(),
            ConceptExpr::Const(ConceptValue::Int(4)),
        ],
    };
    let not_outside = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNot),
        args: vec![outside_4],
    };
    let holes = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskAnd),
        args: vec![not_outside, base_bg.clone()],
    };
    add_mask_opt(holes, 5, None);
    // Horizontal & vertical between-walls rays.
    let ray_u = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskRayVisible),
        args: vec![base_nz.clone(), ConceptExpr::Const(ConceptValue::Int(0))],
    };
    let ray_d = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskRayVisible),
        args: vec![base_nz.clone(), ConceptExpr::Const(ConceptValue::Int(1))],
    };
    let ray_l = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskRayVisible),
        args: vec![base_nz.clone(), ConceptExpr::Const(ConceptValue::Int(2))],
    };
    let ray_r = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskRayVisible),
        args: vec![base_nz.clone(), ConceptExpr::Const(ConceptValue::Int(3))],
    };
    let between_h = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskAnd),
        args: vec![ray_l, ray_r],
    };
    let between_v = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskAnd),
        args: vec![ray_u, ray_d],
    };
    add_mask_opt(between_h, 3, fg_bg);
    add_mask_opt(between_v, 3, fg_bg);
    // H-mirror & V-mirror reflection masks (gap completion / symmetry).
    for ax in [0i64, 1, 2] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskReflect),
                args: vec![base_nz.clone(), ConceptExpr::Const(ConceptValue::Int(ax))],
            },
            2,
            fg_bg,
        );
    }
    // M129j-3: Symmetry-completion masks (`MaskSymmetryAxis`: auto-best, H, V, D1, D2).
    for ax in [0i64, 1, 2, 3, 4] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskSymmetryAxis),
                args: vec![base_nz.clone(), ConceptExpr::Const(ConceptValue::Int(ax))],
            },
            2,
            fg_bg,
        );
    }
    // M129j-3: Obstacle-stopped ray casts from rarest/dominant fg seeds against remaining fg.
    let seed_rarest = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskColorEq),
        args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-2))],
    };
    let obs_dom = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskColorEq),
        args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-1))],
    };
    for dm in [8i64, 0, 1, 2, 3] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskRayCast),
                args: vec![
                    seed_rarest.clone(),
                    obs_dom.clone(),
                    ConceptExpr::Const(ConceptValue::Int(dm)),
                ],
            },
            3,
            fg_bg,
        );
    }
    // M129j-3: Pairwise spatial-relation selection (rarest/dom fg components relative to dom/rarest).
    for rel in [0i64, 1, 2, 3, 4, 5, 6, 7] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskSpatialRelation),
                args: vec![
                    obs_dom.clone(),
                    seed_rarest.clone(),
                    ConceptExpr::Const(ConceptValue::Int(rel)),
                ],
            },
            3,
            None,
        );
    }
    for rel in [4i64, 5, 6] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskSpatialRelation),
                args: vec![
                    seed_rarest.clone(),
                    obs_dom.clone(),
                    ConceptExpr::Const(ConceptValue::Int(rel)),
                ],
            },
            3,
            None,
        );
    }
    // M129j Pass 2: Largest-component reference for universal multi-object spatial relations.
    let largest_comp = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskComponentSelect),
        args: vec![
            ConceptExpr::Var(0),
            ConceptExpr::Const(ConceptValue::Int(0)),
            ConceptExpr::Const(ConceptValue::Int(0)),
        ],
    };
    for rel in [0i64, 1, 2, 3, 6] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskSpatialRelation),
                args: vec![
                    base_nz.clone(),
                    largest_comp.clone(),
                    ConceptExpr::Const(ConceptValue::Int(rel)),
                ],
            },
            3,
            None,
        );
    }
    // Single-step shifts (drop shadows / directional halos).
    for &(dr, dc) in &[(1i64, 1i64), (1, 0), (0, 1), (-1, 0), (0, -1), (-1, -1)] {
        add_mask_opt(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskShift),
                args: vec![
                    base_nz.clone(),
                    ConceptExpr::Const(ConceptValue::Int(dr)),
                    ConceptExpr::Const(ConceptValue::Int(dc)),
                ],
            },
            2,
            fg_bg,
        );
    }
    // Parity-symmetric grid center mask (`Center`).
    add_mask_opt(
        ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskCoordMod),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Const(ConceptValue::Int(6)),
                ConceptExpr::Const(ConceptValue::Int(1)),
                ConceptExpr::Const(ConceptValue::Int(0)),
            ],
        },
        1,
        fg_bg,
    );
    // Connected-component structural selectors + inverted keep-only masks.
    // Includes morphological 2x2 opening (23) and 1px barnacle/speckle removal (24).
    for conn in [0i64, 1, 2, 3] {
        for rkey in 0..=24i64 {
            if (conn == 1 || conn == 3)
                && !matches!(rkey, 0 | 1 | 2 | 8 | 9 | 13 | 15 | 21 | 23 | 24)
            {
                continue;
            }
            let comp_e = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskComponentSelect),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(conn)),
                    ConceptExpr::Const(ConceptValue::Int(rkey)),
                ],
            };
            add_mask_opt(comp_e.clone(), 2, None);
            add_mask_opt(
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskNot),
                    args: vec![comp_e],
                },
                3,
                None,
            );
        }
    }

    // Stage 1b: Boolean pair intersections/unions/xors among top-scored masks.
    // Apply calibrated proposer + AssociativeMemory nudges before sorting `pool`.
    if jepa_trust > 1e-4 || assoc_conf > 1e-4 {
        for mc in &mut pool {
            if jepa_trust > 1e-4 {
                let op_p = expr_head_proposer_score(&mc.expr, &proposer_scores);
                mc.score += 0.04 * jepa_trust * (op_p - 0.5);
            }
            if let Some(ref ar) = assoc_res {
                if assoc_conf > 1e-4 && mc.score < 0.98 {
                    let op_a = expr_head_proposer_score(&mc.expr, &ar.scores).clamp(0.48, 0.92);
                    mc.score = (mc.score + 0.03 * assoc_conf * (op_a - 0.5)).min(0.975);
                }
            }
        }
    }
    pool.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cost.cmp(&b.cost))
    });
    let mut top_a: Vec<MaskCand> = Vec::with_capacity(22);
    let mut comp_added = 0usize;
    let is_comp_expr = |e: &ConceptExpr| -> bool {
        match e {
            ConceptExpr::Call { concept, args } => {
                reg.cid_to_op.get(concept) == Some(&VisualMicroOp::MaskComponentSelect)
                    || (reg.cid_to_op.get(concept) == Some(&VisualMicroOp::MaskNot)
                        && args.first().is_some_and(|inner| {
                            matches!(inner, ConceptExpr::Call { concept: c2, .. } if reg.cid_to_op.get(c2) == Some(&VisualMicroOp::MaskComponentSelect))
                        }))
            }
            _ => false,
        }
    };
    for mc in &pool {
        if top_a.len() >= 18 {
            break;
        }
        if is_comp_expr(&mc.expr) {
            if comp_added >= 6 {
                continue;
            }
            comp_added += 1;
        }
        top_a.push(mc.clone());
    }
    // Always guarantee `base_nz` and `base_bg` participate in Stage 1b pairs.
    let nz_sig = base_nz.canonical_signature(0);
    let bg_sig = base_bg.canonical_signature(0);
    for core_sig in [&nz_sig, &bg_sig] {
        if !top_a.iter().any(|c| c.expr.canonical_signature(0) == *core_sig) {
            if let Some(found) = pool.iter().find(|c| c.expr.canonical_signature(0) == *core_sig) {
                top_a.push(found.clone());
            }
        }
    }
    let mut pair_cands: Vec<MaskCand> = Vec::new();
    for i in 0..top_a.len() {
        for j in 0..top_a.len() {
            if i == j {
                continue;
            }
            for &bop in &[VisualMicroOp::MaskAnd, VisualMicroOp::MaskOr, VisualMicroOp::MaskXor] {
                if matches!(bop, VisualMicroOp::MaskOr | VisualMicroOp::MaskXor) && j < i {
                    continue;
                }
                if top_a[i].masks.len() != top_a[j].masks.len() {
                    continue;
                }
                let mut combined = Vec::with_capacity(top_a[i].masks.len());
                let mut ok = true;
                for (ma, mb) in top_a[i].masks.iter().zip(top_a[j].masks.iter()) {
                    if ma.h != mb.h || ma.w != mb.w {
                        ok = false;
                        break;
                    }
                    let bits = match bop {
                        VisualMicroOp::MaskAnd => {
                            ma.bits.iter().zip(&mb.bits).map(|(&a, &b)| a && b).collect()
                        }
                        VisualMicroOp::MaskOr => {
                            ma.bits.iter().zip(&mb.bits).map(|(&a, &b)| a || b).collect()
                        }
                        _ => ma.bits.iter().zip(&mb.bits).map(|(&a, &b)| a ^ b).collect(),
                    };
                    combined.push(GridMask {
                        h: ma.h,
                        w: ma.w,
                        bits,
                    });
                }
                let all_full = combined.iter().all(|m| m.count_true() == m.bits.len());
                if ok
                    && combined.iter().any(|m| !m.is_empty_mask())
                    && (!all_full || target_has_full)
                {
                    let sc = best_witness_f1(&combined, &targets);
                    if sc > top_a[i].score.max(top_a[j].score) + 0.02 || sc >= 0.99 {
                        let mk = masks_semantic_hash(&combined);
                        if seen_masks.insert(mk) {
                            let expr = ConceptExpr::Call {
                                concept: reg.cid(bop),
                                args: vec![top_a[i].expr.clone(), top_a[j].expr.clone()],
                            };
                            pair_cands.push(MaskCand {
                                expr,
                                masks: combined,
                                score: sc,
                                cost: top_a[i].cost + top_a[j].cost + 1,
                            });
                        }
                    }
                }
            }
        }
    }
    pool.extend(pair_cands);
    pool.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cost.cmp(&b.cost))
    });

    // Stage 2: Paint top-ranked masks, dynamically letting AssociativeMemory promote
    // GridSlideMask / GridShift / GridPeriodicTile ahead of GridPaintMask when confident.
    let paint_budget = pool.iter().take(18).cloned().collect::<Vec<_>>();
    let top_paint_exact = targets.first().is_some_and(|(chg, _, _)| {
        pool.first()
            .is_some_and(|mc| mask_f1_mean(&mc.masks, chg) >= 0.95)
    });
    // M129k-3 / M141-3: Let AssociativeMemory dynamically promote GridShift / GridSlideMask /
    // GridPeriodicTile ahead of GridPaintMask when Object-File Delta + Hopfield/CSLS favor them
    // (never overriding an exact >= 0.95 paint witness!).
    let shift_first = !top_paint_exact
        && budget >= 6
        && assoc_conf > 0.12
        && assoc_score(reg.cid(VisualMicroOp::GridShift))
            > assoc_score(reg.cid(VisualMicroOp::GridPaintMask)) + 0.05;
    let slide_first = !top_paint_exact
        && budget >= 8
        && assoc_conf > 0.20
        && assoc_score(reg.cid(VisualMicroOp::GridSlideMask))
            > assoc_score(reg.cid(VisualMicroOp::GridPaintMask)) + 0.04;
    if shift_first {
        for &(dr, dc) in &[(1i64, 0i64), (-1, 0), (0, 1), (0, -1), (1, 1)] {
            if nodes_used >= budget {
                break;
            }
            nodes_used += 1;
            let expr = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridShift),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(dr)),
                    ConceptExpr::Const(ConceptValue::Int(dc)),
                ],
            };
            if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                if consider_grid(expr, &preds, 1, nodes_used) {
                    return (
                        finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                        intermediates,
                    );
                }
            }
        }
    }

    let stage2_order = if slide_first {
        [false, true]
    } else {
        [true, false]
    };
    for do_paint in stage2_order {
        if do_paint {
            // Pass 2a: top 4 color modes across top 10 masks (interleaves literal colors + -3/-4).
            for mc in paint_budget.iter().take(10) {
                if mc.score < 0.20 {
                    continue;
                }
                for &cm in color_modes.iter().take(4) {
                    if nodes_used >= budget {
                        break;
                    }
                    nodes_used += 1;
                    let expr = ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridPaintMask),
                        args: vec![
                            ConceptExpr::Var(0),
                            mc.expr.clone(),
                            ConceptExpr::Const(ConceptValue::Int(cm)),
                        ],
                    };
                    if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                        if consider_grid(expr, &preds, mc.cost + 1, nodes_used) {
                            return (
                                finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                                intermediates,
                            );
                        }
                    }
                }
                if nodes_used >= budget {
                    break;
                }
            }
        } else if budget > 24 || (budget >= 8 && slide_first) {
            // M141-3: Unlocked for Stage-2/3 Compose subgoals when Hopfield explicitly predicts
            // `GridSlideMask` (`budget >= 8 && slide_first`), breaking the old `budget > 24` cliff
            // without bloating paint-only subgoal branches at `budget <= 24`!
            if !shift_first {
                for &(dr, dc) in &[(1i64, 0i64), (-1, 0), (0, 1), (0, -1), (1, 1)] {
                    if nodes_used >= budget {
                        break;
                    }
                    nodes_used += 1;
                    let expr = ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridShift),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(dr)),
                            ConceptExpr::Const(ConceptValue::Int(dc)),
                        ],
                    };
                    if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                        if consider_grid(expr, &preds, 1, nodes_used) {
                            return (
                                finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                                intermediates,
                            );
                        }
                    }
                }
            }
            let any_periodic = inputs.iter().any(|g| {
                let bg = GridState::from_input(g).bg;
                grid_has_nontrivial_period(g, bg)
            });
            if any_periodic {
                for pmode in [0i64, 1, 2] {
                    if nodes_used >= budget {
                        break;
                    }
                    nodes_used += 1;
                    let expr = ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridPeriodicTile),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(pmode)),
                        ],
                    };
                    if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                        if consider_grid(expr, &preds, 2, nodes_used) {
                            return (
                                finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                                intermediates,
                            );
                        }
                    }
                }
            }
            if nodes_used < budget {
                nodes_used += 1;
                let expr = ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::GridResample),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(2)),
                        ConceptExpr::Const(ConceptValue::Int(7)),
                    ],
                };
                if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                    if consider_grid(expr, &preds, 1, nodes_used) {
                        return (
                            finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                            intermediates,
                        );
                    }
                }
            }
            let mut slide_masks: Vec<ConceptExpr> = vec![base_nz.clone()];
            let mut slide_sigs: HashSet<String> = HashSet::new();
            slide_sigs.insert(nz_sig.clone());
            for mc in &pool {
                if slide_masks.len() >= 6 {
                    break;
                }
                let s = mc.expr.canonical_signature(0);
                if slide_sigs.insert(s) {
                    slide_masks.push(mc.expr.clone());
                }
            }
            let max_slide_n = if slide_first {
                (budget / 2).clamp(8, 34)
            } else if budget <= 24 {
                (budget / 2).clamp(6, 12)
            } else {
                (budget / 4).clamp(8, 28)
            };
            let slide_cap = (nodes_used + max_slide_n).min(budget);
            for mexpr in slide_masks.into_iter().take(if budget <= 24 { 2 } else { 3 }) {
                for dm in [12i64, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16] {
                    if nodes_used >= slide_cap {
                        break;
                    }
                    nodes_used += 1;
                    let expr = ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridSlideMask),
                        args: vec![
                            ConceptExpr::Var(0),
                            mexpr.clone(),
                            ConceptExpr::Const(ConceptValue::Int(dm)),
                        ],
                    };
                    if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                        if consider_grid(expr, &preds, 2, nodes_used) {
                            return (
                                finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                                intermediates,
                            );
                        }
                    }
                }
                if nodes_used >= slide_cap {
                    break;
                }
            }
        }
    }

    // Pass 2b: remaining color modes/masks up to budget.
    for mc in &paint_budget {
        for &cm in &color_modes {
            if nodes_used >= budget {
                break;
            }
            nodes_used += 1;
            let expr = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridPaintMask),
                args: vec![
                    ConceptExpr::Var(0),
                    mc.expr.clone(),
                    ConceptExpr::Const(ConceptValue::Int(cm)),
                ],
            };
            if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                if consider_grid(expr, &preds, mc.cost + 1, nodes_used) {
                    return (
                        finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
                        intermediates,
                    );
                }
            }
        }
        if nodes_used >= budget {
            break;
        }
    }

    // Keep top intermediates sorted by monotone subset progress + learned skill bonus,
    // deduplicating by mask structure so Stage-3 Compose explores diverse topological steps!
    intermediates.sort_by(|a, b| {
        let ja = if jepa_trust > 1e-4 {
            0.06 * jepa_trust * (expr_head_proposer_score(&a.0, &proposer_scores) - 0.5)
        } else {
            0.0
        };
        let jb = if jepa_trust > 1e-4 {
            0.06 * jepa_trust * (expr_head_proposer_score(&b.0, &proposer_scores) - 0.5)
        } else {
            0.0
        };
        let aa = assoc_res
            .as_ref()
            .filter(|_| assoc_conf > 1e-4)
            .map(|ar| 0.14 * assoc_conf * (expr_head_proposer_score(&a.0, &ar.scores) - 0.5))
            .unwrap_or(0.0);
        let ab = assoc_res
            .as_ref()
            .filter(|_| assoc_conf > 1e-4)
            .map(|ar| 0.14 * assoc_conf * (expr_head_proposer_score(&b.0, &ar.scores) - 0.5))
            .unwrap_or(0.0);
        let sa = compose_progress_score(&a.0, &a.1, &inputs, &outputs, a.2, library) + ja + aa;
        let sb = compose_progress_score(&b.0, &b.1, &inputs, &outputs, b.2, library) + jb + ab;
        sb.partial_cmp(&sa).unwrap_or(Ordering::Equal)
    });
    let mut diverse_inter: Vec<(ConceptExpr, Vec<Grid>, f32)> = Vec::with_capacity(12);
    let mut seen_mask_sigs: HashSet<String> = HashSet::new();
    for item in intermediates {
        let msig = match &item.0 {
            ConceptExpr::Call { args, .. } if args.len() >= 2 => args[1].canonical_signature(0),
            other => other.canonical_signature(0),
        };
        if seen_mask_sigs.insert(msig) {
            diverse_inter.push(item);
            if diverse_inter.len() >= 12 {
                break;
            }
        }
    }
    let intermediates = diverse_inter;

    (
        finalize_single(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills),
        intermediates,
    )
}

/// Scores an intermediate grid state for Stage-3 `Compose` & near-miss residual chaining:
/// rewards learned `Stitch` skill usage and clean monotone subset progress (changes agreeing
/// with target delta without corrupting already-correct pixels).
pub(crate) fn compose_progress_score(
    expr: &ConceptExpr,
    mids: &[Grid],
    inputs: &[Grid],
    outputs: &[Grid],
    raw_acc: f32,
    library: &ConceptProgramLibrary,
) -> f32 {
    let mut bonus = if expr_count_skills(expr, library) > 0 {
        0.08
    } else {
        0.0
    };
    let mut agreed_changes = 0usize;
    let mut total_changes = 0usize;
    let mut target_changes = 0usize;
    for ((mid, inp), tgt) in mids.iter().zip(inputs.iter()).zip(outputs.iter()) {
        if mid.height != inp.height
            || mid.width != inp.width
            || mid.height != tgt.height
            || mid.width != tgt.width
        {
            continue;
        }
        for ((&mc, &ic), &tc) in mid.cells.iter().zip(&inp.cells).zip(&tgt.cells) {
            if ic != tc {
                target_changes += 1;
            }
            if mc != ic {
                total_changes += 1;
                if mc == tc {
                    agreed_changes += 1;
                }
            }
        }
    }
    if total_changes > 0 && target_changes > 0 {
        let prec = agreed_changes as f32 / total_changes as f32;
        if prec >= 0.80 && agreed_changes > 0 {
            bonus += 0.12 * prec;
        } else if prec < 0.25 {
            bonus -= 0.08;
        }
    }
    raw_acc + bonus
}

/// Deductive variable-dimension structural synthesis (`GridCropMask`, `GridSubgrid`,
/// `GridResample`, matching `Stitch` skills, plus optional post-crop same-dim refinement).
pub(crate) fn synthesize_micro_vardim_expr(
    train: &[GridPair],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    prev_op: Option<ConceptId>,
    max_nodes: usize,
) -> MicroSynthResult {
    let inputs: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
    let outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let expected_dims: Vec<(usize, usize)> = outputs.iter().map(|g| (g.height, g.width)).collect();
    let mut nodes_used = 0usize;
    let mut best_expr: Option<ConceptExpr> = None;
    let mut best_acc = 0.0f32;
    let mut best_skills = 0usize;
    let mut exact_pool: Vec<(ConceptExpr, usize, usize, usize, String)> = Vec::new();
    let mut first_exact_at: Option<usize> = None;
    let mut crop_matches: Vec<(ConceptExpr, Vec<Grid>)> = Vec::new();

    let finalize_vd = |exact_pool: &mut Vec<(ConceptExpr, usize, usize, usize, String)>,
                       best_expr: Option<ConceptExpr>,
                       best_acc: f32,
                       nodes_used: usize,
                       best_skills: usize|
     -> MicroSynthResult {
        if !exact_pool.is_empty() {
            exact_pool.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| b.3.cmp(&a.3))
                    .then_with(|| a.4.cmp(&b.4))
            });
            let (top1, _, _, sk1, _) = exact_pool[0].clone();
            let alt = exact_pool.get(1).map(|x| x.0.clone());
            return MicroSynthResult {
                expr: Some(top1),
                alt_expr: alt,
                train_exact: true,
                best_acc: 1.0,
                nodes_used,
                skill_invocations: sk1,
            };
        }
        MicroSynthResult {
            expr: best_expr,
            alt_expr: None,
            train_exact: best_acc >= 1.0 - 1e-6,
            best_acc,
            nodes_used,
            skill_invocations: best_skills,
        }
    };

    let mut eval_cand = |expr: ConceptExpr,
                         preds: &[Grid],
                         nodes_now: usize,
                         best_expr: &mut Option<ConceptExpr>,
                         best_acc: &mut f32,
                         best_skills: &mut usize|
     -> Option<MicroSynthResult> {
        let exact = preds == outputs.as_slice();
        let skills = expr_count_skills(&expr, library);
        if exact {
            let ucost = unfolded_micro_cost(&expr, library, 0);
            let lits = expr_literal_const_count(&expr, library, 0);
            let sig = expr.canonical_signature(0);
            if first_exact_at.is_none() {
                first_exact_at = Some(nodes_now);
            }
            if !exact_pool.iter().any(|(_, _, _, _, s)| s == &sig) {
                exact_pool.push((expr.clone(), ucost, lits, skills, sig));
            }
            *best_expr = Some(expr);
            *best_acc = 1.0;
            *best_skills = skills;
            if skills == 0
                || first_exact_at.is_some_and(|n0| nodes_now >= n0.saturating_add(14))
            {
                return Some(finalize_vd(
                    &mut exact_pool,
                    best_expr.clone(),
                    *best_acc,
                    nodes_now,
                    *best_skills,
                ));
            }
            return None;
        }
        let dims_ok = preds
            .iter()
            .zip(&expected_dims)
            .all(|(g, &(h, w))| g.height == h && g.width == w);
        if dims_ok {
            let total = grid_total_cells(&outputs).max(1) as f32;
            let acc = grid_matches_count(preds, &outputs) as f32 / total;
            if *best_acc < 1.0 - 1e-6 && acc > *best_acc + 1e-5 {
                *best_acc = acc;
                *best_expr = Some(expr);
                *best_skills = skills;
            }
        }
        if first_exact_at.is_some_and(|n0| nodes_now >= n0.saturating_add(14)) {
            return Some(finalize_vd(
                &mut exact_pool,
                best_expr.clone(),
                *best_acc,
                nodes_now,
                *best_skills,
            ));
        }
        None
    };

    // 1. Active unary dimension-changing Stitch skills (capped at 4 ranked by proposer/support
    //    so same-dim skills never burn variable-dim budget in `TopBottom2D`/`AboveBelow`!).
    let vd_prop_scores = proposer
        .filter(|p| p.trained)
        .map(|p| {
            let d128 = task_pure_delta_128d(train);
            p.propose_scores_calibrated(&d128, &d128).0
        });
    let active_vd_skill_ids: HashSet<ConceptId> = library
        .programs
        .iter()
        .filter(|prog| {
            prog.status != AbstractionStatus::Retired
                && prog.arity == 1
                && expr_uses_only_micro_and_skills(&prog.body, reg, library)
                && expr_can_change_dims(&prog.body, reg, library, 0)
        })
        .map(|prog| prog.concept_id)
        .collect();
    let vd_assoc = assoc_mem
        .filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
        .map(|(m, c)| {
            let q512 = encode_residual_512d(&inputs, &outputs);
            retrieve_associative_operators(m, &q512, prev_op, Some(&active_vd_skill_ids), c)
        });
    // M141-3: Check top-3 Wake dimension-changing episodes (`raw_cos >= 0.72`, `<= 3` nodes).
    if let Some((am, acfg)) = assoc_mem.filter(|(m, c)| {
        c.enabled && m.hopfield_step_bank().episode_count() > 0
    }) {
        let q512 = encode_residual_512d(&inputs, &outputs);
        let ep_hits = retrieve_associative_episodes(am, &q512, acfg, 3);
        let ep_cap = (nodes_used + 3).min(max_nodes);
        for (ep_expr, _, raw_cos) in ep_hits {
            if nodes_used >= ep_cap || raw_cos < 0.72 {
                break;
            }
            if !expr_uses_only_micro_and_skills(&ep_expr, reg, library)
                || !expr_can_change_dims(&ep_expr, reg, library, 0)
            {
                continue;
            }
            nodes_used += 1;
            if let Some(preds) = eval_grid_expr_batch(&ep_expr, &inputs, reg, library) {
                if let Some(hit) = eval_cand(
                    ep_expr,
                    &preds,
                    nodes_used,
                    &mut best_expr,
                    &mut best_acc,
                    &mut best_skills,
                ) {
                    return hit;
                }
            }
        }
    }
    let mut vd_skills: Vec<(f32, usize, ConceptId)> = if let Some(ref ar) = vd_assoc {
        ar.top_skills
            .iter()
            .filter_map(|&(cid, sc)| {
                if !active_vd_skill_ids.contains(&cid) {
                    return None;
                }
                let sup = library.get(cid).map(|p| p.support).unwrap_or(0);
                Some((sc, sup, cid))
            })
            .collect()
    } else {
        library
            .programs
            .iter()
            .filter(|prog| active_vd_skill_ids.contains(&prog.concept_id))
            .map(|prog| {
                let pr = vd_prop_scores
                    .as_ref()
                    .and_then(|m| m.get(&prog.concept_id).copied())
                    .unwrap_or(0.5);
                (pr, prog.support, prog.concept_id)
            })
            .collect()
    };
    vd_skills.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.0.cmp(&b.2.0))
    });
    for (_, _, cid) in vd_skills.into_iter().take(4) {
        if nodes_used >= max_nodes {
            break;
        }
        nodes_used += 1;
        let expr = ConceptExpr::Call {
            concept: cid,
            args: vec![ConceptExpr::Var(0)],
        };
        if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
            if let Some(hit) = eval_cand(
                expr,
                &preds,
                nodes_used,
                &mut best_expr,
                &mut best_acc,
                &mut best_skills,
            ) {
                return hit;
            }
        }
    }

    // 2. GridSubgrid (dimension-aware pruning: skip divider panel select when no divider exists,
    //    and skip tiling when output is strictly smaller than input).
    let any_smaller = train
        .iter()
        .any(|p| p.output.height < p.input.height || p.output.width < p.input.width);
    let all_smaller_both = train
        .iter()
        .all(|p| p.output.height < p.input.height && p.output.width < p.input.width);
    let any_larger = train
        .iter()
        .any(|p| p.output.height > p.input.height || p.output.width > p.input.width);
    let has_divider = train.iter().any(|p| {
        let g = &p.input;
        let (h, w) = (g.height, g.width);
        let row_div = (1..h.saturating_sub(1)).any(|r| {
            let first = g.cells[r * w];
            (0..w).all(|c| g.cells[r * w + c] == first)
        });
        let col_div = (1..w.saturating_sub(1)).any(|c| {
            let first = g.cells[c];
            (0..h).all(|r| g.cells[r * w + c] == first)
        });
        row_div || col_div
    });
    let mut subgrid_specs: Vec<(i64, i64)> = Vec::new();
    if has_divider {
        subgrid_specs.extend([(0, 4), (0, -1), (0, -2), (0, 0), (0, 1), (0, 2), (0, 3)]);
    }
    subgrid_specs.extend([
        (1, 0), (1, 1), (1, 2), (1, 3),
        (1, 4), (1, 5), (1, 6), (1, 7),
        (1, 8), (1, 9), (1, 10), (1, 11),
    ]);
    if !all_smaller_both {
        subgrid_specs.extend([(2, 0), (2, 1), (2, 2), (2, 3), (2, 4)]);
    }
    for (mode, param) in subgrid_specs {
        if nodes_used >= max_nodes {
            break;
        }
        nodes_used += 1;
        let expr = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::GridSubgrid),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Const(ConceptValue::Int(mode)),
                ConceptExpr::Const(ConceptValue::Int(param)),
            ],
        };
        if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
            let dims_ok = preds
                .iter()
                .zip(&expected_dims)
                .all(|(g, &(h, w))| g.height == h && g.width == w);
            if let Some(hit) = eval_cand(
                expr.clone(),
                &preds,
                nodes_used,
                &mut best_expr,
                &mut best_acc,
                &mut best_skills,
            ) {
                return hit;
            }
            if dims_ok && crop_matches.len() < 3 {
                crop_matches.push((expr, preds));
            }
        }
    }

    // 3. GridResample (dimension-aware pruning: skip upscale when shrinking, downsample when growing,
    //    and 1D strip bars when output is neither 1xW nor Hx1 nor 1x1).
    let all_1x1 = !expected_dims.is_empty() && expected_dims.iter().all(|&(eh, ew)| eh == 1 && ew == 1);
    let all_h1 = !expected_dims.is_empty() && expected_dims.iter().all(|&(eh, _)| eh == 1);
    let all_w1 = !expected_dims.is_empty() && expected_dims.iter().all(|&(_, ew)| ew == 1);
    let mut resample_specs: Vec<(i64, i64)> = Vec::new();
    if !any_smaller {
        resample_specs.extend([(0, 2), (0, 3), (0, 4), (0, 5)]);
    }
    if !any_larger {
        resample_specs.extend([(1, 0), (1, 2), (1, 3)]);
    }
    if all_h1 || all_w1 || all_1x1 {
        resample_specs.extend([
            (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7),
            (2, 41), (2, 42), (2, 43), (2, 44), (2, 45),
        ]);
    } else {
        resample_specs.push((2, 7));
    }
    let const_1xw = expected_dims
        .first()
        .copied()
        .filter(|&(eh, ew)| eh == 1 && (1..=30).contains(&ew) && expected_dims.iter().all(|&d| d == (eh, ew)))
        .map(|(_, ew)| ew);
    let const_hx1 = expected_dims
        .first()
        .copied()
        .filter(|&(eh, ew)| ew == 1 && (1..=30).contains(&eh) && expected_dims.iter().all(|&d| d == (eh, ew)))
        .map(|(eh, _)| eh);
    let mut fixed_bar_factors: Vec<i64> = Vec::new();
    if all_1x1 {
        resample_specs.insert(0, (2, 8));
        resample_specs.insert(1, (2, 9));
        fixed_bar_factors.push(8);
    }
    if let Some(fw) = const_1xw {
        for f in [10 + fw as i64, 200 + fw as i64, 300 + fw as i64] {
            resample_specs.insert(0, (2, f));
            fixed_bar_factors.push(f);
        }
    }
    if let Some(fh) = const_hx1 {
        let f = 100 + fh as i64;
        resample_specs.insert(0, (2, f));
        fixed_bar_factors.push(f);
    }
    let mut all_out_colors: Vec<i64> = Vec::new();
    for g in &outputs {
        let obg = GridState::from_input(g).bg;
        for &c in &g.cells {
            if c != obg && !all_out_colors.contains(&(c as i64)) {
                all_out_colors.push(c as i64);
            }
        }
    }
    for (mode, factor) in resample_specs {
        if nodes_used >= max_nodes {
            break;
        }
        nodes_used += 1;
        let expr = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::GridResample),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Const(ConceptValue::Int(mode)),
                ConceptExpr::Const(ConceptValue::Int(factor)),
            ],
        };
        if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
            if let Some(hit) = eval_cand(
                expr.clone(),
                &preds,
                nodes_used,
                &mut best_expr,
                &mut best_acc,
                &mut best_skills,
            ) {
                return hit;
            }
            // For 1D/count summary bars, also check painting in the output's constant color.
            if mode == 2 && factor != 1 && factor != 2 && all_out_colors.len() == 1 && nodes_used < max_nodes {
                let dims_ok = preds
                    .iter()
                    .zip(&expected_dims)
                    .all(|(g, &(h, w))| g.height == h && g.width == w);
                if dims_ok {
                    nodes_used += 1;
                    let recolor = ConceptExpr::Compose {
                        first: Box::new(expr),
                        second: Box::new(ConceptExpr::Call {
                            concept: reg.cid(VisualMicroOp::GridPaintMask),
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Call {
                                    concept: reg.cid(VisualMicroOp::MaskNonZero),
                                    args: vec![ConceptExpr::Var(0)],
                                },
                                ConceptExpr::Const(ConceptValue::Int(all_out_colors[0])),
                            ],
                        }),
                    };
                    if let Some(rpreds) = eval_grid_expr_batch(&recolor, &inputs, reg, library) {
                        if let Some(hit) = eval_cand(
                            recolor,
                            &rpreds,
                            nodes_used,
                            &mut best_expr,
                            &mut best_acc,
                            &mut best_skills,
                        ) {
                            return hit;
                        }
                    }
                }
            }
        }
    }

    // 3b. Filtered swatch / fixed-span count bars: Compose(paint(not(sel_mask), -6), GridResample(2, f)).
    if (!fixed_bar_factors.is_empty() || all_h1 || all_w1 || all_1x1) && nodes_used < max_nodes {
        let base_nz = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskNonZero),
            args: vec![ConceptExpr::Var(0)],
        };
        let b_row = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskCoordMod),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Const(ConceptValue::Int(4)),
                ConceptExpr::Const(ConceptValue::Int(8)),
                ConceptExpr::Const(ConceptValue::Int(0)),
            ],
        };
        let b_col = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskCoordMod),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Const(ConceptValue::Int(5)),
                ConceptExpr::Const(ConceptValue::Int(8)),
                ConceptExpr::Const(ConceptValue::Int(0)),
            ],
        };
        let border = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskOr),
            args: vec![b_row, b_col],
        };
        let holes_mask = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskAnd),
            args: vec![
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskNot),
                    args: vec![ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskFloodFrom),
                        args: vec![border, base_nz.clone(), ConceptExpr::Const(ConceptValue::Int(4))],
                    }],
                },
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskNot),
                    args: vec![base_nz],
                },
            ],
        };
        let mut sel_masks: Vec<ConceptExpr> = vec![
            holes_mask,
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskColorEq),
                args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-1))],
            },
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskColorEq),
                args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-2))],
            },
        ];
        for conn in [0i64, 2, 3] {
            for rkey in [0i64, 1, 2, 8, 9, 13, 15, 22, 23] {
                sel_masks.push(ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskComponentSelect),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(conn)),
                        ConceptExpr::Const(ConceptValue::Int(rkey)),
                    ],
                });
            }
        }
        let mut res_factors: Vec<i64> = if all_1x1 {
            vec![8]
        } else if all_h1 {
            let mut v = fixed_bar_factors.clone();
            for f in [0i64, 4, 6, 42, 44] {
                if !v.contains(&f) {
                    v.push(f);
                }
            }
            v
        } else if all_w1 {
            let mut v = fixed_bar_factors.clone();
            for f in [3i64, 5, 41, 43, 45] {
                if !v.contains(&f) {
                    v.push(f);
                }
            }
            v
        } else {
            fixed_bar_factors.clone()
        };
        if res_factors.is_empty() {
            res_factors.extend([0i64, 4]);
        }
        let filt_cap = (nodes_used + (max_nodes.saturating_sub(nodes_used) / 2).min(48)).min(max_nodes);
        for sm in sel_masks {
            if nodes_used >= filt_cap {
                break;
            }
            let keep_only = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridPaintMask),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskNot),
                        args: vec![sm],
                    },
                    ConceptExpr::Const(ConceptValue::Int(-6)),
                ],
            };
            for &rf in &res_factors {
                if nodes_used >= filt_cap {
                    break;
                }
                nodes_used += 1;
                let expr = ConceptExpr::Compose {
                    first: Box::new(keep_only.clone()),
                    second: Box::new(ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridResample),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(2)),
                            ConceptExpr::Const(ConceptValue::Int(rf)),
                        ],
                    }),
                };
                if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                    if let Some(hit) = eval_cand(
                        expr.clone(),
                        &preds,
                        nodes_used,
                        &mut best_expr,
                        &mut best_acc,
                        &mut best_skills,
                    ) {
                        return hit;
                    }
                    if all_out_colors.len() == 1 && nodes_used < filt_cap {
                        let dims_ok = preds
                            .iter()
                            .zip(&expected_dims)
                            .all(|(g, &(h, w))| g.height == h && g.width == w);
                        if dims_ok {
                            let recolor = ConceptExpr::Compose {
                                first: Box::new(expr),
                                second: Box::new(ConceptExpr::Call {
                                    concept: reg.cid(VisualMicroOp::GridPaintMask),
                                    args: vec![
                                        ConceptExpr::Var(0),
                                        ConceptExpr::Call {
                                            concept: reg.cid(VisualMicroOp::MaskNonZero),
                                            args: vec![ConceptExpr::Var(0)],
                                        },
                                        ConceptExpr::Const(ConceptValue::Int(all_out_colors[0])),
                                    ],
                                }),
                            };
                            if let Some(rpreds) = eval_grid_expr_batch(&recolor, &inputs, reg, library) {
                                if let Some(hit) = eval_cand(
                                    recolor,
                                    &rpreds,
                                    nodes_used,
                                    &mut best_expr,
                                    &mut best_acc,
                                    &mut best_skills,
                                ) {
                                    return hit;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. GridCropMask over nonzero, color masks, and connected-component selectors.
    let mut crop_masks: Vec<ConceptExpr> = vec![ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNonZero),
        args: vec![ConceptExpr::Var(0)],
    }];
    for cm in [-1i64, -2] {
        crop_masks.push(ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskColorEq),
            args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(cm))],
        });
    }
    // M129j Pass 2: Spatial-relation crop masks (dom components relative to rarest marker).
    let crop_dom = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskColorEq),
        args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-1))],
    };
    let crop_rarest = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskColorEq),
        args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-2))],
    };
    for rel in 0..=7i64 {
        crop_masks.push(ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskSpatialRelation),
            args: vec![
                crop_dom.clone(),
                crop_rarest.clone(),
                ConceptExpr::Const(ConceptValue::Int(rel)),
            ],
        });
    }
    for conn in [0i64, 1, 2, 3] {
        for rkey in 0..=22i64 {
            crop_masks.push(ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskComponentSelect),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(conn)),
                    ConceptExpr::Const(ConceptValue::Int(rkey)),
                ],
            });
        }
    }
    for mexpr in crop_masks {
        if nodes_used >= max_nodes {
            break;
        }
        nodes_used += 1;
        let expr = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::GridCropMask),
            args: vec![ConceptExpr::Var(0), mexpr],
        };
        if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
            let dims_ok = preds
                .iter()
                .zip(&expected_dims)
                .all(|(g, &(h, w))| g.height == h && g.width == w);
            if let Some(hit) = eval_cand(
                expr.clone(),
                &preds,
                nodes_used,
                &mut best_expr,
                &mut best_acc,
                &mut best_skills,
            ) {
                return hit;
            }
            if dims_ok && crop_matches.len() < 4 {
                crop_matches.push((expr, preds));
            }
        }
    }

    // 5. Post-crop/subgrid same-dim refinement (Compose(crop_or_subgrid, same_dim_post)).
    if !crop_matches.is_empty() && nodes_used + 12 < max_nodes {
        let per = ((max_nodes - nodes_used) / crop_matches.len().max(1)).max(12);
        for (first_expr, mid_grids) in crop_matches {
            if nodes_used >= max_nodes {
                break;
            }
            let mid_train: Vec<GridPair> = mid_grids
                .into_iter()
                .zip(outputs.iter().cloned())
                .map(|(input, output)| GridPair { input, output })
                .collect();
            let rem = (max_nodes - nodes_used).min(per);
            let tail_prev = expr_tail_concept(&first_expr);
            let (sub, _) = synthesize_micro_single_stage(
                &mid_train, reg, library, proposer, assoc_mem, tail_prev, rem, true, None,
            );
            nodes_used = (nodes_used + sub.nodes_used).min(max_nodes);
            if let Some(second_expr) = sub.expr {
                let second_sig = second_expr.canonical_signature(0);
                let composed = ConceptExpr::Compose {
                    first: Box::new(first_expr),
                    second: Box::new(second_expr),
                };
                let skills = expr_count_skills(&composed, library);
                if sub.train_exact {
                    return MicroSynthResult {
                        expr: Some(composed),
                        alt_expr: best_expr.filter(|e| e.canonical_signature(0) != second_sig),
                        train_exact: true,
                        best_acc: 1.0,
                        nodes_used,
                        skill_invocations: skills,
                    };
                } else if sub.best_acc > best_acc + 1e-5 {
                    best_acc = sub.best_acc;
                    best_expr = Some(composed);
                    best_skills = skills;
                }
            }
        }
    }

    finalize_vd(&mut exact_pool, best_expr, best_acc, nodes_used, best_skills)
}

/// Deductive witness-mask micro-kernel synthesizer with `Stitch` skill expansion, variable output
/// dimensions, and optional Stage-3 2-step `ConceptExpr::Compose`.
pub fn synthesize_micro_kernel_expr(
    train: &[GridPair],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    max_nodes: usize,
    allow_compose: bool,
) -> MicroSynthResult {
    synthesize_micro_kernel_with_intermediates_opts(
        train,
        reg,
        library,
        proposer,
        None,
        None,
        max_nodes,
        allow_compose,
        true,
    )
    .0
}

/// Associative-memory-steered entrypoint (`M129k-3`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_micro_kernel_expr_assoc(
    train: &[GridPair],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    prev_op: Option<ConceptId>,
    max_nodes: usize,
    allow_compose: bool,
) -> MicroSynthResult {
    synthesize_micro_kernel_with_intermediates_opts(
        train,
        reg,
        library,
        proposer,
        assoc_mem,
        prev_op,
        max_nodes,
        allow_compose,
        true,
    )
    .0
}

/// Same as [`synthesize_micro_kernel_expr`], also returning top high-progress intermediate states
/// for cross-layer residual subgoal chaining in the joint visual synthesizer.
#[cfg(test)]
pub(crate) fn synthesize_micro_kernel_with_intermediates(
    train: &[GridPair],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    max_nodes: usize,
    allow_compose: bool,
) -> (MicroSynthResult, Vec<(ConceptExpr, Vec<Grid>, f32)>) {
    synthesize_micro_kernel_with_intermediates_opts(
        train,
        reg,
        library,
        proposer,
        None,
        None,
        max_nodes,
        allow_compose,
        true,
    )
}

/// Same as [`synthesize_micro_kernel_with_intermediates`], allowing callers such as the joint
/// hybrid probe (`ms_probe`) to keep Stage-1 strictly primitive (`allow_p0_skills = false`) while
/// full-budget calls (`ms_deep`, `--no-bootstrap-accelerator`, `open-visual`) keep Priority-0
/// learned skills enabled and steer via `AssociativeMemory` (`M129k-3`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_micro_kernel_with_intermediates_opts(
    train: &[GridPair],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    prev_op: Option<ConceptId>,
    max_nodes: usize,
    allow_compose: bool,
    allow_p0_skills: bool,
) -> (MicroSynthResult, Vec<(ConceptExpr, Vec<Grid>, f32)>) {
    if train.is_empty() || max_nodes == 0 {
        return (
            MicroSynthResult {
                expr: None,
                alt_expr: None,
                train_exact: false,
                best_acc: 0.0,
                nodes_used: 0,
                skill_invocations: 0,
            },
            Vec::new(),
        );
    }
    let same_dims = train
        .iter()
        .all(|p| p.input.height == p.output.height && p.input.width == p.output.width);
    if !same_dims {
        return (
            synthesize_micro_vardim_expr(train, reg, library, proposer, assoc_mem, prev_op, max_nodes),
            Vec::new(),
        );
    }

    let inputs: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
    let outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let active_ms_skills: HashSet<ConceptId> = library
        .programs
        .iter()
        .filter(|p| {
            p.status != AbstractionStatus::Retired
                && (p.arity == 1 || p.arity == 2)
                && expr_uses_only_micro_and_skills(&p.body, reg, library)
        })
        .map(|p| p.concept_id)
        .collect();
    let root_q512: Option<Vec<f32>> = assoc_mem
        .filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
        .map(|_| encode_residual_512d(&inputs, &outputs));
    let pre_assoc = assoc_mem
        .filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
        .and_then(|(m, c)| {
            let q512 = root_q512.as_deref()?;
            Some(retrieve_associative_operators(m, q512, prev_op, Some(&active_ms_skills), c))
        });

    // M129k-3 associative fast path: when `allow_p0_skills` is enabled and Hopfield/CSLS/Hebbian
    // retrieval identifies a high-confidence skill, test `Compose(top_skill, fast_stage2)` before
    // spending the full Stage-1 primitive budget (`flat`, `ws_mlp_only`, and `ms_probe` untouched).
    let mut fast_nodes_used = 0usize;
    let mut fast_seen_hashes: HashSet<(u64, u64)> = HashSet::new();
    let mut fast_best: Option<(ConceptExpr, f32, usize)> = None;
    if allow_compose && allow_p0_skills && max_nodes > 76 {
        if let Some(ref ar) = pre_assoc {
            if ar.confidence >= 0.72 && ar.top_skills.first().is_some_and(|&(_, sc)| sc >= 0.78) {
                let fast_cmodes = infer_witness_color_modes(train);
                let mut fast_tested = 0usize;
                for &(cid, _sc) in ar.top_skills.iter().take(2) {
                    if fast_tested >= 1 || fast_nodes_used + 11 >= max_nodes {
                        break;
                    }
                    let Some(prog) = library.get(cid) else {
                        continue;
                    };
                    if prog.support == 0 {
                        continue;
                    }
                    let expr = if prog.arity == 1 {
                        ConceptExpr::Call {
                            concept: prog.concept_id,
                            args: vec![ConceptExpr::Var(0)],
                        }
                    } else if let Some(&cm) = fast_cmodes.first() {
                        ConceptExpr::Call {
                            concept: prog.concept_id,
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Const(ConceptValue::Int(cm)),
                            ],
                        }
                    } else {
                        continue;
                    };
                    let Some(mid_grids) = eval_grid_expr_batch(&expr, &inputs, reg, library) else {
                        continue;
                    };
                    if mid_grids == inputs {
                        continue;
                    }
                    fast_nodes_used += 1;
                    if mid_grids == outputs {
                        let skills = expr_count_skills(&expr, library);
                        return (
                            MicroSynthResult {
                                expr: Some(expr),
                                alt_expr: None,
                                train_exact: true,
                                best_acc: 1.0,
                                nodes_used: fast_nodes_used,
                                skill_invocations: skills,
                            },
                            Vec::new(),
                        );
                    }
                    if !fast_seen_hashes.insert(grids_semantic_hash(&mid_grids)) {
                        continue;
                    }
                    fast_tested += 1;
                    let mid_train: Vec<GridPair> = mid_grids
                        .into_iter()
                        .zip(outputs.iter().cloned())
                        .map(|(input, output)| GridPair { input, output })
                        .collect();
                    let rem = (max_nodes - fast_nodes_used).min(10);
                    let tail_prev_f = expr_tail_concept(&expr);
                    let (sub, _) = synthesize_micro_single_stage(
                        &mid_train, reg, library, proposer, assoc_mem, tail_prev_f, rem, false, None,
                    );
                    fast_nodes_used = (fast_nodes_used + sub.nodes_used).min(max_nodes);
                    if let Some(second_expr) = sub.expr {
                        let composed = ConceptExpr::Compose {
                            first: Box::new(expr),
                            second: Box::new(second_expr),
                        };
                        let skills = expr_count_skills(&composed, library);
                        if sub.train_exact {
                            return (
                                MicroSynthResult {
                                    expr: Some(composed),
                                    alt_expr: None,
                                    train_exact: true,
                                    best_acc: 1.0,
                                    nodes_used: fast_nodes_used,
                                    skill_invocations: skills,
                                },
                                Vec::new(),
                            );
                        } else if fast_best
                            .as_ref()
                            .is_none_or(|(_, ba, _)| sub.best_acc > *ba + 1e-5)
                        {
                            fast_best = Some((composed, sub.best_acc, skills));
                        }
                    }
                }
            }
        }
    }

    // M141-3: Analogical Wake Episode Retrieval (`R-363`, `R-371`, `R-372`):
    // Only test ultra-high-similarity (`raw_cos >= 0.85`, `<= 3` nodes) Wake episodes ahead of
    // Stage 1 so easy/open-visual tasks incur 0 wasted nodes; broader analogical episodes
    // (`raw_cos >= 0.62`) run ONLY if Stage 1 missed, feeding Stage-2 Compose cleanly!
    let mut deferred_ep_hits: Vec<(ConceptExpr, f32, f32)> = Vec::new();
    let mut episode_inters: Vec<(ConceptExpr, Vec<Grid>, f32)> = Vec::new();
    if allow_compose && allow_p0_skills && max_nodes > 76 {
        if let Some((am, acfg)) = assoc_mem.filter(|(m, c)| {
            c.enabled && m.hopfield_step_bank().episode_count() > 0
        }) {
            let owned_ep_q512;
            let q512_ep = if let Some(rq) = root_q512.as_deref() {
                rq
            } else {
                owned_ep_q512 = encode_residual_512d(&inputs, &outputs);
                &owned_ep_q512
            };
            let ep_hits = retrieve_associative_episodes(am, q512_ep, acfg, 5);
            let ep_cmodes = infer_witness_color_modes(train);
            let pre_cap = (fast_nodes_used + 3).min(max_nodes);
            let mut ep_seen_sigs: HashSet<String> = HashSet::new();
            for (ep_expr, rank_sc, raw_cos) in ep_hits {
                if !expr_uses_only_micro_and_skills(&ep_expr, reg, library) {
                    continue;
                }
                if raw_cos >= 0.85 && fast_nodes_used < pre_cap {
                    let variants = instantiate_micro_episode_variants(&ep_expr, reg, &ep_cmodes, 3);
                    for vexpr in variants {
                        if fast_nodes_used >= pre_cap {
                            break;
                        }
                        let vsig = vexpr.canonical_signature(0);
                        if !ep_seen_sigs.insert(vsig) {
                            continue;
                        }
                        let Some(preds) = eval_grid_expr_batch(&vexpr, &inputs, reg, library) else {
                            continue;
                        };
                        if preds == inputs {
                            continue;
                        }
                        fast_nodes_used += 1;
                        let skills = expr_count_skills(&vexpr, library);
                        if preds == outputs {
                            return (
                                MicroSynthResult {
                                    expr: Some(vexpr),
                                    alt_expr: None,
                                    train_exact: true,
                                    best_acc: 1.0,
                                    nodes_used: fast_nodes_used,
                                    skill_invocations: skills,
                                },
                                Vec::new(),
                            );
                        }
                        let same_ep = preds
                            .iter()
                            .zip(&outputs)
                            .all(|(m, o)| m.height == o.height && m.width == o.width);
                        if same_ep {
                            let total = grid_total_cells(&outputs).max(1) as f32;
                            let acc = grid_matches_count(&preds, &outputs) as f32 / total;
                            if fast_best
                                .as_ref()
                                .is_none_or(|(_, ba, _)| acc > *ba + 1e-5)
                            {
                                fast_best = Some((vexpr.clone(), acc, skills));
                            }
                            if fast_seen_hashes.insert(grids_semantic_hash(&preds)) {
                                episode_inters.push((vexpr, preds, acc));
                            }
                        }
                    }
                } else if raw_cos >= 0.68 {
                    deferred_ep_hits.push((ep_expr, rank_sc, raw_cos));
                }
            }
        }
    }

    let rem_after_fast = max_nodes.saturating_sub(fast_nodes_used);
    let stage1_budget = if allow_compose {
        (rem_after_fast * 45 / 100).max(36).min(rem_after_fast)
    } else {
        rem_after_fast
    };
    let (mut best, mut intermediates) = synthesize_micro_single_stage(
        train,
        reg,
        library,
        proposer,
        assoc_mem,
        prev_op,
        stage1_budget,
        allow_p0_skills,
        root_q512.as_deref(),
    );
    best.nodes_used = (best.nodes_used + fast_nodes_used).min(max_nodes);
    if !best.train_exact {
        if let Some((fexpr, facc, fsk)) = fast_best {
            if facc > best.best_acc + 1e-5 {
                best.expr = Some(fexpr);
                best.best_acc = facc;
                best.skill_invocations = fsk;
            }
        }
    }
    if best.train_exact || !allow_compose || best.nodes_used >= max_nodes {
        return (best, intermediates);
    }

    // Ensure top active unary AND arity-2 Stitch skills are represented as explicit Stage-1
    // pre-transforms so Stage-3 Compose can chain `skill_1 o stage2` inside the same `max_nodes`
    // (zero cost on `flat`, where `library.programs` is empty!).
    let skill_prop_scores: HashMap<ConceptId, f32> = proposer
        .filter(|pr| pr.trained)
        .map(|pr| {
            let d128 = task_pure_delta_128d(train);
            pr.propose_scores_calibrated(&d128, &d128).0
        })
        .unwrap_or_default();
    let skill_cmodes = infer_witness_color_modes(train);
    let mut skill_pre_cands: Vec<(f32, ConceptExpr)> = Vec::new();
    let pre_iter_cids: Vec<(ConceptId, f32)> = if let Some(ref ar) = pre_assoc {
        ar.top_skills.clone()
    } else {
        library
            .programs
            .iter()
            .filter(|p| active_ms_skills.contains(&p.concept_id))
            .map(|p| {
                (
                    p.concept_id,
                    skill_prop_scores.get(&p.concept_id).copied().unwrap_or(0.5),
                )
            })
            .collect()
    };
    for (cid, sc) in pre_iter_cids {
        let Some(prog) = library.get(cid) else {
            continue;
        };
        if prog.arity == 1 {
            skill_pre_cands.push((
                sc,
                ConceptExpr::Call {
                    concept: prog.concept_id,
                    args: vec![ConceptExpr::Var(0)],
                },
            ));
        } else {
            for &cm in skill_cmodes.iter().take(2) {
                skill_pre_cands.push((
                    sc,
                    ConceptExpr::Call {
                        concept: prog.concept_id,
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(cm)),
                        ],
                    },
                ));
            }
        }
    }
    skill_pre_cands.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.canonical_signature(0).cmp(&b.1.canonical_signature(0)))
    });
    let mut extra_skill_inters: Vec<(ConceptExpr, Vec<Grid>, f32)> = Vec::new();
    for (_, expr) in skill_pre_cands.into_iter().take(6) {
        if extra_skill_inters.len() >= 4 {
            break;
        }
        let sig = expr.canonical_signature(0);
        if intermediates.iter().any(|x| x.0.canonical_signature(0) == sig) {
            continue;
        }
        if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
            if preds != inputs {
                let total = grid_total_cells(&outputs).max(1) as f32;
                let acc = grid_matches_count(&preds, &outputs) as f32 / total;
                if allow_p0_skills {
                    intermediates.push((expr.clone(), preds.clone(), acc));
                }
                extra_skill_inters.push((expr, preds, acc));
            }
        }
    }
    intermediates.extend(episode_inters);
    // M141-3: Rank Stage-1 intermediates by monotone subset progress + Hopfield Value-to-Go
    // (`associative_value_to_go` over residual `(mid -> outputs)` in the `512d` Object-File space).
    let mut res_q_cache: HashMap<(u64, u64), Vec<f32>> = HashMap::new();
    let vtg_cache: HashMap<String, f32> = if let Some((am, acfg)) = assoc_mem.filter(|(m, c)| {
        c.enabled && !m.hopfield_step_bank().is_empty()
    }) {
        intermediates
            .iter()
            .take(14)
            .map(|(ex, mids, _)| {
                let mkey = grids_semantic_hash(mids);
                let res_q = res_q_cache
                    .entry(mkey)
                    .or_insert_with(|| encode_residual_512d(mids, &outputs));
                let v = associative_value_to_go(am, res_q, acfg);
                (ex.canonical_signature(0), v)
            })
            .collect()
    } else {
        HashMap::new()
    };
    intermediates.sort_by(|a, b| {
        let sa = compose_progress_score(&a.0, &a.1, &inputs, &outputs, a.2, library)
            + 0.05 * vtg_cache.get(&a.0.canonical_signature(0)).copied().unwrap_or(0.0);
        let sb = compose_progress_score(&b.0, &b.1, &inputs, &outputs, b.2, library)
            + 0.05 * vtg_cache.get(&b.0.canonical_signature(0)).copied().unwrap_or(0.0);
        sb.partial_cmp(&sa)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.canonical_signature(0).cmp(&b.0.canonical_signature(0)))
    });
    // Deduplicate Stage-1 intermediates by 128-bit observational batch hash (`M129j-2`).
    let mut seen_inter_hashes: HashSet<(u64, u64)> = fast_seen_hashes;
    let mut dedup_inter: Vec<(ConceptExpr, Vec<Grid>, f32)> = Vec::with_capacity(intermediates.len());
    for item in intermediates {
        if seen_inter_hashes.insert(grids_semantic_hash(&item.1)) {
            dedup_inter.push(item);
        }
    }
    let intermediates = dedup_inter;
    let saved_inter = intermediates.iter().take(4).cloned().collect::<Vec<_>>();
    // Never shrink primitive Stage-3 budget when learned skills are present (prevents starving `Order`!).
    let prim_max_nodes = max_nodes;
    let branch_cap = if max_nodes >= 200 { 5 } else { 6 };
    let branch_cnt = intermediates.len().clamp(1, branch_cap);
    let per_branch = ((prim_max_nodes.saturating_sub(best.nodes_used)) / branch_cnt).max(16);
    let mut stage2_progress: Vec<(f32, ConceptExpr, Vec<Grid>, usize)> = Vec::new();
    for (first_expr, mid_grids, first_acc) in intermediates.into_iter().take(branch_cap) {
        if best.nodes_used >= prim_max_nodes {
            break;
        }
        let mid_gkey = grids_semantic_hash(&mid_grids);
        let mid_train: Vec<GridPair> = mid_grids
            .into_iter()
            .zip(outputs.iter().cloned())
            .map(|(input, output)| GridPair { input, output })
            .collect();
        let rem = (prim_max_nodes - best.nodes_used).min(per_branch);
        let tail_prev = expr_tail_concept(&first_expr);
        let (sub, _) = synthesize_micro_single_stage(
            &mid_train,
            reg,
            library,
            proposer,
            assoc_mem,
            tail_prev,
            rem,
            true,
            res_q_cache.get(&mid_gkey).map(Vec::as_slice),
        );
        best.nodes_used = (best.nodes_used + sub.nodes_used).min(max_nodes);
        if let Some(second_expr) = sub.expr {
            let composed = ConceptExpr::Compose {
                first: Box::new(first_expr.clone()),
                second: Box::new(second_expr.clone()),
            };
            let skills = expr_count_skills(&composed, library);
            if sub.train_exact {
                best.expr = Some(composed);
                best.train_exact = true;
                best.best_acc = 1.0;
                best.skill_invocations = skills;
                return (best, saved_inter);
            } else if sub.best_acc > best.best_acc + 1e-5 {
                best.expr = Some(composed.clone());
                best.best_acc = sub.best_acc;
                best.skill_invocations = skills;
            }
            // Capture strong Stage-2 intermediates for bounded Stage-3 witness-guided factoring.
            if sub.best_acc > first_acc + 0.05 && sub.best_acc < 1.0 - 1e-5 {
                if let Some(mid2_grids) = eval_grid_expr_batch(&composed, &inputs, reg, library) {
                    if seen_inter_hashes.insert(grids_semantic_hash(&mid2_grids)) {
                        stage2_progress.push((sub.best_acc, composed, mid2_grids, skills));
                    }
                }
            }
        }
    }
    // M129j-2: Bounded Stage-3 witness-guided factoring (`(first o second) o third`) inside `max_nodes`.
    if !stage2_progress.is_empty() && best.nodes_used + 16 < max_nodes {
        stage2_progress.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.canonical_signature(0).cmp(&b.1.canonical_signature(0)))
        });
        for (_, s12_expr, mid2_grids, _) in stage2_progress.into_iter().take(2) {
            if best.nodes_used + 12 >= max_nodes {
                break;
            }
            let mid2_train: Vec<GridPair> = mid2_grids
                .into_iter()
                .zip(outputs.iter().cloned())
                .map(|(input, output)| GridPair { input, output })
                .collect();
            let rem3 = (max_nodes - best.nodes_used).min(20);
            let tail_prev3 = expr_tail_concept(&s12_expr);
            let (sub3, _) = synthesize_micro_single_stage(
                &mid2_train, reg, library, proposer, assoc_mem, tail_prev3, rem3, true, None,
            );
            best.nodes_used = (best.nodes_used + sub3.nodes_used).min(max_nodes);
            if let Some(third_expr) = sub3.expr {
                let composed3 = ConceptExpr::Compose {
                    first: Box::new(s12_expr),
                    second: Box::new(third_expr),
                };
                let skills3 = expr_count_skills(&composed3, library);
                if sub3.train_exact {
                    best.expr = Some(composed3);
                    best.train_exact = true;
                    best.best_acc = 1.0;
                    best.skill_invocations = skills3;
                    return (best, saved_inter);
                } else if sub3.best_acc > best.best_acc + 1e-5 {
                    best.expr = Some(composed3);
                    best.best_acc = sub3.best_acc;
                    best.skill_invocations = skills3;
                }
            }
        }
    }
    // Dedicated skill-seeded residual pass using reserved nodes only when given full budget
    // (never stealing `ms_probe` nodes from `ms_deep` inside the joint synthesizer!).
    if !extra_skill_inters.is_empty() && max_nodes > 76 && best.nodes_used + 8 <= max_nodes {
        extra_skill_inters.sort_by(|a, b| {
            let sa = compose_progress_score(&a.0, &a.1, &inputs, &outputs, a.2, library);
            let sb = compose_progress_score(&b.0, &b.1, &inputs, &outputs, b.2, library);
            sb.partial_cmp(&sa)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.canonical_signature(0).cmp(&b.0.canonical_signature(0)))
        });
        for (first_expr, mid_grids, _) in extra_skill_inters.into_iter().take(2) {
            if best.nodes_used + 8 > max_nodes {
                break;
            }
            if !seen_inter_hashes.insert(grids_semantic_hash(&mid_grids)) {
                continue;
            }
            let mid_train: Vec<GridPair> = mid_grids
                .into_iter()
                .zip(outputs.iter().cloned())
                .map(|(input, output)| GridPair { input, output })
                .collect();
            let rem = (max_nodes - best.nodes_used).min(16);
            let tail_prev_sk = expr_tail_concept(&first_expr);
            let (sub, _) = synthesize_micro_single_stage(
                &mid_train, reg, library, proposer, assoc_mem, tail_prev_sk, rem, true, None,
            );
            best.nodes_used = (best.nodes_used + sub.nodes_used).min(max_nodes);
            if let Some(second_expr) = sub.expr {
                let composed = ConceptExpr::Compose {
                    first: Box::new(first_expr),
                    second: Box::new(second_expr),
                };
                let skills = expr_count_skills(&composed, library);
                if sub.train_exact {
                    best.expr = Some(composed);
                    best.train_exact = true;
                    best.best_acc = 1.0;
                    best.skill_invocations = skills;
                    return (best, saved_inter);
                } else if sub.best_acc > best.best_acc + 1e-5 {
                    best.expr = Some(composed);
                    best.best_acc = sub.best_acc;
                    best.skill_invocations = skills;
                }
            }
        }
    }
    // M141-3: Deferred analogical Wake episodes (`0.68 <= raw_cos < 0.85`, `<= 4` nodes) run ONLY
    // on leftover budget after Stage-2/3 Compose did not solve the task (zero node bloat on solved
    // Stage-1/Stage-2 tasks such as `open-visual` Tier-2!).
    if !deferred_ep_hits.is_empty() && !best.train_exact && best.nodes_used + 4 <= max_nodes {
        let ep_cmodes = infer_witness_color_modes(train);
        let ep_cap = (best.nodes_used + 4).min(max_nodes);
        let mut ep_seen_sigs: HashSet<String> = HashSet::new();
        for (ep_expr, _, _) in deferred_ep_hits {
            if best.nodes_used >= ep_cap {
                break;
            }
            let variants = instantiate_micro_episode_variants(&ep_expr, reg, &ep_cmodes, 3);
            for vexpr in variants {
                if best.nodes_used >= ep_cap {
                    break;
                }
                if !ep_seen_sigs.insert(vexpr.canonical_signature(0)) {
                    continue;
                }
                let Some(preds) = eval_grid_expr_batch(&vexpr, &inputs, reg, library) else {
                    continue;
                };
                if preds == inputs {
                    continue;
                }
                best.nodes_used += 1;
                let skills = expr_count_skills(&vexpr, library);
                if preds == outputs {
                    best.expr = Some(vexpr);
                    best.train_exact = true;
                    best.best_acc = 1.0;
                    best.skill_invocations = skills;
                    return (best, saved_inter);
                }
                let same_ep = preds
                    .iter()
                    .zip(&outputs)
                    .all(|(m, o)| m.height == o.height && m.width == o.width);
                if same_ep {
                    let total = grid_total_cells(&outputs).max(1) as f32;
                    let acc = grid_matches_count(&preds, &outputs) as f32 / total;
                    if acc > best.best_acc + 1e-5 {
                        best.expr = Some(vexpr);
                        best.best_acc = acc;
                        best.skill_invocations = skills;
                    }
                }
            }
        }
    }
    (best, saved_inter)
}

/// Hydra cooperative `K=4` `CognitiveBlackboard` micro-kernel portfolio search (`M145`, `R-381`).
///
/// Strictly enforces `total_nodes_used <= max_nodes` across 4 diverse peer priors sharing one
/// canonical 128-bit `grids_semantic_hash` dedup table inside [`crate::blackboard::CognitiveBlackboard`]:
/// - Peer 0 (`HopfieldDelta`): Hopfield/CSLS skills + Wake analogical episodes (0 cost when empty).
/// - Peer 1 (`SubgoalWitness`): deductive single-stage witness mask factoring.
/// - Peer 2 (`HebbianPrecedes`): alternate-budget 2-hop composition seed candidates.
/// - Peer 3 (`StructuralSymmetry`): symmetry, periodic tile, subgrid, resample & slide candidates.
///
/// Wave 1 performs deterministic cross-peer residual composition over deduplicated Wave-0 states.
pub(crate) type MicroBlackboardOutput = (
    MicroSynthResult,
    Vec<(ConceptExpr, Vec<Grid>, f32)>,
    crate::blackboard::BlackboardMetrics,
);

#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_micro_kernel_blackboard_k4(
    train: &[GridPair],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    assoc_mem: Option<(&AssociativeMemory, AssociativeSearchConfig)>,
    max_nodes: usize,
    allow_compose: bool,
    allow_p0_skills: bool,
) -> MicroBlackboardOutput {
    use crate::blackboard::{
        BlackboardMetrics, CognitiveBlackboard, PeerId, VerificationProof, VerifiedGridState,
        VerifiedSolution, canonical_task_key,
    };

    if train.is_empty() || max_nodes == 0 {
        return (
            MicroSynthResult {
                expr: None,
                alt_expr: None,
                train_exact: false,
                best_acc: 0.0,
                nodes_used: 0,
                skill_invocations: 0,
            },
            Vec::new(),
            BlackboardMetrics {
                k_peers: 4,
                ..BlackboardMetrics::default()
            },
        );
    }

    let same_dims = train
        .iter()
        .all(|p| p.input.height == p.output.height && p.input.width == p.output.width);
    if !same_dims {
        let mut bb = CognitiveBlackboard::new(4, max_nodes, None);
        let res = synthesize_micro_vardim_expr(
            train, reg, library, proposer, assoc_mem, None, max_nodes,
        );
        let used = res.nodes_used.min(max_nodes);
        let _ = bb.record_work(PeerId(1), 0, used, used);
        bb.finish_wave(0);
        return (res, Vec::new(), bb.metrics());
    }

    let inputs: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
    let outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let total_cells = grid_total_cells(&outputs).max(1) as f32;
    let mut bb = CognitiveBlackboard::new(4, max_nodes, None);
    let mut best_partial: Option<(ConceptExpr, f32, usize)> = None;
    let mut record_partial = |expr: ConceptExpr, acc: f32, sk: usize| {
        if best_partial
            .as_ref()
            .is_none_or(|(_, ba, _)| acc > *ba + 1e-5)
        {
            best_partial = Some((expr, acc, sk));
        }
    };

    // Wave 0 Peer 1 gets K=1's exact Stage-1 discovery budget; Peer 0 & Peer 3 only spend up to
    // `p1_used.min(12)` on misses so they never bloat critical path or waste nodes on fast hits.
    let has_skills = allow_p0_skills && !library.programs.is_empty();
    let has_ep = allow_p0_skills
        && assoc_mem.is_some_and(|(m, c)| c.enabled && m.hopfield_step_bank().episode_count() > 0);
    let stage1_budget = if allow_compose {
        (max_nodes * 45 / 100).max(36).min(max_nodes)
    } else {
        max_nodes
    };

    let root_q512: Option<Vec<f32>> = assoc_mem
        .filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
        .map(|_| encode_residual_512d(&inputs, &outputs));

    // --- Wave 0, Peer 1 (SubgoalWitness): primary single-stage witness mask factoring FIRST ---
    let mut saved_inters: Vec<(ConceptExpr, Vec<Grid>, f32)> = Vec::new();
    let mut p1_used = 0usize;
    if stage1_budget > 0 && bb.remaining_budget() > 0 {
        let b1 = stage1_budget.min(bb.remaining_budget());
        let (p1_res, p1_inters) = synthesize_micro_single_stage(
            train,
            reg,
            library,
            proposer,
            assoc_mem,
            None,
            b1,
            allow_p0_skills,
            root_q512.as_deref(),
        );
        p1_used = p1_res.nodes_used.min(b1);
        let _ = bb.record_work(PeerId(1), 0, p1_used, p1_used);
        if p1_res.train_exact {
            if let Some(ex) = p1_res.expr {
                let cost = unfolded_micro_cost(&ex, library, 0) as f32;
                bb.post_verified_solution(
                    VerifiedSolution {
                        expr_sig: ex.canonical_signature(0),
                        peer: PeerId(1),
                        wave: 0,
                        expr: ex,
                        mdl_cost: cost,
                        skill_invocations: p1_res.skill_invocations,
                        depth: 1,
                        proof: VerificationProof::ExecutionExact,
                    },
                    Some(PeerId(1)),
                );
            }
        } else if let Some(ex) = p1_res.expr {
            record_partial(ex, p1_res.best_acc, p1_res.skill_invocations);
        }
        for (expr, grids, acc) in p1_inters {
            let prog_sc =
                compose_progress_score(&expr, &grids, &inputs, &outputs, acc, library);
            bb.post_verified_grid_state(VerifiedGridState {
                state_hash: grids_semantic_hash(&grids),
                peer: PeerId(1),
                wave: 0,
                mdl_cost: unfolded_micro_cost(&expr, library, 0) as f32,
                expr: expr.clone(),
                grids: grids.clone(),
                progress_score: prog_sc,
                proof: VerificationProof::MonotoneProgress {
                    score_bps: (prog_sc.clamp(0.0, 1.0) * 10_000.0) as u32,
                },
            });
            saved_inters.push((expr, grids, acc));
        }
    }

    let p0_cap = if !bb.has_exact_solution() && (has_skills || has_ep) {
        p1_used.min(12).min(bb.remaining_budget())
    } else {
        0
    };
    let p3_cap = if !bb.has_exact_solution() && max_nodes >= 40 {
        p1_used.min(12).min(bb.remaining_budget())
    } else {
        0
    };

    // --- Wave 0, Peer 0 (HopfieldDelta): associative skills + Wake episodes ---
    if p0_cap > 0 {
        let mut p0_used = 0usize;
        if let Some((am, acfg)) =
            assoc_mem.filter(|(m, c)| c.enabled && !m.hopfield_step_bank().is_empty())
        {
            let active_ms_skills: HashSet<ConceptId> = library
                .programs
                .iter()
                .filter(|p| {
                    p.status != AbstractionStatus::Retired
                        && (p.arity == 1 || p.arity == 2)
                        && expr_uses_only_micro_and_skills(&p.body, reg, library)
                })
                .map(|p| p.concept_id)
                .collect();
            let cmodes = infer_witness_color_modes(train);
            if let Some(ref rq) = root_q512 {
                let ar =
                    retrieve_associative_operators(am, rq, None, Some(&active_ms_skills), acfg);
                for (cid, _) in ar.top_skills.into_iter().take(4) {
                    if p0_used >= p0_cap || bb.remaining_budget() == 0 {
                        break;
                    }
                    let Some(prog) = library.get(cid) else {
                        continue;
                    };
                    if prog.support == 0 {
                        continue;
                    }
                    let expr = if prog.arity == 1 {
                        ConceptExpr::Call {
                            concept: prog.concept_id,
                            args: vec![ConceptExpr::Var(0)],
                        }
                    } else if let Some(&cm) = cmodes.first() {
                        ConceptExpr::Call {
                            concept: prog.concept_id,
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Const(ConceptValue::Int(cm)),
                            ],
                        }
                    } else {
                        continue;
                    };
                    let tkey = canonical_task_key("mk_expr", &expr.canonical_signature(0));
                    if !bb.claim_task(PeerId(0), tkey, 0) {
                        continue;
                    }
                    if !bb.record_work(PeerId(0), 0, 1, 1) {
                        break;
                    }
                    p0_used += 1;
                    let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) else {
                        bb.mark_dead_end(PeerId(0), tkey, 0);
                        continue;
                    };
                    if preds == inputs {
                        bb.mark_dead_end(PeerId(0), tkey, 0);
                        continue;
                    }
                    let sk = expr_count_skills(&expr, library);
                    if preds == outputs {
                        let cost = unfolded_micro_cost(&expr, library, 0) as f32;
                        bb.post_verified_solution(
                            VerifiedSolution {
                                expr_sig: expr.canonical_signature(0),
                                peer: PeerId(0),
                                wave: 0,
                                expr,
                                mdl_cost: cost,
                                skill_invocations: sk,
                                depth: 1,
                                proof: VerificationProof::ExecutionExact,
                            },
                            Some(PeerId(0)),
                        );
                        break;
                    }
                    let same_m = preds
                        .iter()
                        .zip(&outputs)
                        .all(|(m, o)| m.height == o.height && m.width == o.width);
                    if same_m {
                        let acc = grid_matches_count(&preds, &outputs) as f32 / total_cells;
                        record_partial(expr.clone(), acc, sk);
                        let prog_sc = compose_progress_score(
                            &expr, &preds, &inputs, &outputs, acc, library,
                        );
                        if prog_sc > 0.45 {
                            bb.post_verified_grid_state(VerifiedGridState {
                                state_hash: grids_semantic_hash(&preds),
                                peer: PeerId(0),
                                wave: 0,
                                mdl_cost: unfolded_micro_cost(&expr, library, 0) as f32,
                                expr,
                                grids: preds,
                                progress_score: prog_sc,
                                proof: VerificationProof::MonotoneProgress {
                                    score_bps: (prog_sc.clamp(0.0, 1.0) * 10_000.0) as u32,
                                },
                            });
                        }
                    }
                }
            }
            if !bb.has_exact_solution() && has_ep && p0_used < p0_cap {
                if let Some(ref rq) = root_q512 {
                    let ep_hits = retrieve_associative_episodes(am, rq, acfg, 4);
                    for (ep_expr, _, raw_cos) in ep_hits {
                        if raw_cos < 0.72 || p0_used >= p0_cap || bb.remaining_budget() == 0 {
                            break;
                        }
                        if !expr_uses_only_micro_and_skills(&ep_expr, reg, library) {
                            continue;
                        }
                        for vexpr in
                            instantiate_micro_episode_variants(&ep_expr, reg, &cmodes, 2)
                        {
                            if p0_used >= p0_cap || bb.remaining_budget() == 0 {
                                break;
                            }
                            let tkey =
                                canonical_task_key("mk_expr", &vexpr.canonical_signature(0));
                            if !bb.claim_task(PeerId(0), tkey, 0)
                                || !bb.record_work(PeerId(0), 0, 1, 1)
                            {
                                continue;
                            }
                            p0_used += 1;
                            let Some(preds) =
                                eval_grid_expr_batch(&vexpr, &inputs, reg, library)
                            else {
                                continue;
                            };
                            if preds == inputs {
                                continue;
                            }
                            let sk = expr_count_skills(&vexpr, library);
                            if preds == outputs {
                                let cost = unfolded_micro_cost(&vexpr, library, 0) as f32;
                                bb.post_verified_solution(
                                    VerifiedSolution {
                                        expr_sig: vexpr.canonical_signature(0),
                                        peer: PeerId(0),
                                        wave: 0,
                                        expr: vexpr,
                                        mdl_cost: cost,
                                        skill_invocations: sk,
                                        depth: 1,
                                        proof: VerificationProof::ExecutionExact,
                                    },
                                    Some(PeerId(0)),
                                );
                                break;
                            }
                            let same_m = preds
                                .iter()
                                .zip(&outputs)
                                .all(|(m, o)| m.height == o.height && m.width == o.width);
                            if same_m {
                                let acc =
                                    grid_matches_count(&preds, &outputs) as f32 / total_cells;
                                record_partial(vexpr.clone(), acc, sk);
                                let prog_sc = compose_progress_score(
                                    &vexpr, &preds, &inputs, &outputs, acc, library,
                                );
                                if prog_sc > 0.45 {
                                    bb.post_verified_grid_state(VerifiedGridState {
                                        state_hash: grids_semantic_hash(&preds),
                                        peer: PeerId(0),
                                        wave: 0,
                                        mdl_cost: unfolded_micro_cost(&vexpr, library, 0) as f32,
                                        expr: vexpr,
                                        grids: preds,
                                        progress_score: prog_sc,
                                        proof: VerificationProof::MonotoneProgress {
                                            score_bps: (prog_sc.clamp(0.0, 1.0) * 10_000.0) as u32,
                                        },
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // --- Wave 0, Peer 3 (StructuralSymmetry): fast symmetry/periodic/slide/subgrid probes ---
    if !bb.has_exact_solution() && p3_cap > 0 {
        let nz_cid = reg.cid(VisualMicroOp::MaskNonZero);
        let paint_cid = reg.cid(VisualMicroOp::GridPaintMask);
        let sym_cid = reg.cid(VisualMicroOp::MaskSymmetryAxis);
        let per_cid = reg.cid(VisualMicroOp::GridPeriodicTile);
        let slide_cid = reg.cid(VisualMicroOp::GridSlideMask);
        let cmodes = infer_witness_color_modes(train);
        let cm0 = cmodes.first().copied().unwrap_or(-1);
        let mut p3_cands: Vec<ConceptExpr> = Vec::new();
        for mode in [0i64, 2] {
            p3_cands.push(ConceptExpr::Call {
                concept: per_cid,
                args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(mode))],
            });
        }
        for ax in 0..=4i64 {
            for &cm in cmodes.iter().take(2) {
                p3_cands.push(ConceptExpr::Call {
                    concept: paint_cid,
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Call {
                            concept: sym_cid,
                            args: vec![
                                ConceptExpr::Call {
                                    concept: nz_cid,
                                    args: vec![ConceptExpr::Var(0)],
                                },
                                ConceptExpr::Const(ConceptValue::Int(ax)),
                            ],
                        },
                        ConceptExpr::Const(ConceptValue::Int(cm)),
                    ],
                });
            }
        }
        for dir in 0..12i64 {
            p3_cands.push(ConceptExpr::Call {
                concept: slide_cid,
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Call {
                        concept: nz_cid,
                        args: vec![ConceptExpr::Var(0)],
                    },
                    ConceptExpr::Const(ConceptValue::Int(dir)),
                ],
            });
        }
        let _ = cm0;
        let mut p3_used = 0usize;
        for expr in p3_cands {
            if p3_used >= p3_cap || bb.remaining_budget() == 0 {
                break;
            }
            let tkey = canonical_task_key("mk_expr", &expr.canonical_signature(0));
            if !bb.claim_task(PeerId(3), tkey, 0) || !bb.record_work(PeerId(3), 0, 1, 1) {
                continue;
            }
            p3_used += 1;
            let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) else {
                bb.mark_dead_end(PeerId(3), tkey, 0);
                continue;
            };
            if preds == inputs {
                bb.mark_dead_end(PeerId(3), tkey, 0);
                continue;
            }
            let sk = expr_count_skills(&expr, library);
            if preds == outputs {
                let cost = unfolded_micro_cost(&expr, library, 0) as f32;
                bb.post_verified_solution(
                    VerifiedSolution {
                        expr_sig: expr.canonical_signature(0),
                        peer: PeerId(3),
                        wave: 0,
                        expr,
                        mdl_cost: cost,
                        skill_invocations: sk,
                        depth: 1,
                        proof: VerificationProof::ExecutionExact,
                    },
                    Some(PeerId(3)),
                );
                break;
            }
            let same_m = preds
                .iter()
                .zip(&outputs)
                .all(|(m, o)| m.height == o.height && m.width == o.width);
            if same_m {
                let acc = grid_matches_count(&preds, &outputs) as f32 / total_cells;
                record_partial(expr.clone(), acc, sk);
                let prog_sc =
                    compose_progress_score(&expr, &preds, &inputs, &outputs, acc, library);
                if prog_sc > 0.45 {
                    bb.post_verified_grid_state(VerifiedGridState {
                        state_hash: grids_semantic_hash(&preds),
                        peer: PeerId(3),
                        wave: 0,
                        mdl_cost: unfolded_micro_cost(&expr, library, 0) as f32,
                        expr,
                        grids: preds,
                        progress_score: prog_sc,
                        proof: VerificationProof::MonotoneProgress {
                            score_bps: (prog_sc.clamp(0.0, 1.0) * 10_000.0) as u32,
                        },
                    });
                }
            }
        }
    }

    bb.finish_wave(0);

    // --- Wave 1 (Cooperative Cross-Peer Composition): Peers 0..3 claim distinct Wave-0 states ---
    if !bb.has_exact_solution() && allow_compose && bb.remaining_budget() >= 12 {
        let tops = bb.top_verified_intermediates(6);
        let branch_cnt = tops.len().clamp(1, 4);
        let per_branch = (bb.remaining_budget() / branch_cnt).max(16);
        for (bi, state) in tops.into_iter().take(4).enumerate() {
            if bb.has_exact_solution() || bb.remaining_budget() == 0 {
                break;
            }
            let worker_peer = PeerId(((bi + 2) % 4) as u8);
            let claim_k = canonical_task_key(
                "mk_w1_mid",
                &format!("{:x}:{:x}", state.state_hash.0, state.state_hash.1),
            );
            if !bb.claim_task(worker_peer, claim_k, 1) {
                continue;
            }
            let rem = per_branch.min(bb.remaining_budget());
            if rem < 4 {
                break;
            }
            let mid_train: Vec<GridPair> = state
                .grids
                .iter()
                .cloned()
                .zip(outputs.iter().cloned())
                .map(|(input, output)| GridPair { input, output })
                .collect();
            let tail_prev = expr_tail_concept(&state.expr);
            let (sub, _) = synthesize_micro_single_stage(
                &mid_train,
                reg,
                library,
                proposer,
                assoc_mem,
                tail_prev,
                rem,
                allow_p0_skills,
                None,
            );
            let used = sub.nodes_used.min(rem);
            let _ = bb.record_work(worker_peer, 1, used, used);
            if let Some(second_expr) = sub.expr {
                let composed = ConceptExpr::Compose {
                    first: Box::new(state.expr.clone()),
                    second: Box::new(second_expr),
                };
                let sk = expr_count_skills(&composed, library);
                if sub.train_exact {
                    let cost = unfolded_micro_cost(&composed, library, 0) as f32;
                    bb.post_verified_solution(
                        VerifiedSolution {
                            expr_sig: composed.canonical_signature(0),
                            peer: worker_peer,
                            wave: 1,
                            expr: composed,
                            mdl_cost: cost,
                            skill_invocations: sk,
                            depth: 2,
                            proof: VerificationProof::ExecutionExact,
                        },
                        Some(state.peer),
                    );
                } else {
                    record_partial(composed, sub.best_acc, sk);
                }
            }
        }
        bb.finish_wave(1);
    }

    let metrics = bb.metrics();
    let sols = bb.synthesize_deterministic_solutions();
    if let Some(top) = sols.first() {
        let alt = sols.get(1).map(|s| s.expr.clone());
        return (
            MicroSynthResult {
                expr: Some(top.expr.clone()),
                alt_expr: alt,
                train_exact: true,
                best_acc: 1.0,
                nodes_used: metrics.total_nodes,
                skill_invocations: top.skill_invocations,
            },
            saved_inters,
            metrics,
        );
    }

    let (expr, best_acc, skill_invocations) = match best_partial {
        Some((e, a, s)) => (Some(e), a, s),
        None => (None, 0.0, 0),
    };
    (
        MicroSynthResult {
            expr,
            alt_expr: None,
            train_exact: false,
            best_acc,
            nodes_used: metrics.total_nodes,
            skill_invocations,
        },
        saved_inters,
        metrics,
    )
}

/// Instantiates clean literal-color/direction variants of a Hopfield-retrieved Wake `ConceptExpr`
/// (`M141-3`, Gentner Structure-Mapping `R-372`, strictly bounded to `<= max_variants`).
pub(crate) fn instantiate_micro_episode_variants(
    expr: &ConceptExpr,
    reg: &MicroKernelRegistry,
    target_cmodes: &[i64],
    max_variants: usize,
) -> Vec<ConceptExpr> {
    fn subst_paint_color(e: &ConceptExpr, paint_cid: ConceptId, new_cm: i64) -> ConceptExpr {
        match e {
            ConceptExpr::Call { concept, args } if *concept == paint_cid && args.len() == 3 => {
                let mut na = args.clone();
                if matches!(na[2], ConceptExpr::Const(ConceptValue::Int(v)) if (0..=9).contains(&v)) {
                    na[2] = ConceptExpr::Const(ConceptValue::Int(new_cm));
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
                    .map(|a| subst_paint_color(a, paint_cid, new_cm))
                    .collect(),
            },
            ConceptExpr::Compose { first, second } => ConceptExpr::Compose {
                first: Box::new(subst_paint_color(first, paint_cid, new_cm)),
                second: Box::new(subst_paint_color(second, paint_cid, new_cm)),
            },
            other => other.clone(),
        }
    }
    fn subst_slide_dir(e: &ConceptExpr, slide_cid: ConceptId, new_dm: i64) -> ConceptExpr {
        match e {
            ConceptExpr::Call { concept, args } if *concept == slide_cid && args.len() == 3 => {
                let mut na = args.clone();
                if matches!(na[2], ConceptExpr::Const(ConceptValue::Int(v)) if (0..=11).contains(&v)) {
                    na[2] = ConceptExpr::Const(ConceptValue::Int(new_dm));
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
                    .map(|a| subst_slide_dir(a, slide_cid, new_dm))
                    .collect(),
            },
            ConceptExpr::Compose { first, second } => ConceptExpr::Compose {
                first: Box::new(subst_slide_dir(first, slide_cid, new_dm)),
                second: Box::new(subst_slide_dir(second, slide_cid, new_dm)),
            },
            other => other.clone(),
        }
    }
    let paint_cid = reg.cid(VisualMicroOp::GridPaintMask);
    let slide_cid = reg.cid(VisualMicroOp::GridSlideMask);
    let mut out = vec![expr.clone()];
    let mut seen: HashSet<String> = HashSet::new();
    seen.insert(expr.canonical_signature(0));
    for &cm in target_cmodes.iter().take(3) {
        if out.len() >= max_variants {
            break;
        }
        let v = subst_paint_color(expr, paint_cid, cm);
        if seen.insert(v.canonical_signature(0)) {
            out.push(v);
        }
    }
    // If episode contains a directional GridSlideMask, also probe opposite/orthogonal cardinal dirs.
    let base_sig = expr.canonical_signature(0);
    if out.len() < max_variants && base_sig.contains(&format!("c{}", slide_cid.0)) {
        for dm in [0i64, 1, 2, 3, 4, 5, 6, 7] {
            if out.len() >= max_variants {
                break;
            }
            let v = subst_slide_dir(expr, slide_cid, dm);
            if seen.insert(v.canonical_signature(0)) {
                out.push(v);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 6b. Canonical Normalization & Behavioral Equivalence Clustering (`R-323`)
// ---------------------------------------------------------------------------

/// Canonicalizes commutative binary micro-kernel / relational ops and flattens double negations
/// / identity compositions so syntactically different equivalent traces pool support in `Stitch`.
pub fn canonicalize_visual_trace_expr(
    expr: &ConceptExpr,
    reg: &MicroKernelRegistry,
) -> ConceptExpr {
    let is_comm = |cid: ConceptId| -> bool {
        matches!(
            reg.cid_to_op.get(&cid),
            Some(VisualMicroOp::MaskAnd | VisualMicroOp::MaskOr | VisualMicroOp::MaskXor)
        )
    };
    let is_not = |cid: ConceptId| -> bool {
        matches!(reg.cid_to_op.get(&cid), Some(VisualMicroOp::MaskNot))
    };
    match expr {
        ConceptExpr::Call { concept, args } => {
            let mut c_args: Vec<ConceptExpr> = args
                .iter()
                .map(|a| canonicalize_visual_trace_expr(a, reg))
                .collect();
            if is_not(*concept) && c_args.len() == 1 {
                if let ConceptExpr::Call {
                    concept: inner_c,
                    args: inner_a,
                } = &c_args[0]
                {
                    if is_not(*inner_c) && inner_a.len() == 1 {
                        return inner_a[0].clone();
                    }
                }
            }
            if is_comm(*concept) && c_args.len() == 2 {
                let s0 = c_args[0].canonical_signature(0);
                let s1 = c_args[1].canonical_signature(0);
                if s1 < s0 {
                    c_args.swap(0, 1);
                }
            }
            ConceptExpr::Call {
                concept: *concept,
                args: c_args,
            }
        }
        ConceptExpr::Compose { first, second } => {
            let f = canonicalize_visual_trace_expr(first, reg);
            let s = canonicalize_visual_trace_expr(second, reg);
            if matches!(f, ConceptExpr::Var(0)) {
                return s;
            }
            if matches!(s, ConceptExpr::Var(0)) {
                return f;
            }
            ConceptExpr::Compose {
                first: Box::new(f),
                second: Box::new(s),
            }
        }
        ConceptExpr::Lambda { params, body } => ConceptExpr::Lambda {
            params: *params,
            body: Box::new(canonicalize_visual_trace_expr(body, reg)),
        },
        ConceptExpr::Not(inner) => {
            ConceptExpr::Not(Box::new(canonicalize_visual_trace_expr(inner, reg)))
        }
        ConceptExpr::Seq(xs) => ConceptExpr::Seq(
            xs.iter()
                .map(|x| canonicalize_visual_trace_expr(x, reg))
                .collect(),
        ),
        ConceptExpr::And(xs) => {
            let mut ys: Vec<ConceptExpr> = xs
                .iter()
                .map(|x| canonicalize_visual_trace_expr(x, reg))
                .collect();
            ys.sort_by_key(|e| e.canonical_signature(0));
            ConceptExpr::And(ys)
        }
        ConceptExpr::Fallback(xs) => ConceptExpr::Fallback(
            xs.iter()
                .map(|x| canonicalize_visual_trace_expr(x, reg))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Evaluates canonical 4-grid probes to cluster syntactically distinct but behaviorally
/// identical `Grid->Grid` / `Grid->Mask` subexpressions onto the smallest canonical AST (`R-323`).
pub fn cluster_behavioral_equivalents_in_traces(
    traces: &mut [ProgramTrace],
    host_template: &HybridVisualHost,
    library: &ConceptProgramLibrary,
    seed: u64,
) -> usize {
    if traces.len() < 2 {
        return 0;
    }
    let probes = generate_synthetic_play_tasks(seed ^ 0xB3A7_1290_0001, 4);
    let probe_grids: Vec<Grid> = probes.into_iter().filter_map(|mut v| v.pop()).collect();
    if probe_grids.len() < 4 {
        return 0;
    }
    let probe_key = |expr: &ConceptExpr| -> Option<(u64, u64)> {
        let mut h = host_template.clone();
        let mut h1 = 0xcbf29ce484222325u64;
        let mut h2 = 0x517cc1b727220a95u64;
        let mut any_non_trivial = false;
        for g in &probe_grids {
            h.reset();
            let gh = h.insert_grid(GridState::from_input(g));
            let val =
                evaluate_expr(expr, &[gh], library, &mut h, EvalBudget::default()).ok()?;
            let item_h = if let Some(gs) = h.get_grid(&val) {
                if gs.current != *g {
                    any_non_trivial = true;
                }
                let mut kh = 0x101u64 ^ ((gs.current.height as u64) << 16) ^ (gs.current.width as u64);
                for &c in &gs.current.cells {
                    kh = kh.wrapping_mul(0x100000001b3) ^ (c as u64);
                }
                kh
            } else {
                let m = h.masks.get(match &val {
                    ConceptValue::Handle { domain, id } if domain == "mask" => *id as usize,
                    _ => return None,
                })?;
                if !m.is_empty_mask() && m.count_true() < m.bits.len() {
                    any_non_trivial = true;
                }
                0x202u64 ^ m.hash_u64()
            };
            h1 = h1.wrapping_mul(0x100000001b3) ^ item_h;
            h2 = h2
                .wrapping_add(item_h.wrapping_mul(0x9e3779b97f4a7c15))
                .rotate_left(13);
        }
        if !any_non_trivial {
            return None;
        }
        Some((h1, h2))
    };
    let ast_size = |e: &ConceptExpr| -> usize { e.canonical_signature(0).len() };
    let mut reps: HashMap<(u64, u64), (usize, ConceptExpr)> = HashMap::new();
    let collect_sub = |e: &ConceptExpr, reps: &mut HashMap<(u64, u64), (usize, ConceptExpr)>| {
        if let ConceptExpr::Call { .. } | ConceptExpr::Compose { .. } = e {
            let sz = ast_size(e);
            if sz >= 10 {
                if let Some(k) = probe_key(e) {
                    let entry = reps.entry(k).or_insert_with(|| (sz, e.clone()));
                    if sz < entry.0
                        || (sz == entry.0
                            && e.canonical_signature(0) < entry.1.canonical_signature(0))
                    {
                        *entry = (sz, e.clone());
                    }
                }
            }
        }
    };
    for tr in traces.iter() {
        collect_sub(&tr.expr, &mut reps);
        if let ConceptExpr::Compose { first, second } = &tr.expr {
            collect_sub(first, &mut reps);
            collect_sub(second, &mut reps);
        }
    }
    let mut rewrites = 0usize;
    let rewrite_node = |e: &ConceptExpr, reps: &HashMap<(u64, u64), (usize, ConceptExpr)>| -> (ConceptExpr, usize) {
        if let Some(k) = probe_key(e) {
            if let Some((_, rep)) = reps.get(&k) {
                if rep.canonical_signature(0) != e.canonical_signature(0) {
                    return (rep.clone(), 1);
                }
            }
        }
        (e.clone(), 0)
    };
    // Zero-contradiction guard: only keep a behavioral rewrite on a trace if 100% of its
    // real `io_samples` still evaluate identically to `expected`!
    for tr in traces.iter_mut() {
        let orig = tr.expr.clone();
        let candidate = if let ConceptExpr::Compose { first, second } = &tr.expr {
            let (f2, r1) = rewrite_node(first, &reps);
            let (s2, r2) = rewrite_node(second, &reps);
            if r1 + r2 > 0 {
                Some((
                    ConceptExpr::Compose {
                        first: Box::new(f2),
                        second: Box::new(s2),
                    },
                    r1 + r2,
                ))
            } else {
                None
            }
        } else {
            let (e2, r) = rewrite_node(&tr.expr, &reps);
            if r > 0 { Some((e2, r)) } else { None }
        };
        if let Some((new_expr, n_rew)) = candidate {
            let mut h = host_template.clone();
            let all_ok = tr.io_samples.iter().all(|(inputs, expected)| {
                evaluate_expr(&new_expr, inputs, library, &mut h, EvalBudget::default())
                    .ok()
                    .is_some_and(|actual| h.values_equal(&actual, expected))
            });
            if all_ok {
                tr.expr = new_expr;
                rewrites += n_rew;
            } else {
                tr.expr = orig;
            }
        }
    }
    rewrites
}

// ---------------------------------------------------------------------------
// 7. Helmholtz Dream / Curiosity Play Engine (`R-341`, `R-342`, `R-343`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct HelmholtzDreamReport {
    pub synthetic_tasks: usize,
    pub dreams_accepted: usize,
    pub dream_skills_l1: usize,
    pub dream_skills_l2: usize,
    pub dream_degenerate_rejected: usize,
    pub proposer_trained: bool,
    pub wake_traces_imagination: usize,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Generates diverse procedural synthetic grids (rectangles, hollow frames, L/T/cross shapes,
/// isolated dots, multi-color clusters) with zero eval-data inspection.
pub fn generate_synthetic_play_tasks(seed: u64, n_tasks: usize) -> Vec<Vec<Grid>> {
    let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
    let mut tasks = Vec::with_capacity(n_tasks);
    for _ in 0..n_tasks {
        let mut grids = Vec::with_capacity(3);
        for gi in 0..3 {
            let h = 7 + (splitmix64(&mut rng) as usize % 4); // 7..=10
            let w = 7 + (splitmix64(&mut rng) as usize % 4);
            let mut cells = vec![0u8; h * w];
            let c1 = 1 + (splitmix64(&mut rng) as u8 % 8);
            let c2 = 1 + ((c1 + 1 + (splitmix64(&mut rng) as u8 % 5)) % 8);

            // Shape 1: hollow frame or filled rect
            let rh = 3 + (splitmix64(&mut rng) as usize % 3).min(h - 2);
            let rw = 3 + (splitmix64(&mut rng) as usize % 3).min(w - 2);
            let r0 = (splitmix64(&mut rng) as usize % (h - rh).max(1)).max(1).min(h - rh);
            let c0 = (splitmix64(&mut rng) as usize % (w - rw).max(1)).max(1).min(w - rw);
            let hollow = (gi + splitmix64(&mut rng) as usize).is_multiple_of(2);
            for r in r0..(r0 + rh).min(h) {
                for c in c0..(c0 + rw).min(w) {
                    if !hollow || r == r0 || r == r0 + rh - 1 || c == c0 || c == c0 + rw - 1 {
                        cells[r * w + c] = c1;
                    }
                }
            }
            // Add an L-arm / T-stub / noise dot for diverse local neighborhoods.
            if gi != 0 || splitmix64(&mut rng).is_multiple_of(2) {
                let nr = splitmix64(&mut rng) as usize % h;
                let nc = splitmix64(&mut rng) as usize % w;
                cells[nr * w + nc] = c2;
                if nc + 1 < w {
                    cells[nr * w + nc + 1] = c2;
                }
            }
            grids.push(Grid {
                height: h,
                width: w,
                cells,
            });
        }
        tasks.push(grids);
    }
    tasks
}

/// Procedurally samples diverse `2–5`-node micro-kernel expressions using a deterministic
/// `SplitMix64` grammar over the 16 universal `VisualMicroOp` atoms (zero hand-authored recipes!).
fn sample_procedural_micro_dreams(
    reg: &MicroKernelRegistry,
    seed: u64,
    n_samples: usize,
) -> Vec<ConceptExpr> {
    let mut rng = seed ^ 0x9B41_C3E7_1122_3344;
    let nz = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNonZero),
        args: vec![ConceptExpr::Var(0)],
    };
    let not_nz = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNot),
        args: vec![nz.clone()],
    };
    let b_row = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskCoordMod),
        args: vec![
            ConceptExpr::Var(0),
            ConceptExpr::Const(ConceptValue::Int(4)),
            ConceptExpr::Const(ConceptValue::Int(8)),
            ConceptExpr::Const(ConceptValue::Int(0)),
        ],
    };
    let b_col = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskCoordMod),
        args: vec![
            ConceptExpr::Var(0),
            ConceptExpr::Const(ConceptValue::Int(5)),
            ConceptExpr::Const(ConceptValue::Int(8)),
            ConceptExpr::Const(ConceptValue::Int(0)),
        ],
    };
    let border = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskOr),
        args: vec![b_row, b_col],
    };
    let ranges: [(VisualMicroOp, i64, i64); 8] = [
        (VisualMicroOp::MaskN4Count, 0, 0),
        (VisualMicroOp::MaskN4Count, 1, 1),
        (VisualMicroOp::MaskN4Count, 0, 3),
        (VisualMicroOp::MaskN4Count, 1, 4),
        (VisualMicroOp::MaskN4Count, 3, 4),
        (VisualMicroOp::MaskN4Count, 4, 4),
        (VisualMicroOp::MaskN8Count, 2, 8),
        (VisualMicroOp::MaskN8Count, 3, 3),
    ];
    let shifts: [(i64, i64); 6] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)];
    let color_modes: [i64; 11] = [-5, -3, -1, 0, 2, 3, 4, 5, 6, 7, 8];

    let sample_base = |r: &mut u64| -> ConceptExpr {
        match splitmix64(r) % 5 {
            0 => nz.clone(),
            1 => not_nz.clone(),
            2 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskColorEq),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(if splitmix64(r).is_multiple_of(2) { -1 } else { -2 })),
                ],
            },
            3 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskCoordMod),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(2)),
                    ConceptExpr::Const(ConceptValue::Int(2)),
                    ConceptExpr::Const(ConceptValue::Int((splitmix64(r) % 2) as i64)),
                ],
            },
            _ => border.clone(),
        }
    };
    let sample_derived = |r: &mut u64| -> ConceptExpr {
        // Exact M129i `SplitMix64` stream preserved verbatim so all M129i L1/L2 skills stay intact.
        match splitmix64(r) % 5 {
            0 | 1 => {
                let (op, lo, hi) = ranges[splitmix64(r) as usize % ranges.len()];
                ConceptExpr::Call {
                    concept: reg.cid(op),
                    args: vec![
                        nz.clone(),
                        ConceptExpr::Const(ConceptValue::Int(lo)),
                        ConceptExpr::Const(ConceptValue::Int(hi)),
                    ],
                }
            }
            2 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskRayVisible),
                args: vec![
                    nz.clone(),
                    ConceptExpr::Const(ConceptValue::Int((splitmix64(r) % 4) as i64)),
                ],
            },
            3 => {
                let (dr, dc) = shifts[splitmix64(r) as usize % shifts.len()];
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskShift),
                    args: vec![
                        nz.clone(),
                        ConceptExpr::Const(ConceptValue::Int(dr)),
                        ConceptExpr::Const(ConceptValue::Int(dc)),
                    ],
                }
            }
            _ => {
                if splitmix64(r).is_multiple_of(2) {
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskReflect),
                        args: vec![
                            nz.clone(),
                            ConceptExpr::Const(ConceptValue::Int((splitmix64(r) % 3) as i64)),
                        ],
                    }
                } else {
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskNot),
                        args: vec![ConceptExpr::Call {
                            concept: reg.cid(VisualMicroOp::MaskFloodFrom),
                            args: vec![
                                border.clone(),
                                nz.clone(),
                                ConceptExpr::Const(ConceptValue::Int(4)),
                            ],
                        }],
                    }
                }
            }
        }
    };

    let mut out = Vec::with_capacity(n_samples + n_samples / 4);
    for _ in 0..n_samples {
        let m1 = sample_base(&mut rng);
        let m2 = sample_derived(&mut rng);
        let mask = match splitmix64(&mut rng) % 4 {
            0 | 1 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskAnd),
                args: vec![m1, m2],
            },
            2 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskOr),
                args: vec![m1, m2],
            },
            _ => m2,
        };
        let cm = color_modes[splitmix64(&mut rng) as usize % color_modes.len()];
        let expr = if splitmix64(&mut rng).is_multiple_of(6) {
            let (dr, dc) = shifts[splitmix64(&mut rng) as usize % shifts.len()];
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridCompose),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridShift),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(dr)),
                            ConceptExpr::Const(ConceptValue::Int(dc)),
                        ],
                    },
                    mask,
                ],
            }
        } else {
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridPaintMask),
                args: vec![
                    ConceptExpr::Var(0),
                    mask,
                    ConceptExpr::Const(ConceptValue::Int(cm)),
                ],
            }
        };
        out.push(expr);
    }

    // M129j-4 (independent RNG stream so M129i skills are 100% preserved!): append dreams over
    // the 4 new universal micro-atoms + variable-dim crop + slide + 2-step Compose.
    let mut rng2 = seed ^ 0xA11C_E551_2904_0001;
    let extra_n = n_samples / 4;
    for _ in 0..extra_n {
        let cm = color_modes[splitmix64(&mut rng2) as usize % color_modes.len()];
        let mask_new = match splitmix64(&mut rng2) % 3 {
            0 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskRayCast),
                args: vec![
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskColorEq),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(-2)),
                        ],
                    },
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskColorEq),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(-1)),
                        ],
                    },
                    ConceptExpr::Const(ConceptValue::Int(
                        if splitmix64(&mut rng2).is_multiple_of(2) {
                            8
                        } else {
                            (splitmix64(&mut rng2) % 4) as i64
                        },
                    )),
                ],
            },
            1 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskSymmetryAxis),
                args: vec![
                    nz.clone(),
                    ConceptExpr::Const(ConceptValue::Int((splitmix64(&mut rng2) % 3) as i64)),
                ],
            },
            _ => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskSpatialRelation),
                args: vec![
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskColorEq),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(-1)),
                        ],
                    },
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskColorEq),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(-2)),
                        ],
                    },
                    ConceptExpr::Const(ConceptValue::Int((splitmix64(&mut rng2) % 6) as i64)),
                ],
            },
        };
        let expr = match splitmix64(&mut rng2) % 5 {
            0 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridPeriodicTile),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int((splitmix64(&mut rng2) % 3) as i64)),
                ],
            },
            1 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridCropMask),
                args: vec![ConceptExpr::Var(0), nz.clone()],
            },
            2 => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridSlideMask),
                args: vec![
                    ConceptExpr::Var(0),
                    mask_new,
                    ConceptExpr::Const(ConceptValue::Int((splitmix64(&mut rng2) % 4) as i64)),
                ],
            },
            3 => {
                let (dr, dc) = shifts[splitmix64(&mut rng2) as usize % shifts.len()];
                ConceptExpr::Compose {
                    first: Box::new(ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridPaintMask),
                        args: vec![
                            ConceptExpr::Var(0),
                            mask_new,
                            ConceptExpr::Const(ConceptValue::Int(cm)),
                        ],
                    }),
                    second: Box::new(ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridShift),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(dr)),
                            ConceptExpr::Const(ConceptValue::Int(dc)),
                        ],
                    }),
                }
            }
            _ => ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridPaintMask),
                args: vec![
                    ConceptExpr::Var(0),
                    mask_new,
                    ConceptExpr::Const(ConceptValue::Int(cm)),
                ],
            },
        };
        out.push(expr);
    }
    out
}

/// Generates up to `max_total` novelty-filtered, non-degenerate Helmholtz skill-dream
/// `(task_pure_delta_128d, concept_ids)` examples (`R-341`, `R-342`, `R-075`) strictly from
/// synthetic procedural grids. Never touches `wake_traces` (`M67` quarantine).
pub fn generate_helmholtz_skill_dreams(
    library: &ConceptProgramLibrary,
    og_host: &mut crate::object_graph::ObjectGraphHost,
    micro_reg: Option<&MicroKernelRegistry>,
    seed: u64,
    max_per_skill: usize,
    max_total: usize,
) -> Vec<(Vec<f32>, Vec<ConceptId>)> {
    if max_total == 0 || max_per_skill == 0 {
        return Vec::new();
    }
    let play_tasks = generate_synthetic_play_tasks(seed ^ 0x4E5A_2B19, 24);
    let mut dreams = Vec::new();
    let mut seen_out: BTreeSet<String> = BTreeSet::new();
    let mut host = HybridVisualHost::new(og_host.clone(), micro_reg);

    for (pi, prog) in library.programs.iter().enumerate() {
        if prog.status == AbstractionStatus::Retired || dreams.len() >= max_total {
            continue;
        }
        let mut added_for_skill = 0usize;
        let call_expr = if prog.arity == 1 {
            ConceptExpr::Call {
                concept: prog.concept_id,
                args: vec![ConceptExpr::Var(0)],
            }
        } else {
            continue; // Conservative: only unary ground-callable skills dream cleanly without type guesses.
        };
        for (ti, inputs) in play_tasks.iter().enumerate() {
            if added_for_skill >= max_per_skill || dreams.len() >= max_total {
                break;
            }
            if (ti + pi) % 2 != 0 {
                continue;
            }
            let mut pairs = Vec::with_capacity(inputs.len());
            let mut out_grids = Vec::with_capacity(inputs.len());
            let mut ok = true;
            let mut any_diff = false;
            for g in inputs {
                let gh = host.insert_grid(GridState::from_input(g));
                let res = evaluate_expr(&call_expr, &[gh], library, &mut host, EvalBudget::default());
                let Some(og) = res.ok().and_then(|v| host.get_grid(&v).map(|gs| gs.current.clone())) else {
                    ok = false;
                    break;
                };
                let df = grids_diff_fraction(g, &og);
                if (0.02..=0.90).contains(&df) {
                    any_diff = true;
                }
                pairs.push(GridPair {
                    input: g.clone(),
                    output: og.clone(),
                });
                out_grids.push(og);
            }
            if !ok || !any_diff {
                continue;
            }
            let key = grids_semantic_key(&out_grids);
            if !seen_out.insert(key) {
                continue;
            }
            let mut cids = vec![prog.concept_id];
            for c in &prog.dependencies {
                if !cids.contains(c) {
                    cids.push(*c);
                }
            }
            dreams.push((task_pure_delta_128d(&pairs), cids));
            added_for_skill += 1;
        }
    }
    dreams
}

/// Runs the 2-round Helmholtz Dream / Curiosity Play phase over synthetic grids:
/// - Round 1: procedurally sampled, novelty-filtered micro-kernel dreams -> `consolidate_dream_program_traces` (L1)
/// - Round 2: compositions over Round-1 `Stitch`-invented L1 skills -> `consolidate_dream_program_traces` (L2)
/// - Trains `JepaProgramProposer(128, 48, seed)` purely on self-generated dream `(delta128, concepts)`.
/// - Strictly `M67` quarantined: zero dream traces ever enter `mem.concept_programs().wake_traces`.
pub fn run_helmholtz_play_dream_phase(
    mem: &mut AssociativeMemory,
    reg: &MicroKernelRegistry,
    seed: u64,
    n_tasks: usize,
) -> (JepaProgramProposer, HelmholtzDreamReport) {
    run_helmholtz_play_dream_phase_scaled(mem, reg, None, seed, n_tasks, 256)
}

/// Generates diverse procedural 2-grid geometric worlds (`5x5..12x12`) covering multi-object
/// scenes, hollow frames, symmetry-broken motifs, collinear ray gaps, periodic 2D patterns
/// with missing patches, full dividers, and multi-color anchors (`M129k-4`, strictly synthetic).
pub fn generate_synthetic_play_tasks_rich(seed: u64, n_tasks: usize) -> Vec<Vec<Grid>> {
    let mut rng = seed ^ 0x51D7_E42B_9C03_7711;
    let mut tasks = Vec::with_capacity(n_tasks);
    for ti in 0..n_tasks {
        let arch = ti % 7;
        let mut grids = Vec::with_capacity(2);
        for gi in 0..2 {
            let h = 6 + (splitmix64(&mut rng) as usize % 6); // 6..=11
            let w = 6 + (splitmix64(&mut rng) as usize % 6);
            let mut cells = vec![0u8; h * w];
            let c1 = 1 + (splitmix64(&mut rng) as u8 % 8);
            let c2 = 1 + ((c1 + (splitmix64(&mut rng) as u8 % 7)) % 8);
            let c3 = 1 + ((c2 + (splitmix64(&mut rng) as u8 % 6)) % 8);
            match arch {
                0 => {
                    // Multi-object scene (2..5 non-overlapping blobs/rects of varying sizes & colors).
                    let n_obj = 2 + (splitmix64(&mut rng) as usize % 4);
                    for oi in 0..n_obj {
                        let bh = 1 + (splitmix64(&mut rng) as usize % 3).min(h - 1);
                        let bw = 1 + (splitmix64(&mut rng) as usize % 3).min(w - 1);
                        let r0 = splitmix64(&mut rng) as usize % (h - bh + 1);
                        let c0 = splitmix64(&mut rng) as usize % (w - bw + 1);
                        let col = [c1, c2, c3][oi % 3];
                        for r in r0..(r0 + bh) {
                            for c in c0..(c0 + bw) {
                                cells[r * w + c] = col;
                            }
                        }
                    }
                }
                1 => {
                    // Hollow frame(s) + isolated interior or exterior marker dot.
                    let rh = 3 + (splitmix64(&mut rng) as usize % 3).min(h.saturating_sub(2));
                    let rw = 3 + (splitmix64(&mut rng) as usize % 3).min(w.saturating_sub(2));
                    let r0 = (splitmix64(&mut rng) as usize % (h - rh).max(1)).min(h - rh);
                    let c0 = (splitmix64(&mut rng) as usize % (w - rw).max(1)).min(w - rw);
                    for r in r0..(r0 + rh) {
                        for c in c0..(c0 + rw) {
                            if r == r0 || r == r0 + rh - 1 || c == c0 || c == c0 + rw - 1 {
                                cells[r * w + c] = c1;
                            }
                        }
                    }
                    let dr = splitmix64(&mut rng) as usize % h;
                    let dc = splitmix64(&mut rng) as usize % w;
                    if cells[dr * w + dc] == 0 {
                        cells[dr * w + dc] = c2;
                    }
                }
                2 => {
                    // Symmetry-broken motif on left/top half (H or V).
                    let horiz = (ti + gi).is_multiple_of(2);
                    for r in 0..h {
                        for c in 0..w {
                            let in_half = if horiz { c < w / 2 } else { r < h / 2 };
                            if in_half && splitmix64(&mut rng).is_multiple_of(4) {
                                cells[r * w + c] = c1;
                            }
                        }
                    }
                    if horiz {
                        for r in 1..h.saturating_sub(1) {
                            if splitmix64(&mut rng).is_multiple_of(3) {
                                cells[r * w + (w - 1 - (r % (w / 2).max(1)))] = c1;
                            }
                        }
                    }
                    cells[(h / 2) * w + (w / 2).min(w - 1)] = c2;
                }
                3 => {
                    // Collinear ray-gap endpoints along rows & columns.
                    let n_pairs = 2 + (splitmix64(&mut rng) as usize % 2);
                    for pi in 0..n_pairs {
                        let col = if pi == 0 { c1 } else { c2 };
                        if splitmix64(&mut rng).is_multiple_of(2) {
                            let r = splitmix64(&mut rng) as usize % h;
                            let a = splitmix64(&mut rng) as usize % (w / 2).max(1);
                            let b = (w / 2 + splitmix64(&mut rng) as usize % (w - w / 2).max(1))
                                .min(w - 1);
                            cells[r * w + a] = col;
                            cells[r * w + b] = col;
                        } else {
                            let c = splitmix64(&mut rng) as usize % w;
                            let a = splitmix64(&mut rng) as usize % (h / 2).max(1);
                            let b = (h / 2 + splitmix64(&mut rng) as usize % (h - h / 2).max(1))
                                .min(h - 1);
                            cells[a * w + c] = col;
                            cells[b * w + c] = col;
                        }
                    }
                }
                4 => {
                    // Periodic 2D pattern with 1..3 masked missing patches.
                    let pr = 2 + (splitmix64(&mut rng) as usize % 2);
                    let pc = 2 + (splitmix64(&mut rng) as usize % 2);
                    let mut tile = vec![0u8; pr * pc];
                    for t in &mut tile {
                        let v = splitmix64(&mut rng) % 4;
                        *t = match v {
                            0 => c1,
                            1 => c2,
                            2 => c3,
                            _ => 0,
                        };
                    }
                    for r in 0..h {
                        for c in 0..w {
                            cells[r * w + c] = tile[(r % pr) * pc + (c % pc)];
                        }
                    }
                    for _ in 0..2 {
                        let mr = splitmix64(&mut rng) as usize % h;
                        let mc = splitmix64(&mut rng) as usize % w;
                        cells[mr * w + mc] = 0;
                    }
                }
                5 => {
                    // Full-row or full-col divider separating two panels.
                    if (ti + gi).is_multiple_of(2) {
                        let div = (1 + splitmix64(&mut rng) as usize % h.saturating_sub(2).max(1))
                            .min(h - 1);
                        for c in 0..w {
                            cells[div * w + c] = c3;
                        }
                    } else {
                        let div = (1 + splitmix64(&mut rng) as usize % w.saturating_sub(2).max(1))
                            .min(w - 1);
                        for r in 0..h {
                            cells[r * w + div] = c3;
                        }
                    }
                    for _ in 0..((h * w) / 6).max(2) {
                        let r = splitmix64(&mut rng) as usize % h;
                        let c = splitmix64(&mut rng) as usize % w;
                        if cells[r * w + c] == 0 {
                            cells[r * w + c] = if splitmix64(&mut rng).is_multiple_of(2) {
                                c1
                            } else {
                                c2
                            };
                        }
                    }
                }
                _ => {
                    // Multi-color anchor + sparse singletons/pairs.
                    let ar = splitmix64(&mut rng) as usize % h.saturating_sub(2).max(1);
                    let ac = splitmix64(&mut rng) as usize % w.saturating_sub(2).max(1);
                    cells[ar * w + ac] = c1;
                    if ac + 1 < w {
                        cells[ar * w + ac + 1] = c2;
                    }
                    if ar + 1 < h {
                        cells[(ar + 1) * w + ac] = c3;
                    }
                    for _ in 0..5 {
                        let r = splitmix64(&mut rng) as usize % h;
                        let c = splitmix64(&mut rng) as usize % w;
                        if cells[r * w + c] == 0 {
                            cells[r * w + c] = c1;
                        }
                    }
                }
            }
            grids.push(Grid {
                height: h,
                width: w,
                cells,
            });
        }
        tasks.push(grids);
    }
    tasks
}

fn sample_dream_micro_step(
    reg: &MicroKernelRegistry,
    skill_cids: &[(ConceptId, u8)],
    rng: &mut u64,
) -> (ConceptExpr, Vec<ConceptId>) {
    let nz = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNonZero),
        args: vec![ConceptExpr::Var(0)],
    };
    let not_nz = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNot),
        args: vec![nz.clone()],
    };
    let border = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskOr),
        args: vec![
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskCoordMod),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(4)),
                    ConceptExpr::Const(ConceptValue::Int(8)),
                    ConceptExpr::Const(ConceptValue::Int(0)),
                ],
            },
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskCoordMod),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(5)),
                    ConceptExpr::Const(ConceptValue::Int(8)),
                    ConceptExpr::Const(ConceptValue::Int(0)),
                ],
            },
        ],
    };
    let dom = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskColorEq),
        args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-1))],
    };
    let rarest = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskColorEq),
        args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-2))],
    };
    let color_modes: [i64; 6] = [-1, -2, -3, -6, 2, 5];
    let cm = color_modes[splitmix64(rng) as usize % color_modes.len()];
    let shifts: [(i64, i64); 6] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)];

    // Occasionally apply an active Stitch skill directly.
    if !skill_cids.is_empty() && splitmix64(rng).is_multiple_of(7) {
        let (scid, arity) = skill_cids[splitmix64(rng) as usize % skill_cids.len()];
        let expr = if arity == 1 {
            ConceptExpr::Call {
                concept: scid,
                args: vec![ConceptExpr::Var(0)],
            }
        } else {
            ConceptExpr::Call {
                concept: scid,
                args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(cm))],
            }
        };
        return (expr, vec![scid]);
    }

    let (mask_expr, mask_cids) = match splitmix64(rng) % 10 {
        0 => (
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskAnd),
                args: vec![
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskNot),
                        args: vec![ConceptExpr::Call {
                            concept: reg.cid(VisualMicroOp::MaskFloodFrom),
                            args: vec![border, nz.clone(), ConceptExpr::Const(ConceptValue::Int(4))],
                        }],
                    },
                    not_nz,
                ],
            },
            vec![
                reg.cid(VisualMicroOp::MaskFloodFrom),
                reg.cid(VisualMicroOp::MaskNot),
                reg.cid(VisualMicroOp::MaskAnd),
            ],
        ),
        1 => {
            let dm = if splitmix64(rng).is_multiple_of(2) {
                8
            } else {
                (splitmix64(rng) % 4) as i64
            };
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskRayCast),
                    args: vec![rarest, dom, ConceptExpr::Const(ConceptValue::Int(dm))],
                },
                vec![
                    reg.cid(VisualMicroOp::MaskRayCast),
                    reg.cid(VisualMicroOp::MaskColorEq),
                ],
            )
        }
        2 => {
            let ax = (splitmix64(rng) % 5) as i64;
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskSymmetryAxis),
                    args: vec![nz.clone(), ConceptExpr::Const(ConceptValue::Int(ax))],
                },
                vec![reg.cid(VisualMicroOp::MaskSymmetryAxis)],
            )
        }
        3 => {
            let rel = (splitmix64(rng) % 8) as i64;
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskSpatialRelation),
                    args: vec![dom, rarest, ConceptExpr::Const(ConceptValue::Int(rel))],
                },
                vec![reg.cid(VisualMicroOp::MaskSpatialRelation)],
            )
        }
        4 => {
            let conn = (splitmix64(rng) % 4) as i64;
            let rkey = (splitmix64(rng) % 25) as i64;
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskComponentSelect),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(conn)),
                        ConceptExpr::Const(ConceptValue::Int(rkey)),
                    ],
                },
                vec![reg.cid(VisualMicroOp::MaskComponentSelect)],
            )
        }
        5 => {
            let lo = (splitmix64(rng) % 4) as i64;
            let hi = (lo + (splitmix64(rng) % (5 - lo as u64)) as i64).min(4);
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskN4Count),
                    args: vec![
                        nz.clone(),
                        ConceptExpr::Const(ConceptValue::Int(lo)),
                        ConceptExpr::Const(ConceptValue::Int(hi)),
                    ],
                },
                vec![reg.cid(VisualMicroOp::MaskN4Count)],
            )
        }
        6 => {
            let lo = (splitmix64(rng) % 4) as i64;
            let hi = (lo + 2).min(8);
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskN8Count),
                    args: vec![
                        nz.clone(),
                        ConceptExpr::Const(ConceptValue::Int(lo)),
                        ConceptExpr::Const(ConceptValue::Int(hi)),
                    ],
                },
                vec![reg.cid(VisualMicroOp::MaskN8Count)],
            )
        }
        7 => {
            let dir = (splitmix64(rng) % 4) as i64;
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskRayVisible),
                    args: vec![nz.clone(), ConceptExpr::Const(ConceptValue::Int(dir))],
                },
                vec![reg.cid(VisualMicroOp::MaskRayVisible)],
            )
        }
        8 => {
            let ax = (splitmix64(rng) % 3) as i64;
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskReflect),
                    args: vec![nz.clone(), ConceptExpr::Const(ConceptValue::Int(ax))],
                },
                vec![reg.cid(VisualMicroOp::MaskReflect)],
            )
        }
        _ => {
            let (dr, dc) = shifts[splitmix64(rng) as usize % shifts.len()];
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskShift),
                    args: vec![
                        nz.clone(),
                        ConceptExpr::Const(ConceptValue::Int(dr)),
                        ConceptExpr::Const(ConceptValue::Int(dc)),
                    ],
                },
                vec![reg.cid(VisualMicroOp::MaskShift)],
            )
        }
    };

    match splitmix64(rng) % 10 {
        0..=3 => {
            let mut cids = vec![reg.cid(VisualMicroOp::GridPaintMask)];
            cids.extend(mask_cids);
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::GridPaintMask),
                    args: vec![ConceptExpr::Var(0), mask_expr, ConceptExpr::Const(ConceptValue::Int(cm))],
                },
                cids,
            )
        }
        4 | 5 => {
            let dm = (splitmix64(rng) % 17) as i64;
            let mut cids = vec![reg.cid(VisualMicroOp::GridSlideMask)];
            cids.extend(mask_cids);
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::GridSlideMask),
                    args: vec![ConceptExpr::Var(0), mask_expr, ConceptExpr::Const(ConceptValue::Int(dm))],
                },
                cids,
            )
        }
        6 => {
            let (dr, dc) = shifts[splitmix64(rng) as usize % shifts.len()];
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::GridShift),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(dr)),
                        ConceptExpr::Const(ConceptValue::Int(dc)),
                    ],
                },
                vec![reg.cid(VisualMicroOp::GridShift)],
            )
        }
        7 => {
            let pmode = (splitmix64(rng) % 3) as i64;
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::GridPeriodicTile),
                    args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(pmode))],
                },
                vec![reg.cid(VisualMicroOp::GridPeriodicTile)],
            )
        }
        8 => {
            let mut cids = vec![reg.cid(VisualMicroOp::GridCropMask)];
            cids.extend(mask_cids);
            (
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::GridCropMask),
                    args: vec![ConceptExpr::Var(0), mask_expr],
                },
                cids,
            )
        }
        _ => {
            if splitmix64(rng).is_multiple_of(2) {
                let sub_m = (splitmix64(rng) % 3) as i64;
                let sub_p = (splitmix64(rng) % 5) as i64;
                (
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridSubgrid),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(sub_m)),
                            ConceptExpr::Const(ConceptValue::Int(sub_p)),
                        ],
                    },
                    vec![reg.cid(VisualMicroOp::GridSubgrid)],
                )
            } else {
                let rm = (splitmix64(rng) % 3) as i64;
                let rf = if rm == 0 {
                    2 + (splitmix64(rng) % 2) as i64
                } else {
                    (splitmix64(rng) % 8) as i64
                };
                (
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::GridResample),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(rm)),
                            ConceptExpr::Const(ConceptValue::Int(rf)),
                        ],
                    },
                    vec![reg.cid(VisualMicroOp::GridResample)],
                )
            }
        }
    }
}

struct DreamAssocStep {
    q_512d: Vec<f32>,
    eff_512d: Vec<f32>,
    prev_op: Option<ConceptId>,
    next_op: ConceptId,
    aux_cids: Vec<ConceptId>,
}

/// Scaled `M67`-quarantined Helmholtz Dream/Play phase (`M129k-4`, `R-323`, `R-341`–`R-343`).
///
/// 1. Runs the deterministic 2-round `Stitch` skill-compression rounds (`L1 -> L2 -> L3`,
///    strictly `is_imagination = true`, `wake_traces_imagination == 0`).
/// 2. Deterministically samples `2–4`-step multi-object & variable-dimension compositions across
///    all `25` `VisualMicroOp`s + active `Stitch` skills (and `OgOp` chains when `og_reg.is_some()`)
///    in parallel via `par_map_deterministic`, deduplicates by behavioral equivalence up to
///    `target_assoc_dreams`, populates `AssociativeMemory`'s `512d` empirical operator prototypes,
///    Modern Hopfield step exemplars, and Hebbian transition graph, and rebuilds CSLS cohorts.
pub fn run_helmholtz_play_dream_phase_scaled(
    mem: &mut AssociativeMemory,
    reg: &MicroKernelRegistry,
    og_reg: Option<&ObjectGraphRegistry>,
    seed: u64,
    n_tasks: usize,
    target_assoc_dreams: usize,
) -> (JepaProgramProposer, HelmholtzDreamReport) {
    let (proposer, mut report) =
        run_helmholtz_play_dream_stitch_core(mem, reg, seed, n_tasks);

    if target_assoc_dreams == 0 {
        return (proposer, report);
    }

    let rich_tasks = generate_synthetic_play_tasks_rich(seed ^ 0xD4E3_2026, n_tasks.max(64));
    let active_micro_skills: Vec<(ConceptId, u8)> = mem
        .concept_programs()
        .programs
        .iter()
        .filter(|p| {
            p.status != AbstractionStatus::Retired
                && (p.arity == 1 || p.arity == 2)
                && expr_uses_only_micro_and_skills(&p.body, reg, mem.concept_programs())
        })
        .map(|p| (p.concept_id, p.arity))
        .collect();
    let lib_snap = mem.concept_programs().clone();

    let n_candidates = target_assoc_dreams.saturating_mul(2).clamp(256, 10_000);
    let idx_vec: Vec<usize> = (0..n_candidates).collect();
    const OG_GRID_OPS: [OgOp; 18] = [
        OgOp::GridFlipH,
        OgOp::GridFlipV,
        OgOp::GridRot90,
        OgOp::GridRot180,
        OgOp::GridRot270,
        OgOp::GridTranspose,
        OgOp::GridCompleteSymH,
        OgOp::GridCompleteSymV,
        OgOp::GridCompleteSymRot180,
        OgOp::GridGravityDir,
        OgOp::GridFillBbox,
        OgOp::GridOutlineFg,
        OgOp::GridInteriorFg,
        OgOp::GridConnectCollinearH,
        OgOp::GridConnectCollinearV,
        OgOp::GridDenoiseNeighbors,
        OgOp::GridRecolorDominant,
        OgOp::GridRecolorRarest,
    ];
    const OG_SEG_MODES: [(OgOp, SegmentationMode); 4] = [
        (OgOp::Objects4Conn, SegmentationMode::Conn4),
        (OgOp::Objects8Conn, SegmentationMode::Conn8),
        (OgOp::ObjectsMulticolor, SegmentationMode::Multicolor4),
        (OgOp::ObjectsByColor, SegmentationMode::ByColor),
    ];
    const OG_TRANSFORMS: [OgOp; 8] = [
        OgOp::ObjFlipH,
        OgOp::ObjFlipV,
        OgOp::ObjRot90,
        OgOp::ObjFillInterior,
        OgOp::ObjRecolor,
        OgOp::ObjExtractOutline,
        OgOp::ObjMarkCenter,
        OgOp::ObjSlideToNearestBoundary,
    ];

    let results = crate::object_graph_synth::par_map_deterministic(&idx_vec, |_, &ci| {
        let mut rng = seed ^ (ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA11C_E550;
        let start_grids = rich_tasks[ci % rich_tasks.len()].clone();
        let use_og = og_reg.is_some() && (ci % 5 < 2);

        let mut step_states: Vec<Vec<Grid>> = vec![start_grids.clone()];
        let mut step_ops: Vec<(ConceptId, Vec<ConceptId>)> = Vec::new();
        let n_steps = 2 + (splitmix64(&mut rng) as usize % 3); // 2..=4 steps

        if use_og {
            let or = og_reg?;
            let mut cur = start_grids.clone();
            let mut ok = true;
            for si in 0..n_steps {
                if si == 0 && splitmix64(&mut rng).is_multiple_of(2) {
                    // Object-pipeline dream: Objects* -> Transform* -> Render*
                    let (seg_op, seg_m) = OG_SEG_MODES[splitmix64(&mut rng) as usize % 4];
                    let tr_op = OG_TRANSFORMS[splitmix64(&mut rng) as usize % OG_TRANSFORMS.len()];
                    let rop = if splitmix64(&mut rng).is_multiple_of(2) {
                        OgOp::RenderOnBg
                    } else {
                        OgOp::RenderOntoGrid
                    };
                    let mut next = Vec::with_capacity(cur.len());
                    for g in &cur {
                        let st = GridState::from_input(g);
                        let objs = segment_grid(&st.current, st.bg, seg_m);
                        if objs.is_empty() || objs.len() > 24 {
                            ok = false;
                            break;
                        }
                        let tr_objs: Vec<_> = objs
                            .iter()
                            .filter_map(|o| transform_object(tr_op, o, None, None, 2))
                            .collect();
                        if tr_objs.is_empty() {
                            ok = false;
                            break;
                        }
                        if let Some(ng) = render_objects_op(rop, &st, &tr_objs, None, -1, -1) {
                            next.push(ng.current);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok || next == cur {
                        ok = false;
                        break;
                    }
                    step_ops.push((or.cid(seg_op), vec![]));
                    step_states.push(cur.clone());
                    step_ops.push((or.cid(tr_op), vec![or.cid(rop)]));
                    step_states.push(next);
                    break;
                }
                let op = OG_GRID_OPS[splitmix64(&mut rng) as usize % OG_GRID_OPS.len()];
                let p1 = if op == OgOp::GridGravityDir {
                    (splitmix64(&mut rng) % 4) as i64
                } else {
                    -1
                };
                let mut next = Vec::with_capacity(cur.len());
                for g in &cur {
                    let st = GridState::from_input(g);
                    if let Some(ng) = apply_grid_op(op, &st, None, p1, -1) {
                        next.push(ng.current);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok || next == cur {
                    ok = false;
                    break;
                }
                step_ops.push((or.cid(op), vec![]));
                step_states.push(next.clone());
                cur = next;
            }
            if !ok || step_ops.is_empty() {
                return None;
            }
        } else {
            let mut cur = start_grids.clone();
            let mut ok = true;
            for _ in 0..n_steps {
                let (expr, aux_cids) = sample_dream_micro_step(reg, &active_micro_skills, &mut rng);
                let Some(head_cid) = expr_head_concept(&expr) else {
                    ok = false;
                    break;
                };
                let mut next = Vec::with_capacity(cur.len());
                for g in &cur {
                    if let Some(ng) = eval_micro_on_grid_pair(&expr, g, reg, &lib_snap) {
                        next.push(ng);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok || next == cur {
                    ok = false;
                    break;
                }
                step_ops.push((head_cid, aux_cids));
                step_states.push(next.clone());
                cur = next;
            }
            if !ok || step_ops.is_empty() {
                return None;
            }
        }

        let final_grids = step_states.last()?;
        if final_grids == &start_grids {
            return None;
        }
        let bkey = (
            grids_semantic_hash(final_grids).0 ^ grids_semantic_hash(&start_grids).0,
            grids_semantic_hash(final_grids).1 ^ grids_semantic_hash(&start_grids).1,
        );
        let mut steps_out = Vec::with_capacity(step_ops.len());
        let mut prev_op: Option<ConceptId> = None;
        for (ti, (next_op, aux_cids)) in step_ops.into_iter().enumerate() {
            let s_cur = &step_states[ti];
            let s_nxt = &step_states[ti + 1];
            let eff_512d = encode_residual_512d(s_cur, s_nxt);
            let q_512d = if ti + 1 == step_states.len() - 1 {
                eff_512d.clone()
            } else {
                encode_residual_512d(s_cur, final_grids)
            };
            steps_out.push(DreamAssocStep {
                q_512d,
                eff_512d,
                prev_op,
                next_op,
                aux_cids,
            });
            prev_op = Some(next_op);
        }
        Some((bkey, steps_out))
    });

    let mut seen_bkeys: HashSet<(u64, u64)> = HashSet::new();
    let mut assoc_dreams_accepted = 0usize;
    for item in results.into_iter().flatten() {
        if assoc_dreams_accepted >= target_assoc_dreams {
            break;
        }
        let (bkey, steps) = item;
        if !seen_bkeys.insert(bkey) {
            continue;
        }
        assoc_dreams_accepted += 1;
        for st in steps {
            mem.update_operator_prototype(st.next_op, &st.eff_512d, 0.15);
            for aux in st.aux_cids {
                mem.update_operator_prototype(aux, &st.eff_512d, 0.08);
            }
            // M67 Quarantine: strictly `is_imagination = true`! Low weight keeps real Wake dominant (`R-342`).
            mem.record_hopfield_step(&st.q_512d, st.prev_op, st.next_op, 0.25, true);
            if let Some(prev) = st.prev_op {
                mem.strengthen_operator_transition(prev, st.next_op, 0.35, 0, true);
            }
        }
    }
    // Index Dream-minted L1/L2 MicroKernel skills directly so they are retrievable via CSLS/Hopfield (`M67` quarantined).
    let dream_lib_snap = mem.concept_programs().clone();
    for prog in &dream_lib_snap.programs {
        if prog.status == AbstractionStatus::Retired
            || !(prog.arity == 1 || prog.arity == 2)
            || !expr_uses_only_micro_and_skills(&prog.body, reg, &dream_lib_snap)
        {
            continue;
        }
        let call = if prog.arity == 1 {
            ConceptExpr::Call {
                concept: prog.concept_id,
                args: vec![ConceptExpr::Var(0)],
            }
        } else {
            ConceptExpr::Call {
                concept: prog.concept_id,
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(-1)),
                ],
            }
        };
        let wrapped = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::GridPaintMask),
            args: vec![
                ConceptExpr::Var(0),
                call.clone(),
                ConceptExpr::Const(ConceptValue::Int(-1)),
            ],
        };
        let mut seeded = 0usize;
        for g_batch in rich_tasks.iter().take(12) {
            if seeded >= 3 {
                break;
            }
            let mut next_g = Vec::with_capacity(g_batch.len());
            let mut ok = true;
            for g in g_batch {
                if let Some(ng) = eval_micro_on_grid_pair(&call, g, reg, &dream_lib_snap)
                    .or_else(|| eval_micro_on_grid_pair(&wrapped, g, reg, &dream_lib_snap))
                {
                    next_g.push(ng);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && next_g != *g_batch {
                let eff512 = encode_residual_512d(g_batch, &next_g);
                mem.update_operator_prototype(prog.concept_id, &eff512, 0.35);
                mem.record_hopfield_step(&eff512, None, prog.concept_id, 0.35, true);
                seeded += 1;
            }
        }
    }
    mem.rebuild_hopfield_csls_cohorts(10);

    report.dreams_accepted += assoc_dreams_accepted;
    report.wake_traces_imagination = mem
        .concept_programs()
        .wake_traces
        .iter()
        .filter(|tr| tr.is_imagination)
        .count();
    (proposer, report)
}

/// Seeds solved Wake MicroKernel traces and active `ConceptProgram` prototypes into
/// [`AssociativeMemory`] with dominant Wake weight (`12.0` Hopfield, `6.0` prototype) so synthetic
/// Dream exemplars never drown out real Wake skills (`R-342`, `M129k-4`).
pub(crate) fn seed_micro_wake_skills_into_memory(
    mem: &mut AssociativeMemory,
    reg: &MicroKernelRegistry,
    wake_pairs: &[(ConceptExpr, Vec<GridPair>)],
    epoch: u64,
) {
    let lib_snap = mem.concept_programs().clone();
    for (expr, pairs) in wake_pairs {
        if pairs.is_empty() {
            continue;
        }
        let inputs: Vec<Grid> = pairs.iter().map(|p| p.input.clone()).collect();
        let outputs: Vec<Grid> = pairs.iter().map(|p| p.output.clone()).collect();
        let q512 = encode_residual_512d(&inputs, &outputs);
        if let Some(head_cid) = expr_head_concept(expr) {
            mem.update_operator_prototype(head_cid, &q512, 6.0);
            mem.record_hopfield_step(&q512, None, head_cid, 12.0, false);
        }
        let mut cids = Vec::new();
        expr_collect_concepts(expr, &mut cids);
        for cid in cids {
            mem.update_operator_prototype(cid, &q512, 2.0);
        }
        if let ConceptExpr::Compose { first, second } = expr {
            if let (Some(t1), Some(h2)) = (expr_tail_concept(first), expr_head_concept(second)) {
                mem.strengthen_operator_transition(t1, h2, 6.0, epoch, false);
                let mut mids = Vec::with_capacity(inputs.len());
                let mut ok = true;
                for g in &inputs {
                    if let Some(mg) = eval_micro_on_grid_pair(first, g, reg, &lib_snap) {
                        mids.push(mg);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && mids != inputs {
                    let q2 = encode_residual_512d(&mids, &outputs);
                    mem.update_operator_prototype(h2, &q2, 6.0);
                    mem.record_hopfield_step(&q2, Some(t1), h2, 12.0, false);
                }
            }
        }
    }
    // Index every active MicroKernel skill that lacks Wake prototype coverage via Wake pairs
    // (strictly non-imagination only when `pairs` actually matched, else synthetic fallback stays M67-quarantined).
    let play_fallback = generate_synthetic_play_tasks(epoch.wrapping_add(97), 6);
    for prog in &lib_snap.programs {
        if prog.status == AbstractionStatus::Retired
            || !(prog.arity == 1 || prog.arity == 2)
            || !expr_uses_only_micro_and_skills(&prog.body, reg, &lib_snap)
        {
            continue;
        }
        let call = if prog.arity == 1 {
            ConceptExpr::Call {
                concept: prog.concept_id,
                args: vec![ConceptExpr::Var(0)],
            }
        } else {
            ConceptExpr::Call {
                concept: prog.concept_id,
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(-1)),
                ],
            }
        };
        let mut wake_hits = 0usize;
        for (_, pairs) in wake_pairs {
            if pairs.is_empty() {
                continue;
            }
            let inputs: Vec<Grid> = pairs.iter().map(|p| p.input.clone()).collect();
            let outputs: Vec<Grid> = pairs.iter().map(|p| p.output.clone()).collect();
            let mut ok = true;
            for (g, o) in inputs.iter().zip(&outputs) {
                if eval_micro_on_grid_pair(&call, g, reg, &lib_snap).as_ref() != Some(o) {
                    ok = false;
                    break;
                }
            }
            if ok {
                let eff512 = encode_residual_512d(&inputs, &outputs);
                mem.update_operator_prototype(prog.concept_id, &eff512, 6.0);
                mem.record_hopfield_step(&eff512, None, prog.concept_id, 12.0, false);
                wake_hits += 1;
            }
        }
        if wake_hits == 0 {
            let wrapped = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridPaintMask),
                args: vec![
                    ConceptExpr::Var(0),
                    call.clone(),
                    ConceptExpr::Const(ConceptValue::Int(-1)),
                ],
            };
            let mut seeded = 0usize;
            for g_batch in &play_fallback {
                if seeded >= 2 {
                    break;
                }
                let mut next_g = Vec::with_capacity(g_batch.len());
                let mut ok = true;
                for g in g_batch {
                    if let Some(ng) = eval_micro_on_grid_pair(&call, g, reg, &lib_snap)
                        .or_else(|| eval_micro_on_grid_pair(&wrapped, g, reg, &lib_snap))
                    {
                        next_g.push(ng);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && next_g != *g_batch {
                    let eff512 = encode_residual_512d(g_batch, &next_g);
                    mem.update_operator_prototype(prog.concept_id, &eff512, 0.35);
                    mem.record_hopfield_step(&eff512, None, prog.concept_id, 0.35, true);
                    seeded += 1;
                }
            }
        }
    }
    mem.rebuild_hopfield_csls_cohorts(10);
}

fn run_helmholtz_play_dream_stitch_core(
    mem: &mut AssociativeMemory,
    reg: &MicroKernelRegistry,
    seed: u64,
    n_tasks: usize,
) -> (JepaProgramProposer, HelmholtzDreamReport) {
    let play_tasks = generate_synthetic_play_tasks(seed, n_tasks);
    let mut host = MicroKernelHost::from_registry(reg);
    let macros = sample_procedural_micro_dreams(reg, seed, 180);

    let mut seen_behavior: BTreeSet<String> = BTreeSet::new();
    let mut dream_traces_r1: Vec<ProgramTrace> = Vec::new();
    let mut dream_examples: Vec<(Vec<f32>, Vec<ConceptId>)> = Vec::new();
    let mut degen_rejected = 0usize;

    // Round 1: evaluate procedurally sampled dreams on distinct synthetic play task slices.
    for (mi, expr) in macros.iter().enumerate() {
        if dream_traces_r1.len() >= 80 {
            break;
        }
        let inputs = &play_tasks[mi % play_tasks.len()];
        let mut pairs = Vec::with_capacity(inputs.len());
        let mut io_samples = Vec::with_capacity(inputs.len());
        let mut ok = true;
        let mut any_diff = false;
        let mut out_grids = Vec::with_capacity(inputs.len());
        for g in inputs {
            let Some(og) = eval_micro_on_grid_pair(expr, g, reg, mem.concept_programs()) else {
                ok = false;
                break;
            };
            let df = grids_diff_fraction(g, &og);
            if (0.02..=0.90).contains(&df) {
                any_diff = true;
            }
            let ih = host.insert_grid(GridState::from_input(g));
            let oh = host.insert_grid(GridState::from_input(&og));
            io_samples.push((vec![ih], oh));
            pairs.push(GridPair {
                input: g.clone(),
                output: og.clone(),
            });
            out_grids.push(og);
        }
        if !ok || !any_diff {
            degen_rejected += 1;
            continue;
        }
        let bkey = grids_semantic_key(&out_grids);
        if !seen_behavior.insert(bkey) {
            continue;
        }
        let mut cids = Vec::new();
        let canon = canonicalize_visual_trace_expr(expr, reg);
        expr_collect_concepts(&canon, &mut cids);
        dream_examples.push((task_pure_delta_128d(&pairs), cids));
        dream_traces_r1.push(ProgramTrace {
            task_id: 50_000 + mi as u64,
            expr: canon,
            io_samples,
            epoch: 0,
            is_imagination: true,
        });
    }

    let stitch_cfg = StitchConfig {
        min_task_support: 2,
        max_arity: 2,
        min_mdl_gain: 0.50,
        max_inventions_per_cycle: 10,
        max_search_expansions: 4096,
        min_body_cost: 2,
        eval_budget: EvalBudget::default(),
    };
    let s1 = mem.consolidate_dream_program_traces(&mut dream_traces_r1, &stitch_cfg, Some(&mut host), 0);
    degen_rejected += s1.rejected_degenerate;

    // Round 2: compose pairs of newly discovered L1 GRID->GRID skills (wrapping mask skills
    // with GridPaintMask so every composed pair is a valid Grid->Grid transformer!) across
    // 2 distinct play task slices so cross-task support >= 2 unlocks genuine L2 skills (`M67` quarantined).
    let probe_grid = &play_tasks[0][0];
    let mut l1_grid_exprs: Vec<ConceptExpr> = Vec::new();
    let mut seen_l1_wrap: HashSet<String> = HashSet::new();
    for p in &mem.concept_programs().programs {
        if p.status == AbstractionStatus::Retired
            || !(p.arity == 1 || p.arity == 2)
            || !expr_uses_only_micro_and_skills(&p.body, reg, mem.concept_programs())
        {
            continue;
        }
        let call = if p.arity == 1 {
            ConceptExpr::Call {
                concept: p.concept_id,
                args: vec![ConceptExpr::Var(0)],
            }
        } else {
            ConceptExpr::Call {
                concept: p.concept_id,
                args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(-1))],
            }
        };
        let cand_grid = if eval_micro_on_grid_pair(&call, probe_grid, reg, mem.concept_programs())
            .is_some()
        {
            call
        } else {
            // Wrap mask-returning L1 skill in GridPaintMask so it composes as Grid->Grid!
            let wrapped = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridPaintMask),
                args: vec![
                    ConceptExpr::Var(0),
                    call,
                    ConceptExpr::Const(ConceptValue::Int(5)),
                ],
            };
            if eval_micro_on_grid_pair(&wrapped, probe_grid, reg, mem.concept_programs()).is_some()
            {
                wrapped
            } else {
                continue;
            }
        };
        let sig = cand_grid.canonical_signature(0);
        if seen_l1_wrap.insert(sig) {
            l1_grid_exprs.push(cand_grid);
            if l1_grid_exprs.len() >= 8 {
                break;
            }
        }
    }
    let mut dream_traces_r2: Vec<ProgramTrace> = Vec::new();
    let mut pair_idx = 0usize;
    let mut admitted_pairs = 0usize;
    for i in 0..l1_grid_exprs.len() {
        for j in 0..l1_grid_exprs.len() {
            if i == j {
                continue;
            }
            let expr = ConceptExpr::Compose {
                first: Box::new(l1_grid_exprs[i].clone()),
                second: Box::new(l1_grid_exprs[j].clone()),
            };
            let mut motif_traces: Vec<ProgramTrace> = Vec::new();
            let mut motif_examples: Vec<(Vec<f32>, Vec<ConceptId>)> = Vec::new();
            for rep_i in 0..4usize {
                let inputs = &play_tasks[(macros.len() + pair_idx + rep_i * 5) % play_tasks.len()];
                let mut pairs = Vec::with_capacity(inputs.len());
                let mut io_samples = Vec::with_capacity(inputs.len());
                let mut out_grids = Vec::with_capacity(inputs.len());
                let mut ok = true;
                let mut any_diff = false;
                for g in inputs {
                    let Some(og) = eval_micro_on_grid_pair(&expr, g, reg, mem.concept_programs())
                    else {
                        ok = false;
                        break;
                    };
                    let df = grids_diff_fraction(g, &og);
                    if (0.02..=0.90).contains(&df) {
                        any_diff = true;
                    }
                    let ih = host.insert_grid(GridState::from_input(g));
                    let oh = host.insert_grid(GridState::from_input(&og));
                    io_samples.push((vec![ih], oh));
                    pairs.push(GridPair {
                        input: g.clone(),
                        output: og.clone(),
                    });
                    out_grids.push(og);
                }
                if !ok || !any_diff {
                    continue;
                }
                let bkey = grids_semantic_key(&out_grids);
                if !seen_behavior.insert(bkey) {
                    continue;
                }
                let mut cids = Vec::new();
                expr_collect_concepts(&expr, &mut cids);
                motif_examples.push((task_pure_delta_128d(&pairs), cids));
                motif_traces.push(ProgramTrace {
                    task_id: 60_000 + (pair_idx * 8 + rep_i) as u64,
                    expr: expr.clone(),
                    io_samples,
                    epoch: 0,
                    is_imagination: true,
                });
            }
            pair_idx += 1;
            if motif_traces.len() >= 3 {
                dream_examples.extend(motif_examples);
                dream_traces_r2.extend(motif_traces);
                admitted_pairs += 1;
                if admitted_pairs >= 16 {
                    break;
                }
            }
        }
        if admitted_pairs >= 16 {
            break;
        }
    }
    let stitch_cfg_r2 = StitchConfig {
        min_task_support: 2,
        max_arity: 2,
        min_mdl_gain: 0.40,
        max_inventions_per_cycle: 8,
        max_search_expansions: 4096,
        min_body_cost: 2,
        eval_budget: EvalBudget::default(),
    };
    let s2 = if dream_traces_r2.is_empty() {
        Default::default()
    } else {
        mem.consolidate_dream_program_traces(
            &mut dream_traces_r2,
            &stitch_cfg_r2,
            Some(&mut host),
            1,
        )
    };
    degen_rejected += s2.rejected_degenerate;

    let mut proposer = JepaProgramProposer::new(128, 48, seed);
    if !dream_examples.is_empty() {
        let dummy_val = Vec::new();
        proposer.train_on_wake_examples_regularized(&dream_examples, &dummy_val, 14, 0.05, 8e-3, 0.08);
        proposer.fit_knn_ood_and_calibrate(&dream_examples, &dummy_val);
    }

    let wake_traces_imagination = mem
        .concept_programs()
        .wake_traces
        .iter()
        .filter(|tr| tr.is_imagination)
        .count();

    let report = HelmholtzDreamReport {
        synthetic_tasks: play_tasks.len(),
        dreams_accepted: dream_examples.len(),
        dream_skills_l1: s1.admitted_concepts.len(),
        dream_skills_l2: s2.admitted_concepts.len(),
        dream_degenerate_rejected: degen_rejected,
        proposer_trained: proposer.trained,
        wake_traces_imagination,
    };
    (proposer, report)
}

// ---------------------------------------------------------------------------
// 8. Unit Tests (`M129h-1`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object_graph::{ObjectGraphRegistry, OgOp};
    use neuroaxis_core::DEFAULT_CONCEPT_DIM;

    fn g_from(rows: &[&str]) -> Grid {
        let parsed: Vec<Vec<u8>> = rows
            .iter()
            .map(|r| {
                r.bytes()
                    .map(|b| match b {
                        b'.' => 0,
                        b'0'..=b'9' => b - b'0',
                        _ => 0,
                    })
                    .collect()
            })
            .collect();
        Grid::from_rows(&parsed).expect("valid test grid")
    }

    #[test]
    fn m129h_1_micro_kernel_ops_express_cellular_holes_rays_and_compose() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::en();
        let reg = MicroKernelRegistry::seed_into(&mut mem, &lang);
        let g = g_from(&[
            ".....",
            ".333.",
            ".3.3.",
            ".333.",
            ".....",
        ]);
        // Enclosed hole fill via border flood -> !flood(border, nz, 4) & !nz -> paint 5.
        let nz = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskNonZero),
            args: vec![ConceptExpr::Var(0)],
        };
        let b_row = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskCoordMod),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Const(ConceptValue::Int(4)),
                ConceptExpr::Const(ConceptValue::Int(8)),
                ConceptExpr::Const(ConceptValue::Int(0)),
            ],
        };
        let b_col = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskCoordMod),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Const(ConceptValue::Int(5)),
                ConceptExpr::Const(ConceptValue::Int(8)),
                ConceptExpr::Const(ConceptValue::Int(0)),
            ],
        };
        let border = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskOr),
            args: vec![b_row, b_col],
        };
        let outside = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskFloodFrom),
            args: vec![border, nz.clone(), ConceptExpr::Const(ConceptValue::Int(4))],
        };
        let hole = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::MaskAnd),
            args: vec![
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskNot),
                    args: vec![outside],
                },
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskNot),
                    args: vec![nz],
                },
            ],
        };
        let fill_hole = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::GridPaintMask),
            args: vec![
                ConceptExpr::Var(0),
                hole,
                ConceptExpr::Const(ConceptValue::Int(5)),
            ],
        };
        let out = eval_micro_on_grid_pair(&fill_hole, &g, &reg, mem.concept_programs())
            .expect("eval fill_hole");
        assert_eq!(out.cells[2 * 5 + 2], 5);
        assert_eq!(out.cells[0], 0);
        assert_eq!(out.cells[5 + 1], 3);
    }

    #[test]
    fn m129h_1_helmholtz_play_discovers_reusable_l1_l2_skills_with_m67_quarantine() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::en();
        let reg = MicroKernelRegistry::seed_into(&mut mem, &lang);
        let (proposer, rep) = run_helmholtz_play_dream_phase(&mut mem, &reg, 127, 24);
        assert_eq!(rep.wake_traces_imagination, 0, "M67 quarantine violated");
        assert!(mem.concept_programs().wake_traces.is_empty());
        assert!(rep.dreams_accepted >= 10, "expected diverse dreams: {rep:?}");
        assert!(
            rep.dream_skills_l1 >= 4,
            "expected >=4 L1 dream skills, got {rep:?}"
        );
        assert!(proposer.trained);
    }

    #[test]
    fn m129h_1_hybrid_host_shares_grids_between_ogop_and_micro_kernel() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::en();
        let og_reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let micro_reg = MicroKernelRegistry::seed_into(&mut mem, &lang);
        let mut host = HybridVisualHost::new(ObjectGraphHost::from_registry(&og_reg), Some(&micro_reg));
        let g = g_from(&[
            "..2..",
            "..2..",
            "22222",
            "..2..",
            "..2..",
        ]);
        let gh = host.insert_grid(GridState::from_input(&g));
        // Compose OgOp GridFlipH with MicroKernel MaskNonZero -> GridPaintMask.
        let expr = ConceptExpr::Compose {
            first: Box::new(ConceptExpr::Call {
                concept: og_reg.cid(OgOp::GridFlipH),
                args: vec![ConceptExpr::Var(0)],
            }),
            second: Box::new(ConceptExpr::Call {
                concept: micro_reg.cid(VisualMicroOp::GridPaintMask),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Call {
                        concept: micro_reg.cid(VisualMicroOp::MaskNonZero),
                        args: vec![ConceptExpr::Var(0)],
                    },
                    ConceptExpr::Const(ConceptValue::Int(7)),
                ],
            }),
        };
        let val = evaluate_expr(
            &expr,
            &[gh],
            mem.concept_programs(),
            &mut host,
            EvalBudget::default(),
        )
        .expect("hybrid eval succeeds");
        let out = host.get_grid(&val).expect("grid output");
        assert_eq!(out.current.cells[2 * 5 + 2], 7);
        assert_eq!(out.current.cells[0], 0);
    }

    #[test]
    fn m129i_21_atoms_bg_invariant_per_comp_slide_swatch_count_and_opening() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::en();
        let reg = MicroKernelRegistry::seed_into(&mut mem, &lang);
        let mut host = MicroKernelHost::from_registry(&reg);

        // 1. Non-zero background (bg=8): MaskNonZero excludes bg=8, GridPaintMask(-6) erases to 8.
        let g_nzbg = g_from(&[
            "8888",
            "8228",
            "8228",
            "8888",
        ]);
        let gh = host.insert_grid(GridState {
            current: g_nzbg.clone(),
            original: g_nzbg.clone(),
            bg: 8,
        });
        let m_val = evaluate_expr(
            &ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskNonZero),
                args: vec![ConceptExpr::Var(0)],
            },
            std::slice::from_ref(&gh),
            mem.concept_programs(),
            &mut host,
            EvalBudget::default(),
        )
        .expect("MaskNonZero bg=8");
        assert_eq!(host.get_mask(&m_val).expect("mask").count_true(), 4);
        let erased_val = evaluate_expr(
            &ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridPaintMask),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskNonZero),
                        args: vec![ConceptExpr::Var(0)],
                    },
                    ConceptExpr::Const(ConceptValue::Int(-6)),
                ],
            },
            std::slice::from_ref(&gh),
            mem.concept_programs(),
            &mut host,
            EvalBudget::default(),
        )
        .expect("GridPaintMask erase to bg=8");
        assert!(host.get_grid(&erased_val).expect("erased").current.cells.iter().all(|&c| c == 8));

        // 2. Swatch (2, 8) and fixed-span count bar (2, 14) preserve non-zero bg=8.
        let sw = eval_grid_resample(&g_nzbg, 8, 2, 8).expect("swatch");
        assert_eq!((sw.height, sw.width, sw.cells), (1, 1, vec![2]));
        let bar = eval_grid_resample(&g_nzbg, 8, 2, 14).expect("fixed 1x4 bar");
        assert_eq!((bar.height, bar.width, bar.cells), (1, 4, vec![2, 8, 8, 8]));

        // 3. Per-component masked rigid slide (13..=16) moves ONLY masked cells downward.
        let g_sl = g_from(&[
            "203",
            "000",
            "000",
        ]);
        let m_left = GridMask::from_bits(
            3,
            3,
            vec![true, false, false, false, false, false, false, false, false],
        )
        .expect("mask");
        let slid = eval_grid_slide_mask(&g_sl, &m_left, 0, 14).expect("slide down");
        assert_eq!(slid.cells[0], 0);
        assert_eq!(slid.cells[2 * 3], 2);
        assert_eq!(slid.cells[2], 3, "unmasked object must remain stationary");

        // 4. Morphological 2x2 opening (rank_key=23) separates 2x2 block from 1px speckle.
        let g_op = g_from(&[
            "2200",
            "2204",
            "0000",
            "0000",
        ]);
        let open_m = eval_component_select_mask(&g_op, 0, 0, 23).expect("opening");
        assert_eq!(open_m.count_true(), 4);
        assert!(!open_m.get(1, 3));
    }

    #[test]
    fn m129j_3_four_new_micro_atoms_cbor_and_thought_ir() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::en();
        let reg = MicroKernelRegistry::seed_into(&mut mem, &lang);
        let mut host = MicroKernelHost::from_registry(&reg);
        assert_eq!(VisualMicroOp::ALL.len(), 25);

        // 1. MaskRayCast stops before obstacle.
        let seed = GridMask::from_bits(
            1,
            5,
            vec![true, false, false, false, false],
        )
        .expect("seed");
        let obs = GridMask::from_bits(
            1,
            5,
            vec![false, false, false, true, false],
        )
        .expect("obs");
        let ray = eval_mask_ray_cast(&seed, &obs, 3).expect("ray right");
        assert_eq!(ray.bits, vec![false, true, true, false, false]);

        // 2. MaskSymmetryAxis completes missing V-mirror cell.
        let asym = GridMask::from_bits(
            2,
            4,
            vec![
                true, false, false, false,
                false, true, true, false,
            ],
        )
        .expect("asym");
        let comp = eval_mask_symmetry_axis(&asym, 2).expect("sym V");
        assert!(comp.get(0, 3));
        assert!(!comp.get(0, 0));
        assert_eq!(comp.count_true(), 1);
        let auto_comp = eval_mask_symmetry_axis(&asym, 0).expect("sym auto");
        assert!(auto_comp.get(0, 3));

        // 3. GridPeriodicTile completes missing periodic cell in-place & tiles.
        let pgrid = g_from(&[
            "1212",
            "0434",
            "1212",
            "3434",
        ]);
        let completed = eval_grid_periodic_tile(&pgrid, 0, 0).expect("periodic complete");
        assert_eq!(completed.cells[4], 3);
        let tiled = eval_grid_periodic_tile(&pgrid, 0, 1).expect("periodic tile");
        assert_eq!(tiled.cells[0], 1);
        assert_eq!(tiled.cells[1], 2);
        assert_eq!(tiled.cells[2], 1);

        // 4. MaskSpatialRelation selects component above mask_b.
        let ma = GridMask::from_bits(
            5,
            3,
            vec![
                false, true, false,
                false, false, false,
                false, false, false,
                false, false, false,
                false, true, false,
            ],
        )
        .expect("ma");
        let mb = GridMask::from_bits(
            5,
            3,
            vec![
                false, false, false,
                false, false, false,
                false, true, false,
                false, false, false,
                false, false, false,
            ],
        )
        .expect("mb");
        let above = eval_mask_spatial_relation(&ma, &mb, 0).expect("above");
        assert!(above.get(0, 1));
        assert!(!above.get(4, 1));
        let below = eval_mask_spatial_relation(&ma, &mb, 1).expect("below");
        assert!(below.get(4, 1));
        assert!(!below.get(0, 1));

        // 5. Host eval, CBOR round-trip & unfolded ThoughtIR rendering (0 raw #id leaks).
        let gh = host.insert_grid(GridState {
            current: pgrid.clone(),
            original: pgrid,
            bg: 0,
        });
        let p_expr = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::GridPeriodicTile),
            args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(0))],
        };
        let p_out = evaluate_expr(
            &p_expr,
            std::slice::from_ref(&gh),
            mem.concept_programs(),
            &mut host,
            EvalBudget::default(),
        )
        .expect("eval GridPeriodicTile");
        assert_eq!(host.get_grid(&p_out).expect("grid").current.cells[4], 3);

        let tmp_dir = std::env::temp_dir().join(format!(
            "neuroaxis_m129j_cbor_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let cbor_path = tmp_dir.join("mem.cbor");
        mem.save_cbor(&cbor_path).expect("save_cbor");
        let reloaded = AssociativeMemory::load_cbor(&cbor_path).expect("load_cbor");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let reg2 = MicroKernelRegistry::from_existing(&reloaded, &lang).expect("from_existing");
        assert_eq!(reg2.cid(VisualMicroOp::MaskRayCast), reg.cid(VisualMicroOp::MaskRayCast));
        assert_eq!(reg2.cid(VisualMicroOp::MaskSymmetryAxis), reg.cid(VisualMicroOp::MaskSymmetryAxis));
        assert_eq!(reg2.cid(VisualMicroOp::GridPeriodicTile), reg.cid(VisualMicroOp::GridPeriodicTile));
        assert_eq!(reg2.cid(VisualMicroOp::MaskSpatialRelation), reg.cid(VisualMicroOp::MaskSpatialRelation));

        for op in [
            VisualMicroOp::MaskRayCast,
            VisualMicroOp::MaskSymmetryAxis,
            VisualMicroOp::GridPeriodicTile,
            VisualMicroOp::MaskSpatialRelation,
        ] {
            let lbl = op.label();
            assert!(!lbl.contains('#'), "label leaked raw id: {lbl}");
            assert!(!lbl.is_empty());
        }
    }

    #[test]
    fn m129j_2_and_4_multistep_witness_factoring_and_dreams_m67_zero() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::en();
        let reg = MicroKernelRegistry::seed_into(&mut mem, &lang);
        let lib = mem.concept_programs().clone();

        // Multi-step deterministic synthesis: fill periodic missing cell, then recolor rarest.
        let inp = g_from(&[
            "1212",
            "0434",
            "1212",
            "3434",
        ]);
        let out = g_from(&[
            "1212",
            "3434",
            "1212",
            "3434",
        ]);
        let pair = vec![GridPair {
            input: inp,
            output: out,
        }];
        let (res1, _) = synthesize_micro_kernel_with_intermediates(&pair, &reg, &lib, None, 120, true);
        let (res2, _) = synthesize_micro_kernel_with_intermediates(&pair, &reg, &lib, None, 120, true);
        assert!(res1.train_exact, "expected exact periodic completion");
        assert_eq!(
            res1.expr.as_ref().map(|e| e.canonical_signature(0)),
            res2.expr.as_ref().map(|e| e.canonical_signature(0)),
            "synthesis must be bit-for-bit deterministic"
        );

        // Helmholtz Dream/Play discovers skills with strict M67 quarantine (0 wake imagination traces).
        let (_dp, drep) = run_helmholtz_play_dream_phase(&mut mem, &reg, 127, 24);
        assert_eq!(drep.wake_traces_imagination, 0, "M67 quarantine violated");
        assert!(drep.dreams_accepted > 0, "expected accepted procedural dreams");
        assert!(
            mem.concept_programs()
                .wake_traces
                .iter()
                .all(|t| !t.is_imagination),
            "wake_traces must never contain imagination"
        );
    }

    #[test]
    fn m129k_3_associative_search_cuts_3step_nodes_and_zero_skill_crowding() {
        use neuroaxis_core::ConceptProgram;

        fn build_scene(n_irrelevant: usize) -> (AssociativeMemory, MicroKernelRegistry, Vec<GridPair>, ConceptId) {
            let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
            let lang = LanguageTag::en();
            let reg = MicroKernelRegistry::seed_into(&mut mem, &lang);

            // 3-step synthetic visual composition: shift right (0, 1) -> paint enclosed hole (2) -> shift down (1, 0).
            let inp = g_from(&[
                ".111...",
                ".1.1...",
                ".111...",
                ".......",
                ".......",
                ".......",
            ]);
            let mid1 = g_from(&[
                "..111..",
                "..1.1..",
                "..111..",
                ".......",
                ".......",
                ".......",
            ]);
            let mid2 = g_from(&[
                "..111..",
                "..121..",
                "..111..",
                ".......",
                ".......",
                ".......",
            ]);
            let out = g_from(&[
                ".......",
                "..111..",
                "..121..",
                "..111..",
                ".......",
                ".......",
            ]);
            let pair = vec![GridPair {
                input: inp.clone(),
                output: out.clone(),
            }];

            // Construct a genuine 2-step Stitch-style skill (shift_r -> fill_enclosed_hole -> mid2).
            let shift_r = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridShift),
                args: vec![
                    ConceptExpr::Var(0),
                    ConceptExpr::Const(ConceptValue::Int(0)),
                    ConceptExpr::Const(ConceptValue::Int(1)),
                ],
            };
            let nz = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskNonZero),
                args: vec![ConceptExpr::Var(0)],
            };
            let border = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskOr),
                args: vec![
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskCoordMod),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(4)),
                            ConceptExpr::Const(ConceptValue::Int(8)),
                            ConceptExpr::Const(ConceptValue::Int(0)),
                        ],
                    },
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskCoordMod),
                        args: vec![
                            ConceptExpr::Var(0),
                            ConceptExpr::Const(ConceptValue::Int(5)),
                            ConceptExpr::Const(ConceptValue::Int(8)),
                            ConceptExpr::Const(ConceptValue::Int(0)),
                        ],
                    },
                ],
            };
            let hole = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskAnd),
                args: vec![
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskNot),
                        args: vec![ConceptExpr::Call {
                            concept: reg.cid(VisualMicroOp::MaskFloodFrom),
                            args: vec![border, nz.clone(), ConceptExpr::Const(ConceptValue::Int(4))],
                        }],
                    },
                    ConceptExpr::Call {
                        concept: reg.cid(VisualMicroOp::MaskNot),
                        args: vec![nz],
                    },
                ],
            };
            let fill_hole = ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::GridPaintMask),
                args: vec![
                    ConceptExpr::Var(0),
                    hole,
                    ConceptExpr::Const(ConceptValue::Int(2)),
                ],
            };
            let target_body = ConceptExpr::Compose {
                first: Box::new(shift_r),
                second: Box::new(fill_hole),
            };
            let mid2_check = eval_micro_on_grid_pair(&target_body, &inp, &reg, mem.concept_programs())
                .expect("eval target_body");
            assert_eq!(mid2_check, mid2, "target skill must execute shift_r -> fill_hole");

            // Add orthogonal irrelevant dummy skills BEFORE target_skill so unguided search
            // encounters real skill crowding (`R-336`) unless associative Top-K retrieval gates it.
            for i in 0..n_irrelevant {
                let cid = mem
                    .insert_concept(
                        SemanticCategory::Action,
                        PartOfSpeech::Verb,
                        None,
                        vec![0.0f32; DEFAULT_CONCEPT_DIM],
                        None,
                        1,
                    )
                    .expect("insert dummy skill");
                let mut orth = vec![0.0f32; DEFAULT_CONCEPT_DIM];
                orth[(i * 7) % 120] = -1.0;
                orth[200 + (i % 50)] = 1.0;
                mem.set_operator_prototype(cid, &orth);
                let body = ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::GridShift),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(((i % 3) as i64) - 1)),
                        ConceptExpr::Const(ConceptValue::Int((((i / 3) % 3) as i64) - 1)),
                    ],
                };
                mem.concept_programs_mut().programs.push(ConceptProgram {
                    concept_id: cid,
                    name_hint: String::new(),
                    arity: 1,
                    param_types: vec![],
                    return_type: neuroaxis_core::ConceptType::Any,
                    preconditions: vec![],
                    body,
                    abstraction_level: 1,
                    status: AbstractionStatus::default(),
                    mdl_gain: 1.0,
                    support: 5,
                    stats: Default::default(),
                    effect_delta_vec: vec![],
                    dependencies: vec![],
                    created_epoch: 1,
                    success_snapshots: vec![],
                    counterexamples: vec![],
                    procedural_skill: None,
                    relational_motif: None,
                });
            }

            let target_skill = mem
                .insert_concept(
                    SemanticCategory::Action,
                    PartOfSpeech::Verb,
                    None,
                    vec![0.0f32; DEFAULT_CONCEPT_DIM],
                    None,
                    1,
                )
                .expect("insert target skill");
            mem.concept_programs_mut().programs.push(ConceptProgram {
                concept_id: target_skill,
                name_hint: String::new(),
                arity: 1,
                param_types: vec![],
                return_type: neuroaxis_core::ConceptType::Any,
                preconditions: vec![],
                body: target_body,
                abstraction_level: 2,
                status: AbstractionStatus::default(),
                mdl_gain: 4.0,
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
            let _ = mid1;
            let q_root =
                encode_residual_512d(std::slice::from_ref(&inp), std::slice::from_ref(&out));
            let q_eff =
                encode_residual_512d(std::slice::from_ref(&inp), std::slice::from_ref(&mid2));
            let q_step2 = encode_residual_512d(&[mid2], &[out]);
            mem.set_operator_prototype(target_skill, &q_eff);
            mem.record_hopfield_step(&q_root, None, target_skill, 4.0, false);
            mem.strengthen_operator_transition(
                target_skill,
                reg.cid(VisualMicroOp::GridShift),
                4.0,
                1,
                false,
            );
            mem.record_hopfield_step(
                &q_step2,
                Some(target_skill),
                reg.cid(VisualMicroOp::GridShift),
                4.0,
                false,
            );
            mem.rebuild_hopfield_csls_cohorts(8);
            (mem, reg, pair, target_skill)
        }

        let (mem_clean, reg_clean, pair_clean, _) = build_scene(0);
        let (mem_crowd, reg_crowd, pair_crowd, target_skill) = build_scene(50);

        let lib_clean = mem_clean.concept_programs().clone();
        let lib_crowd = mem_crowd.concept_programs().clone();
        let active_skills: HashSet<ConceptId> =
            lib_crowd.programs.iter().map(|p| p.concept_id).collect();
        let q_root = encode_residual_512d(&[pair_crowd[0].input.clone()], &[pair_crowd[0].output.clone()]);
        let ret = retrieve_associative_operators(
            &mem_crowd,
            &q_root,
            None,
            Some(&active_skills),
            AssociativeSearchConfig::full(),
        );
        assert!(
            ret.top_skills.iter().any(|&(c, _)| c == target_skill),
            "target_skill must be retrieved despite 50 irrelevant skills"
        );
        assert!(
            ret.top_skills.len() <= 6,
            "Top-K gate must cap skills at <= 6, got {}",
            ret.top_skills.len()
        );

        let unguided = synthesize_micro_kernel_expr_assoc(
            &pair_crowd, &reg_crowd, &lib_crowd, None, None, None, 250, true,
        );
        let guided_clean = synthesize_micro_kernel_expr_assoc(
            &pair_clean,
            &reg_clean,
            &lib_clean,
            None,
            Some((&mem_clean, AssociativeSearchConfig::full())),
            None,
            250,
            true,
        );
        let guided_crowd = synthesize_micro_kernel_expr_assoc(
            &pair_crowd,
            &reg_crowd,
            &lib_crowd,
            None,
            Some((&mem_crowd, AssociativeSearchConfig::full())),
            None,
            250,
            true,
        );
        assert!(
            guided_crowd.train_exact,
            "guided associative search must solve 3-step composition with 50 irrelevant skills (acc={}, nodes={})",
            guided_crowd.best_acc,
            guided_crowd.nodes_used
        );
        assert!(
            guided_crowd.nodes_used * 100 <= unguided.nodes_used * 35,
            "expected >= 65% node reduction on 3-step composition (guided={} vs unguided={})",
            guided_crowd.nodes_used,
            unguided.nodes_used
        );
        assert!(
            guided_crowd.nodes_used <= guided_clean.nodes_used,
            "zero skill-crowding regression violated (50 irrelevant={} vs 0 irrelevant={})",
            guided_crowd.nodes_used,
            guided_clean.nodes_used
        );
    }

    #[test]
    fn m141_3_analogical_episode_and_subgoal_slide_solves_multistep_inside_250_nodes() {
        let lang = LanguageTag::new("en");
        let mut mem = AssociativeMemory::new(neuroaxis_core::DEFAULT_CONCEPT_DIM);
        let reg = MicroKernelRegistry::seed_into(&mut mem, &lang);
        let lib = mem.concept_programs().clone();

        // 2-step transformation: erase tiny 1px noise (`MaskComponentSelect` area==1 -> paint 0)
        // then slide remaining foreground right (`GridSlideMask` dir=3).
        let mk_grid = |rows: &[&str]| -> Grid {
            let h = rows.len();
            let w = rows[0].len();
            let mut cells = Vec::with_capacity(h * w);
            for r in rows {
                for ch in r.chars() {
                    cells.push(if ch == '.' { 0 } else { (ch as u8).saturating_sub(b'0') });
                }
            }
            Grid { height: h, width: w, cells }
        };
        let step1 = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::GridPaintMask),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskComponentSelect),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(0)),
                        ConceptExpr::Const(ConceptValue::Int(1)),
                    ],
                },
                ConceptExpr::Const(ConceptValue::Int(0)),
            ],
        };
        let step2 = ConceptExpr::Call {
            concept: reg.cid(VisualMicroOp::GridSlideMask),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Call {
                    concept: reg.cid(VisualMicroOp::MaskNonZero),
                    args: vec![ConceptExpr::Var(0)],
                },
                ConceptExpr::Const(ConceptValue::Int(3)),
            ],
        };
        let wake_prog = ConceptExpr::Compose {
            first: Box::new(step1),
            second: Box::new(step2),
        };
        let wake_in = mk_grid(&[
            ".......",
            ".11..2.",
            ".11....",
            ".......",
        ]);
        let wake_out = eval_micro_on_grid_pair(&wake_prog, &wake_in, &reg, &lib).expect("wake eval");
        let q_wake = encode_residual_512d(std::slice::from_ref(&wake_in), std::slice::from_ref(&wake_out));
        mem.record_hopfield_episode(&q_wake, wake_prog.clone(), 12.0, false);
        mem.record_hopfield_step(&q_wake, None, reg.cid(VisualMicroOp::GridSlideMask), 12.0, false);
        mem.rebuild_hopfield_csls_cohorts(4);

        // Novel eval task with different palette (colors 4 & 7) and shifted layout.
        let eval_in = mk_grid(&[
            "........",
            "..44....",
            "..44..7.",
            "........",
        ]);
        let eval_out = eval_micro_on_grid_pair(&wake_prog, &eval_in, &reg, &lib).expect("eval eval");
        let eval_pair = vec![GridPair {
            input: eval_in,
            output: eval_out,
        }];

        let guided = synthesize_micro_kernel_expr_assoc(
            &eval_pair,
            &reg,
            &lib,
            None,
            Some((&mem, AssociativeSearchConfig::full())),
            None,
            120,
            true,
        );
        assert!(
            guided.train_exact && guided.nodes_used <= 16,
            "Hopfield episode bridge must solve analogical 2-step task in <= 16 nodes (exact={}, nodes={})",
            guided.train_exact,
            guided.nodes_used
        );
    }
}
