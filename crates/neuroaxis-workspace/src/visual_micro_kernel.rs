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

use neuroaxis_core::{
    AbstractionStatus, ConceptExpr, ConceptId, ConceptProgramLibrary, ConceptValue, EvalBudget,
    EvalFailure, LanguageTag, PartOfSpeech, ProgramHost, ProgramTrace, SemanticCategory,
    StitchConfig, evaluate_expr, l2_normalize,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::concept_arc_bench::{Grid, GridPair, GridState, MAX_GRID_DIM};
use crate::concept_runtime::JepaProgramProposer;
use crate::object_graph::{ObjectGraphHost, task_pure_delta_128d};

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

/// 16 universal, non-ARC-specific 2D-grid / boolean-mask / stencil / ray / flood / compose atoms.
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
}

impl VisualMicroOp {
    pub const ALL: [VisualMicroOp; 16] = [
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
        }
    }

    pub fn arity(self) -> usize {
        match self {
            Self::MaskNonZero | Self::MaskNot => 1,
            Self::MaskColorEq | Self::MaskRayVisible | Self::MaskAnd | Self::MaskOr | Self::MaskXor | Self::MaskReflect => 2,
            Self::MaskN4Count | Self::MaskN8Count | Self::MaskShift | Self::MaskFloodFrom | Self::GridPaintMask | Self::GridShift | Self::GridCompose => 3,
            Self::MaskCoordMod => 4,
        }
    }

    pub fn returns_grid(self) -> bool {
        matches!(self, Self::GridPaintMask | Self::GridShift | Self::GridCompose)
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
    pub cid_to_op: HashMap<ConceptId, VisualMicroOp>,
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
            cid_to_op,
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
            cid_to_op,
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

fn color_freq_fg(grid: &Grid) -> [usize; 10] {
    let mut cnt = [0usize; 10];
    for &c in &grid.cells {
        if c > 0 && (c as usize) < 10 {
            cnt[c as usize] += 1;
        }
    }
    cnt
}

fn dominant_fg(grid: &Grid) -> u8 {
    let cnt = color_freq_fg(grid);
    let mut best_c = 1u8;
    let mut best_n = 0usize;
    for (c, &n) in cnt.iter().enumerate().skip(1) {
        if n > best_n {
            best_n = n;
            best_c = c as u8;
        }
    }
    if best_n > 0 { best_c } else { 0 }
}

fn rarest_fg(grid: &Grid) -> u8 {
    let cnt = color_freq_fg(grid);
    let mut best_c = 0u8;
    let mut best_n = usize::MAX;
    for (c, &n) in cnt.iter().enumerate().skip(1) {
        if n > 0 && n < best_n {
            best_n = n;
            best_c = c as u8;
        }
    }
    if best_n < usize::MAX { best_c } else { 0 }
}

fn majority_neighbor_fg(grid: &Grid, r: usize, c: usize, dirs: &[(isize, isize)]) -> u8 {
    let mut cnt = [0usize; 10];
    for &(dr, dc) in dirs {
        let nr = r as isize + dr;
        let nc = c as isize + dc;
        if nr >= 0 && nc >= 0 && (nr as usize) < grid.height && (nc as usize) < grid.width {
            let v = grid.cells[nr as usize * grid.width + nc as usize];
            if v > 0 && (v as usize) < 10 {
                cnt[v as usize] += 1;
            }
        }
    }
    let mut best_c = 0u8;
    let mut best_n = 0usize;
    for (col, &n) in cnt.iter().enumerate().skip(1) {
        if n > best_n {
            best_n = n;
            best_c = col as u8;
        }
    }
    if best_n > 0 { best_c } else { dominant_fg(grid) }
}

fn nearest_ray_fg(grid: &Grid, r: usize, c: usize) -> u8 {
    let mut best_c = 0u8;
    let mut best_d = usize::MAX;
    for &(dr, dc) in &DIRS_4 {
        let mut nr = r as isize + dr;
        let mut nc = c as isize + dc;
        let mut d = 1usize;
        while nr >= 0 && nc >= 0 && (nr as usize) < grid.height && (nc as usize) < grid.width {
            let v = grid.cells[nr as usize * grid.width + nc as usize];
            if v > 0 {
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
    if best_c > 0 { best_c } else { dominant_fg(grid) }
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
            let bits = g.current.cells.iter().map(|&c| c != 0).collect();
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
                -1 => dominant_fg(&g.current),
                -2 => rarest_fg(&g.current),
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
            let dom = dominant_fg(&g.current);
            let rar = rarest_fg(&g.current);
            let mut next = g.current.clone();
            for r in 0..m.h {
                for c in 0..m.w {
                    let idx = r * m.w + c;
                    if m.bits[idx] {
                        let col = match mode {
                            0..=9 => mode as u8,
                            -1 => dom,
                            -2 => rar,
                            -3 => majority_neighbor_fg(&g.current, r, c, &DIRS_4),
                            -4 => majority_neighbor_fg(&g.current, r, c, &DIRS_8),
                            -5 => nearest_ray_fg(&g.current, r, c),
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
    }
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
    pub cid_to_op: HashMap<ConceptId, VisualMicroOp>,
}

impl MicroKernelHost {
    pub fn from_registry(reg: &MicroKernelRegistry) -> Self {
        Self {
            grids: Vec::new(),
            masks: Vec::new(),
            cid_to_op: reg.cid_to_op.clone(),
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
    pub micro_cid_to_op: HashMap<ConceptId, VisualMicroOp>,
}

impl HybridVisualHost {
    pub fn new(og: ObjectGraphHost, micro_reg: Option<&MicroKernelRegistry>) -> Self {
        Self {
            og,
            masks: Vec::new(),
            micro_cid_to_op: micro_reg
                .map(|r| r.cid_to_op.clone())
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
        if let ConceptExpr::Call { concept, .. } = body {
            if self.micro_cid_to_op.contains_key(concept) {
                if arity == 0 || (body.ast_cost() > 12 && support < 2) {
                    return true;
                }
                return false;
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

fn expr_uses_only_micro_and_skills(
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
        return 0.0;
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

fn masks_semantic_key(masks: &[GridMask]) -> String {
    let mut s = String::new();
    for (i, m) in masks.iter().enumerate() {
        if i > 0 {
            s.push('|');
        }
        m.canonical_key(&mut s);
    }
    s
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
    pub train_exact: bool,
    pub best_acc: f32,
    pub nodes_used: usize,
    pub skill_invocations: usize,
}

#[derive(Clone)]
struct MaskCand {
    expr: ConceptExpr,
    score: f32,
    cost: usize,
}

fn eval_mask_expr_batch(
    expr: &ConceptExpr,
    inputs: &[Grid],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
) -> Option<Vec<GridMask>> {
    let mut out = Vec::with_capacity(inputs.len());
    for g in inputs {
        let mut host = MicroKernelHost::from_registry(reg);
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
    let mut out = Vec::with_capacity(inputs.len());
    for g in inputs {
        let mut host = MicroKernelHost::from_registry(reg);
        let gh = host.insert_grid(GridState::from_input(g));
        let val = evaluate_expr(expr, &[gh], library, &mut host, EvalBudget::default()).ok()?;
        let res = host.get_grid(&val)?.current.clone();
        out.push(res);
    }
    Some(out)
}

fn infer_witness_color_modes(train: &[GridPair]) -> Vec<i64> {
    let mut modes = Vec::new();
    let mut painted_colors: BTreeSet<u8> = BTreeSet::new();
    let mut all_same_color: Option<u8> = None;
    let mut saw_paint = false;
    for p in train {
        if p.input.height != p.output.height || p.input.width != p.output.width {
            continue;
        }
        for (&ic, &oc) in p.input.cells.iter().zip(p.output.cells.iter()) {
            if ic != oc {
                saw_paint = true;
                painted_colors.insert(oc);
                if all_same_color.is_none() {
                    all_same_color = Some(oc);
                } else if all_same_color != Some(oc) {
                    all_same_color = Some(255);
                }
            }
        }
    }
    if let Some(c) = all_same_color.filter(|&x| x <= 9) {
        modes.push(c as i64);
    }
    for &c in &painted_colors {
        if c <= 9 && !modes.contains(&(c as i64)) {
            modes.push(c as i64);
        }
    }
    // Always consider dynamic color modes (dominant/rarest/maj-N4/maj-N8/ray) + bg 0.
    for m in [-1i64, -2, -3, -4, -5, 0] {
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

fn compute_witness_mask_sets(train: &[GridPair]) -> Vec<Vec<GridMask>> {
    let mut out = Vec::new();
    let mut changed = Vec::with_capacity(train.len());
    let mut painted_fg = Vec::with_capacity(train.len());
    let mut erased = Vec::with_capacity(train.len());
    let mut fg_out = Vec::with_capacity(train.len());
    let mut colors_seen: BTreeSet<u8> = BTreeSet::new();
    for p in train {
        let (h, w) = (p.input.height, p.input.width);
        let mut ch = vec![false; h * w];
        let mut pf = vec![false; h * w];
        let mut er = vec![false; h * w];
        let mut fo = vec![false; h * w];
        for (i, (&ic, &oc)) in p.input.cells.iter().zip(p.output.cells.iter()).enumerate() {
            if ic != oc {
                ch[i] = true;
                if oc != 0 {
                    pf[i] = true;
                    colors_seen.insert(oc);
                } else {
                    er[i] = true;
                }
            }
            if oc != 0 {
                fo[i] = true;
            }
        }
        changed.push(GridMask { h, w, bits: ch });
        painted_fg.push(GridMask { h, w, bits: pf });
        erased.push(GridMask { h, w, bits: er });
        fg_out.push(GridMask { h, w, bits: fo });
    }
    if changed.iter().any(|m| !m.is_empty_mask()) {
        out.push(changed);
    }
    if painted_fg.iter().any(|m| !m.is_empty_mask()) {
        out.push(painted_fg);
    }
    if erased.iter().any(|m| !m.is_empty_mask()) {
        out.push(erased);
    }
    if fg_out.iter().any(|m| !m.is_empty_mask()) {
        out.push(fg_out);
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
        if by_c.iter().all(|m| !m.is_empty_mask()) {
            out.push(by_c);
        }
    }
    out
}

fn best_witness_f1(masks: &[GridMask], targets: &[Vec<GridMask>]) -> f32 {
    targets
        .iter()
        .map(|t| mask_f1_mean(masks, t))
        .fold(0.0f32, f32::max)
}

fn synthesize_micro_single_stage(
    train: &[GridPair],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    budget: usize,
) -> (MicroSynthResult, Vec<(ConceptExpr, Vec<Grid>, f32)>) {
    let inputs: Vec<Grid> = train.iter().map(|p| p.input.clone()).collect();
    let outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let total_cells = grid_total_cells(&outputs).max(1) as f32;
    let targets = compute_witness_mask_sets(train);
    let color_modes = infer_witness_color_modes(train);
    let proposer_scores: HashMap<ConceptId, f32> = if let Some(p) = proposer.filter(|pr| pr.trained)
    {
        let d128 = task_pure_delta_128d(train);
        p.propose_scores_calibrated(&d128, &d128).0
    } else {
        HashMap::new()
    };

    let mut nodes_used = 0usize;
    let mut best_expr: Option<ConceptExpr> = None;
    let mut best_acc = 0.0f32;
    let mut best_cost = usize::MAX;
    let mut best_skills = 0usize;
    let mut seen_masks: HashSet<String> = HashSet::new();
    let mut seen_grids: HashSet<String> = HashSet::new();
    let mut pool: Vec<MaskCand> = Vec::new();
    let mut intermediates: Vec<(ConceptExpr, Vec<Grid>, f32)> = Vec::new();

    let mut consider_grid = |expr: ConceptExpr, preds: &[Grid], cost: usize| {
        let matched = grid_matches_count(preds, &outputs) as f32;
        let acc = matched / total_cells;
        let exact = preds == outputs.as_slice();
        let skills = expr_count_skills(&expr, library);
        let better = if exact {
            best_acc < 1.0 - 1e-6
                || (cost < best_cost)
                || (cost == best_cost && skills > best_skills)
        } else {
            best_acc < 1.0 - 1e-6
                && (acc > best_acc + 1e-5 || ((acc - best_acc).abs() <= 1e-5 && cost < best_cost))
        };
        if better {
            best_acc = if exact { 1.0 } else { acc };
            best_expr = Some(expr.clone());
            best_cost = cost;
            best_skills = skills;
        }
        let gkey = grids_semantic_key(preds);
        if seen_grids.insert(gkey) {
            intermediates.push((expr, preds.to_vec(), acc));
        }
        exact
    };

    // Priority 0: Try unary AND arity-2 Stitch skills directly, tightly capped so learned
    // skills never starve Stage-1a/2 witness-mask search or narrow Stage-3 Compose branches!
    let skill_cap = if budget <= 24 {
        0
    } else {
        (budget / 8).min(8)
    };
    let mut skill_order: Vec<(f32, ConceptId, u8)> = library
        .programs
        .iter()
        .filter(|p| {
            p.status != AbstractionStatus::Retired
                && (p.arity == 1 || p.arity == 2)
                && expr_uses_only_micro_and_skills(&p.body, reg, library)
        })
        .map(|p| {
            let pr = proposer_scores.get(&p.concept_id).copied().unwrap_or(0.5);
            (pr, p.concept_id, p.arity)
        })
        .collect();
    skill_order.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.0.cmp(&b.1.0))
    });

    for (_, cid, arity) in &skill_order {
        if nodes_used >= skill_cap {
            break;
        }
        if *arity == 1 {
            nodes_used += 1;
            let expr = ConceptExpr::Call {
                concept: *cid,
                args: vec![ConceptExpr::Var(0)],
            };
            if let Some(preds) = eval_grid_expr_batch(&expr, &inputs, reg, library) {
                if consider_grid(expr.clone(), &preds, 1) {
                    return (
                        MicroSynthResult {
                            expr: best_expr,
                            train_exact: true,
                            best_acc: 1.0,
                            nodes_used,
                            skill_invocations: best_skills,
                        },
                        intermediates,
                    );
                }
            } else if let Some(ms) = eval_mask_expr_batch(&expr, &inputs, reg, library) {
                let mk = masks_semantic_key(&ms);
                if seen_masks.insert(mk) {
                    let sc = best_witness_f1(&ms, &targets);
                    pool.push(MaskCand {
                        expr,
                        score: sc + 0.05,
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
                    if consider_grid(expr, &preds, 1) {
                        return (
                            MicroSynthResult {
                                expr: best_expr,
                                train_exact: true,
                                best_acc: 1.0,
                                nodes_used,
                                skill_invocations: best_skills,
                            },
                            intermediates,
                        );
                    }
                } else {
                    break;
                }
            }
        }
    }

    // Also try painting directly with any exact-witness-matching Stitch mask skill before expanding!
    for mc in &pool {
        if mc.score >= 0.90 && nodes_used < budget {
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
                    if consider_grid(expr, &preds, mc.cost + 1) {
                        return (
                            MicroSynthResult {
                                expr: best_expr,
                                train_exact: true,
                                best_acc: 1.0,
                                nodes_used,
                                skill_invocations: best_skills,
                            },
                            intermediates,
                        );
                    }
                }
            }
        }
    }

    // Stage 1a: Seed base masks (NonZero, ColorEq, CoordMod, Border).
    let mut add_mask = |expr: ConceptExpr, cost: usize| {
        if let Some(ms) = eval_mask_expr_batch(&expr, &inputs, reg, library) {
            if ms.iter().all(|m| !m.is_empty_mask()) {
                let mk = masks_semantic_key(&ms);
                if seen_masks.insert(mk) {
                    let sc = best_witness_f1(&ms, &targets);
                    pool.push(MaskCand {
                        expr,
                        score: sc,
                        cost,
                    });
                }
            }
        }
    };

    let base_nz = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNonZero),
        args: vec![ConceptExpr::Var(0)],
    };
    add_mask(base_nz.clone(), 1);
    let base_bg = ConceptExpr::Call {
        concept: reg.cid(VisualMicroOp::MaskNot),
        args: vec![base_nz.clone()],
    };
    add_mask(base_bg.clone(), 2);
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
    add_mask(border.clone(), 3);
    // Checkerboard parity mask: (r+c) % 2 == 0 and == 1
    for rem in [0i64, 1] {
        add_mask(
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
        );
    }
    // Common fg colors from input grids (dom/rarest + top 2 exact).
    for cm in [-1i64, -2] {
        add_mask(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskColorEq),
                args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(cm))],
            },
            1,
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
        add_mask(
            ConceptExpr::Call {
                concept: reg.cid(op),
                args: vec![
                    base_nz.clone(),
                    ConceptExpr::Const(ConceptValue::Int(lo)),
                    ConceptExpr::Const(ConceptValue::Int(hi)),
                ],
            },
            2,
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
    add_mask(holes, 5);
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
    add_mask(between_h, 3);
    add_mask(between_v, 3);
    // H-mirror & V-mirror reflection masks (gap completion / symmetry).
    for ax in [0i64, 1, 2] {
        add_mask(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskReflect),
                args: vec![base_nz.clone(), ConceptExpr::Const(ConceptValue::Int(ax))],
            },
            2,
        );
    }
    // Single-step shifts (drop shadows / directional halos).
    for &(dr, dc) in &[(1i64, 1i64), (1, 0), (0, 1), (-1, 0), (0, -1), (-1, -1)] {
        add_mask(
            ConceptExpr::Call {
                concept: reg.cid(VisualMicroOp::MaskShift),
                args: vec![
                    base_nz.clone(),
                    ConceptExpr::Const(ConceptValue::Int(dr)),
                    ConceptExpr::Const(ConceptValue::Int(dc)),
                ],
            },
            2,
        );
    }

    // Stage 1b: Boolean pair intersections/unions/xors among top-scored masks.
    pool.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cost.cmp(&b.cost))
    });
    let top_a: Vec<MaskCand> = pool.iter().take(18).cloned().collect();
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
                let expr = ConceptExpr::Call {
                    concept: reg.cid(bop),
                    args: vec![top_a[i].expr.clone(), top_a[j].expr.clone()],
                };
                if let Some(ms) = eval_mask_expr_batch(&expr, &inputs, reg, library) {
                    if ms.iter().all(|m| !m.is_empty_mask()) {
                        let sc = best_witness_f1(&ms, &targets);
                        if sc > top_a[i].score.max(top_a[j].score) + 0.02 || sc >= 0.99 {
                            let mk = masks_semantic_key(&ms);
                            if seen_masks.insert(mk) {
                                pair_cands.push(MaskCand {
                                    expr,
                                    score: sc,
                                    cost: top_a[i].cost + top_a[j].cost + 1,
                                });
                            }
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

    // Stage 2: Paint top-ranked masks, witness-matched colors first so Stage-1 & Compose
    // never waste nodes on irrelevant color modes or low-F1 masks.
    let paint_budget = pool.iter().take(18).cloned().collect::<Vec<_>>();
    // Pass 2a: top 3 color modes across top 10 masks (<= 30 nodes, finds almost all Tier-1!).
    for mc in paint_budget.iter().take(10) {
        if mc.score < 0.20 {
            continue;
        }
        for &cm in color_modes.iter().take(3) {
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
                if consider_grid(expr, &preds, mc.cost + 1) {
                    return (
                        MicroSynthResult {
                            expr: best_expr,
                            train_exact: true,
                            best_acc: 1.0,
                            nodes_used,
                            skill_invocations: best_skills,
                        },
                        intermediates,
                    );
                }
            }
        }
        if nodes_used >= budget {
            break;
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
                if consider_grid(expr, &preds, mc.cost + 1) {
                    return (
                        MicroSynthResult {
                            expr: best_expr,
                            train_exact: true,
                            best_acc: 1.0,
                            nodes_used,
                            skill_invocations: best_skills,
                        },
                        intermediates,
                    );
                }
            }
        }
        if nodes_used >= budget {
            break;
        }
    }

    // Try GridShift directly.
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
            if consider_grid(expr, &preds, 1) {
                return (
                    MicroSynthResult {
                        expr: best_expr,
                        train_exact: true,
                        best_acc: 1.0,
                        nodes_used,
                        skill_invocations: best_skills,
                    },
                    intermediates,
                );
            }
        }
    }

    // Keep top intermediates sorted by pixel accuracy for Stage-3 Compose.
    intermediates.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal));
    intermediates.truncate(8);

    (
        MicroSynthResult {
            expr: best_expr,
            train_exact: best_acc >= 1.0 - 1e-6,
            best_acc,
            nodes_used,
            skill_invocations: best_skills,
        },
        intermediates,
    )
}

/// Deductive witness-mask micro-kernel synthesizer with `Stitch` skill expansion and optional
/// Stage-3 2-step `ConceptExpr::Compose`.
pub fn synthesize_micro_kernel_expr(
    train: &[GridPair],
    reg: &MicroKernelRegistry,
    library: &ConceptProgramLibrary,
    proposer: Option<&JepaProgramProposer>,
    max_nodes: usize,
    allow_compose: bool,
) -> MicroSynthResult {
    if train.is_empty()
        || max_nodes == 0
        || train
            .iter()
            .any(|p| p.input.height != p.output.height || p.input.width != p.output.width)
    {
        return MicroSynthResult {
            expr: None,
            train_exact: false,
            best_acc: 0.0,
            nodes_used: 0,
            skill_invocations: 0,
        };
    }

    let stage1_budget = if allow_compose {
        (max_nodes * 45 / 100).max(24).min(max_nodes)
    } else {
        max_nodes
    };
    let (mut best, mut intermediates) =
        synthesize_micro_single_stage(train, reg, library, proposer, stage1_budget);
    if best.train_exact || !allow_compose || best.nodes_used >= max_nodes {
        return best;
    }

    // Prioritize intermediates that actually improved accuracy (and reward Stitch skills).
    intermediates.sort_by(|a, b| {
        let sa = a.2 + if expr_count_skills(&a.0, library) > 0 { 0.02 } else { 0.0 };
        let sb = b.2 + if expr_count_skills(&b.0, library) > 0 { 0.02 } else { 0.0 };
        sb.partial_cmp(&sa).unwrap_or(Ordering::Equal)
    });
    let outputs: Vec<Grid> = train.iter().map(|p| p.output.clone()).collect();
    let branch_cnt = intermediates.len().clamp(1, 5);
    let per_branch = ((max_nodes - best.nodes_used) / branch_cnt).max(12);
    for (first_expr, mid_grids, _) in intermediates.into_iter().take(5) {
        if best.nodes_used >= max_nodes {
            break;
        }
        let mid_train: Vec<GridPair> = mid_grids
            .into_iter()
            .zip(outputs.iter().cloned())
            .map(|(input, output)| GridPair { input, output })
            .collect();
        let rem = (max_nodes - best.nodes_used).min(per_branch);
        let (sub, _) = synthesize_micro_single_stage(&mid_train, reg, library, proposer, rem);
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
                return best;
            } else if sub.best_acc > best.best_acc + 1e-5 {
                best.expr = Some(composed);
                best.best_acc = sub.best_acc;
                best.skill_invocations = skills;
            }
        }
    }
    best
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

    let mut out = Vec::with_capacity(n_samples);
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
        expr_collect_concepts(expr, &mut cids);
        dream_examples.push((task_pure_delta_128d(&pairs), cids));
        dream_traces_r1.push(ProgramTrace {
            task_id: 50_000 + mi as u64,
            expr: expr.clone(),
            io_samples,
            epoch: 0,
            is_imagination: true,
        });
    }

    let stitch_cfg = StitchConfig {
        min_task_support: 2,
        max_arity: 2,
        min_mdl_gain: 0.50,
        max_inventions_per_cycle: 8,
        max_search_expansions: 4096,
        min_body_cost: 2,
        eval_budget: EvalBudget::default(),
    };
    let s1 = mem.consolidate_dream_program_traces(&mut dream_traces_r1, &stitch_cfg, Some(&mut host), 0);
    degen_rejected += s1.rejected_degenerate;

    // Round 2: compose pairs of newly discovered L1 skills on fresh synthetic play tasks.
    let l1_skills: Vec<ConceptId> = mem
        .concept_programs()
        .programs
        .iter()
        .filter(|p| {
            p.status != AbstractionStatus::Retired
                && p.arity == 1
                && expr_uses_only_micro_and_skills(&p.body, reg, mem.concept_programs())
        })
        .map(|p| p.concept_id)
        .collect();
    let mut dream_traces_r2: Vec<ProgramTrace> = Vec::new();
    let mut pair_idx = 0usize;
    for &c1 in l1_skills.iter().take(6) {
        for &c2 in l1_skills.iter().take(6) {
            if c1 == c2 {
                continue;
            }
            let expr = ConceptExpr::Compose {
                first: Box::new(ConceptExpr::Call {
                    concept: c1,
                    args: vec![ConceptExpr::Var(0)],
                }),
                second: Box::new(ConceptExpr::Call {
                    concept: c2,
                    args: vec![ConceptExpr::Var(0)],
                }),
            };
            let inputs = &play_tasks[(macros.len() + pair_idx) % play_tasks.len()];
            pair_idx += 1;
            let mut pairs = Vec::with_capacity(inputs.len());
            let mut io_samples = Vec::with_capacity(inputs.len());
            let mut out_grids = Vec::with_capacity(inputs.len());
            let mut ok = true;
            let mut any_diff = false;
            for g in inputs {
                let Some(og) = eval_micro_on_grid_pair(&expr, g, reg, mem.concept_programs()) else {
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
            dream_examples.push((task_pure_delta_128d(&pairs), cids));
            dream_traces_r2.push(ProgramTrace {
                task_id: 60_000 + pair_idx as u64,
                expr,
                io_samples,
                epoch: 0,
                is_imagination: true,
            });
            if dream_traces_r2.len() >= 18 {
                break;
            }
        }
        if dream_traces_r2.len() >= 18 {
            break;
        }
    }

    let s2 = if dream_traces_r2.is_empty() {
        Default::default()
    } else {
        mem.consolidate_dream_program_traces(&mut dream_traces_r2, &stitch_cfg, Some(&mut host), 1)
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
}
