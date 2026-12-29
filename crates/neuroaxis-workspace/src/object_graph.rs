//! General multi-view Object-Graph `ProgramHost` & typed visual DSL (`M129-2`).
//!
//! Grounded in:
//! - `ARGA` (Xu, Khalil & Sanner, *AAAI 2023*, `R-293`): object-centric graph abstractions,
//!   binary spatial/color/shape relations, and train-only constraint acquisition.
//! - Multi-view segmentation (`R-296` counterpoint): `4-conn`, `8-conn`, `multicolor`, and
//!   `by-color` extraction + both 4-conn and 8-conn boundary hole checks so diagonal shapes
//!   (e.g., hollow diamonds) stay intact.
//!
//! Zero task-specific or group-name rules; zero panics outside `#[cfg(test)]`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use neuroaxis_core::{
    ConceptExpr, ConceptId, ConceptValue, DEFAULT_CONCEPT_DIM, EvalFailure, LanguageTag,
    ProgramHost, l2_normalize,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::concept_arc_bench::{Grid, GridPair, GridState, MAX_GRID_DIM};

/// Multi-view object segmentation strategy (`R-296`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SegmentationMode {
    Conn4 = 0,
    Conn8 = 1,
    Multicolor4 = 2,
    ByColor = 3,
}

/// First-class object node inside the `ObjectGraph`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VisualObject {
    pub cells: Vec<(usize, usize, u8)>,
    pub bbox: (usize, usize, usize, usize), // (min_r, max_r, min_c, max_c)
    pub area: usize,
    pub primary_color: u8,
    pub has_hole: bool,
    pub is_rect: bool,
    pub is_divider_h: bool,
    pub is_divider_v: bool,
    pub shape_sig: u64,
    pub center_r2: usize,
    pub center_c2: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub bg: u8,
    pub seg_mode: SegmentationMode,
}

impl VisualObject {
    pub fn bbox_h(&self) -> usize {
        self.bbox.1.saturating_sub(self.bbox.0) + 1
    }

    pub fn bbox_w(&self) -> usize {
        self.bbox.3.saturating_sub(self.bbox.2) + 1
    }

    pub fn is_divider(&self) -> bool {
        self.is_divider_h || self.is_divider_v
    }

    pub fn touches_boundary(&self) -> bool {
        self.bbox.0 == 0
            || self.bbox.2 == 0
            || self.bbox.1 + 1 >= self.grid_h
            || self.bbox.3 + 1 >= self.grid_w
    }

    pub fn center_cell(&self) -> (usize, usize) {
        (self.center_r2 / 2, self.center_c2 / 2)
    }

    pub fn interior_cells(&self) -> Vec<(usize, usize)> {
        if self.is_rect {
            return Vec::new();
        }
        let (min_r, max_r, min_c, max_c) = self.bbox;
        let bh = max_r.saturating_sub(min_r) + 1;
        let bw = max_c.saturating_sub(min_c) + 1;
        if bh < 3 || bw < 3 {
            return Vec::new();
        }
        let n = bh * bw;
        let mut occupied_stack = [false; 900];
        let mut reachable_stack = [false; 900];
        let mut occupied_heap;
        let mut reachable_heap;
        let (occupied, reachable): (&mut [bool], &mut [bool]) = if n <= 900 {
            (&mut occupied_stack[..n], &mut reachable_stack[..n])
        } else {
            occupied_heap = vec![false; n];
            reachable_heap = vec![false; n];
            (&mut occupied_heap[..], &mut reachable_heap[..])
        };
        for &(r, c, _) in &self.cells {
            let lr = r.saturating_sub(min_r);
            let lc = c.saturating_sub(min_c);
            if lr < bh && lc < bw {
                occupied[lr * bw + lc] = true;
            }
        }
        let mut q = VecDeque::with_capacity(bh.min(bw) * 4);
        for lr in 0..bh {
            for lc in 0..bw {
                if (lr == 0 || lc == 0 || lr + 1 == bh || lc + 1 == bw) && !occupied[lr * bw + lc] {
                    reachable[lr * bw + lc] = true;
                    q.push_back((lr, lc));
                }
            }
        }
        // Standard 4-conn flood fill first.
        while let Some((lr, lc)) = q.pop_front() {
            for (dr, dc) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let nr = lr as isize + dr;
                let nc = lc as isize + dc;
                if nr >= 0 && nc >= 0 && (nr as usize) < bh && (nc as usize) < bw {
                    let ur = nr as usize;
                    let uc = nc as usize;
                    let idx = ur * bw + uc;
                    if !occupied[idx] && !reachable[idx] {
                        reachable[idx] = true;
                        q.push_back((ur, uc));
                    }
                }
            }
        }
        let mut interior = Vec::new();
        for lr in 0..bh {
            for lc in 0..bw {
                let idx = lr * bw + lc;
                if !occupied[idx] && !reachable[idx] {
                    interior.push((min_r + lr, min_c + lc));
                }
            }
        }
        if !interior.is_empty() {
            return interior;
        }
        // Diagonal-wall fallback: check enclosed cells for 8-connected hollow shapes (e.g. diamonds)
        // by blocking diagonal corner cuts between two adjacent occupied cells.
        reachable.fill(false);
        let diag_reach = reachable;
        q.clear();
        let dq = q;
        let mut dq = dq;
        for lr in 0..bh {
            for lc in 0..bw {
                if (lr == 0 || lc == 0 || lr + 1 == bh || lc + 1 == bw) && !occupied[lr * bw + lc] {
                    diag_reach[lr * bw + lc] = true;
                    dq.push_back((lr, lc));
                }
            }
        }
        let has_occ = |r: isize, c: isize| -> bool {
            r >= 0
                && c >= 0
                && (r as usize) < bh
                && (c as usize) < bw
                && occupied[(r as usize) * bw + (c as usize)]
        };
        while let Some((lr, lc)) = dq.pop_front() {
            // Only step orthogonally when not squeezed strictly between diagonal wall pixels.
            for (dr, dc) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let nr = lr as isize + dr;
                let nc = lc as isize + dc;
                if nr < 0 || nc < 0 || (nr as usize) >= bh || (nc as usize) >= bw {
                    continue;
                }
                let ur = nr as usize;
                let uc = nc as usize;
                let idx = ur * bw + uc;
                if occupied[idx] || diag_reach[idx] {
                    continue;
                }
                let squeezed = if dr != 0 {
                    (has_occ(lr as isize, lc as isize - 1) && has_occ(nr, nc + 1))
                        || (has_occ(lr as isize, lc as isize + 1) && has_occ(nr, nc - 1))
                } else {
                    (has_occ(lr as isize - 1, lc as isize) && has_occ(nr + 1, nc))
                        || (has_occ(lr as isize + 1, lc as isize) && has_occ(nr - 1, nc))
                };
                if !squeezed {
                    diag_reach[idx] = true;
                    dq.push_back((ur, uc));
                }
            }
        }
        for lr in 0..bh {
            for lc in 0..bw {
                let idx = lr * bw + lc;
                if !occupied[idx] && !diag_reach[idx] {
                    interior.push((min_r + lr, min_c + lc));
                }
            }
        }
        interior
    }

    pub fn from_cells(
        cells: Vec<(usize, usize, u8)>,
        grid_h: usize,
        grid_w: usize,
        bg: u8,
    ) -> Option<Self> {
        Self::from_cells_with_mode(cells, grid_h, grid_w, bg, SegmentationMode::Conn4)
    }

    pub fn from_cells_with_mode(
        mut cells: Vec<(usize, usize, u8)>,
        grid_h: usize,
        grid_w: usize,
        bg: u8,
        seg_mode: SegmentationMode,
    ) -> Option<Self> {
        if cells.is_empty() {
            return None;
        }
        cells.sort_unstable();
        let mut min_r = grid_h;
        let mut max_r = 0usize;
        let mut min_c = grid_w;
        let mut max_c = 0usize;
        let mut counts = [0usize; 10];
        for &(r, c, col) in &cells {
            min_r = min_r.min(r);
            max_r = max_r.max(r);
            min_c = min_c.min(c);
            max_c = max_c.max(c);
            if (col as usize) < 10 {
                counts[col as usize] += 1;
            }
        }
        let mut primary_color = cells[0].2;
        let mut best_cnt = 0usize;
        for (c, &n) in counts.iter().enumerate() {
            if n > best_cnt {
                best_cnt = n;
                primary_color = c as u8;
            }
        }
        let area = cells.len();
        let bh = max_r.saturating_sub(min_r) + 1;
        let bw = max_c.saturating_sub(min_c) + 1;
        let is_rect = area == bh * bw;
        let is_divider_h = bh == 1 && bw == grid_w && grid_w >= 3;
        let is_divider_v = bw == 1 && bh == grid_h && grid_h >= 3;
        let center_r2 = min_r + max_r;
        let center_c2 = min_c + max_c;

        // Translation-invariant relative mask hash.
        let mut rel: Vec<(usize, usize)> = cells
            .iter()
            .map(|&(r, c, _)| (r - min_r, c - min_c))
            .collect();
        rel.sort_unstable();
        let mut shape_sig = 0xcbf29ce484222325u64;
        for (dr, dc) in rel {
            shape_sig ^= (dr as u64).wrapping_mul(31).wrapping_add(dc as u64);
            shape_sig = shape_sig.wrapping_mul(0x100000001b3);
        }

        let mut obj = Self {
            cells,
            bbox: (min_r, max_r, min_c, max_c),
            area,
            primary_color,
            has_hole: false,
            is_rect,
            is_divider_h,
            is_divider_v,
            shape_sig,
            center_r2,
            center_c2,
            grid_h,
            grid_w,
            bg,
            seg_mode,
        };
        obj.has_hole = !obj.interior_cells().is_empty();
        Some(obj)
    }

    pub fn cells_touching(&self, other: &Self) -> bool {
        if self.bbox.1 + 1 < other.bbox.0
            || other.bbox.1 + 1 < self.bbox.0
            || self.bbox.3 + 1 < other.bbox.2
            || other.bbox.3 + 1 < self.bbox.2
        {
            return false;
        }
        if self.cells.len() * other.cells.len() <= 64 {
            for &(r1, c1, _) in &self.cells {
                for &(r2, c2, _) in &other.cells {
                    let dr = r1.abs_diff(r2);
                    let dc = c1.abs_diff(c2);
                    if dr <= 1 && dc <= 1 && (dr != 0 || dc != 0) {
                        return true;
                    }
                }
            }
            return false;
        }
        let mut set: HashSet<(usize, usize)> = HashSet::with_capacity(self.cells.len());
        for &(r, c, _) in &self.cells {
            set.insert((r, c));
        }
        for &(r, c, _) in &other.cells {
            for dr in -1isize..=1 {
                for dc in -1isize..=1 {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nc >= 0 && set.contains(&(nr as usize, nc as usize)) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn bbox_contains(&self, other: &Self) -> bool {
        other.bbox.0 >= self.bbox.0
            && other.bbox.1 <= self.bbox.1
            && other.bbox.2 >= self.bbox.2
            && other.bbox.3 <= self.bbox.3
            && self != other
    }
}

/// Extract connected objects under the requested segmentation view.
pub fn segment_grid(grid: &Grid, bg: u8, mode: SegmentationMode) -> Vec<VisualObject> {
    let h = grid.height;
    let w = grid.width;
    if h == 0 || w == 0 {
        return Vec::new();
    }
    if mode == SegmentationMode::ByColor {
        let mut by_c: [Vec<(usize, usize, u8)>; 10] = Default::default();
        for r in 0..h {
            for c in 0..w {
                let col = grid.cells[r * w + c];
                if col != bg && (col as usize) < 10 {
                    by_c[col as usize].push((r, c, col));
                }
            }
        }
        let mut objs = Vec::new();
        for cells in by_c {
            if let Some(o) = VisualObject::from_cells_with_mode(cells, h, w, bg, mode) {
                objs.push(o);
            }
        }
        return objs;
    }

    let mut visited = vec![false; h * w];
    let mut objs = Vec::new();
    let dirs4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let dirs8: [(isize, isize); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ];
    let dirs = if mode == SegmentationMode::Conn8 {
        &dirs8[..]
    } else {
        &dirs4[..]
    };

    for sr in 0..h {
        for sc in 0..w {
            let idx = sr * w + sc;
            if visited[idx] {
                continue;
            }
            let start_col = grid.cells[idx];
            if start_col == bg {
                continue;
            }
            let mut q = VecDeque::new();
            let mut cells = Vec::new();
            visited[idx] = true;
            q.push_back((sr, sc));
            while let Some((r, c)) = q.pop_front() {
                let col = grid.cells[r * w + c];
                cells.push((r, c, col));
                for &(dr, dc) in dirs {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr < 0 || nc < 0 || (nr as usize) >= h || (nc as usize) >= w {
                        continue;
                    }
                    let ur = nr as usize;
                    let uc = nc as usize;
                    let nidx = ur * w + uc;
                    if visited[nidx] {
                        continue;
                    }
                    let ncol = grid.cells[nidx];
                    let match_ok = if mode == SegmentationMode::Multicolor4 {
                        ncol != bg
                    } else {
                        ncol == start_col
                    };
                    if match_ok {
                        visited[nidx] = true;
                        q.push_back((ur, uc));
                    }
                }
            }
            if let Some(o) = VisualObject::from_cells_with_mode(cells, h, w, bg, mode) {
                objs.push(o);
            }
        }
    }
    objs
}

/// Complete primitive/relation operation enum for the unified object-graph `ConceptExpr` DSL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OgOp {
    // Object extractors (Grid -> List<Obj>, 4)
    Objects4Conn,
    Objects8Conn,
    ObjectsMulticolor,
    ObjectsByColor,
    // Anchor selectors (Grid -> Obj, 7)
    AnchorDivider,
    AnchorLargest,
    AnchorSmallest,
    AnchorRarestColor,
    AnchorDominantColor,
    AnchorCentral,
    AnchorHollow,
    AnchorByColorLargest,
    AnchorMulticolor,
    // Unary/context object predicates (RelMatch, 20)
    IsHollow,
    IsSolid,
    IsHorizontal,
    IsVertical,
    IsSquare,
    IsSinglePixel,
    IsDivider,
    TouchesBoundary,
    IsLargest,
    IsSmallest,
    IsTopmost,
    IsBottommost,
    IsLeftmost,
    IsRightmost,
    IsMostCentral,
    IsUniqueShape,
    IsRepeatedShape,
    IsMostFreqColor,
    IsLeastFreqColor,
    HasColor,
    // Binary object-graph relations (RelMatch, 13)
    RelAbove,
    RelBelow,
    RelLeftOf,
    RelRightOf,
    RelInsideBbox,
    RelOutsideBbox,
    RelTouching,
    RelSameColor,
    RelSameShape,
    RelAlignedH,
    RelAlignedV,
    RelLargerThan,
    RelIsAnchor,
    // Object transforms (17)
    ObjRecolor,
    ObjFillInterior,
    ObjFillBbox,
    ObjMarkCenter,
    ObjExtractOutline,
    ObjExtractInterior,
    ObjFlipH,
    ObjFlipV,
    ObjRot90,
    ObjCompleteSymH,
    ObjCompleteSymV,
    ObjSlideDir,
    ObjSlideToAnchor,
    ObjSlideToNearestBoundary,
    ObjExtendRayDir,
    ObjExtendFullDir,
    ObjExtendCenterRayFarthest,
    ObjExtendRays4Dir,
    ObjExtendAxisH,
    ObjExtendAxisV,
    // Object-list renderers / aggregators / ordinal & Fold ops (23)
    RenderOnBg,
    RenderOntoGrid,
    ClearObjectsFromGrid,
    RenderKeepWithAnchor,
    CropObjectsTight,
    CropObjectInteriorFromGrid,
    ExtractColorSwatch,
    CountToBar,
    SortAndPackH,
    SortAndPackV,
    ReorderObjectsInSlots,
    StampTemplateAtTargets,
    SortObjects,
    SortByAnchorColorOrder,
    ListSlice,
    GridEmptyBg,
    FoldPaintObj,
    FoldStackDir,
    FoldPackAfterPrev,
    FoldConnectToPrev,
    FoldRecolorByRankFromAnchor,
    FoldPropagateShiftStep,
    PlaceInSlots,
    // Grid-level & binary grid ops (26)
    GridFlipH,
    GridFlipV,
    GridRot90,
    GridRot180,
    GridRot270,
    GridTranspose,
    GridCropFg,
    GridPadToOriginal,
    GridTileH2,
    GridTileV2,
    GridTile2x2,
    GridConcatH,
    GridConcatV,
    GridCompleteSymH,
    GridCompleteSymV,
    GridCompleteSymRot180,
    GridGravityDir,
    GridRecolorColor,
    GridOverlay,
    GridSubtract,
    GridMask,
    GridExtractCenterCell,
    GridMarkCenter,
    GridCropAboveDivider,
    GridCropBelowDivider,
    GridFillEnclosed,
    GridFillBbox,
    GridOutlineFg,
    GridInteriorFg,
    GridOverlayOriginal,
    GridOverlayOntoOriginal,
    GridSubtractOriginal,
    GridMaskOriginal,
    GridConnectCollinearH,
    GridConnectCollinearV,
    GridDenoiseNeighbors,
    GridRecolorDominant,
    GridRecolorRarest,
    // M129d: orthogonal spatial/ordinal/copy primitives (appended to preserve IDs 1..=127).
    StampTemplateInTargetColor,
    ObjMirrorAcrossAnchor,
    ReorderColorsInSlots,
    // M129g: general core-geometry primitives (appended to preserve IDs 1..=130).
    IsRect,
    RelInsideInterior,
    ObjRecolorToAnchorColor,
    ObjMoveToGridCenter,
}

impl OgOp {
    pub const ALL: &'static [OgOp] = &[
        Self::Objects4Conn,
        Self::Objects8Conn,
        Self::ObjectsMulticolor,
        Self::ObjectsByColor,
        Self::AnchorDivider,
        Self::AnchorLargest,
        Self::AnchorSmallest,
        Self::AnchorRarestColor,
        Self::AnchorDominantColor,
        Self::AnchorCentral,
        Self::AnchorHollow,
        Self::AnchorByColorLargest,
        Self::AnchorMulticolor,
        Self::IsHollow,
        Self::IsSolid,
        Self::IsHorizontal,
        Self::IsVertical,
        Self::IsSquare,
        Self::IsSinglePixel,
        Self::IsDivider,
        Self::TouchesBoundary,
        Self::IsLargest,
        Self::IsSmallest,
        Self::IsTopmost,
        Self::IsBottommost,
        Self::IsLeftmost,
        Self::IsRightmost,
        Self::IsMostCentral,
        Self::IsUniqueShape,
        Self::IsRepeatedShape,
        Self::IsMostFreqColor,
        Self::IsLeastFreqColor,
        Self::HasColor,
        Self::RelAbove,
        Self::RelBelow,
        Self::RelLeftOf,
        Self::RelRightOf,
        Self::RelInsideBbox,
        Self::RelOutsideBbox,
        Self::RelTouching,
        Self::RelSameColor,
        Self::RelSameShape,
        Self::RelAlignedH,
        Self::RelAlignedV,
        Self::RelLargerThan,
        Self::RelIsAnchor,
        Self::ObjRecolor,
        Self::ObjFillInterior,
        Self::ObjFillBbox,
        Self::ObjMarkCenter,
        Self::ObjExtractOutline,
        Self::ObjExtractInterior,
        Self::ObjFlipH,
        Self::ObjFlipV,
        Self::ObjRot90,
        Self::ObjCompleteSymH,
        Self::ObjCompleteSymV,
        Self::ObjSlideDir,
        Self::ObjSlideToAnchor,
        Self::ObjSlideToNearestBoundary,
        Self::ObjExtendRayDir,
        Self::ObjExtendFullDir,
        Self::ObjExtendCenterRayFarthest,
        Self::ObjExtendRays4Dir,
        Self::ObjExtendAxisH,
        Self::ObjExtendAxisV,
        Self::RenderOnBg,
        Self::RenderOntoGrid,
        Self::ClearObjectsFromGrid,
        Self::RenderKeepWithAnchor,
        Self::CropObjectsTight,
        Self::CropObjectInteriorFromGrid,
        Self::ExtractColorSwatch,
        Self::CountToBar,
        Self::SortAndPackH,
        Self::SortAndPackV,
        Self::ReorderObjectsInSlots,
        Self::StampTemplateAtTargets,
        Self::GridFlipH,
        Self::GridFlipV,
        Self::GridRot90,
        Self::GridRot180,
        Self::GridRot270,
        Self::GridTranspose,
        Self::GridCropFg,
        Self::GridPadToOriginal,
        Self::GridTileH2,
        Self::GridTileV2,
        Self::GridTile2x2,
        Self::GridConcatH,
        Self::GridConcatV,
        Self::GridCompleteSymH,
        Self::GridCompleteSymV,
        Self::GridCompleteSymRot180,
        Self::GridGravityDir,
        Self::GridRecolorColor,
        Self::GridOverlay,
        Self::GridSubtract,
        Self::GridMask,
        Self::GridExtractCenterCell,
        Self::GridMarkCenter,
        Self::GridCropAboveDivider,
        Self::GridCropBelowDivider,
        Self::GridFillEnclosed,
        Self::GridFillBbox,
        Self::GridOutlineFg,
        Self::GridInteriorFg,
        Self::GridOverlayOriginal,
        Self::GridOverlayOntoOriginal,
        Self::GridSubtractOriginal,
        Self::GridMaskOriginal,
        Self::GridConnectCollinearH,
        Self::GridConnectCollinearV,
        Self::GridDenoiseNeighbors,
        Self::GridRecolorDominant,
        Self::GridRecolorRarest,
        // M129b: ordinal-sequence & ConceptExpr::Fold primitives (appended to preserve IDs 1..=116).
        Self::SortObjects,
        Self::SortByAnchorColorOrder,
        Self::ListSlice,
        Self::GridEmptyBg,
        Self::FoldPaintObj,
        Self::FoldStackDir,
        Self::FoldPackAfterPrev,
        Self::FoldConnectToPrev,
        Self::FoldRecolorByRankFromAnchor,
        Self::FoldPropagateShiftStep,
        Self::PlaceInSlots,
        // M129d: orthogonal spatial/ordinal/copy primitives (appended to preserve IDs 1..=127).
        Self::StampTemplateInTargetColor,
        Self::ObjMirrorAcrossAnchor,
        Self::ReorderColorsInSlots,
        // M129g: general core-geometry primitives (appended to preserve IDs 1..=130).
        Self::IsRect,
        Self::RelInsideInterior,
        Self::ObjRecolorToAnchorColor,
        Self::ObjMoveToGridCenter,
    ];

    pub const EXTRACTORS: &'static [OgOp] = &[
        Self::Objects4Conn,
        Self::Objects8Conn,
        Self::ObjectsMulticolor,
        Self::ObjectsByColor,
    ];

    pub const ANCHORS: &'static [OgOp] = &[
        Self::AnchorDivider,
        Self::AnchorLargest,
        Self::AnchorSmallest,
        Self::AnchorRarestColor,
        Self::AnchorDominantColor,
        Self::AnchorCentral,
        Self::AnchorHollow,
        Self::AnchorByColorLargest,
        Self::AnchorMulticolor,
    ];

    pub const UNARY_PREDS: &'static [OgOp] = &[
        Self::IsHollow,
        Self::IsSolid,
        Self::IsHorizontal,
        Self::IsVertical,
        Self::IsSquare,
        Self::IsRect,
        Self::IsSinglePixel,
        Self::IsDivider,
        Self::TouchesBoundary,
    ];

    pub const CONTEXT_PREDS: &'static [OgOp] = &[
        Self::IsLargest,
        Self::IsSmallest,
        Self::IsTopmost,
        Self::IsBottommost,
        Self::IsLeftmost,
        Self::IsRightmost,
        Self::IsMostCentral,
        Self::IsUniqueShape,
        Self::IsRepeatedShape,
        Self::IsMostFreqColor,
        Self::IsLeastFreqColor,
    ];

    pub const BINARY_RELS: &'static [OgOp] = &[
        Self::RelAbove,
        Self::RelBelow,
        Self::RelLeftOf,
        Self::RelRightOf,
        Self::RelInsideBbox,
        Self::RelInsideInterior,
        Self::RelOutsideBbox,
        Self::RelTouching,
        Self::RelSameColor,
        Self::RelSameShape,
        Self::RelAlignedH,
        Self::RelAlignedV,
        Self::RelLargerThan,
        Self::RelIsAnchor,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Objects4Conn => "extract 4-connected objects",
            Self::Objects8Conn => "extract 8-connected objects",
            Self::ObjectsMulticolor => "extract multicolor objects",
            Self::ObjectsByColor => "extract objects by color",
            Self::AnchorDivider => "divider anchor",
            Self::AnchorLargest => "largest anchor",
            Self::AnchorSmallest => "smallest anchor",
            Self::AnchorRarestColor => "rarest color anchor",
            Self::AnchorDominantColor => "dominant color anchor",
            Self::AnchorCentral => "central anchor",
            Self::AnchorHollow => "hollow anchor",
            Self::AnchorByColorLargest => "largest by-color anchor",
            Self::AnchorMulticolor => "multicolor template anchor",
            Self::IsHollow => "is hollow",
            Self::IsSolid => "is solid",
            Self::IsHorizontal => "is horizontal",
            Self::IsVertical => "is vertical",
            Self::IsSquare => "is square",
            Self::IsSinglePixel => "is single pixel",
            Self::IsDivider => "is divider",
            Self::TouchesBoundary => "touches boundary",
            Self::IsLargest => "is largest",
            Self::IsSmallest => "is smallest",
            Self::IsTopmost => "is topmost",
            Self::IsBottommost => "is bottommost",
            Self::IsLeftmost => "is leftmost",
            Self::IsRightmost => "is rightmost",
            Self::IsMostCentral => "is most central",
            Self::IsUniqueShape => "is unique shape",
            Self::IsRepeatedShape => "is repeated shape",
            Self::IsMostFreqColor => "is most frequent color",
            Self::IsLeastFreqColor => "is least frequent color",
            Self::HasColor => "has color",
            Self::RelAbove => "above",
            Self::RelBelow => "below",
            Self::RelLeftOf => "left of",
            Self::RelRightOf => "right of",
            Self::RelInsideBbox => "inside box",
            Self::RelOutsideBbox => "outside box",
            Self::RelTouching => "touching",
            Self::RelSameColor => "same color as",
            Self::RelSameShape => "same shape as",
            Self::RelAlignedH => "horizontally aligned with",
            Self::RelAlignedV => "vertically aligned with",
            Self::RelLargerThan => "larger than",
            Self::RelIsAnchor => "matches anchor",
            Self::ObjRecolor => "recolor object",
            Self::ObjFillInterior => "fill object interior",
            Self::ObjFillBbox => "fill object box",
            Self::ObjMarkCenter => "mark object center",
            Self::ObjExtractOutline => "extract object outline",
            Self::ObjExtractInterior => "extract object interior",
            Self::ObjFlipH => "flip object horizontally",
            Self::ObjFlipV => "flip object vertically",
            Self::ObjRot90 => "rotate object 90",
            Self::ObjCompleteSymH => "complete object h-symmetry",
            Self::ObjCompleteSymV => "complete object v-symmetry",
            Self::ObjSlideDir => "slide object",
            Self::ObjSlideToAnchor => "slide object to anchor",
            Self::ObjSlideToNearestBoundary => "slide object to boundary",
            Self::ObjExtendRayDir => "extend object ray",
            Self::ObjExtendFullDir => "extend object full direction",
            Self::ObjExtendCenterRayFarthest => "extend center ray to boundary",
            Self::ObjExtendRays4Dir => "extend object rays 4-way",
            Self::ObjExtendAxisH => "extend object horizontal axis",
            Self::ObjExtendAxisV => "extend object vertical axis",
            Self::RenderOnBg => "render objects on background",
            Self::RenderOntoGrid => "render objects onto grid",
            Self::ClearObjectsFromGrid => "clear objects from grid",
            Self::RenderKeepWithAnchor => "render objects with anchor",
            Self::CropObjectsTight => "crop objects tight",
            Self::CropObjectInteriorFromGrid => "crop object interior from grid",
            Self::ExtractColorSwatch => "extract color swatch",
            Self::CountToBar => "count objects to bar",
            Self::SortAndPackH => "sort objects horizontally",
            Self::SortAndPackV => "sort objects vertically",
            Self::ReorderObjectsInSlots => "reorder objects in slots",
            Self::StampTemplateAtTargets => "stamp template at targets",
            Self::SortObjects => "sort objects",
            Self::SortByAnchorColorOrder => "sort objects by anchor color order",
            Self::ListSlice => "slice object list",
            Self::GridEmptyBg => "empty background grid",
            Self::FoldPaintObj => "fold paint object",
            Self::FoldStackDir => "fold stack object",
            Self::FoldPackAfterPrev => "fold pack after previous",
            Self::FoldConnectToPrev => "fold connect to previous",
            Self::FoldRecolorByRankFromAnchor => "fold recolor by anchor rank",
            Self::FoldPropagateShiftStep => "fold propagate rank step",
            Self::PlaceInSlots => "place ordered objects in slots",
            Self::GridFlipH => "flip grid horizontally",
            Self::GridFlipV => "flip grid vertically",
            Self::GridRot90 => "rotate grid 90",
            Self::GridRot180 => "rotate grid 180",
            Self::GridRot270 => "rotate grid 270",
            Self::GridTranspose => "transpose grid",
            Self::GridCropFg => "crop foreground",
            Self::GridPadToOriginal => "pad to original",
            Self::GridTileH2 => "tile horizontally 2x",
            Self::GridTileV2 => "tile vertically 2x",
            Self::GridTile2x2 => "tile 2x2",
            Self::GridConcatH => "concat horizontally",
            Self::GridConcatV => "concat vertically",
            Self::GridCompleteSymH => "complete h-symmetry",
            Self::GridCompleteSymV => "complete v-symmetry",
            Self::GridCompleteSymRot180 => "complete rot180 symmetry",
            Self::GridGravityDir => "gravity shift",
            Self::GridRecolorColor => "recolor grid color",
            Self::GridOverlay => "overlay grids",
            Self::GridSubtract => "subtract grids",
            Self::GridMask => "mask grids",
            Self::GridExtractCenterCell => "extract center cell",
            Self::GridMarkCenter => "mark grid center",
            Self::GridCropAboveDivider => "crop above divider",
            Self::GridCropBelowDivider => "crop below divider",
            Self::GridFillEnclosed => "fill enclosed holes",
            Self::GridFillBbox => "fill bounding box",
            Self::GridOutlineFg => "extract outline",
            Self::GridInteriorFg => "extract interior",
            Self::GridOverlayOriginal => "overlay original",
            Self::GridOverlayOntoOriginal => "overlay onto original",
            Self::GridSubtractOriginal => "subtract original",
            Self::GridMaskOriginal => "mask original",
            Self::GridConnectCollinearH => "connect collinear horizontal",
            Self::GridConnectCollinearV => "connect collinear vertical",
            Self::GridDenoiseNeighbors => "denoise isolated pixels",
            Self::GridRecolorDominant => "recolor to dominant",
            Self::GridRecolorRarest => "recolor to rarest",
            Self::StampTemplateInTargetColor => "stamp template in target color",
            Self::ObjMirrorAcrossAnchor => "mirror object across anchor",
            Self::ReorderColorsInSlots => "reorder colors in slots",
            Self::IsRect => "is rectangle",
            Self::RelInsideInterior => "inside interior of",
            Self::ObjRecolorToAnchorColor => "recolor object to anchor color",
            Self::ObjMoveToGridCenter => "move object to grid center",
        }
    }
}

/// Registry mapping every [`OgOp`] to a named `ConceptId` in `AssociativeMemory`.
#[derive(Debug, Clone)]
pub struct ObjectGraphRegistry {
    pub op_to_cid: HashMap<OgOp, ConceptId>,
    pub cid_to_op: Arc<HashMap<ConceptId, OgOp>>,
}

fn og_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn og_unit_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut s = seed;
    let mut v = Vec::with_capacity(dim);
    let mut norm_sq = 0.0f32;
    for _ in 0..dim {
        let u = ((og_splitmix64(&mut s) >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        norm_sq += u * u;
        v.push(u);
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for x in &mut v {
        *x *= inv;
    }
    v
}

impl ObjectGraphRegistry {
    pub fn seed_into(mem: &mut AssociativeMemory, lang: &LanguageTag) -> Self {
        let dim = mem.dim();
        let mut op_to_cid = HashMap::with_capacity(OgOp::ALL.len());
        let mut cid_to_op = HashMap::with_capacity(OgOp::ALL.len());
        for (idx, &op) in OgOp::ALL.iter().enumerate() {
            let cid = mem
                .insert_concept(
                    neuroaxis_core::SemanticCategory::Action,
                    neuroaxis_core::PartOfSpeech::Verb,
                    None,
                    og_unit_vec(30_000 + idx as u64, dim),
                    None,
                    1,
                )
                .unwrap_or(ConceptId(30_000 + idx as u32));
            mem.bind_lexeme_hebbian(op.label(), lang.clone(), cid, 0.95);
            op_to_cid.insert(op, cid);
            cid_to_op.insert(cid, op);
        }
        Self {
            op_to_cid,
            cid_to_op: Arc::new(cid_to_op),
        }
    }

    pub fn from_existing(mem: &AssociativeMemory, lang: &LanguageTag) -> Option<Self> {
        let mut op_to_cid = HashMap::with_capacity(OgOp::ALL.len());
        let mut cid_to_op = HashMap::with_capacity(OgOp::ALL.len());
        for &op in OgOp::ALL {
            let cid = mem
                .lookup_lexeme(lang, op.label())?
                .iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))?
                .0;
            let canon = mem.canonical_id(cid);
            op_to_cid.insert(op, canon);
            cid_to_op.insert(canon, op);
        }
        Some(Self {
            op_to_cid,
            cid_to_op: Arc::new(cid_to_op),
        })
    }

    pub fn cid(&self, op: OgOp) -> ConceptId {
        self.op_to_cid.get(&op).copied().unwrap_or(ConceptId(0))
    }

    pub fn op(&self, cid: ConceptId) -> Option<OgOp> {
        self.cid_to_op.get(&cid).copied()
    }
}

/// Train-only constraint profile (`ARGA` `R-293`) — NEVER touches `task.test`, `task.group`, or `task.id`.
#[derive(Debug, Clone, Default)]
pub struct TaskConstraintProfile {
    pub all_same_dims: bool,
    pub all_smaller: bool,
    pub all_larger: bool,
    pub all_1x1: bool,
    pub all_height_1: bool,
    pub all_width_1: bool,
    pub all_1x_const_w: Option<usize>,
    pub all_const_h_x1: Option<usize>,
    pub inferred_new_colors: Vec<i64>,
    pub universal_new_colors: Vec<i64>,
    pub universal_in_colors: Vec<i64>,
    pub inferred_color_swap: Option<(i64, i64)>,
    pub has_divider_all_train: bool,
    pub has_hollow_all_train: bool,
    pub has_multicolor_anchor: bool,
    pub inferred_tile_h2: bool,
    pub inferred_tile_v2: bool,
    pub inferred_tile_2x2: bool,
    pub same_palette_count_drop: bool,
}

impl TaskConstraintProfile {
    pub fn from_train_pairs(train: &[GridPair]) -> Self {
        if train.is_empty() {
            return Self::default();
        }
        let mut all_same_dims = true;
        let mut all_smaller = true;
        let mut all_larger = true;
        let mut all_1x1 = true;
        let mut all_height_1 = true;
        let mut all_width_1 = true;
        let mut first_1x_w: Option<usize> = None;
        let mut all_1x_const = true;
        let mut first_h_x1: Option<usize> = None;
        let mut all_hx1_const = true;
        let mut inferred_tile_h2 = true;
        let mut inferred_tile_v2 = true;
        let mut inferred_tile_2x2 = true;
        let mut has_divider_all_train = true;
        let mut has_hollow_all_train = true;
        let mut has_multicolor_anchor = true;
        let mut new_color_votes: [usize; 10] = [0; 10];
        let mut in_color_votes: [usize; 10] = [0; 10];
        let mut swap_candidates: Option<HashSet<(u8, u8)>> = None;
        let mut palette_drop_all = true;

        for p in train {
            let ih = p.input.height;
            let iw = p.input.width;
            let oh = p.output.height;
            let ow = p.output.width;
            if (ih, iw) != (oh, ow) {
                all_same_dims = false;
            }
            if oh * ow >= ih * iw {
                all_smaller = false;
            }
            if oh * ow <= ih * iw {
                all_larger = false;
            }
            if oh != 1 || ow != 1 {
                all_1x1 = false;
            }
            if oh != 1 || ow < 1 {
                all_height_1 = false;
            }
            if ow != 1 || oh <= 1 {
                all_width_1 = false;
            }
            if oh == 1 {
                match first_1x_w {
                    None => first_1x_w = Some(ow),
                    Some(w) if w != ow => all_1x_const = false,
                    _ => {}
                }
            } else {
                all_1x_const = false;
            }
            if ow == 1 {
                match first_h_x1 {
                    None => first_h_x1 = Some(oh),
                    Some(h) if h != oh => all_hx1_const = false,
                    _ => {}
                }
            } else {
                all_hx1_const = false;
            }
            if oh != ih || ow != iw * 2 {
                inferred_tile_h2 = false;
            }
            if oh != ih * 2 || ow != iw {
                inferred_tile_v2 = false;
            }
            if oh != ih * 2 || ow != iw * 2 {
                inferred_tile_2x2 = false;
            }

            let bg = p.input.most_frequent_color();
            let ic = p.input.color_counts();
            let oc = p.output.color_counts();
            let in_fg_distinct = (0..10).filter(|&c| c as u8 != bg && ic[c] > 0).count();
            let out_fg_distinct = (0..10).filter(|&c| c as u8 != bg && oc[c] > 0).count();
            if out_fg_distinct >= in_fg_distinct {
                palette_drop_all = false;
            }
            for c in 0..10 {
                if c as u8 != bg && ic[c] > 0 {
                    in_color_votes[c] += 1;
                }
                if c as u8 != bg && oc[c] > ic[c] {
                    new_color_votes[c] += 1;
                }
            }
            if (ih, iw) == (oh, ow) {
                let mut pair_map: HashSet<(u8, u8)> = HashSet::new();
                for i in 0..p.input.cell_count() {
                    let a = p.input.cells[i];
                    let b = p.output.cells[i];
                    if a != b && a != bg && b != bg {
                        pair_map.insert((a, b));
                    }
                }
                swap_candidates = Some(match swap_candidates {
                    None => pair_map,
                    Some(prev) => prev.intersection(&pair_map).copied().collect(),
                });
            }

            let o4 = segment_grid(&p.input, bg, SegmentationMode::Conn4);
            let o8 = segment_grid(&p.input, bg, SegmentationMode::Conn8);
            let om = segment_grid(&p.input, bg, SegmentationMode::Multicolor4);
            if !o4.iter().any(|o| o.is_divider()) {
                has_divider_all_train = false;
            }
            if !o4.iter().any(|o| o.has_hole) && !o8.iter().any(|o| o.has_hole) {
                has_hollow_all_train = false;
            }
            if select_anchor(&om, OgOp::AnchorMulticolor).is_none() {
                has_multicolor_anchor = false;
            }
        }

        let mut new_colors: Vec<(usize, usize)> = new_color_votes
            .iter()
            .enumerate()
            .filter(|(_, &v)| v > 0)
            .map(|(c, &v)| (v, c))
            .collect();
        new_colors.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let universal_new_colors: Vec<i64> = new_colors
            .iter()
            .filter(|(v, _)| *v == train.len())
            .take(4)
            .map(|(_, c)| *c as i64)
            .collect();
        let universal_in_colors: Vec<i64> = (0..10)
            .filter(|&c| in_color_votes[c] == train.len())
            .map(|c| c as i64)
            .collect();
        let inferred_new_colors: Vec<i64> = new_colors
            .into_iter()
            .take(4)
            .map(|(_, c)| c as i64)
            .collect();

        let inferred_color_swap = swap_candidates
            .and_then(|s| s.into_iter().min())
            .map(|(a, b)| (a as i64, b as i64));

        Self {
            all_same_dims,
            all_smaller,
            all_larger,
            all_1x1,
            all_height_1,
            all_width_1,
            all_1x_const_w: if all_1x_const { first_1x_w } else { None },
            all_const_h_x1: if all_hx1_const { first_h_x1 } else { None },
            inferred_new_colors,
            universal_new_colors,
            universal_in_colors,
            inferred_color_swap,
            has_divider_all_train,
            has_hollow_all_train,
            has_multicolor_anchor,
            inferred_tile_h2,
            inferred_tile_v2,
            inferred_tile_2x2,
            same_palette_count_drop: palette_drop_all,
        }
    }
}

/// Arena-backed `ObjectGraphHost` implementing [`ProgramHost`] with memoized segmentation (`M129-2`).
#[derive(Debug, Default, Clone)]
pub struct ObjectGraphHost {
    pub grids: Vec<GridState>,
    pub objects: Vec<VisualObject>,
    pub seg_cache: HashMap<(u64, SegmentationMode), Vec<ConceptValue>>,
    pub cid_to_op: Arc<HashMap<ConceptId, OgOp>>,
}

impl ObjectGraphHost {
    pub fn from_registry(reg: &ObjectGraphRegistry) -> Self {
        Self {
            grids: Vec::new(),
            objects: Vec::new(),
            seg_cache: HashMap::new(),
            cid_to_op: Arc::clone(&reg.cid_to_op),
        }
    }

    pub fn reset(&mut self) {
        self.grids.clear();
        self.objects.clear();
        self.seg_cache.clear();
    }

    pub fn insert_grid(&mut self, state: GridState) -> ConceptValue {
        let id = self.grids.len() as u64;
        self.grids.push(state);
        ConceptValue::Handle {
            domain: "grid".to_string(),
            id,
        }
    }

    pub fn insert_object(&mut self, obj: VisualObject) -> ConceptValue {
        let id = self.objects.len() as u64;
        self.objects.push(obj);
        ConceptValue::Handle {
            domain: "obj".to_string(),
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

    pub fn get_obj(&self, v: &ConceptValue) -> Option<&VisualObject> {
        match v {
            ConceptValue::Handle { domain, id } if domain == "obj" => {
                self.objects.get(*id as usize)
            }
            _ => None,
        }
    }

    pub fn get_obj_list(&self, v: &ConceptValue) -> Option<Vec<VisualObject>> {
        match v {
            ConceptValue::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(self.get_obj(it)?.clone());
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn segmented_cached(&mut self, grid_val: &ConceptValue, mode: SegmentationMode) -> Option<Vec<VisualObject>> {
        let gid = match grid_val {
            ConceptValue::Handle { domain, id } if domain == "grid" => *id,
            _ => return None,
        };
        if let Some(handles) = self.seg_cache.get(&(gid, mode)) {
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                out.push(self.get_obj(h)?.clone());
            }
            return Some(out);
        }
        let st = self.grids.get(gid as usize)?.clone();
        let objs = segment_grid(&st.current, st.bg, mode);
        let handles: Vec<ConceptValue> = objs.iter().cloned().map(|o| self.insert_object(o)).collect();
        self.seg_cache.insert((gid, mode), handles);
        Some(objs)
    }
}

pub fn eval_context_objects(
    grid: &GridState,
    mode_hint: Option<SegmentationMode>,
) -> Vec<VisualObject> {
    let m = mode_hint.unwrap_or(SegmentationMode::Conn4);
    segment_grid(&grid.current, grid.bg, m)
}

pub fn anchor_seg_mode(op: OgOp) -> SegmentationMode {
    match op {
        OgOp::AnchorHollow => SegmentationMode::Conn8,
        OgOp::AnchorByColorLargest => SegmentationMode::ByColor,
        OgOp::AnchorMulticolor => SegmentationMode::Multicolor4,
        _ => SegmentationMode::Conn4,
    }
}

pub fn select_anchor(objs: &[VisualObject], op: OgOp) -> Option<VisualObject> {
    if objs.is_empty() {
        return None;
    }
    match op {
        OgOp::AnchorDivider => objs.iter().find(|o| o.is_divider()).cloned(),
        OgOp::AnchorLargest | OgOp::AnchorByColorLargest => {
            objs.iter().max_by_key(|o| o.area).cloned()
        }
        OgOp::AnchorSmallest => objs.iter().min_by_key(|o| o.area).cloned(),
        OgOp::AnchorHollow => objs.iter().find(|o| o.has_hole).cloned(),
        OgOp::AnchorMulticolor => {
            let mut cands: Vec<&VisualObject> = objs
                .iter()
                .filter(|o| {
                    if o.area <= 1 {
                        return false;
                    }
                    let colors: HashSet<u8> = o.cells.iter().map(|c| c.2).collect();
                    colors.len() >= 2
                })
                .collect();
            cands.sort_by_key(|o| (o.has_hole, o.area));
            cands.into_iter().next().cloned()
        }
        OgOp::AnchorCentral => {
            let gr = objs[0].grid_h as i64;
            let gc = objs[0].grid_w as i64;
            objs.iter()
                .min_by_key(|o| {
                    let dr = o.center_r2 as i64 - (gr - 1);
                    let dc = o.center_c2 as i64 - (gc - 1);
                    dr * dr + dc * dc
                })
                .cloned()
        }
        OgOp::AnchorDominantColor | OgOp::AnchorRarestColor => {
            let mut counts = [0usize; 10];
            for o in objs {
                if (o.primary_color as usize) < 10 {
                    counts[o.primary_color as usize] += o.area;
                }
            }
            if op == OgOp::AnchorDominantColor {
                let best_c = (0..10).max_by_key(|&c| counts[c])? as u8;
                objs.iter().find(|o| o.primary_color == best_c).cloned()
            } else {
                let best_c = (0..10)
                    .filter(|&c| counts[c] > 0)
                    .min_by_key(|&c| counts[c])? as u8;
                objs.iter().find(|o| o.primary_color == best_c).cloned()
            }
        }
        _ => None,
    }
}

pub fn eval_unary_pred(op: OgOp, obj: &VisualObject) -> bool {
    match op {
        OgOp::IsHollow => obj.has_hole,
        OgOp::IsSolid => !obj.has_hole,
        OgOp::IsHorizontal => obj.bbox_w() > obj.bbox_h(),
        OgOp::IsVertical => obj.bbox_h() > obj.bbox_w(),
        OgOp::IsSquare => obj.bbox_h() == obj.bbox_w() && obj.area >= 4,
        OgOp::IsRect => obj.is_rect,
        OgOp::IsSinglePixel => obj.area == 1,
        OgOp::IsDivider => obj.is_divider(),
        OgOp::TouchesBoundary => obj.touches_boundary(),
        _ => false,
    }
}

pub fn eval_context_pred(op: OgOp, obj: &VisualObject, all: &[VisualObject]) -> bool {
    if all.is_empty() {
        return false;
    }
    match op {
        OgOp::IsLargest => {
            let max_a = all.iter().map(|o| o.area).max().unwrap_or(0);
            obj.area == max_a
        }
        OgOp::IsSmallest => {
            let min_a = all.iter().map(|o| o.area).min().unwrap_or(usize::MAX);
            obj.area == min_a
        }
        OgOp::IsTopmost => {
            let min_r = all.iter().map(|o| o.bbox.0).min().unwrap_or(usize::MAX);
            obj.bbox.0 == min_r
        }
        OgOp::IsBottommost => {
            let max_r = all.iter().map(|o| o.bbox.1).max().unwrap_or(0);
            obj.bbox.1 == max_r
        }
        OgOp::IsLeftmost => {
            let min_c = all.iter().map(|o| o.bbox.2).min().unwrap_or(usize::MAX);
            obj.bbox.2 == min_c
        }
        OgOp::IsRightmost => {
            let max_c = all.iter().map(|o| o.bbox.3).max().unwrap_or(0);
            obj.bbox.3 == max_c
        }
        OgOp::IsMostCentral => {
            let gr = obj.grid_h as i64;
            let gc = obj.grid_w as i64;
            let dist = |o: &VisualObject| {
                let dr = o.center_r2 as i64 - (gr - 1);
                let dc = o.center_c2 as i64 - (gc - 1);
                dr * dr + dc * dc
            };
            let min_d = all.iter().map(dist).min().unwrap_or(i64::MAX);
            dist(obj) == min_d
        }
        OgOp::IsUniqueShape => {
            all.iter().filter(|o| o.shape_sig == obj.shape_sig).count() == 1
        }
        OgOp::IsRepeatedShape => {
            all.iter().filter(|o| o.shape_sig == obj.shape_sig).count() >= 2
        }
        OgOp::IsMostFreqColor => {
            let mut counts = [0usize; 10];
            for o in all {
                if (o.primary_color as usize) < 10 {
                    counts[o.primary_color as usize] += o.area;
                }
            }
            let max_cnt = counts.iter().copied().max().unwrap_or(0);
            (obj.primary_color as usize) < 10 && counts[obj.primary_color as usize] == max_cnt
        }
        OgOp::IsLeastFreqColor => {
            let mut counts = [0usize; 10];
            for o in all {
                if (o.primary_color as usize) < 10 {
                    counts[o.primary_color as usize] += o.area;
                }
            }
            let min_cnt = counts
                .iter()
                .copied()
                .filter(|&c| c > 0)
                .min()
                .unwrap_or(0);
            (obj.primary_color as usize) < 10 && counts[obj.primary_color as usize] == min_cnt
        }
        _ => eval_unary_pred(op, obj),
    }
}

pub fn eval_binary_rel(op: OgOp, a: &VisualObject, b: &VisualObject) -> bool {
    match op {
        OgOp::RelAbove => a.bbox.1 < b.bbox.0 || a.center_r2 < b.center_r2 && a != b && a.bbox.0 < b.bbox.0,
        OgOp::RelBelow => a.bbox.0 > b.bbox.1 || a.center_r2 > b.center_r2 && a != b && a.bbox.1 > b.bbox.1,
        OgOp::RelLeftOf => a.bbox.3 < b.bbox.2 || a.center_c2 < b.center_c2 && a != b && a.bbox.2 < b.bbox.2,
        OgOp::RelRightOf => a.bbox.2 > b.bbox.3 || a.center_c2 > b.center_c2 && a != b && a.bbox.3 > b.bbox.3,
        OgOp::RelInsideBbox => b.bbox_contains(a),
        OgOp::RelInsideInterior => {
            if a == b {
                false
            } else {
                let interior = b.interior_cells();
                if interior.is_empty() {
                    false
                } else {
                    let iset: HashSet<(usize, usize)> = interior.into_iter().collect();
                    a.cells.iter().all(|&(r, c, _)| iset.contains(&(r, c)))
                }
            }
        }
        OgOp::RelOutsideBbox => !b.bbox_contains(a) && a != b,
        OgOp::RelTouching => a != b && a.cells_touching(b),
        OgOp::RelSameColor => a.primary_color == b.primary_color,
        OgOp::RelSameShape => a.shape_sig == b.shape_sig,
        OgOp::RelAlignedH => a.bbox.0 <= b.bbox.1 && b.bbox.0 <= a.bbox.1,
        OgOp::RelAlignedV => a.bbox.2 <= b.bbox.3 && b.bbox.2 <= a.bbox.3,
        OgOp::RelLargerThan => a.area > b.area,
        OgOp::RelIsAnchor => a == b,
        _ => false,
    }
}

pub fn transform_object(
    op: OgOp,
    obj: &VisualObject,
    base_grid: Option<&GridState>,
    anchor: Option<&VisualObject>,
    param: i64,
) -> Option<VisualObject> {
    let col = if (0..=9).contains(&param) {
        param as u8
    } else {
        obj.primary_color
    };
    let h = obj.grid_h;
    let w = obj.grid_w;
    let bg = obj.bg;
    match op {
        OgOp::ObjRecolor => {
            let cells = obj.cells.iter().map(|&(r, c, _)| (r, c, col)).collect();
            VisualObject::from_cells(cells, h, w, bg)
        }
        OgOp::ObjRecolorToAnchorColor => {
            let a = anchor?;
            let cells = obj
                .cells
                .iter()
                .map(|&(r, c, _)| (r, c, a.primary_color))
                .collect();
            VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
        }
        OgOp::ObjMoveToGridCenter => {
            let target_r = (h.saturating_sub(obj.bbox_h())) / 2;
            let target_c = (w.saturating_sub(obj.bbox_w())) / 2;
            let dr = target_r as isize - obj.bbox.0 as isize;
            let dc = target_c as isize - obj.bbox.2 as isize;
            let cells: Vec<(usize, usize, u8)> = obj
                .cells
                .iter()
                .map(|&(r, c, cl)| {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nc >= 0 && (nr as usize) < h && (nc as usize) < w {
                        Some((nr as usize, nc as usize, cl))
                    } else {
                        None
                    }
                })
                .collect::<Option<Vec<_>>>()?;
            VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
        }
        OgOp::ObjFillInterior => {
            let mut cells = obj.cells.clone();
            for (r, c) in obj.interior_cells() {
                cells.push((r, c, col));
            }
            VisualObject::from_cells(cells, h, w, bg)
        }
        OgOp::ObjFillBbox => {
            let mut cells = Vec::with_capacity(obj.bbox_h() * obj.bbox_w());
            for r in obj.bbox.0..=obj.bbox.1 {
                for c in obj.bbox.2..=obj.bbox.3 {
                    cells.push((r, c, col));
                }
            }
            VisualObject::from_cells(cells, h, w, bg)
        }
        OgOp::ObjMarkCenter => {
            let mut cells = obj.cells.clone();
            let ((r0, r1, c0, c1), mark_col) = if param == -2 || (10..=19).contains(&param) {
                let mc = if (10..=19).contains(&param) {
                    (param - 10) as u8
                } else {
                    obj.primary_color
                };
                let int = obj.interior_cells();
                if !int.is_empty() {
                    let min_r = int.iter().map(|p| p.0).min().unwrap_or(obj.bbox.0);
                    let max_r = int.iter().map(|p| p.0).max().unwrap_or(obj.bbox.1);
                    let min_c = int.iter().map(|p| p.1).min().unwrap_or(obj.bbox.2);
                    let max_c = int.iter().map(|p| p.1).max().unwrap_or(obj.bbox.3);
                    (
                        (
                            (min_r + max_r) / 2,
                            (min_r + max_r).div_ceil(2),
                            (min_c + max_c) / 2,
                            (min_c + max_c).div_ceil(2),
                        ),
                        mc,
                    )
                } else {
                    (
                        (
                            (obj.bbox.0 + obj.bbox.1) / 2,
                            (obj.bbox.0 + obj.bbox.1).div_ceil(2),
                            (obj.bbox.2 + obj.bbox.3) / 2,
                            (obj.bbox.2 + obj.bbox.3).div_ceil(2),
                        ),
                        mc,
                    )
                }
            } else {
                (
                    (
                        (obj.bbox.0 + obj.bbox.1) / 2,
                        (obj.bbox.0 + obj.bbox.1).div_ceil(2),
                        (obj.bbox.2 + obj.bbox.3) / 2,
                        (obj.bbox.2 + obj.bbox.3).div_ceil(2),
                    ),
                    col,
                )
            };
            for cr in r0..=r1 {
                for cc in c0..=c1 {
                    if cr < h && cc < w {
                        if let Some(pos) = cells.iter().position(|&(r, c, _)| r == cr && c == cc) {
                            cells[pos].2 = mark_col;
                        } else {
                            cells.push((cr, cc, mark_col));
                        }
                    }
                }
            }
            VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
        }
        OgOp::ObjExtractOutline => {
            let set: HashSet<(usize, usize)> = obj.cells.iter().map(|&(r, c, _)| (r, c)).collect();
            let cells: Vec<(usize, usize, u8)> = obj
                .cells
                .iter()
                .copied()
                .filter(|&(r, c, _)| {
                    r == 0
                        || c == 0
                        || r + 1 >= h
                        || c + 1 >= w
                        || !set.contains(&(r - 1, c))
                        || !set.contains(&(r + 1, c))
                        || !set.contains(&(r, c - 1))
                        || !set.contains(&(r, c + 1))
                })
                .collect();
            if cells.is_empty() {
                Some(obj.clone())
            } else {
                VisualObject::from_cells(cells, h, w, bg)
            }
        }
        OgOp::ObjExtractInterior => {
            let int = obj.interior_cells();
            if int.is_empty() {
                return None;
            }
            let cells = int.into_iter().map(|(r, c)| (r, c, col)).collect();
            VisualObject::from_cells(cells, h, w, bg)
        }
        OgOp::ObjFlipH => {
            let (min_c, max_c) = (obj.bbox.2, obj.bbox.3);
            let cells = obj
                .cells
                .iter()
                .map(|&(r, c, cl)| (r, min_c + (max_c - c), cl))
                .collect();
            VisualObject::from_cells(cells, h, w, bg)
        }
        OgOp::ObjFlipV => {
            let (min_r, max_r) = (obj.bbox.0, obj.bbox.1);
            let cells = obj
                .cells
                .iter()
                .map(|&(r, c, cl)| (min_r + (max_r - r), c, cl))
                .collect();
            VisualObject::from_cells(cells, h, w, bg)
        }
        OgOp::ObjRot90 => {
            let (min_r, _, min_c, _) = obj.bbox;
            let bh = obj.bbox_h();
            let cells: Vec<(usize, usize, u8)> = obj
                .cells
                .iter()
                .filter_map(|&(r, c, cl)| {
                    let nr = min_r + (c - min_c);
                    let nc = min_c + (bh - 1 - (r - min_r));
                    if nr < h && nc < w {
                        Some((nr, nc, cl))
                    } else {
                        None
                    }
                })
                .collect();
            VisualObject::from_cells(cells, h, w, bg)
        }
        OgOp::ObjCompleteSymH => {
            let (min_c, max_c) = (obj.bbox.2, obj.bbox.3);
            let mut map: HashMap<(usize, usize), u8> =
                obj.cells.iter().map(|&(r, c, cl)| ((r, c), cl)).collect();
            for &(r, c, cl) in &obj.cells {
                let mc = min_c + (max_c - c);
                map.entry((r, mc)).or_insert(cl);
            }
            let cells = map.into_iter().map(|((r, c), cl)| (r, c, cl)).collect();
            VisualObject::from_cells(cells, h, w, bg)
        }
        OgOp::ObjCompleteSymV => {
            let (min_r, max_r) = (obj.bbox.0, obj.bbox.1);
            let mut map: HashMap<(usize, usize), u8> =
                obj.cells.iter().map(|&(r, c, cl)| ((r, c), cl)).collect();
            for &(r, c, cl) in &obj.cells {
                let mr = min_r + (max_r - r);
                map.entry((mr, c)).or_insert(cl);
            }
            let cells = map.into_iter().map(|((r, c), cl)| (r, c, cl)).collect();
            VisualObject::from_cells(cells, h, w, bg)
        }
        OgOp::ObjSlideDir => {
            let unobstructed = (4..=7).contains(&param);
            let dir_idx = param.rem_euclid(4);
            let (dr, dc): (isize, isize) = match dir_idx {
                0 => (-1, 0), // up
                1 => (1, 0),  // down
                2 => (0, -1), // left
                _ => (0, 1),  // right
            };
            if unobstructed {
                let shift = match dir_idx {
                    0 => -(obj.bbox.0 as isize),
                    1 => h.saturating_sub(1 + obj.bbox.1) as isize,
                    2 => -(obj.bbox.2 as isize),
                    _ => w.saturating_sub(1 + obj.bbox.3) as isize,
                };
                let (sr, sc) = (dr * shift.abs(), dc * shift.abs());
                let cells = obj
                    .cells
                    .iter()
                    .map(|&(r, c, cl)| {
                        ((r as isize + sr) as usize, (c as isize + sc) as usize, cl)
                    })
                    .collect();
                VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
            } else {
                let g = &base_grid?.current;
                slide_object_rigid(obj, g, bg, dr, dc)
            }
        }
        OgOp::ObjSlideToAnchor => {
            let g = &base_grid?.current;
            let a = anchor?;
            if obj == a {
                return Some(obj.clone());
            }
            let dr = (a.center_r2 as isize) - (obj.center_r2 as isize);
            let dc = (a.center_c2 as isize) - (obj.center_c2 as isize);
            let (step_r, step_c) = if dr.abs() >= dc.abs() {
                (dr.signum(), 0)
            } else {
                (0, dc.signum())
            };
            slide_object_rigid(obj, g, bg, step_r, step_c)
        }
        OgOp::ObjMirrorAcrossAnchor => {
            let a = anchor?;
            if obj == a {
                return Some(obj.clone());
            }
            let ar2 = a.center_r2 as isize;
            let ac2 = a.center_c2 as isize;
            let cells: Vec<(usize, usize, u8)> = obj
                .cells
                .iter()
                .filter_map(|&(r, c, cl)| {
                    let (nr, nc) = if a.is_divider_h || a.bbox_w() > a.bbox_h() * 2 {
                        (ar2 - (r as isize), c as isize)
                    } else if a.is_divider_v || a.bbox_h() > a.bbox_w() * 2 {
                        (r as isize, ac2 - (c as isize))
                    } else {
                        (ar2 - (r as isize), ac2 - (c as isize))
                    };
                    if nr >= 0 && nc >= 0 && (nr as usize) < h && (nc as usize) < w {
                        Some((nr as usize, nc as usize, cl))
                    } else {
                        None
                    }
                })
                .collect();
            VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
        }
        OgOp::ObjSlideToNearestBoundary => {
            let d_top = obj.bbox.0;
            let d_bot = h.saturating_sub(1 + obj.bbox.1);
            let d_left = obj.bbox.2;
            let d_right = w.saturating_sub(1 + obj.bbox.3);
            let min_d = d_top.min(d_bot).min(d_left).min(d_right);
            let (step_r, step_c): (isize, isize) = if min_d == d_top {
                (-1, 0)
            } else if min_d == d_bot {
                (1, 0)
            } else if min_d == d_left {
                (0, -1)
            } else {
                (0, 1)
            };
            if let Some(bg_st) = base_grid {
                slide_object_rigid(obj, &bg_st.current, bg, step_r, step_c)
            } else {
                let (dr, dc) = (step_r * min_d as isize, step_c * min_d as isize);
                let cells = obj
                    .cells
                    .iter()
                    .map(|&(r, c, cl)| ((r as isize + dr) as usize, (c as isize + dc) as usize, cl))
                    .collect();
                VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
            }
        }
        OgOp::ObjExtendRayDir => {
            let (dr, dc): (isize, isize) = match param {
                0 => (-1, 0),
                1 => (1, 0),
                2 => (0, -1),
                _ => (0, 1),
            };
            let self_set: HashSet<(usize, usize)> =
                obj.cells.iter().map(|&(r, c, _)| (r, c)).collect();
            let mut map: HashMap<(usize, usize), u8> =
                obj.cells.iter().map(|&(r, c, cl)| ((r, c), cl)).collect();
            let (cr, cc) = obj.center_cell();
            let mut r = cr as isize;
            let mut c = cc as isize;
            while r >= 0 && c >= 0 && (r as usize) < h && (c as usize) < w {
                let ur = r as usize;
                let uc = c as usize;
                if !self_set.contains(&(ur, uc))
                    && base_grid.is_some_and(|st| st.current.cells[ur * w + uc] != bg)
                {
                    break;
                }
                map.entry((ur, uc)).or_insert(obj.primary_color);
                r += dr;
                c += dc;
            }
            let cells = map.into_iter().map(|((r, c), cl)| (r, c, cl)).collect();
            VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
        }
        OgOp::ObjExtendFullDir => {
            let (dr, dc): (isize, isize) = match param {
                0 => (-1, 0),
                1 => (1, 0),
                2 => (0, -1),
                _ => (0, 1),
            };
            let self_set: HashSet<(usize, usize)> =
                obj.cells.iter().map(|&(r, c, _)| (r, c)).collect();
            let mut map: HashMap<(usize, usize), u8> =
                obj.cells.iter().map(|&(r, c, cl)| ((r, c), cl)).collect();
            for &(sr, sc, scol) in &obj.cells {
                let mut r = sr as isize + dr;
                let mut c = sc as isize + dc;
                while r >= 0 && c >= 0 && (r as usize) < h && (c as usize) < w {
                    let ur = r as usize;
                    let uc = c as usize;
                    if !self_set.contains(&(ur, uc))
                        && base_grid.is_some_and(|st| st.current.cells[ur * w + uc] != bg)
                    {
                        break;
                    }
                    map.entry((ur, uc)).or_insert(scol);
                    r += dr;
                    c += dc;
                }
            }
            let cells = map.into_iter().map(|((r, c), cl)| (r, c, cl)).collect();
            VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
        }
        OgOp::ObjExtendCenterRayFarthest => {
            let d_top = obj.bbox.0;
            let d_bot = h.saturating_sub(1 + obj.bbox.1);
            let d_left = obj.bbox.2;
            let d_right = w.saturating_sub(1 + obj.bbox.3);
            let max_d = d_top.max(d_bot).max(d_left).max(d_right);
            let (dr, dc): (isize, isize) = if max_d == d_right {
                (0, 1)
            } else if max_d == d_left {
                (0, -1)
            } else if max_d == d_bot {
                (1, 0)
            } else {
                (-1, 0)
            };
            let self_set: HashSet<(usize, usize)> =
                obj.cells.iter().map(|&(r, c, _)| (r, c)).collect();
            let mut map: HashMap<(usize, usize), u8> =
                obj.cells.iter().map(|&(r, c, cl)| ((r, c), cl)).collect();
            let (cr, cc) = obj.center_cell();
            let mut r = cr as isize;
            let mut c = cc as isize;
            while r >= 0 && c >= 0 && (r as usize) < h && (c as usize) < w {
                let ur = r as usize;
                let uc = c as usize;
                if !self_set.contains(&(ur, uc))
                    && base_grid.is_some_and(|st| st.current.cells[ur * w + uc] != bg)
                {
                    break;
                }
                map.entry((ur, uc)).or_insert(obj.primary_color);
                r += dr;
                c += dc;
            }
            let cells = map.into_iter().map(|((r, c), cl)| (r, c, cl)).collect();
            VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
        }
        OgOp::ObjExtendRays4Dir | OgOp::ObjExtendAxisH | OgOp::ObjExtendAxisV => {
            let dirs: &[(isize, isize)] = match op {
                OgOp::ObjExtendAxisH => &[(0, -1), (0, 1)],
                OgOp::ObjExtendAxisV => &[(-1, 0), (1, 0)],
                _ => &[(-1, 0), (1, 0), (0, -1), (0, 1)],
            };
            let self_set: HashSet<(usize, usize)> =
                obj.cells.iter().map(|&(r, c, _)| (r, c)).collect();
            let mut map: HashMap<(usize, usize), u8> =
                obj.cells.iter().map(|&(r, c, cl)| ((r, c), cl)).collect();
            let (cr, cc) = obj.center_cell();
            for &(dr, dc) in dirs {
                let mut r = cr as isize;
                let mut c = cc as isize;
                while r >= 0 && c >= 0 && (r as usize) < h && (c as usize) < w {
                    let ur = r as usize;
                    let uc = c as usize;
                    if !self_set.contains(&(ur, uc))
                        && base_grid.is_some_and(|st| st.current.cells[ur * w + uc] != bg)
                    {
                        break;
                    }
                    map.entry((ur, uc)).or_insert(obj.primary_color);
                    r += dr;
                    c += dc;
                }
            }
            let cells = map.into_iter().map(|((r, c), cl)| (r, c, cl)).collect();
            VisualObject::from_cells_with_mode(cells, h, w, bg, obj.seg_mode)
        }
        _ => None,
    }
}

fn slide_object_rigid(
    obj: &VisualObject,
    g: &Grid,
    bg: u8,
    dr: isize,
    dc: isize,
) -> Option<VisualObject> {
    if dr == 0 && dc == 0 {
        return Some(obj.clone());
    }
    let self_set: HashSet<(usize, usize)> = obj.cells.iter().map(|&(r, c, _)| (r, c)).collect();
    let mut step = 0isize;
    loop {
        let next_step = step + 1;
        let mut ok = true;
        for &(r, c, _) in &obj.cells {
            let nr = r as isize + dr * next_step;
            let nc = c as isize + dc * next_step;
            if nr < 0 || nc < 0 || (nr as usize) >= g.height || (nc as usize) >= g.width {
                ok = false;
                break;
            }
            let ur = nr as usize;
            let uc = nc as usize;
            if !self_set.contains(&(ur, uc)) && g.cells[ur * g.width + uc] != bg {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
        step = next_step;
        if step > MAX_GRID_DIM as isize {
            break;
        }
    }
    let cells = obj
        .cells
        .iter()
        .map(|&(r, c, cl)| {
            (
                (r as isize + dr * step) as usize,
                (c as isize + dc * step) as usize,
                cl,
            )
        })
        .collect();
    VisualObject::from_cells(cells, obj.grid_h, obj.grid_w, bg)
}

pub fn render_objects_op(
    op: OgOp,
    base: &GridState,
    objs: &[VisualObject],
    anchor: Option<&VisualObject>,
    param1: i64,
    param2: i64,
) -> Option<GridState> {
    let h = base.current.height;
    let w = base.current.width;
    let bg = base.bg;
    let mut out = base.clone();
    match op {
        OgOp::RenderOnBg => {
            let mut g = Grid::filled(h, w, bg)?;
            for o in objs {
                for &(r, c, cl) in &o.cells {
                    g.set(r, c, cl);
                }
            }
            out.current = g;
            Some(out)
        }
        OgOp::RenderOntoGrid => {
            let mut g = base.current.clone();
            for o in objs {
                for &(r, c, cl) in &o.cells {
                    g.set(r, c, cl);
                }
            }
            out.current = g;
            Some(out)
        }
        OgOp::ClearObjectsFromGrid => {
            let mut g = base.current.clone();
            for o in objs {
                for &(r, c, _) in &o.cells {
                    g.set(r, c, bg);
                }
            }
            out.current = g;
            Some(out)
        }
        OgOp::RenderKeepWithAnchor => {
            let mut g = Grid::filled(h, w, bg)?;
            if let Some(a) = anchor {
                for &(r, c, cl) in &a.cells {
                    g.set(r, c, cl);
                }
            }
            for o in objs {
                for &(r, c, cl) in &o.cells {
                    g.set(r, c, cl);
                }
            }
            out.current = g;
            Some(out)
        }
        OgOp::CropObjectsTight => {
            if objs.is_empty() {
                return None;
            }
            let min_r = objs.iter().map(|o| o.bbox.0).min()?;
            let max_r = objs.iter().map(|o| o.bbox.1).max()?;
            let min_c = objs.iter().map(|o| o.bbox.2).min()?;
            let max_c = objs.iter().map(|o| o.bbox.3).max()?;
            let nh = max_r - min_r + 1;
            let nw = max_c - min_c + 1;
            let mut g = Grid::filled(nh, nw, bg)?;
            for o in objs {
                for &(r, c, cl) in &o.cells {
                    g.set(r - min_r, c - min_c, cl);
                }
            }
            out.current = g;
            Some(out)
        }
        OgOp::CropObjectInteriorFromGrid => {
            let mut cells: Vec<(usize, usize)> = Vec::new();
            for o in objs {
                let ic = o.interior_cells();
                if !ic.is_empty() {
                    cells.extend(ic);
                }
            }
            if cells.is_empty() {
                return None;
            }
            let min_r = cells.iter().map(|p| p.0).min()?;
            let max_r = cells.iter().map(|p| p.0).max()?;
            let min_c = cells.iter().map(|p| p.1).min()?;
            let max_c = cells.iter().map(|p| p.1).max()?;
            let nh = max_r - min_r + 1;
            let nw = max_c - min_c + 1;
            if nh == 0 || nw == 0 || nh > MAX_GRID_DIM || nw > MAX_GRID_DIM {
                return None;
            }
            let mut g = Grid::filled(nh, nw, bg)?;
            for r in min_r..=max_r {
                for c in min_c..=max_c {
                    if let Some(col) = base.current.get(r, c) {
                        g.set(r - min_r, c - min_c, col);
                    }
                }
            }
            out.current = g;
            Some(out)
        }
        OgOp::ExtractColorSwatch => {
            let first = objs.first()?;
            let g = Grid::filled(1, 1, first.primary_color)?;
            out.current = g;
            Some(out)
        }
        OgOp::CountToBar => {
            let cnt = objs.len();
            let bar_w = if param2 > 0 {
                (param2 as usize).min(MAX_GRID_DIM)
            } else {
                cnt.clamp(1, MAX_GRID_DIM)
            };
            let fill_c = if (0..=9).contains(&param1) {
                param1 as u8
            } else {
                base.current.dominant_fg_color(bg).unwrap_or(1)
            };
            let mut g = Grid::filled(1, bar_w, bg)?;
            for c in 0..cnt.min(bar_w) {
                g.set(0, c, fill_c);
            }
            out.current = g;
            Some(out)
        }
        OgOp::SortAndPackH | OgOp::SortAndPackV => {
            if objs.is_empty() {
                return None;
            }
            // M129f: modes 8..=11 pack `objs` in-place on the original canvas, preserving
            // unmoved anchors/dividers (same dims, no silent clipping).
            if (8..=11).contains(&param1) {
                let gap = if matches!(param1, 9 | 11) { 0usize } else { 1usize };
                let far_align = matches!(param1, 10 | 11);
                let min_r = objs.iter().map(|o| o.bbox.0).min()?;
                let max_r = objs.iter().map(|o| o.bbox.1).max()?;
                let min_c = objs.iter().map(|o| o.bbox.2).min()?;
                let max_c = objs.iter().map(|o| o.bbox.3).max()?;
                let mut g = base.current.clone();
                for o in objs {
                    for &(r, c, _) in &o.cells {
                        g.set(r, c, bg);
                    }
                }
                if op == OgOp::SortAndPackH {
                    let mut cursor = min_c;
                    for o in objs {
                        if cursor + o.bbox_w() > w {
                            return None;
                        }
                        let r_off = if far_align {
                            (max_r + 1).saturating_sub(o.bbox_h())
                        } else {
                            min_r
                        };
                        for &(r, c, cl) in &o.cells {
                            g.set(r_off + (r - o.bbox.0), cursor + (c - o.bbox.2), cl);
                        }
                        cursor += o.bbox_w() + gap;
                    }
                } else {
                    let mut cursor = min_r;
                    for o in objs {
                        if cursor + o.bbox_h() > h {
                            return None;
                        }
                        let c_off = if far_align {
                            (max_c + 1).saturating_sub(o.bbox_w())
                        } else {
                            min_c
                        };
                        for &(r, c, cl) in &o.cells {
                            g.set(cursor + (r - o.bbox.0), c_off + (c - o.bbox.2), cl);
                        }
                        cursor += o.bbox_h() + gap;
                    }
                }
                out.current = g;
                return Some(out);
            }
            let preserve_order = (4..=7).contains(&param1);
            let gap = if matches!(param1, 5 | 7 | 12 | 13 | 14) {
                0usize
            } else {
                1usize
            };
            let far_align = matches!(param1, 6 | 7);
            let mut sorted: Vec<&VisualObject> = objs.iter().collect();
            if !preserve_order {
                match param1 {
                    0 | 12 => sorted.sort_by_key(|o| o.area),
                    1 | 13 => sorted.sort_by_key(|o| std::cmp::Reverse(o.area)),
                    2 | 14 => sorted.sort_by_key(|o| o.primary_color),
                    _ => sorted.sort_by_key(|o| (o.bbox.0, o.bbox.2)),
                }
            }
            if op == OgOp::SortAndPackH {
                let nh = sorted.iter().map(|o| o.bbox_h()).max().unwrap_or(1);
                let nw: usize = sorted.iter().map(|o| o.bbox_w()).sum::<usize>()
                    + sorted.len().saturating_sub(1) * gap;
                if nh == 0 || nw == 0 || nh > MAX_GRID_DIM || nw > MAX_GRID_DIM {
                    return None;
                }
                let mut g = Grid::filled(nh, nw, bg)?;
                let mut cursor = 0usize;
                for o in sorted {
                    let r_off = if far_align {
                        nh.saturating_sub(o.bbox_h())
                    } else {
                        0
                    };
                    for &(r, c, cl) in &o.cells {
                        g.set(r_off + (r - o.bbox.0), cursor + (c - o.bbox.2), cl);
                    }
                    cursor += o.bbox_w() + gap;
                }
                out.current = g;
            } else {
                let nw = sorted.iter().map(|o| o.bbox_w()).max().unwrap_or(1);
                let nh: usize = sorted.iter().map(|o| o.bbox_h()).sum::<usize>()
                    + sorted.len().saturating_sub(1) * gap;
                if nh == 0 || nw == 0 || nh > MAX_GRID_DIM || nw > MAX_GRID_DIM {
                    return None;
                }
                let mut g = Grid::filled(nh, nw, bg)?;
                let mut cursor = 0usize;
                for o in sorted {
                    let c_off = if far_align {
                        nw.saturating_sub(o.bbox_w())
                    } else {
                        0
                    };
                    for &(r, c, cl) in &o.cells {
                        g.set(cursor + (r - o.bbox.0), c_off + (c - o.bbox.2), cl);
                    }
                    cursor += o.bbox_h() + gap;
                }
                out.current = g;
            }
            Some(out)
        }
        OgOp::ReorderObjectsInSlots => {
            if objs.len() < 2 {
                return None;
            }
            let mut slot_centers: Vec<(usize, usize)> =
                objs.iter().map(|o| o.center_cell()).collect();
            let min_r = slot_centers.iter().map(|s| s.0).min()?;
            let max_r = slot_centers.iter().map(|s| s.0).max()?;
            let min_c = slot_centers.iter().map(|s| s.1).min()?;
            let max_c = slot_centers.iter().map(|s| s.1).max()?;
            let horiz_spread = max_c.saturating_sub(min_c) >= max_r.saturating_sub(min_r);
            if horiz_spread {
                slot_centers.sort_by_key(|&(r, c)| (c, r));
            } else {
                slot_centers.sort_by_key(|&(r, c)| (r, c));
            }
            let mut sorted: Vec<&VisualObject> = objs.iter().collect();
            match param1 {
                0 => sorted.sort_by_key(|o| (o.area, o.primary_color)),
                1 => sorted.sort_by_key(|o| (std::cmp::Reverse(o.area), o.primary_color)),
                2 => sorted.sort_by_key(|o| (o.primary_color, o.area)),
                _ => sorted.sort_by_key(|o| (!o.has_hole, o.area)),
            }
            let mut g = Grid::filled(h, w, bg)?;
            for (o, &(tr, tc)) in sorted.iter().zip(slot_centers.iter()) {
                let (ocr, occ) = o.center_cell();
                for &(r, c, cl) in &o.cells {
                    let nr = tr as isize + (r as isize - ocr as isize);
                    let nc = tc as isize + (c as isize - occ as isize);
                    if nr >= 0 && nc >= 0 && (nr as usize) < h && (nc as usize) < w {
                        g.set(nr as usize, nc as usize, cl);
                    }
                }
            }
            out.current = g;
            Some(out)
        }
        OgOp::StampTemplateAtTargets | OgOp::StampTemplateInTargetColor => {
            let tpl = anchor?;
            let (tcr, tcc) = tpl.center_cell();
            let mut g = base.current.clone();
            let use_target_color = op == OgOp::StampTemplateInTargetColor;
            let tpl_multicolor = tpl.cells.iter().any(|&(_, _, c)| c != tpl.primary_color);
            for t in objs {
                if t == tpl
                    || t.cells.iter().any(|&(r, c, _)| {
                        tpl.cells.iter().any(|&(tr, tc, _)| r == tr && c == tc)
                    })
                {
                    continue;
                }
                // Keypoint alignment for multicolor templates: if target is small (<= 4 cells)
                // and template has a unique cell matching target's primary color, align on it.
                let (anc_r, anc_c) = if tpl_multicolor && t.cells.len() <= 4 {
                    let mut matches = tpl
                        .cells
                        .iter()
                        .filter(|&&(_, _, cl)| cl == t.primary_color);
                    match (matches.next(), matches.next()) {
                        (Some(&(kr, kc, _)), None) => (kr, kc),
                        _ => (tcr, tcc),
                    }
                } else {
                    (tcr, tcc)
                };
                // Container centering: if target is hollow and template fits inside, center in hole bbox.
                let (cr, cc) = if t.has_hole && tpl.bbox_h() <= t.bbox_h() && tpl.bbox_w() <= t.bbox_w() {
                    let int = t.interior_cells();
                    if !int.is_empty() {
                        let min_r = int.iter().map(|p| p.0).min().unwrap_or(t.bbox.0);
                        let max_r = int.iter().map(|p| p.0).max().unwrap_or(t.bbox.1);
                        let min_c = int.iter().map(|p| p.1).min().unwrap_or(t.bbox.2);
                        let max_c = int.iter().map(|p| p.1).max().unwrap_or(t.bbox.3);
                        ((min_r + max_r) / 2, (min_c + max_c) / 2)
                    } else {
                        t.center_cell()
                    }
                } else {
                    t.center_cell()
                };
                for &(r, c, cl) in &tpl.cells {
                    let nr = cr as isize + (r as isize - anc_r as isize);
                    let nc = cc as isize + (c as isize - anc_c as isize);
                    if nr >= 0 && nc >= 0 && (nr as usize) < h && (nc as usize) < w {
                        let paint = if use_target_color { t.primary_color } else { cl };
                        g.set(nr as usize, nc as usize, paint);
                    }
                }
            }
            out.current = g;
            Some(out)
        }
        OgOp::ReorderColorsInSlots => {
            if objs.len() < 2 {
                return None;
            }
            let min_r = objs.iter().map(|o| o.bbox.0).min()?;
            let max_r = objs.iter().map(|o| o.bbox.1).max()?;
            let min_c = objs.iter().map(|o| o.bbox.2).min()?;
            let max_c = objs.iter().map(|o| o.bbox.3).max()?;
            let horiz_spread = max_c.saturating_sub(min_c) >= max_r.saturating_sub(min_r);
            let mut slot_indices: Vec<usize> = (0..objs.len()).collect();
            if horiz_spread {
                slot_indices.sort_by_key(|&i| (objs[i].bbox.2, objs[i].bbox.0));
            } else {
                slot_indices.sort_by_key(|&i| (objs[i].bbox.0, objs[i].bbox.2));
            }
            let mut g = base.current.clone();
            for (&slot_idx, src_obj) in slot_indices.iter().zip(objs.iter()) {
                let col = src_obj.primary_color;
                for &(r, c, _) in &objs[slot_idx].cells {
                    if r < h && c < w {
                        g.set(r, c, col);
                    }
                }
            }
            out.current = g;
            Some(out)
        }
        OgOp::PlaceInSlots => {
            if objs.len() < 2 {
                return None;
            }
            // Collect original bounding boxes as spatial slots sorted along dominant spread axis.
            let mut slots: Vec<(usize, usize, usize, usize)> =
                objs.iter().map(|o| o.bbox).collect();
            let min_r = slots.iter().map(|s| s.0).min()?;
            let max_r = slots.iter().map(|s| s.1).max()?;
            let min_c = slots.iter().map(|s| s.2).min()?;
            let max_c = slots.iter().map(|s| s.3).max()?;
            let horiz_spread = max_c.saturating_sub(min_c) >= max_r.saturating_sub(min_r);
            if horiz_spread {
                slots.sort_by_key(|&(sr0, _, sc0, _)| (sc0, sr0));
            } else {
                slots.sort_by_key(|&(sr0, _, sc0, _)| (sr0, sc0));
            }
            // Clear only `objs`' cells so unmoved anchors/dividers/legends stay intact.
            let mut g = base.current.clone();
            for o in objs {
                for &(r, c, _) in &o.cells {
                    g.set(r, c, bg);
                }
            }
            for (o, &(sr0, sr1, sc0, sc1)) in objs.iter().zip(slots.iter()) {
                let (dr, dc): (isize, isize) = match param1 {
                    // 1: bottom-left aligned (baseline-preserving for vertical bars/towers)
                    1 => (sr1 as isize - o.bbox.1 as isize, sc0 as isize - o.bbox.2 as isize),
                    // 2: top-left aligned (margin-preserving for horizontal bars/rows)
                    2 => (sr0 as isize - o.bbox.0 as isize, sc0 as isize - o.bbox.2 as isize),
                    // 3: bottom-center aligned (baseline-centered for varying-width shapes)
                    3 => {
                        let slot_cc = (sc0 + sc1) as isize;
                        let obj_cc = (o.bbox.2 + o.bbox.3) as isize;
                        (sr1 as isize - o.bbox.1 as isize, (slot_cc - obj_cc) / 2)
                    }
                    // 4: top-right aligned (right-aligned for horizontal bars)
                    4 => (sr0 as isize - o.bbox.0 as isize, sc1 as isize - o.bbox.3 as isize),
                    // 5: middle-left aligned
                    5 => {
                        let slot_cr = (sr0 + sr1) as isize;
                        let obj_cr = (o.bbox.0 + o.bbox.1) as isize;
                        ((slot_cr - obj_cr) / 2, sc0 as isize - o.bbox.2 as isize)
                    }
                    // 0 (default): center-aligned
                    _ => {
                        let slot_cr = (sr0 + sr1) as isize;
                        let slot_cc = (sc0 + sc1) as isize;
                        let obj_cr = (o.bbox.0 + o.bbox.1) as isize;
                        let obj_cc = (o.bbox.2 + o.bbox.3) as isize;
                        ((slot_cr - obj_cr) / 2, (slot_cc - obj_cc) / 2)
                    }
                };
                for &(r, c, cl) in &o.cells {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nc >= 0 && (nr as usize) < h && (nc as usize) < w {
                        g.set(nr as usize, nc as usize, cl);
                    }
                }
            }
            out.current = g;
            Some(out)
        }
        _ => None,
    }
}

/// Extracts ordered distinct colors along `anchor`'s primary axis (column-major if wider,
/// row-major if taller; first-appearance order).
pub fn anchor_color_sequence(anchor: &VisualObject) -> Vec<u8> {
    let mut coords: Vec<(usize, usize, u8)> = anchor.cells.clone();
    if anchor.bbox_w() >= anchor.bbox_h() {
        coords.sort_by_key(|&(r, c, _)| (c, r));
    } else {
        coords.sort_by_key(|&(r, c, _)| (r, c));
    }
    let mut seq = Vec::new();
    for (_, _, col) in coords {
        if !seq.contains(&col) {
            seq.push(col);
        }
    }
    seq
}

/// Domain-general ordering of objects by spatial or geometric keys (`0..=7`).
pub fn sort_objects_by_key(objs: &[VisualObject], key: i64) -> Option<Vec<VisualObject>> {
    if objs.len() < 2 {
        return None;
    }
    let mut out = objs.to_vec();
    match key {
        0 => out.sort_by_key(|o| (o.center_c2, o.center_r2, o.bbox.2, o.bbox.0)),
        1 => out.sort_by_key(|o| {
            (
                std::cmp::Reverse(o.center_c2),
                o.center_r2,
                std::cmp::Reverse(o.bbox.3),
                o.bbox.0,
            )
        }),
        2 => out.sort_by_key(|o| (o.center_r2, o.center_c2, o.bbox.0, o.bbox.2)),
        3 => out.sort_by_key(|o| {
            (
                std::cmp::Reverse(o.center_r2),
                o.center_c2,
                std::cmp::Reverse(o.bbox.1),
                o.bbox.2,
            )
        }),
        4 => out.sort_by_key(|o| (o.area, o.bbox_h().max(o.bbox_w()), o.center_r2, o.center_c2)),
        5 => out.sort_by_key(|o| {
            (
                std::cmp::Reverse(o.area),
                std::cmp::Reverse(o.bbox_h().max(o.bbox_w())),
                o.center_r2,
                o.center_c2,
            )
        }),
        6 => out.sort_by_key(|o| (o.bbox_h().max(o.bbox_w()), o.area, o.center_r2, o.center_c2)),
        7 => out.sort_by_key(|o| {
            (
                std::cmp::Reverse(o.bbox_h().max(o.bbox_w())),
                std::cmp::Reverse(o.area),
                o.center_r2,
                o.center_c2,
            )
        }),
        8 => out.sort_by_key(|o| (o.bbox_h(), o.area, o.center_r2, o.center_c2)),
        9 => out.sort_by_key(|o| {
            (
                std::cmp::Reverse(o.bbox_h()),
                std::cmp::Reverse(o.area),
                o.center_r2,
                o.center_c2,
            )
        }),
        10 => out.sort_by_key(|o| (o.bbox_w(), o.area, o.center_r2, o.center_c2)),
        11 => out.sort_by_key(|o| {
            (
                std::cmp::Reverse(o.bbox_w()),
                std::cmp::Reverse(o.area),
                o.center_r2,
                o.center_c2,
            )
        }),
        12 | 13 => {
            let mut freq = [0usize; 10];
            for o in objs {
                if (o.primary_color as usize) < 10 {
                    freq[o.primary_color as usize] += o.area;
                }
            }
            let c_freq = |o: &VisualObject| {
                freq.get(o.primary_color as usize).copied().unwrap_or(0)
            };
            if key == 12 {
                out.sort_by_key(|o| (c_freq(o), o.area, o.center_r2, o.center_c2));
            } else {
                out.sort_by_key(|o| {
                    (
                        std::cmp::Reverse(c_freq(o)),
                        std::cmp::Reverse(o.area),
                        o.center_r2,
                        o.center_c2,
                    )
                });
            }
        }
        14 | 15 => {
            let gr = objs[0].grid_h as i64;
            let gc = objs[0].grid_w as i64;
            let dist2 = |o: &VisualObject| {
                let dr = o.center_r2 as i64 - (gr - 1);
                let dc = o.center_c2 as i64 - (gc - 1);
                dr * dr + dc * dc
            };
            if key == 14 {
                out.sort_by_key(|o| (dist2(o), o.area, o.center_r2, o.center_c2));
            } else {
                out.sort_by_key(|o| {
                    (
                        std::cmp::Reverse(dist2(o)),
                        std::cmp::Reverse(o.area),
                        o.center_r2,
                        o.center_c2,
                    )
                });
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Stably sorts `objs` by their primary color's rank in `anchor`'s ordered color sequence.
pub fn sort_objects_by_anchor_colors(
    objs: &[VisualObject],
    anchor: &VisualObject,
) -> Option<Vec<VisualObject>> {
    let seq = anchor_color_sequence(anchor);
    if seq.len() < 2 {
        return None;
    }
    let matched = objs
        .iter()
        .filter(|o| seq.contains(&o.primary_color))
        .count();
    if matched < 2 {
        return None;
    }
    let mut out = objs.to_vec();
    out.sort_by_key(|o| {
        seq.iter()
            .position(|&c| c == o.primary_color)
            .unwrap_or(seq.len())
    });
    Some(out)
}

/// Positional slice / ordinal selection over an object list (`modes 0..=8`).
pub fn slice_object_list(objs: &[VisualObject], mode: i64) -> Option<Vec<VisualObject>> {
    let n = objs.len();
    if n == 0 {
        return None;
    }
    match mode {
        0 => Some(vec![objs[0].clone()]),
        1 => Some(vec![objs[n - 1].clone()]),
        2 if n >= 3 => Some(vec![objs[n / 2].clone()]),
        3 if n >= 2 => Some(objs[1..].to_vec()),
        4 if n >= 2 => Some(objs[..n - 1].to_vec()),
        5 if n >= 2 => Some(
            objs.iter()
                .enumerate()
                .filter(|(i, _)| i % 2 == 0)
                .map(|(_, o)| o.clone())
                .collect(),
        ),
        6 if n >= 2 => Some(
            objs.iter()
                .enumerate()
                .filter(|(i, _)| i % 2 == 1)
                .map(|(_, o)| o.clone())
                .collect(),
        ),
        7 if n >= 2 => Some(vec![objs[1].clone()]),
        8 if n >= 3 => Some(vec![objs[n - 2].clone()]),
        9 if n >= 2 => Some(objs.iter().rev().cloned().collect()),
        _ => None,
    }
}

/// Grid-accumulator step used inside `ConceptExpr::Fold`.
pub fn fold_grid_step(
    op: OgOp,
    acc: &GridState,
    obj: &VisualObject,
    param: i64,
) -> Option<GridState> {
    let mut out = acc.clone();
    let h = acc.current.height;
    let w = acc.current.width;
    match op {
        OgOp::FoldPaintObj => {
            for &(r, c, cl) in &obj.cells {
                if r < h && c < w {
                    out.current.set(r, c, cl);
                }
            }
            Some(out)
        }
        OgOp::FoldStackDir => {
            let (dr, dc): (isize, isize) = match param {
                0 => (-1, 0), // up
                1 => (1, 0),  // down
                2 => (0, -1), // left
                _ => (0, 1),  // right
            };
            let landed = slide_object_rigid(obj, &acc.current, acc.bg, dr, dc)
                .unwrap_or_else(|| obj.clone());
            for &(r, c, cl) in &landed.cells {
                if r < h && c < w {
                    out.current.set(r, c, cl);
                }
            }
            Some(out)
        }
        _ => None,
    }
}

/// Object-list-accumulator step used inside `ConceptExpr::Fold`.
pub fn fold_list_step(
    op: OgOp,
    acc: &[VisualObject],
    obj: &VisualObject,
    anchor: Option<&VisualObject>,
    param: i64,
) -> Option<Vec<VisualObject>> {
    let mut out = acc.to_vec();
    match op {
        OgOp::FoldPackAfterPrev => {
            let Some(prev) = acc.last() else {
                out.push(obj.clone());
                return Some(out);
            };
            let (dr, dc): (isize, isize) = match param {
                // 0: right of prev, top-aligned
                0 => (
                    prev.bbox.0 as isize - obj.bbox.0 as isize,
                    prev.bbox.3 as isize + 1 - obj.bbox.2 as isize,
                ),
                // 1: right of prev, bottom-aligned
                1 => (
                    prev.bbox.1 as isize - obj.bbox.1 as isize,
                    prev.bbox.3 as isize + 1 - obj.bbox.2 as isize,
                ),
                // 2: below prev, left-aligned
                2 => (
                    prev.bbox.1 as isize + 1 - obj.bbox.0 as isize,
                    prev.bbox.2 as isize - obj.bbox.2 as isize,
                ),
                // 3: right of prev + 1-cell gap, top-aligned
                3 => (
                    prev.bbox.0 as isize - obj.bbox.0 as isize,
                    prev.bbox.3 as isize + 2 - obj.bbox.2 as isize,
                ),
                // 4: right of prev + 1-cell gap, bottom-aligned
                4 => (
                    prev.bbox.1 as isize - obj.bbox.1 as isize,
                    prev.bbox.3 as isize + 2 - obj.bbox.2 as isize,
                ),
                // 5: below prev + 1-cell gap, left-aligned
                _ => (
                    prev.bbox.1 as isize + 2 - obj.bbox.0 as isize,
                    prev.bbox.2 as isize - obj.bbox.2 as isize,
                ),
            };
            let cells: Vec<(usize, usize, u8)> = obj
                .cells
                .iter()
                .filter_map(|&(r, c, cl)| {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nc >= 0 && (nr as usize) < obj.grid_h && (nc as usize) < obj.grid_w
                    {
                        Some((nr as usize, nc as usize, cl))
                    } else {
                        None
                    }
                })
                .collect();
            if let Some(moved) =
                VisualObject::from_cells_with_mode(cells, obj.grid_h, obj.grid_w, obj.bg, obj.seg_mode)
            {
                out.push(moved);
            }
            Some(out)
        }
        OgOp::FoldConnectToPrev => {
            let Some(prev) = acc.last() else {
                out.push(obj.clone());
                return Some(out);
            };
            let (mut r, mut c) = prev.center_cell();
            let (tr, tc) = obj.center_cell();
            let obj_set: HashSet<(usize, usize)> =
                obj.cells.iter().map(|&(rr, cc, _)| (rr, cc)).collect();
            let prev_set: HashSet<(usize, usize)> =
                prev.cells.iter().map(|&(rr, cc, _)| (rr, cc)).collect();
            let mut bridge: Vec<(usize, usize, u8)> = Vec::new();
            let col = prev.primary_color;
            let dr_abs = (tr as isize - r as isize).abs();
            let dc_abs = (tc as isize - c as isize).abs();
            let step_r = (tr as isize - r as isize).signum();
            let step_c = (tc as isize - c as isize).signum();
            if r == tr || c == tc || dr_abs == dc_abs {
                let mut guard = 0usize;
                while (r, c) != (tr, tc) && guard < MAX_GRID_DIM * 2 {
                    r = (r as isize + step_r).max(0) as usize;
                    c = (c as isize + step_c).max(0) as usize;
                    if !prev_set.contains(&(r, c)) && !obj_set.contains(&(r, c)) {
                        bridge.push((r, c, col));
                    }
                    guard += 1;
                }
            } else {
                // 1-bend L-path: horizontal then vertical
                let mut guard = 0usize;
                while c != tc && guard < MAX_GRID_DIM * 2 {
                    c = (c as isize + step_c).max(0) as usize;
                    if !prev_set.contains(&(r, c)) && !obj_set.contains(&(r, c)) {
                        bridge.push((r, c, col));
                    }
                    guard += 1;
                }
                while r != tr && guard < MAX_GRID_DIM * 4 {
                    r = (r as isize + step_r).max(0) as usize;
                    if !prev_set.contains(&(r, c)) && !obj_set.contains(&(r, c)) {
                        bridge.push((r, c, col));
                    }
                    guard += 1;
                }
            }
            if !bridge.is_empty() {
                if let Some(bo) = VisualObject::from_cells_with_mode(
                    bridge,
                    obj.grid_h,
                    obj.grid_w,
                    obj.bg,
                    obj.seg_mode,
                ) {
                    out.push(bo);
                }
            }
            out.push(obj.clone());
            Some(out)
        }
        OgOp::FoldRecolorByRankFromAnchor => {
            let anc = anchor?;
            let seq = anchor_color_sequence(anc);
            if seq.len() < 2 {
                return None;
            }
            let col = seq[acc.len() % seq.len()];
            let cells: Vec<(usize, usize, u8)> = obj.cells.iter().map(|&(r, c, _)| (r, c, col)).collect();
            let recolored = VisualObject::from_cells_with_mode(
                cells,
                obj.grid_h,
                obj.grid_w,
                obj.bg,
                obj.seg_mode,
            )?;
            out.push(recolored);
            Some(out)
        }
        OgOp::FoldPropagateShiftStep => {
            let keep = match acc.last() {
                None => true,
                Some(prev) => match param {
                    0 => obj.area > prev.area,
                    1 => obj.area < prev.area,
                    _ => obj.primary_color != prev.primary_color,
                },
            };
            if keep {
                out.push(obj.clone());
            }
            Some(out)
        }
        _ => None,
    }
}

pub fn apply_grid_op(op: OgOp, g: &GridState, other: Option<&GridState>, p1: i64, p2: i64) -> Option<GridState> {
    let mut out = g.clone();
    let src = &g.current;
    let h = src.height;
    let w = src.width;
    let bg = g.bg;
    out.current = match op {
        OgOp::GridFlipH => {
            let mut dst = Grid::filled(h, w, bg)?;
            for r in 0..h {
                for c in 0..w {
                    dst.set(r, w - 1 - c, src.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridFlipV => {
            let mut dst = Grid::filled(h, w, bg)?;
            for r in 0..h {
                for c in 0..w {
                    dst.set(h - 1 - r, c, src.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridRot90 => {
            let mut dst = Grid::filled(w, h, bg)?;
            for r in 0..h {
                for c in 0..w {
                    dst.set(c, h - 1 - r, src.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridRot180 => {
            let mut dst = Grid::filled(h, w, bg)?;
            for r in 0..h {
                for c in 0..w {
                    dst.set(h - 1 - r, w - 1 - c, src.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridRot270 => {
            let mut dst = Grid::filled(w, h, bg)?;
            for r in 0..h {
                for c in 0..w {
                    dst.set(w - 1 - c, r, src.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridTranspose => {
            let mut dst = Grid::filled(w, h, bg)?;
            for r in 0..h {
                for c in 0..w {
                    dst.set(c, r, src.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridCropFg => {
            let (r0, r1, c0, c1) = src.fg_bbox(bg)?;
            let mut dst = Grid::filled(r1 - r0 + 1, c1 - c0 + 1, bg)?;
            for r in r0..=r1 {
                for c in c0..=c1 {
                    dst.set(r - r0, c - c0, src.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridPadToOriginal => {
            let oh = g.original.height;
            let ow = g.original.width;
            let mut dst = Grid::filled(oh, ow, bg)?;
            let r_off = oh.saturating_sub(h) / 2;
            let c_off = ow.saturating_sub(w) / 2;
            for r in 0..h.min(oh) {
                for c in 0..w.min(ow) {
                    dst.set(r + r_off, c + c_off, src.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridTileH2 => {
            let mut dst = Grid::filled(h, w * 2, bg)?;
            for r in 0..h {
                for c in 0..w {
                    let v = src.cells[r * w + c];
                    dst.set(r, c, v);
                    dst.set(r, w + c, v);
                }
            }
            dst
        }
        OgOp::GridTileV2 => {
            let mut dst = Grid::filled(h * 2, w, bg)?;
            for r in 0..h {
                for c in 0..w {
                    let v = src.cells[r * w + c];
                    dst.set(r, c, v);
                    dst.set(h + r, c, v);
                }
            }
            dst
        }
        OgOp::GridTile2x2 => {
            let mut dst = Grid::filled(h * 2, w * 2, bg)?;
            for r in 0..h {
                for c in 0..w {
                    let v = src.cells[r * w + c];
                    dst.set(r, c, v);
                    dst.set(r, w + c, v);
                    dst.set(h + r, c, v);
                    dst.set(h + r, w + c, v);
                }
            }
            dst
        }
        OgOp::GridConcatH => {
            let o = &other?.current;
            if o.height != h {
                return None;
            }
            let mut dst = Grid::filled(h, w + o.width, bg)?;
            for r in 0..h {
                for c in 0..w {
                    dst.set(r, c, src.cells[r * w + c]);
                }
                for c in 0..o.width {
                    dst.set(r, w + c, o.cells[r * o.width + c]);
                }
            }
            dst
        }
        OgOp::GridConcatV => {
            let o = &other?.current;
            if o.width != w {
                return None;
            }
            let mut dst = Grid::filled(h + o.height, w, bg)?;
            for r in 0..h {
                for c in 0..w {
                    dst.set(r, c, src.cells[r * w + c]);
                }
            }
            for r in 0..o.height {
                for c in 0..w {
                    dst.set(h + r, c, o.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridCompleteSymH => {
            let mut dst = src.clone();
            for r in 0..h {
                for c in 0..w {
                    let a = src.cells[r * w + c];
                    if a == bg {
                        let m = src.cells[r * w + (w - 1 - c)];
                        if m != bg {
                            dst.set(r, c, m);
                        }
                    }
                }
            }
            dst
        }
        OgOp::GridCompleteSymV => {
            let mut dst = src.clone();
            for r in 0..h {
                for c in 0..w {
                    let a = src.cells[r * w + c];
                    if a == bg {
                        let m = src.cells[(h - 1 - r) * w + c];
                        if m != bg {
                            dst.set(r, c, m);
                        }
                    }
                }
            }
            dst
        }
        OgOp::GridCompleteSymRot180 => {
            let mut dst = src.clone();
            for r in 0..h {
                for c in 0..w {
                    let a = src.cells[r * w + c];
                    if a == bg {
                        let m = src.cells[(h - 1 - r) * w + (w - 1 - c)];
                        if m != bg {
                            dst.set(r, c, m);
                        }
                    }
                }
            }
            dst
        }
        OgOp::GridGravityDir => {
            let mut dst = Grid::filled(h, w, bg)?;
            match p1 {
                0 => {
                    for c in 0..w {
                        let mut wr = 0usize;
                        for r in 0..h {
                            let v = src.cells[r * w + c];
                            if v != bg {
                                dst.set(wr, c, v);
                                wr += 1;
                            }
                        }
                    }
                }
                1 => {
                    for c in 0..w {
                        let mut wr = h;
                        for r in (0..h).rev() {
                            let v = src.cells[r * w + c];
                            if v != bg {
                                wr -= 1;
                                dst.set(wr, c, v);
                            }
                        }
                    }
                }
                2 => {
                    for r in 0..h {
                        let mut wc = 0usize;
                        for c in 0..w {
                            let v = src.cells[r * w + c];
                            if v != bg {
                                dst.set(r, wc, v);
                                wc += 1;
                            }
                        }
                    }
                }
                _ => {
                    for r in 0..h {
                        let mut wc = w;
                        for c in (0..w).rev() {
                            let v = src.cells[r * w + c];
                            if v != bg {
                                wc -= 1;
                                dst.set(r, wc, v);
                            }
                        }
                    }
                }
            }
            dst
        }
        OgOp::GridRecolorColor => {
            let from_c = p1 as u8;
            let to_c = p2 as u8;
            let mut dst = src.clone();
            for cell in &mut dst.cells {
                if *cell == from_c {
                    *cell = to_c;
                }
            }
            dst
        }
        OgOp::GridOverlay => {
            let o = &other?.current;
            if o.height != h || o.width != w {
                return None;
            }
            let mut dst = o.clone();
            for i in 0..dst.cell_count() {
                if src.cells[i] != bg {
                    dst.cells[i] = src.cells[i];
                }
            }
            dst
        }
        OgOp::GridSubtract => {
            let o = &other?.current;
            if o.height != h || o.width != w {
                return None;
            }
            let mut dst = o.clone();
            for i in 0..dst.cell_count() {
                if src.cells[i] != bg {
                    dst.cells[i] = bg;
                }
            }
            dst
        }
        OgOp::GridMask => {
            let o = &other?.current;
            if o.height != h || o.width != w {
                return None;
            }
            let mut dst = Grid::filled(h, w, bg)?;
            for i in 0..dst.cell_count() {
                if src.cells[i] != bg && o.cells[i] != bg {
                    dst.cells[i] = o.cells[i];
                }
            }
            dst
        }
        OgOp::GridExtractCenterCell => {
            let v = src.cells[(h / 2) * w + (w / 2)];
            Grid::filled(1, 1, v)?
        }
        OgOp::GridMarkCenter => {
            let mut dst = src.clone();
            let col = if (0..=9).contains(&p1) {
                p1 as u8
            } else {
                src.dominant_fg_color(bg).unwrap_or(1)
            };
            let cr0 = h.saturating_sub(1) / 2;
            let cr1 = h / 2;
            let cc0 = w.saturating_sub(1) / 2;
            let cc1 = w / 2;
            for r in cr0..=cr1 {
                for c in cc0..=cc1 {
                    dst.set(r, c, col);
                }
            }
            dst
        }
        OgOp::GridCropAboveDivider => {
            let div_r = (0..h).find(|&r| {
                let first = src.cells[r * w];
                first != bg && (1..w).all(|c| src.cells[r * w + c] == first)
            })?;
            if div_r == 0 {
                return None;
            }
            let mut dst = Grid::filled(div_r, w, bg)?;
            for r in 0..div_r {
                for c in 0..w {
                    dst.set(r, c, src.cells[r * w + c]);
                }
            }
            dst
        }
        OgOp::GridCropBelowDivider => {
            let div_r = (0..h).find(|&r| {
                let first = src.cells[r * w];
                first != bg && (1..w).all(|c| src.cells[r * w + c] == first)
            })?;
            if div_r + 1 >= h {
                return None;
            }
            let nh = h - div_r - 1;
            let mut dst = Grid::filled(nh, w, bg)?;
            for r in 0..nh {
                for c in 0..w {
                    dst.set(r, c, src.cells[(div_r + 1 + r) * w + c]);
                }
            }
            dst
        }
        OgOp::GridFillEnclosed => {
            let mut dst = src.clone();
            let fill_c = if (0..=9).contains(&p1) {
                p1 as u8
            } else {
                src.dominant_fg_color(bg).unwrap_or(1)
            };
            let mut reach = vec![false; h * w];
            let mut q = VecDeque::new();
            for r in 0..h {
                for c in 0..w {
                    if (r == 0 || c == 0 || r + 1 == h || c + 1 == w) && src.cells[r * w + c] == bg
                    {
                        reach[r * w + c] = true;
                        q.push_back((r, c));
                    }
                }
            }
            while let Some((r, c)) = q.pop_front() {
                for (dr, dc) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nc >= 0 && (nr as usize) < h && (nc as usize) < w {
                        let ur = nr as usize;
                        let uc = nc as usize;
                        let idx = ur * w + uc;
                        if src.cells[idx] == bg && !reach[idx] {
                            reach[idx] = true;
                            q.push_back((ur, uc));
                        }
                    }
                }
            }
            for r in 0..h {
                for c in 0..w {
                    let idx = r * w + c;
                    if src.cells[idx] == bg && !reach[idx] {
                        dst.set(r, c, fill_c);
                    }
                }
            }
            dst
        }
        OgOp::GridFillBbox => {
            let (r0, r1, c0, c1) = src.fg_bbox(bg)?;
            let fill_c = src.dominant_fg_color(bg).unwrap_or(1);
            let mut dst = src.clone();
            for r in r0..=r1 {
                for c in c0..=c1 {
                    dst.set(r, c, fill_c);
                }
            }
            dst
        }
        OgOp::GridOutlineFg => {
            let mut dst = Grid::filled(h, w, bg)?;
            for r in 0..h {
                for c in 0..w {
                    let v = src.cells[r * w + c];
                    if v == bg {
                        continue;
                    }
                    let on_edge = r == 0
                        || c == 0
                        || r + 1 >= h
                        || c + 1 >= w
                        || src.cells[(r - 1) * w + c] == bg
                        || src.cells[(r + 1) * w + c] == bg
                        || src.cells[r * w + (c - 1)] == bg
                        || src.cells[r * w + (c + 1)] == bg;
                    if on_edge {
                        dst.set(r, c, v);
                    }
                }
            }
            dst
        }
        OgOp::GridInteriorFg => {
            let mut dst = Grid::filled(h, w, bg)?;
            for r in 1..h.saturating_sub(1) {
                for c in 1..w.saturating_sub(1) {
                    let v = src.cells[r * w + c];
                    if v != bg
                        && src.cells[(r - 1) * w + c] != bg
                        && src.cells[(r + 1) * w + c] != bg
                        && src.cells[r * w + (c - 1)] != bg
                        && src.cells[r * w + (c + 1)] != bg
                    {
                        dst.set(r, c, v);
                    }
                }
            }
            dst
        }
        OgOp::GridOverlayOriginal => {
            let o = &g.original;
            if o.height != h || o.width != w {
                return None;
            }
            let mut dst = src.clone();
            for i in 0..dst.cell_count() {
                if o.cells[i] != bg {
                    dst.cells[i] = o.cells[i];
                }
            }
            dst
        }
        OgOp::GridOverlayOntoOriginal => {
            let o = &g.original;
            if o.height != h || o.width != w {
                return None;
            }
            let mut dst = o.clone();
            for i in 0..dst.cell_count() {
                if src.cells[i] != bg {
                    dst.cells[i] = src.cells[i];
                }
            }
            dst
        }
        OgOp::GridSubtractOriginal => {
            let o = &g.original;
            if o.height != h || o.width != w {
                return None;
            }
            let mut dst = src.clone();
            for i in 0..dst.cell_count() {
                if o.cells[i] != bg {
                    dst.cells[i] = bg;
                }
            }
            dst
        }
        OgOp::GridMaskOriginal => {
            let o = &g.original;
            if o.height != h || o.width != w {
                return None;
            }
            let mut dst = Grid::filled(h, w, bg)?;
            for i in 0..dst.cell_count() {
                if src.cells[i] != bg && o.cells[i] != bg {
                    dst.cells[i] = o.cells[i];
                }
            }
            dst
        }
        OgOp::GridConnectCollinearH => {
            let mut dst = src.clone();
            for r in 0..h {
                for color in 0u8..10 {
                    if color == bg {
                        continue;
                    }
                    let first = (0..w).find(|&c| src.cells[r * w + c] == color);
                    let last = (0..w).rev().find(|&c| src.cells[r * w + c] == color);
                    if let (Some(c0), Some(c1)) = (first, last) {
                        if c0 < c1 {
                            for c in c0..=c1 {
                                if dst.cells[r * w + c] == bg {
                                    dst.set(r, c, color);
                                }
                            }
                        }
                    }
                }
            }
            dst
        }
        OgOp::GridConnectCollinearV => {
            let mut dst = src.clone();
            for c in 0..w {
                for color in 0u8..10 {
                    if color == bg {
                        continue;
                    }
                    let first = (0..h).find(|&r| src.cells[r * w + c] == color);
                    let last = (0..h).rev().find(|&r| src.cells[r * w + c] == color);
                    if let (Some(r0), Some(r1)) = (first, last) {
                        if r0 < r1 {
                            for r in r0..=r1 {
                                if dst.cells[r * w + c] == bg {
                                    dst.set(r, c, color);
                                }
                            }
                        }
                    }
                }
            }
            dst
        }
        OgOp::GridDenoiseNeighbors => {
            let mut dst = src.clone();
            for r in 0..h {
                for c in 0..w {
                    let cur = src.cells[r * w + c];
                    let mut counts = [0usize; 10];
                    let mut same = 0usize;
                    let mut neigh = 0usize;
                    for (dr, dc) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let nr = r as isize + dr;
                        let nc = c as isize + dc;
                        if nr >= 0 && nc >= 0 && (nr as usize) < h && (nc as usize) < w {
                            let nc_col = src.cells[(nr as usize) * w + (nc as usize)];
                            neigh += 1;
                            if nc_col == cur {
                                same += 1;
                            }
                            if (nc_col as usize) < 10 {
                                counts[nc_col as usize] += 1;
                            }
                        }
                    }
                    if neigh >= 2 && same == 0 {
                        if let Some((best_c, &best_n)) =
                            counts.iter().enumerate().max_by_key(|(_, &n)| n)
                        {
                            if best_n >= 2 {
                                let mut chosen = best_c as u8;
                                // Tie-break orthogonal stripe ambiguity (L==R==c_h && T==B==c_v, c_h!=c_v)
                                // by 2D row vs column continuity.
                                if best_n == 2 && c > 0 && c + 1 < w && r > 0 && r + 1 < h {
                                    let left = src.cells[r * w + (c - 1)];
                                    let right = src.cells[r * w + (c + 1)];
                                    let top = src.cells[(r - 1) * w + c];
                                    let bot = src.cells[(r + 1) * w + c];
                                    if left == right && top == bot && left != top {
                                        let row_cnt =
                                            (0..w).filter(|&cc| src.cells[r * w + cc] == left).count();
                                        let col_cnt =
                                            (0..h).filter(|&rr| src.cells[rr * w + c] == top).count();
                                        chosen = if row_cnt >= col_cnt { left } else { top };
                                    }
                                }
                                dst.set(r, c, chosen);
                            }
                        }
                    }
                }
            }
            dst
        }
        OgOp::GridRecolorDominant => {
            let dom = src.dominant_fg_color(bg)?;
            let mut dst = src.clone();
            for cell in &mut dst.cells {
                if *cell != bg {
                    *cell = dom;
                }
            }
            dst
        }
        OgOp::GridRecolorRarest => {
            let counts = src.color_counts();
            let rarest = (0..10)
                .filter(|&c| c as u8 != bg && counts[c] > 0)
                .min_by_key(|&c| counts[c])? as u8;
            let mut dst = src.clone();
            for cell in &mut dst.cells {
                if *cell != bg {
                    *cell = rarest;
                }
            }
            dst
        }
        OgOp::GridEmptyBg => Grid::filled(h, w, bg)?,
        _ => return None,
    };
    Some(out)
}

impl ProgramHost for ObjectGraphHost {
    fn call_primitive(
        &mut self,
        op_cid: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        let Some(&op) = self.cid_to_op.get(&op_cid) else {
            return Err(EvalFailure::HostError(format!(
                "unknown object-graph op {}",
                op_cid.0
            )));
        };
        let err = |msg: &str| EvalFailure::HostError(msg.to_string());
        match op {
            OgOp::Objects4Conn
            | OgOp::Objects8Conn
            | OgOp::ObjectsMulticolor
            | OgOp::ObjectsByColor => {
                let [g_val] = args else {
                    return Err(EvalFailure::ArityMismatch {
                        expected: 1,
                        got: args.len(),
                    });
                };
                let mode = match op {
                    OgOp::Objects4Conn => SegmentationMode::Conn4,
                    OgOp::Objects8Conn => SegmentationMode::Conn8,
                    OgOp::ObjectsMulticolor => SegmentationMode::Multicolor4,
                    _ => SegmentationMode::ByColor,
                };
                let gid = match g_val {
                    ConceptValue::Handle { domain, id } if domain == "grid" => *id,
                    _ => return Err(err("expected grid handle")),
                };
                if let Some(cached) = self.seg_cache.get(&(gid, mode)) {
                    return Ok(ConceptValue::List(cached.clone()));
                }
                let st = self
                    .grids
                    .get(gid as usize)
                    .cloned()
                    .ok_or_else(|| err("grid handle out of bounds"))?;
                let objs = segment_grid(&st.current, st.bg, mode);
                let handles: Vec<ConceptValue> =
                    objs.into_iter().map(|o| self.insert_object(o)).collect();
                self.seg_cache.insert((gid, mode), handles.clone());
                Ok(ConceptValue::List(handles))
            }
            OgOp::AnchorDivider
            | OgOp::AnchorLargest
            | OgOp::AnchorSmallest
            | OgOp::AnchorRarestColor
            | OgOp::AnchorDominantColor
            | OgOp::AnchorCentral
            | OgOp::AnchorHollow
            | OgOp::AnchorByColorLargest
            | OgOp::AnchorMulticolor => {
                let [g_val] = args else {
                    return Err(EvalFailure::ArityMismatch {
                        expected: 1,
                        got: args.len(),
                    });
                };
                let mode = anchor_seg_mode(op);
                let objs = self
                    .segmented_cached(g_val, mode)
                    .ok_or_else(|| err("expected grid handle"))?;
                let anchor = select_anchor(&objs, op)
                    .or_else(|| {
                        if op == OgOp::AnchorHollow {
                            let o4 = self.segmented_cached(g_val, SegmentationMode::Conn4)?;
                            select_anchor(&o4, op)
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| err("anchor not found"))?;
                Ok(self.insert_object(anchor))
            }
            OgOp::ObjRecolor
            | OgOp::ObjFillInterior
            | OgOp::ObjFillBbox
            | OgOp::ObjMarkCenter => {
                let (o_val, p) = match args {
                    [o] => (o, -1),
                    [o, ConceptValue::Int(c)] => (o, *c),
                    _ => {
                        return Err(EvalFailure::ArityMismatch {
                            expected: 2,
                            got: args.len(),
                        });
                    }
                };
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let next = transform_object(op, obj, None, None, p)
                    .ok_or_else(|| err("transform failed"))?;
                Ok(self.insert_object(next))
            }
            OgOp::ObjExtractOutline
            | OgOp::ObjExtractInterior
            | OgOp::ObjFlipH
            | OgOp::ObjFlipV
            | OgOp::ObjRot90
            | OgOp::ObjCompleteSymH
            | OgOp::ObjCompleteSymV => {
                let [o_val] = args else {
                    return Err(EvalFailure::ArityMismatch {
                        expected: 1,
                        got: args.len(),
                    });
                };
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let next = transform_object(op, obj, None, None, -1)
                    .ok_or_else(|| err("transform failed"))?;
                Ok(self.insert_object(next))
            }
            OgOp::ObjExtendCenterRayFarthest
            | OgOp::ObjExtendRays4Dir
            | OgOp::ObjExtendAxisH
            | OgOp::ObjExtendAxisV
            | OgOp::ObjMoveToGridCenter => {
                let (o_val, g_opt) = match args {
                    [o] => (o, None),
                    [o, g] => (o, self.get_grid(g)),
                    _ => return Err(err("expected (obj, [grid])")),
                };
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let next = transform_object(op, obj, g_opt, None, -1)
                    .ok_or_else(|| err("ray/center failed"))?;
                Ok(self.insert_object(next))
            }
            OgOp::ObjRecolorToAnchorColor => {
                let [o_val, a_val] = args else {
                    return Err(err("expected (obj, anchor)"));
                };
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let anc = self.get_obj(a_val).ok_or_else(|| err("expected anchor"))?;
                let next = transform_object(op, obj, None, Some(anc), -1)
                    .ok_or_else(|| err("recolor to anchor failed"))?;
                Ok(self.insert_object(next))
            }
            OgOp::ObjSlideDir | OgOp::ObjExtendRayDir | OgOp::ObjExtendFullDir => {
                let [o_val, g_val, ConceptValue::Int(dir)] = args else {
                    return Err(err("expected (obj, grid, dir)"));
                };
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let g = self.get_grid(g_val).ok_or_else(|| err("expected grid"))?;
                let next = transform_object(op, obj, Some(g), None, *dir)
                    .ok_or_else(|| err("slide/ray failed"))?;
                Ok(self.insert_object(next))
            }
            OgOp::ObjSlideToAnchor | OgOp::ObjMirrorAcrossAnchor => {
                let [o_val, a_val, g_val] = args else {
                    return Err(err("expected (obj, anchor, grid)"));
                };
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let anc = self.get_obj(a_val).ok_or_else(|| err("expected anchor"))?;
                let g = self.get_grid(g_val).ok_or_else(|| err("expected grid"))?;
                let next = transform_object(op, obj, Some(g), Some(anc), -1)
                    .ok_or_else(|| err("slide/mirror to anchor failed"))?;
                Ok(self.insert_object(next))
            }
            OgOp::ObjSlideToNearestBoundary => {
                let (o_val, g_opt) = match args {
                    [o] => (o, None),
                    [o, g] => (o, self.get_grid(g)),
                    _ => return Err(err("expected (obj) or (obj, grid)")),
                };
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let next = transform_object(op, obj, g_opt, None, -1)
                    .ok_or_else(|| err("slide boundary failed"))?;
                Ok(self.insert_object(next))
            }
            OgOp::RenderOnBg
            | OgOp::RenderOntoGrid
            | OgOp::ClearObjectsFromGrid
            | OgOp::CropObjectsTight
            | OgOp::CropObjectInteriorFromGrid
            | OgOp::ExtractColorSwatch
            | OgOp::ReorderColorsInSlots => {
                let [g_val, list_val] = args else {
                    return Err(err("expected (grid, obj_list)"));
                };
                let g = self.get_grid(g_val).ok_or_else(|| err("expected grid"))?;
                let objs = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected obj list"))?;
                let next = render_objects_op(op, g, &objs, None, -1, -1)
                    .ok_or_else(|| err("render failed"))?;
                Ok(self.insert_grid(next))
            }
            OgOp::RenderKeepWithAnchor
            | OgOp::StampTemplateAtTargets
            | OgOp::StampTemplateInTargetColor => {
                let [g_val, list_val, a_val] = args else {
                    return Err(err("expected (grid, obj_list, anchor)"));
                };
                let g = self.get_grid(g_val).ok_or_else(|| err("expected grid"))?;
                let objs = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected obj list"))?;
                let anc = self.get_obj(a_val).ok_or_else(|| err("expected anchor"))?;
                let next = render_objects_op(op, g, &objs, Some(anc), -1, -1)
                    .ok_or_else(|| err("render anchor failed"))?;
                Ok(self.insert_grid(next))
            }
            OgOp::CountToBar => {
                let [g_val, list_val, ConceptValue::Int(col), ConceptValue::Int(w)] = args else {
                    return Err(err("expected (grid, obj_list, color, width)"));
                };
                let g = self.get_grid(g_val).ok_or_else(|| err("expected grid"))?;
                let objs = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected obj list"))?;
                let next = render_objects_op(op, g, &objs, None, *col, *w)
                    .ok_or_else(|| err("count_to_bar failed"))?;
                Ok(self.insert_grid(next))
            }
            OgOp::SortAndPackH
            | OgOp::SortAndPackV
            | OgOp::ReorderObjectsInSlots
            | OgOp::PlaceInSlots => {
                let [g_val, list_val, ConceptValue::Int(key)] = args else {
                    return Err(err("expected (grid, obj_list, key)"));
                };
                let g = self.get_grid(g_val).ok_or_else(|| err("expected grid"))?;
                let objs = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected obj list"))?;
                let next = render_objects_op(op, g, &objs, None, *key, -1)
                    .ok_or_else(|| err("sort/slot pack failed"))?;
                Ok(self.insert_grid(next))
            }
            OgOp::SortObjects => {
                let [list_val, ConceptValue::Int(key)] = args else {
                    return Err(err("expected (obj_list, key)"));
                };
                let objs = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected obj list"))?;
                let sorted = sort_objects_by_key(&objs, *key)
                    .ok_or_else(|| err("sort objects failed"))?;
                Ok(ConceptValue::List(
                    sorted.into_iter().map(|o| self.insert_object(o)).collect(),
                ))
            }
            OgOp::SortByAnchorColorOrder => {
                let [list_val, a_val] = args else {
                    return Err(err("expected (obj_list, anchor)"));
                };
                let objs = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected obj list"))?;
                let anc = self.get_obj(a_val).ok_or_else(|| err("expected anchor"))?;
                let sorted = sort_objects_by_anchor_colors(&objs, anc)
                    .ok_or_else(|| err("sort by anchor color order failed"))?;
                Ok(ConceptValue::List(
                    sorted.into_iter().map(|o| self.insert_object(o)).collect(),
                ))
            }
            OgOp::ListSlice => {
                let [list_val, ConceptValue::Int(mode)] = args else {
                    return Err(err("expected (obj_list, mode)"));
                };
                let objs = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected obj list"))?;
                let sliced = slice_object_list(&objs, *mode)
                    .ok_or_else(|| err("list slice failed"))?;
                Ok(ConceptValue::List(
                    sliced.into_iter().map(|o| self.insert_object(o)).collect(),
                ))
            }
            OgOp::FoldPaintObj => {
                let [g_val, o_val] = args else {
                    return Err(err("expected (grid, obj)"));
                };
                let g = self.get_grid(g_val).ok_or_else(|| err("expected grid"))?;
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let next = fold_grid_step(op, g, obj, -1)
                    .ok_or_else(|| err("fold paint failed"))?;
                Ok(self.insert_grid(next))
            }
            OgOp::FoldStackDir => {
                let [g_val, o_val, ConceptValue::Int(dir)] = args else {
                    return Err(err("expected (grid, obj, dir)"));
                };
                let g = self.get_grid(g_val).ok_or_else(|| err("expected grid"))?;
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let next = fold_grid_step(op, g, obj, *dir)
                    .ok_or_else(|| err("fold stack failed"))?;
                Ok(self.insert_grid(next))
            }
            OgOp::FoldPackAfterPrev | OgOp::FoldPropagateShiftStep => {
                let [list_val, o_val, ConceptValue::Int(mode)] = args else {
                    return Err(err("expected (obj_list, obj, mode)"));
                };
                let acc = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected acc obj list"))?;
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let next = fold_list_step(op, &acc, obj, None, *mode)
                    .ok_or_else(|| err("fold list step failed"))?;
                Ok(ConceptValue::List(
                    next.into_iter().map(|o| self.insert_object(o)).collect(),
                ))
            }
            OgOp::FoldConnectToPrev => {
                let [list_val, o_val] = args else {
                    return Err(err("expected (obj_list, obj)"));
                };
                let acc = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected acc obj list"))?;
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let next = fold_list_step(op, &acc, obj, None, -1)
                    .ok_or_else(|| err("fold connect failed"))?;
                Ok(ConceptValue::List(
                    next.into_iter().map(|o| self.insert_object(o)).collect(),
                ))
            }
            OgOp::FoldRecolorByRankFromAnchor => {
                let [list_val, o_val, a_val] = args else {
                    return Err(err("expected (obj_list, obj, anchor)"));
                };
                let acc = self
                    .get_obj_list(list_val)
                    .ok_or_else(|| err("expected acc obj list"))?;
                let obj = self.get_obj(o_val).ok_or_else(|| err("expected obj"))?;
                let anc = self.get_obj(a_val).ok_or_else(|| err("expected anchor"))?;
                let next = fold_list_step(op, &acc, obj, Some(anc), -1)
                    .ok_or_else(|| err("fold recolor by rank failed"))?;
                Ok(ConceptValue::List(
                    next.into_iter().map(|o| self.insert_object(o)).collect(),
                ))
            }
            OgOp::GridOverlay
            | OgOp::GridSubtract
            | OgOp::GridMask
            | OgOp::GridConcatH
            | OgOp::GridConcatV => {
                let [g1, g2] = args else {
                    return Err(err("expected (grid, grid)"));
                };
                let s1 = self.get_grid(g1).ok_or_else(|| err("expected grid 1"))?;
                let s2 = self.get_grid(g2).ok_or_else(|| err("expected grid 2"))?;
                let next = apply_grid_op(op, s1, Some(s2), -1, -1)
                    .ok_or_else(|| err("binary grid op failed"))?;
                Ok(self.insert_grid(next))
            }
            OgOp::GridGravityDir => {
                let [g, ConceptValue::Int(dir)] = args else {
                    return Err(err("expected (grid, dir)"));
                };
                let s = self.get_grid(g).ok_or_else(|| err("expected grid"))?;
                let next = apply_grid_op(op, s, None, *dir, -1)
                    .ok_or_else(|| err("gravity failed"))?;
                Ok(self.insert_grid(next))
            }
            OgOp::GridRecolorColor => {
                let [g, ConceptValue::Int(fc), ConceptValue::Int(tc)] = args else {
                    return Err(err("expected (grid, from_c, to_c)"));
                };
                let s = self.get_grid(g).ok_or_else(|| err("expected grid"))?;
                let next = apply_grid_op(op, s, None, *fc, *tc)
                    .ok_or_else(|| err("recolor failed"))?;
                Ok(self.insert_grid(next))
            }
            OgOp::GridMarkCenter | OgOp::GridFillEnclosed => {
                let (g, p) = match args {
                    [g] => (g, -1),
                    [g, ConceptValue::Int(c)] => (g, *c),
                    _ => return Err(err("expected (grid, [color])")),
                };
                let s = self.get_grid(g).ok_or_else(|| err("expected grid"))?;
                let next = apply_grid_op(op, s, None, p, -1)
                    .ok_or_else(|| err("grid fill/mark failed"))?;
                Ok(self.insert_grid(next))
            }
            _ => {
                let [g] = args else {
                    return Err(EvalFailure::ArityMismatch {
                        expected: 1,
                        got: args.len(),
                    });
                };
                let s = self.get_grid(g).ok_or_else(|| err("expected grid"))?;
                let next = apply_grid_op(op, s, None, -1, -1)
                    .ok_or_else(|| err("grid op failed"))?;
                Ok(self.insert_grid(next))
            }
        }
    }

    fn eval_relation(&self, pred_cid: ConceptId, args: &[ConceptValue]) -> bool {
        let Some(&op) = self.cid_to_op.get(&pred_cid) else {
            return false;
        };
        match op {
            OgOp::HasColor => match args {
                [o, ConceptValue::Int(c)] => self
                    .get_obj(o)
                    .is_some_and(|obj| obj.primary_color as i64 == *c),
                _ => false,
            },
            OgOp::IsHollow
            | OgOp::IsSolid
            | OgOp::IsHorizontal
            | OgOp::IsVertical
            | OgOp::IsSquare
            | OgOp::IsRect
            | OgOp::IsSinglePixel
            | OgOp::IsDivider
            | OgOp::TouchesBoundary => match args {
                [o] => self.get_obj(o).is_some_and(|obj| eval_unary_pred(op, obj)),
                _ => false,
            },
            OgOp::IsLargest
            | OgOp::IsSmallest
            | OgOp::IsTopmost
            | OgOp::IsBottommost
            | OgOp::IsLeftmost
            | OgOp::IsRightmost
            | OgOp::IsMostCentral
            | OgOp::IsUniqueShape
            | OgOp::IsRepeatedShape
            | OgOp::IsMostFreqColor
            | OgOp::IsLeastFreqColor => match args {
                [o, g] => {
                    let (Some(obj), Some(st)) = (self.get_obj(o), self.get_grid(g)) else {
                        return false;
                    };
                    let all = eval_context_objects(st, Some(obj.seg_mode));
                    eval_context_pred(op, obj, &all)
                }
                _ => false,
            },
            OgOp::RelAbove
            | OgOp::RelBelow
            | OgOp::RelLeftOf
            | OgOp::RelRightOf
            | OgOp::RelInsideBbox
            | OgOp::RelInsideInterior
            | OgOp::RelOutsideBbox
            | OgOp::RelTouching
            | OgOp::RelSameColor
            | OgOp::RelSameShape
            | OgOp::RelAlignedH
            | OgOp::RelAlignedV
            | OgOp::RelLargerThan
            | OgOp::RelIsAnchor => match args {
                [a, b] => match (self.get_obj(a), self.get_obj(b)) {
                    (Some(oa), Some(ob)) => eval_binary_rel(op, oa, ob),
                    _ => false,
                },
                _ => false,
            },
            _ => false,
        }
    }

    fn is_degenerate_output(&self, value: &ConceptValue) -> bool {
        if let Some(st) = self.get_grid(value) {
            st.current.height == 0 || st.current.width == 0 || st.current.fg_count(st.bg) == 0
        } else if let ConceptValue::List(items) = value {
            items.is_empty()
        } else {
            value.is_empty_constant()
        }
    }

    fn values_equal(&self, a: &ConceptValue, b: &ConceptValue) -> bool {
        match (a, b) {
            (
                ConceptValue::Handle { domain: da, .. },
                ConceptValue::Handle { domain: db, .. },
            ) if da == "grid" && db == "grid" => match (self.get_grid(a), self.get_grid(b)) {
                (Some(ga), Some(gb)) => ga.current == gb.current,
                _ => false,
            },
            (
                ConceptValue::Handle { domain: da, .. },
                ConceptValue::Handle { domain: db, .. },
            ) if da == "obj" && db == "obj" => match (self.get_obj(a), self.get_obj(b)) {
                (Some(oa), Some(ob)) => oa == ob,
                _ => false,
            },
            (ConceptValue::List(la), ConceptValue::List(lb)) => {
                la.len() == lb.len()
                    && la
                        .iter()
                        .zip(lb.iter())
                        .all(|(x, y)| self.values_equal(x, y))
            }
            _ => a == b,
        }
    }

    fn value_semantic_key(&self, v: &ConceptValue, out: &mut String) {
        use std::fmt::Write;
        if let Some(g) = self.get_grid(v) {
            let mut h = 0xcbf29ce484222325u64;
            for &c in &g.current.cells {
                h = h.wrapping_mul(0x100000001b3) ^ (c as u64);
            }
            let _ = write!(out, "G:{}x{}:{h:x}", g.current.height, g.current.width);
        } else if let Some(o) = self.get_obj(v) {
            let _ = write!(out, "O:{:x}:{}:{:?}", o.shape_sig, o.primary_color, o.bbox);
        } else if let ConceptValue::List(items) = v {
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
        if body.ast_cost() > 10 && support < 3 {
            return true;
        }
        if count_nested_filters(body) >= 3 {
            return true;
        }
        if let ConceptExpr::Call { concept, .. } = body {
            if let Some(&op) = self.cid_to_op.get(concept) {
                if !is_grid_or_obj_list_op(op) {
                    return true;
                }
            }
        }
        false
    }
}

/// Returns whether `op` produces a `Grid` or `List<VisualObject>` (eligible root for `Stitch` macros).
pub fn is_grid_or_obj_list_op(op: OgOp) -> bool {
    matches!(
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
            | OgOp::RenderOnBg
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
    )
}

/// Counts maximum nested `Filter` depth inside an expression (`M129c-3a`).
pub fn count_nested_filters(expr: &ConceptExpr) -> usize {
    match expr {
        ConceptExpr::Filter { list, pred } => {
            1 + count_nested_filters(list).max(count_nested_filters(pred))
        }
        ConceptExpr::Map { list, func } => {
            count_nested_filters(list).max(count_nested_filters(func))
        }
        ConceptExpr::Fold { list, init, func } => count_nested_filters(list)
            .max(count_nested_filters(init))
            .max(count_nested_filters(func)),
        ConceptExpr::Compose { first, second } => {
            count_nested_filters(first).max(count_nested_filters(second))
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => count_nested_filters(body),
        ConceptExpr::Call { args, .. } | ConceptExpr::RelMatch { args, .. } => {
            args.iter().map(count_nested_filters).max().unwrap_or(0)
        }
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) | ConceptExpr::And(items) => {
            items.iter().map(count_nested_filters).max().unwrap_or(0)
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => count_nested_filters(cond)
            .max(count_nested_filters(then_br))
            .max(count_nested_filters(else_br)),
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            count_nested_filters(cond).max(count_nested_filters(body))
        }
        ConceptExpr::Cmp { left, right, .. } => {
            count_nested_filters(left).max(count_nested_filters(right))
        }
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => 0,
    }
}

/// Zero-BFS `96d` visual feature vector for fast inner-loop `JepaProgramProposer` value scoring (`M129-3`).
pub fn encode_fast_grid_96d(grid: &Grid, bg: u8) -> Vec<f32> {
    let mut v = vec![0.0f32; 96];
    let h = grid.height.max(1) as f32;
    let w = grid.width.max(1) as f32;
    let total = grid.cell_count().max(1) as f32;
    let fg = grid.fg_count(bg) as f32;
    let counts = grid.color_counts();
    let distinct_fg = counts
        .iter()
        .enumerate()
        .filter(|(c, &n)| *c as u8 != bg && n > 0)
        .count() as f32;

    v[0] = (h / 30.0).clamp(0.0, 1.0);
    v[1] = (w / 30.0).clamp(0.0, 1.0);
    v[2] = (h / w).min(4.0) / 4.0;
    v[3] = fg / total;
    v[4] = distinct_fg / 9.0;
    for (c, &n) in counts.iter().enumerate() {
        v[5 + c] = n as f32 / total;
    }

    let mut sym_h = 0usize;
    let mut sym_v = 0usize;
    for r in 0..grid.height {
        for c in 0..grid.width {
            let cur = grid.cells[r * grid.width + c];
            if cur == grid.cells[r * grid.width + (grid.width - 1 - c)] {
                sym_h += 1;
            }
            if cur == grid.cells[(grid.height - 1 - r) * grid.width + c] {
                sym_v += 1;
            }
        }
    }
    v[21] = sym_h as f32 / total;
    v[22] = sym_v as f32 / total;

    if let Some((min_r, max_r, min_c, max_c)) = grid.fg_bbox(bg) {
        let bh = (max_r - min_r + 1) as f32;
        let bw = (max_c - min_c + 1) as f32;
        v[23] = bh / h;
        v[24] = bw / w;
        v[25] = fg / (bh * bw).max(1.0);
        v[26] = ((min_r + max_r) as f32 * 0.5) / h;
        v[27] = ((min_c + max_c) as f32 * 0.5) / w;
    }

    for br in 0..8usize {
        for bc in 0..8usize {
            let r0 = (br * grid.height) / 8;
            let r1 = (((br + 1) * grid.height) / 8).max(r0 + 1).min(grid.height);
            let c0 = (bc * grid.width) / 8;
            let c1 = (((bc + 1) * grid.width) / 8).max(c0 + 1).min(grid.width);
            let mut hit = 0usize;
            let mut cells = 0usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    cells += 1;
                    if grid.cells[r * grid.width + c] != bg {
                        hit += 1;
                    }
                }
            }
            v[32 + br * 8 + bc] = hit as f32 / cells.max(1) as f32;
        }
    }
    l2_normalize(&v)
}

/// Zero-BFS `96d` projection of an `ObjectList` for fast inner-loop value scoring (`M129-3`).
pub fn encode_fast_obj_list_96d(objs: &[VisualObject], base_grid: &Grid, bg: u8) -> Vec<f32> {
    if let Some(mut g) = Grid::filled(base_grid.height, base_grid.width, bg) {
        for o in objs {
            for &(r, c, cl) in &o.cells {
                g.set(r, c, cl);
            }
        }
        encode_fast_grid_96d(&g, bg)
    } else {
        vec![0.0f32; 96]
    }
}

/// Factorized `512d` visual + object-graph feature vector for any `Grid` (`M129-2`).
pub fn encode_grid_graph_512d(grid: &Grid, bg: u8) -> Vec<f32> {
    let mut v = vec![0.0f32; DEFAULT_CONCEPT_DIM];
    let h = grid.height.max(1) as f32;
    let w = grid.width.max(1) as f32;
    let total = grid.cell_count().max(1) as f32;
    let fg = grid.fg_count(bg) as f32;
    let counts = grid.color_counts();
    let distinct_fg = counts
        .iter()
        .enumerate()
        .filter(|(c, &n)| *c as u8 != bg && n > 0)
        .count() as f32;

    v[0] = (h / 30.0).clamp(0.0, 1.0);
    v[1] = (w / 30.0).clamp(0.0, 1.0);
    v[2] = (h / w).min(4.0) / 4.0;
    v[3] = fg / total;
    v[4] = distinct_fg / 9.0;
    for (c, &n) in counts.iter().enumerate() {
        v[5 + c] = n as f32 / total;
    }

    // Symmetry scores (21..23)
    let mut sym_h = 0usize;
    let mut sym_v = 0usize;
    for r in 0..grid.height {
        for c in 0..grid.width {
            let cur = grid.cells[r * grid.width + c];
            if cur == grid.cells[r * grid.width + (grid.width - 1 - c)] {
                sym_h += 1;
            }
            if cur == grid.cells[(grid.height - 1 - r) * grid.width + c] {
                sym_v += 1;
            }
        }
    }
    v[21] = sym_h as f32 / total;
    v[22] = sym_v as f32 / total;

    if let Some((min_r, max_r, min_c, max_c)) = grid.fg_bbox(bg) {
        let bh = (max_r - min_r + 1) as f32;
        let bw = (max_c - min_c + 1) as f32;
        v[23] = bh / h;
        v[24] = bw / w;
        v[25] = fg / (bh * bw).max(1.0);
        v[26] = ((min_r + max_r) as f32 * 0.5) / h;
        v[27] = ((min_c + max_c) as f32 * 0.5) / w;
    }

    // Coarse 8x8 foreground occupancy (32..96)
    for br in 0..8usize {
        for bc in 0..8usize {
            let r0 = (br * grid.height) / 8;
            let r1 = (((br + 1) * grid.height) / 8).max(r0 + 1).min(grid.height);
            let c0 = (bc * grid.width) / 8;
            let c1 = (((bc + 1) * grid.width) / 8).max(c0 + 1).min(grid.width);
            let mut hit = 0usize;
            let mut cells = 0usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    cells += 1;
                    if grid.cells[r * grid.width + c] != bg {
                        hit += 1;
                    }
                }
            }
            v[32 + br * 8 + bc] = hit as f32 / cells.max(1) as f32;
        }
    }

    // Multi-view object-graph features (96..128)
    let o4 = segment_grid(grid, bg, SegmentationMode::Conn4);
    let o8 = segment_grid(grid, bg, SegmentationMode::Conn8);
    let fill_stats = |dst: &mut [f32], objs: &[VisualObject]| {
        let n = objs.len() as f32;
        let denom = n.max(1.0);
        dst[0] = (n / 16.0).clamp(0.0, 1.0);
        dst[1] = objs.iter().filter(|o| o.has_hole).count() as f32 / denom;
        dst[2] = objs.iter().filter(|o| !o.has_hole).count() as f32 / denom;
        dst[3] = objs.iter().filter(|o| o.bbox_w() > o.bbox_h()).count() as f32 / denom;
        dst[4] = objs.iter().filter(|o| o.bbox_h() > o.bbox_w()).count() as f32 / denom;
        dst[5] = objs.iter().filter(|o| o.is_divider()).count() as f32 / denom;
        dst[6] = objs.iter().filter(|o| o.area == 1).count() as f32 / denom;
        dst[7] = objs.iter().filter(|o| o.touches_boundary()).count() as f32 / denom;
        dst[8] = objs
            .iter()
            .filter(|o| objs.iter().filter(|x| x.shape_sig == o.shape_sig).count() >= 2)
            .count() as f32
            / denom;
    };
    fill_stats(&mut v[96..105], &o4);
    fill_stats(&mut v[105..114], &o8);

    // Pairwise relational edge densities over 4-conn objects (114..128)
    let k = o4.len().min(12);
    let pairs = (k * k.saturating_sub(1)).max(1) as f32;
    let mut e_touch = 0usize;
    let mut e_inside = 0usize;
    let mut e_same_col = 0usize;
    let mut e_same_shp = 0usize;
    let mut e_align_h = 0usize;
    let mut e_align_v = 0usize;
    for i in 0..k {
        for j in 0..k {
            if i == j {
                continue;
            }
            if o4[i].cells_touching(&o4[j]) {
                e_touch += 1;
            }
            if o4[j].bbox_contains(&o4[i]) {
                e_inside += 1;
            }
            if o4[i].primary_color == o4[j].primary_color {
                e_same_col += 1;
            }
            if o4[i].shape_sig == o4[j].shape_sig {
                e_same_shp += 1;
            }
            if eval_binary_rel(OgOp::RelAlignedH, &o4[i], &o4[j]) {
                e_align_h += 1;
            }
            if eval_binary_rel(OgOp::RelAlignedV, &o4[i], &o4[j]) {
                e_align_v += 1;
            }
        }
    }
    v[114] = e_touch as f32 / pairs;
    v[115] = e_inside as f32 / pairs;
    v[116] = e_same_col as f32 / pairs;
    v[117] = e_same_shp as f32 / pairs;
    v[118] = e_align_h as f32 / pairs;
    v[119] = e_align_v as f32 / pairs;

    l2_normalize(&v)
}

/// Projects an intermediate `ObjectList` into the exact same `512d` space as grids (`M129-2`).
pub fn encode_object_list_512d(objs: &[VisualObject], base_grid: &Grid, bg: u8) -> Vec<f32> {
    if let Some(mut g) = Grid::filled(base_grid.height, base_grid.width, bg) {
        for o in objs {
            for &(r, c, cl) in &o.cells {
                g.set(r, c, cl);
            }
        }
        encode_grid_graph_512d(&g, bg)
    } else {
        vec![0.0f32; DEFAULT_CONCEPT_DIM]
    }
}

struct GridTopoSummary {
    z120: [f32; 120],
    euler_proxy: f32,
    enclosed_bg_frac: f32,
    enclosed_obj_frac: f32,
    boundary_fg_frac: f32,
    interior_fg_frac: f32,
    outline_fg_frac: f32,
    isolated_fg_frac: f32,
    endpoint_fg_frac: f32,
    junction_fg_frac: f32,
    cc4_cc8_gap: f32,
    sym_h: f32,
    sym_v: f32,
    sym_d1: f32,
    sym_d2: f32,
    sym_rot180: f32,
    bbox_sym_h: f32,
    bbox_sym_v: f32,
    ray_gap: [f32; 4],
    fg_run_len: [f32; 4],
    row_periods: [f32; 6],
    col_periods: [f32; 6],
    best_pr: usize,
    best_pc: usize,
    tile_ac: f32,
    n_objs: usize,
    area_stats: [f32; 4],
    row_q: [f32; 3],
    col_q: [f32; 3],
    centroid_r: f32,
    centroid_c: f32,
    bbox_hr: f32,
    bbox_wr: f32,
    row_occ8: [f32; 8],
    col_occ8: [f32; 8],
    occ4x4: [f32; 16],
    color_mask: u16,
    distinct_fg: usize,
    dom_fg: u8,
    shape_sigs: Vec<u64>,
    has_divider: bool,
    has_hollow: bool,
    is_tile_h2: bool,
    is_tile_v2: bool,
}

fn encode_grid_topo_summary(grid: &Grid, bg: u8) -> GridTopoSummary {
    let h = grid.height;
    let w = grid.width;
    let h_f = h.max(1) as f32;
    let w_f = w.max(1) as f32;
    let total = grid.cell_count().max(1);
    let total_f = total as f32;
    let fg = grid.fg_count(bg);
    let fg_f = fg as f32;
    let counts = grid.color_counts();
    let mut distinct_fg = 0usize;
    let mut dom_fg = bg;
    let mut dom_cnt = 0usize;
    let mut color_mask = 0u16;
    for (c, &n) in counts.iter().enumerate() {
        if c as u8 != bg && n > 0 {
            distinct_fg += 1;
            if c < 16 {
                color_mask |= 1u16 << c;
            }
            if n > dom_cnt {
                dom_cnt = n;
                dom_fg = c as u8;
            }
        }
    }

    let mut z120 = [0.0f32; 120];
    z120[0] = (h_f / 30.0).clamp(0.0, 1.0);
    z120[1] = (w_f / 30.0).clamp(0.0, 1.0);
    z120[2] = (h_f / w_f).min(4.0) / 4.0;
    z120[3] = fg_f / total_f;
    z120[4] = distinct_fg as f32 / 9.0;
    for (c, &n) in counts.iter().enumerate() {
        if 5 + c < 21 {
            z120[5 + c] = n as f32 / total_f;
        }
    }

    // Symmetries (H, V, D1, D2, Rot180)
    let mut sym_h_n = 0usize;
    let mut sym_v_n = 0usize;
    let mut sym_rot_n = 0usize;
    let mut sym_d1_n = 0usize;
    let mut sym_d2_n = 0usize;
    let mut d_tot = 0usize;
    for r in 0..h {
        let rr = h - 1 - r;
        for c in 0..w {
            let cc = w - 1 - c;
            let cur = grid.cells[r * w + c];
            if cur == grid.cells[r * w + cc] {
                sym_h_n += 1;
            }
            if cur == grid.cells[rr * w + c] {
                sym_v_n += 1;
            }
            if cur == grid.cells[rr * w + cc] {
                sym_rot_n += 1;
            }
            if h == w {
                d_tot += 1;
                if cur == grid.cells[c * w + r] {
                    sym_d1_n += 1;
                }
                if cur == grid.cells[(w - 1 - c) * w + (h - 1 - r)] {
                    sym_d2_n += 1;
                }
            }
        }
    }
    let sym_h = sym_h_n as f32 / total_f;
    let sym_v = sym_v_n as f32 / total_f;
    let sym_rot180 = sym_rot_n as f32 / total_f;
    let sym_d1 = if d_tot > 0 { sym_d1_n as f32 / d_tot as f32 } else { 0.0 };
    let sym_d2 = if d_tot > 0 { sym_d2_n as f32 / d_tot as f32 } else { 0.0 };
    z120[21] = sym_h;
    z120[22] = sym_v;

    // BBox & bbox-local H/V symmetries
    let mut bbox_hr = 0.0f32;
    let mut bbox_wr = 0.0f32;
    let mut bbox_sym_h = 0.0f32;
    let mut bbox_sym_v = 0.0f32;
    if let Some((min_r, max_r, min_c, max_c)) = grid.fg_bbox(bg) {
        let bh = max_r - min_r + 1;
        let bw = max_c - min_c + 1;
        bbox_hr = bh as f32 / h_f;
        bbox_wr = bw as f32 / w_f;
        z120[23] = bbox_hr;
        z120[24] = bbox_wr;
        z120[25] = fg_f / (bh * bw).max(1) as f32;
        z120[26] = ((min_r + max_r) as f32 * 0.5) / h_f;
        z120[27] = ((min_c + max_c) as f32 * 0.5) / w_f;
        let mut bsh = 0usize;
        let mut bsv = 0usize;
        for r in min_r..=max_r {
            for c in min_c..=max_c {
                let cur = grid.cells[r * w + c];
                if cur == grid.cells[r * w + (max_c - (c - min_c))] {
                    bsh += 1;
                }
                if cur == grid.cells[(max_r - (r - min_r)) * w + c] {
                    bsv += 1;
                }
            }
        }
        let bt = (bh * bw).max(1) as f32;
        bbox_sym_h = bsh as f32 / bt;
        bbox_sym_v = bsv as f32 / bt;
    }

    // Coarse 8x8 foreground occupancy (32..96) + 4x4 occupancy + 8-bin row/col occ
    let mut occ4x4 = [0.0f32; 16];
    let mut row_occ8 = [0.0f32; 8];
    let mut col_occ8 = [0.0f32; 8];
    for br in 0..8usize {
        let r0 = (br * h) / 8;
        let r1 = (((br + 1) * h) / 8).max(r0 + 1).min(h);
        for bc in 0..8usize {
            let c0 = (bc * w) / 8;
            let c1 = (((bc + 1) * w) / 8).max(c0 + 1).min(w);
            let mut hit = 0usize;
            let mut cells = 0usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    cells += 1;
                    if grid.cells[r * w + c] != bg {
                        hit += 1;
                    }
                }
            }
            let frac = hit as f32 / cells.max(1) as f32;
            z120[32 + br * 8 + bc] = frac;
            row_occ8[br] += frac * 0.125;
            col_occ8[bc] += frac * 0.125;
            occ4x4[(br / 2) * 4 + (bc / 2)] += frac * 0.25;
        }
    }

    // Global fg centroid, neighbor topology, and border flood enclosure
    let mut cr_sum = 0.0f32;
    let mut cc_sum = 0.0f32;
    let mut boundary_fg = 0usize;
    let mut interior_fg = 0usize;
    let mut outline_fg = 0usize;
    let mut isolated_fg = 0usize;
    let mut endpoint_fg = 0usize;
    let mut junction_fg = 0usize;
    for r in 0..h {
        for c in 0..w {
            if grid.cells[r * w + c] == bg {
                continue;
            }
            cr_sum += (r as f32 + 0.5) / h_f;
            cc_sum += (c as f32 + 0.5) / w_f;
            if r == 0 || r + 1 == h || c == 0 || c + 1 == w {
                boundary_fg += 1;
            }
            let mut n4 = 0u8;
            if r > 0 && grid.cells[(r - 1) * w + c] != bg {
                n4 += 1;
            }
            if r + 1 < h && grid.cells[(r + 1) * w + c] != bg {
                n4 += 1;
            }
            if c > 0 && grid.cells[r * w + (c - 1)] != bg {
                n4 += 1;
            }
            if c + 1 < w && grid.cells[r * w + (c + 1)] != bg {
                n4 += 1;
            }
            if n4 == 4 {
                interior_fg += 1;
            } else {
                outline_fg += 1;
            }
            if n4 == 0 {
                isolated_fg += 1;
            } else if n4 == 1 {
                endpoint_fg += 1;
            } else if n4 >= 3 {
                junction_fg += 1;
            }
        }
    }
    let fg_den = fg_f.max(1.0);
    let centroid_r = if fg > 0 { cr_sum / fg_f } else { 0.5 };
    let centroid_c = if fg > 0 { cc_sum / fg_f } else { 0.5 };
    let boundary_fg_frac = boundary_fg as f32 / fg_den;
    let interior_fg_frac = interior_fg as f32 / fg_den;
    let outline_fg_frac = outline_fg as f32 / fg_den;
    let isolated_fg_frac = isolated_fg as f32 / fg_den;
    let endpoint_fg_frac = endpoint_fg as f32 / fg_den;
    let junction_fg_frac = junction_fg as f32 / fg_den;

    // 4-conn flood from border bg cells to count enclosed bg cells and hole components
    let mut visited_out = vec![false; total];
    let mut queue = Vec::with_capacity(total / 2 + 1);
    for c in 0..w {
        for r in [0usize, h.saturating_sub(1)] {
            if h > 0 && grid.cells[r * w + c] == bg && !visited_out[r * w + c] {
                visited_out[r * w + c] = true;
                queue.push((r, c));
            }
        }
    }
    for r in 0..h {
        for c in [0usize, w.saturating_sub(1)] {
            if w > 0 && grid.cells[r * w + c] == bg && !visited_out[r * w + c] {
                visited_out[r * w + c] = true;
                queue.push((r, c));
            }
        }
    }
    let mut qhead = 0usize;
    while qhead < queue.len() {
        let (r, c) = queue[qhead];
        qhead += 1;
        if r > 0 && grid.cells[(r - 1) * w + c] == bg && !visited_out[(r - 1) * w + c] {
            visited_out[(r - 1) * w + c] = true;
            queue.push((r - 1, c));
        }
        if r + 1 < h && grid.cells[(r + 1) * w + c] == bg && !visited_out[(r + 1) * w + c] {
            visited_out[(r + 1) * w + c] = true;
            queue.push((r + 1, c));
        }
        if c > 0 && grid.cells[r * w + (c - 1)] == bg && !visited_out[r * w + (c - 1)] {
            visited_out[r * w + (c - 1)] = true;
            queue.push((r, c - 1));
        }
        if c + 1 < w && grid.cells[r * w + (c + 1)] == bg && !visited_out[r * w + (c + 1)] {
            visited_out[r * w + (c + 1)] = true;
            queue.push((r, c + 1));
        }
    }
    let mut enclosed_bg = 0usize;
    let mut hole_comps = 0usize;
    for idx in 0..total {
        if grid.cells[idx] == bg && !visited_out[idx] {
            enclosed_bg += 1;
            hole_comps += 1;
            visited_out[idx] = true;
            let mut hq = vec![idx];
            while let Some(cur) = hq.pop() {
                let r = cur / w;
                let c = cur % w;
                for (nr, nc) in [
                    (r.wrapping_sub(1), c),
                    (r + 1, c),
                    (r, c.wrapping_sub(1)),
                    (r, c + 1),
                ] {
                    if nr < h && nc < w {
                        let ni = nr * w + nc;
                        if grid.cells[ni] == bg && !visited_out[ni] {
                            visited_out[ni] = true;
                            enclosed_bg += 1;
                            hq.push(ni);
                        }
                    }
                }
            }
        }
    }
    let enclosed_bg_frac = enclosed_bg as f32 / total_f;

    // Collinear ray-gap density & mean contiguous fg run length along (H, V, D1, D2)
    let line_stats = |dr: isize, dc: isize| -> (f32, f32) {
        let mut gaps = 0usize;
        let mut runs = 0usize;
        let mut run_len_sum = 0usize;
        let mut line_cells = 0usize;
        let max_dim = h.max(w).max(1) as f32;
        for r0 in 0..h {
            for c0 in 0..w {
                let pr = r0 as isize - dr;
                let pc = c0 as isize - dc;
                if pr >= 0 && pr < h as isize && pc >= 0 && pc < w as isize {
                    continue;
                }
                let mut r = r0 as isize;
                let mut c = c0 as isize;
                let mut last_color: u8 = bg;
                let mut bg_since_last: usize = 0;
                let mut cur_color: u8 = bg;
                let mut cur_run: usize = 0;
                while r >= 0 && r < h as isize && c >= 0 && c < w as isize {
                    let cell = grid.cells[r as usize * w + c as usize];
                    line_cells += 1;
                    if cell != bg {
                        if cell == last_color && bg_since_last > 0 {
                            gaps += bg_since_last;
                        }
                        last_color = cell;
                        bg_since_last = 0;
                        if cell == cur_color {
                            cur_run += 1;
                        } else {
                            if cur_run > 0 {
                                runs += 1;
                                run_len_sum += cur_run;
                            }
                            cur_color = cell;
                            cur_run = 1;
                        }
                    } else {
                        if last_color != bg {
                            bg_since_last += 1;
                        }
                        if cur_run > 0 {
                            runs += 1;
                            run_len_sum += cur_run;
                            cur_run = 0;
                            cur_color = bg;
                        }
                    }
                    r += dr;
                    c += dc;
                }
                if cur_run > 0 {
                    runs += 1;
                    run_len_sum += cur_run;
                }
            }
        }
        let gap_d = gaps as f32 / line_cells.max(1) as f32;
        let mean_run = if runs > 0 {
            (run_len_sum as f32 / runs as f32) / max_dim
        } else {
            0.0
        };
        (gap_d, mean_run)
    };
    let (gh, rh) = line_stats(0, 1);
    let (gv, rv) = line_stats(1, 0);
    let (gd1, rd1) = line_stats(1, 1);
    let (gd2, rd2) = line_stats(1, -1);
    let ray_gap = [gh, gv, gd1, gd2];
    let fg_run_len = [rh, rv, rd1, rd2];

    // 2D periodic autocorrelation excess for periods 1..=6 (row & col)
    let mut row_periods = [0.0f32; 6];
    let mut col_periods = [0.0f32; 6];
    let mut best_pr = 0usize;
    let mut best_pr_v = 0.0f32;
    let mut best_pc = 0usize;
    let mut best_pc_v = 0.0f32;
    for p in 1..=6usize {
        if p < h {
            let mut eq = 0usize;
            let mut n = 0usize;
            for r in 0..(h - p) {
                for c in 0..w {
                    let a = grid.cells[r * w + c];
                    let b = grid.cells[(r + p) * w + c];
                    if a != bg || b != bg {
                        n += 1;
                        if a == b {
                            eq += 1;
                        }
                    }
                }
            }
            let ac = if n > 0 { eq as f32 / n as f32 } else { 0.0 };
            row_periods[p - 1] = ac;
            if ac > best_pr_v {
                best_pr_v = ac;
                best_pr = p;
            }
        }
        if p < w {
            let mut eq = 0usize;
            let mut n = 0usize;
            for r in 0..h {
                for c in 0..(w - p) {
                    let a = grid.cells[r * w + c];
                    let b = grid.cells[r * w + (c + p)];
                    if a != bg || b != bg {
                        n += 1;
                        if a == b {
                            eq += 1;
                        }
                    }
                }
            }
            let ac = if n > 0 { eq as f32 / n as f32 } else { 0.0 };
            col_periods[p - 1] = ac;
            if ac > best_pc_v {
                best_pc_v = ac;
                best_pc = p;
            }
        }
    }
    let tile_ac = if best_pr > 0 && best_pc > 0 && best_pr < h && best_pc < w {
        let mut eq = 0usize;
        let mut n = 0usize;
        for r in 0..(h - best_pr) {
            for c in 0..(w - best_pc) {
                let a = grid.cells[r * w + c];
                let b = grid.cells[(r + best_pr) * w + (c + best_pc)];
                if a != bg || b != bg {
                    n += 1;
                    if a == b {
                        eq += 1;
                    }
                }
            }
        }
        if n > 0 { eq as f32 / n as f32 } else { 0.0 }
    } else {
        best_pr_v.max(best_pc_v)
    };

    // Multi-view object-graph features (96..120)
    let o4 = segment_grid(grid, bg, SegmentationMode::Conn4);
    let o8 = segment_grid(grid, bg, SegmentationMode::Conn8);
    let fill_stats = |dst: &mut [f32], objs: &[VisualObject]| {
        let n = objs.len() as f32;
        let denom = n.max(1.0);
        dst[0] = (n / 16.0).clamp(0.0, 1.0);
        dst[1] = objs.iter().filter(|o| o.has_hole).count() as f32 / denom;
        dst[2] = objs.iter().filter(|o| !o.has_hole).count() as f32 / denom;
        dst[3] = objs.iter().filter(|o| o.bbox_w() > o.bbox_h()).count() as f32 / denom;
        dst[4] = objs.iter().filter(|o| o.bbox_h() > o.bbox_w()).count() as f32 / denom;
        dst[5] = objs.iter().filter(|o| o.is_divider()).count() as f32 / denom;
        dst[6] = objs.iter().filter(|o| o.area == 1).count() as f32 / denom;
        dst[7] = objs.iter().filter(|o| o.touches_boundary()).count() as f32 / denom;
        dst[8] = objs
            .iter()
            .filter(|o| objs.iter().filter(|x| x.shape_sig == o.shape_sig).count() >= 2)
            .count() as f32
            / denom;
    };
    fill_stats(&mut z120[96..105], &o4);
    fill_stats(&mut z120[105..114], &o8);

    let k = o4.len().min(12);
    let pairs = (k * k.saturating_sub(1)).max(1) as f32;
    let mut e_touch = 0usize;
    let mut e_inside = 0usize;
    let mut e_same_col = 0usize;
    let mut e_same_shp = 0usize;
    let mut e_align_h = 0usize;
    let mut e_align_v = 0usize;
    for i in 0..k {
        for j in 0..k {
            if i == j {
                continue;
            }
            if o4[i].cells_touching(&o4[j]) {
                e_touch += 1;
            }
            if o4[j].bbox_contains(&o4[i]) {
                e_inside += 1;
            }
            if o4[i].primary_color == o4[j].primary_color {
                e_same_col += 1;
            }
            if o4[i].shape_sig == o4[j].shape_sig {
                e_same_shp += 1;
            }
            if eval_binary_rel(OgOp::RelAlignedH, &o4[i], &o4[j]) {
                e_align_h += 1;
            }
            if eval_binary_rel(OgOp::RelAlignedV, &o4[i], &o4[j]) {
                e_align_v += 1;
            }
        }
    }
    z120[114] = e_touch as f32 / pairs;
    z120[115] = e_inside as f32 / pairs;
    z120[116] = e_same_col as f32 / pairs;
    z120[117] = e_same_shp as f32 / pairs;
    z120[118] = e_align_h as f32 / pairs;
    z120[119] = e_align_v as f32 / pairs;

    let cc4 = o4.len();
    let cc8 = o8.len();
    let euler_proxy = (cc4 as f32 - hole_comps as f32) / (cc4 + hole_comps).max(1) as f32;
    let cc4_cc8_gap = (cc4 as f32 - cc8 as f32) / cc4.max(1) as f32;
    let enclosed_obj_frac = if !o4.is_empty() {
        let mut inside_cnt = 0usize;
        for (i, oi) in o4.iter().enumerate() {
            if o4.iter()
                .enumerate()
                .any(|(j, oj)| i != j && oj.has_hole && oj.bbox_contains(oi))
            {
                inside_cnt += 1;
            }
        }
        inside_cnt as f32 / o4.len() as f32
    } else {
        0.0
    };

    let mut areas: Vec<f32> = o4.iter().map(|o| o.area as f32 / total_f).collect();
    areas.sort_by(|a, b| a.total_cmp(b));
    let area_stats = if areas.is_empty() {
        [0.0; 4]
    } else {
        let mn = areas[0];
        let mx = areas[areas.len() - 1];
        let mean = areas.iter().sum::<f32>() / areas.len() as f32;
        let var = areas.iter().map(|&a| (a - mean) * (a - mean)).sum::<f32>() / areas.len() as f32;
        [mx, mn, mean, var.sqrt()]
    };
    let mut rcs: Vec<f32> = o4
        .iter()
        .map(|o| (o.center_r2 as f32 * 0.5) / h_f)
        .collect();
    let mut ccs: Vec<f32> = o4
        .iter()
        .map(|o| (o.center_c2 as f32 * 0.5) / w_f)
        .collect();
    rcs.sort_by(|a, b| a.total_cmp(b));
    ccs.sort_by(|a, b| a.total_cmp(b));
    let quantiles = |vs: &[f32]| -> [f32; 3] {
        if vs.is_empty() {
            return [0.5; 3];
        }
        let n = vs.len() - 1;
        [vs[n / 4], vs[n / 2], vs[(n * 3) / 4]]
    };
    let has_divider = o4.iter().any(|o| o.is_divider());
    let has_hollow = o4.iter().any(|o| o.has_hole) || o8.iter().any(|o| o.has_hole);
    let shape_sigs: Vec<u64> = o4.iter().map(|o| o.shape_sig).collect();

    // Normalize `z120` to unit length so `0..120` matches `encode_grid_graph_512d` exactly.
    let norm = z120.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for x in &mut z120 {
            *x *= inv;
        }
    }

    GridTopoSummary {
        z120,
        euler_proxy,
        enclosed_bg_frac,
        enclosed_obj_frac,
        boundary_fg_frac,
        interior_fg_frac,
        outline_fg_frac,
        isolated_fg_frac,
        endpoint_fg_frac,
        junction_fg_frac,
        cc4_cc8_gap,
        sym_h,
        sym_v,
        sym_d1,
        sym_d2,
        sym_rot180,
        bbox_sym_h,
        bbox_sym_v,
        ray_gap,
        fg_run_len,
        row_periods,
        col_periods,
        best_pr,
        best_pc,
        tile_ac,
        n_objs: cc4,
        area_stats,
        row_q: quantiles(&rcs),
        col_q: quantiles(&ccs),
        centroid_r,
        centroid_c,
        bbox_hr,
        bbox_wr,
        row_occ8,
        col_occ8,
        occ4x4,
        color_mask,
        distinct_fg,
        dom_fg,
        shape_sigs,
        has_divider,
        has_hollow,
        is_tile_h2: false,
        is_tile_v2: false,
    }
}

/// Start offset of the `M141-1` Unified Visual Object-File Pure-Delta subspace inside `512d` keys.
pub const OBJECT_FILE_SUBSPACE_START: usize = 128;
/// Length (`268d`, slots `128..396`) of the `M141-1` Visual Object-File Pure-Delta subspace.
pub const OBJECT_FILE_SUBSPACE_LEN: usize = 268;
/// Start offset (`320..396`, `76d`) of the shared 3D Video <-> 2D Visual kinematic/relational bridge.
pub const SHARED_KINEMATIC_BRIDGE_START: usize = 320;
/// Length (`76d`) of the shared 3D Video <-> 2D Visual kinematic/relational bridge.
pub const SHARED_KINEMATIC_BRIDGE_LEN: usize = 76;

/// Domain-general pure-delta object-file kinematic & relational summary (`M141-1`, `R-371`–`R-374`).
///
/// Populated identically from 2D `VisualObject` transitions (`object_graph.rs`) and `M139` 3D
/// persistent slot trajectories (`VideoTrajectoryScene` / `SlotTrack3D` in `video_concepts.rs`)
/// so both domains share the exact `320..396` Hopfield subspace without hardcoded task dictionaries.
#[derive(Debug, Clone, Default)]
pub struct SharedObjectFileDeltaSummary {
    pub active_count_delta: f32,
    pub persist_frac: f32,
    pub displaced_frac: f32,
    pub appeared_frac: f32,
    pub disappeared_frac: f32,
    pub mean_disp_x: f32,
    pub mean_disp_y: f32,
    pub mean_disp_mag: f32,
    pub max_disp_mag: f32,
    pub axis_align_x_vs_y: f32,
    pub coherent_motion: f32,
    pub boundary_clearance_delta: f32,
    pub touched_boundary_delta: f32,
    pub centered_delta: f32,
    pub pair_min_clearance_delta: f32,
    pub pair_contact_delta: f32,
    pub causal_reach_proxy: f32,
    pub enclosure_or_occlusion_delta: f32,
    pub occluded_continuity_proxy: f32,
    pub depth_or_overlap_order_delta: f32,
    pub appearance_drift_in_place: f32,
    pub appearance_stability: f32,
    pub radius_or_area_growth: f32,
    pub radius_or_area_shrink: f32,
    pub symmetry_gain: f32,
    pub periodicity_or_repetition_gain: f32,
    pub spatial_order_gain: f32,
    pub copy_multiplicity_delta: f32,
}

/// Maps a [`SharedObjectFileDeltaSummary`] into the `76d` shared 3D-video <-> 2D-visual subspace
/// (`slots 320..396` of the `512d` Hopfield key; strictly `0.0` when all summary fields are `0.0`).
pub fn encode_shared_object_file_kinematic_bridge_76d(s: &SharedObjectFileDeltaSummary) -> [f32; SHARED_KINEMATIC_BRIDGE_LEN] {
    let raw = [
        s.active_count_delta.clamp(-1.0, 1.0),
        s.persist_frac.clamp(-1.0, 1.0),
        s.displaced_frac.clamp(-1.0, 1.0),
        s.appeared_frac.clamp(-1.0, 1.0),
        s.disappeared_frac.clamp(-1.0, 1.0),
        s.mean_disp_x.clamp(-1.0, 1.0),
        s.mean_disp_y.clamp(-1.0, 1.0),
        s.mean_disp_mag.clamp(-1.0, 1.0),
        s.max_disp_mag.clamp(-1.0, 1.0),
        s.axis_align_x_vs_y.clamp(-1.0, 1.0),
        s.coherent_motion.clamp(-1.0, 1.0),
        s.boundary_clearance_delta.clamp(-1.0, 1.0),
        s.touched_boundary_delta.clamp(-1.0, 1.0),
        s.centered_delta.clamp(-1.0, 1.0),
        s.pair_min_clearance_delta.clamp(-1.0, 1.0),
        s.pair_contact_delta.clamp(-1.0, 1.0),
        s.causal_reach_proxy.clamp(-1.0, 1.0),
        s.enclosure_or_occlusion_delta.clamp(-1.0, 1.0),
        s.occluded_continuity_proxy.clamp(-1.0, 1.0),
        s.depth_or_overlap_order_delta.clamp(-1.0, 1.0),
        s.appearance_drift_in_place.clamp(-1.0, 1.0),
        s.appearance_stability.clamp(-1.0, 1.0),
        s.radius_or_area_growth.clamp(-1.0, 1.0),
        s.radius_or_area_shrink.clamp(-1.0, 1.0),
        s.symmetry_gain.clamp(-1.0, 1.0),
        s.periodicity_or_repetition_gain.clamp(-1.0, 1.0),
        s.spatial_order_gain.clamp(-1.0, 1.0),
        s.copy_multiplicity_delta.clamp(-1.0, 1.0),
    ];
    let mut out = [0.0f32; SHARED_KINEMATIC_BRIDGE_LEN];
    // 0..28: signed universal invariants
    out[..28].copy_from_slice(&raw);
    // 28..56: rectified positive/negative channel splits for asymmetric Hopfield matching
    for k in 0..14 {
        let v = raw[k];
        out[28 + 2 * k] = v.max(0.0);
        out[28 + 2 * k + 1] = (-v).max(0.0);
    }
    // 56..76: domain-general relational/kinematic conjunctions (Gentner systematicity, R-372)
    out[56] = raw[2].max(0.0) * (-raw[11]).max(0.0); // displaced & approached boundary
    out[57] = raw[2].max(0.0) * raw[12].max(0.0); // displaced & touched boundary
    out[58] = raw[2].max(0.0) * (-raw[14]).max(0.0); // displaced & approached pair contact
    out[59] = raw[2].max(0.0) * raw[13].max(0.0); // displaced & centered
    out[60] = raw[2].max(0.0) * raw[10].max(0.0); // coherent rigid translation
    out[61] = raw[1].max(0.0) * raw[20].max(0.0); // static identity & appearance drift
    out[62] = raw[1].max(0.0) * raw[21].max(0.0); // static identity & stable appearance
    out[63] = raw[4].max(0.0) * (-raw[0]).max(0.0); // selective object deletion
    out[64] = raw[3].max(0.0) * raw[0].max(0.0); // object creation / spawning
    out[65] = raw[3].max(0.0) * raw[27].max(0.0); // copy / duplication multiplicity
    out[66] = raw[17].max(0.0) * raw[18].max(0.0); // enclosure / occluded continuity
    out[67] = (-raw[17]).max(0.0) * raw[22].max(0.0); // hole/enclosure filled via growth
    out[68] = raw[15].max(0.0) * raw[16].max(0.0); // contact & causal chain reach
    out[69] = raw[22].max(0.0) * (-raw[11]).max(0.0); // extended toward boundary
    out[70] = raw[23].max(0.0) * raw[4].max(0.0); // shrink & selective pruning
    out[71] = raw[24].max(0.0) * raw[3].max(0.0); // symmetry completion via added cells
    out[72] = raw[25].max(0.0) * raw[3].max(0.0); // periodic repetition / tiling
    out[73] = raw[26].max(0.0) * raw[2].max(0.0); // spatial reordering / alignment
    out[74] = raw[5].abs() * (-raw[11]).max(0.0); // horizontal boundary approach
    out[75] = raw[6].abs() * (-raw[11]).max(0.0); // vertical boundary approach
    out
}

#[derive(Clone)]
struct ObjectFileDesc {
    cx: f32,
    cy: f32,
    w_norm: f32,
    h_norm: f32,
    area_norm: f32,
    fill_ratio: f32,
    aspect: f32,
    has_hole: f32,
    is_rect: f32,
    is_divider: f32,
    is_tiny: f32,
    border_l: f32,
    border_r: f32,
    border_t: f32,
    border_b: f32,
    min_border: f32,
    color_rank_norm: f32,
    sym_h: f32,
    sym_v: f32,
    distinct_colors: f32,
    shape_sig: u64,
    primary_color: u8,
    area: usize,
    bbox: (usize, usize, usize, usize),
    feat: [f32; 11],
}

fn extract_object_file_descs(g: &Grid, bg: u8) -> (Vec<ObjectFileDesc>, usize) {
    let mut objs = segment_grid(g, bg, SegmentationMode::Conn4);
    let multi_objs = segment_grid(g, bg, SegmentationMode::Multicolor4);
    let multi_color_cnt = multi_objs
        .iter()
        .filter(|o| {
            let mut m = 0u16;
            for &(_, _, c) in &o.cells {
                m |= 1u16 << (c.min(15));
            }
            m.count_ones() >= 2
        })
        .count();
    if objs.len() > 32 {
        objs.sort_by(|a, b| {
            b.area
                .cmp(&a.area)
                .then_with(|| a.bbox.cmp(&b.bbox))
        });
        objs.truncate(32);
    }
    let h = g.height.max(1) as f32;
    let w = g.width.max(1) as f32;
    let total_cells = (g.height * g.width).max(1) as f32;

    // Color-label-agnostic frequency ranks within the grid (`0..=9` never leaked directly!).
    let mut color_counts = [0usize; 10];
    for &c in &g.cells {
        if c != bg && (c as usize) < 10 {
            color_counts[c as usize] += 1;
        }
    }
    let mut active_colors: Vec<(usize, usize)> = color_counts
        .iter()
        .enumerate()
        .filter(|&(_, &cnt)| cnt > 0)
        .map(|(c, &cnt)| (c, cnt))
        .collect();
    active_colors.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut color_rank = [0.0f32; 10];
    let n_ac = active_colors.len().max(1) as f32;
    for (rank, &(c, _)) in active_colors.iter().enumerate() {
        color_rank[c] = (rank as f32 + 1.0) / n_ac;
    }

    let mut out = Vec::with_capacity(objs.len());
    for o in &objs {
        let (r0, r1, c0, c1) = o.bbox;
        let bh = (r1.saturating_sub(r0) + 1).max(1);
        let bw = (c1.saturating_sub(c0) + 1).max(1);
        let cy = (o.center_r2 as f32) / (2.0 * h);
        let cx = (o.center_c2 as f32) / (2.0 * w);
        let h_norm = bh as f32 / h;
        let w_norm = bw as f32 / w;
        let area_norm = o.area as f32 / total_cells;
        let fill_ratio = (o.area as f32 / (bh * bw) as f32).clamp(0.0, 1.0);
        let aspect = (bh as f32 - bw as f32) / (bh + bw) as f32;
        let border_t = r0 as f32 / h;
        let border_b = (g.height.saturating_sub(1).saturating_sub(r1)) as f32 / h;
        let border_l = c0 as f32 / w;
        let border_r = (g.width.saturating_sub(1).saturating_sub(c1)) as f32 / w;
        let min_border = border_t.min(border_b).min(border_l).min(border_r);

        // Local per-object H/V symmetry (palette-agnostic occupancy).
        let mut occ = vec![false; bh * bw];
        let mut cmask = 0u16;
        for &(r, c, col) in &o.cells {
            if r >= r0 && r <= r1 && c >= c0 && c <= c1 {
                occ[(r - r0) * bw + (c - c0)] = true;
            }
            cmask |= 1u16 << (col.min(15));
        }
        let mut sh = 0usize;
        let mut sv = 0usize;
        for rr in 0..bh {
            for cc in 0..bw {
                if occ[rr * bw + cc] {
                    if occ[rr * bw + (bw - 1 - cc)] {
                        sh += 1;
                    }
                    if occ[(bh - 1 - rr) * bw + cc] {
                        sv += 1;
                    }
                }
            }
        }
        let denom = o.area.max(1) as f32;
        let sym_h = sh as f32 / denom;
        let sym_v = sv as f32 / denom;
        let has_hole = if o.has_hole { 1.0 } else { 0.0 };
        let is_rect = if o.is_rect { 1.0 } else { 0.0 };
        let is_divider = if o.is_divider_h || o.is_divider_v { 1.0 } else { 0.0 };
        let is_tiny = if o.area <= 1 { 1.0 } else { 0.0 };
        let cr = if (o.primary_color as usize) < 10 {
            color_rank[o.primary_color as usize]
        } else {
            0.5
        };

        let raw_f = [
            cx,
            cy,
            w_norm,
            h_norm,
            area_norm.sqrt(),
            fill_ratio,
            aspect,
            has_hole,
            is_rect,
            sym_h,
            sym_v,
        ];
        let fnrm = raw_f.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
        let mut feat = [0.0f32; 11];
        for k in 0..11 {
            feat[k] = raw_f[k] / fnrm;
        }
        out.push(ObjectFileDesc {
            cx,
            cy,
            w_norm,
            h_norm,
            area_norm,
            fill_ratio,
            aspect,
            has_hole,
            is_rect,
            is_divider,
            is_tiny,
            border_l,
            border_r,
            border_t,
            border_b,
            min_border,
            color_rank_norm: cr,
            sym_h,
            sym_v,
            distinct_colors: cmask.count_ones() as f32,
            shape_sig: o.shape_sig,
            primary_color: o.primary_color,
            area: o.area,
            bbox: o.bbox,
            feat,
        });
    }
    (out, multi_color_cnt)
}

fn pairwise_bbox_clear_norm(a: &ObjectFileDesc, b: &ObjectFileDesc, h: f32, w: f32) -> f32 {
    let dr = if a.bbox.1 < b.bbox.0 {
        (b.bbox.0 - a.bbox.1) as f32 / h
    } else if b.bbox.1 < a.bbox.0 {
        (a.bbox.0 - b.bbox.1) as f32 / h
    } else {
        0.0
    };
    let dc = if a.bbox.3 < b.bbox.2 {
        (b.bbox.2 - a.bbox.3) as f32 / w
    } else if b.bbox.3 < a.bbox.2 {
        (a.bbox.2 - b.bbox.3) as f32 / w
    } else {
        0.0
    };
    dr.hypot(dc)
}

struct SceneObjStats {
    mean_min_clear: f32,
    min_pair_clear: f32,
    mean_border: f32,
    border_l: f32,
    border_r: f32,
    border_t: f32,
    border_b: f32,
    touch_border_frac: f32,
    centered_frac: f32,
    spread_r: f32,
    spread_c: f32,
    largest_frac: f32,
    smallest_frac: f32,
    unique_shape_frac: f32,
    repeated_shape_frac: f32,
    hollow_frac: f32,
    rect_frac: f32,
    tiny_frac: f32,
    divider_frac: f32,
    sym_h_mean: f32,
    sym_v_mean: f32,
    fill_mean: f32,
    area_std: f32,
    order_c_area: f32,
    order_r_area: f32,
    order_c_h: f32,
    order_r_w: f32,
    rel14: [f32; 14],
    anchor6: [f32; 6],
    colors_per_obj: f32,
    mono_frac: f32,
}

fn summarize_object_files(objs: &[ObjectFileDesc], h: f32, w: f32) -> SceneObjStats {
    let n = objs.len();
    if n == 0 {
        return SceneObjStats {
            mean_min_clear: 0.0,
            min_pair_clear: 0.0,
            mean_border: 0.0,
            border_l: 0.0,
            border_r: 0.0,
            border_t: 0.0,
            border_b: 0.0,
            touch_border_frac: 0.0,
            centered_frac: 0.0,
            spread_r: 0.0,
            spread_c: 0.0,
            largest_frac: 0.0,
            smallest_frac: 0.0,
            unique_shape_frac: 0.0,
            repeated_shape_frac: 0.0,
            hollow_frac: 0.0,
            rect_frac: 0.0,
            tiny_frac: 0.0,
            divider_frac: 0.0,
            sym_h_mean: 0.0,
            sym_v_mean: 0.0,
            fill_mean: 0.0,
            area_std: 0.0,
            order_c_area: 0.0,
            order_r_area: 0.0,
            order_c_h: 0.0,
            order_r_w: 0.0,
            rel14: [0.0; 14],
            anchor6: [0.0; 6],
            colors_per_obj: 0.0,
            mono_frac: 0.0,
        };
    }
    let nf = n as f32;
    let mean_r = objs.iter().map(|o| o.cy).sum::<f32>() / nf;
    let mean_c = objs.iter().map(|o| o.cx).sum::<f32>() / nf;
    let spread_r = (objs.iter().map(|o| (o.cy - mean_r).powi(2)).sum::<f32>() / nf).sqrt();
    let spread_c = (objs.iter().map(|o| (o.cx - mean_c).powi(2)).sum::<f32>() / nf).sqrt();
    let mean_area = objs.iter().map(|o| o.area_norm).sum::<f32>() / nf;
    let area_std = (objs.iter().map(|o| (o.area_norm - mean_area).powi(2)).sum::<f32>() / nf).sqrt();

    let mut max_a = 0usize;
    let mut min_a = usize::MAX;
    let mut largest_idx = 0usize;
    let mut shape_cnts: HashMap<u64, usize> = HashMap::new();
    for (i, o) in objs.iter().enumerate() {
        if o.area > max_a {
            max_a = o.area;
            largest_idx = i;
        }
        min_a = min_a.min(o.area);
        *shape_cnts.entry(o.shape_sig).or_insert(0) += 1;
    }
    let unique_shape = objs
        .iter()
        .filter(|o| shape_cnts.get(&o.shape_sig).copied().unwrap_or(0) == 1)
        .count() as f32
        / nf;
    let repeated_shape = 1.0 - unique_shape;
    let largest_frac = objs.iter().filter(|o| o.area == max_a).count() as f32 / nf;
    let smallest_frac = objs.iter().filter(|o| o.area == min_a).count() as f32 / nf;

    let mut mean_min_clear = 0.0f32;
    let mut min_pair_clear = 1.0f32;
    let mut rel14 = [0.0f32; 14];
    let mut anchor6 = [0.0f32; 6];
    let mut ord_ca = 0.0f32;
    let mut ord_ra = 0.0f32;
    let mut ord_ch = 0.0f32;
    let mut ord_rw = 0.0f32;
    let mut ord_pairs = 0.0f32;

    if n >= 2 {
        let mut pair_cnt = 0.0f32;
        for i in 0..n {
            let mut best_c = 1.5f32;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let clr = pairwise_bbox_clear_norm(&objs[i], &objs[j], h, w);
                if clr < best_c {
                    best_c = clr;
                }
                if clr < min_pair_clear {
                    min_pair_clear = clr;
                }
                if j > i {
                    pair_cnt += 1.0;
                    let a = &objs[i];
                    let b = &objs[j];
                    let dr = b.cy - a.cy;
                    let dc = b.cx - a.cx;
                    if a.bbox.1 < b.bbox.0 {
                        rel14[0] += 1.0; // above
                    }
                    if b.bbox.1 < a.bbox.0 {
                        rel14[1] += 1.0; // below
                    }
                    if a.bbox.3 < b.bbox.2 {
                        rel14[2] += 1.0; // left
                    }
                    if b.bbox.3 < a.bbox.2 {
                        rel14[3] += 1.0; // right
                    }
                    if dr.abs() <= 0.12 {
                        rel14[4] += 1.0; // aligned_row
                    }
                    if dc.abs() <= 0.12 {
                        rel14[5] += 1.0; // aligned_col
                    }
                    let adj4 = (a.bbox.1 + 1 == b.bbox.0 || b.bbox.1 + 1 == a.bbox.0)
                        && a.bbox.2 <= b.bbox.3
                        && b.bbox.2 <= a.bbox.3
                        || (a.bbox.3 + 1 == b.bbox.2 || b.bbox.3 + 1 == a.bbox.2)
                            && a.bbox.0 <= b.bbox.1
                            && b.bbox.0 <= a.bbox.1;
                    let adj8 = a.bbox.0 <= b.bbox.1 + 1
                        && b.bbox.0 <= a.bbox.1 + 1
                        && a.bbox.2 <= b.bbox.3 + 1
                        && b.bbox.2 <= a.bbox.3 + 1;
                    if adj4 {
                        rel14[6] += 1.0;
                    }
                    if adj8 {
                        rel14[7] += 1.0;
                    }
                    let enc = (a.bbox.0 >= b.bbox.0
                        && a.bbox.1 <= b.bbox.1
                        && a.bbox.2 >= b.bbox.2
                        && a.bbox.3 <= b.bbox.3)
                        || (b.bbox.0 >= a.bbox.0
                            && b.bbox.1 <= a.bbox.1
                            && b.bbox.2 >= a.bbox.2
                            && b.bbox.3 <= a.bbox.3);
                    let ovl = a.bbox.0 <= b.bbox.1
                        && b.bbox.0 <= a.bbox.1
                        && a.bbox.2 <= b.bbox.3
                        && b.bbox.2 <= a.bbox.3;
                    if enc {
                        rel14[8] += 1.0;
                    }
                    if ovl {
                        rel14[9] += 1.0;
                    }
                    if a.shape_sig == b.shape_sig {
                        rel14[10] += 1.0;
                    }
                    if a.area == b.area {
                        rel14[11] += 1.0;
                    }
                    if a.primary_color == b.primary_color {
                        rel14[12] += 1.0;
                    }
                    if a.has_hole > 0.5 && b.has_hole > 0.5 {
                        rel14[13] += 1.0;
                    }
                    // Monotonic spatial-order Kendall proxy
                    let da = b.area as f32 - a.area as f32;
                    let dh = b.h_norm - a.h_norm;
                    let dw = b.w_norm - a.w_norm;
                    if dc.abs() > 1e-4 && da.abs() > 1e-4 {
                        ord_ca += if dc * da > 0.0 { 1.0 } else { -1.0 };
                    }
                    if dr.abs() > 1e-4 && da.abs() > 1e-4 {
                        ord_ra += if dr * da > 0.0 { 1.0 } else { -1.0 };
                    }
                    if dc.abs() > 1e-4 && dh.abs() > 1e-4 {
                        ord_ch += if dc * dh > 0.0 { 1.0 } else { -1.0 };
                    }
                    if dr.abs() > 1e-4 && dw.abs() > 1e-4 {
                        ord_rw += if dr * dw > 0.0 { 1.0 } else { -1.0 };
                    }
                    ord_pairs += 1.0;
                }
            }
            mean_min_clear += best_c.min(1.0) / nf;
        }
        if pair_cnt > 0.0 {
            for r in &mut rel14 {
                *r /= pair_cnt;
            }
        }
        if ord_pairs > 0.0 {
            ord_ca /= ord_pairs;
            ord_ra /= ord_pairs;
            ord_ch /= ord_pairs;
            ord_rw /= ord_pairs;
        }
        // Directed relations relative to largest/divider anchor
        let anc = &objs[largest_idx];
        let mut an_n = 0.0f32;
        for (i, o) in objs.iter().enumerate() {
            if i == largest_idx {
                continue;
            }
            an_n += 1.0;
            if o.bbox.1 < anc.bbox.0 {
                anchor6[0] += 1.0;
            }
            if o.bbox.0 > anc.bbox.1 {
                anchor6[1] += 1.0;
            }
            if o.bbox.3 < anc.bbox.2 {
                anchor6[2] += 1.0;
            }
            if o.bbox.2 > anc.bbox.3 {
                anchor6[3] += 1.0;
            }
            if o.bbox.0 >= anc.bbox.0
                && o.bbox.1 <= anc.bbox.1
                && o.bbox.2 >= anc.bbox.2
                && o.bbox.3 <= anc.bbox.3
            {
                anchor6[4] += 1.0;
            }
            if pairwise_bbox_clear_norm(o, anc, h, w) <= (1.5 / h.min(w)) {
                anchor6[5] += 1.0;
            }
        }
        if an_n > 0.0 {
            for a in &mut anchor6 {
                *a /= an_n;
            }
        }
    } else {
        min_pair_clear = 0.0;
    }

    SceneObjStats {
        mean_min_clear,
        min_pair_clear: min_pair_clear.min(1.0),
        mean_border: objs.iter().map(|o| o.min_border).sum::<f32>() / nf,
        border_l: objs.iter().map(|o| o.border_l).sum::<f32>() / nf,
        border_r: objs.iter().map(|o| o.border_r).sum::<f32>() / nf,
        border_t: objs.iter().map(|o| o.border_t).sum::<f32>() / nf,
        border_b: objs.iter().map(|o| o.border_b).sum::<f32>() / nf,
        touch_border_frac: objs.iter().filter(|o| o.min_border <= 1e-4).count() as f32 / nf,
        centered_frac: objs
            .iter()
            .filter(|o| (o.cx - 0.5).abs() <= 0.18 && (o.cy - 0.5).abs() <= 0.18)
            .count() as f32
            / nf,
        spread_r,
        spread_c,
        largest_frac,
        smallest_frac,
        unique_shape_frac: unique_shape,
        repeated_shape_frac: repeated_shape,
        hollow_frac: objs.iter().map(|o| o.has_hole).sum::<f32>() / nf,
        rect_frac: objs.iter().map(|o| o.is_rect).sum::<f32>() / nf,
        tiny_frac: objs.iter().map(|o| o.is_tiny).sum::<f32>() / nf,
        divider_frac: objs.iter().map(|o| o.is_divider).sum::<f32>() / nf,
        sym_h_mean: objs.iter().map(|o| o.sym_h).sum::<f32>() / nf,
        sym_v_mean: objs.iter().map(|o| o.sym_v).sum::<f32>() / nf,
        fill_mean: objs.iter().map(|o| o.fill_ratio).sum::<f32>() / nf,
        area_std,
        order_c_area: ord_ca,
        order_r_area: ord_ra,
        order_c_h: ord_ch,
        order_r_w: ord_rw,
        rel14,
        anchor6,
        colors_per_obj: objs.iter().map(|o| o.distinct_colors).sum::<f32>() / nf,
        mono_frac: objs.iter().filter(|o| o.distinct_colors <= 1.0).count() as f32 / nf,
    }
}

/// Computes the `268d` pure-delta Visual Object-File transition descriptor (`slots 128..396`)
/// via innate soft cosine-attention reviewing (`R-371`–`R-374`, zero Hungarian/bipartite matcher,
/// strictly `0.0` on identity grids and invariant to arbitrary non-bg palette permutation).
fn encode_object_file_delta_268d(gi: &Grid, go: &Grid) -> [f32; OBJECT_FILE_SUBSPACE_LEN] {
    if gi == go {
        return [0.0f32; OBJECT_FILE_SUBSPACE_LEN];
    }
    let bg_i = gi.most_frequent_color();
    let bg_o = go.most_frequent_color();
    let (in_objs, in_mc) = extract_object_file_descs(gi, bg_i);
    let (out_objs, out_mc) = extract_object_file_descs(go, bg_o);
    let hi = gi.height.max(1) as f32;
    let wi = gi.width.max(1) as f32;
    let ho = go.height.max(1) as f32;
    let wo = go.width.max(1) as f32;

    let si = summarize_object_files(&in_objs, hi, wi);
    let so = summarize_object_files(&out_objs, ho, wo);

    let ni = in_objs.len();
    let no = out_objs.len();
    let same_dims = gi.height == go.height && gi.width == go.width;

    // Soft cosine-attention object-file reviewing (exact Slot-Attention / Hopfield inner product).
    let mut persist_unmoved = 0.0f32;
    let mut displaced = 0.0f32;
    let mut recolored_in_place = 0.0f32;
    let mut deleted = 0.0f32;
    let mut spawned = 0.0f32;
    let mut copy_mult = 0.0f32;
    let mut mean_dr = 0.0f32;
    let mut mean_dc = 0.0f32;
    let mut max_dr = 0.0f32;
    let mut max_dc = 0.0f32;
    let mut mean_disp = 0.0f32;
    let mut max_disp = 0.0f32;
    let mut d_area_m = 0.0f32;
    let mut d_w_m = 0.0f32;
    let mut d_h_m = 0.0f32;
    let mut d_fill_m = 0.0f32;
    let mut d_aspect_m = 0.0f32;
    let mut d_hole_filled = 0.0f32;
    let mut d_hole_created = 0.0f32;
    let mut d_sym_h_m = 0.0f32;
    let mut d_sym_v_m = 0.0f32;
    let mut disp_sq_r = 0.0f32;
    let mut disp_sq_c = 0.0f32;
    let mut color_rank_drift_m = 0.0f32;
    let mut largest_kept = 0.0f32;
    let mut smallest_kept = 0.0f32;
    let mut top_kept = 0.0f32;
    let mut bot_kept = 0.0f32;
    let mut left_kept = 0.0f32;
    let mut right_kept = 0.0f32;

    if ni > 0 && no > 0 {
        let mut sims = vec![0.0f32; ni * no];
        for (i, a) in in_objs.iter().enumerate() {
            for (j, b) in out_objs.iter().enumerate() {
                let mut dot = 0.0f32;
                for k in 0..11 {
                    dot += a.feat[k] * b.feat[k];
                }
                let shape_b = if a.shape_sig == b.shape_sig { 0.35 } else { 0.0 };
                let pos_d = (a.cx - b.cx).hypot(a.cy - b.cy);
                let pos_b = if pos_d < 0.03 { 0.25 } else { 0.0 };
                sims[i * no + j] = dot + shape_b + pos_b;
            }
        }
        let max_a_in = in_objs.iter().map(|o| o.area).max().unwrap_or(0);
        let min_a_in = in_objs.iter().map(|o| o.area).min().unwrap_or(0);
        let min_r_in = in_objs.iter().map(|o| o.cy).fold(f32::INFINITY, f32::min);
        let max_r_in = in_objs.iter().map(|o| o.cy).fold(f32::NEG_INFINITY, f32::max);
        let min_c_in = in_objs.iter().map(|o| o.cx).fold(f32::INFINITY, f32::min);
        let max_c_in = in_objs.iter().map(|o| o.cx).fold(f32::NEG_INFINITY, f32::max);

        let mut in_att_mass = vec![0.0f32; ni];
        let beta = 8.0f32;
        for (i, a) in in_objs.iter().enumerate() {
            let row = &sims[i * no..(i + 1) * no];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut z = 0.0f32;
            let mut best_j = 0usize;
            for (j, &v) in row.iter().enumerate() {
                z += ((v - m) * beta).exp();
                if v == m {
                    best_j = j;
                }
            }
            let z_inv = 1.0 / z.max(1e-8);
            let mut exp_cx = 0.0f32;
            let mut exp_cy = 0.0f32;
            let mut exp_area = 0.0f32;
            let mut exp_w = 0.0f32;
            let mut exp_h = 0.0f32;
            let mut exp_fill = 0.0f32;
            let mut exp_asp = 0.0f32;
            let mut exp_hole = 0.0f32;
            let mut exp_sh = 0.0f32;
            let mut exp_sv = 0.0f32;
            let mut exp_cr = 0.0f32;
            for (j, b) in out_objs.iter().enumerate() {
                let w_ij = ((row[j] - m) * beta).exp() * z_inv;
                exp_cx += w_ij * b.cx;
                exp_cy += w_ij * b.cy;
                exp_area += w_ij * b.area_norm;
                exp_w += w_ij * b.w_norm;
                exp_h += w_ij * b.h_norm;
                exp_fill += w_ij * b.fill_ratio;
                exp_asp += w_ij * b.aspect;
                exp_hole += w_ij * b.has_hole;
                exp_sh += w_ij * b.sym_h;
                exp_sv += w_ij * b.sym_v;
                exp_cr += w_ij * b.color_rank_norm;
            }
            let dr = exp_cy - a.cy;
            let dc = exp_cx - a.cx;
            let dm = dr.hypot(dc);
            let matched_ok = m >= 0.88;
            let b_best = &out_objs[best_j];
            if matched_ok {
                if dm < 0.04 {
                    if (b_best.color_rank_norm - a.color_rank_norm).abs() > 0.05
                        || (same_dims && b_best.primary_color != a.primary_color)
                    {
                        recolored_in_place += 1.0;
                    } else {
                        persist_unmoved += 1.0;
                    }
                } else {
                    displaced += 1.0;
                }
                if a.area == max_a_in {
                    largest_kept += 1.0;
                }
                if a.area == min_a_in {
                    smallest_kept += 1.0;
                }
                if (a.cy - min_r_in).abs() < 1e-4 {
                    top_kept += 1.0;
                }
                if (a.cy - max_r_in).abs() < 1e-4 {
                    bot_kept += 1.0;
                }
                if (a.cx - min_c_in).abs() < 1e-4 {
                    left_kept += 1.0;
                }
                if (a.cx - max_c_in).abs() < 1e-4 {
                    right_kept += 1.0;
                }
            } else {
                deleted += 1.0;
            }
            mean_dr += dr;
            mean_dc += dc;
            disp_sq_r += dr * dr;
            disp_sq_c += dc * dc;
            if dr.abs() > max_dr.abs() {
                max_dr = dr;
            }
            if dc.abs() > max_dc.abs() {
                max_dc = dc;
            }
            mean_disp += dm;
            max_disp = max_disp.max(dm);
            d_area_m += exp_area - a.area_norm;
            d_w_m += exp_w - a.w_norm;
            d_h_m += exp_h - a.h_norm;
            d_fill_m += exp_fill - a.fill_ratio;
            d_aspect_m += exp_asp - a.aspect;
            if a.has_hole > 0.5 && exp_hole < 0.35 {
                d_hole_filled += 1.0;
            } else if a.has_hole < 0.5 && exp_hole > 0.65 {
                d_hole_created += 1.0;
            }
            d_sym_h_m += exp_sh - a.sym_h;
            d_sym_v_m += exp_sv - a.sym_v;
            color_rank_drift_m += (exp_cr - a.color_rank_norm).abs();
        }
        for j in 0..no {
            let mut m = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for i in 0..ni {
                let v = sims[i * no + j];
                if v > m {
                    m = v;
                    best_i = i;
                }
            }
            if m < 0.88 {
                spawned += 1.0;
            } else {
                in_att_mass[best_i] += 1.0;
            }
        }
        let excess: f32 = in_att_mass.iter().map(|&c| (c - 1.0).max(0.0)).sum();
        copy_mult = (excess / no as f32).clamp(0.0, 1.0);

        let inv_i = 1.0 / ni as f32;
        let inv_o = 1.0 / no as f32;
        persist_unmoved *= inv_i;
        displaced *= inv_i;
        recolored_in_place *= inv_i;
        deleted *= inv_i;
        spawned *= inv_o;
        mean_dr *= inv_i;
        mean_dc *= inv_i;
        mean_disp *= inv_i;
        d_area_m *= inv_i;
        d_w_m *= inv_i;
        d_h_m *= inv_i;
        d_fill_m *= inv_i;
        d_aspect_m *= inv_i;
        d_hole_filled *= inv_i;
        d_hole_created *= inv_i;
        d_sym_h_m *= inv_i;
        d_sym_v_m *= inv_i;
        color_rank_drift_m *= inv_i;
        disp_sq_r = (disp_sq_r * inv_i - mean_dr * mean_dr).max(0.0).sqrt();
        disp_sq_c = (disp_sq_c * inv_i - mean_dc * mean_dc).max(0.0).sqrt();
        largest_kept = largest_kept.min(1.0);
        smallest_kept = smallest_kept.min(1.0);
        top_kept = top_kept.min(1.0);
        bot_kept = bot_kept.min(1.0);
        left_kept = left_kept.min(1.0);
        right_kept = right_kept.min(1.0);
    } else if ni > 0 {
        deleted = 1.0;
    } else if no > 0 {
        spawned = 1.0;
    }

    let coherent_motion = mean_dr.hypot(mean_dc) / (mean_disp + 1e-4);
    let axis_bias = (mean_dc.abs() - mean_dr.abs()) / (mean_dc.abs() + mean_dr.abs() + 1e-4);
    let cnt_delta = (no as f32 - ni as f32) / ni.max(no).max(1) as f32;
    let log_cnt = (((no + 1) as f32 / (ni + 1) as f32).ln() * 0.5).clamp(-1.0, 1.0);

    let mut out = [0.0f32; OBJECT_FILE_SUBSPACE_LEN];

    // Block 1 (0..64 -> slots 128..192): Object-File Persistence, Motion & Clearance Deltas
    out[0] = persist_unmoved;
    out[1] = displaced;
    out[2] = recolored_in_place;
    out[3] = deleted;
    out[4] = spawned;
    out[5] = copy_mult;
    out[6] = (mean_dr * 2.5).clamp(-1.0, 1.0);
    out[7] = (mean_dc * 2.5).clamp(-1.0, 1.0);
    out[8] = (max_dr * 2.0).clamp(-1.0, 1.0);
    out[9] = (max_dc * 2.0).clamp(-1.0, 1.0);
    out[10] = (mean_disp * 2.5).clamp(0.0, 1.0);
    out[11] = (max_disp * 2.0).clamp(0.0, 1.0);
    out[12] = axis_bias.clamp(-1.0, 1.0);
    out[13] = (disp_sq_r * 3.0).clamp(0.0, 1.0);
    out[14] = (disp_sq_c * 3.0).clamp(0.0, 1.0);
    out[15] = coherent_motion.clamp(0.0, 1.0);
    out[16] = ((so.mean_border - si.mean_border) * 3.0).clamp(-1.0, 1.0);
    out[17] = ((so.border_l - si.border_l) * 3.0).clamp(-1.0, 1.0);
    out[18] = ((so.border_r - si.border_r) * 3.0).clamp(-1.0, 1.0);
    out[19] = ((so.border_t - si.border_t) * 3.0).clamp(-1.0, 1.0);
    out[20] = ((so.border_b - si.border_b) * 3.0).clamp(-1.0, 1.0);
    out[21] = (so.touch_border_frac - si.touch_border_frac).clamp(-1.0, 1.0);
    out[22] = (so.centered_frac - si.centered_frac).clamp(-1.0, 1.0);
    out[23] = ((so.mean_min_clear - si.mean_min_clear) * 3.0).clamp(-1.0, 1.0);
    out[24] = ((so.min_pair_clear - si.min_pair_clear) * 3.0).clamp(-1.0, 1.0);
    out[25] = ((so.spread_r - si.spread_r) * 3.0).clamp(-1.0, 1.0);
    out[26] = ((so.spread_c - si.spread_c) * 3.0).clamp(-1.0, 1.0);
    out[27] = (d_area_m * 4.0).clamp(-1.0, 1.0);
    out[28] = (d_w_m * 3.0).clamp(-1.0, 1.0);
    out[29] = (d_h_m * 3.0).clamp(-1.0, 1.0);
    out[30] = (d_fill_m * 2.0).clamp(-1.0, 1.0);
    out[31] = (d_aspect_m * 2.0).clamp(-1.0, 1.0);
    out[32] = d_hole_filled;
    out[33] = d_hole_created;
    out[34] = (d_sym_h_m * 2.0).clamp(-1.0, 1.0);
    out[35] = (d_sym_v_m * 2.0).clamp(-1.0, 1.0);
    out[36] = cnt_delta;
    out[37] = log_cnt;
    out[38] = if ni > 1 && no == 1 { 1.0 } else { 0.0 };
    out[39] = if ni == 1 && no > 1 { 1.0 } else { 0.0 };
    out[40] = if ni == no && ni > 0 { 1.0 } else { 0.0 };
    out[41] = if same_dims { 0.0 } else { ((ho / hi) - 1.0).clamp(-1.0, 1.0) };
    out[42] = if same_dims { 0.0 } else { ((wo / wi) - 1.0).clamp(-1.0, 1.0) };
    out[43] = ((out_mc as f32 - in_mc as f32) / (in_mc.max(out_mc).max(1) as f32)).clamp(-1.0, 1.0);
    out[44] = (color_rank_drift_m * 2.0).clamp(0.0, 1.0);
    out[45] = (-out[16]).max(0.0); // approached boundary
    out[46] = out[16].max(0.0); // retreated from boundary
    out[47] = (-out[23]).max(0.0); // moved closer to peer objects
    out[48] = out[23].max(0.0); // spread away from peer objects
    out[49] = out[27].max(0.0); // objects grew
    out[50] = (-out[27]).max(0.0); // objects shrank
    out[51] = out[6].max(0.0); // moved down
    out[52] = (-out[6]).max(0.0); // moved up
    out[53] = out[7].max(0.0); // moved right
    out[54] = (-out[7]).max(0.0); // moved left
    out[55] = if displaced > 0.15 && deleted < 0.15 && spawned < 0.15 { 1.0 } else { 0.0 };
    out[56] = if recolored_in_place > 0.15 && displaced < 0.10 { 1.0 } else { 0.0 };
    out[57] = if deleted > 0.15 && spawned < 0.10 { 1.0 } else { 0.0 };
    out[58] = if spawned > 0.15 && deleted < 0.10 { 1.0 } else { 0.0 };
    out[59] = if d_hole_filled > 0.10 { 1.0 } else { 0.0 };
    out[60] = ((so.fill_mean - si.fill_mean) * 2.0).clamp(-1.0, 1.0);
    out[61] = ((so.sym_h_mean - si.sym_h_mean) * 2.0).clamp(-1.0, 1.0);
    out[62] = ((so.sym_v_mean - si.sym_v_mean) * 2.0).clamp(-1.0, 1.0);
    out[63] = ((so.area_std - si.area_std) * 4.0).clamp(-1.0, 1.0);

    // Block 2 (64..128 -> slots 192..256): Object-File Structural Role & Order Deltas
    out[64] = (so.largest_frac - si.largest_frac).clamp(-1.0, 1.0);
    out[65] = (so.smallest_frac - si.smallest_frac).clamp(-1.0, 1.0);
    out[66] = largest_kept - smallest_kept;
    out[67] = smallest_kept - largest_kept;
    out[68] = (so.unique_shape_frac - si.unique_shape_frac).clamp(-1.0, 1.0);
    out[69] = (so.repeated_shape_frac - si.repeated_shape_frac).clamp(-1.0, 1.0);
    out[70] = (so.hollow_frac - si.hollow_frac).clamp(-1.0, 1.0);
    out[71] = (so.rect_frac - si.rect_frac).clamp(-1.0, 1.0);
    out[72] = (so.tiny_frac - si.tiny_frac).clamp(-1.0, 1.0);
    out[73] = (so.divider_frac - si.divider_frac).clamp(-1.0, 1.0);
    out[74] = top_kept - bot_kept;
    out[75] = left_kept - right_kept;
    out[76] = if deleted > 0.10 { largest_kept } else { 0.0 };
    out[77] = if deleted > 0.10 { smallest_kept } else { 0.0 };
    out[78] = if deleted > 0.10 { top_kept } else { 0.0 };
    out[79] = if deleted > 0.10 { bot_kept } else { 0.0 };
    out[80] = if deleted > 0.10 { left_kept } else { 0.0 };
    out[81] = if deleted > 0.10 { right_kept } else { 0.0 };
    out[82] = (so.order_c_area - si.order_c_area).clamp(-1.0, 1.0);
    out[83] = (so.order_r_area - si.order_r_area).clamp(-1.0, 1.0);
    out[84] = (so.order_c_h - si.order_c_h).clamp(-1.0, 1.0);
    out[85] = (so.order_r_w - si.order_r_w).clamp(-1.0, 1.0);
    out[86] = (so.order_c_area.abs() - si.order_c_area.abs()).clamp(-1.0, 1.0);
    out[87] = (so.order_r_area.abs() - si.order_r_area.abs()).clamp(-1.0, 1.0);
    out[88] = (so.order_c_h.abs() - si.order_c_h.abs()).clamp(-1.0, 1.0);
    out[89] = (so.order_r_w.abs() - si.order_r_w.abs()).clamp(-1.0, 1.0);
    // Role-change conjunctions (filtered by role vs transformed by role)
    out[90] = deleted * (-out[72]).max(0.0); // tiny 1px noise cleaned up
    out[91] = deleted * (-out[70]).max(0.0); // hollow objects removed
    out[92] = deleted * out[70].max(0.0); // non-hollow objects removed
    out[93] = deleted * (-out[68]).max(0.0); // unique-shape objects removed
    out[94] = deleted * out[68].max(0.0); // repeated-shape objects removed
    out[95] = deleted * (-out[71]).max(0.0); // rect objects removed
    out[96] = deleted * out[71].max(0.0); // non-rect objects removed
    out[97] = recolored_in_place * (1.0 - persist_unmoved).clamp(0.0, 1.0); // global recolor
    out[98] = recolored_in_place * persist_unmoved; // subset selective recolor
    out[99] = if so.area_std < si.area_std - 0.01 { 1.0 } else { 0.0 }; // regularized sizes
    out[100] = if so.spread_r < si.spread_r - 0.04 { 1.0 } else { 0.0 }; // aligned into row
    out[101] = if so.spread_c < si.spread_c - 0.04 { 1.0 } else { 0.0 }; // aligned into col
    // Signed + rectified delta copies for high-signal role indicators (102..128)
    for k in 0..13 {
        let v = out[64 + k];
        out[102 + 2 * k] = v.max(0.0);
        out[102 + 2 * k + 1] = (-v).max(0.0);
    }

    // Block 3 (128..192 -> slots 256..320): Pairwise Relational-Graph Deltas (`R-372`, `R-373`)
    for k in 0..14 {
        let d = (so.rel14[k] - si.rel14[k]).clamp(-1.0, 1.0);
        out[128 + k] = d;
        out[142 + 2 * k] = d.max(0.0);
        out[142 + 2 * k + 1] = (-d).max(0.0);
    }
    // 170..182: anchor-relative directed relation deltas + rectified
    for k in 0..6 {
        let d = (so.anchor6[k] - si.anchor6[k]).clamp(-1.0, 1.0);
        out[170 + k] = d;
        out[176 + k] = d.abs();
    }
    // 182..192: color-partition & structural equivalence deltas
    out[182] = ((so.colors_per_obj - si.colors_per_obj) * 0.5).clamp(-1.0, 1.0);
    out[183] = (so.mono_frac - si.mono_frac).clamp(-1.0, 1.0);
    out[184] = (si.mono_frac - so.mono_frac).clamp(-1.0, 1.0);
    out[185] = out[128 + 10]; // same_shape relation gain
    out[186] = out[128 + 11]; // same_area relation gain
    out[187] = out[128 + 12]; // same_color relation gain
    out[188] = out[128 + 8]; // enclosed_in_bbox gain
    out[189] = out[128 + 6] + out[128 + 7]; // adjacency/contact gain
    out[190] = out[128 + 4] + out[128 + 5]; // alignment gain
    out[191] = out[128] - out[128 + 1] + out[128 + 2] - out[128 + 3]; // directional order shift

    // Block 4 (192..268 -> slots 320..396): Shared 3D Video <-> 2D Visual Kinematic Bridge
    let order_gain = (out[86] + out[87] + out[88] + out[89]) * 0.5;
    let sym_gain = ((so.sym_h_mean - si.sym_h_mean) + (so.sym_v_mean - si.sym_v_mean)).clamp(-1.0, 1.0);
    let shared = SharedObjectFileDeltaSummary {
        active_count_delta: cnt_delta,
        persist_frac: persist_unmoved,
        displaced_frac: displaced,
        appeared_frac: spawned,
        disappeared_frac: deleted,
        mean_disp_x: (mean_dc * 2.5).clamp(-1.0, 1.0),
        mean_disp_y: (mean_dr * 2.5).clamp(-1.0, 1.0),
        mean_disp_mag: (mean_disp * 2.5).clamp(0.0, 1.0),
        max_disp_mag: (max_disp * 2.0).clamp(0.0, 1.0),
        axis_align_x_vs_y: axis_bias,
        coherent_motion,
        boundary_clearance_delta: ((so.mean_border - si.mean_border) * 3.0).clamp(-1.0, 1.0),
        touched_boundary_delta: (so.touch_border_frac - si.touch_border_frac).clamp(-1.0, 1.0),
        centered_delta: (so.centered_frac - si.centered_frac).clamp(-1.0, 1.0),
        pair_min_clearance_delta: ((so.mean_min_clear - si.mean_min_clear) * 3.0).clamp(-1.0, 1.0),
        pair_contact_delta: (so.rel14[6] - si.rel14[6] + so.rel14[7] - si.rel14[7]).clamp(-1.0, 1.0),
        causal_reach_proxy: (so.rel14[7] - si.rel14[7]).max(0.0),
        enclosure_or_occlusion_delta: (so.rel14[8] - si.rel14[8] + so.hollow_frac - si.hollow_frac).clamp(-1.0, 1.0),
        occluded_continuity_proxy: (d_hole_filled + (so.rel14[8] - si.rel14[8]).max(0.0)).clamp(0.0, 1.0),
        depth_or_overlap_order_delta: (so.rel14[9] - si.rel14[9]).clamp(-1.0, 1.0),
        appearance_drift_in_place: recolored_in_place,
        appearance_stability: (persist_unmoved + displaced - recolored_in_place).clamp(0.0, 1.0),
        radius_or_area_growth: (d_area_m * 4.0).clamp(0.0, 1.0),
        radius_or_area_shrink: (-d_area_m * 4.0).clamp(0.0, 1.0),
        symmetry_gain: sym_gain,
        periodicity_or_repetition_gain: (so.repeated_shape_frac - si.repeated_shape_frac + copy_mult).clamp(-1.0, 1.0),
        spatial_order_gain: order_gain.clamp(-1.0, 1.0),
        copy_multiplicity_delta: copy_mult,
    };
    let bridge76 = encode_shared_object_file_kinematic_bridge_76d(&shared);
    out[192..268].copy_from_slice(&bridge76);
    out
}

/// Full `512d` pure-delta residual, Visual Object-File (`M141-1`) & topological descriptor (`M129k-1`, `R-329`, `R-371`–`R-374`).
///
/// Shares one exact metric space across root tasks (`task_graph_delta_512d`), intermediate
/// search residuals `(S_t -> Goal)`, Dream/Play step keys, `M139` 3D video object-file trajectories,
/// and operator `effect_delta_vec` rows.
/// - `0..120`: mean `z_out - z_in`
/// - `120..128`: compact pure-delta structural constraint channels matching `task_pure_delta_128d`
/// - `128..396` (`268d`, `M141-1`): strictly pure-delta, color-label-agnostic Visual Object-File
///   transition subspace (persistence/motion/clearance `128..192`, role/order `192..256`,
///   pairwise relational graph `256..320`, shared 3D-video<->2D-visual kinematic bridge `320..396`;
///   strictly `0.0` on identity grids)
/// - `396..512` (`116d`): L2-balanced Euler/enclosure, symmetry, ray-gap, 2D periodic
///   autocorrelation, component count/size/color/quantile, and signed `4x4` spatial diff channels.
pub fn encode_residual_512d(cur_grids: &[Grid], goal_grids: &[Grid]) -> Vec<f32> {
    let n = cur_grids.len().min(goal_grids.len());
    if n == 0 {
        return vec![0.0f32; DEFAULT_CONCEPT_DIM];
    }
    let refs: Vec<(&Grid, &Grid)> = cur_grids[..n]
        .iter()
        .zip(goal_grids[..n].iter())
        .collect();
    encode_residual_512d_refs(&refs)
}

fn encode_residual_512d_refs(pairs: &[(&Grid, &Grid)]) -> Vec<f32> {
    if pairs.is_empty() {
        return vec![0.0f32; DEFAULT_CONCEPT_DIM];
    }
    let n_f = pairs.len() as f32;
    let inv = 1.0 / n_f;
    let mut ctx = vec![0.0f32; DEFAULT_CONCEPT_DIM];
    let mut obj_delta = [0.0f32; OBJECT_FILE_SUBSPACE_LEN];
    let mut tail = [0.0f32; 116];

    let mut all_smaller = true;
    let mut all_larger = true;
    let mut all_1x1 = true;
    let mut all_height_1 = true;
    let mut all_width_1 = true;
    let mut fg_ratio_delta = 0.0f32;
    let mut any_new_color = false;
    let mut has_divider_all = true;
    let mut has_hollow_all = true;
    let mut all_tile_h2 = true;
    let mut all_tile_v2 = true;
    let mut all_tile_2x2 = true;
    let mut same_pal_drop = true;

    for &(gi, go) in pairs {
        let bg = gi.most_frequent_color();
        let obg = go.most_frequent_color();
        let mut si = encode_grid_topo_summary(gi, bg);
        let so = encode_grid_topo_summary(go, bg);
        for d in 0..120 {
            ctx[d] += (so.z120[d] - si.z120[d]) * inv;
        }
        let od = encode_object_file_delta_268d(gi, go);
        for k in 0..OBJECT_FILE_SUBSPACE_LEN {
            obj_delta[k] += od[k] * inv;
        }

        let same_dim = gi.height == go.height && gi.width == go.width;
        let smaller = go.height < gi.height || go.width < gi.width;
        let larger = go.height > gi.height || go.width > gi.width;
        all_smaller &= smaller && !larger;
        all_larger &= larger && !smaller;
        all_1x1 &= go.height == 1 && go.width == 1;
        all_height_1 &= go.height == 1;
        all_width_1 &= go.width == 1;
        has_divider_all &= si.has_divider;
        has_hollow_all &= si.has_hollow;
        let tile_h2 = go.height == gi.height && go.width == gi.width * 2;
        let tile_v2 = go.height == gi.height * 2 && go.width == gi.width;
        let tile_2x2 = go.height == gi.height * 2 && go.width == gi.width * 2;
        si.is_tile_h2 = tile_h2;
        si.is_tile_v2 = tile_v2;
        all_tile_h2 &= tile_h2;
        all_tile_v2 &= tile_v2;
        all_tile_2x2 &= tile_2x2;
        if (so.color_mask & !si.color_mask) != 0 {
            any_new_color = true;
        }
        let in_fg = gi.fg_count(bg);
        let out_fg = go.fg_count(obg);
        fg_ratio_delta +=
            (out_fg as f32 - in_fg as f32) / (in_fg.max(out_fg).max(1) as f32) * inv;
        same_pal_drop &= same_dim && (so.color_mask & !si.color_mask) == 0 && out_fg < in_fg;

        // Same-dim cell diff stats
        let (diff_frac, add_frac, erase_frac, recolor_frac, iou_fg) = if same_dim {
            let mut changed = 0usize;
            let mut added = 0usize;
            let mut erased = 0usize;
            let mut recolored = 0usize;
            let mut inter_fg = 0usize;
            let mut union_fg = 0usize;
            for (&a, &b) in gi.cells.iter().zip(go.cells.iter()) {
                let af = a != bg;
                let bf = b != bg;
                if af || bf {
                    union_fg += 1;
                }
                if af && bf {
                    inter_fg += 1;
                }
                if a != b {
                    changed += 1;
                    if !af && bf {
                        added += 1;
                    } else if af && !bf {
                        erased += 1;
                    } else {
                        recolored += 1;
                    }
                }
            }
            let ch_den = changed.max(1) as f32;
            (
                changed as f32 / gi.cell_count().max(1) as f32,
                added as f32 / ch_den,
                erased as f32 / ch_den,
                recolored as f32 / ch_den,
                inter_fg as f32 / union_fg.max(1) as f32,
            )
        } else {
            let hr = (go.height as f32 / gi.height.max(1) as f32).clamp(0.1, 4.0);
            let wr = (go.width as f32 / gi.width.max(1) as f32).clamp(0.1, 4.0);
            let dc = ((hr - 1.0).abs() + (wr - 1.0).abs()).min(1.0);
            (dc, 0.0, 0.0, 0.0, 0.0)
        };

        // 396..412 (offset 0..16): Euler / enclosure / topology delta
        tail[0] += (so.euler_proxy - si.euler_proxy) * inv;
        tail[1] += si.enclosed_bg_frac * 0.4 * inv;
        tail[2] += ((si.enclosed_bg_frac - so.enclosed_bg_frac) / (si.enclosed_bg_frac + 0.02))
            .clamp(-1.0, 1.0)
            * inv;
        tail[3] += ((so.enclosed_bg_frac - si.enclosed_bg_frac)
            / (si.enclosed_bg_frac + so.enclosed_bg_frac + 0.015))
            .clamp(-1.2, 1.2)
            * 1.4
            * inv;
        tail[4] += (so.enclosed_obj_frac - si.enclosed_obj_frac) * inv;
        tail[5] += (so.boundary_fg_frac - si.boundary_fg_frac) * inv;
        tail[6] += ((so.interior_fg_frac - si.interior_fg_frac) * 3.0).clamp(-1.0, 1.0) * 1.3 * inv;
        tail[7] += (so.outline_fg_frac - si.outline_fg_frac) * inv;
        tail[8] += (so.isolated_fg_frac - si.isolated_fg_frac) * 1.3 * inv;
        tail[9] += (so.endpoint_fg_frac - si.endpoint_fg_frac) * inv;
        tail[10] += (so.junction_fg_frac - si.junction_fg_frac) * inv;
        tail[11] += (so.cc4_cc8_gap - si.cc4_cc8_gap) * inv;
        let fg_rel = (out_fg as f32 - in_fg as f32) / in_fg.max(out_fg).max(1) as f32;
        tail[12] += fg_rel * inv;
        tail[13] += diff_frac * inv;
        tail[14] += (add_frac - erase_frac) * 0.6 * inv;
        tail[15] += (add_frac - 0.5) * 0.4 * inv;

        // 412..428 (offset 16..32): reflection & rotational symmetry residual delta
        let ds_h = so.sym_h - si.sym_h;
        let ds_v = so.sym_v - si.sym_v;
        let ds_d1 = so.sym_d1 - si.sym_d1;
        let ds_d2 = so.sym_d2 - si.sym_d2;
        tail[16] += si.sym_h * 0.35 * inv;
        tail[17] += si.sym_v * 0.35 * inv;
        tail[18] += si.sym_d1 * 0.35 * inv;
        tail[19] += si.sym_d2 * 0.35 * inv;
        tail[20] += (ds_h.max(ds_v).max(ds_d1).max(ds_d2) * 3.0).clamp(-1.2, 1.2) * inv;
        tail[21] += ((ds_h + ds_v + ds_d1 + ds_d2) * 1.5).clamp(-1.2, 1.2) * inv;
        tail[22] += ((so.bbox_sym_h - si.bbox_sym_h).max(so.bbox_sym_v - si.bbox_sym_v) * 3.0)
            .clamp(-1.2, 1.2)
            * inv;
        tail[23] += ((ds_h + ds_v) * 2.0).clamp(-1.0, 1.0) * inv;
        tail[24] += (ds_h * 2.5).clamp(-1.0, 1.0) * inv;
        tail[25] += (ds_v * 2.5).clamp(-1.0, 1.0) * inv;
        tail[26] += (ds_d1 * 2.5).clamp(-1.0, 1.0) * inv;
        tail[27] += (ds_d2 * 2.5).clamp(-1.0, 1.0) * inv;
        tail[28] += si.sym_rot180 * 0.35 * inv;
        tail[29] += ((so.sym_rot180 - si.sym_rot180) * 3.0).clamp(-1.0, 1.0) * inv;
        tail[30] += ((so.bbox_sym_h - si.bbox_sym_h) * 3.0).clamp(-1.0, 1.0) * inv;
        tail[31] += ((so.bbox_sym_v - si.bbox_sym_v) * 3.0).clamp(-1.0, 1.0) * inv;

        // 428..444 (offset 32..48): collinear cardinal & diagonal ray-gap delta
        let si_ray_sum: f32 = si.ray_gap.iter().sum();
        let so_ray_sum: f32 = so.ray_gap.iter().sum();
        let si_run_max: f32 = si.fg_run_len.iter().copied().fold(0.0f32, f32::max);
        let so_run_max: f32 = so.fg_run_len.iter().copied().fold(0.0f32, f32::max);
        let si_run_sum: f32 = si.fg_run_len.iter().sum();
        let so_run_sum: f32 = so.fg_run_len.iter().sum();
        for k in 0..4 {
            tail[32 + k] += si.ray_gap[k] * 0.35 * inv;
            tail[40 + k] += ((so.ray_gap[k] - si.ray_gap[k]) * 1.5).clamp(-1.0, 1.0) * inv;
            tail[44 + k] += ((so.fg_run_len[k] - si.fg_run_len[k]) * 1.5).clamp(-1.0, 1.0) * inv;
        }
        tail[36] += si_ray_sum.min(1.0) * inv;
        tail[37] += ((so_ray_sum - si_ray_sum) / (si_ray_sum + so_ray_sum + 0.015))
            .clamp(-1.2, 1.2)
            * 1.6
            * inv;
        tail[38] += ((so_run_max - si_run_max) / (si_run_max + so_run_max + 0.04))
            .clamp(-1.2, 1.2)
            * 1.6
            * inv;
        tail[39] += ((so_run_sum - si_run_sum) / (si_run_sum + so_run_sum + 0.08))
            .clamp(-1.2, 1.2)
            * 1.3
            * inv;

        // 444..464 (offset 48..68): 2D periodic autocorrelation peaks
        for p in 0..6 {
            tail[48 + p] += (so.row_periods[p] - si.row_periods[p]) * inv;
            tail[54 + p] += (so.col_periods[p] - si.col_periods[p]) * inv;
        }
        let max_rpi = si.row_periods.iter().copied().fold(0.0f32, f32::max);
        let max_rpo = so.row_periods.iter().copied().fold(0.0f32, f32::max);
        let max_cpi = si.col_periods.iter().copied().fold(0.0f32, f32::max);
        let max_cpo = so.col_periods.iter().copied().fold(0.0f32, f32::max);
        tail[60] += ((max_rpo - max_rpi) * 2.5).clamp(-1.0, 1.0) * inv;
        tail[61] += ((max_cpo - max_cpi) * 2.5).clamp(-1.0, 1.0) * inv;
        tail[62] += (so.best_pr as f32 / 6.0) * inv;
        tail[63] += (so.best_pc as f32 / 6.0) * inv;
        tail[64] += si.tile_ac * inv;
        tail[65] += so.tile_ac * inv;
        tail[66] += ((so.tile_ac - si.tile_ac) * 2.5).clamp(-1.0, 1.0) * inv;
        let int_mult = (gi.height > 0 && go.height > gi.height && go.height % gi.height == 0)
            || (gi.width > 0 && go.width > gi.width && go.width % gi.width == 0);
        tail[67] += if int_mult { 1.0 } else { 0.0 } * inv;

        // 464..496 (offset 68..100): component count, size, color & centroid-quantile shifts
        tail[68] += (((so.n_objs + 1) as f32).ln() - ((si.n_objs + 1) as f32).ln()) / 3.0 * inv;
        for k in 0..4 {
            tail[69 + k] += (so.area_stats[k] - si.area_stats[k]) * inv;
        }
        for k in 0..3 {
            tail[73 + k] += ((so.row_q[k] - si.row_q[k]) * 2.5).clamp(-1.0, 1.0) * inv;
            tail[76 + k] += ((so.col_q[k] - si.col_q[k]) * 2.5).clamp(-1.0, 1.0) * inv;
        }
        let dr = (so.centroid_r - si.centroid_r) * 3.0;
        let dc = (so.centroid_c - si.centroid_c) * 3.0;
        tail[79] += dr.clamp(-1.0, 1.0) * inv;
        tail[80] += dc.clamp(-1.0, 1.0) * inv;
        tail[81] += dr.hypot(dc).clamp(0.0, 1.0) * inv;
        tail[82] += (so.bbox_hr - si.bbox_hr) * inv;
        tail[83] += (so.bbox_wr - si.bbox_wr) * inv;
        let r_l1: f32 = (0..8).map(|k| (so.row_occ8[k] - si.row_occ8[k]).abs()).sum();
        let c_l1: f32 = (0..8).map(|k| (so.col_occ8[k] - si.col_occ8[k]).abs()).sum();
        tail[84] += (r_l1 * 0.25).clamp(0.0, 1.0) * inv;
        tail[85] += (c_l1 * 0.25).clamp(0.0, 1.0) * inv;
        tail[86] += recolor_frac * inv;
        let c_inter = (si.color_mask & so.color_mask).count_ones() as f32;
        let c_union = (si.color_mask | so.color_mask).count_ones().max(1) as f32;
        tail[87] += ((c_inter / c_union) - 0.5) * 0.5 * inv;
        tail[88] += ((so.distinct_fg as f32 - si.distinct_fg as f32) / 5.0).clamp(-1.0, 1.0) * inv;
        tail[89] += if so.distinct_fg == 1 { 1.0 } else { 0.0 } * inv;
        tail[90] += if so.dom_fg != si.dom_fg { 1.0 } else { 0.0 } * inv;
        let shp_keep = if !so.shape_sigs.is_empty() {
            so.shape_sigs
                .iter()
                .filter(|s| si.shape_sigs.contains(s))
                .count() as f32
                / so.shape_sigs.len() as f32
        } else {
            0.0
        };
        tail[91] += shp_keep * inv;
        tail[92] += if so.n_objs < si.n_objs { 1.0 } else { 0.0 } * inv;
        tail[93] += if so.n_objs > si.n_objs { 1.0 } else { 0.0 } * inv;
        tail[94] += if so.n_objs == 1 { 1.0 } else { 0.0 } * inv;
        tail[95] += ((go.height as f32 / gi.height.max(1) as f32) - 1.0).clamp(-1.0, 1.0) * inv;
        tail[96] += ((go.width as f32 / gi.width.max(1) as f32) - 1.0).clamp(-1.0, 1.0) * inv;
        tail[97] += if gi.height != gi.width && go.height == gi.width && go.width == gi.height {
            1.0
        } else {
            0.0
        } * inv;
        tail[98] += if go.height == 1 || go.width == 1 { 1.0 } else { 0.0 } * inv;
        tail[99] += (iou_fg - 0.5) * 0.5 * inv;

        // 496..512 (offset 100..116): 4x4 signed spatial diff quadrant map
        if same_dim {
            let h = gi.height;
            let w = gi.width;
            for br in 0..4usize {
                let r0 = (br * h) / 4;
                let r1 = (((br + 1) * h) / 4).max(r0 + 1).min(h);
                for bc in 0..4usize {
                    let c0 = (bc * w) / 4;
                    let c1 = (((bc + 1) * w) / 4).max(c0 + 1).min(w);
                    let mut net = 0i32;
                    let mut cells = 0usize;
                    for r in r0..r1 {
                        for c in c0..c1 {
                            cells += 1;
                            let af = gi.cells[r * w + c] != bg;
                            let bf = go.cells[r * w + c] != bg;
                            if bf && !af {
                                net += 1;
                            } else if af && !bf {
                                net -= 1;
                            }
                        }
                    }
                    tail[100 + br * 4 + bc] += (net as f32 / cells.max(1) as f32) * inv;
                }
            }
        } else {
            for k in 0..16 {
                tail[100 + k] += (so.occ4x4[k] - si.occ4x4[k]) * inv;
            }
        }
    }

    // Slots 120..128: compact pure-delta structural constraints matching `task_pure_delta_128d`.
    ctx[120] = (all_smaller as i32 - all_larger as i32) as f32 * 0.35;
    ctx[121] = if all_1x1 { 0.35 } else { 0.0 };
    ctx[122] = if all_height_1 { 0.35 } else { 0.0 };
    ctx[123] = if all_width_1 { 0.35 } else { 0.0 };
    ctx[124] = if any_new_color { 0.35 } else { 0.0 };
    ctx[125] = if same_pal_drop { 0.35 } else { 0.0 };
    ctx[126] = if all_tile_h2 || all_tile_v2 || all_tile_2x2 { 0.35 } else { 0.0 };
    ctx[127] = (if has_divider_all || has_hollow_all { 0.20 } else { 0.0 })
        + fg_ratio_delta * 0.35;

    // Slots 128..396 (268d, M141-1): L2-balanced pure-delta Visual Object-File subspace.
    let onorm = obj_delta.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if onorm > 1e-6 {
        let oscale = 1.15 / onorm;
        for (i, &val) in obj_delta.iter().enumerate() {
            ctx[OBJECT_FILE_SUBSPACE_START + i] = val * oscale;
        }
    }

    // Balance the 116d topological tail to norm 1.60 so transformation invariants lead cosine!
    let tnorm = tail.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if tnorm > 1e-6 {
        let scale = 1.60 / tnorm;
        for (i, &val) in tail.iter().enumerate() {
            ctx[396 + i] = val * scale;
        }
    }
    l2_normalize(&ctx)
}

/// Pure-delta `512d` task descriptor combining `0..128` signed delta/structural channels
/// and `396..512` topological/relational residuals (`128..396` strictly zero, `R-329`)
/// strictly from `task.train` (`M129k-1`, zero eval leakage).
pub fn task_graph_delta_512d(train: &[GridPair]) -> Vec<f32> {
    if train.is_empty() {
        return vec![0.0f32; DEFAULT_CONCEPT_DIM];
    }
    let refs: Vec<(&Grid, &Grid)> = train.iter().map(|p| (&p.input, &p.output)).collect();
    encode_residual_512d_refs(&refs)
}

/// Pure signed transformation delta (`128d`) without uncentered input/output vectors (`M129e`, `R-329`).
/// Used for non-parametric k-NN OOD trust gating so distinct unseen task groups get `trust -> 0.0`.
pub fn task_pure_delta_128d(train: &[GridPair]) -> Vec<f32> {
    if train.is_empty() {
        return vec![0.0f32; 128];
    }
    let mut z_diff_acc = vec![0.0f32; 120];
    for p in train {
        let bg = p.input.most_frequent_color();
        let zi = encode_grid_graph_512d(&p.input, bg);
        let zo = encode_grid_graph_512d(&p.output, bg);
        for d in 0..120 {
            z_diff_acc[d] += zo[d] - zi[d];
        }
    }
    let inv = 1.0 / (train.len() as f32);
    let mut v = vec![0.0f32; 128];
    for d in 0..120 {
        v[d] = z_diff_acc[d] * inv;
    }
    let prof = TaskConstraintProfile::from_train_pairs(train);
    let mut fg_ratio_delta = 0.0f32;
    for p in train {
        let ibg = p.input.most_frequent_color();
        let obg = p.output.most_frequent_color();
        let in_fg = p.input.cells.iter().filter(|&&c| c != ibg).count() as f32;
        let out_fg = p.output.cells.iter().filter(|&&c| c != obg).count() as f32;
        fg_ratio_delta += (out_fg - in_fg) / in_fg.max(out_fg).max(1.0);
    }
    fg_ratio_delta *= inv;
    v[120] = (prof.all_smaller as i32 - prof.all_larger as i32) as f32 * 0.35;
    v[121] = if prof.all_1x1 { 0.35 } else { 0.0 };
    v[122] = if prof.all_height_1 { 0.35 } else { 0.0 };
    v[123] = if prof.all_width_1 { 0.35 } else { 0.0 };
    v[124] = if !prof.universal_new_colors.is_empty() {
        0.35
    } else {
        0.0
    };
    v[125] = if prof.same_palette_count_drop {
        0.35
    } else {
        0.0
    };
    v[126] = if prof.inferred_tile_h2 || prof.inferred_tile_v2 || prof.inferred_tile_2x2 {
        0.35
    } else {
        0.0
    };
    v[127] = (if prof.has_divider_all_train || prof.has_hollow_all_train {
        0.20
    } else {
        0.0
    }) + fg_ratio_delta * 0.35;
    l2_normalize(&v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{ConceptExpr, ConceptProgramLibrary, EvalBudget, evaluate_expr};

    fn grid_from_str(rows: &[&str]) -> Grid {
        let parsed: Vec<Vec<u8>> = rows
            .iter()
            .map(|r| {
                r.chars()
                    .filter(|c| !c.is_whitespace())
                    .map(|c| if c == '.' { 0 } else { (c as u8) - b'0' })
                    .collect()
            })
            .collect();
        Grid::from_rows(&parsed).unwrap()
    }

    #[test]
    fn m129_2_8conn_hollow_diamond_and_conditional_map() {
        let g = grid_from_str(&[
            ". . . . . . . .",
            ". . 6 . . . . .",
            ". 6 . 6 . 2 2 .",
            ". . 6 . . 2 2 .",
            ". . . . . . . .",
        ]);
        let o4 = segment_grid(&g, 0, SegmentationMode::Conn4);
        let o8 = segment_grid(&g, 0, SegmentationMode::Conn8);
        assert!(o4.len() > 2, "4-conn should shatter diagonal diamond");
        assert_eq!(o8.len(), 2, "8-conn must keep diamond and square as 2 objects");
        let diamond = o8.iter().find(|o| o.primary_color == 6).unwrap();
        assert!(diamond.has_hole, "8-conn diamond must detect enclosed hole");
        let sq = o8.iter().find(|o| o.primary_color == 2).unwrap();
        assert!(!sq.has_hole, "solid 2x2 square must not report a hole");

        // Evaluate Map + If + RelMatch(is_hollow) -> fill interior via ConceptExpr.
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &LanguageTag::new("en"));
        let mut host = ObjectGraphHost::from_registry(&reg);
        let lib = ConceptProgramLibrary::default();
        let gh = host.insert_grid(GridState::from_input(&g));
        let expr = ConceptExpr::Call {
            concept: reg.cid(OgOp::RenderOnBg),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Map {
                    list: Box::new(ConceptExpr::Call {
                        concept: reg.cid(OgOp::Objects8Conn),
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    func: Box::new(ConceptExpr::Lambda {
                        params: 1,
                        body: Box::new(ConceptExpr::If {
                            cond: Box::new(ConceptExpr::RelMatch {
                                predicate: reg.cid(OgOp::IsHollow),
                                args: vec![ConceptExpr::Var(0)],
                            }),
                            then_br: Box::new(ConceptExpr::Call {
                                concept: reg.cid(OgOp::ObjFillInterior),
                                args: vec![
                                    ConceptExpr::Var(0),
                                    ConceptExpr::Const(ConceptValue::Int(6)),
                                ],
                            }),
                            else_br: Box::new(ConceptExpr::Var(0)),
                        }),
                    }),
                },
            ],
        };
        let out_val = evaluate_expr(&expr, &[gh], &lib, &mut host, EvalBudget::default()).unwrap();
        let out_g = &host.get_grid(&out_val).unwrap().current;
        assert_eq!(out_g.get(2, 2), Some(6), "diamond center must be filled with 6");
    }

    #[test]
    fn m129_2_filter_above_divider_and_rigid_slide_to_anchor() {
        let g = grid_from_str(&[
            ". 4 4 . .",
            ". . . . .",
            "2 2 2 2 2",
            ". 4 4 . .",
        ]);
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &LanguageTag::new("en"));
        let mut host = ObjectGraphHost::from_registry(&reg);
        let lib = ConceptProgramLibrary::default();
        let gh = host.insert_grid(GridState::from_input(&g));
        let keep_above = ConceptExpr::Call {
            concept: reg.cid(OgOp::RenderKeepWithAnchor),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Filter {
                    list: Box::new(ConceptExpr::Call {
                        concept: reg.cid(OgOp::Objects4Conn),
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    pred: Box::new(ConceptExpr::Lambda {
                        params: 1,
                        body: Box::new(ConceptExpr::RelMatch {
                            predicate: reg.cid(OgOp::RelAbove),
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Call {
                                    concept: reg.cid(OgOp::AnchorDivider),
                                    args: vec![ConceptExpr::Var(1)],
                                },
                            ],
                        }),
                    }),
                },
                ConceptExpr::Call {
                    concept: reg.cid(OgOp::AnchorDivider),
                    args: vec![ConceptExpr::Var(0)],
                },
            ],
        };
        let res = evaluate_expr(&keep_above, &[gh], &lib, &mut host, EvalBudget::default()).unwrap();
        let out_g = &host.get_grid(&res).unwrap().current;
        assert_eq!(out_g.get(0, 1), Some(4));
        assert_eq!(out_g.get(2, 0), Some(2));
        assert_eq!(out_g.get(3, 1), Some(0), "object below divider must be removed");

        // Rigid slide toward right vertical divider
        let g2 = grid_from_str(&[
            ". . . 2",
            "1 1 . 2",
            ". . . 2",
        ]);
        let gh2 = host.insert_grid(GridState::from_input(&g2));
        let slide = ConceptExpr::Call {
            concept: reg.cid(OgOp::RenderOnBg),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Map {
                    list: Box::new(ConceptExpr::Call {
                        concept: reg.cid(OgOp::Objects4Conn),
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    func: Box::new(ConceptExpr::Lambda {
                        params: 1,
                        body: Box::new(ConceptExpr::Call {
                            concept: reg.cid(OgOp::ObjSlideToAnchor),
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Call {
                                    concept: reg.cid(OgOp::AnchorDivider),
                                    args: vec![ConceptExpr::Var(1)],
                                },
                                ConceptExpr::Var(1),
                            ],
                        }),
                    }),
                },
            ],
        };
        let res2 = evaluate_expr(&slide, &[gh2], &lib, &mut host, EvalBudget::default()).unwrap();
        let out2 = &host.get_grid(&res2).unwrap().current;
        assert_eq!(out2.get(1, 0), Some(0));
        assert_eq!(out2.get(1, 1), Some(1));
        assert_eq!(out2.get(1, 2), Some(1));
        assert_eq!(out2.get(1, 3), Some(2));
    }

    #[test]
    fn m129_2_count_bar_swatch_and_sort_pack() {
        let g = grid_from_str(&[
            "3 3 . 5 . 7 7 7",
            "3 3 . . . . . .",
        ]);
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &LanguageTag::new("en"));
        let mut host = ObjectGraphHost::from_registry(&reg);
        let lib = ConceptProgramLibrary::default();
        let gh = host.insert_grid(GridState::from_input(&g));
        let count_e = ConceptExpr::Call {
            concept: reg.cid(OgOp::CountToBar),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Call {
                    concept: reg.cid(OgOp::Objects4Conn),
                    args: vec![ConceptExpr::Var(0)],
                },
                ConceptExpr::Const(ConceptValue::Int(4)),
                ConceptExpr::Const(ConceptValue::Int(5)),
            ],
        };
        let cv = evaluate_expr(&count_e, std::slice::from_ref(&gh), &lib, &mut host, EvalBudget::default()).unwrap();
        let cg = &host.get_grid(&cv).unwrap().current;
        assert_eq!((cg.height, cg.width), (1, 5));
        assert_eq!(cg.cells, vec![4, 4, 4, 0, 0]);

        let sort_e = ConceptExpr::Call {
            concept: reg.cid(OgOp::SortAndPackH),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Call {
                    concept: reg.cid(OgOp::Objects4Conn),
                    args: vec![ConceptExpr::Var(0)],
                },
                ConceptExpr::Const(ConceptValue::Int(0)),
            ],
        };
        let sv = evaluate_expr(&sort_e, &[gh], &lib, &mut host, EvalBudget::default()).unwrap();
        let sg = &host.get_grid(&sv).unwrap().current;
        assert_eq!(sg.height, 2);
        assert_eq!(sg.get(0, 0), Some(5), "smallest object (area 1) should come first");
    }

    #[test]
    fn m129_2_obstacle_ray_collinear_denoise_reorder_and_handle_eq() {
        // 1) Obstacle-stopping vertical axis ray
        let g = grid_from_str(&[
            ". . 3 . .",
            ". . . . .",
            ". . 2 . .",
            ". . . . .",
            ". . . . .",
        ]);
        let st = GridState::from_input(&g);
        let objs = segment_grid(&g, 0, SegmentationMode::Conn4);
        let dot2 = objs.iter().find(|o| o.primary_color == 2).unwrap();
        let ext = transform_object(OgOp::ObjExtendAxisV, dot2, Some(&st), None, -1).unwrap();
        assert!(!ext.cells.iter().any(|&(r, c, _)| r == 0 && c == 2), "ray must stop before obstacle 3");
        assert!(ext.cells.iter().any(|&(r, c, _)| r == 1 && c == 2));
        assert!(ext.cells.iter().any(|&(r, c, _)| r == 4 && c == 2));

        // 2) Connect collinear horizontal
        let ch_g = grid_from_str(&["2 . . 2 ."]);
        let ch_out = apply_grid_op(OgOp::GridConnectCollinearH, &GridState::from_input(&ch_g), None, -1, -1).unwrap();
        assert_eq!(ch_out.current.cells, vec![2, 2, 2, 2, 0]);

        // 3) Denoise isolated pixel
        let dn_g = grid_from_str(&[
            "3 3 3",
            "3 6 3",
            "3 3 3",
        ]);
        let dn_out = apply_grid_op(OgOp::GridDenoiseNeighbors, &GridState::from_input(&dn_g), None, -1, -1).unwrap();
        assert_eq!(dn_out.current.get(1, 1), Some(3));

        // 4) ReorderObjectsInSlots
        let ro_g = grid_from_str(&[
            "7 7 . 5 . 3",
            "7 7 . . . .",
        ]);
        let ro_st = GridState::from_input(&ro_g);
        let ro_objs = segment_grid(&ro_g, 0, SegmentationMode::Conn4);
        let ro_out = render_objects_op(OgOp::ReorderObjectsInSlots, &ro_st, &ro_objs, None, 0, -1).unwrap();
        assert_eq!((ro_out.current.height, ro_out.current.width), (2, 6));
        assert_eq!(ro_out.current.get(0, 5), Some(7), "largest object should move to rightmost slot");

        // 5) ObjectGraphHost::values_equal across distinct handle IDs
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &LanguageTag::new("en"));
        let mut host = ObjectGraphHost::from_registry(&reg);
        let h1 = host.insert_grid(GridState::from_input(&ch_g));
        let h2 = host.insert_grid(GridState::from_input(&ch_g));
        assert_ne!(h1, h2);
        assert!(host.values_equal(&h1, &h2));
        let mut k1 = String::new();
        let mut k2 = String::new();
        host.value_semantic_key(&h1, &mut k1);
        host.value_semantic_key(&h2, &mut k2);
        assert_eq!(k1, k2);
    }

    #[test]
    fn m129_3_extend_full_dir_stops_at_obstacle() {
        let g = grid_from_str(&[
            "2 2 . . .",
            "2 2 . 5 .",
            ". . . . .",
        ]);
        let st = GridState::from_input(&g);
        let objs = segment_grid(&g, 0, SegmentationMode::Conn4);
        let box2 = objs.iter().find(|o| o.primary_color == 2).unwrap();
        let ext = transform_object(OgOp::ObjExtendFullDir, box2, Some(&st), None, 3).unwrap();
        // Row 0 has no obstacle: extends all the way to col 4.
        for c in 0..5 {
            assert!(ext.cells.iter().any(|&(r, cc, _)| r == 0 && cc == c));
        }
        // Row 1 stops before obstacle 5 at col 3.
        assert!(ext.cells.iter().any(|&(r, cc, _)| r == 1 && cc == 2));
        assert!(!ext.cells.iter().any(|&(r, cc, _)| r == 1 && cc == 3));
        assert!(!ext.cells.iter().any(|&(r, cc, _)| r == 1 && cc == 4));
    }

    #[test]
    fn m129_4_anchor_by_color_multicolor_interior_crop_and_denoise_stripes() {
        // 1) GridDenoiseNeighbors resolves horizontal-stripe tie-break
        let stripes = grid_from_str(&[
            "4 4 4 4 4",
            "3 3 6 3 3",
            "4 4 4 4 4",
        ]);
        let dn = apply_grid_op(
            OgOp::GridDenoiseNeighbors,
            &GridState::from_input(&stripes),
            None,
            -1,
            -1,
        )
        .unwrap();
        assert_eq!(dn.current.get(1, 2), Some(3));

        // 2) AnchorByColorLargest encloses a dot inside a dotted frame
        let dotted = grid_from_str(&[
            "2 . 2 . 2",
            ". . . . .",
            "2 . 5 . 2",
            ". . . . .",
            "2 . 2 . 2",
        ]);
        let by_col = segment_grid(&dotted, 0, anchor_seg_mode(OgOp::AnchorByColorLargest));
        let frame = select_anchor(&by_col, OgOp::AnchorByColorLargest).unwrap();
        let c4 = segment_grid(&dotted, 0, SegmentationMode::Conn4);
        let dot5 = c4.iter().find(|o| o.primary_color == 5).unwrap();
        assert!(eval_binary_rel(OgOp::RelInsideBbox, dot5, &frame));

        // 3) AnchorMulticolor selects a 2-color template & StampTemplateAtTargets stamps it
        let stamp_g = grid_from_str(&[
            "2 2 2 . . . . .",
            "2 4 2 . 8 8 8 .",
            "2 2 2 . 8 . 8 .",
            ". . . . 8 8 8 .",
        ]);
        let mc_objs = segment_grid(&stamp_g, 0, anchor_seg_mode(OgOp::AnchorMulticolor));
        let tpl = select_anchor(&mc_objs, OgOp::AnchorMulticolor).unwrap();
        assert_eq!(tpl.bbox_h(), 3);
        let hollow_objs = segment_grid(&stamp_g, 0, SegmentationMode::Conn4);
        let hollow: Vec<VisualObject> = hollow_objs.into_iter().filter(|o| o.has_hole).collect();
        let stamped = render_objects_op(
            OgOp::StampTemplateAtTargets,
            &GridState::from_input(&stamp_g),
            &hollow,
            Some(&tpl),
            -1,
            -1,
        )
        .unwrap();
        assert_eq!(stamped.current.get(2, 5), Some(4));

        // 4) CropObjectInteriorFromGrid via evaluate_expr
        let crop_g = grid_from_str(&[
            ". . . . .",
            ". 3 3 3 .",
            ". 3 1 3 .",
            ". 3 3 3 .",
            ". . . . .",
        ]);
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &LanguageTag::new("en"));
        let mut host = ObjectGraphHost::from_registry(&reg);
        let lib = ConceptProgramLibrary::default();
        let gh = host.insert_grid(GridState::from_input(&crop_g));
        let expr = ConceptExpr::Call {
            concept: reg.cid(OgOp::CropObjectInteriorFromGrid),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Filter {
                    list: Box::new(ConceptExpr::Call {
                        concept: reg.cid(OgOp::Objects4Conn),
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    pred: Box::new(ConceptExpr::Lambda {
                        params: 1,
                        body: Box::new(ConceptExpr::RelMatch {
                            predicate: reg.cid(OgOp::IsHollow),
                            args: vec![ConceptExpr::Var(0)],
                        }),
                    }),
                },
            ],
        };
        let cv = evaluate_expr(&expr, &[gh], &lib, &mut host, EvalBudget::default()).unwrap();
        let cg = &host.get_grid(&cv).unwrap().current;
        assert_eq!((cg.height, cg.width), (1, 1));
        assert_eq!(cg.cells, vec![1]);
    }

    #[test]
    fn m129b_2_fold_ordinal_sort_slice_stack_pack_and_slots() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &LanguageTag::new("en"));
        let lib = ConceptProgramLibrary::default();
        let mut host = ObjectGraphHost::from_registry(&reg);

        // 1) SortObjects (area asc) + PlaceInSlots (bottom-left aligned = 1)
        let g = grid_from_str(&[
            ". 2 . . . .",
            ". 2 . . 4 .",
            ". 2 . 3 4 .",
            ". 2 . 3 4 .",
        ]);
        let gh = host.insert_grid(GridState::from_input(&g));
        let sort_slots_expr = ConceptExpr::Call {
            concept: reg.cid(OgOp::PlaceInSlots),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Call {
                    concept: reg.cid(OgOp::SortObjects),
                    args: vec![
                        ConceptExpr::Call {
                            concept: reg.cid(OgOp::Objects4Conn),
                            args: vec![ConceptExpr::Var(0)],
                        },
                        ConceptExpr::Const(ConceptValue::Int(4)),
                    ],
                },
                ConceptExpr::Const(ConceptValue::Int(1)),
            ],
        };
        let sv = evaluate_expr(
            &sort_slots_expr,
            std::slice::from_ref(&gh),
            &lib,
            &mut host,
            EvalBudget::default(),
        )
        .unwrap();
        let sg = &host.get_grid(&sv).unwrap().current;
        // Shortest bar (color 3, h=2) lands in leftmost slot (col 1) anchored at bottom row 3.
        assert_eq!(sg.get(3, 1), Some(3));
        assert_eq!(sg.get(2, 1), Some(3));
        assert_eq!(sg.get(1, 1), Some(0));
        // Tallest bar (color 2, h=4) lands in rightmost slot (col 4).
        assert_eq!(sg.get(0, 4), Some(2));
        assert_eq!(sg.get(3, 4), Some(2));

        // 2) ListSlice (median=2, even=5, odd=6, second=7)
        let objs = segment_grid(&g, 0, SegmentationMode::Conn4);
        assert_eq!(objs.len(), 3);
        let sorted = sort_objects_by_key(&objs, 0).unwrap();
        assert_eq!(slice_object_list(&sorted, 2).unwrap()[0].primary_color, 3);
        assert_eq!(slice_object_list(&sorted, 5).unwrap().len(), 2);
        assert_eq!(slice_object_list(&sorted, 6).unwrap()[0].primary_color, 3);
        assert_eq!(slice_object_list(&sorted, 7).unwrap()[0].primary_color, 3);

        // 3) SortByAnchorColorOrder & FoldRecolorByRankFromAnchor via evaluate_expr
        let lg = grid_from_str(&[
            "5 2 3 . . .",
            "5 2 3 . . .",
            ". . . . . .",
            ". 3 . 5 . 2",
        ]);
        let lgh = host.insert_grid(GridState::from_input(&lg));
        let recolor_expr = ConceptExpr::Call {
            concept: reg.cid(OgOp::RenderOnBg),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Fold {
                    list: Box::new(ConceptExpr::Call {
                        concept: reg.cid(OgOp::SortObjects),
                        args: vec![
                            ConceptExpr::Filter {
                                list: Box::new(ConceptExpr::Call {
                                    concept: reg.cid(OgOp::Objects4Conn),
                                    args: vec![ConceptExpr::Var(0)],
                                }),
                                pred: Box::new(ConceptExpr::Lambda {
                                    params: 1,
                                    body: Box::new(ConceptExpr::RelMatch {
                                        predicate: reg.cid(OgOp::IsSinglePixel),
                                        args: vec![ConceptExpr::Var(0)],
                                    }),
                                }),
                            },
                            ConceptExpr::Const(ConceptValue::Int(0)),
                        ],
                    }),
                    init: Box::new(ConceptExpr::Const(ConceptValue::List(Vec::new()))),
                    func: Box::new(ConceptExpr::Lambda {
                        params: 2,
                        body: Box::new(ConceptExpr::Call {
                            concept: reg.cid(OgOp::FoldRecolorByRankFromAnchor),
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Var(1),
                                ConceptExpr::Call {
                                    concept: reg.cid(OgOp::AnchorMulticolor),
                                    args: vec![ConceptExpr::Var(2)],
                                },
                            ],
                        }),
                    }),
                },
            ],
        };
        let rv = evaluate_expr(&recolor_expr, &[lgh], &lib, &mut host, EvalBudget::default()).unwrap();
        let rg = &host.get_grid(&rv).unwrap().current;
        assert_eq!(rg.get(3, 1), Some(5));
        assert_eq!(rg.get(3, 3), Some(2));
        assert_eq!(rg.get(3, 5), Some(3));

        // 4) Fold + FoldStackDir (gravity stack down onto empty bg)
        let st_g = grid_from_str(&[
            ". 1 .",
            ". . .",
            ". 2 .",
            ". . .",
        ]);
        let sgh = host.insert_grid(GridState::from_input(&st_g));
        let stack_expr = ConceptExpr::Fold {
            list: Box::new(ConceptExpr::Call {
                concept: reg.cid(OgOp::SortObjects),
                args: vec![
                    ConceptExpr::Call {
                        concept: reg.cid(OgOp::Objects4Conn),
                        args: vec![ConceptExpr::Var(0)],
                    },
                    ConceptExpr::Const(ConceptValue::Int(3)), // bottom-to-top
                ],
            }),
            init: Box::new(ConceptExpr::Call {
                concept: reg.cid(OgOp::GridEmptyBg),
                args: vec![ConceptExpr::Var(0)],
            }),
            func: Box::new(ConceptExpr::Lambda {
                params: 2,
                body: Box::new(ConceptExpr::Call {
                    concept: reg.cid(OgOp::FoldStackDir),
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Var(1),
                        ConceptExpr::Const(ConceptValue::Int(1)), // down
                    ],
                }),
            }),
        };
        let stv = evaluate_expr(&stack_expr, &[sgh], &lib, &mut host, EvalBudget::default()).unwrap();
        let st_out = &host.get_grid(&stv).unwrap().current;
        assert_eq!(st_out.get(3, 1), Some(2));
        assert_eq!(st_out.get(2, 1), Some(1));

        // 5) FoldPackAfterPrev & FoldPropagateShiftStep
        let packed = fold_list_step(OgOp::FoldPackAfterPrev, &[], &sorted[0], None, 0).unwrap();
        let packed = fold_list_step(OgOp::FoldPackAfterPrev, &packed, &sorted[1], None, 0).unwrap();
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[1].bbox.2, packed[0].bbox.3 + 1);
        let kept = fold_list_step(OgOp::FoldPropagateShiftStep, &[], &sorted[0], None, 0).unwrap();
        let kept = fold_list_step(OgOp::FoldPropagateShiftStep, &kept, &sorted[1], None, 0).unwrap();
        assert_eq!(kept.len(), 1); // area(3) == 2 <= area(2) == 4
        let kept = fold_list_step(OgOp::FoldPropagateShiftStep, &kept, &sorted[2], None, 0).unwrap();
        assert_eq!(kept.len(), 1);
    }

    #[test]
    fn m129c_1_ordinal_sort_keys_order_preserving_pack_and_stitch_filter() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &LanguageTag::new("en"));
        let host = ObjectGraphHost::from_registry(&reg);

        // Tall narrow bar (color 2, h=4, w=1, area=4), short wide bar (color 3, h=1, w=3, area=3),
        // medium bar (color 4, h=2, w=2, area=4).
        let g = grid_from_str(&[
            "2 . . . . . .",
            "2 . . . . . .",
            "2 . 3 3 3 . .",
            "2 . . . . 4 4",
            ". . . . . 4 4",
        ]);
        let st = GridState::from_input(&g);
        let objs = segment_grid(&g, 0, SegmentationMode::Conn4);
        assert_eq!(objs.len(), 3);

        // Sort keys 8..=13 (bbox_h asc/desc, bbox_w asc/desc, color freq asc/desc)
        let by_h_asc = sort_objects_by_key(&objs, 8).unwrap();
        assert_eq!(by_h_asc[0].primary_color, 3);
        assert_eq!(by_h_asc[2].primary_color, 2);
        let by_h_desc = sort_objects_by_key(&objs, 9).unwrap();
        assert_eq!(by_h_desc[0].primary_color, 2);
        assert_eq!(by_h_desc[2].primary_color, 3);
        let by_w_asc = sort_objects_by_key(&objs, 10).unwrap();
        assert_eq!(by_w_asc[0].primary_color, 2);
        assert_eq!(by_w_asc[2].primary_color, 3);
        let by_w_desc = sort_objects_by_key(&objs, 11).unwrap();
        assert_eq!(by_w_desc[0].primary_color, 3);
        let by_cf_asc = sort_objects_by_key(&objs, 12).unwrap();
        assert_eq!(by_cf_asc[0].primary_color, 3);
        let by_cf_desc = sort_objects_by_key(&objs, 13).unwrap();
        assert_eq!(by_cf_desc[2].primary_color, 3);

        // Order-preserving SortAndPackH param1=6 (1-cell gap, bottom-aligned) & param1=5 (tight, top)
        let packed_bot = render_objects_op(OgOp::SortAndPackH, &st, &by_h_asc, None, 6, -1)
            .unwrap()
            .current;
        assert_eq!(packed_bot.height, 4);
        assert_eq!(packed_bot.width, 3 + 1 + 2 + 1 + 1); // 8
        assert_eq!(packed_bot.get(3, 0), Some(3)); // bottom-aligned short wide bar
        assert_eq!(packed_bot.get(0, 7), Some(2)); // tall narrow bar at far right

        let packed_tight = render_objects_op(OgOp::SortAndPackH, &st, &by_h_asc, None, 5, -1)
            .unwrap()
            .current;
        assert_eq!(packed_tight.width, 3 + 2 + 1); // 6
        assert_eq!(packed_tight.get(0, 0), Some(3));

        // TaskConstraintProfile detects height=1 / width=1 / multicolor anchor
        let prof_v = TaskConstraintProfile::from_train_pairs(&[GridPair {
            input: g.clone(),
            output: grid_from_str(&["2", "2", "2"]),
        }]);
        assert!(prof_v.all_width_1);
        assert!(!prof_v.all_height_1);

        // ObjectGraphHost::reject_stitch_abstraction rejects bare Lambda, arity=0, Anchor* root,
        // and accepts Grid/ObjList macros and nested invented ConceptIds.
        let bare_lam = ConceptExpr::Lambda {
            params: 1,
            body: Box::new(ConceptExpr::Call {
                concept: reg.cid(OgOp::ObjCompleteSymH),
                args: vec![ConceptExpr::Var(0)],
            }),
        };
        assert!(host.reject_stitch_abstraction(&bare_lam, 1, 5, 5.0));
        let anchor_root = ConceptExpr::Call {
            concept: reg.cid(OgOp::AnchorLargest),
            args: vec![ConceptExpr::Var(0)],
        };
        assert!(host.reject_stitch_abstraction(&anchor_root, 1, 5, 5.0));
        let valid_l1 = ConceptExpr::Call {
            concept: reg.cid(OgOp::RenderOnBg),
            args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
        };
        assert!(!host.reject_stitch_abstraction(&valid_l1, 2, 4, 5.0));
        assert!(host.reject_stitch_abstraction(&valid_l1, 0, 4, 5.0));
        let nested_l2 = ConceptExpr::Call {
            concept: ConceptId(9999),
            args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
        };
        assert!(!host.reject_stitch_abstraction(&nested_l2, 2, 2, 4.0));
        // 3 nested filters rejected
        let f1 = ConceptExpr::Filter {
            list: Box::new(ConceptExpr::Var(0)),
            pred: Box::new(ConceptExpr::Var(1)),
        };
        let f2 = ConceptExpr::Filter {
            list: Box::new(f1),
            pred: Box::new(ConceptExpr::Var(1)),
        };
        let f3 = ConceptExpr::Filter {
            list: Box::new(f2),
            pred: Box::new(ConceptExpr::Var(1)),
        };
        assert_eq!(count_nested_filters(&f3), 3);
        assert!(host.reject_stitch_abstraction(&f3, 2, 5, 10.0));
    }

    #[test]
    fn m129d_1_new_spatial_ordinal_ops_and_place_in_slots_align() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::new("en");
        let reg = ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let mut host = ObjectGraphHost::from_registry(&reg);
        let lib = ConceptProgramLibrary::default();
        let budget = EvalBudget::default();

        // 1. StampTemplateInTargetColor via evaluate_expr
        let tpl_g = grid_from_str(&[
            "02000",
            "23200",
            "02000",
            "00040",
            "00000",
        ]);
        let gh = host.insert_grid(GridState::from_input(&tpl_g));
        let expr_stamp = ConceptExpr::Call {
            concept: reg.cid(OgOp::StampTemplateInTargetColor),
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Call {
                    concept: reg.cid(OgOp::ObjectsMulticolor),
                    args: vec![ConceptExpr::Var(0)],
                },
                ConceptExpr::Call {
                    concept: reg.cid(OgOp::AnchorMulticolor),
                    args: vec![ConceptExpr::Var(0)],
                },
            ],
        };
        let stamped_v = evaluate_expr(&expr_stamp, &[gh], &lib, &mut host, budget).unwrap();
        let stamped = host.get_grid(&stamped_v).unwrap().current.clone();
        assert_eq!(stamped.get(2, 3), Some(4));
        assert_eq!(stamped.get(3, 2), Some(4));
        assert_eq!(stamped.get(3, 4), Some(4));
        assert_eq!(stamped.get(4, 3), Some(4));

        // 2. ObjMirrorAcrossAnchor (horizontal divider, vertical divider, point landmark)
        let h_g = grid_from_str(&[
            "02000",
            "00000",
            "55555",
            "00000",
            "00000",
        ]);
        let h_st = GridState::from_input(&h_g);
        let h_objs = segment_grid(&h_st.current, h_st.bg, SegmentationMode::Conn4);
        let h_div = select_anchor(&h_objs, OgOp::AnchorDivider).unwrap();
        let h_dot = h_objs.iter().find(|o| o.primary_color == 2).unwrap();
        let mh = transform_object(OgOp::ObjMirrorAcrossAnchor, h_dot, Some(&h_st), Some(&h_div), -1).unwrap();
        assert_eq!(mh.cells, vec![(4, 1, 2)]);

        let v_g = grid_from_str(&[
            "20500",
            "00500",
            "00500",
            "00500",
            "00500",
        ]);
        let v_st = GridState::from_input(&v_g);
        let v_objs = segment_grid(&v_st.current, v_st.bg, SegmentationMode::Conn4);
        let v_div = select_anchor(&v_objs, OgOp::AnchorDivider).unwrap();
        let v_dot = v_objs.iter().find(|o| o.primary_color == 2).unwrap();
        let mv = transform_object(OgOp::ObjMirrorAcrossAnchor, v_dot, Some(&v_st), Some(&v_div), -1).unwrap();
        assert_eq!(mv.cells, vec![(0, 4, 2)]);

        let p_g = grid_from_str(&[
            "20000",
            "00000",
            "00500",
            "00000",
            "00000",
        ]);
        let p_st = GridState::from_input(&p_g);
        let p_objs = segment_grid(&p_st.current, p_st.bg, SegmentationMode::Conn4);
        let p_anc = p_objs.iter().find(|o| o.primary_color == 5).unwrap();
        let p_dot = p_objs.iter().find(|o| o.primary_color == 2).unwrap();
        let mp = transform_object(OgOp::ObjMirrorAcrossAnchor, p_dot, Some(&p_st), Some(p_anc), -1).unwrap();
        assert_eq!(mp.cells, vec![(4, 4, 2)]);

        // 3. ReorderColorsInSlots via call_primitive
        let r_g = grid_from_str(&[
            "22030",
            "22000",
        ]);
        let r_st = GridState::from_input(&r_g);
        let r_objs = segment_grid(&r_st.current, r_st.bg, SegmentationMode::Conn4);
        let sorted_area = sort_objects_by_key(&r_objs, 4).unwrap(); // small(3) then big(2)
        let r_gh = host.insert_grid(r_st);
        let r_lh = ConceptValue::List(
            sorted_area
                .into_iter()
                .map(|o| host.insert_object(o))
                .collect(),
        );
        let reord_v = host
            .call_primitive(reg.cid(OgOp::ReorderColorsInSlots), &[r_gh, r_lh])
            .unwrap();
        let reord = host.get_grid(&reord_v).unwrap().current.clone();
        assert_eq!(reord.get(0, 0), Some(3));
        assert_eq!(reord.get(0, 3), Some(2));

        // 4. PlaceInSlots modes 4 (top-right) and 5 (middle-left)
        let s_g = grid_from_str(&[
            "22200",
            "00000",
            "30000",
            "30000",
            "30000",
        ]);
        let s_st = GridState::from_input(&s_g);
        let s_objs = segment_grid(&s_st.current, s_st.bg, SegmentationMode::Conn4);
        let placed_r = render_objects_op(OgOp::PlaceInSlots, &s_st, &s_objs, None, 4, -1).unwrap();
        assert_eq!(placed_r.current.get(0, 2), Some(2));
        let placed_ml = render_objects_op(OgOp::PlaceInSlots, &s_st, &s_objs, None, 5, -1).unwrap();
        assert!(placed_ml.current.get(0, 0) == Some(2) || placed_ml.current.get(2, 0) == Some(3));
        assert!(is_grid_or_obj_list_op(OgOp::StampTemplateInTargetColor));
        assert!(is_grid_or_obj_list_op(OgOp::ReorderColorsInSlots));
        assert!(!is_grid_or_obj_list_op(OgOp::ObjMirrorAcrossAnchor));
    }

    #[test]
    fn m129f_2_inplace_pack_radial_sort_and_reverse_slice() {
        // 1. SortAndPackH in-place mode 8 (top-aligned, gap=1) and 10 (bottom-aligned, gap=1)
        // preserves canvas dimensions and untouched anchor row.
        let g = grid_from_str(&[
            "5555555",
            "0000000",
            "0200300",
            "0200300",
            "0000300",
        ]);
        let st = GridState::from_input(&g);
        let objs: Vec<VisualObject> = segment_grid(&st.current, st.bg, SegmentationMode::Conn4)
            .into_iter()
            .filter(|o| !o.is_divider())
            .collect();
        let sorted_desc = sort_objects_by_key(&objs, 5).unwrap(); // 3 (h=3) then 2 (h=2)
        let p_top = render_objects_op(OgOp::SortAndPackH, &st, &sorted_desc, None, 8, -1).unwrap();
        assert_eq!((p_top.current.height, p_top.current.width), (5, 7));
        assert_eq!(p_top.current.get(0, 0), Some(5)); // anchor preserved
        assert_eq!(p_top.current.get(2, 1), Some(3));
        assert_eq!(p_top.current.get(2, 3), Some(2));
        assert_eq!(p_top.current.get(4, 3), Some(0));

        let p_bot = render_objects_op(OgOp::SortAndPackH, &st, &sorted_desc, None, 10, -1).unwrap();
        assert_eq!((p_bot.current.height, p_bot.current.width), (5, 7));
        assert_eq!(p_bot.current.get(0, 6), Some(5)); // anchor preserved
        assert_eq!(p_bot.current.get(4, 1), Some(3));
        assert_eq!(p_bot.current.get(4, 3), Some(2));
        assert_eq!(p_bot.current.get(2, 3), Some(0));

        // 2. Radial sort keys 14 (inner-to-outer) and 15 (outer-to-inner)
        let rg = grid_from_str(&[
            "20000",
            "00000",
            "00300",
            "00000",
            "00000",
        ]);
        let r_objs = segment_grid(&rg, 0, SegmentationMode::Conn4);
        let inner = sort_objects_by_key(&r_objs, 14).unwrap();
        let outer = sort_objects_by_key(&r_objs, 15).unwrap();
        assert_eq!(inner[0].primary_color, 3);
        assert_eq!(outer[0].primary_color, 2);

        // 3. Reverse slice mode 9
        let rev = slice_object_list(&inner, 9).unwrap();
        assert_eq!(rev[0].primary_color, 2);
        assert_eq!(rev[1].primary_color, 3);
    }

    #[test]
    fn m129g_1_core_geometry_ops_and_unobstructed_slide() {
        assert_eq!(OgOp::ALL.len(), 134);
        assert!(!is_grid_or_obj_list_op(OgOp::IsRect));
        assert!(!is_grid_or_obj_list_op(OgOp::RelInsideInterior));
        assert!(!is_grid_or_obj_list_op(OgOp::ObjRecolorToAnchorColor));
        assert!(!is_grid_or_obj_list_op(OgOp::ObjMoveToGridCenter));

        // Hollow frame containing a single inner pixel.
        let g = grid_from_str(&[
            "22222",
            "20302",
            "20002",
            "22222",
            "00000",
        ]);
        let st = GridState::from_input(&g);
        let o4 = segment_grid(&st.current, st.bg, SegmentationMode::Conn4);
        let frame = o4.iter().find(|o| o.primary_color == 2).unwrap();
        let dot = o4.iter().find(|o| o.primary_color == 3).unwrap();
        assert!(eval_unary_pred(OgOp::IsRect, dot)); // 1x1 filled rect
        assert!(eval_unary_pred(OgOp::IsHollow, frame));
        assert!(!eval_unary_pred(OgOp::IsRect, frame)); // hollow frame != filled rect
        assert!(eval_binary_rel(OgOp::RelInsideInterior, dot, frame));
        assert!(!eval_binary_rel(OgOp::RelInsideInterior, frame, dot));

        let recolored =
            transform_object(OgOp::ObjRecolorToAnchorColor, dot, None, Some(frame), -1).unwrap();
        assert_eq!(recolored.primary_color, 2);

        let moved =
            transform_object(OgOp::ObjMoveToGridCenter, dot, Some(&st), None, -1).unwrap();
        assert_eq!(moved.bbox, (2, 2, 2, 2));

        let marked = transform_object(OgOp::ObjMarkCenter, frame, None, None, 15).unwrap();
        assert!(marked
            .cells
            .iter()
            .any(|&(r, c, cl)| cl == 5 && (1..=2).contains(&r) && (1..=3).contains(&c)));

        // Unobstructed slide crosses an obstacle to reach the grid boundary.
        let sg = grid_from_str(&[
            "02000",
            "00000",
            "04000",
            "00000",
            "00000",
        ]);
        let sst = GridState::from_input(&sg);
        let sobjs = segment_grid(&sst.current, sst.bg, SegmentationMode::Conn4);
        let top_dot = sobjs.iter().find(|o| o.primary_color == 2).unwrap();
        let slid_blocked = transform_object(OgOp::ObjSlideDir, top_dot, Some(&sst), None, 1).unwrap();
        assert_eq!(slid_blocked.bbox, (1, 1, 1, 1));
        let slid_free = transform_object(OgOp::ObjSlideDir, top_dot, Some(&sst), None, 5).unwrap();
        assert_eq!(slid_free.bbox, (4, 4, 1, 1));

        // Universal input colors are sorted and deterministic.
        let p1 = GridPair {
            input: grid_from_str(&["203", "000"]),
            output: grid_from_str(&["203", "000"]),
        };
        let p2 = GridPair {
            input: grid_from_str(&["304", "000"]),
            output: grid_from_str(&["304", "000"]),
        };
        let prof = TaskConstraintProfile::from_train_pairs(&[p1, p2]);
        assert_eq!(prof.universal_in_colors, vec![3]);
    }

    #[test]
    fn m129i_parity_obj_center_and_template_overlap_skip() {
        // Even 4x4 hollow frame gets parity-symmetric 2x2 center mark in interior (rows 1..=2, cols 1..=2).
        let g = grid_from_str(&[
            "1111",
            "1001",
            "1001",
            "1111",
        ]);
        let st = GridState::from_input(&g);
        let objs = segment_grid(&st.current, st.bg, SegmentationMode::Conn4);
        let frame = objs.first().expect("frame");
        let marked = transform_object(OgOp::ObjMarkCenter, frame, None, None, 15).expect("mark");
        for r in 1..=2 {
            for c in 1..=2 {
                assert!(
                    marked.cells.iter().any(|&(rr, cc, cl)| rr == r && cc == c && cl == 5),
                    "expected parity center cell ({r},{c}) marked 5"
                );
            }
        }

        // Template stamping skips any target sharing cells with the template (prevents self-stamp).
        let tg = grid_from_str(&[
            "23000",
            "22000",
            "00000",
            "00030",
            "00000",
        ]);
        let tst = GridState::from_input(&tg);
        let multi = segment_grid(&tst.current, tst.bg, SegmentationMode::Multicolor4);
        let tpl = multi.iter().find(|o| o.cells.len() == 4).expect("tpl");
        let single_c4 = segment_grid(&tst.current, tst.bg, SegmentationMode::Conn4);
        let stamped = render_objects_op(
            OgOp::StampTemplateAtTargets,
            &tst,
            &single_c4,
            Some(tpl),
            -1,
            -1,
        )
        .expect("stamp");
        // Keypoint alignment maps template's unique color-3 cell (0,1) onto target dot (3,3),
        // while template's own Conn4 sub-component at (0,1) is skipped rather than self-stamped.
        assert_eq!(stamped.current.cells[3 * 5 + 2], 2);
        assert_eq!(stamped.current.cells[3 * 5 + 3], 3);
        assert_eq!(stamped.current.cells[4 * 5 + 2], 2);
        assert_eq!(stamped.current.cells[4 * 5 + 3], 2);
        assert_eq!(stamped.current.cells[2], 0);
    }

    #[test]
    fn m129k_1_residual_512d_separates_enclosure_ray_symmetry_and_periodic() {
        let cos = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
        };
        // (a) Hole-enclosure fill
        let enc_in = grid_from_str(&[
            ".......",
            ".1111..",
            ".1..1..",
            ".1..1..",
            ".1111..",
            ".......",
            ".......",
        ]);
        let enc_out = grid_from_str(&[
            ".......",
            ".1111..",
            ".1221..",
            ".1221..",
            ".1111..",
            ".......",
            ".......",
        ]);
        let enc_in2 = grid_from_str(&[
            "........",
            "..3333..",
            "..3..3..",
            "..3333..",
            "........",
            "........",
        ]);
        let enc_out2 = grid_from_str(&[
            "........",
            "..3333..",
            "..3443..",
            "..3333..",
            "........",
            "........",
        ]);
        // (b) Collinear ray-gap connection
        let ray_in = grid_from_str(&[
            ".......",
            "1.....1",
            ".......",
            ".......",
            "2.....2",
            ".......",
            ".......",
        ]);
        let ray_out = grid_from_str(&[
            ".......",
            "1111111",
            ".......",
            ".......",
            "2222222",
            ".......",
            ".......",
        ]);
        let ray_in_h2 = grid_from_str(&[
            ".......",
            ".......",
            "4.....4",
            ".......",
            ".......",
            "3...3..",
            ".......",
        ]);
        let ray_out_h2 = grid_from_str(&[
            ".......",
            ".......",
            "4444444",
            ".......",
            ".......",
            "33333..",
            ".......",
        ]);
        let ray_in_v = grid_from_str(&[
            ".......",
            "..3....",
            ".......",
            ".......",
            ".......",
            "..3....",
            ".......",
        ]);
        let ray_out_v = grid_from_str(&[
            ".......",
            "..3....",
            "..3....",
            "..3....",
            "..3....",
            "..3....",
            ".......",
        ]);
        // (c) H-reflection symmetry completion
        let sym_in = grid_from_str(&[
            "11.....",
            "1......",
            "111....",
            "1......",
            "11.....",
            ".......",
            ".......",
        ]);
        let sym_out = grid_from_str(&[
            "11...11",
            "1.....1",
            "111.111",
            "1.....1",
            "11...11",
            ".......",
            ".......",
        ]);
        let sym_in2 = grid_from_str(&[
            "222....",
            ".2.....",
            "22.....",
            ".......",
            ".......",
            ".......",
            ".......",
        ]);
        let sym_out2 = grid_from_str(&[
            "222.222",
            ".2...2.",
            "22...22",
            ".......",
            ".......",
            ".......",
            ".......",
        ]);
        // (d) 2D periodic tiling (expand 2x2)
        let per_in = grid_from_str(&[
            "12",
            "34",
        ]);
        let per_out = grid_from_str(&[
            "1212",
            "3434",
            "1212",
            "3434",
        ]);
        let per_in2 = grid_from_str(&[
            "56",
            "78",
        ]);
        let per_out2 = grid_from_str(&[
            "5656",
            "7878",
            "5656",
            "7878",
        ]);
        // (e) Opposite horizontal shifts (+dc vs -dc)
        let sh_base = grid_from_str(&[
            ".......",
            "..11...",
            "..11...",
            ".......",
            ".......",
        ]);
        let sh_right = grid_from_str(&[
            ".......",
            "....11.",
            "....11.",
            ".......",
            ".......",
        ]);
        let sh_left = grid_from_str(&[
            ".......",
            "11.....",
            "11.....",
            ".......",
            ".......",
        ]);

        let v_enc = encode_residual_512d(&[enc_in], &[enc_out]);
        let v_enc2 = encode_residual_512d(&[enc_in2], &[enc_out2]);
        let v_ray = encode_residual_512d(&[ray_in], &[ray_out]);
        let v_ray_h2 = encode_residual_512d(&[ray_in_h2], &[ray_out_h2]);
        let v_ray_v = encode_residual_512d(&[ray_in_v], &[ray_out_v]);
        let v_sym = encode_residual_512d(&[sym_in], &[sym_out]);
        let v_sym2 = encode_residual_512d(&[sym_in2], &[sym_out2]);
        let v_per = encode_residual_512d(&[per_in], &[per_out]);
        let v_per2 = encode_residual_512d(&[per_in2], &[per_out2]);
        let v_shr = encode_residual_512d(std::slice::from_ref(&sh_base), &[sh_right]);
        let v_shl = encode_residual_512d(std::slice::from_ref(&sh_base), &[sh_left]);

        for v in [&v_enc, &v_ray, &v_sym, &v_per, &v_shr, &v_shl] {
            assert_eq!(v.len(), DEFAULT_CONCEPT_DIM);
            assert!(v.iter().all(|x| x.is_finite()));
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
            let tail_l2: f32 = v[396..512].iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(tail_l2 > 0.25, "expected active 396..512 tail, got {tail_l2}");
            let obj_l2: f32 = v[128..396].iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(obj_l2 > 0.25, "expected active M141-1 128..396 object-file subspace, got {obj_l2}");
        }
        // R-329 pure-delta invariant: identity transformation has strictly zero 128..396 object-file delta.
        let v_id = encode_residual_512d(std::slice::from_ref(&sh_base), std::slice::from_ref(&sh_base));
        assert!(
            v_id[128..396].iter().all(|&x| x == 0.0),
            "R-329 pure-delta invariant: identity 128..396 dims must be strictly 0.0"
        );

        let fams = [
            ("enc", &v_enc, &v_enc2),
            ("ray", &v_ray, &v_ray_h2),
            ("sym", &v_sym, &v_sym2),
            ("per", &v_per, &v_per2),
        ];
        let mut max_cross_ray = f32::NEG_INFINITY;
        for (i, (name, a1, a2)) in fams.iter().enumerate() {
            let same = cos(a1, a2);
            let max_cross = fams
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, (_, b1, _))| cos(a1, b1))
                .fold(f32::NEG_INFINITY, f32::max);
            if *name == "ray" {
                max_cross_ray = max_cross;
            }
            assert!(
                same - max_cross > 0.35,
                "family {name}: same={same:.3} max_cross={max_cross:.3} (margin={:.3} <= 0.35)",
                same - max_cross
            );
        }
        let ray_same_h = cos(&v_ray, &v_ray_h2);
        let ray_cross_hv = cos(&v_ray, &v_ray_v);
        assert!(
            ray_cross_hv - max_cross_ray > 0.20,
            "cross-orientation ray transfer: hv={ray_cross_hv:.3} max_cross={max_cross_ray:.3} (margin={:.3} <= 0.20)",
            ray_cross_hv - max_cross_ray
        );
        assert!(
            ray_cross_hv < ray_same_h,
            "directional ray distinction lost: hv={ray_cross_hv:.3} >= hh={ray_same_h:.3}"
        );
        let sh_cos = cos(&v_shr, &v_shl);
        assert!(
            1.0 - sh_cos > 0.35,
            "+dc vs -dc must separate cleanly: cos={sh_cos:.3}"
        );
    }

    #[test]
    fn m141_1_object_file_pure_delta_subspace_separates_transforms_and_is_color_invariant() {
        let cos_slice = |a: &[f32], b: &[f32]| -> f32 {
            let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            let na: f32 = a.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
            let nb: f32 = b.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
            dot / (na * nb)
        };
        // Slide-to-boundary vs its palette-permuted twin
        let sl_a_in = grid_from_str(&[
            ".......",
            "..11...",
            "..11...",
            ".......",
        ]);
        let sl_a_out = grid_from_str(&[
            ".......",
            ".....11",
            ".....11",
            ".......",
        ]);
        let sl_b_in = grid_from_str(&[
            ".......",
            "..77...",
            "..77...",
            ".......",
        ]);
        let sl_b_out = grid_from_str(&[
            ".......",
            ".....77",
            ".....77",
            ".......",
        ]);
        // Delete smallest object
        let del_in = grid_from_str(&[
            "111..2.",
            "111....",
            "111....",
        ]);
        let del_out = grid_from_str(&[
            "111....",
            "111....",
            "111....",
        ]);
        // In-place recolor
        let rec_in = grid_from_str(&[
            ".......",
            "..11...",
            "..11...",
            ".......",
        ]);
        let rec_out = grid_from_str(&[
            ".......",
            "..33...",
            "..33...",
            ".......",
        ]);
        let v_sl_a = encode_residual_512d(&[sl_a_in], &[sl_a_out]);
        let v_sl_b = encode_residual_512d(&[sl_b_in], &[sl_b_out]);
        let v_del = encode_residual_512d(&[del_in], &[del_out]);
        let v_rec = encode_residual_512d(&[rec_in], &[rec_out]);

        let perm_cos = cos_slice(&v_sl_a[128..396], &v_sl_b[128..396]);
        assert!(
            perm_cos > 0.999,
            "128..396 object-file delta must be color-permutation invariant, got {perm_cos:.4}"
        );
        let c_sl_del = cos_slice(&v_sl_a[128..396], &v_del[128..396]);
        let c_sl_rec = cos_slice(&v_sl_a[128..396], &v_rec[128..396]);
        assert!(
            c_sl_del < 0.45 && c_sl_rec < 0.45,
            "slide must separate cleanly from delete ({c_sl_del:.3}) and recolor ({c_sl_rec:.3})"
        );
        // Verify 3D kinematic bridge alignment with 2D slide-to-boundary (`320..396`).
        let video_slide = SharedObjectFileDeltaSummary {
            persist_frac: 0.0,
            displaced_frac: 1.0,
            mean_disp_x: 0.8,
            mean_disp_mag: 0.8,
            max_disp_mag: 0.8,
            axis_align_x_vs_y: 1.0,
            coherent_motion: 1.0,
            boundary_clearance_delta: -0.6,
            touched_boundary_delta: 1.0,
            appearance_stability: 1.0,
            ..Default::default()
        };
        let vb = encode_shared_object_file_kinematic_bridge_76d(&video_slide);
        let bridge_slide_cos = cos_slice(&vb, &v_sl_a[320..396]);
        let bridge_del_cos = cos_slice(&vb, &v_del[320..396]);
        assert!(
            bridge_slide_cos > 0.55 && bridge_slide_cos > bridge_del_cos + 0.30,
            "3D video slide bridge must align with 2D slide ({bridge_slide_cos:.3}) > delete ({bridge_del_cos:.3})"
        );
    }
}
