//! `M127` Step 0 — External Fluid Abstraction Benchmark (`ConceptARC` Sleep Transfer).
//!
//! Pure-Rust, 100% CPU, zero-LLM evaluation under Pillar 1 of `docs/EVAL_CHARTER.md`:
//! - Loads strictly held-out `ConceptARC` tasks (16 concept groups × 10 tasks = 160 tasks,
//!   480 test grids) from `data/eval/concept_arc/corpus/`.
//! - Enforces strict disjoint `wake` vs. `eval` splits (`Stratified5050` default: 80/80 tasks,
//!   `CrossGroup12v4` diagnostic: 120/40 tasks) with verified `0` overlap.
//! - Uses a compact, general, non-cheating 32-primitive visual grid DSL mapped 1-to-1 to
//!   grounded `ConceptId`s in `AssociativeMemory`.
//! - Encodes solved Wake-phase programs as position-independent Dataflow-Chain
//!   `GroundedActionStep` traces and runs `M125`'s real Wake-Sleep MDL compression
//!   (`AssociativeMemory::consolidate_procedural_skills_mdl`) to organically mint reusable
//!   nameless `ConceptId` abstractions (Level 1 -> Level 2+).
//! - Compares `flat_zero_sleep` vs. `wake_sleep_mdl` on unseen `eval` test grids at the exact
//!   same `eval_max_nodes` budget, emitting raw predicted grids + `ThoughtIR` explanations
//!   with zero LLM scoring.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

use neuroaxis_core::{
    AffectToneHint, ConceptId, DEFAULT_CONCEPT_DIM, DEFAULT_UNFOLD_MAX_DEPTH, GroundedActionStep,
    GroundedAtom, LanguageTag, PartOfSpeech, ProceduralSkillLibrary, SemanticCategory,
    THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
    unfold_concept_for_listener, unfold_for_listener,
};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::discourse_planner::MemoryTomUnfoldResolver;

pub const MAX_GRID_DIM: usize = 30;
pub const DEFAULT_CONCEPT_ARC_CORPUS_DIR: &str = "data/eval/concept_arc/corpus";

const DATAFLOW_PRED_LABEL: &str = "grid state";
const REGISTER_BASE_ID: u32 = 800_000;
const REGISTER_STRIDE: u32 = 32;
const NOISE_REGISTER_BASE_ID: u32 = 900_000;

// ---------------------------------------------------------------------------
// Core Grid & ConceptARC Data Structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Grid {
    pub height: usize,
    pub width: usize,
    pub cells: Vec<u8>,
}

impl Grid {
    pub fn filled(height: usize, width: usize, color: u8) -> Option<Self> {
        if height == 0 || width == 0 || height > MAX_GRID_DIM || width > MAX_GRID_DIM {
            return None;
        }
        Some(Self {
            height,
            width,
            cells: vec![color; height * width],
        })
    }

    pub fn from_rows(rows: &[Vec<u8>]) -> Result<Self, String> {
        let height = rows.len();
        if height == 0 || height > MAX_GRID_DIM {
            return Err(format!("invalid grid height {height}"));
        }
        let width = rows[0].len();
        if width == 0 || width > MAX_GRID_DIM {
            return Err(format!("invalid grid width {width}"));
        }
        let mut cells = Vec::with_capacity(height * width);
        for (r, row) in rows.iter().enumerate() {
            if row.len() != width {
                return Err(format!(
                    "non-rectangular grid row {r}: expected {width}, got {}",
                    row.len()
                ));
            }
            for &c in row {
                if c > 9 {
                    return Err(format!("invalid grid color {c} (expected 0..=9)"));
                }
                cells.push(c);
            }
        }
        Ok(Self {
            height,
            width,
            cells,
        })
    }

    pub fn to_rows(&self) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(self.height);
        for r in 0..self.height {
            let start = r * self.width;
            out.push(self.cells[start..start + self.width].to_vec());
        }
        out
    }

    pub fn to_ascii(&self) -> String {
        let mut s = String::with_capacity(self.height * (self.width + 1));
        for r in 0..self.height {
            if r > 0 {
                s.push('\n');
            }
            let start = r * self.width;
            for &v in &self.cells[start..start + self.width] {
                if v == 0 {
                    s.push('.');
                } else {
                    s.push((b'0' + v.min(9)) as char);
                }
            }
        }
        s
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Option<u8> {
        if r < self.height && c < self.width {
            self.cells.get(r * self.width + c).copied()
        } else {
            None
        }
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: u8) {
        if r < self.height && c < self.width {
            if let Some(slot) = self.cells.get_mut(r * self.width + c) {
                *slot = val;
            }
        }
    }

    #[inline]
    pub fn cell_count(&self) -> usize {
        self.height * self.width
    }

    fn color_counts(&self) -> [usize; 10] {
        let mut counts = [0usize; 10];
        for &v in &self.cells {
            if (v as usize) < 10 {
                counts[v as usize] += 1;
            }
        }
        counts
    }

    fn most_frequent_color(&self) -> u8 {
        let counts = self.color_counts();
        let mut best_c = 0u8;
        let mut best_n = 0usize;
        for (c, &n) in counts.iter().enumerate() {
            if n > best_n {
                best_n = n;
                best_c = c as u8;
            }
        }
        best_c
    }

    fn dominant_fg_color(&self, bg: u8) -> Option<u8> {
        let counts = self.color_counts();
        let mut best_c = None;
        let mut best_n = 0usize;
        for (c, &n) in counts.iter().enumerate() {
            if c as u8 == bg || n == 0 {
                continue;
            }
            if n > best_n {
                best_n = n;
                best_c = Some(c as u8);
            }
        }
        best_c
    }

    fn rarest_fg_color(&self, bg: u8) -> Option<u8> {
        let counts = self.color_counts();
        let mut best_c = None;
        let mut best_n = usize::MAX;
        for (c, &n) in counts.iter().enumerate() {
            if c as u8 == bg || n == 0 {
                continue;
            }
            if n < best_n {
                best_n = n;
                best_c = Some(c as u8);
            }
        }
        best_c
    }

    fn fg_bbox(&self, bg: u8) -> Option<(usize, usize, usize, usize)> {
        let mut min_r = usize::MAX;
        let mut max_r = 0usize;
        let mut min_c = usize::MAX;
        let mut max_c = 0usize;
        let mut found = false;
        for r in 0..self.height {
            for c in 0..self.width {
                if self.cells[r * self.width + c] != bg {
                    found = true;
                    min_r = min_r.min(r);
                    max_r = max_r.max(r);
                    min_c = min_c.min(c);
                    max_c = max_c.max(c);
                }
            }
        }
        found.then_some((min_r, max_r, min_c, max_c))
    }

    fn fg_count(&self, bg: u8) -> usize {
        self.cells.iter().filter(|&&v| v != bg).count()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridPair {
    pub input: Grid,
    pub output: Grid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptArcTask {
    pub id: String,
    pub group: String,
    pub task_num: usize,
    pub train: Vec<GridPair>,
    pub test: Vec<GridPair>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ConceptArcSplit {
    #[default]
    Stratified5050,
    CrossGroup12v4,
}

impl ConceptArcSplit {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stratified5050 => "stratified-50-50",
            Self::CrossGroup12v4 => "cross-group-12v4",
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawArcPair {
    input: Vec<Vec<u8>>,
    output: Vec<Vec<u8>>,
}

#[derive(Debug, Deserialize)]
struct RawArcTask {
    train: Vec<RawArcPair>,
    test: Vec<RawArcPair>,
}

fn parse_trailing_num(stem: &str) -> usize {
    let digits: String = stem
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    digits.parse::<usize>().unwrap_or(usize::MAX)
}

pub fn load_concept_arc_corpus(corpus_dir: &Path) -> Result<Vec<ConceptArcTask>, String> {
    if !corpus_dir.is_dir() {
        return Err(format!(
            "ConceptARC corpus directory not found: {} (run `cargo xtask fetch-concept-arc`)",
            corpus_dir.display()
        ));
    }
    let mut tasks = Vec::new();
    let entries = fs::read_dir(corpus_dir)
        .map_err(|e| format!("failed to read {}: {e}", corpus_dir.display()))?;
    for g_ent in entries {
        let g_ent = g_ent.map_err(|e| format!("dir entry error: {e}"))?;
        let g_path = g_ent.path();
        if !g_path.is_dir() {
            continue;
        }
        let group = g_ent.file_name().to_string_lossy().into_owned();
        let files = fs::read_dir(&g_path)
            .map_err(|e| format!("failed to read {}: {e}", g_path.display()))?;
        for f_ent in files {
            let f_ent = f_ent.map_err(|e| format!("file entry error: {e}"))?;
            let f_path = f_ent.path();
            if !f_path.is_file() || f_path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let stem = f_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("task")
                .to_string();
            let task_num = parse_trailing_num(&stem);
            let raw = fs::read_to_string(&f_path)
                .map_err(|e| format!("failed to read {}: {e}", f_path.display()))?;
            let parsed: RawArcTask = serde_json::from_str(&raw)
                .map_err(|e| format!("failed to parse {}: {e}", f_path.display()))?;
            if parsed.train.is_empty() || parsed.test.is_empty() {
                return Err(format!("empty train/test in {}", f_path.display()));
            }
            let mut train = Vec::with_capacity(parsed.train.len());
            for p in &parsed.train {
                train.push(GridPair {
                    input: Grid::from_rows(&p.input)
                        .map_err(|e| format!("{} train input: {e}", f_path.display()))?,
                    output: Grid::from_rows(&p.output)
                        .map_err(|e| format!("{} train output: {e}", f_path.display()))?,
                });
            }
            let mut test = Vec::with_capacity(parsed.test.len());
            for p in &parsed.test {
                test.push(GridPair {
                    input: Grid::from_rows(&p.input)
                        .map_err(|e| format!("{} test input: {e}", f_path.display()))?,
                    output: Grid::from_rows(&p.output)
                        .map_err(|e| format!("{} test output: {e}", f_path.display()))?,
                });
            }
            tasks.push(ConceptArcTask {
                id: stem,
                group: group.clone(),
                task_num,
                train,
                test,
            });
        }
    }
    tasks.sort_by(|a, b| {
        a.group
            .cmp(&b.group)
            .then_with(|| a.task_num.cmp(&b.task_num))
            .then_with(|| a.id.cmp(&b.id))
    });
    Ok(tasks)
}

pub fn split_concept_arc_tasks(
    tasks: &[ConceptArcTask],
    split: ConceptArcSplit,
) -> (Vec<ConceptArcTask>, Vec<ConceptArcTask>) {
    let mut by_group: BTreeMap<String, Vec<ConceptArcTask>> = BTreeMap::new();
    for t in tasks {
        by_group.entry(t.group.clone()).or_default().push(t.clone());
    }
    for v in by_group.values_mut() {
        v.sort_by(|a, b| a.task_num.cmp(&b.task_num).then_with(|| a.id.cmp(&b.id)));
    }
    let mut wake = Vec::new();
    let mut eval = Vec::new();
    match split {
        ConceptArcSplit::Stratified5050 => {
            for v in by_group.into_values() {
                let half = v.len() / 2;
                for (idx, t) in v.into_iter().enumerate() {
                    if idx < half {
                        wake.push(t);
                    } else {
                        eval.push(t);
                    }
                }
            }
        }
        ConceptArcSplit::CrossGroup12v4 => {
            let total_groups = by_group.len();
            let wake_groups = (total_groups * 3) / 4;
            for (g_idx, v) in by_group.into_values().enumerate() {
                if g_idx < wake_groups {
                    wake.extend(v);
                } else {
                    eval.extend(v);
                }
            }
        }
    }
    (wake, eval)
}

// ---------------------------------------------------------------------------
// 32-Primitive Visual Grid DSL
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GridState {
    pub current: Grid,
    pub original: Grid,
    pub bg: u8,
}

impl GridState {
    pub fn from_input(input: &Grid) -> Self {
        Self {
            current: input.clone(),
            original: input.clone(),
            bg: 0,
        }
    }
}

#[derive(Debug, Clone)]
struct GridComponent {
    cells: Vec<(usize, usize)>,
    min_r: usize,
    max_r: usize,
    min_c: usize,
    max_c: usize,
    area: usize,
    has_enclosed_hole: bool,
}

fn component_has_hole(grid: &Grid, cells: &[(usize, usize)]) -> bool {
    let h = grid.height;
    let w = grid.width;
    let mut mask = vec![false; h * w];
    for &(r, c) in cells {
        mask[r * w + c] = true;
    }
    let mut outside = vec![false; h * w];
    let mut q = VecDeque::new();
    for r in 0..h {
        for c in [0usize, w.saturating_sub(1)] {
            let idx = r * w + c;
            if !mask[idx] && !outside[idx] {
                outside[idx] = true;
                q.push_back((r, c));
            }
        }
    }
    for c in 0..w {
        for r in [0usize, h.saturating_sub(1)] {
            let idx = r * w + c;
            if !mask[idx] && !outside[idx] {
                outside[idx] = true;
                q.push_back((r, c));
            }
        }
    }
    while let Some((r, c)) = q.pop_front() {
        for (nr, nc) in neighbors4(r, c, h, w) {
            let idx = nr * w + nc;
            if !mask[idx] && !outside[idx] {
                outside[idx] = true;
                q.push_back((nr, nc));
            }
        }
    }
    for idx in 0..(h * w) {
        if !mask[idx] && !outside[idx] {
            return true;
        }
    }
    false
}

fn neighbors4(r: usize, c: usize, h: usize, w: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(4);
    if r > 0 {
        out.push((r - 1, c));
    }
    if r + 1 < h {
        out.push((r + 1, c));
    }
    if c > 0 {
        out.push((r, c - 1));
    }
    if c + 1 < w {
        out.push((r, c + 1));
    }
    out
}

fn build_component(grid: &Grid, cells: Vec<(usize, usize)>) -> GridComponent {
    let mut min_r = usize::MAX;
    let mut max_r = 0usize;
    let mut min_c = usize::MAX;
    let mut max_c = 0usize;
    for &(r, c) in &cells {
        min_r = min_r.min(r);
        max_r = max_r.max(r);
        min_c = min_c.min(c);
        max_c = max_c.max(c);
    }
    let has_enclosed_hole = component_has_hole(grid, &cells);
    GridComponent {
        area: cells.len(),
        cells,
        min_r,
        max_r,
        min_c,
        max_c,
        has_enclosed_hole,
    }
}

fn bfs_components(grid: &Grid, bg: u8, same_color: bool) -> Vec<GridComponent> {
    let h = grid.height;
    let w = grid.width;
    let mut seen = vec![false; h * w];
    let mut comps = Vec::new();
    let mut q = VecDeque::new();
    for r in 0..h {
        for c in 0..w {
            let idx = r * w + c;
            let color = grid.cells[idx];
            if seen[idx] || color == bg {
                continue;
            }
            seen[idx] = true;
            q.clear();
            q.push_back((r, c));
            let mut cells = Vec::new();
            while let Some((cr, cc)) = q.pop_front() {
                cells.push((cr, cc));
                for (nr, nc) in neighbors4(cr, cc, h, w) {
                    let nidx = nr * w + nc;
                    let ncolor = grid.cells[nidx];
                    if seen[nidx] || ncolor == bg {
                        continue;
                    }
                    if same_color && ncolor != color {
                        continue;
                    }
                    seen[nidx] = true;
                    q.push_back((nr, nc));
                }
            }
            comps.push(build_component(grid, cells));
        }
    }
    comps
}

fn extract_components(grid: &Grid, bg: u8) -> Vec<GridComponent> {
    let comps = bfs_components(grid, bg, false);
    if comps.len() == 1 {
        let mut distinct = 0usize;
        let counts = grid.color_counts();
        for (c, &n) in counts.iter().enumerate() {
            if c as u8 != bg && n > 0 {
                distinct += 1;
            }
        }
        if distinct >= 2 {
            let by_color = bfs_components(grid, bg, true);
            if by_color.len() > 1 {
                return by_color;
            }
        }
    }
    comps
}

fn mask_to_components(grid: &Grid, bg: u8, keep: &[&GridComponent]) -> Grid {
    let mut out = Grid {
        height: grid.height,
        width: grid.width,
        cells: vec![bg; grid.cell_count()],
    };
    for comp in keep {
        for &(r, c) in &comp.cells {
            if let Some(v) = grid.get(r, c) {
                out.set(r, c, v);
            }
        }
    }
    out
}

fn interior_mask_of_component(grid: &Grid, comp: &GridComponent) -> Vec<bool> {
    let h = grid.height;
    let w = grid.width;
    let mut mask = vec![false; h * w];
    for &(r, c) in &comp.cells {
        mask[r * w + c] = true;
    }
    let mut outside = vec![false; h * w];
    let mut q = VecDeque::new();
    for r in 0..h {
        for c in [0usize, w.saturating_sub(1)] {
            let idx = r * w + c;
            if !mask[idx] && !outside[idx] {
                outside[idx] = true;
                q.push_back((r, c));
            }
        }
    }
    for c in 0..w {
        for r in [0usize, h.saturating_sub(1)] {
            let idx = r * w + c;
            if !mask[idx] && !outside[idx] {
                outside[idx] = true;
                q.push_back((r, c));
            }
        }
    }
    while let Some((r, c)) = q.pop_front() {
        for (nr, nc) in neighbors4(r, c, h, w) {
            let idx = nr * w + nc;
            if !mask[idx] && !outside[idx] {
                outside[idx] = true;
                q.push_back((nr, nc));
            }
        }
    }
    (0..(h * w))
        .map(|idx| !mask[idx] && !outside[idx])
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum GridOp {
    // Geometry & Symmetry (6)
    FlipH = 0,
    FlipV = 1,
    Rot90 = 2,
    Transpose = 3,
    CropFg = 4,
    PadToOriginal = 5,
    // Object Segmentation & Selection (10)
    KeepLargestObj = 6,
    KeepSmallestObj = 7,
    DropSmallestObjs = 8,
    KeepMostFrequentColor = 9,
    KeepLeastFrequentColor = 10,
    KeepTopObj = 11,
    KeepBottomObj = 12,
    KeepCenterObj = 13,
    KeepEnclosedObjs = 14,
    KeepHollowObjs = 15,
    // Spatial Physics, Extension & Completion (8)
    GravityDown = 16,
    ExtendH = 17,
    ExtendV = 18,
    FillEnclosed = 19,
    FillBbox = 20,
    OutlineFg = 21,
    InteriorFg = 22,
    CenterObjInGrid = 23,
    // Composition, Color & Counting (8)
    OverlayOriginal = 24,
    OverlayOntoOriginal = 25,
    SubtractOriginal = 26,
    MaskOriginal = 27,
    RecolorToDominant = 28,
    RecolorToRarest = 29,
    DetectBg = 30,
    CountObjsToBar = 31,
}

impl GridOp {
    pub const ALL: [GridOp; 32] = [
        Self::FlipH,
        Self::FlipV,
        Self::Rot90,
        Self::Transpose,
        Self::CropFg,
        Self::PadToOriginal,
        Self::KeepLargestObj,
        Self::KeepSmallestObj,
        Self::DropSmallestObjs,
        Self::KeepMostFrequentColor,
        Self::KeepLeastFrequentColor,
        Self::KeepTopObj,
        Self::KeepBottomObj,
        Self::KeepCenterObj,
        Self::KeepEnclosedObjs,
        Self::KeepHollowObjs,
        Self::GravityDown,
        Self::ExtendH,
        Self::ExtendV,
        Self::FillEnclosed,
        Self::FillBbox,
        Self::OutlineFg,
        Self::InteriorFg,
        Self::CenterObjInGrid,
        Self::OverlayOriginal,
        Self::OverlayOntoOriginal,
        Self::SubtractOriginal,
        Self::MaskOriginal,
        Self::RecolorToDominant,
        Self::RecolorToRarest,
        Self::DetectBg,
        Self::CountObjsToBar,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::FlipH => "flip horizontal",
            Self::FlipV => "flip vertical",
            Self::Rot90 => "rotate clockwise",
            Self::Transpose => "transpose grid",
            Self::CropFg => "crop foreground",
            Self::PadToOriginal => "embed in original frame",
            Self::KeepLargestObj => "keep largest object",
            Self::KeepSmallestObj => "keep smallest object",
            Self::DropSmallestObjs => "remove smallest objects",
            Self::KeepMostFrequentColor => "keep dominant color",
            Self::KeepLeastFrequentColor => "keep rarest color",
            Self::KeepTopObj => "keep topmost object",
            Self::KeepBottomObj => "keep bottommost object",
            Self::KeepCenterObj => "keep central object",
            Self::KeepEnclosedObjs => "keep enclosed objects",
            Self::KeepHollowObjs => "keep hollow objects",
            Self::GravityDown => "gravity down",
            Self::ExtendH => "extend horizontal",
            Self::ExtendV => "extend vertical",
            Self::FillEnclosed => "fill enclosed holes",
            Self::FillBbox => "fill bounding box",
            Self::OutlineFg => "extract outline",
            Self::InteriorFg => "extract interior",
            Self::CenterObjInGrid => "center foreground",
            Self::OverlayOriginal => "overlay original",
            Self::OverlayOntoOriginal => "overlay onto original",
            Self::SubtractOriginal => "subtract original",
            Self::MaskOriginal => "mask original",
            Self::RecolorToDominant => "recolor to dominant",
            Self::RecolorToRarest => "recolor to rarest",
            Self::DetectBg => "detect background color",
            Self::CountObjsToBar => "count objects row",
        }
    }

    pub fn apply(self, st: &GridState) -> Option<GridState> {
        let cur = &st.current;
        let orig = &st.original;
        let bg = st.bg;
        let h = cur.height;
        let w = cur.width;

        let next_grid = match self {
            Self::FlipH => {
                let mut out = cur.clone();
                for r in 0..h {
                    for c in 0..w {
                        if let Some(v) = cur.get(r, w - 1 - c) {
                            out.set(r, c, v);
                        }
                    }
                }
                out
            }
            Self::FlipV => {
                let mut out = cur.clone();
                for r in 0..h {
                    for c in 0..w {
                        if let Some(v) = cur.get(h - 1 - r, c) {
                            out.set(r, c, v);
                        }
                    }
                }
                out
            }
            Self::Rot90 => {
                let mut out = Grid::filled(w, h, bg)?;
                for r in 0..h {
                    for c in 0..w {
                        if let Some(v) = cur.get(r, c) {
                            out.set(c, h - 1 - r, v);
                        }
                    }
                }
                out
            }
            Self::Transpose => {
                let mut out = Grid::filled(w, h, bg)?;
                for r in 0..h {
                    for c in 0..w {
                        if let Some(v) = cur.get(r, c) {
                            out.set(c, r, v);
                        }
                    }
                }
                out
            }
            Self::CropFg => {
                let (min_r, max_r, min_c, max_c) = cur.fg_bbox(bg)?;
                let nh = max_r - min_r + 1;
                let nw = max_c - min_c + 1;
                let mut out = Grid::filled(nh, nw, bg)?;
                for r in 0..nh {
                    for c in 0..nw {
                        if let Some(v) = cur.get(min_r + r, min_c + c) {
                            out.set(r, c, v);
                        }
                    }
                }
                out
            }
            Self::PadToOriginal => {
                if h > orig.height
                    || w > orig.width
                    || (h == orig.height && w == orig.width)
                {
                    return None;
                }
                let mut out = Grid::filled(orig.height, orig.width, bg)?;
                let off_r = (orig.height - h) / 2;
                let off_c = (orig.width - w) / 2;
                for r in 0..h {
                    for c in 0..w {
                        if let Some(v) = cur.get(r, c) {
                            out.set(off_r + r, off_c + c, v);
                        }
                    }
                }
                out
            }
            Self::KeepLargestObj => {
                let comps = extract_components(cur, bg);
                let best = comps.iter().max_by_key(|c| c.area)?;
                mask_to_components(cur, bg, &[best])
            }
            Self::KeepSmallestObj => {
                let comps = extract_components(cur, bg);
                let best = comps.iter().min_by_key(|c| c.area)?;
                mask_to_components(cur, bg, &[best])
            }
            Self::DropSmallestObjs => {
                let comps = extract_components(cur, bg);
                if comps.len() < 2 {
                    return None;
                }
                let min_area = comps.iter().map(|c| c.area).min()?;
                let keep: Vec<&GridComponent> =
                    comps.iter().filter(|c| c.area > min_area).collect();
                if keep.is_empty() {
                    return None;
                }
                mask_to_components(cur, bg, &keep)
            }
            Self::KeepMostFrequentColor => {
                let target = cur.dominant_fg_color(bg)?;
                let mut out = Grid::filled(h, w, bg)?;
                for i in 0..cur.cell_count() {
                    if cur.cells[i] == target {
                        out.cells[i] = target;
                    }
                }
                out
            }
            Self::KeepLeastFrequentColor => {
                let target = cur.rarest_fg_color(bg)?;
                let mut out = Grid::filled(h, w, bg)?;
                for i in 0..cur.cell_count() {
                    if cur.cells[i] == target {
                        out.cells[i] = target;
                    }
                }
                out
            }
            Self::KeepTopObj => {
                let comps = extract_components(cur, bg);
                let best = comps.iter().min_by_key(|c| (c.min_r, c.min_c))?;
                mask_to_components(cur, bg, &[best])
            }
            Self::KeepBottomObj => {
                let comps = extract_components(cur, bg);
                let best = comps.iter().max_by_key(|c| (c.max_r, c.max_c))?;
                mask_to_components(cur, bg, &[best])
            }
            Self::KeepCenterObj => {
                let comps = extract_components(cur, bg);
                let center_r = (h.saturating_sub(1)) as f32 * 0.5;
                let center_c = (w.saturating_sub(1)) as f32 * 0.5;
                let best = comps.iter().min_by(|a, b| {
                    let ar = (a.min_r + a.max_r) as f32 * 0.5 - center_r;
                    let ac = (a.min_c + a.max_c) as f32 * 0.5 - center_c;
                    let br = (b.min_r + b.max_r) as f32 * 0.5 - center_r;
                    let bc = (b.min_c + b.max_c) as f32 * 0.5 - center_c;
                    (ar * ar + ac * ac)
                        .partial_cmp(&(br * br + bc * bc))
                        .unwrap_or(Ordering::Equal)
                })?;
                mask_to_components(cur, bg, &[best])
            }
            Self::KeepEnclosedObjs => {
                let comps = extract_components(cur, bg);
                if comps.len() < 2 {
                    return None;
                }
                let interiors: Vec<Vec<bool>> = comps
                    .iter()
                    .map(|c| interior_mask_of_component(cur, c))
                    .collect();
                let mut keep = Vec::new();
                for (i, comp) in comps.iter().enumerate() {
                    let enclosed = interiors.iter().enumerate().any(|(j, mask)| {
                        if i == j {
                            return false;
                        }
                        comp.cells.iter().all(|&(r, c)| mask[r * w + c])
                    });
                    if enclosed {
                        keep.push(comp);
                    }
                }
                if keep.is_empty() {
                    return None;
                }
                mask_to_components(cur, bg, &keep)
            }
            Self::KeepHollowObjs => {
                let comps = extract_components(cur, bg);
                let keep: Vec<&GridComponent> =
                    comps.iter().filter(|c| c.has_enclosed_hole).collect();
                if keep.is_empty() {
                    return None;
                }
                mask_to_components(cur, bg, &keep)
            }
            Self::GravityDown => {
                let mut out = Grid::filled(h, w, bg)?;
                for c in 0..w {
                    let mut write_r = h;
                    for r in (0..h).rev() {
                        if let Some(v) = cur.get(r, c) {
                            if v != bg && write_r > 0 {
                                write_r -= 1;
                                out.set(write_r, c, v);
                            }
                        }
                    }
                }
                out
            }
            Self::ExtendH => {
                let mut out = cur.clone();
                for r in 0..h {
                    let mut fg_cols = Vec::new();
                    for c in 0..w {
                        if let Some(v) = cur.get(r, c) {
                            if v != bg {
                                fg_cols.push((c, v));
                            }
                        }
                    }
                    if fg_cols.is_empty() {
                        continue;
                    }
                    let first_c = fg_cols[0].0;
                    let last_c = fg_cols[fg_cols.len() - 1].0;
                    let fill_color = fg_cols[0].1;
                    let contiguous = last_c - first_c + 1 == fg_cols.len();
                    if contiguous {
                        for c in 0..w {
                            if out.get(r, c) == Some(bg) {
                                out.set(r, c, fill_color);
                            }
                        }
                    } else {
                        for c in first_c..=last_c {
                            if out.get(r, c) == Some(bg) {
                                out.set(r, c, fill_color);
                            }
                        }
                    }
                }
                out
            }
            Self::ExtendV => {
                let mut out = cur.clone();
                for c in 0..w {
                    let mut fg_rows = Vec::new();
                    for r in 0..h {
                        if let Some(v) = cur.get(r, c) {
                            if v != bg {
                                fg_rows.push((r, v));
                            }
                        }
                    }
                    if fg_rows.is_empty() {
                        continue;
                    }
                    let first_r = fg_rows[0].0;
                    let last_r = fg_rows[fg_rows.len() - 1].0;
                    let fill_color = fg_rows[0].1;
                    let contiguous = last_r - first_r + 1 == fg_rows.len();
                    if contiguous {
                        for r in 0..h {
                            if out.get(r, c) == Some(bg) {
                                out.set(r, c, fill_color);
                            }
                        }
                    } else {
                        for r in first_r..=last_r {
                            if out.get(r, c) == Some(bg) {
                                out.set(r, c, fill_color);
                            }
                        }
                    }
                }
                out
            }
            Self::FillEnclosed => {
                let mut outside = vec![false; h * w];
                let mut q = VecDeque::new();
                for r in 0..h {
                    for c in [0usize, w.saturating_sub(1)] {
                        let idx = r * w + c;
                        if cur.cells[idx] == bg && !outside[idx] {
                            outside[idx] = true;
                            q.push_back((r, c));
                        }
                    }
                }
                for c in 0..w {
                    for r in [0usize, h.saturating_sub(1)] {
                        let idx = r * w + c;
                        if cur.cells[idx] == bg && !outside[idx] {
                            outside[idx] = true;
                            q.push_back((r, c));
                        }
                    }
                }
                while let Some((r, c)) = q.pop_front() {
                    for (nr, nc) in neighbors4(r, c, h, w) {
                        let idx = nr * w + nc;
                        if cur.cells[idx] == bg && !outside[idx] {
                            outside[idx] = true;
                            q.push_back((nr, nc));
                        }
                    }
                }
                let fallback_color = cur.dominant_fg_color(bg)?;
                let mut out = cur.clone();
                let mut visited = vec![false; h * w];
                for r in 0..h {
                    for c in 0..w {
                        let idx = r * w + c;
                        if cur.cells[idx] != bg || outside[idx] || visited[idx] {
                            continue;
                        }
                        visited[idx] = true;
                        let mut hole = Vec::new();
                        let mut border_counts = [0usize; 10];
                        let mut hq = VecDeque::new();
                        hq.push_back((r, c));
                        while let Some((hr, hc)) = hq.pop_front() {
                            hole.push((hr, hc));
                            for (nr, nc) in neighbors4(hr, hc, h, w) {
                                let nidx = nr * w + nc;
                                let nv = cur.cells[nidx];
                                if nv != bg {
                                    if (nv as usize) < 10 {
                                        border_counts[nv as usize] += 1;
                                    }
                                } else if !outside[nidx] && !visited[nidx] {
                                    visited[nidx] = true;
                                    hq.push_back((nr, nc));
                                }
                            }
                        }
                        let mut fill = fallback_color;
                        let mut best_n = 0usize;
                        for (col, &n) in border_counts.iter().enumerate() {
                            if n > best_n {
                                best_n = n;
                                fill = col as u8;
                            }
                        }
                        for (hr, hc) in hole {
                            out.set(hr, hc, fill);
                        }
                    }
                }
                out
            }
            Self::FillBbox => {
                let (min_r, max_r, min_c, max_c) = cur.fg_bbox(bg)?;
                let fill = cur.dominant_fg_color(bg)?;
                let mut out = cur.clone();
                for r in min_r..=max_r {
                    for c in min_c..=max_c {
                        out.set(r, c, fill);
                    }
                }
                out
            }
            Self::OutlineFg => {
                let mut out = Grid::filled(h, w, bg)?;
                for r in 0..h {
                    for c in 0..w {
                        let Some(v) = cur.get(r, c) else {
                            continue;
                        };
                        if v == bg {
                            continue;
                        }
                        let is_border = r == 0
                            || c == 0
                            || r + 1 == h
                            || c + 1 == w
                            || cur.get(r - 1, c) == Some(bg)
                            || cur.get(r + 1, c) == Some(bg)
                            || cur.get(r, c - 1) == Some(bg)
                            || cur.get(r, c + 1) == Some(bg);
                        if is_border {
                            out.set(r, c, v);
                        }
                    }
                }
                out
            }
            Self::InteriorFg => {
                let mut out = Grid::filled(h, w, bg)?;
                for r in 1..h.saturating_sub(1) {
                    for c in 1..w.saturating_sub(1) {
                        let Some(v) = cur.get(r, c) else {
                            continue;
                        };
                        if v == bg {
                            continue;
                        }
                        let all_fg = cur.get(r - 1, c) != Some(bg)
                            && cur.get(r + 1, c) != Some(bg)
                            && cur.get(r, c - 1) != Some(bg)
                            && cur.get(r, c + 1) != Some(bg);
                        if all_fg {
                            out.set(r, c, v);
                        }
                    }
                }
                out
            }
            Self::CenterObjInGrid => {
                let (min_r, max_r, min_c, max_c) = cur.fg_bbox(bg)?;
                let bh = max_r - min_r + 1;
                let bw = max_c - min_c + 1;
                let off_r = (h - bh) / 2;
                let off_c = (w - bw) / 2;
                let mut out = Grid::filled(h, w, bg)?;
                for r in 0..bh {
                    for c in 0..bw {
                        if let Some(v) = cur.get(min_r + r, min_c + c) {
                            if v != bg {
                                out.set(off_r + r, off_c + c, v);
                            }
                        }
                    }
                }
                out
            }
            Self::OverlayOriginal => {
                if h != orig.height || w != orig.width {
                    return None;
                }
                let mut out = cur.clone();
                for i in 0..cur.cell_count() {
                    if orig.cells[i] != bg {
                        out.cells[i] = orig.cells[i];
                    }
                }
                out
            }
            Self::OverlayOntoOriginal => {
                if h != orig.height || w != orig.width {
                    return None;
                }
                let mut out = orig.clone();
                for i in 0..cur.cell_count() {
                    if cur.cells[i] != bg {
                        out.cells[i] = cur.cells[i];
                    }
                }
                out
            }
            Self::SubtractOriginal => {
                if h != orig.height || w != orig.width {
                    return None;
                }
                let mut out = Grid::filled(h, w, bg)?;
                for i in 0..cur.cell_count() {
                    if cur.cells[i] != orig.cells[i] {
                        out.cells[i] = cur.cells[i];
                    }
                }
                out
            }
            Self::MaskOriginal => {
                if h != orig.height || w != orig.width {
                    return None;
                }
                let mut out = Grid::filled(h, w, bg)?;
                for i in 0..cur.cell_count() {
                    if cur.cells[i] != bg {
                        out.cells[i] = orig.cells[i];
                    }
                }
                out
            }
            Self::RecolorToDominant => {
                let target = orig.dominant_fg_color(bg)?;
                let mut out = cur.clone();
                for cell in out.cells.iter_mut() {
                    if *cell != bg {
                        *cell = target;
                    }
                }
                out
            }
            Self::RecolorToRarest => {
                let target = orig.rarest_fg_color(bg)?;
                let mut out = cur.clone();
                for cell in out.cells.iter_mut() {
                    if *cell != bg {
                        *cell = target;
                    }
                }
                out
            }
            Self::DetectBg => {
                let detected = orig.most_frequent_color();
                if detected == bg {
                    return None;
                }
                return Some(GridState {
                    current: cur.clone(),
                    original: orig.clone(),
                    bg: detected,
                });
            }
            Self::CountObjsToBar => {
                let comps = extract_components(cur, bg);
                let n = comps.len();
                if n == 0 || n > MAX_GRID_DIM {
                    return None;
                }
                let color = cur.dominant_fg_color(bg)?;
                Grid::filled(1, n, color)?
            }
        };

        Some(GridState {
            current: next_grid,
            original: orig.clone(),
            bg,
        })
    }
}

// ---------------------------------------------------------------------------
// ConceptId Mapping & M125 Dataflow-Chain Trace Encoding
// ---------------------------------------------------------------------------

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
pub struct GridPrimitiveRegistry {
    pub op_to_cid: [ConceptId; 32],
    pub cid_to_op: HashMap<ConceptId, GridOp>,
    pub p_grid: ConceptId,
}

impl GridPrimitiveRegistry {
    pub fn seed_into(mem: &mut AssociativeMemory, lang: &LanguageTag) -> Self {
        let dim = mem.dim();
        let mut op_to_cid = [ConceptId(0); 32];
        let mut cid_to_op = HashMap::with_capacity(32);
        for (idx, &op) in GridOp::ALL.iter().enumerate() {
            let cid = mem
                .insert_concept(
                    SemanticCategory::Action,
                    PartOfSpeech::Verb,
                    None,
                    deterministic_unit_vec(10_000 + idx as u64, dim),
                    None,
                    1,
                )
                .unwrap_or(ConceptId(1000 + idx as u32));
            mem.bind_lexeme_hebbian(op.label(), lang.clone(), cid, 0.95);
            op_to_cid[idx] = cid;
            cid_to_op.insert(cid, op);
        }
        let p_grid = mem
            .insert_concept(
                SemanticCategory::Abstract,
                PartOfSpeech::Noun,
                None,
                deterministic_unit_vec(20_000, dim),
                None,
                1,
            )
            .unwrap_or(ConceptId(2000));
        mem.bind_lexeme_hebbian(DATAFLOW_PRED_LABEL, lang.clone(), p_grid, 0.95);
        Self {
            op_to_cid,
            cid_to_op,
            p_grid,
        }
    }

    pub fn from_existing(mem: &AssociativeMemory, lang: &LanguageTag) -> Option<Self> {
        let mut op_to_cid = [ConceptId(0); 32];
        let mut cid_to_op = HashMap::with_capacity(32);
        for (idx, &op) in GridOp::ALL.iter().enumerate() {
            let cid = mem
                .lookup_lexeme(lang, op.label())?
                .iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))?
                .0;
            let canon = mem.canonical_id(cid);
            op_to_cid[idx] = canon;
            cid_to_op.insert(canon, op);
        }
        let p_cid = mem
            .lookup_lexeme(lang, DATAFLOW_PRED_LABEL)?
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))?
            .0;
        let p_grid = mem.canonical_id(p_cid);
        Some(Self {
            op_to_cid,
            cid_to_op,
            p_grid,
        })
    }

    pub fn concept_for_op(&self, op: GridOp) -> ConceptId {
        self.op_to_cid[op as usize]
    }
}

pub fn encode_dataflow_trace(
    p_grid: ConceptId,
    reg_base: u32,
    task_idx: usize,
    steps: &[ConceptId],
) -> Vec<GroundedActionStep> {
    let base = reg_base.saturating_add((task_idx as u32).saturating_mul(REGISTER_STRIDE));
    steps
        .iter()
        .enumerate()
        .map(|(i, &cid)| {
            let g_in = ConceptId(base + i as u32);
            let g_out = ConceptId(base + i as u32 + 1);
            GroundedActionStep {
                action_kind: cid,
                args: vec![g_in, g_out],
                pre: vec![GroundedAtom {
                    predicate: p_grid,
                    args: vec![g_in],
                }],
                add: vec![GroundedAtom {
                    predicate: p_grid,
                    args: vec![g_out],
                }],
                del: vec![GroundedAtom {
                    predicate: p_grid,
                    args: vec![g_in],
                }],
            }
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct MacroAction {
    pub skill_id: u64,
    pub concept_id: ConceptId,
    pub abstraction_level: u8,
    pub mdl_gain: f32,
    pub ops: Vec<GridOp>,
}

fn resolve_concept_to_ops_inner(
    cid: ConceptId,
    reg: &GridPrimitiveRegistry,
    lib: &ProceduralSkillLibrary,
    active: &mut HashSet<ConceptId>,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<GridOp>,
) -> bool {
    if let Some(&op) = reg.cid_to_op.get(&cid) {
        out.push(op);
        return true;
    }
    if depth >= max_depth || !active.insert(cid) {
        return false;
    }
    let Some(skill) = lib.skill_by_concept_id(cid) else {
        active.remove(&cid);
        return false;
    };
    for st in &skill.steps {
        if !resolve_concept_to_ops_inner(
            st.action_kind,
            reg,
            lib,
            active,
            depth + 1,
            max_depth,
            out,
        ) {
            active.remove(&cid);
            return false;
        }
    }
    active.remove(&cid);
    !out.is_empty()
}

pub fn resolve_concept_to_ops(
    cid: ConceptId,
    reg: &GridPrimitiveRegistry,
    lib: &ProceduralSkillLibrary,
    max_depth: usize,
) -> Option<Vec<GridOp>> {
    let mut active = HashSet::new();
    let mut out = Vec::new();
    if resolve_concept_to_ops_inner(cid, reg, lib, &mut active, 0, max_depth, &mut out) {
        Some(out)
    } else {
        None
    }
}

pub fn compile_macro_actions(
    reg: &GridPrimitiveRegistry,
    lib: &ProceduralSkillLibrary,
) -> Vec<MacroAction> {
    let mut macros = Vec::new();
    for sk in &lib.skills {
        let Some(cid) = sk.concept_id else {
            continue;
        };
        let Some(ops) = resolve_concept_to_ops(cid, reg, lib, 8) else {
            continue;
        };
        if ops.len() >= 2 && ops.len() <= 12 {
            macros.push(MacroAction {
                skill_id: sk.id,
                concept_id: cid,
                abstraction_level: sk.abstraction_level.max(1),
                mdl_gain: sk.mdl_gain,
                ops,
            });
        }
    }
    macros.sort_by(|a, b| {
        b.abstraction_level
            .cmp(&a.abstraction_level)
            .then_with(|| {
                b.mdl_gain
                    .partial_cmp(&a.mdl_gain)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.skill_id.cmp(&b.skill_id))
    });
    macros
}

// ---------------------------------------------------------------------------
// Execution-Guided Best-First Grid Program Synthesis
// ---------------------------------------------------------------------------

fn grid_pair_heuristic(pred: &Grid, target: &Grid, bg: u8) -> f32 {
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
        let mismatch_rate = mismatch as f32 / total;
        let fg_iou = if union == 0 {
            1.0
        } else {
            inter as f32 / union as f32
        };
        0.75 * mismatch_rate + 0.25 * (1.0 - fg_iou)
    } else {
        let dh = (pred.height as f32 - target.height as f32).abs()
            / (pred.height.max(target.height).max(1) as f32);
        let dw = (pred.width as f32 - target.width as f32).abs()
            / (pred.width.max(target.width).max(1) as f32);
        let shape_err = 0.5 * (dh + dw);

        let p_fg = pred.fg_count(bg) as f32;
        let t_fg = target.fg_count(bg) as f32;
        let fg_err = (p_fg - t_fg).abs() / p_fg.max(t_fg).max(1.0);

        let pc = pred.color_counts();
        let tc = target.color_counts();
        let mut inter = 0usize;
        let mut union = 0usize;
        for c in 0..10 {
            let in_p = pc[c] > 0;
            let in_t = tc[c] > 0;
            if in_p && in_t {
                inter += 1;
            }
            if in_p || in_t {
                union += 1;
            }
        }
        let palette_j = if union == 0 {
            1.0
        } else {
            inter as f32 / union as f32
        };
        (0.50 * shape_err + 0.25 * fg_err + 0.25 * (1.0 - palette_j)).max(0.35)
    }
}

fn train_pairs_heuristic(states: &[GridState], train_pairs: &[GridPair]) -> f32 {
    if train_pairs.is_empty() {
        return 1.0;
    }
    let mut sum = 0.0f32;
    for (st, pair) in states.iter().zip(train_pairs.iter()) {
        sum += grid_pair_heuristic(&st.current, &pair.output, st.bg);
    }
    sum / (train_pairs.len() as f32)
}

fn states_are_exact(states: &[GridState], train_pairs: &[GridPair]) -> bool {
    states
        .iter()
        .zip(train_pairs.iter())
        .all(|(st, pair)| st.current == pair.output)
}

fn hash_states(states: &[GridState]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for st in states {
        st.bg.hash(&mut h);
        st.current.height.hash(&mut h);
        st.current.width.hash(&mut h);
        st.current.cells.hash(&mut h);
    }
    h.finish()
}

fn apply_ops_all(states: &[GridState], ops: &[GridOp]) -> Option<Vec<GridState>> {
    let mut next_states = Vec::with_capacity(states.len());
    for st in states {
        let mut cur = st.clone();
        for &op in ops {
            cur = op.apply(&cur)?;
        }
        next_states.push(cur);
    }
    Some(next_states)
}

#[derive(Debug, Clone)]
pub struct SynthesizedProgram {
    pub concept_steps: Vec<ConceptId>,
    pub unfolded_ops: Vec<GridOp>,
    pub train_exact: bool,
    pub train_heuristic: f32,
    pub skill_invocations: usize,
}

#[derive(Debug, Clone)]
pub struct SynthesisResult {
    pub attempts: Vec<SynthesizedProgram>,
    pub nodes_expanded: usize,
    pub candidate_evals: usize,
}

struct HeapItem {
    f_bits: u32,
    depth: usize,
    seq_key: Vec<u32>,
    states: Vec<GridState>,
    concept_steps: Vec<ConceptId>,
    unfolded_ops: Vec<GridOp>,
    skill_invocations: usize,
    h_val: f32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.f_bits == other.f_bits && self.depth == other.depth && self.seq_key == other.seq_key
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap via BinaryHeap.
        let self_f = f32::from_bits(self.f_bits);
        let other_f = f32::from_bits(other.f_bits);
        other_f
            .partial_cmp(&self_f)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.seq_key.cmp(&self.seq_key))
    }
}

/// Type-level eval hygiene: accepts ONLY `train_pairs`, NEVER `test_pairs`.
pub fn synthesize_grid_program(
    train_pairs: &[GridPair],
    reg: &GridPrimitiveRegistry,
    macros: &[MacroAction],
    max_nodes: usize,
    max_depth: usize,
) -> SynthesisResult {
    let init_states: Vec<GridState> = train_pairs
        .iter()
        .map(|p| GridState::from_input(&p.input))
        .collect();
    let h0 = train_pairs_heuristic(&init_states, train_pairs);
    let mut exact_attempts: Vec<SynthesizedProgram> = Vec::new();
    let mut exact_unfolded_seen: HashSet<Vec<GridOp>> = HashSet::new();
    let mut fallback_best: Vec<SynthesizedProgram> = Vec::new();

    if states_are_exact(&init_states, train_pairs) {
        exact_unfolded_seen.insert(Vec::new());
        exact_attempts.push(SynthesizedProgram {
            concept_steps: Vec::new(),
            unfolded_ops: Vec::new(),
            train_exact: true,
            train_heuristic: 0.0,
            skill_invocations: 0,
        });
    }

    let mut visited: HashSet<u64> = HashSet::new();
    visited.insert(hash_states(&init_states));

    let mut heap = BinaryHeap::new();
    heap.push(HeapItem {
        f_bits: h0.to_bits(),
        depth: 0,
        seq_key: Vec::new(),
        states: init_states,
        concept_steps: Vec::new(),
        unfolded_ops: Vec::new(),
        skill_invocations: 0,
        h_val: h0,
    });

    let mut nodes_expanded = 0usize;
    let mut candidate_evals = 0usize;

    let record_fallback = |fallbacks: &mut Vec<SynthesizedProgram>, prog: SynthesizedProgram| {
        if fallbacks.iter().any(|p| p.unfolded_ops == prog.unfolded_ops) {
            return;
        }
        fallbacks.push(prog);
        fallbacks.sort_by(|a, b| {
            a.train_heuristic
                .partial_cmp(&b.train_heuristic)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.unfolded_ops.len().cmp(&b.unfolded_ops.len()))
        });
        if fallbacks.len() > 2 {
            fallbacks.truncate(2);
        }
    };

    while let Some(node) = heap.pop() {
        if exact_attempts.len() >= 2 || nodes_expanded >= max_nodes {
            break;
        }
        if node.depth >= max_depth {
            continue;
        }
        nodes_expanded += 1;

        // Expand learned macros first (preferring higher abstraction level / ΔMDL).
        for m in macros {
            candidate_evals += 1;
            let Some(next_states) = apply_ops_all(&node.states, &m.ops) else {
                continue;
            };
            let is_exact = states_are_exact(&next_states, train_pairs);
            let mut csteps = node.concept_steps.clone();
            csteps.push(m.concept_id);
            let mut uops = node.unfolded_ops.clone();
            uops.extend_from_slice(&m.ops);
            let inv = node.skill_invocations + 1;
            if is_exact {
                if exact_unfolded_seen.insert(uops.clone()) {
                    exact_attempts.push(SynthesizedProgram {
                        concept_steps: csteps,
                        unfolded_ops: uops,
                        train_exact: true,
                        train_heuristic: 0.0,
                        skill_invocations: inv,
                    });
                    if exact_attempts.len() >= 2 {
                        break;
                    }
                }
                continue;
            }
            let h_key = hash_states(&next_states);
            if !visited.insert(h_key) {
                continue;
            }
            let h_val = train_pairs_heuristic(&next_states, train_pairs);
            if node.depth < max_depth && h_val < node.h_val + 0.35 {
                record_fallback(
                    &mut fallback_best,
                    SynthesizedProgram {
                        concept_steps: csteps.clone(),
                        unfolded_ops: uops.clone(),
                        train_exact: false,
                        train_heuristic: h_val,
                        skill_invocations: inv,
                    },
                );
                let mut sk = node.seq_key.clone();
                sk.push(m.concept_id.0);
                let f = ((node.depth + 1) as f32) * 0.12 + h_val;
                heap.push(HeapItem {
                    f_bits: f.to_bits(),
                    depth: node.depth + 1,
                    seq_key: sk,
                    states: next_states,
                    concept_steps: csteps,
                    unfolded_ops: uops,
                    skill_invocations: inv,
                    h_val,
                });
            }
        }
        if exact_attempts.len() >= 2 {
            break;
        }

        // Expand atomic 32 primitives.
        for &op in &GridOp::ALL {
            candidate_evals += 1;
            let Some(next_states) = apply_ops_all(&node.states, &[op]) else {
                continue;
            };
            let cid = reg.concept_for_op(op);
            let is_exact = states_are_exact(&next_states, train_pairs);
            let mut csteps = node.concept_steps.clone();
            csteps.push(cid);
            let mut uops = node.unfolded_ops.clone();
            uops.push(op);
            if is_exact {
                if exact_unfolded_seen.insert(uops.clone()) {
                    exact_attempts.push(SynthesizedProgram {
                        concept_steps: csteps,
                        unfolded_ops: uops,
                        train_exact: true,
                        train_heuristic: 0.0,
                        skill_invocations: node.skill_invocations,
                    });
                    if exact_attempts.len() >= 2 {
                        break;
                    }
                }
                continue;
            }
            let h_key = hash_states(&next_states);
            if !visited.insert(h_key) {
                continue;
            }
            let h_val = train_pairs_heuristic(&next_states, train_pairs);
            record_fallback(
                &mut fallback_best,
                SynthesizedProgram {
                    concept_steps: csteps.clone(),
                    unfolded_ops: uops.clone(),
                    train_exact: false,
                    train_heuristic: h_val,
                    skill_invocations: node.skill_invocations,
                },
            );
            if node.depth + 1 < max_depth {
                let mut sk = node.seq_key.clone();
                sk.push(cid.0);
                let f = ((node.depth + 1) as f32) * 0.12 + h_val;
                heap.push(HeapItem {
                    f_bits: f.to_bits(),
                    depth: node.depth + 1,
                    seq_key: sk,
                    states: next_states,
                    concept_steps: csteps,
                    unfolded_ops: uops,
                    skill_invocations: node.skill_invocations,
                    h_val,
                });
            }
        }
    }

    let mut attempts = exact_attempts;
    for fb in fallback_best {
        if attempts.len() >= 2 {
            break;
        }
        if !attempts.iter().any(|p| p.unfolded_ops == fb.unfolded_ops) {
            attempts.push(fb);
        }
    }
    SynthesisResult {
        attempts,
        nodes_expanded,
        candidate_evals,
    }
}

fn eval_program_on_grid(input: &Grid, ops: &[GridOp]) -> Option<Grid> {
    let mut st = GridState::from_input(input);
    for &op in ops {
        st = op.apply(&st)?;
    }
    Some(st.current)
}

fn build_program_thought_ir(
    mem: &AssociativeMemory,
    concept_steps: &[ConceptId],
    train_exact: bool,
    lang: &LanguageTag,
    listener_id: Option<ConceptId>,
    epoch: u64,
) -> ThoughtIR {
    let resolver = MemoryTomUnfoldResolver::new(mem);
    let mut nodes = Vec::new();
    let speech_act = if !train_exact {
        nodes.push(ThoughtNode::EpistemicState {
            known: false,
            uncertainty: 0.85,
            gap: Some("no exact program found on train demos".to_string()),
        });
        ThoughtSpeechAct::Abstain
    } else {
        let unfolded_steps: Vec<ThoughtNode> = concept_steps
            .iter()
            .map(|&cid| {
                unfold_concept_for_listener(
                    mem.canonical_id(cid),
                    lang,
                    listener_id,
                    &resolver,
                    DEFAULT_UNFOLD_MAX_DEPTH,
                )
            })
            .collect();
        nodes.push(ThoughtNode::Sequence(unfolded_steps));
        ThoughtSpeechAct::DescribePlan
    };
    let raw = ThoughtIR {
        schema_version: THOUGHT_IR_SCHEMA_VERSION,
        speech_act,
        target_lang: lang.clone(),
        listener_id,
        nodes,
        verbatim_spans: Vec::new(),
        affect_tone_hint: AffectToneHint::default(),
        expected_polarity: None,
        epoch,
    };
    unfold_for_listener(&raw, &resolver, DEFAULT_UNFOLD_MAX_DEPTH)
}

// ---------------------------------------------------------------------------
// Benchmark Reports & Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ConceptArcBenchConfig {
    pub corpus_dir: PathBuf,
    pub split: ConceptArcSplit,
    pub wake_max_nodes: usize,
    pub eval_max_nodes: usize,
    pub max_depth: usize,
    pub seed: u64,
    pub show_samples: bool,
}

impl Default for ConceptArcBenchConfig {
    fn default() -> Self {
        Self {
            corpus_dir: PathBuf::from(DEFAULT_CONCEPT_ARC_CORPUS_DIR),
            split: ConceptArcSplit::Stratified5050,
            wake_max_nodes: 500,
            eval_max_nodes: 250,
            max_depth: 4,
            seed: 127,
            show_samples: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptArcGroupStats {
    pub group: String,
    pub eval_tasks: usize,
    pub eval_test_grids: usize,
    pub flat_train_exact: usize,
    pub flat_test_solve_at_1: usize,
    pub flat_test_solve_at_2: usize,
    pub ws_train_exact: usize,
    pub ws_test_solve_at_1: usize,
    pub ws_test_solve_at_2: usize,
    pub ws_mean_nodes: f32,
    pub flat_mean_nodes: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptArcArmMetrics {
    pub name: String,
    pub eval_tasks: usize,
    pub eval_test_grids: usize,
    pub train_exact_count: usize,
    pub train_exact_rate: f32,
    pub task_solve_at_1: usize,
    pub task_solve_at_1_rate: f32,
    pub task_solve_at_2: usize,
    pub task_solve_at_2_rate: f32,
    pub test_grid_solve_at_1: usize,
    pub test_grid_solve_at_1_rate: f32,
    pub test_grid_solve_at_2: usize,
    pub test_grid_solve_at_2_rate: f32,
    pub mean_nodes_expanded: f32,
    pub mean_candidate_evals: f32,
    pub mean_skill_invocations: f32,
    pub mean_program_depth: f32,
    pub skills_count: usize,
    pub max_abstraction_level: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InventedConceptSummary {
    pub skill_id: u64,
    pub concept_id: Option<u32>,
    pub abstraction_level: u8,
    pub mdl_gain: f32,
    pub unfolded_ops: Vec<String>,
    pub thought_ir_sexpr: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptArcContaminationAudit {
    pub wake_tasks: usize,
    pub eval_tasks: usize,
    pub eval_test_grids: usize,
    pub overlap_count: usize,
    pub clean: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptArcNoiseProbe {
    pub traces_tested: usize,
    pub junk_concepts_minted: usize,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptArcThoughtIrAudit {
    pub total_audited: usize,
    pub raw_id_leaks: usize,
    pub organic_concept_used: bool,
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
pub struct ConceptArcCborProbe {
    pub skills_before: usize,
    pub skills_after: usize,
    pub max_level_before: u8,
    pub max_level_after: u8,
    pub original_test_solve_at_1_rate: f32,
    pub reloaded_test_solve_at_1_rate: f32,
    pub roundtrip_ok: bool,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptArcSampleOutput {
    pub task_id: String,
    pub group: String,
    pub solved_at_1: bool,
    pub solved_at_2: bool,
    pub train_exact: bool,
    pub used_invented_concepts: usize,
    pub nodes_expanded: usize,
    pub program_steps: Vec<String>,
    pub thought_ir_sexpr: String,
    pub test_grid_matches: Vec<bool>,
    pub raw_predicted_grid: Option<Vec<Vec<u8>>>,
    pub raw_expected_grid: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptArcBenchReport {
    pub suite_version: String,
    pub split: String,
    pub seed: u64,
    pub wake_max_nodes: usize,
    pub eval_max_nodes: usize,
    pub max_depth: usize,
    pub dsl_primitive_count: usize,
    pub elapsed_ms: f64,
    pub wake1_solved_exact: usize,
    pub wake2_solved_exact: usize,
    pub sleep1_admitted: usize,
    pub sleep2_admitted: usize,
    pub flat: ConceptArcArmMetrics,
    pub wake_sleep: ConceptArcArmMetrics,
    pub delta_test_solve_at_1_pp: f32,
    pub delta_test_solve_at_2_pp: f32,
    pub delta_nodes_pct: f32,
    pub groups: Vec<ConceptArcGroupStats>,
    pub invented_concepts: Vec<InventedConceptSummary>,
    pub contamination: ConceptArcContaminationAudit,
    pub noise_probe: ConceptArcNoiseProbe,
    pub thought_ir_audit: ConceptArcThoughtIrAudit,
    pub cbor_probe: ConceptArcCborProbe,
    pub sample_outputs: Vec<ConceptArcSampleOutput>,
}

struct TaskEvalOutcome {
    task_id: String,
    group: String,
    train_exact: bool,
    task_solve_at_1: bool,
    task_solve_at_2: bool,
    test_grid_matches_1: Vec<bool>,
    test_grid_matches_2: Vec<bool>,
    nodes_expanded: usize,
    skill_invocations: usize,
    top1_concept_steps: Vec<ConceptId>,
    top1_unfolded_ops: Vec<GridOp>,
    raw_pred_test0: Option<Grid>,
    raw_exp_test0: Grid,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_arm(
    name: &str,
    eval_tasks: &[ConceptArcTask],
    reg: &GridPrimitiveRegistry,
    macros: &[MacroAction],
    max_nodes: usize,
    max_depth: usize,
    skills_count: usize,
    max_abstraction_level: u8,
) -> (ConceptArcArmMetrics, Vec<TaskEvalOutcome>) {
    let mut outcomes = Vec::with_capacity(eval_tasks.len());
    let mut total_test_grids = 0usize;
    let mut train_exact_count = 0usize;
    let mut task_s1 = 0usize;
    let mut task_s2 = 0usize;
    let mut grid_s1 = 0usize;
    let mut grid_s2 = 0usize;
    let mut sum_nodes = 0usize;
    let mut sum_evals = 0usize;
    let mut sum_skills = 0usize;
    let mut sum_depth = 0usize;

    for task in eval_tasks {
        // STRICT EVAL HYGIENE: synthesize using ONLY `task.train`.
        let syn = synthesize_grid_program(&task.train, reg, macros, max_nodes, max_depth);
        let top1 = syn.attempts.first();
        let top2 = syn.attempts.get(1);
        let train_exact = top1.is_some_and(|p| p.train_exact);

        let mut matches_1 = Vec::with_capacity(task.test.len());
        let mut matches_2 = Vec::with_capacity(task.test.len());
        for pair in &task.test {
            total_test_grids += 1;
            let ok1 = top1
                .and_then(|p| eval_program_on_grid(&pair.input, &p.unfolded_ops))
                .is_some_and(|g| g == pair.output);
            let ok2 = ok1
                || top2
                    .and_then(|p| eval_program_on_grid(&pair.input, &p.unfolded_ops))
                    .is_some_and(|g| g == pair.output);
            matches_1.push(ok1);
            matches_2.push(ok2);
            if ok1 {
                grid_s1 += 1;
            }
            if ok2 {
                grid_s2 += 1;
            }
        }
        let t_s1 = matches_1.iter().all(|&b| b);
        let t_s2 = matches_2.iter().all(|&b| b);
        if train_exact {
            train_exact_count += 1;
        }
        if t_s1 {
            task_s1 += 1;
        }
        if t_s2 {
            task_s2 += 1;
        }
        let skill_inv = top1.map_or(0, |p| p.skill_invocations);
        let depth = top1.map_or(0, |p| p.unfolded_ops.len());
        let raw_pred_test0 = task
            .test
            .first()
            .and_then(|p| top1.and_then(|prog| eval_program_on_grid(&p.input, &prog.unfolded_ops)));
        let raw_exp_test0 = task
            .test
            .first()
            .map(|p| p.output.clone())
            .unwrap_or_else(|| Grid {
                height: 1,
                width: 1,
                cells: vec![0],
            });

        sum_nodes += syn.nodes_expanded;
        sum_evals += syn.candidate_evals;
        sum_skills += skill_inv;
        sum_depth += depth;

        outcomes.push(TaskEvalOutcome {
            task_id: task.id.clone(),
            group: task.group.clone(),
            train_exact,
            task_solve_at_1: t_s1,
            task_solve_at_2: t_s2,
            test_grid_matches_1: matches_1,
            test_grid_matches_2: matches_2,
            nodes_expanded: syn.nodes_expanded,
            skill_invocations: skill_inv,
            top1_concept_steps: top1.map(|p| p.concept_steps.clone()).unwrap_or_default(),
            top1_unfolded_ops: top1.map(|p| p.unfolded_ops.clone()).unwrap_or_default(),
            raw_pred_test0,
            raw_exp_test0,
        });
    }

    let n_tasks = eval_tasks.len().max(1) as f32;
    let n_grids = total_test_grids.max(1) as f32;
    let metrics = ConceptArcArmMetrics {
        name: name.to_string(),
        eval_tasks: eval_tasks.len(),
        eval_test_grids: total_test_grids,
        train_exact_count,
        train_exact_rate: train_exact_count as f32 / n_tasks,
        task_solve_at_1: task_s1,
        task_solve_at_1_rate: task_s1 as f32 / n_tasks,
        task_solve_at_2: task_s2,
        task_solve_at_2_rate: task_s2 as f32 / n_tasks,
        test_grid_solve_at_1: grid_s1,
        test_grid_solve_at_1_rate: grid_s1 as f32 / n_grids,
        test_grid_solve_at_2: grid_s2,
        test_grid_solve_at_2_rate: grid_s2 as f32 / n_grids,
        mean_nodes_expanded: sum_nodes as f32 / n_tasks,
        mean_candidate_evals: sum_evals as f32 / n_tasks,
        mean_skill_invocations: sum_skills as f32 / n_tasks,
        mean_program_depth: sum_depth as f32 / n_tasks,
        skills_count,
        max_abstraction_level,
    };
    (metrics, outcomes)
}

pub fn run_concept_arc_noise_probe(seed: u64) -> ConceptArcNoiseProbe {
    let lang = LanguageTag::new("en");
    let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let reg = GridPrimitiveRegistry::seed_into(&mut mem, &lang);
    let mut rng = seed ^ 0xC09C_E97A_1234_5678;
    let mut used_bigrams: HashSet<(usize, usize)> = HashSet::new();
    let traces_tested = 20usize;
    let n_ops = GridOp::ALL.len();

    for ti in 0..traces_tested {
        let mut chosen = Vec::with_capacity(3);
        let mut attempts = 0usize;
        while chosen.len() < 3 && attempts < 10_000 {
            attempts += 1;
            let idx = (splitmix64(&mut rng) as usize) % n_ops;
            if let Some(&prev) = chosen.last() {
                if used_bigrams.contains(&(prev, idx)) {
                    continue;
                }
                used_bigrams.insert((prev, idx));
            }
            chosen.push(idx);
        }
        let cids: Vec<ConceptId> = chosen.into_iter().map(|i| reg.op_to_cid[i]).collect();
        let tr = encode_dataflow_trace(reg.p_grid, NOISE_REGISTER_BASE_ID, ti, &cids);
        let _ = mem.procedural_skills_mut().record_wake_trace(tr, false);
    }
    let (admitted, _) = mem.consolidate_procedural_skills_mdl(1);
    let junk = admitted.len();
    ConceptArcNoiseProbe {
        traces_tested,
        junk_concepts_minted: junk,
        passed: junk == 0,
    }
}

fn run_concept_arc_cbor_probe(
    mem: &AssociativeMemory,
    eval_tasks: &[ConceptArcTask],
    lang: &LanguageTag,
    eval_max_nodes: usize,
    max_depth: usize,
    seed: u64,
    original_s1_rate: f32,
) -> ConceptArcCborProbe {
    let skills_before = mem.procedural_skills().len();
    let max_level_before = mem.procedural_skills().max_abstraction_level();
    let tmp_path = std::env::temp_dir().join(format!(
        "neuroaxis_m127_concept_arc_cbor_{}_{}.cbor",
        std::process::id(),
        seed
    ));
    let saved = mem.save_cbor(&tmp_path).is_ok();
    let loaded = if saved {
        AssociativeMemory::load_cbor(&tmp_path).ok()
    } else {
        None
    };
    let _ = fs::remove_file(&tmp_path);

    if let Some(loaded_mem) = loaded {
        let skills_after = loaded_mem.procedural_skills().len();
        let max_level_after = loaded_mem.procedural_skills().max_abstraction_level();
        if let Some(reloaded_reg) = GridPrimitiveRegistry::from_existing(&loaded_mem, lang) {
            let reloaded_macros =
                compile_macro_actions(&reloaded_reg, loaded_mem.procedural_skills());
            let (re_metrics, _) = evaluate_arm(
                "reloaded",
                eval_tasks,
                &reloaded_reg,
                &reloaded_macros,
                eval_max_nodes,
                max_depth,
                skills_after,
                max_level_after,
            );
            let roundtrip_ok = skills_before == skills_after
                && max_level_before == max_level_after
                && (re_metrics.test_grid_solve_at_1_rate - original_s1_rate).abs() < 1e-6;
            return ConceptArcCborProbe {
                skills_before,
                skills_after,
                max_level_before,
                max_level_after,
                original_test_solve_at_1_rate: original_s1_rate,
                reloaded_test_solve_at_1_rate: re_metrics.test_grid_solve_at_1_rate,
                roundtrip_ok,
                passed: roundtrip_ok,
            };
        }
    }
    ConceptArcCborProbe {
        skills_before,
        skills_after: 0,
        max_level_before,
        max_level_after: 0,
        original_test_solve_at_1_rate: original_s1_rate,
        reloaded_test_solve_at_1_rate: 0.0,
        roundtrip_ok: false,
        passed: false,
    }
}

fn run_thought_ir_tom_probe(
    mem: &mut AssociativeMemory,
    lang: &LanguageTag,
    target_cid: Option<ConceptId>,
    total_audited: usize,
    eval_raw_id_leaks: usize,
) -> ConceptArcThoughtIrAudit {
    let Some(cid) = target_cid else {
        return ConceptArcThoughtIrAudit {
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
        };
    };

    let node_leak = |n: &ThoughtNode| -> bool {
        ThoughtIR {
            nodes: vec![n.clone()],
            ..ThoughtIR::default()
        }
        .has_raw_unnamed_id_leak()
    };

    let pre_node = {
        let resolver = MemoryTomUnfoldResolver::new(mem);
        unfold_concept_for_listener(cid, lang, None, &resolver, DEFAULT_UNFOLD_MAX_DEPTH)
    };
    let pre_nodes = pre_node.node_count();
    let pre_sexpr = pre_node.to_sexpr();
    let mut leaks = eval_raw_id_leaks + usize::from(node_leak(&pre_node));

    let dim = mem.dim();
    let listener_informed = mem
        .insert_concept(
            SemanticCategory::LivingBeing,
            PartOfSpeech::Noun,
            None,
            deterministic_unit_vec(99_001, dim),
            None,
            2,
        )
        .unwrap_or(ConceptId(99_001));
    mem.bind_lexeme_hebbian("analyst", lang.clone(), listener_informed, 0.95);
    let listener_uninformed = mem
        .insert_concept(
            SemanticCategory::LivingBeing,
            PartOfSpeech::Noun,
            None,
            deterministic_unit_vec(99_002, dim),
            None,
            2,
        )
        .unwrap_or(ConceptId(99_002));
    mem.bind_lexeme_hebbian("novice", lang.clone(), listener_uninformed, 0.95);

    mem.bind_lexeme_hebbian("grid_abstraction_a", lang.clone(), cid, 0.95);
    mem.epistemic_state_mut()
        .record_agent_knows_concept(listener_informed, cid);
    mem.epistemic_state_mut()
        .record_agent_lacks_concept(listener_uninformed, cid);

    let (post_inf, post_uninf) = {
        let resolver = MemoryTomUnfoldResolver::new(mem);
        (
            unfold_concept_for_listener(
                cid,
                lang,
                Some(listener_informed),
                &resolver,
                DEFAULT_UNFOLD_MAX_DEPTH,
            ),
            unfold_concept_for_listener(
                cid,
                lang,
                Some(listener_uninformed),
                &resolver,
                DEFAULT_UNFOLD_MAX_DEPTH,
            ),
        )
    };
    leaks += usize::from(node_leak(&post_inf)) + usize::from(node_leak(&post_uninf));
    let inf_nodes = post_inf.node_count();
    let uninf_nodes = post_uninf.node_count();
    let compression_ratio = if pre_nodes > 0 {
        1.0 - (inf_nodes as f32 / pre_nodes as f32)
    } else {
        0.0
    };
    let tom_differentiated = uninf_nodes > inf_nodes;
    let passed = leaks == 0 && compression_ratio >= 0.50 && tom_differentiated;

    ConceptArcThoughtIrAudit {
        total_audited,
        raw_id_leaks: leaks,
        organic_concept_used: true,
        pre_naming_nodes: pre_nodes,
        post_naming_informed_nodes: inf_nodes,
        post_naming_uninformed_nodes: uninf_nodes,
        compression_ratio,
        tom_differentiated,
        pre_naming_sexpr: pre_sexpr,
        post_naming_informed_sexpr: post_inf.to_sexpr(),
        post_naming_uninformed_sexpr: post_uninf.to_sexpr(),
        passed,
    }
}

pub fn run_concept_arc_bench_on_tasks(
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

    // 1. Arm A: Zero-sleep flat control
    let mut flat_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let flat_reg = GridPrimitiveRegistry::seed_into(&mut flat_mem, &lang);
    let (flat_metrics, flat_outcomes) = evaluate_arm(
        "flat_zero_sleep",
        eval_tasks,
        &flat_reg,
        &[],
        cfg.eval_max_nodes,
        cfg.max_depth,
        0,
        0,
    );

    // 2. Arm B: Wake 1 -> Sleep 1 -> Wake 2 -> Sleep 2 -> Held-Out Blind Eval
    let mut ws_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let ws_reg = GridPrimitiveRegistry::seed_into(&mut ws_mem, &lang);

    // Wake 1 (primitives only)
    let mut wake1_solved_exact = 0usize;
    for (ti, task) in wake_tasks.iter().enumerate() {
        let syn = synthesize_grid_program(
            &task.train,
            &ws_reg,
            &[],
            cfg.wake_max_nodes,
            cfg.max_depth,
        );
        if let Some(top1) = syn.attempts.first() {
            if top1.train_exact {
                wake1_solved_exact += 1;
                if top1.concept_steps.len() >= 2 {
                    let tr = encode_dataflow_trace(
                        ws_reg.p_grid,
                        REGISTER_BASE_ID,
                        ti,
                        &top1.concept_steps,
                    );
                    let _ = ws_mem.procedural_skills_mut().record_wake_trace(tr, false);
                }
            }
        }
    }
    let (sleep1_ids, _) = ws_mem.consolidate_procedural_skills_mdl(1);
    let sleep1_admitted = sleep1_ids.len();

    // Wake 2 (with Sleep-1 macros active)
    let sleep1_macros = compile_macro_actions(&ws_reg, ws_mem.procedural_skills());
    let mut wake2_solved_exact = 0usize;
    for (ti, task) in wake_tasks.iter().enumerate() {
        let syn = synthesize_grid_program(
            &task.train,
            &ws_reg,
            &sleep1_macros,
            cfg.wake_max_nodes,
            cfg.max_depth,
        );
        if let Some(top1) = syn.attempts.first() {
            if top1.train_exact {
                wake2_solved_exact += 1;
                if top1.concept_steps.len() >= 2 {
                    let tr = encode_dataflow_trace(
                        ws_reg.p_grid,
                        REGISTER_BASE_ID + 10_000,
                        ti,
                        &top1.concept_steps,
                    );
                    let _ = ws_mem.procedural_skills_mut().record_wake_trace(tr, false);
                }
            }
        }
    }
    let (sleep2_ids, _) = ws_mem.consolidate_procedural_skills_mdl(2);
    let sleep2_admitted = sleep2_ids.len();

    let ws_macros = compile_macro_actions(&ws_reg, ws_mem.procedural_skills());
    let ws_skills_count = ws_mem.procedural_skills().len();
    let ws_max_lvl = ws_mem.procedural_skills().max_abstraction_level();
    let (ws_metrics, ws_outcomes) = evaluate_arm(
        "wake_sleep_mdl",
        eval_tasks,
        &ws_reg,
        &ws_macros,
        cfg.eval_max_nodes,
        cfg.max_depth,
        ws_skills_count,
        ws_max_lvl,
    );

    // 3. Collect invented concept summaries & ThoughtIR audit (BEFORE ToM naming mutates ws_mem)
    let mut invented_concepts = Vec::new();
    let mut best_tom_cid: Option<(u8, f32, ConceptId)> = None;
    {
        let resolver = MemoryTomUnfoldResolver::new(&ws_mem);
        for sk in &ws_mem.procedural_skills().skills {
            let unfolded_ops = sk
                .concept_id
                .and_then(|cid| resolve_concept_to_ops(cid, &ws_reg, ws_mem.procedural_skills(), 8))
                .map(|ops| ops.into_iter().map(|o| o.label().to_string()).collect())
                .unwrap_or_default();
            let sexpr = sk
                .concept_id
                .map(|cid| {
                    unfold_concept_for_listener(
                        cid,
                        &lang,
                        None,
                        &resolver,
                        DEFAULT_UNFOLD_MAX_DEPTH,
                    )
                    .to_sexpr()
                })
                .unwrap_or_default();
            if let Some(cid) = sk.concept_id {
                let better = match best_tom_cid {
                    None => true,
                    Some((lvl, mdl, _)) => {
                        sk.abstraction_level > lvl
                            || (sk.abstraction_level == lvl && sk.mdl_gain > mdl)
                    }
                };
                if better {
                    best_tom_cid = Some((sk.abstraction_level, sk.mdl_gain, cid));
                }
            }
            invented_concepts.push(InventedConceptSummary {
                skill_id: sk.id,
                concept_id: sk.concept_id.map(|c| c.0),
                abstraction_level: sk.abstraction_level,
                mdl_gain: sk.mdl_gain,
                unfolded_ops,
                thought_ir_sexpr: sexpr,
            });
        }
    }

    let mut eval_raw_id_leaks = 0usize;
    let mut total_audited = 0usize;
    let mut sample_candidates: Vec<(i32, ConceptArcSampleOutput)> = Vec::new();
    for (fo, wo) in flat_outcomes.iter().zip(ws_outcomes.iter()) {
        let ir = build_program_thought_ir(
            &ws_mem,
            &wo.top1_concept_steps,
            wo.train_exact,
            &lang,
            None,
            2,
        );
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
                solved_at_1: wo.task_solve_at_1,
                solved_at_2: wo.task_solve_at_2,
                train_exact: wo.train_exact,
                used_invented_concepts: wo.skill_invocations,
                nodes_expanded: wo.nodes_expanded,
                program_steps: wo
                    .top1_unfolded_ops
                    .iter()
                    .map(|o| o.label().to_string())
                    .collect(),
                thought_ir_sexpr: sexpr,
                test_grid_matches: wo.test_grid_matches_1.clone(),
                raw_predicted_grid: wo.raw_pred_test0.as_ref().map(|g| g.to_rows()),
                raw_expected_grid: wo.raw_exp_test0.to_rows(),
            },
        ));
    }
    sample_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.task_id.cmp(&b.1.task_id)));
    let mut sample_outputs: Vec<ConceptArcSampleOutput> = Vec::new();
    let mut unsolved_added = 0usize;
    for (_, s) in sample_candidates {
        if sample_outputs.len() >= 8 {
            break;
        }
        if !s.solved_at_1 && sample_outputs.len() >= 6 && unsolved_added < 2 {
            unsolved_added += 1;
            sample_outputs.push(s);
        } else if s.solved_at_1 && sample_outputs.len() < 6 {
            sample_outputs.push(s);
        } else if sample_outputs.len() < 8 && unsolved_added < 2 && !s.solved_at_1 {
            unsolved_added += 1;
            sample_outputs.push(s);
        }
    }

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
    let noise_probe = run_concept_arc_noise_probe(cfg.seed);
    let cbor_probe = run_concept_arc_cbor_probe(
        &ws_mem,
        eval_tasks,
        &lang,
        cfg.eval_max_nodes,
        cfg.max_depth,
        cfg.seed,
        ws_metrics.test_grid_solve_at_1_rate,
    );
    let thought_ir_audit = run_thought_ir_tom_probe(
        &mut ws_mem,
        &lang,
        best_tom_cid.map(|(_, _, c)| c),
        total_audited,
        eval_raw_id_leaks,
    );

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
        suite_version: "m127-concept-arc-v1".to_string(),
        split: cfg.split.as_str().to_string(),
        seed: cfg.seed,
        wake_max_nodes: cfg.wake_max_nodes,
        eval_max_nodes: cfg.eval_max_nodes,
        max_depth: cfg.max_depth,
        dsl_primitive_count: GridOp::ALL.len(),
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
    }
}

pub fn run_concept_arc_bench(
    cfg: &ConceptArcBenchConfig,
) -> Result<ConceptArcBenchReport, String> {
    let tasks = load_concept_arc_corpus(&cfg.corpus_dir)?;
    let (wake, eval) = split_concept_arc_tasks(&tasks, cfg.split);
    Ok(run_concept_arc_bench_on_tasks(&wake, &eval, cfg))
}

pub fn print_concept_arc_bench_report(report: &ConceptArcBenchReport, show_samples: bool) {
    println!("=== M127 ConceptARC Sleep-Transfer Benchmark (100% CPU, Zero LLM) ===");
    println!(
        "suite={} split={} seed={} dsl={} primitives wake_nodes={} eval_nodes={} depth={} elapsed={:.1}ms",
        report.suite_version,
        report.split,
        report.seed,
        report.dsl_primitive_count,
        report.wake_max_nodes,
        report.eval_max_nodes,
        report.max_depth,
        report.elapsed_ms
    );
    println!(
        "Wake/Sleep: wake1_exact={} -> sleep1_admitted={} -> wake2_exact={} -> sleep2_admitted={} (skills={}, max_lvl={})",
        report.wake1_solved_exact,
        report.sleep1_admitted,
        report.wake2_solved_exact,
        report.sleep2_admitted,
        report.wake_sleep.skills_count,
        report.wake_sleep.max_abstraction_level
    );
    println!(
        "  {:<18} {:>9} {:>10} {:>10} {:>10} {:>10} {:>9} {:>8}",
        "Arm", "TrainFit", "Task@1", "Task@2", "Grid@1", "Grid@2", "Nodes", "SkillUse"
    );
    for arm in [&report.flat, &report.wake_sleep] {
        println!(
            "  {:<18} {:>4}/{:<4} {:>4}/{:<4}  {:>4}/{:<4}  {:>5.1}% ({:>3}) {:>5.1}% ({:>3}) {:>8.1} {:>7.2}",
            arm.name,
            arm.train_exact_count,
            arm.eval_tasks,
            arm.task_solve_at_1,
            arm.eval_tasks,
            arm.task_solve_at_2,
            arm.eval_tasks,
            arm.test_grid_solve_at_1_rate * 100.0,
            arm.test_grid_solve_at_1,
            arm.test_grid_solve_at_2_rate * 100.0,
            arm.test_grid_solve_at_2,
            arm.mean_nodes_expanded,
            arm.mean_skill_invocations
        );
    }
    println!(
        "Delta (wake_sleep - flat): Grid@1={:+.2} pp | Grid@2={:+.2} pp | Nodes={:+.1}%",
        report.delta_test_solve_at_1_pp, report.delta_test_solve_at_2_pp, report.delta_nodes_pct
    );
    println!();
    println!("Hygiene Probes:");
    println!(
        "  Contamination: {} (wake={} eval={} test_grids={} overlap={})",
        if report.contamination.clean { "PASS" } else { "FAIL" },
        report.contamination.wake_tasks,
        report.contamination.eval_tasks,
        report.contamination.eval_test_grids,
        report.contamination.overlap_count
    );
    println!(
        "  Noise Guard:   {} (traces={} junk_minted={})",
        if report.noise_probe.passed { "PASS" } else { "FAIL" },
        report.noise_probe.traces_tested,
        report.noise_probe.junk_concepts_minted
    );
    println!(
        "  ThoughtIR/ToM: {} (audited={} raw_id_leaks={} organic={} pre_nodes={} inf={} uninf={} comp={:.1}% tom_diff={})",
        if report.thought_ir_audit.passed { "PASS" } else { "FAIL" },
        report.thought_ir_audit.total_audited,
        report.thought_ir_audit.raw_id_leaks,
        report.thought_ir_audit.organic_concept_used,
        report.thought_ir_audit.pre_naming_nodes,
        report.thought_ir_audit.post_naming_informed_nodes,
        report.thought_ir_audit.post_naming_uninformed_nodes,
        report.thought_ir_audit.compression_ratio * 100.0,
        report.thought_ir_audit.tom_differentiated
    );
    if report.thought_ir_audit.organic_concept_used {
        println!(
            "    [pre-naming]       {}",
            report.thought_ir_audit.pre_naming_sexpr
        );
        println!(
            "    [post informed]    {}",
            report.thought_ir_audit.post_naming_informed_sexpr
        );
        println!(
            "    [post uninformed]  {}",
            report.thought_ir_audit.post_naming_uninformed_sexpr
        );
    }
    println!(
        "  CBOR v4:       {} (skills {}->{} lvl {}->{} Grid@1 {:.1}%->{:.1}%)",
        if report.cbor_probe.passed { "PASS" } else { "FAIL" },
        report.cbor_probe.skills_before,
        report.cbor_probe.skills_after,
        report.cbor_probe.max_level_before,
        report.cbor_probe.max_level_after,
        report.cbor_probe.original_test_solve_at_1_rate * 100.0,
        report.cbor_probe.reloaded_test_solve_at_1_rate * 100.0
    );

    if !report.invented_concepts.is_empty() {
        println!();
        println!("Invented Concepts ({}):", report.invented_concepts.len());
        for c in &report.invented_concepts {
            println!(
                "  skill={} cid={:?} lvl={} dMDL={:.1} ops=[{}] ir={}",
                c.skill_id,
                c.concept_id,
                c.abstraction_level,
                c.mdl_gain,
                c.unfolded_ops.join(" -> "),
                c.thought_ir_sexpr
            );
        }
    }

    println!();
    println!("Per-Group Breakdown:");
    println!(
        "  {:<20} {:>5} {:>8} {:>8} {:>8} {:>8} {:>7} {:>7}",
        "Group", "Grids", "Flat@1", "WS@1", "Flat@2", "WS@2", "FNode", "WNode"
    );
    for g in &report.groups {
        println!(
            "  {:<20} {:>5} {:>4}/{:<3} {:>4}/{:<3} {:>4}/{:<3} {:>4}/{:<3} {:>7.1} {:>7.1}",
            g.group,
            g.eval_test_grids,
            g.flat_test_solve_at_1,
            g.eval_test_grids,
            g.ws_test_solve_at_1,
            g.eval_test_grids,
            g.flat_test_solve_at_2,
            g.eval_test_grids,
            g.ws_test_solve_at_2,
            g.eval_test_grids,
            g.flat_mean_nodes,
            g.ws_mean_nodes
        );
    }

    if show_samples && !report.sample_outputs.is_empty() {
        println!();
        println!("Representative Raw Outputs & ThoughtIR:");
        for s in &report.sample_outputs {
            println!(
                "  --- {} [{}] s1={} s2={} train_exact={} skills={} nodes={} matches={:?} ---",
                s.task_id,
                s.group,
                s.solved_at_1,
                s.solved_at_2,
                s.train_exact,
                s.used_invented_concepts,
                s.nodes_expanded,
                s.test_grid_matches
            );
            println!("    ops: [{}]", s.program_steps.join(" -> "));
            println!("    ThoughtIR: {}", s.thought_ir_sexpr);
            if let Ok(exp) = Grid::from_rows(&s.raw_expected_grid) {
                println!(
                    "    expected test[0] ({}x{}):\n{}",
                    exp.height,
                    exp.width,
                    exp.to_ascii()
                        .lines()
                        .map(|l| format!("      {l}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                );
            }
            if let Some(ref pred_rows) = s.raw_predicted_grid {
                if let Ok(pred) = Grid::from_rows(pred_rows) {
                    println!(
                        "    predicted test[0] ({}x{}):\n{}",
                        pred.height,
                        pred.width,
                        pred.to_ascii()
                            .lines()
                            .map(|l| format!("      {l}"))
                            .collect::<Vec<_>>()
                            .join("\n")
                    );
                }
            } else {
                println!("    predicted test[0]: <none>");
            }
        }
    }
}

pub fn print_concept_arc_bench_comparison(
    base: &ConceptArcBenchReport,
    curr: &ConceptArcBenchReport,
) {
    let f_d1 = (curr.wake_sleep.test_grid_solve_at_1_rate
        - base.wake_sleep.test_grid_solve_at_1_rate)
        * 100.0;
    let f_d2 = (curr.wake_sleep.test_grid_solve_at_2_rate
        - base.wake_sleep.test_grid_solve_at_2_rate)
        * 100.0;
    let node_d = curr.wake_sleep.mean_nodes_expanded - base.wake_sleep.mean_nodes_expanded;
    println!();
    println!("=== Comparison vs Baseline ({}) ===", base.suite_version);
    println!(
        "  WS Grid@1: {:.2}% -> {:.2}% ({:+.2} pp)",
        base.wake_sleep.test_grid_solve_at_1_rate * 100.0,
        curr.wake_sleep.test_grid_solve_at_1_rate * 100.0,
        f_d1
    );
    println!(
        "  WS Grid@2: {:.2}% -> {:.2}% ({:+.2} pp)",
        base.wake_sleep.test_grid_solve_at_2_rate * 100.0,
        curr.wake_sleep.test_grid_solve_at_2_rate * 100.0,
        f_d2
    );
    println!(
        "  WS Mean Nodes: {:.1} -> {:.1} ({:+.1})",
        base.wake_sleep.mean_nodes_expanded, curr.wake_sleep.mean_nodes_expanded, node_d
    );
    println!(
        "  Skills: {} (max_lvl={}) -> {} (max_lvl={})",
        base.wake_sleep.skills_count,
        base.wake_sleep.max_abstraction_level,
        curr.wake_sleep.skills_count,
        curr.wake_sleep.max_abstraction_level
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m127_grid_dsl_primitives_are_bounded_and_panic_free() {
        let grids = [
            Grid::from_rows(&[vec![0]]).expect("1x1"),
            Grid::from_rows(&[vec![0, 0, 0], vec![0, 0, 0]]).expect("empty"),
            Grid::from_rows(&[
                vec![0, 0, 0, 0, 0],
                vec![0, 2, 2, 2, 0],
                vec![0, 2, 0, 2, 0],
                vec![0, 2, 2, 2, 0],
                vec![0, 0, 0, 0, 0],
            ])
            .expect("hollow"),
            Grid::from_rows(&[
                vec![1, 0, 0, 3],
                vec![0, 2, 2, 0],
                vec![0, 2, 0, 0],
                vec![4, 0, 5, 5],
            ])
            .expect("multi"),
            Grid::filled(30, 30, 1).expect("30x30"),
        ];
        for g in &grids {
            let st = GridState::from_input(g);
            for &op in &GridOp::ALL {
                if let Some(ns) = op.apply(&st) {
                    assert!(ns.current.height >= 1 && ns.current.height <= MAX_GRID_DIM);
                    assert!(ns.current.width >= 1 && ns.current.width <= MAX_GRID_DIM);
                    assert_eq!(
                        ns.current.cells.len(),
                        ns.current.height * ns.current.width
                    );
                }
            }
        }
    }

    #[test]
    fn m127_dataflow_trace_encoding_mints_l1_and_l2_and_unfolds_thought_ir() {
        let lang = LanguageTag::new("en");
        let mut mem = AssociativeMemory::new(64);
        let reg = GridPrimitiveRegistry::seed_into(&mut mem, &lang);

        // Sleep 1: 4 identical 2-op traces -> mints L1 (dMDL = 4*(2-1) - 2 = 2 > 0)
        let l1_a = [
            reg.concept_for_op(GridOp::KeepLargestObj),
            reg.concept_for_op(GridOp::CropFg),
        ];
        let l1_b = [
            reg.concept_for_op(GridOp::FillEnclosed),
            reg.concept_for_op(GridOp::FlipH),
        ];
        for i in 0..4usize {
            let tr = encode_dataflow_trace(reg.p_grid, REGISTER_BASE_ID, i, &l1_a);
            assert!(mem.procedural_skills_mut().record_wake_trace(tr, false));
            let tr2 = encode_dataflow_trace(reg.p_grid, REGISTER_BASE_ID + 2000, i, &l1_b);
            assert!(mem.procedural_skills_mut().record_wake_trace(tr2, false));
        }
        let (s1, _) = mem.consolidate_procedural_skills_mdl(1);
        assert!(s1.len() >= 2, "expected >=2 L1 skills, got {}", s1.len());

        let c_a = mem.procedural_skills().skills[0].concept_id.expect("cid a");
        let c_b = mem.procedural_skills().skills[1].concept_id.expect("cid b");
        // Sleep 2: 4 traces composing L1_a -> L1_b -> mints L2
        for i in 0..4usize {
            let tr = encode_dataflow_trace(reg.p_grid, REGISTER_BASE_ID + 5000, i, &[c_a, c_b]);
            assert!(mem.procedural_skills_mut().record_wake_trace(tr, false));
        }
        let (s2, _) = mem.consolidate_procedural_skills_mdl(2);
        assert!(!s2.is_empty(), "expected L2 skill minted");
        assert!(mem.procedural_skills().max_abstraction_level() >= 2);

        let l2_cid = mem
            .procedural_skills()
            .skills
            .iter()
            .find(|s| s.abstraction_level >= 2)
            .and_then(|s| s.concept_id)
            .expect("organic L2 cid");
        let tom = run_thought_ir_tom_probe(&mut mem, &lang, Some(l2_cid), 1, 0);
        assert!(tom.passed, "ToM probe failed: {tom:?}");
        assert_eq!(tom.raw_id_leaks, 0);
        assert!(tom.tom_differentiated);
        assert!(tom.compression_ratio >= 0.50);
    }

    #[test]
    fn m127_synthetic_sleep_transfer_and_hygiene_probes_pass() {
        let make_task = |id: &str, group: &str, num: usize, color: u8| -> ConceptArcTask {
            let inp = Grid::from_rows(&[
                vec![0, 0, 0, 0, 0, 0],
                vec![0, color, color, color, 0, 0],
                vec![0, color, 0, color, 0, 0],
                vec![0, color, color, color, 0, color],
                vec![0, 0, 0, 0, 0, 0],
            ])
            .expect("inp");
            let test_inp = Grid::from_rows(&[
                vec![0, 0, 0, 0, 0, 0],
                vec![0, 0, color, color, color, 0],
                vec![0, 0, color, 0, color, 0],
                vec![color, 0, color, color, color, 0],
                vec![0, 0, 0, 0, 0, 0],
            ])
            .expect("test_inp");
            let ops = [GridOp::KeepLargestObj, GridOp::FillEnclosed, GridOp::CropFg];
            let out = eval_program_on_grid(&inp, &ops).expect("out");
            let test_out = eval_program_on_grid(&test_inp, &ops).expect("test_out");
            ConceptArcTask {
                id: id.to_string(),
                group: group.to_string(),
                task_num: num,
                train: vec![GridPair {
                    input: inp,
                    output: out,
                }],
                test: vec![GridPair {
                    input: test_inp,
                    output: test_out,
                }],
            }
        };

        let wake: Vec<ConceptArcTask> = (1..=4)
            .map(|i| make_task(&format!("FillCrop{i}"), "FillCrop", i, i as u8))
            .collect();
        let eval: Vec<ConceptArcTask> = (5..=6)
            .map(|i| make_task(&format!("FillCrop{i}"), "FillCrop", i, (i + 1) as u8))
            .collect();
        let cfg = ConceptArcBenchConfig {
            wake_max_nodes: 300,
            eval_max_nodes: 100,
            max_depth: 4,
            seed: 127,
            ..ConceptArcBenchConfig::default()
        };
        let rep = run_concept_arc_bench_on_tasks(&wake, &eval, &cfg);
        assert!(rep.contamination.clean);
        assert_eq!(rep.contamination.overlap_count, 0);
        assert!(rep.noise_probe.passed);
        assert_eq!(rep.noise_probe.junk_concepts_minted, 0);
        assert_eq!(rep.thought_ir_audit.raw_id_leaks, 0);
        assert!(rep.cbor_probe.passed);
        assert!(rep.sleep1_admitted >= 1, "expected MDL macro minted in Sleep 1");
        assert!(
            rep.wake_sleep.test_grid_solve_at_1_rate >= rep.flat.test_grid_solve_at_1_rate,
            "wake-sleep should match or beat flat"
        );
    }

    #[test]
    fn m127_split_stratified_and_cross_group_are_strictly_disjoint() {
        let mut tasks = Vec::new();
        for g in 0..16 {
            let group = format!("Group{g:02}");
            for n in 1..=10 {
                let grid = Grid::filled(2, 2, (n % 9) as u8).expect("g");
                tasks.push(ConceptArcTask {
                    id: format!("{group}_{n}"),
                    group: group.clone(),
                    task_num: n,
                    train: vec![GridPair {
                        input: grid.clone(),
                        output: grid.clone(),
                    }],
                    test: vec![GridPair {
                        input: grid.clone(),
                        output: grid,
                    }],
                });
            }
        }
        let (w_s, e_s) = split_concept_arc_tasks(&tasks, ConceptArcSplit::Stratified5050);
        assert_eq!(w_s.len(), 80);
        assert_eq!(e_s.len(), 80);
        let ws_ids: HashSet<&str> = w_s.iter().map(|t| t.id.as_str()).collect();
        let es_ids: HashSet<&str> = e_s.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(ws_ids.intersection(&es_ids).count(), 0);
        assert!(w_s.iter().all(|t| t.task_num <= 5));
        assert!(e_s.iter().all(|t| t.task_num >= 6));

        let (w_c, e_c) = split_concept_arc_tasks(&tasks, ConceptArcSplit::CrossGroup12v4);
        assert_eq!(w_c.len(), 120);
        assert_eq!(e_c.len(), 40);
        let wc_g: HashSet<&str> = w_c.iter().map(|t| t.group.as_str()).collect();
        let ec_g: HashSet<&str> = e_c.iter().map(|t| t.group.as_str()).collect();
        assert_eq!(wc_g.intersection(&ec_g).count(), 0);
    }
}
