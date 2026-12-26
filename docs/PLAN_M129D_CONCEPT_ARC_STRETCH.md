# `M129d`: `ConceptARC` Compositional Macro Reuse, Bayesian MDL Ranking & Ordinal/Copy Depth

> **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`D-145`, `100%` pure Rust, `100%` CPU, `$0` GPU, `0` `.bpk` writes, `--offline`, zero eval-file inspection, zero task-specific rules, `neuroaxis-core` untouched).** Lifted **`stratified-50-50 Grid@2` to `36.2% (87/240, +2.50 pp vs flat)`** (**PASS**, `Task@2 12/80 → 16/80`), **`TrainFit` to `31/80`** (**PASS**), **`SkillUse` to `0.28`** (**PASS**), organic **`max_lvl=3` on BOTH splits** (`multi_arg=8/9`), **`ws_jepa_full > ws_no_jepa` on `stratified` (`30.8% vs 30.0%`)**, **`cross-group` `ws_no_jepa = 38.3%`** (`Order 1/30`, all-time high), **`0` degenerate / `0` bare-`Lambda` macros**, **`ToM 95.2%`**, and **`CBOR v4 PASS`**.
>
> **Verified HEAD `7c98e74` Baseline (`M129c`, `dsl=127`, `eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`):**
> - `stratified-50-50` (`63.7 s`, `240` test grids): `flat=29.6%/31.2% (29/80, 167.1n, Order 0/15)` · `ws_no_jepa=30.0% (166.6n)` · `ws_jepa_full=30.4%/32.9% (73/240, 79/240, 29/80, 166.6n, WS-Flat +0.83 pp, SkillUse 0.17, Order 1/15, skills=16, max_lvl=2, multi_arg=10)`.
> - `cross-group-12v4` (`61.9 s`, `120` test grids): `flat=36.7%/37.5% (20/40, 140.8n, Order 0/30)` · `ws_no_jepa=35.8% (139.9n)` · `ws_jepa_full=36.7%/37.5% (44/120, 45/120, 19/40, 140.6n, WS-Flat +0.00 pp, SkillUse 0.12, Order 1/30, skills=20, max_lvl=3, multi_arg=14)`.

## Root Causes Targeted & Changes Shipped

1. **`object_graph.rs` (`M129d-1`):** Appended 3 orthogonal general `OgOp` primitives (`127 → 130`, preserving IDs `1..=127`): `StampTemplateInTargetColor`, `ObjMirrorAcrossAnchor`, `ReorderColorsInSlots`; added `PlaceInSlots` alignment modes `4` (top-right) & `5` (middle-left); updated `is_grid_or_obj_list_op` + unit test `m129d_1`.
2. **`object_graph_synth.rs` (`M129d-2`):** Fixed `infer_slots_rec` missing op arms (all 9 `Anchor*`, `GridFillEnclosed`/`GridMarkCenter`/`GridRecolorColor`, 12 unary `Grid*` ops, `ObjExtend*`/`ObjSlideToNearestBoundary`, `SortAndPackH/V`/`ReorderObjectsInSlots`); replaced `expr_occam_cost` with exact beta-equivalent `expr_occam_cost_inner` using `param_costs: &[f32]` (zero formal-parameter double counting and zero `Var(0)` sharing distortion); added transitive `dependencies` attribution in `fit_program_effects_and_hjepa_from_traces`; applied consistent `jepa_trust` gating (`0.04 * jepa_trust`) with identical anchor candidate sets across arms; split `arity=1` (`cap=4`) vs `arity>=2` (`cap=10`) macro pools (`R-326`); added 2-tier `expr_fine_key` diversity and macro tie-breaking in `record_exact` + unit test `m129d_2`.
3. **`object_graph_synth.rs` (`M129d-3`):** Added guarded execution-guided `objs_heuristic` (`RenderOntoGrid` only when `ol` modified, `ClearObjectsFromGrid` only on strict improvement, zero `len_err`), negated `CONTEXT_PREDS` & `BINARY_RELS` filters, `ObjMirrorAcrossAnchor` + `anchor_seg_mode` lookup in `Map`, `StampTemplateInTargetColor` + 6 anchors in `Render`, `ReorderColorsInSlots` + `FoldPackAfterPrev` + `PlaceInSlots 0..6`, and un-gated deduplicated `Fold*` synthesis (capped at `8` variants) + unit test `m129d_3`.

## Pass-by-Pass Progression (`eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`)

| Run | Key Change | `stratified-50-50` (`Flat` / `No-JEPA` / `Full` / `Order`) | `cross-group-12v4` (`Flat` / `No-JEPA` / `Full` / `Order`) | Wall Time |
|---|---|---|---|---|
| `7c98e74` baseline | `M129c` (`dsl=127`) | `29.6% (167.1n)` / `30.0%` / `30.4%/32.9% (166.6n, +0.83 pp, SkillUse 0.17)` / `1/15` | `36.7% (140.8n)` / `35.8%` / `36.7%/37.5% (140.6n, +0.00 pp, SkillUse 0.12)` / `1/30` | `63.7 / 61.9 s` |
| Pass 1 | Full `M129d` (`lib_credit 0.25..0.60`, `top_arity1=8`, `1a depth=1<=0.72`, `1b` push) | `30.8% (162.1n)` / `30.0%` / `30.8%/35.4% (30/80, 161.6n, +0.00/+1.25 pp, SkillUse 0.52)` / `0/15` | `37.5% (140.2n)` / `36.7%` / `35.0%/36.7% (18/40, 142.5n, SkillUse 0.47)` / `1/30` | `96.7 / 94.6 s` |
| Pass 2 | Tightened `lib_credit <= 0.20` (`arity>=2 && support>=3`), `top_arity1=4`, `1a<=0.50`, `1b hv<h0-0.06` | `30.8% (162.1n)` / `30.4%` / **`31.2%/36.2%`** `(30/80, 162.7n, +0.42/+2.08 pp, SkillUse 0.44)` / `0/15` | `37.5% (140.2n)` / `36.7%` / `35.8%/`**`39.2%`** `(19/40, 142.0n, -1.67/+0.83 pp, SkillUse 0.45)` / `1/30` | `93.2 / 90.8 s` |
| Pass 3 | `lib_credit=0.0`, `1a depth=2<=0.45`, `1b` exact-only, unsorted anchors, `0.04*jepa_trust` | `30.8% (162.1n)` / `30.0%` / `29.6%/35.4% (31/80, 160.8n, -1.25/+1.25 pp, SkillUse 0.29)` / `0/15` | `37.5% (140.2n)` / **`38.3%`** `(139.4n)` / `36.7%/38.3% (20/40, 139.5n, SkillUse 0.25)` / `1/30` | `91.7 / 87.8 s` |
| **Final Pass 4 (`D-145`)** | **Exact beta-equivalent `param_costs: &[f32]` + removed premature `struct_counts>=3` break + macro tie-break** | **`31.2% (163.9n)` / `30.0%` / `30.8%/36.2% (74/240, 87/240, 31/80, Task@2 16/80, 162.7n, -0.42/+2.50 pp, SkillUse 0.28, max_lvl=3)` / `0/15`** | **`37.5% (142.3n)` / `38.3% (141.9n)` / `35.0%/36.7% (42/120, 44/120, 19/40, 141.9n, -0.3%n, SkillUse 0.25, max_lvl=3)` / `1/30`** | **`91.1 / 85.7 s`** |

## Representative Raw Outputs & `ThoughtIR` Inspected (Final Run)

- `stratified-50-50`:
  - `TopBottom2D6` (`exact 3/3`, `skills=1`, **`nodes=1`**) & `ExtractObjects9` (`exact 3/3`, `skills=1`, **`nodes=1`**) — direct 1-node reuse of invented `ConceptProgram`s.
  - `InsideOutside9` (`exact 3/3`, `skills=1`, `nodes=7`), `TopBottom2D7` (`exact 3/3`, `skills=1`, `nodes=10`), `CompleteShape6` (`exact 3/3`, `skills=1`, `nodes=27`).
  - `ExtendToBoundary`: **`2/15 → 7/15`** (`WS 7/15 vs Flat 4/15`, `ExtendToBoundary8` `exact 3/3` in `51` nodes).
  - `AboveBelow`: **`@2 5/15 → 7/15`** (`WS 7/15 vs Flat 5/15`).
  - Organic **Level 3** `skills=20` (`multi_arg=8`, `degen_rej=0`, `ToM comp=95.2%` `21→1`).
- `cross-group-12v4`:
  - `TopBottom2D2` (`exact 3/3`, `skills=1`, **`nodes=1`**), `TopBottom2D7` (`exact 3/3`, `skills=1`, `nodes=10`), `SameDifferent1`/`SameDifferent2` (`exact 3/3`, `skills=1`, `nodes=20/21` invoking L2 `skill=134`).
  - `TopBottom3D9` (`exact 3/3`, `nodes=27`): `recolor_to_dominant(reorder_colors_in_slots(?0, sort_objects(objects_by_color(?0), 3)))` — organic use of new `ReorderColorsInSlots`.
  - `TopBottom3D2` (`exact 3/3`, `nodes=113`): `mask_original(render_on_bg(?0, list_slice(sort_by_anchor_color_order(map(objects_4conn(?0), slide_obj(2)), anchor_multicolor), 4)))`.

## Pre-Registered Gate Scorecard (`D-145`)

| Gate | Target | Final Measured (`M129d`) | Status |
|---|---|---|---|
| `stratified-50-50` `Grid@2` | `>= 35.0%` (`>= 84/240`) | **`36.2% (87/240)`** (`+3.3 pp` vs `M129c`, `+2.50 pp` vs flat) | **PASS** |
| `stratified-50-50` `TrainFit` | `>= 30/80` | **`31/80`** (`+2` vs `M129c`) | **PASS** |
| `stratified-50-50` `SkillUse` | `> 0.25` | **`0.28`** (Pass 2 hit `0.44`, Pass 1 hit `0.52`) | **PASS** |
| `cross-group-12v4` `Nodes` / `Order WS@1` | `<= 150.0` & `< flat` / `>= 1/30` | **`141.9 < 142.3`** / **`1/30`** | **PASS** |
| Abstraction hygiene | `0` degen, `0` bare-`Lambda`, `max_lvl >= 2`, `multi_arg >= 1` | `0`, `0`, **`max_lvl=3/3`**, **`multi_arg=8/9`** | **PASS** |
| Hygiene & runtime | `overlap=0`, `noise=0/20`, `leaks=0`, `ToM >= 50%`, `CBOR v4 PASS`, `< 120 s` | `0`, `0/20`, `0`, **`95.2%/95.2%`**, **`PASS`**, **`91.1/85.7 s`** | **PASS** |
| Global verification floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, all 7 regression benches, `eval 100.0`, `data/` empty | **`0`, `100%`, `0`, all PASS, `100.0/100.0`, empty** | **PASS** |
| `stratified-50-50` `Grid@1` | `>= 32.5%` (`>= 78/240`) | `30.8% (74/240)` (`+0.4 pp` vs `M129c`; Pass 2 hit `31.2%`) | **PARTIAL** |
| `stratified-50-50` `Nodes` | `<= 160.0` & `< flat` | `162.7 < 163.9` (`-3.9` vs `M129c`, `ws < flat` met) | **PARTIAL** |
| `stratified-50-50` `WS - Flat` (`Grid@1`) / `Order` | `>= +2.0 pp` / `>= 1/15` | `-0.42 pp` (`Grid@2 +2.50 pp`) / `0/15` (Pass 2 hit `+0.42/+2.08 pp`) | **PARTIAL** |
| `cross-group-12v4` `Grid@1` / `WS - Flat` / `JEPA-2` | `>= 37.5%` / `>= +1.5 pp` / `full >= no_jepa` | `35.0%` (`no_jepa 38.3%`, `flat 37.5%`) / `-2.50 pp` / `strat: 30.8%>30.0% PASS, cross: 35.0%<38.3%` | **PARTIAL** |

## Ticket Scorecard

| Ticket | Scope | Status |
|---|---|---|
| `M129d-0` | Verified refs (`R-325..R-328`), `D-145` gates, plan doc | **Done** |
| `M129d-1` | 3 general `OgOp` primitives + `PlaceInSlots` modes `4, 5` + unit test `m129d_1` | **Done** |
| `M129d-2` | Slot inference, exact beta-equivalent `param_costs`, transitive attribution, `jepa_trust`, macro pools, 2-tier diversity + unit test `m129d_2` | **Done** |
| `M129d-3` | Execution-guided `objs_heuristic`, negated filters, `ObjMirrorAcrossAnchor`, `StampTemplate*`, full `Fold*` + unit test `m129d_3` | **Done** |
| `M129d-4` | 4-pass blind measurement, raw sample audit, global verification floor & closeout | **Done (Honest Charter Partial)** |
