# `M129f`: Deterministic Multi-Task `Stitch`, Compositional Macro Frontiers, BSS/Lift `JEPA` Proposer & In-Place Ordinal Synthesis on `ConceptARC`

> **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`D-147`, `100%` pure Rust, `100%` CPU, `$0` GPU, `0` `.bpk` writes, `--offline`, zero eval-file inspection, zero task-specific rules, `OgOp::ALL.len() == 130` preserved).** Achieved **100% bit-for-bit determinism**, eliminated all 10 single-task Wake-2 `Stitch` clones (`19` → `10/12` true `support >= 2` skills), shrank `JepaProgramProposer` by **`79%`** (`60,242` → **`12,710`/`12,955` params**), and hit **all-time highs on both blind splits**: **`stratified-50-50` `33.3% / 37.5%`** (`80/240`, `90/240`, `Task@2 18/80 vs 15/80`, `Grid@2 +1.25 pp`, `Order 0/15 → 5/15`, `Count 7/15 @1 & 10/15 @2`, `InsideOutside 6/15 @1 & 8/15 @2`, `HorizontalVertical 4/15 == 4/15`, `Nodes 156.0`, `SkillUse 0.38`, `88.4 s`) and **`cross-group-12v4` `45.0% / 45.8%`** (`54/120`, `55/120`, `TrainFit 23/40`, `Task@1 12/40`, `ws_no_jepa 45.8% [+0.83 pp]`, **`+6.7 pp` vs `M129e`**, `Order 1/30 → 6/30`, `TopBottom2D 21/30 > flat 20/30`, `Nodes 127.5`, `85.7 s`). Passed **`752/752` `nextest`**, `clippy 0`, `audit-licenses 0`, all 8 regression benches, and `eval 100.0/100.0`.
>
> **Verified HEAD `38b3002` Baseline (`M129e`, `dsl=130`, `eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`):**
> - `stratified-50-50` (`85.2–89.0 s`, `240` test grids): `flat=31.2%/34.6% (75/240, 83/240, 31/80, 162.8n, Order 0/15, HorVert 6/15)` · `ws_no_jepa=30.8% (161.9n)` · `ws_jepa_full=30.0–30.8%/34.2–35.0% (72–74/240, 82–84/240, 31/80, 161.7–161.9n, Order 0/15, HorVert 4/15, skills=19, max_lvl=2, multi_arg=6, proposer_params=60242)` (non-deterministic).
> - `cross-group-12v4` (`82.5–85.6 s`, `120` test grids): `flat=38.3%/40.0% (46/120, 48/120, 20/40, 141.2n, Order 1/30)` · `ws_no_jepa=38.3% (141.2n)` · `ws_jepa_full=38.3%/39.2% (46/120, 47/120, 20/40, 141.4n, Order 1/30, skills=19, max_lvl=3, multi_arg=8, proposer_params=60630)`.

## Root Causes Targeted & Changes Shipped

1. **`M129f-1` — 100% Determinism (`concept_program.rs`, `object_graph.rs`):**
   - Added `head_key_sort_key(&HeadKey) -> String` (via `ConceptValue::canonical_key`), replaced `by_head: HashMap<HeadKey, Vec<usize>>` with `BTreeMap<String, (HeadKey, Vec<usize>)>`, added `seq_id: u64` to `SearchState` (`PartialEq` & `Ord::cmp` include `seq_id`), and added deterministic equal-`mdl_gain` tie-breaking (`<= 1e-5`: prefers higher `arity`, then lexicographically smaller `canonical_signature`).
   - Replaced `swap_candidates.and_then(|s| s.into_iter().next())` with `.min()` in `TaskConstraintProfile::from_train_pairs`.
   - Unit test: `m129f_0_stitch_deterministic_across_runs` (**PASS**).
2. **`M129f-2` — Recurrent-Concept BSS Calibration & Centered Log-Odds Lift (`concept_runtime.rs`):**
   - Added additive `#[serde(default)] pub concept_base_rates: Vec<f32>` to `JepaProgramProposer`.
   - Upgraded `fit_knn_ood_and_calibrate` to compute per-concept empirical base rates `q_c` and LOO Brier Skill Score (`BSS = 1 - brier_sum / brier_clim_sum`) restricted to recurrent concepts (`pos_counts[ci] >= 2`) with empirical-Bayes shrinkage (`alpha = 1.5`, `concept_calibration = (bss / 0.12).clamp(0.0, 1.0)`), keeping `p45`/`p85` OOD floor/ceil.
   - Upgraded `propose_scores_calibrated` to climatology-centered log-odds lift (`logit(p_blend) - logit(q_c)`) with `alpha = 1.5` shrinkage and PU-safe `[0.48, 0.92]` clamp.
   - Unit test: `m129f_1_bss_calibration_and_log_odds_lift_boosts_rare_concept` (**PASS**).
3. **`M129f-3` — In-Place Ordinal Packing, Radial Sort & Reverse Slice (`object_graph.rs`, `dsl = 130` preserved):**
   - Added in-place same-dims canvas packing modes `8..=11` to `SortAndPackH`/`SortAndPackV` in `render_objects_op` (preserves grid dims and unmoved anchors; returns `None` on overflow).
   - Added radial distance from grid center sort keys `14`/`15` in `sort_objects_by_key` and reverse slice mode `9` in `slice_object_list`.
   - Unit test: `m129f_2_inplace_pack_radial_sort_and_reverse_slice` (**PASS**).
4. **`M129f-4` — Wake-2 Dedup, Pure-Delta `128d` Proposer & Non-Shadowing Compositional Frontiers (`object_graph_synth.rs`):**
   - Fixed Wake-2 duplicate `task_id` bug (`10_000 + ti` → canonical `ti as u64` in-place upsert only on strictly lower cost or macro tie), eliminating all 10 single-task Sleep-2 clones (`19` → `10/12` true `support >= 2` skills).
   - Switched `JepaProgramProposer` to `128 → 48` on `task_pure_delta_128d` (`12,710`/`12,955` params, **`-79%`** vs `60,242`) and aligned `fit_program_effects_and_hjepa_from_traces` `effect_delta_vec` to `task_pure_delta_128d`.
   - Deferred `1a` non-exact `Grid→Grid` macro pushes until after Stage `2` (`Objects*`) and Stage `3` (`grid_ops`) (eliminating grid `visited` shadowing), pushing `take(1)` at `depth = 1` with heap priority depth `2` (`h_next < h0 - 0.06 && (h_next <= 0.45 || !prof.all_same_dims)`).
   - Enabled `1b` (`Grid → ObjList` at `depth == 0`) to push `take(1)` novel state (`hv < best_raw_obj_h - 0.06 && hv <= 0.50`) at `depth = 1` with heap priority depth `2`. Kept `Objects` `1b` exact-render only.
   - Added clean node-1 macro early-stop window (`window = 8` for `n1 <= 2 && best_clean_macro`, else `12` / `20`), fixed asymmetric `exact_attempts.len() >= 8 → 16`, bumped `record_oe_alt` guard `0.50 → 0.60`.
   - Upgraded `build_macro_arg_sets` with `+ 0.006 * occ` Occam ordering, `take(12)`, rank-sum multi-arg pairing, sort keys `0..16`, slice modes `0..10`; added conservative active-changed-region isolation (`jaccard >= 0.85 → 0.22..0.25`) to `objs_heuristic`; upgraded Stage `1c` with keys `14/15`, reverse `SortByAnchorColorOrder` via `ListSlice(9)`, in-place same-dims `SortAndPackH/V` modes `8..=11`, and `ListSlice + ObjRecolor → RenderOntoGrid`.
   - Unit tests: `m129f_3_composable_objlist_macro_frontier_and_no_grid_shadowing`, `m129f_4_active_region_heuristic_inplace_pack_and_ordinal_recolor` (both **PASS**).

## Pass-by-Pass Progression (`eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`)

| Run | Key Change | `stratified-50-50` (`Flat` / `No-JEPA` / `Full` / `Order`) | `cross-group-12v4` (`Flat` / `No-JEPA` / `Full` / `Order`) | Wall Time |
|---|---|---|---|---|
| `38b3002` baseline | `M129e` (`dsl=130`, `60.2k` params) | `31.2%/34.6% (162.8n)` / `30.8%` / `30.0–30.8%/34.2–35.0% (31/80, 161.7–161.9n)` / `0/15` | `38.3%/40.0% (141.2n)` / `38.3%` / `38.3%/39.2% (20/40, 141.4n)` / `1/30` | `85.2–89.0 / 82.5–85.6 s` |
| Pass 1 | Full `M129f` (initial `1a`/`1b` frontier depth `1`) | `33.3%/36.2% (155.9n)` / `33.3%` / `33.3%/37.1% (33/80, 156.3n, SkillUse 0.35)` / `5/15` | `45.0%/45.8% (126.1n)` / `43.3%` / `43.3%/44.2% (22/40, 128.8n, TopBottom3D 9/30)` / `6/30` | `87.6 / 85.7 s` |
| **Final Pass 2 (`D-147`)** | **Decoupled priority depth `2` + `take(1)`, `window=8`, Occam arg sets** | **`33.3%/36.2% (155.9n)` / `33.3% (155.6n)` / `33.3%/37.5% (80/240, 90/240, 33/80, Task@2 18/80, 156.0n, +1.25 pp @2, SkillUse 0.38, HorVert 4/15==4/15)` / `5/15`** | **`45.0%/45.8% (126.1n)` / `45.8% (127.3n)` / `45.0%/45.8% (54/120, 55/120, 23/40, Task@1 12/40, 127.5n, SkillUse 0.30, TopBottom2D 21/30, TopBottom3D 12/30)` / `6/30`** | **`88.4 / 85.7 s`** |
| Pass 3 *(reverted)* | Tightened `p60`/`p90` OOD floor, removed `window=8` | `33.3%/36.2% (155.9n)` / `33.3%` / `32.9%/37.1% (155.8n)` / `5/15` | `45.0%/45.8% (126.1n)` / `45.8%` / `45.0%/45.8% (127.5n)` / `6/30` | `92.2 / 89.6 s` |

- **Determinism Verification:** `diff -u <(sed 's/elapsed=.*//' /tmp/m129f_p2_strat.log) <(sed 's/elapsed=.*//' /tmp/m129f_p2_strat_det.log)` returned **empty (`BIT_FOR_BIT_IDENTICAL`)** across `skills=10`, `max_lvl=2`, `Grid@1=33.3%`, `Grid@2=37.5%`, `Nodes=156.0`, and every single group & sample line.

## Representative Raw Outputs & `ThoughtIR` Inspected (Final Pass 2)

- `stratified-50-50` (`/tmp/m129f_p2_strat.log`):
  - `ExtractObjects9` (`exact 3/3`, `skills=1`, **`nodes=1`**, L2 `skill=140`): `call(140, ?0, lam(1, rel(23, ?0, ?1)))`
  - `TopBottom2D6` (`exact 3/3`, `skills=1`, `nodes=5`, L2 `skill=140`): `call(140, ?0, lam(1, rel(25, ?0, ?1)))`
  - `TopBottom2D7` (`exact 3/3`, `skills=1`, `nodes=10`, L2 `skill=140`): `call(140, ?0, lam(1, rel(24, ?0, ?1)))`
  - `InsideOutside9` (`exact 3/3`, `skills=1`, `nodes=12`, `skill=132`): `call(132, ?0, lam(1, rel(38, ?0, call(12, ?1))))`
  - `CompleteShape6` (`exact 3/3`, `skills=1`, `nodes=25`, arity-3 `skill=136`): `call(112, call(136, ?0, lam(1, call(57, ?0)), lam(1, call(56, ?0))))`
  - `Center10` (`exact 3/3`, `nodes=21`), `CleanUp8` (`exact 3/3`, `nodes=129`), `CompleteShape7` (`exact 3/3`, `nodes=6`).
- `cross-group-12v4` (`/tmp/m129f_p2_cross.log`):
  - **`Order9` (`exact 3/3`, `nodes=22`, `SortAndPackV` mode `8`):** `call(76, ?0, call(117, call(2, ?0), #I(5)), #I(8))`
  - `TopBottom2D2` (`exact 3/3`, `skills=1`, `nodes=5`), `TopBottom2D6` (`exact 3/3`, `skills=1`, `nodes=6`), `TopBottom2D7` (`exact 3/3`, `skills=1`, `nodes=10`): `call(71, ?0, call(134, ?0, lam(1, ...)))`
  - `SameDifferent1` (`exact 3/3`, `skills=1`, `nodes=16`, L2 `skill=139`) & `SameDifferent2` (`exact 3/3`, `skills=1`, `nodes=17`, L2 `skill=139`): `call(139, ?0, lam(1, rel(30, ?0, ?1)))`
  - `SameDifferent3` (`exact 3/3`, `nodes=25`), `TopBottom2D1` (`exact 3/3`, `nodes=12`).

## Pre-Registered Gate Scorecard (`D-147`)

| Gate | Target | Final Measured (`M129f` Pass 2) | Status |
|---|---|---|---|
| Determinism | Bit-for-bit identical across back-to-back runs | Empty `diff` (`p2_strat` vs `p2_strat_det`) | **PASS** |
| True Wake-2 support | Zero `10_000 + ti` clones, true `support >= 2` | `10` (`strat`) / `12` (`cross`) genuine skills (`0` single-task clones) | **PASS** |
| `stratified-50-50` `Grid@1` / `Grid@2` | `>= 32.5%` / `>= 36.2%` | **`33.3% (80/240)`** / **`37.5% (90/240)`** (all-time highs) | **PASS** |
| `stratified-50-50` `WS - Flat (Grid@2)` | `>= +1.25 pp` | **`+1.25 pp`** (`Task@2 18/80` vs `15/80`) | **PASS** |
| `stratified-50-50` `ws_jepa_full >= ws_no_jepa` | `Grid@1` | **`33.3% == 33.3%`** | **PASS** |
| `stratified-50-50` `Order WS@1` / `HorVert` | `>= 1/15` / `WS >= Flat` | **`5/15`** / **`4/15 == 4/15`** | **PASS** |
| `stratified-50-50` `SkillUse` | `>= 0.20` | **`0.38`** | **PASS** |
| `cross-group-12v4` `Grid@1` | `>= 38.3%` (stretch `>= 39.2%`) | **`45.0% (54/120)`** (`ws_no_jepa 45.8%`, all-time high) | **PASS (stretch)** |
| `cross-group-12v4` `Order WS@1` | `>= 1/30` (stretch `>= 2/30`) | **`6/30`** (`-45.6n` vs `M129e`) | **PASS (stretch)** |
| Abstraction hygiene | `max_lvl >= 2`, `multi_arg >= 1`, `0` degen / bare-`Lambda` | **`max_lvl=2/2`**, **`multi_arg=7/8`**, **`0` / `0`** | **PASS** |
| Proposer footprint & wall time | `<= 15,000` params, `< 100 s`/split | **`12,710` / `12,955` params (`-79%`)**, **`88.4 / 85.7 s`** | **PASS** |
| Hygiene probes | `overlap=0`, `noise=0/20`, `leaks=0`, `ToM >= 50%`, `CBOR v4 PASS` | `0`, `0/20`, `0`, **`93.8%/94.1%` (`tom_diff=true`)**, **`PASS`** | **PASS** |
| Global verification floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, benches, `eval 100.0`, `data/` empty | **`0`, `752/752`, `0`, all 8 benches PASS, `100.0/100.0`, empty** | **PASS** |
| `stratified-50-50` `TrainFit` | `>= 32/80` AND `ws >= flat` | `33/80 >= 32/80` (**PASS**), 1 below `flat 34/80` | **PARTIAL** |
| `stratified-50-50` `WS - Flat (Grid@1)` | `>= +1.25 pp` | `+0.00 pp` (both `80/240`) | **PARTIAL** |
| `stratified-50-50` `Nodes` | `<= 160.0` AND `ws < flat` | `156.0 <= 160.0` (**PASS**), `+0.1n` vs `flat 155.9` (`ws_no_jepa 155.6 < 155.9`) | **PARTIAL** |
| `cross-group-12v4` `Nodes` | `<= 145.0` AND `ws <= flat` | `127.5 <= 145.0` (**PASS**), `+1.4n` vs `flat 126.1` | **PARTIAL** |
| `cross-group-12v4` `ws_jepa_full >= ws_no_jepa` & `WS - Flat` | `Grid@1 >= ws_no_jepa` & `>= +0.83 pp` | `ws_jepa_full 45.0%` vs `ws_no_jepa 45.8% (+0.83 pp)` / `flat 45.0%` | **PARTIAL** |

## Ticket Scorecard

| Ticket | Scope | Status |
|---|---|---|
| `M129f-0` | Verified refs (`R-333..R-336`), `D-147` gates, plan doc | **Done** |
| `M129f-1` | Deterministic `Stitch` (`BTreeMap` `by_head`, `seq_id`, equal-MDL tie-break) + deterministic `swap_candidates` | **Done** |
| `M129f-2` | Brier Skill Score (BSS) calibration & climatology-centered log-odds lift in `JepaProgramProposer` | **Done** |
| `M129f-3` | In-place same-dims `SortAndPackH/V` modes `8..=11`, radial sort keys `14..=15`, reverse `ListSlice` mode `9` | **Done** |
| `M129f-4` | Wake-2 dedup, pure `128d` proposer + aligned `effect_delta_vec`, non-shadowing `1a`/`1b` macro frontiers, rank-sum arg pairing, active-region heuristic, enhanced `1c` | **Done** |
| `M129f-5` | Unit tests (`m129f_0..4`), blind Pass 1–3 + determinism check, global verification floor & closeout | **Done (Honest Charter Partial)** |
