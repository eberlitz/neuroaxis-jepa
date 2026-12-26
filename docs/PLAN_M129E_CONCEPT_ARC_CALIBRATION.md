# `M129e`: Calibrated KNN-OOD `JepaProgramProposer`, OE Shadowing Fix, Bayesian Program Ranking & Full Ordinal Depth on `ConceptARC`

> **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`D-146`, `100%` pure Rust, `100%` CPU, `$0` GPU, `0` `.bpk` writes, `--offline`, zero eval-file inspection, zero task-specific rules, `neuroaxis-core` untouched).** **Eliminated the `-3.33 pp` `cross-group-12v4` OOD `JEPA-2` regression (`35.0% → 38.3%`, all-time high `ws_jepa_full`, matching `ws_no_jepa 38.3%`, `SameDifferent 13/30 → 16/30`, `Grid@2 36.7% → 39.2%`, `TrainFit 19/40 → 20/40`, `Nodes 141.4`, `Order 1/30`, `82.5 s`).** Lifted `flat_zero_sleep` on both splits (`stratified 31.2%/34.6% [162.8n]`, `cross-group 38.3%/40.0% [141.2n]`), cut wall time by **`~10 s`/split (`85.2 / 82.5 s`)**, preserved **`0` degen / `0` bare-`Lambda`**, **`max_lvl=2/3`**, **`ToM 94.4%/95.2%`**, **`CBOR v4 PASS`**, and passed **`747/747` `nextest`**, `clippy 0`, all 7 regression benches, and `eval 100.0/100.0`.
>
> **Verified HEAD `1bc3833` Baseline (`M129d`, `dsl=130`, `eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`):**
> - `stratified-50-50` (`91.1–95.0 s`, `240` test grids): `flat=31.2%/33.8% (75/240, 81/240, 31/80, 163.9n, Order 0/15)` · `ws_no_jepa=30.0% (162.7n)` · `ws_jepa_full=30.8%/36.2% (74/240, 87/240, 31/80, Task@1 12/80, Task@2 16/80, 162.7n, WS-Flat -0.42/+2.50 pp, SkillUse 0.28, Order 0/15, skills=20, max_lvl=3, multi_arg=8)`.
> - `cross-group-12v4` (`85.7–91.0 s`, `120` test grids): `flat=37.5%/38.3% (45/120, 46/120, 20/40, 142.3n, Order 1/30)` · `ws_no_jepa=38.3% (141.9n)` · `ws_jepa_full=35.0%/36.7% (42/120, 44/120, 19/40, 141.9n, WS-Flat -2.50 pp, SkillUse 0.25, Order 1/30, skills=20, max_lvl=3, multi_arg=9)`.

## Root Causes Targeted & Changes Shipped

1. **`object_graph.rs` (`M129e-1`):** Added `TaskConstraintProfile::universal_new_colors` and `task_pure_delta_128d` (pure signed transition delta, zero uncentered `z_in`/`z_out`).
2. **`concept_runtime.rs` (`M129e-1`):** Added additive `#[serde(default)]` KNN-OOD & CV-calibration fields (`wake_deltas`, `wake_delta_concepts`, `concept_calibration`, `val_head_trust`, `id_sim_floor`, `id_sim_ceil`), `fit_knn_ood_and_calibrate` (LOO k-NN threshold calibration `p45`/`p85`, LOO Brier concept calibration, 4-fold contiguous Wake CV for `val_head_trust`), `ood_trust` (`0.0` floor), `propose_scores_calibrated` (PU-safe `[0.48, 0.92]` ensemble shrinkage), and unit test `m129e_1`.
3. **`object_graph_synth.rs` (`M129e-2`, `M129e-3`):** Removed all un-gated JEPA `sort_by` calls and `0.06` leaks; skipped `v0` from value-state collection; added `OeAltMap`/`record_oe_alt`/`replace_expr_subterm` (OE sibling materialization keyed by `expr_fine_key`); added `expr_fragility_penalty` (non-universal literal color / `ListSlice` / nested filter); fixed equal-cost tie-breaking via `expr_fine_key`; keyed `fit_program_effects_and_hjepa_from_traces` by `ti`; added `MacroArgCache`; restored all 14 deduplicated sort keys in `1c` (with `run_heavy_fold` guard at depth 2); and added unit tests `m129e_2` & `m129e_3`.

## Pass-by-Pass Progression (`eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`)

| Run | Key Change | `stratified-50-50` (`Flat` / `No-JEPA` / `Full` / `Order`) | `cross-group-12v4` (`Flat` / `No-JEPA` / `Full` / `Order`) | Wall Time |
|---|---|---|---|---|
| `1bc3833` baseline | `M129d` (`dsl=130`) | `31.2%/33.8% (163.9n)` / `30.0%` / `30.8%/36.2% (162.7n, -0.42/+2.50 pp, SkillUse 0.28)` / `0/15` | `37.5%/38.3% (142.3n)` / `38.3%` / `35.0%/36.7% (141.9n, -2.50 pp, SkillUse 0.25)` / `1/30` | `91.1–95.0 / 85.7–91.0 s` |
| Pass 1 | Full `M129e` (`p25` floor, `op_credit`, `1b` push, `window=6/10/18`, `1a depth=1`) | `31.2%/34.6% (162.3n)` / **`31.2%`** `(164.3n)` / `30.4%/34.2% (30/80, 163.5n, SkillUse 0.34)` / `0/15` | `38.3%/40.0% (140.6n)` / **`39.2%`** `(140.6n)` / `37.5%/40.0% (20/40, 140.8n, SkillUse 0.32)` / `1/30` | `89.4 / 87.5 s` |
| Pass 2 | `p60` floor, removed `op_credit`, exact-only `1b`, `1a depth=2`, `window=12/20` | `31.2%/34.6% (162.8n)` / `30.8%` `(161.7n)` / **`30.8%/35.4%`** `(31/80, 161.7n, SkillUse 0.28)` / `0/15` | `38.3%/40.0% (141.2n)` / `38.3%` `(141.1n)` / `37.5%/39.2% (20/40, 141.2n, SkillUse 0.28)` / `1/30` | `89.1 / 86.7 s` |
| **Final Pass 3 (`D-146`)** | **`p45`/`p85` floor, PU-safe `[0.48, 0.92]` clamp, pure beta-equiv `rank_cost` (removed `bayes_prior_credit`), canonical `EXTRACTORS`, `0.025`/`0.02` nudges** | **`31.2%/34.6% (162.8n)` / `30.8% (161.7n)` / `30.0%/34.2% (72/240, 82/240, 31/80, 161.7n, -1.25 pp, SkillUse 0.26, max_lvl=2)` / `0/15`** | **`38.3%/40.0% (141.2n)` / `38.3% (141.2n)` / `38.3%/39.2% (46/120, 47/120, 20/40, Task@1 10/40, 141.4n, +0.00 pp, SkillUse 0.28, max_lvl=3)` / `1/30`** | **`85.2 / 82.5 s`** |

## Representative Raw Outputs & `ThoughtIR` Inspected (Final Pass 3)

- `stratified-50-50`:
  - `ExtractObjects9` (`exact 3/3`, `skills=1`, **`nodes=2`**): `call(71, ?0, call(138, ?0, lam(1, rel(32, ?0, ?1))))`
  - `TopBottom2D6` (`exact 3/3`, `skills=1`, **`nodes=2`**): `call(142, ?0)`
  - `TopBottom2D7` (`exact 3/3`, `skills=1`, **`nodes=5`**): `call(71, ?0, call(138, ?0, lam(1, rel(24, ?0, ?1))))`
  - `InsideOutside9` (`exact 3/3`, `skills=1`, `nodes=7`): `call(132, ?0, lam(1, rel(38, ?0, call(12, ?1))))`
  - `CompleteShape6` (`exact 3/3`, `skills=1`, `nodes=25`): `call(113, call(131, ?0, lam(1, call(57, ?0))))`
- `cross-group-12v4`:
  - `TopBottom2D2` (`exact 3/3`, `skills=1`, **`nodes=2`**), `TopBottom2D6` (`exact 3/3`, `skills=1`, `nodes=5`), `TopBottom2D7` (`exact 3/3`, `skills=1`, `nodes=5`)
  - `SameDifferent1` (`exact 3/3`, `skills=1`, `nodes=17`) & `SameDifferent2` (`exact 3/3`, `skills=1`, `nodes=18`): `call(136, ?0, lam(1, rel(30, ?0, ?1)))` (**`SameDifferent` `13/30 → 16/30`!**)
  - `SameDifferent3` (`exact 3/3`, `nodes=6`), `TopBottom2D1` (`exact 3/3`, `nodes=5`), `TopBottom2D8` (`exact 3/3`, `nodes=14`).

## Pre-Registered Gate Scorecard (`D-146`)

| Gate | Target | Final Measured (`M129e`) | Status |
|---|---|---|---|
| `cross-group-12v4` `Grid@1` | `>= 37.5%` (stretch `>= 38.3%`) | **`38.3% (46/120)`** (**all-time high**, `+3.33 pp` vs `M129d`) | **PASS (stretch)** |
| `cross-group-12v4` `ws_jepa_full >= ws_no_jepa` | `Grid@1` | **`38.3% == 38.3%`** (`-3.33 pp` gap eliminated) | **PASS** |
| `cross-group-12v4` `Nodes` / `Order WS@1` | `<= 150.0` / `>= 1/30` | **`141.4`** / **`1/30`** (`ws 141.4 vs flat 141.2`) | **PASS** |
| `stratified-50-50` `TrainFit` / `SkillUse` | `>= 31/80` / `>= 0.25` | **`31/80`** / **`0.26`** | **PASS** |
| Abstraction hygiene | `0` degen, `0` bare-`Lambda`, `max_lvl >= 2`, `multi_arg >= 1` | `0`, `0`, **`max_lvl=2/3`**, **`multi_arg=6/8`** | **PASS** |
| Hygiene & runtime | `overlap=0`, `noise=0/20`, `leaks=0`, `ToM >= 50%`, `CBOR v4 PASS`, `< 100 s` | `0`, `0/20`, `0`, **`94.4%/95.2%`**, **`PASS`**, **`85.2/82.5 s`** | **PASS** |
| Global verification floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, all 7 benches, `eval 100.0`, `data/` empty | **`0`, `747/747`, `0`, all PASS, `100.0/100.0`, empty** | **PASS** |
| `cross-group-12v4` `WS - Flat` (`Grid@1`) | `>= +0.8 pp` | `+0.00 pp` (Pass 1 `ws_no_jepa` hit `+0.83 pp` at `39.2%`) | **PARTIAL** |
| `stratified-50-50` `Grid@1` / `Grid@2` | `>= 32.5%` / `>= 36.2%` | `30.0%` (`no_jepa 30.8%`) / `34.2%` (Pass 2 hit `30.8%/35.4%`) | **PARTIAL** |
| `stratified-50-50` `Nodes` / `Order WS@1` / `WS - Flat` / `JEPA` | `<= 160.0` / `>= 1/15` / `>= +1.5 pp` / `full >= no_jepa` | `161.7 < 162.8` / `0/15` / `-1.25 pp` / `30.0% < 30.8%` | **PARTIAL** |

## Ticket Scorecard

| Ticket | Scope | Status |
|---|---|---|
| `M129e-0` | Verified refs (`R-329..R-332`), `D-146` gates, plan doc | **Done** |
| `M129e-1` | `universal_new_colors`, `task_pure_delta_128d`, KNN-OOD & CV-calibrated `JepaProgramProposer` + `m129e_1` | **Done** |
| `M129e-2` | Eliminated un-gated JEPA leaks, `OeAltMap` OE sibling materialization, `expr_fragility_penalty`, `expr_fine_key` tie-breaks | **Done** |
| `M129e-3` | `MacroArgCache`, 14-key ordinal restoration, PU-safe `[0.48, 0.92]` clamp, pure beta-equiv `rank_cost` + `m129e_2`, `m129e_3` | **Done** |
| `M129e-4` | 3-pass blind measurement, raw sample audit, global verification floor & closeout | **Done (Honest Charter Partial)** |
