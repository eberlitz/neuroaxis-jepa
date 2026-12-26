# `M129c`: `ConceptARC` Fluid Abstraction Depth (`>= 30%`, `Order` Group & Anti-Overfit Wake-Sleep)

> **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`D-144`, `100%` pure Rust, `100%` CPU, `$0` GPU, `0` `.bpk` writes, `--offline`, zero eval-file inspection, zero task-specific rules).** Cleared **`stratified-50-50 Grid@1 >= 30.0%` (`30.4%`, `73/240`)**, unlocked **`Order` on BOTH blind splits (`0/15 → 1/15`, `0/30 → 1/30`)**, achieved organic **`max_lvl=3` (`multi_arg=14`)** on `cross-group-12v4`, **`ws_jepa_full > ws_no_jepa` on BOTH splits**, **`0` bare-`Lambda` / `0` degenerate macros**, and **`CBOR v4 PASS`**.
>
> **Frozen Baselines (untouched):**
> - [`data/baselines/m127_step0_concept_arc.json`](../data/baselines/m127_step0_concept_arc.json)
> - HEAD `301239c` (`dsl=127`, `eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`):
>   - `stratified-50-50`: `flat=27.5%/30.4% (28/80, 174.2n)`, `no_jepa=28.3% (173.3n)`, `full=28.8%/32.5% (28/80, 175.0n, +1.25 pp, Order 0/15)`
>   - `cross-group-12v4`: `flat=35.0%/35.8% (18/40, 161.8n)`, `no_jepa=35.0% (161.4n)`, `full=34.2%/35.0% (18/40, 157.2n, -0.83 pp, Order 0/30)`

## Root Causes Targeted & Changes Shipped

1. **`concept_program.rs` (`M129c-1a`):** Added defaulted `ProgramHost::reject_stitch_abstraction` consulted inside `find_best_stitch_candidate` (zero wasted invention slots, zero inflation of `rejected_degenerate`).
2. **`concept_runtime.rs` (`M129c-2`):** Removed registration-order `idx` from `JepaProgramProposer::ensure_concept` and added `train_on_wake_examples_regularized` (deterministic per-epoch shuffle, symmetric label smoothing, L2 weight decay) + unit test `m129c_2`.
3. **`object_graph.rs` (`M129c-3a`):** Added additive `TaskConstraintProfile` fields (`all_height_1`, `all_width_1`, `has_multicolor_anchor`), `sort_objects_by_key` keys `8..=13`, order-preserving `SortAndPackH/V` modes `4..=7`, `count_nested_filters`, `is_grid_or_obj_list_op`, and `ObjectGraphHost::reject_stitch_abstraction` + unit test `m129c_1`.
4. **`object_graph_synth.rs` (`M129c-3b`):** Added recursive Level-2+ `infer_slots_rec` (`Lambda`/`Compose`/`Fold`/all 11 `M129b` ops/nested `ConceptProgram`s), exact-render `ObjList` macro shortcuts (incl. `CountToBar` + vertical transpose), OOD cosine `jepa_trust` gate, bounded deduplicated atomic ordinal/`Fold`/`ListSlice` synthesis (with `ListSlice` excluded on `1×W`/`H×1` count tasks and `+1.8` Occam prior vs semantic `Filter`), binary-relation conditional recolor, Occam Wake-trace gate, deduplicated `wake_concept_map`, and fresh regularized Sleep 1/2 proposer resets + unit test `m129c_3`.

## Pass-by-Pass Progression (`eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`)

| Run | Key Change | `stratified-50-50` (`Flat` / `No-JEPA` / `Full` / `Order`) | `cross-group-12v4` (`Flat` / `No-JEPA` / `Full` / `Order`) | Wall Time |
|---|---|---|---|---|
| `301239c` baseline | `M129` synth + `127`-op registry | `27.5% (174.2n)` / `28.3%` / `28.8%/32.5% (175.0n, +1.25 pp)` / `0/15` | `35.0% (161.8n)` / `35.0%` / `34.2%/35.0% (157.2n, -0.83 pp)` / `0/30` | `53.4 / 52.7 s` |
| Pass 1 | Full `M129c` (`ListSlice` + `len_err` + `1b` frontier push) | `28.3% (165.4n)` / `28.8%` / `28.3%/30.8% (165.4n, +0.00 pp)` / **`1/15`** | `35.8% (132.6n)` / `35.0%` / **`37.5%/38.3% (134.5n, +1.67 pp)`** / **`1/30`** | `69.6 / 68.2 s` |
| Pass 2 | `ListSlice` excluded on count tasks + `+1.8` Occam prior | `28.8% (166.5n)` / `28.8%` / `28.3%/32.1% (166.2n, -0.42 pp)` / **`1/15`** | `35.8% (140.2n)` / `35.0%` / `35.8%/35.8% (140.9n, +0.00 pp, max_lvl=3)` / **`1/30`** | `67.3 / 67.5 s` |
| **Final (`D-144`)** | **Removed `len_err` heuristic, `1b` exact-only (no `Conn4` hijack), `n1+20` window, `clippy` clean** | **`29.6% (167.1n)` / `30.0%` / `30.4%/32.9% (73/240, 166.6n, +0.83 pp)` / `1/15`** | **`36.7% (140.8n)` / `35.8%` / `36.7%/37.5% (44/120, 140.6n, +0.00 pp, max_lvl=3, multi_arg=14)` / `1/30`** | **`63.8 / 61.9 s`** |

## Representative Raw Outputs & `ThoughtIR` Inspected (Final Run)

- `stratified-50-50`:
  - `CompleteShape6` (`exact 3/3`, `skills=1`, `nodes=18`): `call(112, call(128, ?0, lam(1, call(56, ?0))))` (reuses invented `skill=128` `map+render`).
  - `ExtractObjects9` (`exact 3/3`, `skills=1`, **`nodes=1`**): `call(130, ?0, lam(1, rel(32, ?0, ?1)))`.
  - `TopBottom2D6` (`exact 3/3`, `skills=1`, **`nodes=1`**): `call(130, ?0, lam(1, rel(25, ?0, ?1)))`.
- `cross-group-12v4`:
  - Organic **Level 3** `skill=140` (`dMDL=4.8`, `arity=1`) & `skill=141` (`dMDL=4.8`, `arity=1`) composing invented Level-2 filter/crop macros.
  - `TopBottom2D6` (`exact 3/3`, `skills=1`, **`nodes=1`**): `call(145, ?0, lam(1, rel(25, ?0, ?1)))`.
  - `SameDifferent1` / `SameDifferent2` (`exact 3/3`, `nodes=21`): `render_on_bg(?0, filter(objects_4conn(?0), lam(1, is_repeated_shape(?0, ?1))))`.

## Pre-Registered Gate Scorecard (`D-144`)

| Gate | Target | Final Measured (`M129c`) | Status |
|---|---|---|---|
| `stratified-50-50` `Grid@1` | `>= 30.0%` | **`30.4% (73/240)`** (`+12.9 pp` vs `M127`, `+1.6 pp` vs HEAD) | **PASS** |
| `stratified-50-50` `Order WS@1` | `> 0/15` | **`1/15`** | **PASS** |
| `cross-group-12v4` `Nodes` / `Order WS@1` | `<= 155.0` / `> 0/30` | **`140.6`** / **`1/30`** | **PASS** |
| `JEPA-2` ablation (`ws_jepa_full >= ws_no_jepa`) | Both splits | Strat: **`30.4% vs 30.0%`**; Cross: **`36.7% vs 35.8%`** | **PASS** |
| Abstraction hygiene | `0` degen, `0` bare-`Lambda`, `max_lvl >= 2`, `multi_arg >= 1` | `0`, `0`, **`max_lvl=2/3`**, **`multi_arg=10/14`** | **PASS** |
| Hygiene & runtime | `overlap=0`, `noise=0/20`, `leaks=0`, `ToM >= 50%`, `CBOR v4 PASS`, `< 120 s` | `0`, `0/20`, `0`, **`94.4%/94.7%`**, **`PASS`**, **`63.8/61.9 s`** | **PASS** |
| Global verification floor | `clippy 0`, `nextest 100%`, `audit-licenses 0`, all regression benches, `eval 100.0`, `data/` empty | **`0`, `100%`, `0`, all PASS, `100.0/100.0`, empty** | **PASS** |
| `stratified-50-50` `Grid@2` / `TrainFit` / `Nodes` / `WS - Flat` | `>= 35.0%` / `>= 30/80` / `<= 160.0` / `>= +2.0 pp` | `32.9%` / `29/80` / `166.6` / `+0.83 pp` (`Grid@2 +1.67 pp`) | **PARTIAL** |
| `cross-group-12v4` `WS - Flat` | `>= +1.5 pp` | `+0.00 pp` (`-0.2%` nodes; Pass 1 hit `+1.67 pp`) | **PARTIAL** |

## Ticket Scorecard

| Ticket | Scope | Status |
|---|---|---|
| `M129c-0` | Verified refs (`R-321..R-324`), `D-144` gates, plan doc | **Done** |
| `M129c-1a` | Core `ProgramHost::reject_stitch_abstraction` inside `find_best_stitch_candidate` | **Done** |
| `M129c-2` | `JepaProgramProposer` `ConceptId`-invariant init & regularized training | **Done** |
| `M129c-3a` | `TaskConstraintProfile`, sort keys `8..=13`, order-preserving pack `4..=7`, `ObjectGraphHost` filter | **Done** |
| `M129c-3b` | Level-2+ slot inference, exact-only `ObjList` macros, atomic ordinal/`Fold`, OOD `jepa_trust`, anti-overfit Wake-Sleep | **Done** |
| `M129c-4` | Blind measurement (Pass 1/2 + final bugfix), raw sample audit, global floor & closeout | **Done (Honest Charter Partial)** |
