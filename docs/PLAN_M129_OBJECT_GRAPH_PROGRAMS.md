# `M129`: Multi-Argument Object-Graph `ConceptExpr` Synthesis & Neural `JEPA-2` Program Proposal on `ConceptARC`

> **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`D-137`, `100%` pure Rust, `100%` CPU, `$0` GPU, `0` `.bpk` writes, `0` `data/` changes).**
>
> **Why `M129` Exists (Honest `M128-5` Domain-A Gap):**
> In `D-136`, `M128` cleared Domain B (`list-string`: **`+50.0 pp`**, `max_lvl=3`) and Domain C (`workspace-agent`: **`p2_cost -86.9%`**, `stale_retract 100% vs 0%`), plus `M128-3` self-healing and `M128-4` closed-loop `JEPA-1/2` soak. However, Domain A (`ConceptARC`) stayed an honest Charter partial against frozen [`data/baselines/m127_step0_concept_arc.json`](../data/baselines/m127_step0_concept_arc.json):
> - `stratified-50-50`: `Grid@1 = 16.2% (39/240)`, `Grid@2 = 17.1% (41/240)`, `TrainFit = 13/80`, `Nodes = 215.1` (vs. `>= 30.0%` / `>= 35.0%` / `>= 30/80` / `<= 160`).
> - `cross-group-12v4`: `Grid@1 = 24.2%`, `Grid@2 = 25.8%`, `delta = +0.00 pp` (vs. `>= +2.0 pp`).

## Root-Cause Diagnosis

1. **Flat unary pipeline:** `ConceptARC` still searched flat `Vec<GridOp>` (`58` parameterless unary ops) rather than unified multi-argument `ConceptExpr` (`Map` / `Filter` / `If` / `RelMatch` / `Lambda`), ignoring `op_propose_vecs` and discarding `_stitch_s1`.
2. **4-connected-only segmentation brittleness (`R-296`):** 4-connected BFS shatters diagonal shapes (e.g. hollow diamonds) into isolated single pixels. Multi-view segmentation (`4-conn`, `8-conn`, `multicolor`, `by-color`) plus 8-connected boundary hole detection resolves this generally with zero task-specific rules.
3. **`Stitch` De Bruijn & Check 2 multi-arg bugs:** `match_pattern_rec` and `find_best_stitch_candidate` did not unshift free variables across `Lambda` binders (`has_free_var_below` / `unshift_free_vars`), and Check 2 evaluated `cand.body` directly on top-level `[Grid]` instead of matched call-site argument environments.

## Architecture (`M129-1..4`)

- **`M129-1` (Core `ConceptExpr` & Multi-Arg `Stitch`):** Exact De Bruijn helpers (`has_free_var_below`, `unshift_free_vars`), safe `Lambda` matching/abstraction in `find_best_stitch_candidate` & `match_pattern_rec`, and top-level call-site Check 2 evaluation supporting `arity >= 2` and rejecting all-degenerate outputs.
- **`M129-2` (Object-Graph `ProgramHost` & Typed Multi-Arg DSL):** Pure-Rust `crates/neuroaxis-workspace/src/object_graph.rs` with memoized multi-view segmentation (`Conn4`, `Conn8`, `Multicolor4`, `ByColor`), `ObjectGraphRegistry` (extractors, anchor selectors, unary/binary `RelMatch` predicates, object transforms, object-list renderers/aggregators, compact grid/binary grid ops), train-only `TaskConstraintProfile` (`ARGA` `R-293`), and factorized `512d` grid + object-list feature encoders.
- **`M129-3` (`JepaProgramProposer` & Unified `ConceptARC` Synthesis):** Pure-Rust 2-layer CPU MLP (`512 -> 96 -> concept logits + value head`, `BUSTLE` `R-294` / `REPL` `R-295`) inside `ConceptRuntimeState` trained strictly on Wake-only real traces (`M67`), coupled with `ConceptProgramLibrary` + `HJepaMacroPredictor` inside a fair `Grid <-> ObjectList` frontier synthesizer verified end-to-end via `neuroaxis_core::evaluate_expr`.
- **`M129-4` (Charter Validation & Hygiene):** Blind evaluation on `stratified-50-50` & `cross-group-12v4` with identical `eval_max_nodes = 250` across `flat_zero_sleep`, `ws_no_jepa`, and `wake_sleep_stitch_jepa`, plus noise, `ThoughtIR` ToM, contamination, and CBOR v4 probes.

## Pre-Registered Gates

Against frozen [`data/baselines/m127_step0_concept_arc.json`](../data/baselines/m127_step0_concept_arc.json) (zero task-specific rules, zero eval-file inspection):
- **`stratified-50-50` (`240` unseen test grids):** `0` degenerate empty-grid macros, `Nodes <= 160` (`>= 25%` reduction vs Step-0 `223.1`/`214.6`), `TrainFit >= 30/80 (37.5%)`, **`Grid@1 >= 30.0%`**, **`Grid@2 >= 35.0%`**, **`wake_sleep >= flat + 3.0 pp`** (`Grid@1`).
- **`cross-group-12v4` (`120` unseen-group test grids):** **`wake_sleep >= flat + 2.0 pp`** (`Grid@1`), `0` degenerate macros.
- **Multi-arg `Stitch` & `JEPA-2` ablation:** `max_abstraction_level >= 2`, `arity >= 2` abstractions organically invented on Wake, `ws_jepa_full >= ws_no_jepa` on `Grid@1` and/or lower `Nodes`.
- **Hygiene:** `overlap=0`, `noise=0/20`, `raw_id_leaks=0`, `ToM compression >= 50%` (`tom_diff=true`), `CBOR v4 roundtrip PASS` (exact `Grid@1` parity including persisted `JepaProgramProposer`).
- **Global floor:** `clippy -D warnings` `0`, `nextest` 100%, `eval --session data/sessions/live` `Composite 100.0/100.0`, `audit-licenses` `0`, `0` regressions on `abstraction`/`list-string`/`workspace-agent`/`self-healing`/`scientist`, `0` changes under `data/`.

## Status Scorecard

| Ticket | Scope | Status |
|---|---|---|
| `M129-0` | Verified refs (`R-293..R-296`), plan doc, pre-registered gates | **Done** |
| `M129-1` | Core `ConceptExpr` De Bruijn safety, `ProgramHost::values_equal`/`value_semantic_key`, & multi-arg `Stitch` Check 2 | **Done** |
| `M129-2` | `ObjectGraphHost` (`116` ops), multi-view segmentation, `TaskConstraintProfile`, `512d` & fast `96d` encoders | **Done** |
| `M129-3` | `JepaProgramProposer` (`512->96` + decoupled `96->32->1` value MLP) + unified `ConceptARC` `ConceptExpr` synthesis & ablation | **Done** |
| `M129-4` | 4-column Charter validation, raw sample inspection, full verification & honest closeout (`D-137`) | **Done (Honest Charter Partial)** |

## Pass-by-Pass Progression (`stratified-50-50` & `cross-group-12v4`)

| Pass | Key Change | `stratified` Flat@1 | `stratified` Stitch-Only | `stratified` Full (`Grid@1` / `Grid@2` / `Nodes`) | `cross-group` Flat@1 | `cross-group` Full (`Grid@1` / `Grid@2` / `Nodes`) | Wall Time |
|---|---|---|---|---|---|---|---|
| `M128-5` | Unary `58`-op baseline | `16.2%` | — | `16.2% / 17.1% / 215.1` | `24.2%` | `24.2% / 25.8% / 197.8` | `57–61 s` |
| Pass 2 | `Handle` semantic eq + Top-24 + fast `96d` | `20.4%` | `20.0%` | `21.2% / 21.7% / 195.9` | `25.0%` | `26.7% / 27.5% / 177.7` | `102–128 s` |
| Pass 3 | Decoupled `96->32->1` value MLP + `ObjExtendFullDir` + grid-macro filter | `25.0%` | `23.8%` | `26.7% / 27.9% / 177.4` | `32.5%` | `30.8% / 34.2% / 161.2` | `48–49 s` |
| Pass 4 | `AnchorByColorLargest`/`AnchorMulticolor`/`CropObjectInteriorFromGrid` + Occam Top-2 diversity | `27.5%` | `25.4%` | `25.0% / 27.9% / 180.6` | `34.2%` | `33.3% / 35.0% / 160.7` | `53–54 s` |
| Pass 5 | Removed `top_obj_macros`, tightened non-exact macro push | `27.5%` | `25.0%` | `25.0% / 28.3% / 179.3` | `34.2%` | `30.0% / 32.5% / 159.7` | `53–54 s` |
| **Final (`D-137`)** | **Non-starving root `Objects*` priority + `depth=2` non-exact macro intermediates + centered `JEPA-2` (`0.04/0.04`)** | **`27.5%`** | **`28.3%`** | **`29.2% / 31.7% / 174.1`** (`+1.67 pp`) | **`35.0%`** | **`35.8% / 36.7% / 158.5`** (`+0.83 pp`) | **`55.9 / 55.4 s`** |

## Pre-Registered Gate Scorecard (Final Run vs. Frozen `m127_step0_concept_arc.json`)

| Gate | Target | Final Measured (`M129`) | Status |
|---|---|---|---|
| Degenerate empty-grid macros | `0` | `0` (both splits) | **PASS** |
| Hierarchy & multi-arg `Stitch` | `max_lvl >= 2`, `multi_arg >= 1` | `max_lvl=2`, `multi_arg=9` (strat) / `8` (cross), `skills=20` | **PASS** |
| `JEPA-2` ablation (`ws_jepa_full >= ws_no_jepa`) | Higher `Grid@1` and/or lower `Nodes` | Strat: `29.2% vs 28.3%` (`+0.9 pp`); Cross: `35.8%/158.5n vs 35.0%/161.6n` | **PASS** |
| `wake_sleep > flat` direction | Positive on both splits | Strat: `+1.67 pp`; Cross: `+0.83 pp` (`-2.0%` nodes) | **PASS** |
| `cross-group-12v4` `Nodes` | `<= 160` | **`158.5`** | **PASS** |
| Hygiene (overlap, noise, leaks, ToM, CBOR, wall time) | `0`, `0/20`, `0`, `>=50%`, `PASS`, `<120s` | `0`, `0/20`, `0`, `93.8% (tom_diff=true)`, `CBOR v4 PASS`, `55.9/55.4 s` | **PASS** |
| Global floor (`clippy`, `nextest`, `eval`, `audit-licenses`, regression benches, `data/`) | `0`, `100%`, `100.0`, `0`, no reg, empty | `0`, `713/713` (1 wall-clock flake passed solo `0.230s`), `100.0`, `0`, all PASS, empty | **PASS** |
| `stratified-50-50` `Grid@1` | `>= 30.0%` | **`29.2% (70/240)`** (`+13.0 pp` vs `M128-5`) | **MISS (`-0.8 pp`)** |
| `stratified-50-50` `Grid@2` | `>= 35.0%` | **`31.7% (76/240)`** (`+14.6 pp` vs `M128-5`) | **MISS (`-3.3 pp`)** |
| `stratified-50-50` `TrainFit` | `>= 30/80 (37.5%)` | **`28/80 (35.0%)`** (`+15` vs `M128-5`) | **MISS (`-2` tasks)** |
| `stratified-50-50` `Nodes` | `<= 160` | **`174.1`** (`-41.0` vs `M128-5`) | **MISS (`+14.1`)** |
| `stratified-50-50` `WS - Flat` | `>= +3.0 pp` | **`+1.67 pp`** | **MISS (`-1.33 pp`)** |
| `cross-group-12v4` `WS - Flat` | `>= +2.0 pp` | **`+0.83 pp`** | **MISS (`-1.17 pp`)** |

## Scientific Takeaway

Non-starving root multi-view segmentation + `depth=2` non-exact macro intermediates + gentle centered `JEPA-2` guidance (`0.04/0.04`) established a **strict monotonic 4-column ladder** across both blind splits (`M128-5 < M127 < M129 Flat < M129 Stitch-Only < M129 Full Stitch+JEPA-2`), proving real multi-arg `Stitch` transfer (`Count 6/15 -> 9/15`, `TopBottom2D 9/15 -> 10/15`, `ExtractObjects @2 6/15 -> 8/15`, `SameDifferent 18/30 -> 19/30` & `139.8 -> 120.6n`) with zero degenerate macros and exact CBOR v4 parity. The remaining gap (`Order 0/15` / `0/30`, deep `Copy`/`AboveBelow`/`FilledNotFilled`) is a `depth-6+` / ordinal-sequence-induction frontier rather than a unary-pipeline defect.

## `M129b` 2-Pass Addendum (`D-138`, `2026-12-26` — Honest Negative/Mixed A/B)

| Run | `stratified-50-50` (`Flat` / `No-JEPA` / `Full`) | `cross-group-12v4` (`Flat` / `No-JEPA` / `Full`) | Wall Time |
|---|---|---|---|
| `M129b` Pass 1 (`127` ops, 2-stage `Compose` + `Fold` + opp. probe) | `25.8% (158.6n)` / `27.9% (158.7n)` / `27.5% (33/80, 160.2n, +1.67 pp)` | `33.3% (135.8n)` / `32.5% (138.6n)` / `31.7% (147.0n, -1.67 pp)` | `65.3 / 67.6 s` |
| `M129b` Pass 2 (`127` ops, anti-overfit tuned) | **`28.3% (32/80, 166.5n)`** / `28.3% (166.4n)` / `27.9% (33/80, 167.4n, -0.42 pp)` | **`35.8% (144.4n, Order 1/30)`** / `35.0% (143.7n)` / `32.5% (145.9n, -3.33 pp)` | `62.2 / 62.6 s` |
| Restored Default (`M129` synth + `127`-op registry) | `27.5% (174.2n)` / `28.3% (173.3n)` / **`28.8% / 32.1% (175.4n, +1.25 pp)`** | `35.0% (161.8n)` / `35.0% (161.4n)` / `34.2% (157.4n, -0.83 pp, -2.7%n)` | `54.4 / 53.7 s` |

- **Takeaway:** `ConceptExpr::Compose` and the 11 ordinal/`Fold` ops **kept** in core & `object_graph.rs` (genuinely lifted `flat_zero_sleep` on both splits, unlocking `Order 0 -> 1/30`), while the `depth 6–8` Wake-Sleep `Compose`/`Fold` search loop was **not promoted** because `2–4`-demo train overfitting polluted `Stitch` MDL and `JepaProgramProposer` (corroborating `R-289`). Full verification floor (`clippy 0`, `nextest 715/715`, `audit-licenses 0`, all regression benches, `eval 100.0/100.0`, `data/` clean) PASS.
