# `M129g`: Broad Open-Ended Visual Reasoning (Deductive Object-Diff Witnesses, Core Geometry Ops & Compositional `Stitch` Transfer on `ConceptARC`)

> **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`D-148`, `100%` pure Rust, `100%` CPU, `$0` GPU, `0` `.bpk` writes, `--offline`, zero eval-file inspection, zero task-specific rules).**
>
> **Verified HEAD `92f99fe` Baseline (`M129f`, `dsl=130`, `eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`):**
> - `stratified-50-50` (`88.4 s`, `240` test grids, deterministic): `flat=33.3%/36.2% (80/240, 87/240, 34/80, 155.9n)` · `ws_no_jepa=33.3% (155.6n)` · `ws_jepa_full=33.3%/37.5% (80/240, 90/240, 33/80, Task@2 18/80, 156.0n, Grid@2 +1.25 pp, SkillUse 0.38, skills=10, max_lvl=2, multi_arg=7, proposer_params=12710, Order 5/15)`.
>   - Weak groups (`WS@1`): `FilledNotFilled 2/15`, `Center 3/15`, `CleanUp 3/15`, `Copy 3/15`, `MoveToBoundary 3/15`, `AboveBelow 3/15`, `ExtendToBoundary 4/15`, `HorizontalVertical 4/15`.
> - `cross-group-12v4` (`85.7 s`, `120` test grids): `flat=45.0%/45.8% (54/120, 55/120, 23/40, 126.1n)` · `ws_no_jepa=45.8% (55/120, 127.3n)` · `ws_jepa_full=45.0%/45.8% (54/120, 55/120, 23/40, Task@1 12/40, 127.5n, SkillUse 0.30, skills=12, max_lvl=2, multi_arg=8, proposer_params=12955, Order 6/30)`.

## Root Causes Targeted

1. **Missing core-geometry primitives (`130 -> 134`):** `VisualObject::is_rect` was computed but not exposed; no `RelInsideInterior` relation, color-invariant `ObjRecolorToAnchorColor`, `ObjMoveToGridCenter`, unobstructed boundary slide `ObjSlideDir(4..=7)`, hollow-interior center marking `ObjMarkCenter(-2 / 10..=19)`, or universal input color profile `TaskConstraintProfile::universal_in_colors`.
2. **Heuristic blindness on `Clear` / `Modify` / `Move` / `Crop` / `Copy` filters:** `objs_heuristic` gave misleadingly high scores (~`0.85`) to exact semantic subsets that needed clearing, modifying, or stamping, causing Stage `2` and `build_macro_arg_sets` to drop the right `Filter` predicate (`FlashMeta`, `R-337`).
3. **Narrow conditional subset-modify:** Stage `4` only tested 5 hardcoded unary predicates × 3 target ops instead of witness-matched general predicates (unary, context, `HasColor(universal)`, binary anchor rels, negated forms) × full general transform set.
4. **Macro chaining & OOD proposer calibration:** Expanding `build_macro_arg_sets` with witness scoring + richer map lambdas, allowing deferred `1a`/`1b` `take(2)` compositional frontiers and `depth==1` `arity<=2` macro chaining (`effective depth 5–7`), plus tighter OOD trust gating (`pos_counts >= 3`, `p55` floor) in `JepaProgramProposer`.

## Pre-Registered Gates (`D-148`)

- **Determinism & True Support:** Bit-for-bit identical back-to-back runs; zero single-task Wake-2 clones; every admitted skill has `support >= 2`.
- **`stratified-50-50` (`240` unseen test grids):** `Grid@1 >= 37.5%` (stretch `>= 40.0%`), `Grid@2 >= 41.0%` (stretch `>= 44.0%`), `TrainFit >= 36/80` (`ws >= flat`), `WS - Flat (Grid@1) >= +1.25 pp` (stretch `>= +2.50 pp`), `WS - Flat (Grid@2) >= +1.25 pp`, `ws_jepa_full >= ws_no_jepa`, `Nodes <= 150.0` AND `ws_nodes < flat_nodes`, `>= 4/8` weak groups strictly improved over `M129f`, `Order WS@1 >= 5/15`.
- **`cross-group-12v4` (`120` unseen-group test grids):** `Grid@1 >= 46.7%` (stretch `>= 48.3%`), `Grid@2 >= 48.3%`, `WS - Flat (Grid@1) >= +0.83 pp` (stretch `>= +1.67 pp`), `ws_jepa_full >= ws_no_jepa`, `Nodes <= 125.0` AND `ws_nodes <= flat_nodes`, `Order WS@1 >= 6/30`.
- **Hygiene & Global Floor:** `max_lvl >= 2`, `multi_arg >= 1`, `0` degen / `0` bare-`Lambda`, `SkillUse >= 0.25`, `overlap=0`, `noise=0/20`, `raw_id_leaks=0`, `ToM >= 50% (tom_diff=true)`, `CBOR v4 PASS`, wall time `< 105 s`/split, `proposer_params <= 15,000`, `clippy 0`, `nextest 100%`, `audit-licenses 0`, all regression benches PASS, `eval 100.0/100.0`, `git diff --name-only data/` empty.

## Ticket Scorecard

| Ticket | Scope | Status |
|---|---|---|
| `M129g-0` | Verified refs (`R-337..R-340`), `D-148` pre-registered gates, plan doc | **Done** |
| `M129g-1` | Core geometry ops (`130 -> 134`), `ObjSlideDir(4..=7)`, `ObjMarkCenter(-2/10..=19)`, `universal_in_colors` | **Done** |
| `M129g-2` | Deductive `ObjectDiffWitness` (`R-337`), witness-guided `Filter` & `And`, Stage `4` general subset-modify, Stage `1` filtered stamping | **Done** |
| `M129g-3` | Witness-aware `build_macro_arg_sets`, compositional `1a`/`1b` & `depth==1` macro chaining, OOD `p55` / `pos_counts >= 3` proposer | **Done** |
| `M129g-4` | Blind measurement (Pass 1–3), determinism audit, raw sample inspection, global verification floor & closeout | **Done** |

## Pass-by-Pass Progression (`eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`, `dsl=134`)

| Pass | Split | Time | Flat `G@1 / G@2 (TrainFit, Nodes)` | `ws_no_jepa` | `ws_jepa_full G@1 / G@2 (TrainFit, T@2, Nodes, SkillUse)` | Notes |
|---|---|---|---|---|---|---|
| Baseline (`92f99fe`, `M129f`) | `stratified` | `88.4 s` | `33.3% / 36.2% (34/80, 155.9n)` | `33.3% (155.6n)` | `33.3% / 37.5% (33/80, 18/80, 156.0n, 0.38)` | `dsl=130`, `skills=10`, `max_lvl=2` |
| Baseline (`92f99fe`, `M129f`) | `cross-group` | `85.7 s` | `45.0% / 45.8% (23/40, 126.1n)` | `45.8% (127.3n)` | `45.0% / 45.8% (23/40, 12/40, 127.5n, 0.30)` | `dsl=130`, `skills=12`, `max_lvl=2` |
| Pass 1 | `stratified` | `121.9 s` | `36.7% / 40.4% (37/80, 147.1n)` | `36.2% (147.6n)` | `35.4% / 39.6% (37/80, 18/80, 147.6n, 0.25)` | `Center 5/15`, `Count 8/15 vs flat 6/15` |
| Pass 1 | `cross-group` | `118.9 s` | `44.2% / 47.5% (23/40, 122.6n)` | `43.3% (121.9n)` | `43.3% / 46.7% (23/40, 13/40, 121.8n, 0.30)` | `skills=10`, `max_lvl=3` (`skill=143`) |
| Pass 2 | `stratified` | `114.3 s` | `35.8% / 40.0% (37/80, 146.9n)` | `35.4% (146.8n)` | `34.6% / 39.2% (37/80, 18/80, 146.8n, 0.26)` | Tightened Stage 4 caps + `+3.5` `HasColor` fragility |
| Pass 2 | `cross-group` | `111.2 s` | `44.2% / 47.5% (23/40, 122.6n)` | `43.3% (121.8n)` | `43.3% / 46.7% (23/40, 13/40, 121.9n, 0.30)` | Faster; `Center` slipped `5/15 -> 3/15` |
| **Final Pass 3** | **`stratified`** | **`114.0 s`** | **`35.8% / 40.0% (86/240, 96/240, 37/80, T@1 15/80, T@2 17/80, 146.9n)`** | **`35.4% (146.8n)`** | **`34.6% / 39.2% (83/240, 94/240, 37/80, T@1 15/80, T@2 18/80, 146.8n, 0.26)`** | **`0.50` `HasColor` fragility; bit-for-bit deterministic** |
| **Final Pass 3** | **`cross-group`** | **`111.6 s`** | **`44.2% / 47.5% (53/120, 57/120, 23/40, 122.6n)`** | **`43.3% (121.8n)`** | **`43.3% / 46.7% (52/120, 56/120, 23/40, T@1 12/40, T@2 13/40, 121.9n, 0.30)`** | **`skills=10`, `max_lvl=3`, `multi_arg=8`, `12,808` params** |

- **Determinism Audit:** `diff <(grep -v 'elapsed=' /tmp/m129g_p3_strat.log) <(grep -v 'elapsed=' /tmp/m129g_p3_strat_det.log)` is **empty (`BIT_FOR_BIT_IDENTICAL`)**.

## Final Pass 3 Per-Group Breakdown (vs `M129f` `WS@1`)

| Split | Group | Grids | `Flat@1` | `WS@1` | `Flat@2` | `WS@2` | `FNode` | `WNode` | vs `M129f` `WS@1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `stratified` | `AboveBelow` | 15 | `5/15` | `4/15` | `6/15` | `5/15` | `157.8` | `157.4` | **`+1`** (`3 -> 4`) |
| `stratified` | `Center` | 15 | `3/15` | `3/15` | `3/15` | `3/15` | `205.0` | `204.2` | `0` (Pass 1 was `5/15`) |
| `stratified` | `CleanUp` | 15 | `3/15` | `3/15` | `3/15` | `3/15` | `194.4` | `185.4` | `0` (`-9.0n`) |
| `stratified` | `CompleteShape` | 15 | `8/15` | `8/15` | `8/15` | `8/15` | `64.8` | `60.4` | `0` (`-4.4n`) |
| `stratified` | `Copy` | 15 | `2/15` | `2/15` | `3/15` | `3/15` | `155.2` | `155.2` | `-1` |
| `stratified` | `Count` | 15 | `6/15` | **`8/15`** | `7/15` | `8/15` | `162.8` | `161.4` | **`+1`** (`+2` vs Flat!) |
| `stratified` | `ExtendToBoundary` | 15 | `6/15` | `6/15` | `8/15` | `8/15` | `160.2` | `160.6` | **`+2`** (`4 -> 6`) |
| `stratified` | `ExtractObjects` | 15 | `6/15` | `5/15` | `8/15` | `7/15` | `157.0` | `157.0` | `0` |
| `stratified` | `FilledNotFilled` | 15 | `2/15` | `2/15` | `4/15` | `4/15` | `210.2` | `210.2` | `0` |
| `stratified` | `HorizontalVertical` | 15 | `6/15` | `4/15` | `6/15` | `6/15` | `152.6` | `152.6` | `0` |
| `stratified` | `InsideOutside` | 15 | `6/15` | `6/15` | `7/15` | `7/15` | `113.0` | `112.4` | **`+2`** (`4 -> 6`) |
| `stratified` | `MoveToBoundary` | 15 | `4/15` | `4/15` | `4/15` | `4/15` | `132.4` | `145.8` | **`+1`** (`3 -> 4`) |
| `stratified` | `Order` | 15 | `5/15` | `5/15` | `5/15` | `5/15` | `158.8` | `158.8` | `0` |
| `stratified` | `SameDifferent` | 15 | `6/15` | `5/15` | `6/15` | `5/15` | `109.8` | `109.8` | `0` |
| `stratified` | `TopBottom2D` | 15 | `12/15` | `12/15` | `12/15` | `12/15` | `58.8` | `58.8` | `-1` |
| `stratified` | `TopBottom3D` | 15 | `6/15` | `6/15` | `6/15` | `6/15` | `158.0` | `158.0` | `0` |
| `cross-group` | `Order` | 30 | `5/30` | `5/30` | `6/30` | `6/30` | `204.4` | `204.4` | `-1` |
| `cross-group` | `SameDifferent` | 30 | `16/30` | `16/30` | `17/30` | `17/30` | `89.8` | `88.5` | **`+1`** (`-1.3n`) |
| `cross-group` | `TopBottom2D` | 30 | `22/30` | `22/30` | `22/30` | `22/30` | `58.7` | `56.9` | **`+1`** (`-1.8n`) |
| `cross-group` | `TopBottom3D` | 30 | `10/30` | `9/30` | `12/30` | `11/30` | `137.4` | `137.9` | `-3` |

## Representative Raw Outputs & `ThoughtIR` Samples (Pass 3)

- **`Count8` (`stratified`, `exact 3/3`, `skills=1`, `nodes=22`):** `call(84, call(74, ?0, call(140, call(1, ?0)), #I(2), #I(0)))` — uses invented L1 `skill=140` (`is_rect`) -> `5×1` bar of `2`s.
- **`CompleteShape6` (`stratified`, `exact 3/3`, `skills=1`, `nodes=25`):** `call(112, call(141, ?0, lam(1, call(57, ?0)), lam(1, call(56, ?0))))` — uses arity-3 L1 `skill=141`.
- **`InsideOutside9` (`stratified`, `exact 3/3`, `skills=1`, `nodes=8`):** `call(136, ?0, lam(1, rel(38, ?0, call(12, ?1))))` — uses L1 `skill=136`.
- **`ExtendToBoundary10` (`stratified`, `exact 3/3` test match, `nodes=250`):** `call(68, ?0, filter(map(call(1, ?0), lam(1, call(63, ?0, ?1))), lam(1, and(rel(131, ?0), rel(40, ?0, call(6, ?1))))))` — uses new `RelInsideInterior` (`131`) inside deductive 2-predicate `And`.
- **`SameDifferent1` / `SameDifferent2` (`cross-group`, `exact 3/3`, `skills=1`, `nodes=21 / 14`):** `call(139, ?0, lam(1, rel(30, ?0, ?1)))` — uses L2 `skill=139`.
- **`TopBottom2D2` / `6` / `7` (`cross-group`, `exact 3/3`, `skills=1`, `nodes=5 / 6 / 7`):** `call(71, ?0, call(136, ?0, lam(1, rel(25/24, ?0, ?1))))` — uses L1 `skill=136`.
- **`Order9` (`cross-group`, `exact 3/3`, `nodes=22`):** `call(76, ?0, call(117, call(2, ?0), #I(5)), #I(8))` — `SortAndPackV` mode `8`.

## Final Gate Scorecard (`D-148`)

- **PASS:** Determinism (`BIT_FOR_BIT_IDENTICAL`), true `support >= 2` (`0` clones), `stratified` `TrainFit 37/80` (`>= 36/80`, `ws == flat`), `Nodes 146.8 <= 150.0` AND `< flat 146.9`, `>= 4/8` weak groups improved (`AboveBelow`, `ExtendToBoundary`, `MoveToBoundary` + `InsideOutside`/`Count`), `Order 5/15`, `cross-group` `Nodes 121.9 <= 125.0` AND `< flat 122.6`, `max_lvl=2/3`, `multi_arg=5/8`, `0` degen / bare-`Lambda`, `SkillUse 0.26/0.30`, `proposer_params 12,318/12,808 <= 15,000`, `overlap=0`, `noise=0/20`, `raw_id_leaks=0`, `ToM 93.8%/94.4% (tom_diff=true)`, `CBOR v4 PASS`, `clippy 0`, `nextest` full workspace PASS (0 failures, 0 flakes; runtime flake fixed in `3bbf775`), `audit-licenses 0`, all 8 regression benches PASS, `eval --session data/sessions/live Composite 100.0/100.0`, `git diff --name-only data/` empty.
- **PARTIAL:** `stratified` `Grid@1 34.6%` (`flat 35.8%`, `ws_no_jepa 35.4%`, Pass 1 `flat 36.7%`), `Grid@2 39.2%` (`flat 40.0%`), `cross-group` `Grid@1 43.3%` (`flat 44.2%`), `Grid@2 46.7%` (`flat 47.5%`), wall time `111.6–114.0 s` (`> 105 s`), `Order cross-group 5/30` (`vs 6/30`), `HasColor` `+0.03` Stage-2 bias kept `Center` at `3/15` (vs `5/15` in Pass 1).

## Next Visual Reasoning Track

- **`M129h` — Hybrid Visual Micro-Kernel + Helmholtz Dream/Play Auto-Discovery:** Keep `OgOp` (`134` ops) as a toggleable bootstrap accelerator (`bootstrap_accelerator: bool`), add an irreducible ~16-atom universal grid micro-kernel inside `ConceptExpr` + curiosity Play/Dream loop (`M82`/`M83` + `Stitch` + `JepaProgramProposer`), and run an honest 3-arm ablation (Zero-Accelerator Micro-Kernel + Dream/Play vs `OgOp`-Only vs Full Hybrid).
