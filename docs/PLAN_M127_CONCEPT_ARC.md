# `M127`: Pillar 1 External Fluid Abstraction — `ConceptARC` Sleep-Transfer Benchmark (`100%` CPU, `$0` GPU)

> **Charter Alignment ([EVAL_CHARTER.md](EVAL_CHARTER.md), Pillar 1):**
> Internal synthetic suites (`bench abstraction`, `M125-3..6`) verify regression stability, never standalone proof of general fluid intelligence. `M127` evaluates `neuroaxis`'s **Wake-Sleep MDL concept invention (`M125`)** on the strictly held-out, third-party **`ConceptARC`** benchmark (Moskvichev, Odouard & Mitchell, *TMLR 2023*, `R-287`) — zero memorization, zero LLM scoring, 100% CPU, `$0` GPU.

---

## 1. Upstream Licence & Provenance Audit

| Field | Verified Value |
|---|---|
| Upstream Repo | `https://github.com/victorvikram/ConceptARC` |
| Pinned Commit | `0e67da6af879e4bad3d7cd3c196e8d551b445725` (`2026-02-10T16:07:13Z`) |
| Archive | `92,411` bytes (`tar.gz`), fetched in pure Rust via `cargo xtask fetch-concept-arc` |
| Licence | **MIT License** (`Copyright (c) 2024 Victor Vikram Odouard`, SPDX `MIT`) → **Permissive (eval-only)** |
| Local Path | `data/eval/concept_arc/` (`corpus/` + `LICENSE` + `README.md` + `ATTRIBUTION.json`) |
| Corpus Size | `16` concept groups × `10` tasks = **`160` tasks**, **`480` test grids** (`1..=25` dims, colors `0..=9`) |
| Excluded | `MinimalTasks/` (`16` human attention-check tasks excluded by authors), `editor/`, `data.xlsx` |
| Licence Audit | `cargo xtask audit-licenses` → **PASS (`0` violations)** |
| Hygiene | Strictly eval-only; never ingested into `data/train/`. `synthesize_grid_program` accepts ONLY `&[GridPair]` from `task.train` (type-level isolation from `task.test`). |

---

## 2. Step-0 Baseline — 4-Column Evaluation Charter Scorecard

Measured via `neuroaxis-cli bench concept-arc --show-samples --json data/baselines/m127_step0_concept_arc.json` (`suite=m127-concept-arc-v1`, `dsl=32` parameterless primitives, `wake_max_nodes=500`, `eval_max_nodes=250`, `max_depth=4`, `seed=127`). Baseline JSON locked at [`data/baselines/m127_step0_concept_arc.json`](../data/baselines/m127_step0_concept_arc.json).

### 2.1 Primary Split (`stratified-50-50`: `80` wake / `80` unseen eval = `240` test grids)

| External Blind Score | Ablation Control Delta (`wake_sleep_mdl` vs. `flat_zero_sleep`) | Raw `ThoughtIR` & Grid Outputs (Zero LLM) | Efficiency Cost |
|---|---|---|---|
| **Flat zero-sleep:** `Grid@1` **`17.5% (42/240)`**, `Grid@2` **`17.9% (43/240)`**, `Task@1` `5/80`, `TrainFit` `12/80` · **Wake-Sleep MDL:** `Grid@1` **`17.5% (42/240)`**, `Grid@2` **`18.3% (44/240)`**, `Task@1` `4/80`, `TrainFit` `14/80` *(vs. human `~90–97%` reference, `R-287`)* | `Grid@1` **`+0.00 pp`** · `Grid@2` **`+0.42 pp`** · `TrainFit` **`+2` tasks** · `Nodes` **`223.1 -> 214.6 (-3.8%)`** · `SkillUse` `0.00 -> 0.41` · `skills=8`, **`max_abstraction_level=2`** *(Wake 1: `21`, Sleep 1: `+1`, Wake 2: `21`, Sleep 2: `+7`)* | **Brain-only `ThoughtIR`:** **`0` raw unnamed `#id` leaks** (`80/80` audited), organic L2 ToM probe **PASS** (`pre=6 -> inf=1 / uninf=6`, **`83.3%` compression**, `tom_diff=true`). **Noise:** **`0/20` junk**. **CBOR v4:** **PASS** (`8->8`, `lvl 2->2`, `17.5%->17.5%`). **Contamination:** **`0` overlap**. | `100%` CPU, **`$0` GPU**, `0` `.bpk` writes, **`28.3 s`** total wall-clock |

### 2.2 Secondary Diagnostic Split (`cross-group-12v4`: `120` wake / `40` unseen-group eval = `120` test grids)

| Arm | `TrainFit` | `Task@1` | `Task@2` | `Grid@1` | `Grid@2` | Mean Nodes | `SkillUse` | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat_zero_sleep` | `11/40` | `3/40` | `3/40` | **`21.7% (26/120)`** | **`24.2% (29/120)`** | `210.9` | `0.00` | `—` |
| `wake_sleep_mdl` (`8` skills, `max_lvl=2`) | `10/40` | **`4/40`** | **`4/40`** | `19.2% (23/120)` (`-2.50 pp`) | `23.3% (28/120)` (`-0.83 pp`) | **`204.6` (`-3.0%`)** | `0.73` | `29.8 s` |

- Wake 1 -> Wake 2 **gained `+4` tasks on the wake split** (`wake1_exact=22 -> sleep1_admitted=2 -> wake2_exact=26 -> sleep2_admitted=6`), and all 4 hygiene probes passed (`overlap=0`, `noise=0/20`, `raw_id_leaks=0`, `ToM comp=83.3%`, `CBOR v4 PASS`).

---

## 3. Complete 16-Group Step-0 Breakdown (`stratified-50-50`)

| Concept Group | Test Grids | `Flat@1` | `WS@1` | `Flat@2` | `WS@2` | `FNode` | `WNode` | Step-0 Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `AboveBelow` | 15 | 2/15 | **3/15** | 2/15 | **3/15** | 250.0 | 250.0 | Partial win; needs relative spatial predicates (`above`/`below` anchor object) |
| `Center` | 15 | 0/15 | 0/15 | 0/15 | 0/15 | 250.0 | 250.0 | Missing center-point / symmetry-axis / bbox-midpoint primitives |
| `CleanUp` | 15 | 1/15 | 1/15 | 2/15 | 1/15 | 250.0 | **206.6** | Node speedup (`-17.4%`); needs connected-noise / majority-color filtering |
| `CompleteShape` | 15 | 6/15 | 6/15 | 6/15 | 6/15 | 101.8 | 101.6 | Strongest baseline group (`40.0%`) |
| `Copy` | 15 | 2/15 | 2/15 | 2/15 | 2/15 | 152.0 | 152.0 | Needs parameterized copy/stamp/translate-by-anchor ops |
| `Count` | 15 | 4/15 | 3/15 | 4/15 | 4/15 | 250.0 | 250.0 | Hit by spurious `count objects row -> extract interior` macro overhead |
| `ExtendToBoundary` | 15 | 0/15 | **1/15** | 0/15 | **1/15** | 250.0 | 250.0 | Needs directional raycast / color-preserving extension |
| `ExtractObjects` | 15 | 7/15 | 7/15 | 7/15 | 7/15 | 162.0 | 164.6 | **Hero organic L2 transfer** (`ExtractObjects9` solved 3/3 grids in `4` nodes!) |
| `FilledNotFilled` | 15 | 3/15 | 3/15 | 3/15 | 3/15 | 250.0 | 250.0 | Needs explicit object-predicate filter (`is_filled` / `has_hole`) |
| `HorizontalVertical` | 15 | 0/15 | 0/15 | 0/15 | 0/15 | 250.0 | 250.0 | Needs line-orientation / aspect-ratio (`height > width`) selector |
| `InsideOutside` | 15 | 3/15 | **5/15** | 3/15 | **5/15** | 250.0 | **154.4** | **Strongest Wake-Sleep win** (`+2` grids, **`-38.2%` nodes**!) |
| `MoveToBoundary` | 15 | 1/15 | 1/15 | 1/15 | 1/15 | 250.0 | 250.0 | Needs rigid object translation (current `GravityDown` scatters pixels) |
| `Order` | 15 | 0/15 | 0/15 | 0/15 | **1/15** | 250.0 | 250.0 | Needs object sorting (`sort_by_area`/`color`) & re-layout |
| `SameDifferent` | 15 | 1/15 | 1/15 | 1/15 | 1/15 | 250.0 | 250.0 | Needs shape/color equivalence & odd-one-out selection |
| `TopBottom2D` | 15 | 5/15 | 4/15 | 5/15 | 4/15 | 153.6 | 153.8 | Macro branching noise pushed 1 task past `250` nodes |
| `TopBottom3D` | 15 | 7/15 | 5/15 | 7/15 | 5/15 | 250.0 | 250.0 | Needs occlusion/depth layering + recognition-guided macro gating |

---

## 4. Organically Invented `ConceptId`s & Representative Raw Samples Inspected

### 4.1 Invented `ConceptId` Library (`stratified-50-50`, `8` skills, `max_lvl=2`)
- `skill=2` (`cid=35`, `lvl=1`, `ΔMDL=2.0`): `(unfold :level 1 "fill bounding box" "mask original")` — genuinely reusable **masked bbox extraction** motif (drove `InsideOutside` `3/15 -> 5/15` & `-38.2%` nodes!).
- `skill=5` (`cid=38`, `lvl=2`, `ΔMDL=1.0`): `(unfold :level 2 "keep dominant color" (unfold :level 1 "fill bounding box" "mask original") "keep rarest color")` — **organic Level-2 composition** reused by `ExtractObjects9` to solve 3/3 unseen test grids in just **4 nodes**!
- `skill=3` (`cid=36`, `lvl=1`, `ΔMDL=2.0`): `fill bounding box -> extract outline`.
- **Spurious/degenerate macros caught by raw inspection:**
  - `skill=4` (`cid=37`, `lvl=1`, `ΔMDL=1.0`): `gravity down -> count objects row -> extract interior`
  - `skill=8` (`cid=41`, `lvl=1`, `ΔMDL=1.0`): `extract interior -> count objects row -> count objects row`
  - These appear to compress coincidental **degenerate/empty-grid** chains (`extract interior` on a `1×N` bar always empties the grid).

### 4.2 Representative Raw `ThoughtIR` & Grid Outputs
- **`ExtractObjects9` (`s1=true, s2=true, train_exact=true, skills=1, nodes=4, matches=[true, true, true]`):**
  - `ThoughtIR`: `(thought :v 1 :act describe-plan :lang "en" :tone "neutral" (seq (unfold :level 2 "keep dominant color" (unfold :level 1 "fill bounding box" "mask original") "keep rarest color") "crop foreground"))`
  - Exact `4×5` match on `test[0]` (`77777 / 77.77 / 7...7 / 77777`).
- **`InsideOutside9` (`s1=true, s2=true, train_exact=true, skills=1, nodes=9, matches=[true, true, true]`):**
  - `ThoughtIR`: `(thought :v 1 :act describe-plan :lang "en" :tone "neutral" (seq "keep dominant color" (unfold :level 1 "fill bounding box" "mask original")))`
  - Exact `14×6` match on `test[0]`.
- **`TopBottom3D9` (`s1=true, s2=true, train_exact=false, nodes=250, matches=[true, true, true]`):**
  - Correctly emitted **`abstain`** in `ThoughtIR` (`(epistemic :known false :uncertainty 0.85 :gap "no exact program found on train demos")`) because it was a non-exact fallback that happened to match `test` — demonstrating honest calibrated epistemic reporting!

---

## 5. Honest Step-0 Diagnosis & Counterpoint Literature

Three concrete bottlenecks explain why `wake_sleep_mdl` sits at `17.5% Grid@1 / 18.3% Grid@2` (`+0.42 pp` over `flat_zero_sleep`, `-3.8%` nodes) instead of showing large positive sleep transfer:
1. **Degenerate macro admission (no semantic non-emptiness / utility gate):** Coincidental empty-grid chains (`count objects row -> extract interior`) pass `ΔMDL > 0` purely on trace syntax, confirming **Grand et al. 2023 (`LILO`, `R-289`)** counterpoint that pure syntactic compression can mint non-transferable idioms.
2. **Parameterless 32-op fixed DSL ceiling (`TrainFit = 12–14/80`):** As documented in **Moskvichev et al. (`TMLR 2023`, `R-287`)**, **Chollet 2019 (`R-288`)**, and **Alford 2021 / Shi et al. (`LambdaBeam 2023`, `R-289`)**, fixed parameterless visual DSLs stall on spatial relations, rigid object movement, sorting, orientation, and color mapping (`Center`, `HorizontalVertical`, `Order`, `ExtendToBoundary`, `MoveToBoundary` all `0–1/15`).
3. **Unguided macro expansion hurts unrelated tasks:** Expanding all `8` macros at every node before primitives burns search budget on `TopBottom3D`, `TopBottom2D`, `Count`, and `SameDifferent` (driving `cross-group-12v4` `Grid@1` down `-2.50 pp`). `M125-6`'s `512d` goal-delta neural recognition guidance is not yet wired into the grid synthesizer!

---

## 6. Improvement Roadmap & Pre-Registered Gates (`M127-1..4` — Folded into `M128`)

> **Replan Decision (`2026-12-26`):** `M127` Step 0 ([`data/baselines/m127_step0_concept_arc.json`](../data/baselines/m127_step0_concept_arc.json), `17.5% Grid@1 / 18.3% Grid@2`, `cross-group 21.7% -> 19.2%`) is **locked as the frozen ConceptARC Step-0 baseline**, and **`M127-1..4` are folded/superseded directly into `M128` ([PLAN_M128_CONCEPT_PROGRAMS.md](PLAN_M128_CONCEPT_PROGRAMS.md))** to avoid building grid-only throwaway code:
> - `M127-1` (degenerate macro filter) → **`M128-2`** (4-check Semantic Admission Guard) + **`M128-3`** (5-layer self-healing / tombstones)
> - `M127-2` (`512d` grid-delta recognition) → **`M128-4`** (`JEPA-2` Role 1 Propose: `512d`/slot Top-`K` guidance)
> - `M127-3` (parameterized object/relational DSL) → **`M128-1`** (`ConceptExpr` AST + `ProgramHost` visual/object atomics)
> - `M127-4` (anti-unification & `L1 -> L2 -> L3` sleep transfer) → **`M128-2`** (pure-Rust `Stitch` subtree MDL) + **`M128-5`** (`ConceptARC` Charter validation)
>
> **All four pre-registered `ConceptARC` numeric gates below are carried forward intact as `M128`'s Domain-A gates** against frozen [`data/baselines/m127_step0_concept_arc.json`](../data/baselines/m127_step0_concept_arc.json).

| Ticket | Scope (`100%` CPU, `$0` GPU) | Pre-Registered Gate |
|---|---|---|
| `M127-1` | **Macro hygiene & degenerate-trace filter:** Reject empty/no-op/all-bg intermediate states in `Wake` trace recording; require non-trivial execution semantics + `Minton` utility pruning in Sleep | `0` degenerate empty-grid macros; `wake_sleep_mdl` **`>= flat`** on BOTH `stratified-50-50` and `cross-group-12v4` (eliminating `-2.50 pp` regression) |
| `M127-2` | **`512d` grid-delta neural recognition guidance (reusing `M125-6`):** Compute compact grid-feature `Δz = l2_norm(encode(out) - encode(in))` averaged over `train` demos; rank macros & primitives Top-`K` first with stall fallback | `>= 25%` node reduction (`Nodes <= 160`) on `stratified-50-50` with `0` `Grid@1` drop |
| `M127-3` | **Compact parameterized object/relational DSL:** Add general, non-task-hardcoded object primitives (rigid slide-to-boundary, directional raycast, sort-by-area/color, horizontal/vertical orientation filter, symmetry/mirror completion, color-map inferred from `train` demos) | `stratified-50-50` `TrainFit >= 30/80 (37.5%)`, **`Grid@1 >= 30.0%`**, **`Grid@2 >= 35.0%`**, `wake_sleep_mdl` beats `flat_zero_sleep` by **`>= +3.0 pp`** |
| `M127-4` | **Multi-example anti-unification & deeper Sleep (`L1 -> L2 -> L3`):** Cross-task parameterized subprogram compression + `cross-group-12v4` evaluation | `cross-group-12v4` positive transfer (`wake_sleep >= flat + 2.0 pp`), `0` noise junk, `0` raw ID leaks, `CBOR v4 PASS`, `eval` `100.0/100.0` |
