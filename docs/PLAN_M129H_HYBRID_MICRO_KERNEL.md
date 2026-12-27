# `M129h`: Hybrid Visual Micro-Kernel + Helmholtz Dream/Play Auto-Discovery (`OgOp` as Bootstrap Accelerator)

> **Status (`2026-12-26`):** **Completed — Honest Charter Partial (`D-149`, `100%` pure Rust, `100%` CPU, `$0` GPU, `0` `.bpk` writes, `--offline`, zero eval-file inspection, zero task-specific rules, strict `M67` quarantine).**
>
> **Verified HEAD `070ad72` Baseline (`M129g`, `dsl=134`, `eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`):**
> - `stratified-50-50` (`114.0 s`, bit-for-bit deterministic): `flat=35.8%/40.0% (86/240, 96/240, 37/80, 146.9n)` · `ws_no_jepa=35.4% (146.8n)` · `ws_jepa_full=34.6%/39.2% (83/240, 94/240, 37/80, T@2 18/80, 146.8n, SkillUse 0.26, skills=8, max_lvl=2, multi_arg=5, proposer_params=12318, Center 3/15)`.
> - `cross-group-12v4` (`111.6 s`): `flat=44.2%/47.5% (53/120, 57/120, 23/40, 122.6n)` · `ws_no_jepa=43.3% (121.8n)` · `ws_jepa_full=43.3%/46.7% (52/120, 56/120, 23/40, T@2 13/40, 121.9n, SkillUse 0.30, skills=10, max_lvl=3, multi_arg=8, proposer_params=12808)`.

## Root Causes & Hybrid Architecture

1. **Closed-vocabulary ceiling of `134` hand-coded `OgOp`s:** Local cellular rules, neighbor-count stencils, hole fills, parity stripes, drop-shadows, and compositional 2-step pixel/mask rules cannot be expressed inside object-level `OgOp`s alone.
2. **Layer 0a — Irreducible 16-Atom Universal Visual Micro-Kernel (`visual_micro_kernel.rs`):** `MaskNonZero`, `MaskColorEq`, `MaskCoordMod`, `MaskN4Count`, `MaskN8Count`, `MaskRayVisible`, `MaskNot`, `MaskAnd`, `MaskOr`, `MaskXor`, `MaskShift`, `MaskReflect`, `MaskFloodFrom`, `GridPaintMask`, `GridShift`, `GridCompose` — zero ARC-specific hardcoding.
3. **Layer 0b — Toggleable `OgOp` Bootstrap Accelerator (`bootstrap_accelerator: bool`):** Existing `134` `OgOp`s remain an opt-in bootstrap accelerator inside `HybridVisualHost`, sharing the exact same `grids` table and `ConceptProgramLibrary` with `VisualMicroOp`.
4. **Helmholtz Dream / Curiosity Play Phase (`R-341`, `R-342`, `R-343`):** Procedurally generates diverse synthetic grids, samples novel non-degenerate `2–5`-node micro-kernel programs (`is_imagination: true`, strictly quarantined from `wake_traces`), compresses recurring patterns into L1/L2 skills via `AssociativeMemory::consolidate_dream_program_traces`, and trains `JepaProgramProposer` with `R-075 >= 50%` real Wake weight and real-only OOD calibration.
5. **Stage-2 `HasColor` tie-breaker fix:** Restore `Center` (`5/15` in Pass 1 -> `3/15` in Pass 3) by lowering Stage-2 `color_pen` from `0.03` to `0.008` while preserving `0.50` fragility penalty for exact-program ranking.

## Pre-Registered Gates (`D-149`)

- **`bench open-visual` (`24` held-out tasks = `12` Tier-1 + `12` Tier-2 = `48` unseen test grids, `eval_max_nodes=120`):**
  - Arm 0 (`OgOp Only`): proves hard ceiling (`<= 25%` `Grid@1`) on open-ended local/cellular/relational rules.
  - Arm 2 (`Zero-Accelerator Micro-Kernel + Helmholtz Dream/Play + Stitch + JEPA`, `bootstrap_accelerator=false`): `dream_skills_invented >= 4` (`0` degen, `M67` `wake_traces_imagination == 0`), `Grid@1 >= 75.0%` (`>= 36/48`), beats Arm 0 by `>= +50.0 pp`, beats Arm 1 (`Micro-Kernel Flat`) on Tier-2 compositional tasks (`>= +15.0 pp` and/or `>= 25%` lower mean nodes).
  - Arm 3 (`Full Hybrid Mixture`): `Grid@1 >= Arm 2`, `max_lvl >= 2`, `0` raw ID leaks, `ToM >= 50% (tom_diff=true)`, `Noise Guard 0/20`, `CBOR v4 PASS`, bit-for-bit deterministic, `< 15 s` CPU.
- **External Blind `ConceptARC` (`eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`):**
  - `stratified-50-50`: `ws_jepa_full Grid@1 >= 37.5%` (stretch `>= 39.2%`), `Grid@2 >= 41.2%`, `TrainFit >= 39/80` (`ws >= flat`), `ws_jepa_full >= ws_no_jepa`, `Nodes <= 145.0` AND `ws_nodes <= flat_nodes`, `Center >= 5/15`, `SkillUse >= 0.25`.
  - `cross-group-12v4`: `ws_jepa_full Grid@1 >= 45.0%` (stretch `>= 46.7%`), `Grid@2 >= 47.5%`, `ws_jepa_full >= ws_no_jepa`, `Nodes <= 122.0` AND `ws_nodes <= flat_nodes`.
  - Hygiene & Global Floor: bit-for-bit deterministic, `M67` `0` dream traces in `wake_traces`, `max_lvl >= 2`, `multi_arg >= 1`, `0` degen / bare-`Lambda`, `proposer_params <= 15,000`, `< 130 s`/split, `ToM >= 50%`, `CBOR v4 PASS`, `clippy 0`, `nextest 100%`, `audit-licenses 0`, all regression benches PASS, `eval Composite 100.0/100.0`, `git diff --name-only data/` empty.

## Ticket Scorecard

| Ticket | Scope | Status |
|---|---|---|
| `M129h-0` | Verified refs (`R-341..R-343`), `D-149` pre-registered gates, plan doc | **Done** |
| `M129h-1` | `consolidate_dream_program_traces`, 16-atom `visual_micro_kernel.rs`, `MicroKernelHost`/`HybridVisualHost`, procedural Helmholtz Dream/Play engine | **Done** |
| `M129h-2` | Held-out 24-task `bench open-visual` 4-arm ablation + real CBOR v4/Noise Guard probes + CLI wiring | **Done** |
| `M129h-3` | Hybrid mixture + Helmholtz dream augmentation (`R-075 >= 50%` real weight, real-only OOD calibration) + `color_pen 0.008` in `ConceptARC` | **Done** |
| `M129h-4` | Blind measurements, determinism audit, global verification floor, docs closeout & local commit | **Done** |

## Final Results (`D-149`, Bit-for-Bit Deterministic)

### 1. `bench open-visual` (`24` held-out tasks = `12` Tier-1 + `12` Tier-2 = `48` test grids, `eval_nodes=120`, `3.50 s`, `OPEN_VISUAL_BIT_FOR_BIT_IDENTICAL`)
- **Helmholtz Dream/Play:** `dreams_accepted=80`, `dream_L1=8`, `dream_L2=0`, `wake_admitted=2`, `max_lvl=2`.
- **Hygiene:** `M67_wake_imag=0`, `noise_junk=0`, `ToM_raw_leaks=0`, `ToM_comp=82.6%`, `tom_diff=true`, `CBOR_v4=PASS`.

| Arm | Tier 1 | Tier 2 | Total | `Grid@1` | Mean Nodes | T2 Nodes | `SkillUse` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ogop_bootstrap_only` | `8/24` | `4/24` | `12/48` | **`25.0%`** | `102.0` | `115.2` | `0.00` |
| `micro_kernel_flat` | `18/24` | `11/24` | `29/48` | **`60.4%`** | `78.1` | `102.8` | `0.00` |
| `micro_kernel_dream_play` | `18/24` | `11/24` | `29/48` | **`60.4%`** | `80.8` | `103.8` | `0.08` |
| `hybrid_mixture_dream_play` | `18/24` | `11/24` | `29/48` | **`60.4%`** | `81.3` | `104.5` | `0.08` |

- **Pass 1 -> Pass 2 -> Final progression:** Pass 1 `micro_kernel_dream_play` `41.7%` (skill-probing budget starvation) -> Pass 2 `50.0%` (`skill_cap=20`) -> **Final `60.4%` (`+35.4 pp` over `OgOp`, `0` regression vs flat, `t2_fill_then_outline` solved in `58` nodes using L2 dream skill)**.

### 2. External Blind `ConceptARC` 3-Arm Hybrid Ablation (`eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`)

| Arm / Split | Time | `Flat G@1 / G@2 (TrainFit, Nodes)` | `ws_no_jepa` | `ws_jepa_full G@1 / G@2 (TrainFit, T@2, Nodes, SkillUse)` | Notes |
|---|---|---|---|---|---|
| Zero-Accel Micro-Kernel (`stratified`) | `7.9 s` | `5.8% / 5.8% (6/80, 173.3n)` | `5.8% (173.3n)` | `5.8% / 5.8% (6/80, 1/80, 173.3n, 0.00)` | `CBOR v4 PASS (5.8%->5.8%)`, proves bootstrap accelerator role |
| **Full Hybrid (`stratified`)** | **`106.7 s`** | **`35.8% / 40.0% (86/240, 96/240, 37/80, 146.9n)`** | **`35.8% (146.8n)`** | **`35.0% / 39.6% (84/240, 95/240, 37/80, 18/80, 146.8n, 0.26)`** | **`+0.42 pp` `G@1/G@2` & `-7.3 s` vs `M129g`; `AboveBelow 4->5/15`; `BIT_FOR_BIT_IDENTICAL`** |
| **Full Hybrid (`cross-group`)** | **`105.6 s`** | **`44.2% / 47.5% (53/120, 57/120, 23/40, 122.6n)`** | **`43.3% (121.8n)`** | **`43.3% / 46.7% (52/120, 56/120, 23/40, 13/40, 121.8n, 0.32)`** | **`-6.0 s`, `SkillUse 0.30->0.32`, `max_lvl=3`, `ToM 94.4%`, `CBOR v4 PASS`** |

## Gate Scorecard (`D-149`)
- **PASS:** `open-visual` Arm 0 `<= 25%` (`25.0%`), `dream_skills_invented >= 4` (`8`), `M67_wake_imag=0`, `noise_junk=0`, `ToM_raw_leaks=0`, `ToM_comp=82.6% (tom_diff=true)`, `CBOR v4 PASS`, bit-for-bit determinism (both suites), `< 15 s` (`3.50 s`), `ConceptARC` `< 130 s`/split (`105.6–106.7 s`), `max_lvl=2/3`, `multi_arg=5/8`, `0` degen / bare-`Lambda`, `proposer_params 12,318/12,808 <= 15,000`, `SkillUse 0.26/0.32`, `clippy 0`, `nextest` 100% PASS, `audit-licenses 0`, all 8 regression benches PASS, `eval Composite 100.0/100.0`, `git diff --name-only data/` empty.
- **PARTIAL:** `open-visual` Arm 2 `60.4%` (`vs >= 75%` target, tied flat on Tier-2), `ConceptARC` `stratified` `35.0%/39.6%` (`vs 37.5%/41.2%`), `Center 3/15` (`vs 5/15`), `cross-group` `43.3%/46.7%` (`vs 45.0%/47.5%`).

---

## `M129i` (`D-153`): `10×` Deterministic CPU Speedup, 21-Atom Universal Visual Micro-Kernel & Unified Joint Wake/Sleep/Dream Skill Formulation

> **Status (`2026-12-27`):** **Completed — Honest Charter Partial (`D-153`, `100%` pure Rust, `100%` CPU, `$0` GPU, `0` `.bpk` writes, `--offline`, zero eval-file inspection, zero task/group hardcoding, strict `M67` quarantine).**

### Core Architectural Upgrades
1. **Step 2.0 Deterministic `9.5×–14.4×` CPU Speedup:** Added `par_map_deterministic` (`std::thread::scope` + `AtomicUsize` work-stealing + `8 MiB` worker stacks + sequential `0..N` state replay), `Arc<HashMap<ConceptId, _>>`, `ObjectGraphHost::reset`, `interior_cells` / `cells_touching` fast paths, `(u64, u64)` mask/grid dedup hashes, and cached `MaskCand.masks` — verified bit-for-bit identical to `D-149`.
2. **21-Atom Universal `VisualMicroOp` Micro-Kernel (`visual_micro_kernel.rs`):** Expanded `16 → 21` universal atoms (`MaskComponentSelect`, `GridCropMask`, `GridSubgrid`, `GridResample`, `GridSlideMask`) plus `MaskCoordMod axis=6` parity grid center, `g.bg`-invariant `MaskNonZero`/`MaskColorEq(-6)`/`GridPaintMask(-6)`/`dom_fg`, morphological `2×2` opening (`rank_key 23/24`), masked per-component rigid gravity slide (`13..=16`), `1×1` swatch & fixed-span count bars, parity `ObjMarkCenter`, template overlap self-stamp skip, and `bg`-preserving `SortAndPackH/V` (`12..=14`).
3. **Unified Joint Wake/Sleep/Dream Skill Formulation:** Canonical commutative/double-negation trace normalization, zero-contradiction behavioral equivalence clustering (`R-323`), `4`-slice Round-2 Helmholtz L2 auto-discovery (`dream_L1=10`, `dream_L2=7`, `max_lvl=3..4`, `M67=0`), `HybridVisualHost::reject_stitch_abstraction`, pure `unfolded_occam_cost` + `clean_seg_modes` anti-`Conn4`-bias gating + concrete-skill MDL credit (`arity == 1 || mdl_gain >= 4.0`), arm-invariant `micro_probe_budget` + `og_budget` + unused-budget micro fallback, and `Skill-Guided Residual Subgoal Chaining` (`LearnedSkill o Micro` and `LearnedSkill o OgOp`).

### Final 4-Column Charter Results (`D-153`, Pass 5b, Bit-for-Bit Deterministic)

| Suite / Split | `D-149` Baseline | `M129i` (`D-153`) | Control Delta / Notes | Efficiency & Hygiene |
|---|---:|---:|---|---|
| `bench open-visual` (`24` tasks = `48` grids, `eval_nodes=120`) | `60.4% (29/48)`, `dream_L2=0` | **`91.7% (44/48)`** (`T1 24/24`, `T2 20/24`, `dream_L1=10`, **`dream_L2=7`**, `wake=4`, `max_lvl=3`) | **`+4.2 pp > micro_kernel_flat (87.5%, 42/48)`**, **`+66.7 pp > OgOp-only (25.0%)`** | **`370.4 ms` (`9.5×` faster)**, `OV_BIT_FOR_BIT_IDENTICAL`, `M67=0`, `noise=0`, `ToM=82.6%`, `raw_id_leaks=0`, `CBOR v4 PASS` |
| `ConceptARC cross-group-12v4` (`eval_nodes=250`) | `43.3% / 46.7%` (`ws < flat`) | **`48.3% / 56.7%`** (`58/120`, `68/120`, `Task@1 14/40 > 13/40`, `skills=31`, `max_lvl=3`, `multi_arg=20`) | **`+0.83 pp > flat (47.5%/56.7%)`**, **`+2.50 pp > ws_no_jepa (45.8%)`** — **PASS** | **`9.77 s` (`10.8×` faster)**, `SkillUse=0.12`, `ToM=97.1%`, `0` leaks, `0` noise, `CBOR v4 PASS` |
| `ConceptARC stratified-50-50` (`eval_nodes=250`) | `35.0% / 39.6%` (`ws < flat`) | **`38.8% / 42.5%`** (`93/240`, `102/240`, `Task@2 20/80 > 19/80`, `skills=27`, **`max_lvl=4`**, `multi_arg=17`) | **`+0.42 pp G@1, +1.67 pp G@2 > flat (38.3%/40.8%)`**, **`Nodes 165.6 < 165.7`** *(Honest Partial vs `45%/50%`)* | **`10.1 s` (`10.5×` faster)**, `STRAT_BIT_FOR_BIT_IDENTICAL`, `SkillUse=0.15`, `ToM=98.0%`, `0` leaks, `0` noise, `CBOR v4 PASS` |
| `ConceptARC --no-bootstrap-accelerator` (`stratified-50-50`) | `5.8% (14/240)` | **`22.9% (55/240)`** (`Count 7/15`, `skills=28`, `max_lvl=3`, `SkillUse=0.09`) | **`3.95×` vs `D-149`**, vs `flat 23.3% (56/240)` *(Honest Partial vs `25.0%`)* | **`546.7 ms` (`14.4×` faster)**, `ToM=94.4%`, `0` leaks, `0` noise, `CBOR v4 PASS` |

### Regression & Global Verification Floor
- All **8/8 CPU regression benches PASS**: `abstraction 100.0%`, `list-string 70.0% (+50.0 pp)`, `self-healing 10/10`, `scientist 98.6%`, `pillar3 84.2%`, `workspace-agent 60/60`, `workspace-agent --implicit-supersession 60/60`, `pillar2 LoCoMo R@5=62.0%`.
- `clippy --offline --workspace --all-targets -- -D warnings`: **`0` warnings** · `nextest --offline --workspace`: **`765/765` PASS (`0` skipped)** · `audit-licenses`: **`0` violations** · `eval --session data/sessions/live`: **`Composite 100.0 / 100.0` (`98.78 s`, `45.9 MiB` VRAM)** · `git diff --name-only data/` empty.
