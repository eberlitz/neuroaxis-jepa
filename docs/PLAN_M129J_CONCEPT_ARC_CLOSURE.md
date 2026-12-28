# `M129j`: Pure-CPU ConceptARC Closure — Execution-Guided `JEPA-2` Search, Multi-Step Subgoal Factoring & Universal Relational/Ray/Symmetry Micro-Atoms

> **Status (`2026-12-28`, `D-156` Final):** **Completed — Honest Charter Partial (`25` universal micro-atoms, `max_lvl=3` on all 4 suites, `open-visual 91.7%` @ `408.4 ms, 37.6n, T2=70.3n`, `--no-bootstrap-accelerator 22.9% -> 25.4%/25.8%` [`176.4n`, `4.4×` vs `D-149`], `stratified WS 38.3%/42.9%` [`V3` peak `43.3%`, `+1.25 pp Grid@2 > flat`], `cross-group flat 48.3%/55.0%` & `WS 45.8%/52.5%` [`143.1n`]).** Full progression & Global Verification Floor in `docs/JOURNAL.md` (`D-156`).
>
> **Verified `M129i` (`0c146e0`, `D-153`) Baseline (`eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`):**
> - `bench open-visual` (`370.4 ms`, `9.5×` speedup): **`91.7% (44/48)`** vs `flat 87.5%` (`+4.2 pp`, `dream_L1=10`, `dream_L2=7`, `M67=0`, `CBOR v4 PASS`) — *already exceeds `85%` stretch*.
> - `ConceptARC cross-group-12v4` (`9.77 s`, `10.8×` speedup): **`ws_jepa_full 48.3% / 56.7%`** (`58/120`, `68/120`) vs `flat 47.5% / 56.7%` (`+0.83 pp > flat`, `+2.50 pp > ws_no_jepa 45.8%`) — *already clears `>= 48.0%`*.
> - **`ConceptARC stratified-50-50` (`10.1 s`, `10.5×` speedup — Remaining Honest Partial Gap):** `ws_jepa_full` **`38.8% / 42.5%`** (`93/240`, `102/240`, `Nodes 165.6 < 165.7 flat`) vs `flat 38.3% / 40.8%` — target **`>= 45.0%` Grid@1 / `>= 50.0%` Grid@2**.
> - **`ConceptARC --no-bootstrap-accelerator` (`546.7 ms`, `14.4×` speedup — Remaining Honest Partial Gap):** `ws_jepa_full` **`22.9% (55/240)`** (`3.95×` vs `D-149`'s `5.8%`) vs `flat 23.3% (56/240)` — target **`>= 25.0%` Grid@1** AND **`ws_jepa_full > flat`**.

---

## 1. Root Causes of the Remaining `M129i` Ceiling

1. **Open-Loop Search Horizon (`250` nodes):** `JepaProgramProposer` currently scores candidate ops only from the static task-level `(input, output)` delta. On 3–5 step compositional puzzles, once a partial expression transforms the grid, the proposer cannot re-score remaining ops conditioned on the **live intermediate residual** `(current_partial_grid, target_grid)` (`R-294` BUSTLE, `R-295` REPL, `R-327` Execution-Guided Synthesis).
2. **1-Hop Residual Chaining Only:** `M129i`'s `Skill-Guided Residual Subgoal Chaining` composes at most 1 learned skill with 1 micro/OgOp suffix (`LearnedSkill o Micro`). Depth-4 puzzles that cleanly factor into `(stage_1 -> intermediate) o (intermediate -> target)` starve before reaching depth 4 unless bidirectional witness propagation / multi-step subgoal factoring (`R-328` Duet, `R-337` FlashMeta) narrows the intermediate frontier.
3. **4 Missing Universal Visual Micro-Atoms (`21 → 25`):** In zero-accelerator mode (`--no-bootstrap-accelerator`), the `21`-atom single-grid mask kernel lacks four domain-general geometric/relational primitives: **directional ray-casting until obstacle**, **reflection/symmetry-axis detection & completion**, **minimal periodic motif/tile detection**, and **pairwise mask-to-mask spatial relation** (`above`/`below`/`adjacent`/`enclosed-by`).
4. **Shallow Dream/Play Curriculum:** Round-1/Round-2 Helmholtz dreams (`dream_L1=10`, `dream_L2=7`) synthesize mostly single-object same-dimension mask transforms, leaving multi-object relational and variable-dimension skills underrepresented in Sleep on `stratified-50-50` and `--no-bootstrap-accelerator`.

---

## 2. Four Concrete Pure-CPU Upgrades (`M129j-1` .. `M129j-4`)

| Ticket | Files | Architectural Change (Zero Task/Group Hardcoding) | Verification |
|---|---|---|---|
| **`M129j-1`** | `object_graph_synth.rs`, `visual_micro_kernel.rs` | **Closed-Loop Execution-Guided Step-by-Step `JEPA-2` Proposer (`R-294`, `R-295`, `R-327`):** Add lightweight residual-state feature extraction `encode_residual_state(cur_grid, target_grid)` (pixel diff ratio, dim delta, palette delta, foreground bbox/count delta — strictly compact `<= 15,000` total proposer params) so `JepaProgramProposer` re-ranks next ops & skills dynamically at depth `>= 1` conditioned on the live intermediate execution state, while keeping k-NN OOD trust gating (`R-329`, `R-331`) calibrated strictly on real Wake steps (`R-075 >= 50%` real weight). | Unit test confirming execution-guided value/policy beats open-loop prior on synthetic 3–4 step tasks inside `<= 250` nodes; `proposer_params <= 15,000`. |
| **`M129j-2`** | `object_graph_synth.rs`, `visual_micro_kernel.rs` | **Multi-Step Meet-in-the-Middle & Witness Subgoal Factoring (`R-328`, `R-337`):** Generalize `M129i`'s 1-hop residual chaining to bounded `2`-to-`3`-stage subgoal decomposition with observational-equivalence deduplication (`(u64, u64)` hashes) and backward output-mask witness propagation (e.g. computing exact target-only added/removed cell masks to constrain Stage-2/Stage-3 ops without expanding dead branches). | Deterministic bit-for-bit replay under `par_map_deterministic`; zero budget blowout (`eval_max_nodes = 250` unchanged across all arms). |
| **`M129j-3`** | `visual_micro_kernel.rs`, `concept_program.rs` | **4 Universal Visual Micro-Atoms (`21 → 25`, Invariant 1):** Add 4 strictly general geometric/relational atoms with clean `ThoughtIR` labels (`0` raw `#id` leaks): (1) `MaskRayCast` (extend seed cells along cardinal/diagonal rays until hitting obstacle/border), (2) `MaskSymmetryAxis` (detect/mirror across horizontal, vertical, or diagonal axes), (3) `GridPeriodicTile` (infer minimal non-trivial repeat period & complete/tile to target frame), (4) `MaskSpatialRelation` (select components of mask A satisfying universal relation `above`/`below`/`left`/`right`/`adjacent`/`inside` mask B). | Unit tests covering all 4 atoms + CBOR v4 serialization + unfolded `ThoughtIR` rendering (`0` leaks). |
| **`M129j-4`** | `visual_micro_kernel.rs`, `open_visual_bench.rs`, `visual_mind.rs` | **Multi-Object & Variable-Dimension Helmholtz Dream/Play (`R-323`, `R-341`–`R-343`):** Expand procedural `SplitMix64` Dream/Play (`is_imagination: true`, strict `M67 == 0`) with multi-object relational, ray-cast, symmetry, and variable-dimension `2–4`-step dreams filtered by novelty & behavioral equivalence (`R-323`), feeding `Stitch` L1/L2/L3 skill compression and execution-guided proposer training (preserving live `CognitiveEngine` `visual_mind.rs` parity from `M135`). | `M67` `wake_traces_imagination == 0`, `noise == 0/20`, `m135_*` live integration tests PASS, bit-for-bit identical across 2× runs. |

---

## 3. Pre-Registered 4-Column Charter Gates (`M129j`, Locked in `D-155`)

All arms share identical `eval_max_nodes = 250`, `wake_max_nodes = 500`, `max_depth = 5`, and `seed = 127` with zero held-out eval inspection:

1. **`ConceptARC stratified-50-50` (2× bit-for-bit deterministic, `<= 18 s` CPU):**
   - **`ws_jepa_full >= 45.0%` Grid@1** (`>= 108/240`) AND **`>= 50.0%` Grid@2** (`>= 120/240`),
   - Strictly **`ws_jepa_full > flat`** on Grid@1 & Grid@2 AND **`ws_jepa_full >= ws_no_jepa`**,
   - `Nodes <= flat_nodes`, `max_lvl >= 3`, `ToM_raw_leaks == 0`, `ToM_comp >= 85%`, `noise == 0`, `CBOR v4 PASS`.
2. **`ConceptARC --no-bootstrap-accelerator` (2× bit-for-bit deterministic, `<= 3 s` CPU):**
   - **`ws_jepa_full >= 25.0%` Grid@1** (`>= 60/240`, stretch `>= 28.0%`) AND strictly **`ws_jepa_full > flat`**, `CBOR v4 PASS`.
3. **`ConceptARC cross-group-12v4` (no regression, `<= 18 s` CPU):**
   - **`ws_jepa_full >= 48.3%` Grid@1 / `>= 56.7%` Grid@2** AND strictly **`ws_jepa_full > flat`** & `>= ws_no_jepa`, `CBOR v4 PASS`.
4. **`bench open-visual` (no regression, 2× bit-for-bit identical, `< 2 s` CPU):**
   - **`micro_kernel_dream_play >= 91.7%`** AND **`hybrid_mixture_dream_play >= 91.7%`**, strictly `> micro_kernel_flat`, `dream_L2 >= 2`, `M67 == 0`, `noise == 0`, `ToM_raw_leaks == 0`, `CBOR v4 PASS`.
5. **Global Regression Floor:** All 8/8 CPU benches PASS, `clippy -D warnings 0`, `nextest --workspace 100%` (incl. `m135_*` & 4 invariant tests), `audit-licenses 0`, `eval --session data/sessions/live Composite 100.0/100.0`, `git diff --name-only data/` empty, raw `ThoughtIR` spot-check logged in `docs/JOURNAL.md`.
