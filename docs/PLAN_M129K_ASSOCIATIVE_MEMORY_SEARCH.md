# `M129k`: Pure-CPU Associative-Memory, Modern-Hopfield & Hebbian Spreading-Activation Search for `ConceptExpr` (`ConceptARC` Closure)

> **Status (`2026-12-29`):** **Updated — `M129k-fix` Landed (`D-169`, Honest Charter Partial on `45%/50%` target; Pure-CPU Brain Track, `0%` GPU, `0` `.bpk` writes, `0` `data/` changes, zero `data/eval/concept_arc/` inspection)**  
> **Depends on:** `M125`, `M129j` (`D-156`), `AssociativeMemory` (`M44` `i8` slab / `M61` Hopfield + chapters). Decoupled from `M136b` and `M76c`.
> **Preserved Verified `b6873f9` Fixes:** `allow_p0_skills = false` on hybrid `ms_probe` (`visual_micro_kernel.rs`) and `ms_deep` moved after Sections 3 & 4 (`object_graph_synth.rs`).
>
> **Final `M129k-fix` Scorecard (`D-169`, `eval_nodes=250`, `wake_nodes=500`, `max_depth=5`, `seed=127`, `4/4 BIT_FOR_BIT_IDENTICAL` across 2× runs, `0%` GPU):**
> - **`bench open-visual` (FULL PASS, `621.2 ms`):** `micro_kernel_flat 87.5% (42/48, 37.0n, T2=72.2n)` · **`micro_kernel_dream_play 91.7% (44/48, T1=24/24, T2=20/24, 35.5n < flat, T2=68.2n < flat, SkillUse=0.08)`** · `hybrid_mixture_dream_play 91.7% (44/48, 35.5n)` (`dreams=1279`, `L1=10`, `L2=8`, `wake=4`, `max_lvl=3`, `M67=0`, `noise=0`, `ToM_raw_leaks=0`, `ToM_comp=82.6%`, `CBOR_v4=PASS`).
> - **`ConceptARC stratified-50-50` (`11.29 s`, `hopfield=6192`, `assoc_dreams=3110`, `skills=27`, `max_lvl=3`):** `flat 38.8%/42.1% (93/101, TF=42/80, 166.5n)` · `ws_mlp_only 38.8%/44.2% (93/106, TF=41/80, 167.2n, SkillUse=0.09)` · `ws_assoc_no_csls 37.5%/41.7% (90/100, TF=42/80, 166.2n, SkillUse=0.09)` · **`ws_assoc_full 38.8%/44.2% (93/106, TF=41/80, 166.6n < ws_mlp_only, SkillUse=0.09)`** *(**`+2.08 pp` @2 vs flat**, **`+1.3 pp / +2.5 pp` vs `D-168`**, **`+1.3 pp / +2.5 pp` vs `no_csls`**; `ws_no_jepa Grid@1=39.2% (167.5n)`; `Count 6/7 -> 7/9`; **`ExtendToBoundary 6/6 -> 7/7`**; `AboveBelow 6 -> 7 @2`; `FilledNotFilled 5 -> 6 @2`; `MoveToBoundary 181.6 -> 173.0n`; `InsideOutside 128.6 -> 122.4n`; `M67=0`, `noise=0/20`, `ToM_raw_leaks=0`, `ToM_comp=95.7%`, `CBOR_v4=PASS`)*.
> - **`ConceptARC cross-group-12v4` (`9.43 s`, `hopfield=6254`, `assoc_dreams=3082`, `skills=33`, `max_lvl=3`):** `flat 49.2%/55.8% (59/67, TF=26/40, 146.3n)` · `ws_mlp_only 49.2%/55.8% (59/67, TF=25/40, 147.6n, SkillUse=0.03)` · `ws_assoc_no_csls 49.2%/55.8% (59/67, TF=25/40, 146.9n, SkillUse=0.03)` · **`ws_assoc_full 49.2%/55.8% (59/67, TF=26/40, 147.4n, SkillUse=0.03)`** *(all-time high, zero crowding regression; `M67=0`, `noise=0/20`, `ToM_raw_leaks=0`, `ToM_comp=96.8%`, `CBOR_v4=PASS`)*.
> - **`ConceptARC --no-bootstrap-accelerator` (`1.21 s`, `hopfield=6186`, `assoc_dreams=2425`, `skills=29`, `max_lvl=3`):** `flat 25.8%/25.8% (62/62, TF=26/80, 173.4n)` · `ws_mlp_only 25.4%/25.8% (61/62, TF=26/80, 176.4n, SkillUse=0.05)` · `ws_assoc_no_csls 25.0%/25.4% (60/61, TF=27/80, 174.9n, SkillUse=0.15)` · **`ws_assoc_full 25.8%/26.2% (62/63, TF=26/80, 175.5n, SkillUse=0.16)`** *(**`+0.42 pp` @2 vs flat & `ws_mlp_only`**, **`+0.8 pp / +0.8 pp` vs `D-168` & `no_csls`**; `ExtendToBoundary 9/15 -> 9/15`; `MoveToBoundary 1/15 -> 2/15`; `M67=0`, `noise=0/20`, `ToM_raw_leaks=0`, `ToM_comp=95.7%`, `CBOR_v4=PASS`)*.
>
> **3 Root Causes Resolved in `D-169` (`M129k-fix`, plus `VisualObject` determinism & `[0.48, 0.92]` prior clamp):**
> 1. **Pure-delta-only Hopfield keys (`object_graph.rs`):** Zeroed uncentered `128..396` dims in `encode_residual_512d_refs` and packed the 8 compact pure-delta structural flags into `120..128` (`R-329`).
> 2. **Wake-only `R-342` `confidence` + `w = 0.025` alignment + `[0.48, 0.92]` prior floor (`neuroaxis-memory/src/lib.rs`, `object_graph_synth.rs`, `visual_micro_kernel.rs`):** Gated `confidence` strictly on real Wake exemplar cosine (`((wake_top1_raw - 0.50) / 0.35).clamp(0.0, 1.0)`), aligned `score_node` & `grid_cands` steering weights to `0.025` (from `0.06`), clamped associative operator priors to `[0.48, 0.92]` (matching `M129e` so CSLS never starves unretrieved primitives), and skipped `support == 0` Dream skills in the fast path.
> 3. **Partitioned Wake-`OgOp` vs Dream-`MicroKernel` skill quotas & determinism (`neuroaxis-memory/src/lib.rs`, `object_graph_synth.rs`, `object_graph.rs`):** Split Wake/Dream CSLS query cohorts and `top_skills` quotas (`2/3` Wake reserved), kept Wake `OgOp` macro quotas (`og_a1=4`, `og_param=8`, `obj_macros=6`) independent of Dream `MicroKernel` gating, sorted `collect_nbrs`, added `canonical_signature(0)` tie-breakers on the 4 macro-candidate sorts, and sorted `cells` canonically in `VisualObject::from_cells_with_mode` (eliminating pre-existing `flat_zero_sleep` `HashMap` nondeterminism).

---

## 1. Code-Verified Root Cause: `AssociativeMemory` Is Disconnected from AST Node Search

In `M129j` (`D-156`), `~86%` of demonstration-consistent programs generalized cleanly to unseen test grids (`TrainFit=40/80` → `Grid@2=42.9%`), proving Stitch-MDL generalization is healthy; the bottleneck is **search discovery (`TrainFit = 40/80`)** inside the strict `250`-node cap:

1. **Dummy Random Embeddings & Missing `&AssociativeMemory` Wiring:**
   - `MicroKernelRegistry::seed_into` (`crates/neuroaxis-workspace/src/visual_micro_kernel.rs:307`) and `ObjectGraphRegistry::seed_into` (`crates/neuroaxis-workspace/src/object_graph.rs:953`) insert all visual operators into `AssociativeMemory` with arbitrary pseudo-random vectors (`micro_unit_vec(40_000 + idx, dim)`), and neither `synthesize_concept_arc_expr_with_micro` (`object_graph_synth.rs:3080`) nor `synthesize_micro_kernel_with_intermediates` (`visual_micro_kernel.rs:5359`) takes `&AssociativeMemory`!
2. **Parametric SGD Smearing vs. Non-Parametric 1-Shot Recall (`R-363`, `R-364`):**
   - `ConceptARC` provides only `~5` Wake tasks per concept group (`80` tasks / `16` groups). Training a `13K`-param `JepaProgramProposer` MLP via SGD smears rare relational patterns and cancels multi-modal operator effects (`+dx` vs `-dx`), whereas `AssociativeMemory`'s **Modern Hopfield episodic bank** (`R-364`) performs exact 1-shot `β`-sharpened exemplar retrieval with zero gradient forgetting (`R-363`).
3. **Library-Crowding Inversion (`R-336`) Without Spreading Activation (`R-365`):**
   - Scanning `27–30` Sleep skills linearly alongside `159` primitives inside `250` nodes crowded primitive exploration (`WS 45.8% < flat 48.3%` on `cross-group-12v4`, `WS 25.4% < flat 25.8%` on `noacc`). Intersecting **Hebbian `prev_op → next_op` spreading activation** (`R-365`, `R-311`) with **CSLS-debiased `512d` / Hopfield retrieval** (`R-366`, `R-142`, `R-228`) admits only the `Top-K` (`K ≈ 6–8`) context-relevant primitives and skills at each step, expanding effective depth inside `250` nodes from depth 1–2 (`190¹`) to full depth 3–4 (`6³ = 216`).
4. **Unused `116` Dimensions in `task_graph_delta_512d`:**
   - `task_graph_delta_512d` (`object_graph.rs:4347`) currently leaves dimensions `396..512` (`116` floats) hardcoded to `0.0`, starving `512d` vector retrieval of topological, symmetry, periodic, and object-correspondence cues.

---

## 2. Innate vs. Learned Litmus Check (`.agents/rules/innate_vs_learned.md`)

- **Zero New Solver Operators or ARC Heuristics:** `VisualMicroOp::ALL` stays at `25` universal atoms; `0` ARC-group macros, `0` symbolic Hungarian/bipartite matchers, and `0` reads of `data/eval/concept_arc/corpus/`.
- **Innate Substrate:**
  - `AssociativeMemory` content-addressable retrieval (`SharedQuantizedSlab` `dot_i16_i8` / `K=256` IVF, Modern Hopfield continuous `β`-attention, CSLS cohort anti-hubness scaling `R-366`, and Hebbian / typed `Precedes` spreading activation `R-365`).
  - Domain-general 2D topological/spectral summary channels populating the previously zeroed `396..512` tail of `encode_grid_graph_512d` / `task_graph_delta_512d`.
- **100% Learned Online & in Sleep (`M67` Quarantined):**
  - Every primitive's and Sleep-minted `ConceptProgram`'s `512d` effect-delta prototypes, Hopfield step-transition exemplars `(q_512d(S_t → Goal) → ConceptId)`, CSLS background cohort radii `r_K(c)`, and Hebbian `op_A → op_B` synapse weights are **learned exclusively from self-generated `M67`-quarantined Helmholtz Dream/Play + solved Wake traces**.

---

## 3. Four Pure-CPU Implementation Tickets (`M129k-1` .. `M129k-4`)

| Ticket | Target Files | Architectural Change | Unit Verification |
|---|---|---|---|
| **`M129k-1`** | `object_graph.rs`, `visual_micro_kernel.rs` | **Full `512d` Topological & Relational Residual Keys (`396..512`):** Populate the unused `116` dimensions of `task_graph_delta_512d` / `encode_residual_512d(cur_grids, goal_grids)` with domain-general 2D invariants: Euler hole/enclosure delta (inside-vs-outside), H/V/D1/D2 reflection-symmetry residual delta, cardinal/diagonal collinear ray-gap delta, 2D periodic autocorrelation peaks, and connected-component count/size/centroid-quantile shifts. | Unit test verifying distinct cosine separation (`> 0.35`) across enclosure, ray-cast, symmetry, and periodic transformations on synthetic grids. |
| **`M129k-2`** | `neuroaxis-memory/src/lib.rs`, `concept_runtime.rs` | **`AssociativeMemory` Hopfield Step Bank, CSLS Anti-Hubness & Hebbian Operator Graph (`R-363`–`R-366`):** Replace dummy `micro_unit_vec` embeddings in `AssociativeMemory` with empirical `512d` `effect_delta_vec` rows (`SharedQuantizedSlab`); store verified Wake & `M67`-quarantined Dream step transitions `(q_512d(S_t → Goal), prev_op, next_ConceptId)` as Hopfield exemplars scored with `β`-sharpened attention minus **CSLS local cohort mean `0.5 * r_K(c)`** (`R-366`, `R-142`, `R-228`) and empirical base-rate prior (`R-334`); strengthen Hebbian + typed `Precedes` synapses `op_A → op_B` on every verified AST parent-child edge. | Unit tests proving (1) CSLS suppresses synthetic high-dimensional hub operators (`R-366`), (2) Hopfield preserves opposite-sign (`+dx` vs `-dx`) multi-modal exemplars (`R-364`), and (3) `M67` Dream episodes never leak into factual QA (`quar_leaks == 0`). |
| **`M129k-3`** | `visual_micro_kernel.rs`, `object_graph_synth.rs`, `visual_mind.rs` | **Associative Node & Skill Retrieval Inside the `250`-Node Frontier:** Thread `Option<&AssociativeMemory>` (and its search view) through `synthesize_micro_kernel_with_intermediates`, `synthesize_micro_single_stage`, `synthesize_micro_vardim_expr`, `synthesize_concept_arc_expr_with_micro`, and live `LiveVisualConceptReasoner` (`visual_mind.rs`). At each expanded state `(S_t, depth, prev_op)`, rank primitives and `L1/L2/L3` skills by fused **Hopfield 1-shot step score + `512d` CSLS slab similarity + Hebbian `prev_op → next_op` spreading activation**, gating Sleep skills to the memory-retrieved `Top-K` (`K=6`) so unretrieved skills consume `0` frontier nodes (`R-336`). | Unit test confirming `-65%+` node reduction on 3-step synthetic visual compositions and `0` skill-crowding regression when `50` irrelevant skills are added to `AssociativeMemory`. |
| **`M129k-4`** | `visual_micro_kernel.rs`, `open_visual_bench.rs`, `concept_arc_bench.rs` | **Scaled `M67`-Quarantined Helmholtz Dream/Play Memory Seeding (`R-323`, `R-341`–`R-343`):** Scale deterministic `SplitMix64` procedural Dream/Play (`144 → 4,000` behavioral-equivalence-deduped `2–4`-step multi-object & variable-dimension dreams via `par_map_deterministic`, `< 3 s` CPU) to populate `AssociativeMemory`'s Hopfield step exemplars, `512d` quantized slab, CSLS cohort table, and Hebbian transition graph alongside `Stitch` `L1→L3` skill compression. | Bit-for-bit deterministic across 2× runs; `M67` `wake_traces_imagination == 0`; `noise == 0/20`; `m135_*` live integration tests PASS. |

---

## 4. Pre-Registered 4-Column Charter Gates (`M129k`)

All arms run under the **exact same fairness lock** (`eval_max_nodes = 250`, `wake_max_nodes = 500`, `max_depth = 5`, `seed = 127`) with mandatory 4-column ablation reporting (`flat` vs `ws_mlp_only` vs `ws_assoc_no_csls` vs `ws_assoc_full`):

1. **`ConceptARC stratified-50-50` (2× bit-for-bit deterministic, `<= 18 s` CPU):**
   - **`ws_assoc_full >= 45.0%` Grid@1 (`>= 108/240`)** AND **`>= 50.0%` Grid@2 (`>= 120/240`)**,
   - Strictly **`ws_assoc_full > flat`** on BOTH Grid@1 and Grid@2 AND **`ws_assoc_full > ws_mlp_only`** (`D-156` `38.3%/42.9%`),
   - `Nodes <= flat_nodes`, `SkillUse >= 0.25`, `max_lvl >= 3`, `ToM_raw_leaks == 0`, `ToM_comp >= 85%`, `noise == 0/20`, `CBOR v4 PASS`.
2. **`ConceptARC --no-bootstrap-accelerator` (2× bit-for-bit deterministic, `<= 4 s` CPU):**
   - **`ws_assoc_full >= 28.0%` Grid@1 (`>= 67/240`)** AND strictly **`ws_assoc_full > flat`** (eliminating `D-156`'s `25.4% WS vs 25.8% flat` inversion), `CBOR v4 PASS`.
3. **`ConceptARC cross-group-12v4` (2× bit-for-bit deterministic, `<= 20 s` CPU):**
   - **`ws_assoc_full >= 50.0%` Grid@1 / `>= 57.5%` Grid@2** AND strictly **`ws_assoc_full > flat`** (eliminating `D-156`'s `45.8% WS < 48.3% flat` skill-crowding inversion), `CBOR v4 PASS`.
4. **`bench open-visual` (no regression, `< 3 s` CPU):**
   - **`>= 91.7%`**, strictly `> micro_kernel_flat`, `dream_L2 >= 2`, `M67 == 0`, `noise == 0`, `ToM_raw_leaks == 0`, `CBOR v4 PASS`.
5. **Global Verification Floor:**
   - All `8/8` CPU reasoning benches PASS (`abstraction`, `list-string`, `self-healing`, `scientist`, `pillar3`, `workspace-agent` legacy & `--implicit-supersession`, `pillar2`), `cargo clippy --offline --workspace --all-targets -- -D warnings` (`0` issues), `cargo nextest run --offline --workspace` (`100%` PASS incl. 4 core invariants & `m135_*`), `cargo xtask audit-licenses` (`0` violations), `eval --session data/sessions/live` (`Composite 100.0 / 100.0`), `git diff --name-only data/` empty.

---

## 5. References (`docs/REFERENCES.md`)

- Supporting: `R-142` (`VecMap`/`RCSLS`), `R-228` (`AS-norm`), `R-311` (`HippoRAG` associative graph spreading), `R-323` (`Stitch` MDL), `R-327`–`R-328` (Execution-Guided Synthesis & Witness Factoring), `R-334` (Strictly Proper Log-Odds Lift), `R-341` & `R-343` (Helmholtz Wake-Sleep Dreaming), **`R-363`** (Pritzel et al. ICML 2017, *Neural Episodic Control*), **`R-364`** (Ramsauer et al. ICLR 2021, *Hopfield Networks is All You Need*), **`R-365`** (Collins & Loftus *Psych. Rev.* 1975, *Spreading-Activation Theory*).
- Counterpoints: `R-336` (`AbstractBeam` library-bloat / branching-widening), `R-342` (Shin et al. ICLR 2019, synthetic dream distribution shift), **`R-366`** (Radovanović et al. *JMLR* 2010, *Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data* — motivating CSLS local cohort subtraction in `512d` operator retrieval).
